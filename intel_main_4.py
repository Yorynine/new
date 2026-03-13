import os
import json
import numpy as np
import pickle
import re
from typing import List, Dict, Tuple
from lut_tree_new import LUT_TREE
from collections import deque


_VERI_NUM = re.compile(r"(?i)^(?P<w>\d+)'(?P<b>[hbdon])(?P<v>[0-9a-f_]+)$")
_BASE = {'b':2, 'd':10, 'o':8, 'h':16, 'n':10}

def init_to_bitstr(init_str: str) -> str:
    """
    将 Verilog 数字字面量（如 16'h6969、16'b0101、8'd255 等）
    统一转成指定宽度的二进制字符串（MSB->LSB）。解析失败返回空串。
    """
    if not isinstance(init_str, str):
        return ""
    s = init_str.strip()
    m = _VERI_NUM.match(s)
    if not m:
        # 若已经是纯 0/1 串，也直接返回
        if set(s) <= {'0', '1'}:
            return s
        return ""
    w = int(m.group('w'))
    base = _BASE[m.group('b').lower()]
    val = int(m.group('v').replace('_', ''), base)
    return format(val, 'b').zfill(w)
# ===================== 新增：名称清洗 & modified 解析 =====================

def normalize_name(s: str) -> str:
    """统一清洗：去引号/反斜杠；去末尾 [i] / [i:j]；去空白"""
    if s is None:
        return ""
    s = str(s).strip().strip('",\\')
    s = re.sub(r'\[\s*\d+(?::\d+)?\s*\]$', '', s)  # 去 [7:0] / [3]
    s = re.sub(r'\s+', '', s)
    return s

def parse_roles_from_modified_v(dir_path: str, num_names: List[str]) -> List[int]:

    mod_path = os.path.join(dir_path, "graph_intel_modified.v")
    N = len(num_names)
    if not os.path.isfile(mod_path):
        print(f"[ROLE] warning: {mod_path} 不存在，全部置为 0（free）")
        return [0] * N

    # 读取每一行：(name, ..., role)
    rows: List[Tuple[str, int]] = []
    with open(mod_path, "r", encoding="utf-8") as f:
        for raw in f:
            s = raw.strip()
            if not s or "(" not in s or ")" not in s:
                continue
            l = s.find("("); r = s.rfind(")")
            if l < 0 or r <= l:
                continue
            payload = s[l+1:r]

            # 顶层逗号分割（避免 children 列表里的逗号干扰）
            cols, buf, depth = [], "", 0
            for ch in payload:
                if ch == '(':
                    depth += 1; buf += ch
                elif ch == ')':
                    depth = max(0, depth-1); buf += ch
                elif ch == ',' and depth == 0:
                    cols.append(buf.strip()); buf = ""
                else:
                    buf += ch
            if buf:
                cols.append(buf.strip())
            if not cols:
                continue

            name = normalize_name(cols[0])
            role_raw = cols[-1].strip().strip('",').lower()
            if role_raw in ("dominator", "1"):

                role = 1
            elif role_raw in ("dominated", "2"):
                role = 2
            elif role_raw in ("free", "0"):
                role = 0
            else:
                # 其它写法一律按0处理；若可转 int 且在 {0,1,2} 内则接受
                try:
                    tmp = int(role_raw)
                    role = tmp if tmp in (0, 1, 2) else 0
                except Exception:
                    role = 0

            rows.append((name, role))

    # 建 name->role（若同名取第一次），同时保留行序兜底
    name2role: Dict[str, int] = {}
    order_roles: List[int] = []
    for nm, rl in rows:
        if nm and nm not in name2role:
            name2role[nm] = rl
        order_roles.append(rl)

    # 对齐到 num_dict 顺序
    roles = [0] * N
    by_name = by_order = 0
    j = 0
    for i, nm in enumerate(num_names):
        key = normalize_name(nm)
        if key in name2role:
            roles[i] = name2role[key]; by_name += 1
        else:
            if j < len(order_roles):
                roles[i] = order_roles[j]; j += 1; by_order += 1
            else:
                roles[i] = 0

    print(f"[ROLE] 对齐 {os.path.basename(mod_path)}：by_name={by_name}, by_order={by_order}, total={N}")
    c0 = sum(1 for x in roles if x == 0)
    c1 = sum(1 for x in roles if x == 1)
    c2 = sum(1 for x in roles if x == 2)
    print(f"[ROLE] 分布：free=0:{c0}  dominator=1:{c1}  dominated=2:{c2}")
    return roles

def load_head_flags_from_cone_report(dir_path: str, num_names: List[str]) -> List[int]:
    """
    从 <文件夹名>_cone_report.json 中读取 head_name，
    在 num_dict 顺序上生成 is_head 向量（0/1）
    """
    base = os.path.basename(dir_path.rstrip("/\\"))
    cone_path = os.path.join(dir_path, f"{base}_cone_report.json")
    N = len(num_names)
    flags = [0] * N

    if not os.path.isfile(cone_path):
        print(f"[HEAD] warning: {cone_path} 不存在，全部 is_head=0")
        return flags

    try:
        with open(cone_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"[HEAD] 读取 {cone_path} 失败：{e}，全部 is_head=0")
        return flags

    raw_head_name = data.get("head_name", "")
    head_name = normalize_name(raw_head_name)
    if not head_name:
        print(f"[HEAD] {cone_path} 中没有有效 head_name，全部 is_head=0")
        return flags

    hit = 0
    for i, nm in enumerate(num_names):
        if normalize_name(nm) == head_name:
            flags[i] = 1
            hit += 1

    print(f"[HEAD] {os.path.basename(dir_path)}: head_name={raw_head_name}, 命中 {hit} 个节点")
    if hit == 0:
        print(f"[HEAD] 注意：在 num_dict 中没有找到匹配 head_name 的节点，全部 is_head=0")

    return flags

# ===================== 新增：Verilog 行级健壮化（方案 B 的核心） =====================

# 一位常量统一规则：1'h0/1'b0/1'd0/1'o0 → 0；1'h1/... → 1
_ONEBIT_TO_SCALAR = [
    (re.compile(r"\b1'[hH]0\b"), "0"),
    (re.compile(r"\b1'[hH]1\b"), "1"),
    (re.compile(r"\b1'[bB]0\b"), "0"),
    (re.compile(r"\b1'[bB]1\b"), "1"),
    (re.compile(r"\b1'[dD]0\b"), "0"),
    (re.compile(r"\b1'[dD]1\b"), "1"),
    (re.compile(r"\b1'[oO]0\b"), "0"),
    (re.compile(r"\b1'[oO]1\b"), "1"),
]

# 仅保留纯数字索引的位选；否则去掉 []，例如 error[foo] → error
_INDEX_PAT = re.compile(r"([A-Za-z0-9_$./]+)\[([^\]]+)\]")

def _normalize_verilog_line(s: str) -> str:
    # 1) 一位常量标准化
    for pat, repl in _ONEBIT_TO_SCALAR:
        s = pat.sub(repl, s)

    # 2) 非数字位号消除（避免 int('error')）
    def _fix_index(m):
        base, idx = m.group(1), m.group(2)
        return f"{base}[{idx}]" if idx.isdigit() else base
    s = _INDEX_PAT.sub(_fix_index, s)

    return s

# ===================== 以下为你原有逻辑（保持不变/小改） =====================

def create_LUT_tree(filename, wire_label_dict={}):
    print(filename)
    with open(filename, 'r', encoding='utf-8', errors='ignore') as f:
        LUT_tree = LUT_TREE()
        code_text = ''
        for raw in f:
            line = _normalize_verilog_line(raw)   # ★ 加入健壮化预处理
            code_text += line
            if ';\n' in raw or ';\r\n' in raw:    # 标志一段代码结束（按原逻辑）
                LUT_tree.analysis_code(code_text)
                code_text = ''
        # 文件末尾残留
        if code_text.strip():
            LUT_tree.analysis_code(code_text)

    if wire_label_dict != {}:
        for wire in wire_label_dict.get('trojan', []):
            if wire in LUT_tree.wire_dict:
                LUT_tree.wire_dict[wire].type = 'output'
                LUT_tree.wire_dict[wire].name = wire
                LUT_tree.output_dict[wire] = LUT_tree.wire_dict[wire]
                del LUT_tree.wire_dict[wire]
    return LUT_tree

def optimize_LUT_tree(LUT_tree):  # 规定只优化wire 也只需要优化wire
    node_dict = LUT_tree.node_dict
    for key in list(node_dict.keys()):
        node = node_dict[key]
        if node.type == 'wire':
            del node_dict[key]
            continue
        elif (node.grand_num == 0 and node.child_num == 0):
            del node_dict[key]
            continue
        else:
            i = 0
            while True:
                if i >= node.child_num:
                    break
                elif node.child_list[i].type == 'wire':

                    # RAMB18E1 特殊处理
                    if node.child_list[i].child_list == []:
                        node.child_list.pop(i)
                        node.child_num -= 1
                        continue

                    node.child_list[i] = node.child_list[i].child_list[0]
                    continue
                else:
                    i += 1
    return LUT_tree


def prepare_graph_struct_features(LUT_tree):
    """
    在 LUT_tree.node_dict 的节点上补充结构属性：
    - fanouts（这里把图当无向图处理，用于“度”和 BFS）
    - level_from_PI：从任意 input 出发的最短步数
    - dist_to_PO：到任意 output 的最短步数
    - is_key_input：这个节点自己是不是 keyinput
    - key_fanin_count：邻居里是 keyinput 的有多少个
    """
    node_dict = LUT_tree.node_dict
    all_nodes = list(node_dict.values())

    # ---------- 1) 构建无向邻接 ----------
    for n in all_nodes:
        n.fanouts = []
        n.fanins = []

    for n in all_nodes:
        for ch in getattr(n, "child_list", []):
            if ch not in n.fanouts:
                n.fanouts.append(ch)
            if n not in ch.fanouts:
                ch.fanouts.append(n)

    # ---------- 2) 找出 PI / PO ----------
    PIs = []
    POs = []
    for n in all_nodes:
        t = str(getattr(n, "type", "")).lower()
        if "input" in t:
            PIs.append(n)
        elif "output" in t:
            POs.append(n)

    # ---------- 3) 从 PI 做 BFS：level_from_PI ----------
    level_from_PI = {}
    q = deque()
    for pi in PIs:
        level_from_PI[pi] = 0
        q.append(pi)

    while q:
        u = q.popleft()
        base = level_from_PI[u]
        for v in getattr(u, "fanouts", []):
            new_lv = base + 1
            if v not in level_from_PI:
                level_from_PI[v] = new_lv
                q.append(v)

    for n in all_nodes:
        n.level_from_PI = level_from_PI.get(n, 0)

    # ---------- 4) 从 PO 做 BFS：dist_to_PO ----------
    dist_to_PO = {}
    q = deque()
    for po in POs:
        dist_to_PO[po] = 0
        q.append(po)

    while q:
        u = q.popleft()
        base = dist_to_PO[u]
        for v in getattr(u, "fanouts", []):
            new_d = base + 1
            if v not in dist_to_PO:
                dist_to_PO[v] = new_d
                q.append(v)

    for n in all_nodes:
        n.dist_to_PO = dist_to_PO.get(n, 999)

    # ---------- 5) is_key_input ----------
    for n in all_nodes:
        name_low = str(getattr(n, "name", "")).lower()
        t_low = str(getattr(n, "type", "")).lower()
        if "input" in t_low and "key" in name_low:
            n.is_key_input = 1
        else:
            n.is_key_input = 0

    # ---------- 6) key_fanin_count ----------
    for n in all_nodes:
        cnt = 0
        for nb in getattr(n, "fanouts", []):
            if getattr(nb, "is_key_input", 0) == 1:
                cnt += 1
        n.key_fanin_count = cnt

    print("PIs:", len(PIs), "POs:", len(POs),
          "max_level:", max(level_from_PI.values(), default=-1),
          "max_dist_PO:", max(dist_to_PO.values(), default=-1))



def assemble_six_dim_features(node_feats, roles, is_head_flags, LUT_tree, num_dict):
    """
    输入:
      - node_feats: 每个节点的基础特征 [is_key, ratio]
                    （约定 node_feats[i][0] 是 is_key，node_feats[i][1] 是 ratio）
      - roles:      每个节点的 role (0/1/2)，长度 N（作为第 6 维直接写出）
      - is_head_flags: 每个节点是否为锥头 (0/1)，长度 N
      - LUT_tree:   本图的 LUT_TREE 实例（含 node_dict / child_list / fanouts / is_key_input）
      - num_dict:   idx -> node.name 的映射（tree_to_matrix 返回的那个）

    输出: 每个节点 6 维特征:
      0: is_key           (int)
      1: is_head          (int)
      2: ratio            (float)
      3: key_cone_ratio   (float)  —— 自身 fanin 锥中 keyinput 数量 / 锥头最大值，饱和到 1
      4: fanout_norm      (float)  —— 邻居数量 / 全图最大邻居数量（结构复杂度）
      5: role             (int)    —— 后支配结构标签 (0/1/2)
    """
    N = len(node_feats)
    if N == 0:
        return []

    if len(roles) != N or len(is_head_flags) != N:
        raise ValueError(
            f"[assemble_six_dim_features] 长度不一致: "
            f"feats={N}, roles={len(roles)}, heads={len(is_head_flags)}"
        )

    # ---------- 0) 建立 idx <-> node 的映射 ----------
    # num_dict: idx -> node.name
    name2node = LUT_tree.node_dict
    idx2node = []
    for i in range(N):
        name = num_dict.get(i)
        node = name2node.get(name)
        if node is None:
            raise ValueError(
                f"[assemble_six_dim_features] num_dict[{i}]={name} 不在 LUT_tree.node_dict 中"
            )
        idx2node.append(node)

    node2idx = {node: i for i, node in enumerate(idx2node)}

    # ---------- 1) 计算每个节点 fanin 锥中的 keyinput 个数 K(v) ----------
    # 使用 DFS + 记忆化，返回的是 "该节点 fanin 锥中所有 key 节点的集合"
    memo_keyset = {}

    def dfs_keyset(node, stack_mark):
        # 防止意外环路
        if node in stack_mark:
            return set()
        if node in memo_keyset:
            return memo_keyset[node]

        stack_mark.add(node)
        key_set = set()
        # 当前节点本身是否是 keyinput
        if int(getattr(node, "is_key_input", 0)) == 1:
            key_set.add(node)

        for ch in getattr(node, "child_list", []):
            key_set |= dfs_keyset(ch, stack_mark)

        stack_mark.remove(node)
        memo_keyset[node] = key_set
        return key_set

    # 为每个 idx 计算 K(v)
    key_cone_counts = [0] * N
    for i, node in enumerate(idx2node):
        ks = dfs_keyset(node, set())
        key_cone_counts[i] = len(ks)

    # ---------- 2) 计算锥头中的最大 key 数 K_head_max ----------
    head_key_counts = [
        key_cone_counts[i] for i in range(N) if int(is_head_flags[i]) == 1
    ]
    if head_key_counts:
        K_head_max = max(head_key_counts)
    else:
        # 如果这个电路没有标出锥头，就退化为全局最大值
        K_head_max = max(key_cone_counts) if key_cone_counts else 1

    if K_head_max <= 0:
        K_head_max = 1  # 避免除零

    # ---------- 3) 计算 key_cone_ratio ----------
    key_cone_ratio = []
    for i in range(N):
        raw_cnt = key_cone_counts[i]
        clipped = raw_cnt if raw_cnt <= K_head_max else K_head_max
        ratio_val = clipped / float(K_head_max)
        key_cone_ratio.append(ratio_val)

    # ---------- 4) fanout_norm：邻居数量 / 全图最大邻居数量 ----------
    # fanouts 在 prepare_graph_struct_features 中已经构建为无向邻接
    degrees = []
    for node in idx2node:
        neighbors = getattr(node, "fanouts", [])
        deg = len(neighbors) if neighbors is not None else 0
        degrees.append(deg)

    max_deg = max(degrees) if degrees else 1
    if max_deg <= 0:
        max_deg = 1

    fanout_norm = [deg / float(max_deg) for deg in degrees]

    # ---------- 5) 组装最终 6 维特征 ----------
    new_feats = []
    for i in range(N):
        is_key = int(node_feats[i][0])          # 0: is_key
        ratio = float(node_feats[i][1])         # 2: ratio（原 LUT 偏置那一维）
        is_head = int(is_head_flags[i])         # 1: is_head
        role_val = int(roles[i])                # 5: role
        new_feats.append([
            is_key,                             # 0
            is_head,                            # 1
            ratio,                              # 2
            float(key_cone_ratio[i]),           # 3: key_cone_ratio
            float(fanout_norm[i]),              # 4: fanout_norm（结构复杂度）
            role_val                            # 5
        ])

    return new_feats








def tree_to_matrix(LUT_tree, feature_dict, node_num):
    """
    feature_dict 表示之前的特征映射
    node_num 表示多图累积偏移（当前图节点编号从什么开始）
    """
    node_dict = LUT_tree.node_dict
    num_dict = {}      # idx -> node.name
    node_features = []
    node_labels = []
    node_connect = []
    for key in node_dict:
        node = node_dict[key]
        if node.no is None:
            analysis_information(node, num_dict, node_features, node_labels, feature_dict)
        for next_node in node.child_list:
            if next_node.no is None:
                analysis_information(next_node, num_dict, node_features, node_labels, feature_dict)
            node_connect.append([node_num + node.no, node_num + next_node.no])
    return node_connect, node_features, node_labels, num_dict, feature_dict

def get_gate_type_id(node):
    """
    gate 类型：
    0: primary input（包括 keyinput）
    1: primary output
    2: 内部组合逻辑 / LUT 节点
    """
    t = str(getattr(node, "type", "")).lower()

    if "input" in t:
        return 0
    if "output" in t:
        return 1
    return 2


def analysis_information(node, num_dict, node_features, node_labels, feature_dict):
    """
    精简版节点基础特征：
    - feat[0]: is_key  ∈ {0,1}     是否为 key 输入节点
    - feat[1]: ratio   ∈ [0,1]     LUT INIT 中 min(#0,#1)/width
    其余四维（is_head, role, cone_key_density, internal_fanout_ratio）
    在后面统一组装。
    """
    # 为当前节点分配连续编号，并记录 name
    num = len(num_dict)
    node.no = num
    num_dict[num] = node.name

    # ---- INIT -> ratio ----
    bitstr = init_to_bitstr(getattr(node, 'INIT', ''))
    if bitstr:
        width = len(bitstr)
        ones = bitstr.count('1')
        zeros = width - ones
        small = min(zeros, ones)
        ratio = (small / width) if width else 0.0
    else:
        ratio = 0.0

    # ---- key 标记 ----
    is_key = getattr(node, 'is_key_input', 0)

    feat_vec = [
        int(is_key),    # 0: is_key
        float(ratio),   # 1: ratio
    ]
    node_features.append(feat_vec)

    # label 部分沿用你原来的逻辑
    if getattr(node, "node_label", 0) == 1:
        node_labels.append(1)
        node_labels.append(0)




def label_delivery(LUT_tree, wire_label_dict):
    if wire_label_dict != {}:
        trojan_wire = wire_label_dict['trojan']
        for wire in trojan_wire:
            if wire in LUT_tree.input_dict:
                node = LUT_tree.input_dict[wire]
            elif wire in LUT_tree.output_dict:
                node = LUT_tree.output_dict[wire]
            elif wire in LUT_TREE.wire_dict:
                node = LUT_TREE.wire_dict[wire]
            else:
                raise ValueError(f"[label_delivery] wire '{wire}' not found in input/output/wire_dict")
            node.node_label = 1
            while node.child_num == 1:
                node = node.child_list[0]
                node.node_label = 1
    return LUT_tree

def create_Multiple(dir_list, file_name):
    """
    生成所有设计的图数据，并“直接”把 dom_role 补进去
    要求每个 file_dir 下存在 graph_intel_modified.v（最后一列为 0/1/2 或 free/dominator/dominated）
    """
    node_connect = []
    node_features = []
    graph_labels = []
    graph_indicator = []
    node_labels = []
    graph_num_list = []
    feature_dict = {}
    graph_num = 0

    for item in range(len(dir_list)):
        file_dir = dir_list[item]
        if os.path.exists(os.path.join(file_dir, file_name)) == False:
            continue

        # 图 label（按你的习惯）
        if 'TjFree' in file_dir:
            graph_labels += [0]
        elif 'TjIn' in file_dir:
            graph_labels += [1]

        # 读取 wire_label.pkl（可空）
        if os.path.exists(os.path.join(file_dir, 'wire_label.pkl')) == True:
            with open(os.path.join(file_dir, 'wire_label.pkl'), 'rb') as f_read:
                wire_label_dict = pickle.load(f_read)
        else:
            wire_label_dict = {}

        # 1) 构建 LUT 树 & 优化
        LUT_tree = create_LUT_tree(os.path.join(file_dir, file_name), wire_label_dict)
        LUT_tree = optimize_LUT_tree(LUT_tree)
        prepare_graph_struct_features(LUT_tree)

        # 2) 树→矩阵
        _node_connect, _node_features, _node_labels, num_dict, _feature_dict = tree_to_matrix(
            LUT_tree, feature_dict, len(node_features)
        )

        # 3) 保存 num_dict.json
        with open(os.path.join(file_dir, 'num_dict.json'), 'w', encoding='utf-8', newline='\n') as f:
            json.dump(num_dict, f, ensure_ascii=False)

        # 4) 读取 graph_intel_modified.v，按 num_dict 顺序对齐角色（0/1/2）
        ordered_names = [num_dict[i] for i in range(len(num_dict))]
        roles = parse_roles_from_modified_v(file_dir, ordered_names)

        is_head_flags = load_head_flags_from_cone_report(file_dir, ordered_names)

        if len(roles) != len(_node_features):
            raise ValueError(f"[ROLE] 数量不一致：roles={len(roles)} vs features={len(_node_features)} in {file_dir}")
        if len(is_head_flags) != len(_node_features):
            raise ValueError(
                f"[HEAD] 数量不一致：is_head={len(is_head_flags)} vs features={len(_node_features)} in {file_dir}")

        if len(roles) != len(_node_features):
            raise ValueError(f"[ROLE] 数量不一致：roles={len(roles)} vs features={len(_node_features)} in {file_dir}")

        # 5) 组装 6 维特征
        _node_features = assemble_six_dim_features(
            _node_features,  # 原来的基础特征 [is_key, ratio]
            roles,  # role 列表（0/1/2）
            is_head_flags,  # is_head 列表（0/1）
            LUT_tree,  # ★ 新增：LUT_TREE
            num_dict  # ★ 新增：idx -> node.name
        )

        # 6) 聚合到整体
        graph_num_list.append('%s : %s' % (graph_num, file_dir))
        node_connect += _node_connect
        node_features += _node_features
        node_labels += _node_labels
        feature_dict = _feature_dict
        graph_indicator += [graph_num] * len(_node_features)
        graph_num += 1

    return {
        'node_connect': node_connect,
        'node_features': node_features,
        'graph_labels': graph_labels,
        'graph_indicator': graph_indicator,
        'node_labels': node_labels,
        'graph_num': graph_num_list,
    }

def save_all(dict_, save_dir):
    """
    通用落盘（node_features 列数自适应）
    """
    os.makedirs(save_dir, exist_ok=True)

    for key, item in dict_.items():
        file = os.path.join(save_dir, f"{key}.txt")

        if key == 'node_features':
            arr = np.asarray(item)
            if arr.size == 0:
                open(file, 'w').close()
                continue
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)
            # 自适应列数：前三列 float/或int，最后一列 role 用 %d
            if arr.shape[1] >= 4:
                fmt = ['%d', '%d', '%.6f'] + ['%.6f'] * (arr.shape[1] - 4) + ['%d']
            elif arr.shape[1] == 3:
                fmt = ['%d', '%d', '%.6f']
            elif arr.shape[1] == 2:
                fmt = ['%d', '%d']
            else:
                fmt = ['%d']
            np.savetxt(file, arr, fmt=fmt, delimiter=',', newline='\n')

        elif key == 'node_connect':
            arr = np.asarray(item, dtype=int)
            if arr.size == 0:
                open(file, 'w').close()
                continue
            arr = arr.reshape(-1, 2)
            np.savetxt(file, arr, fmt='%d', delimiter=',', newline='\n')

        elif key == 'graph_num':
            with open(file, 'w', encoding='utf-8', newline='\n') as f:
                for line in item:
                    f.write(str(line) + '\n')

        else:
            arr = np.asarray(item)
            if arr.size == 0:
                open(file, 'w').close()
                continue
            np.savetxt(file, arr.astype(int), fmt='%d', newline='\n')

    print('DEBUG node_features shape:', np.asarray(dict_.get('node_features', [])).shape)

if __name__ == '__main__':
    base_dir = r'D:\Document\zxy\dataset\out_lut4\b20_C_AntiSAT_k_256_1_syn'
    graph_path = os.path.join(base_dir, 'graph_intel.v')

    LUT_tree = create_LUT_tree(graph_path)
    LUT_tree = optimize_LUT_tree(LUT_tree)
    prepare_graph_struct_features(LUT_tree)

    node_connect = []
    node_features = []
    node_labels = []
    feature_dict = {}

    _node_connect, _node_features, _node_labels, num_dict, _feature_dict = tree_to_matrix(
        LUT_tree, feature_dict, len(node_features)
    )

    os.makedirs(base_dir, exist_ok=True)
    num_dict_path = os.path.join(base_dir, 'num_dict.json')
    with open(num_dict_path, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(num_dict, f, ensure_ascii=False)

    ordered_names = [num_dict[i] for i in range(len(num_dict))]
    roles = parse_roles_from_modified_v(base_dir, ordered_names)
    is_head_flags = load_head_flags_from_cone_report(base_dir, ordered_names)

    _node_features = assemble_six_dim_features(
        _node_features,  # 原来的基础特征 [is_key, ratio]
        roles,  # role 列表（0/1/2）
        is_head_flags,  # is_head 列表（0/1）
        LUT_tree,  # ★ 新增：LUT_TREE
        num_dict  # ★ 新增：idx -> node.name
    )

    print("SINGLE TEST shapes:", len(_node_connect), len(_node_features))

    out_feat_path = os.path.join(base_dir, 'node_features.txt')
    with open(out_feat_path, 'w', encoding='utf-8', newline='\n') as f:
        for feat in _node_features:
            f.write(' '.join(str(x) for x in feat) + '\n')

    print(f"node_features 已写出到: {out_feat_path}")
