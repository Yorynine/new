# -*- coding: utf-8 -*-
"""
label_one_core_strict_v3.py
- 仅依赖 cand_block.v + full_lut4.json + num_dict.json 即可打“Core-AntiSAT”标签
- 若 cone_report 的 head 不在 full 里，或没有 cone_report，也能“自动锥头兜底”
- 标签定义：L = ReverseCone(head_final) ∩ ForwardReachable(keys_core)
- 网名→索引：真实名优先；若 num_dict 无同名则对该真实名尝试一次 *_LUT 后备；同一“真实网”只落一个索引

运行：python label_one_core_strict_v3.py
"""

import os, re, json
from collections import defaultdict, deque

# ===== 路径（按需修改）=====
ROOT = r"D:\Document\zxy\dataset\out_lut4"
NAME = "c432"  # 例：c 系；b 系写 "b14_C_AntiSAT_k_128_10_syn"
DIR  = os.path.join(ROOT, NAME)

# full 两种命名兼容：优先 .gold_gate_full_lut4.json，其次 _full_lut4.json
FULL_JSON_CAND = os.path.join(DIR, f"{NAME}_full_lut4.json"),

NUM_DICT    = os.path.join(DIR, "num_dict.json")
CAND_V      = os.path.join(DIR, f"{NAME}_cand_block.v")
CONE_REPORT = os.path.join(DIR, f"{NAME}_cone_report.json")  # 可选

# 输出
LABEL_TXT   = os.path.join(DIR, "label_all_core.txt")
LABEL_JSON  = os.path.join(DIR, "label_all_core.json")
HITS_LOG    = os.path.join(DIR, f"{NAME}_label_hits_core.json")

# ===== 工具函数 =====
def read_json(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

def pick_full_json():
    for p in FULL_JSON_CAND:
        if os.path.exists(p):
            return p
    raise SystemExit(f"[ERR] 缺少 full json：{FULL_JSON_CAND}")

def norm_name(s: str) -> str:
    if not isinstance(s, str): return s
    s = s.strip().strip('"').strip("'")
    if s.startswith("\\"): s = s[1:]
    # \name [3] -> name[3]（仅用于比较；full/netnames 内仍用带反斜杠写法）
    s = re.sub(r'\\(\S+)\s+\[(\d+)\]', r'\1[\2]', s)
    return s

def alias_minimal(nm: str):
    base = nm[1:] if nm.startswith("\\") else nm
    forms = {nm, "\\"+base, base}
    forms = {re.sub(r'\\(\S+)\s+\[(\d+)\]', r'\\\1[\2]', t) for t in forms}
    return forms

def build_full_graph(obj):
    mods = obj.get("modules", {})
    top = None
    for n, m in mods.items():
        if m.get("attributes", {}).get("top", 0) == 1:
            top = m; break
    if top is None:
        top = next(iter(mods.values()))
    bit2net, net2bits = {}, {}
    for nn, info in top.get("netnames", {}).items():
        bits = info.get("bits", [])
        net2bits[nn] = list(bits)
        for i, b in enumerate(bits):
            bit2net[b] = nn if len(bits)==1 else f"{nn}[{i}]"
    bit_fanouts = defaultdict(list)
    bit_fanins  = defaultdict(list)
    for _, cell in top.get("cells", {}).items():
        conns = cell.get("connections", {})
        dirs  = cell.get("port_directions", {})
        outs = [b for pn, bs in conns.items() if dirs.get(pn) == "output" for b in bs]
        ins  = [b for pn, bs in conns.items() if dirs.get(pn) == "input"  for b in bs]
        for ib in ins:
            for ob in outs:
                bit_fanouts[ib].append(ob)
        for ob in outs:
            for ib in ins:
                bit_fanins[ob].append(ib)
    # 顶层 PI 真实名集合
    full_PI_nets = set()
    for pn, p in top.get("ports", {}).items():
        if p.get("direction") == "input":
            for b in p.get("bits", []):
                if b in bit2net:
                    full_PI_nets.add(norm_name(bit2net[b]))
    return {
        "top": top,
        "netnames": top.get("netnames", {}),
        "bit2net": bit2net,
        "net2bits": net2bits,
        "bit_fanouts": bit_fanouts,
        "bit_fanins": bit_fanins,
        "full_PI_nets": full_PI_nets,
    }

def parse_cand_ports(cand_v_path):
    txt = open(cand_v_path, "r", encoding="utf-8", errors="ignore").read()
    inputs  = set(re.findall(r"\binput\b\s+(?:\[[^\]]+\]\s+)?([A-Za-z0-9_\\$]+)", txt))
    outputs = set(re.findall(r"\boutput\b\s+(?:\[[^\]]+\]\s+)?([A-Za-z0-9_\\$]+)", txt))
    # 归一为 \name 形态
    inputs  = {("\\"+norm_name(x)) for x in inputs}
    outputs = {("\\"+norm_name(x)) for x in outputs}
    head    = next(iter(outputs)) if outputs else None
    return inputs, outputs, head

def reverse_cone_nets(seed_net: str, full):
    net2bits = full["net2bits"]; bit2net = full["bit2net"]; bit_fanins = full["bit_fanins"]
    if seed_net not in net2bits: return set()
    q, vis_bits, nets = deque(net2bits[seed_net]), set(), set()
    while q:
        b = q.popleft()
        if b in vis_bits: continue
        vis_bits.add(b)
        if b in bit2net: nets.add(bit2net[b])
        for ib in bit_fanins.get(b, []):
            if ib not in vis_bits: q.append(ib)
    return nets

def forward_reachable_nets_from(keys: set, full):
    net2bits = full["net2bits"]; bit2net = full["bit2net"]; bit_fanouts = full["bit_fanouts"]
    q, vis_bits, nets = deque(), set(), set()
    for kn in keys:
        if kn in net2bits:
            for b in net2bits[kn]: q.append(b)
    while q:
        b = q.popleft()
        if b in vis_bits: continue
        vis_bits.add(b)
        if b in bit2net: nets.add(bit2net[b])
        for nb in bit_fanouts.get(b, []):
            if nb not in vis_bits: q.append(nb)
    return nets

def dist_to_any_po(full, start_bit):
    bit_fanouts = full["bit_fanouts"]
    # 收集 PO 位
    po_bits = set()
    for pn, p in full["top"].get("ports", {}).items():
        if p.get("direction") == "output":
            po_bits.update(p.get("bits", []))
    q = deque([(start_bit, 0)]); seen = {start_bit}
    while q:
        b, d = q.popleft()
        if b in po_bits: return d
        for nb in bit_fanouts.get(b, []):
            if nb not in seen:
                seen.add(nb); q.append((nb, d+1))
    return None

def auto_pick_head(full, K_nets: set):
    """当候选 head 不在 full 时：自动挑 head（覆盖全部 key 且到 PO 最近）"""
    net2bits = full["net2bits"]; bit_fanins = full["bit_fanins"]
    # K 转位
    K_bits = set()
    for kn in K_nets:
        if kn in net2bits: K_bits.update(net2bits[kn])
    if not K_bits:
        # 没 key：选到 PO 最近的（略宽松）
        best = None
        for net, bits in net2bits.items():
            for b in bits:
                d = dist_to_any_po(full, b)
                if d is not None and (best is None or d < best[0]):
                    best = (d, net)
        return best[1] if best else None

    def back_hits(bit):
        q = deque([bit]); seen = {bit}; hit = set()
        while q:
            x = q.popleft()
            if x in K_bits: hit.add(x)
            for ib in bit_fanins.get(x, []):
                if ib not in seen:
                    seen.add(ib); q.append(ib)
        return hit

    best = None
    for net, bits in net2bits.items():
        for b in bits:
            if len(back_hits(b)) >= len(K_bits):
                d = dist_to_any_po(full, b)
                if d is not None and (best is None or d < best[0]):
                    best = (d, net)
    return best[1] if best else None

def load_num_dict_build_maps(num_dict_path):
    d = read_json(num_dict_path)
    # 你的 num_dict 是 { "0": "\\name", ... } / { 0: "\\name", ... }
    idx2name = {}
    if isinstance(d, dict):
        for k, v in d.items():
            try:
                idx2name[int(k)] = v
            except:
                pass
    else:
        raise SystemExit("[ERR] 不支持的 num_dict.json 结构")
    name2idx = {}
    for idx, nm in idx2name.items():
        for a in alias_minimal(nm):
            name2idx.setdefault(a, idx)
    ordered_idx = sorted(idx2name.keys())
    return name2idx, idx2name, ordered_idx

def map_one_index_strict_with_lut_fallback(full_name: str, full, name2idx, used_full_names):
    """真实名优先；若无，再试该真实名的 *_LUT；同一真实网只落一次"""
    base = full_name.lstrip("\\")
    forms = [full_name, "\\"+base, base]
    forms = [re.sub(r'\\(\S+)\s+\[(\d+)\]', r'\\\1[\2]', t) for t in forms]

    # 已选过该真实网，跳过
    for f in forms:
        if f in used_full_names:
            return None, None

    # 1) 真实名直命中
    for f in forms:
        if f in full["netnames"] and f in name2idx:
            used_full_names.update(forms)
            return name2idx[f], f
    # 2) *_LUT 后备（仅对这个真实名）
    for f in forms:
        f_lut = f + "_LUT"
        if f in full["netnames"] and f_lut in name2idx:
            used_full_names.update(forms)
            return name2idx[f_lut], f
    return None, None

# ===== 主流程 =====
def main():
    # 基本文件
    FULL_JSON = pick_full_json()
    assert os.path.exists(FULL_JSON), f"缺少 {FULL_JSON}"
    assert os.path.exists(NUM_DICT),  f"缺少 {NUM_DICT}"
    if not os.path.exists(CAND_V):
        print(f"[SKIP] {NAME}: 缺少 {CAND_V}（cand_block.v），认为未插入 AntiSAT，跳过。")
        return

    full = build_full_graph(read_json(FULL_JSON))
    name2idx, idx2name, ordered_idx = load_num_dict_build_maps(NUM_DICT)

    # 1) 锥头候选：cone_report.head 或 cand_block 的 output
    head_candidate = None
    if os.path.exists(CONE_REPORT):
        try:
            head_candidate = read_json(CONE_REPORT).get("head_name", None)
        except:
            head_candidate = None
    if head_candidate is None:
        _, outs, head_from_cb = parse_cand_ports(CAND_V)
        head_candidate = head_from_cb

    # 2) Core 的 keys：来自 cand_block 的输入里“名字像 key 且为 full 顶层 PI”
    inputs_cb, _, _ = parse_cand_ports(CAND_V)
    key_pat = re.compile(r'key|keyinput|KeyWire', re.I)
    K = set()
    for inm in inputs_cb:
        base = norm_name(inm)
        if not key_pat.search(base):
            continue
        if base in full["full_PI_nets"]:
            if ("\\"+base) in full["netnames"]:
                K.add("\\"+base)
            elif base in full["netnames"]:
                K.add(base)


    # 3) 把 head_candidate 映射为 full 的真实名；失败则自动兜底
    used_head = None
    if head_candidate:
        for a in alias_minimal(head_candidate):
            if a in full["netnames"]:
                used_head = a; break
    if not used_head:
        auto_head = auto_pick_head(full, K)
        if auto_head and auto_head in full["netnames"]:
            used_head = auto_head
            head_reason = "auto_head"
        else:
            raise SystemExit(f"[ERR] full 中无法确定锥头：{head_candidate}")
    else:
        head_reason = "from_report_or_cb"

    # 4) 结构集合
    S_head = reverse_cone_nets(used_head, full)
    S_key  = forward_reachable_nets_from(K, full)
    S_core = S_head & S_key

    # 5) 写标签（映射：真实名优先 + *_LUT 后备 + 去重）
    label = {idx: 0 for idx in ordered_idx}
    used_full_names = set()
    hits = []
    def note(q,u,idx):
        hits.append({"query": q, "used_full": u, "idx": int(idx)})

    for nm in S_core:
        idx, used = map_one_index_strict_with_lut_fallback(nm, full, name2idx, used_full_names)
        if idx is not None:
            label[idx] = 1
            note(nm, used, idx)

    # 锥头本身置 1
    idx, used = map_one_index_strict_with_lut_fallback(used_head, full, name2idx, used_full_names)
    if idx is not None:
        label[idx] = 1
        note(used_head, used, idx)

    # 6) 输出
    with open(LABEL_TXT, "w", encoding="utf-8") as f:
        for idx in ordered_idx:
            f.write(f"{label[idx]}\n")
    with open(LABEL_JSON, "w", encoding="utf-8") as f:
        json.dump({str(idx): int(label[idx]) for idx in ordered_idx}, f, indent=2, ensure_ascii=False)
    with open(HITS_LOG, "w", encoding="utf-8") as f:
        json.dump({
            "head_candidate": head_candidate,
            "head_final": used_head,
            "head_reason": head_reason,
            "keys_core": sorted(list(K)),
            "stats": {
                "S_head": len(S_head),
                "S_key": len(S_key),
                "L_core": int(sum(label.values())),
                "total_nodes": len(ordered_idx),
            },
            "hits": hits[:1000]
        }, f, indent=2, ensure_ascii=False)

    print("[OK] 核心标签已生成：")
    print(" ", LABEL_TXT)
    print(" ", LABEL_JSON)
    print(" ", HITS_LOG)
    print("stats:", {"S_head":len(S_head), "S_key":len(S_key), "L_core":sum(label.values())})

if __name__ == "__main__":
    main()
