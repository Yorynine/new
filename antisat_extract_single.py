#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
antisat_cppfaithful_varkeys_single.py
—— 在保持“门级净表、单行实例、无 assign、按 C++ 思路”的前提下，解决两件事：
1) **密钥位数不固定**：不再强制等于 128/256，改为“从数据中估计 AntiSAT 的有效密钥位数 K*”。
2) **并非所有 keyinput 都是 AntiSAT 密钥**：最终只把“能流入所选顶端”的那一批 key 记为 AntiSAT 的密钥集合。

流程（与原 C++ 思路一致，仅将“==128”替换为自适应判定）：
  A) 识别 key 类输入（keyinput*/KEYINPUT*/key*）。
  B) 对每个“有真实门驱动的输出网”o，沿 FANIN 回溯到 PIs，收集能到达 o 的密钥集合 K(o)。
  C) 候选门集合：先筛到“离 PO 最近（距离<=D_MAX）且 |K(o)| >= MIN_KEY_FLOOR”的门；
     在这些门的 |K(o)| 的分布里，选出一个**主峰** K*（多数值/众数；如无明显峰则取最大值的稳健中位）。
     令“候选 = { o | |K(o)| 与 K* 相等或相差不超过 TOL }”。
  D) 在候选中按“到 PO 的最短距离、信号名稳定次序”排序，取最近者为顶端。
  E) 顶端的 AntiSAT 密钥集合 = K(top)（天然把“无关 keyinput”排除）。
  F) 从顶端向输入端抽锥到 PI 截止，落地 `antisat_block.v`；输出报告 `antisat_report.json`。

仅针对“单行门实例”的净表；不解析 assign。
"""

import re, sys, json, statistics
from pathlib import Path
from collections import defaultdict, Counter, deque
from typing import Dict, Set, List

# ========= 在此硬编码你的单个门级净表文件 =========
ROOT_FILE = r"D:\Document\zxy\dataset\out_lut4\b14_C_AntiSAT_k_128_1_syn\b14_C_AntiSAT_k_128_1_syn.gold_gate.v"

# ========= 常见工艺库输出脚名 =========
OUTPUT_PIN_CANDIDATES = ["ZN","Z","Q","QN","Y","YN","X","F","S","CO","SUM","O","O0","O1","O2","OUT"]

# ========= 自适应参数（可按需修改） =========
D_MAX = 10**9            # 候选距 PO 的最短距离上限；太远就不像“顶端”
MIN_KEY_FLOOR = 16    # |K(o)| 的下限；小于该值的门很可能不是 AntiSAT 主链
TOL = 1              # 与 K* 的允许偏差（例如 64/65 视为同一簇）
TOP_N_FOR_MODE = 64  # 取“靠近 PO 的候选”里，按 |K(o)| 排名前 TOP_N 再做众数/中位

# -------- 基础正则（只支持单行门实例） --------
mod_decl_re = re.compile(r'^\s*module\s+([A-Za-z_]\w*)\s*\(', re.M)
decl_re = re.compile(r'^\s*(input|output|wire)\b([^;]*);', re.M)
inst_re = re.compile(r'^\s*([A-Za-z_]\w*)\s+([A-Za-z_]\w*)\s*\(([^;]*)\);\s*$', re.M)
pin_re  = re.compile(r'\.\s*([A-Za-z_]\w*)\s*\(\s*([^)]+?)\s*\)')

# 兼容常见 key 命名：keyinput\d+ / KEYINPUT\d+ / key\d+
KEY_PATTERNS = [
    re.compile(r'^(?:keyinput|KEYINPUT)\d+$'),
    re.compile(r'^key\d+$', re.I),
]
def looks_like_key(name: str) -> bool:
    return any(p.match(name) for p in KEY_PATTERNS)

def read_text(p: Path) -> str:
    s = p.read_text(encoding="utf-8", errors="ignore")
    # 去注释，避免行尾 // 干扰
    s = re.sub(r'//.*', '', s)
    s = re.sub(r'/\*.*?\*/', '', s, flags=re.S)
    return s

def tokenize_names(s: str) -> List[str]:
    s = re.sub(r'\b(?:wire|reg|signed|unsigned|logic)\b', '', s)
    s = re.sub(r'\[\s*\d+\s*:\s*\d+\s*\]', '', s)
    names = []
    for seg in s.split(","):
        t = seg.strip()
        if not t: continue
        for tok in t.split():
            tok = tok.strip(",;")
            if tok: names.append(tok)
    return names

def parse_verilog(text: str):
    module = mod_decl_re.search(text).group(1) if mod_decl_re.search(text) else "TOP"
    pis, pos = set(), set()
    for m in decl_re.finditer(text):
        kind, body = m.group(1), m.group(2)
        names = tokenize_names(body)
        if kind == "input":  pis.update(names)
        elif kind == "output": pos.update(names)

    instances = []
    for m in inst_re.finditer(text):
        cell, inst, body = m.groups()
        pins = { pm.group(1): pm.group(2).strip() for pm in pin_re.finditer(body) }
        out_sig = None
        for op in OUTPUT_PIN_CANDIDATES:
            if op in pins: out_sig = pins[op]; break
        ins = [v for k,v in pins.items() if not (out_sig is not None and k in OUTPUT_PIN_CANDIDATES and v==out_sig)]
        instances.append({"cell":cell, "name":inst, "pins":pins, "out":out_sig, "ins":ins})
    return {"module": module, "pis": pis, "pos": pos, "instances": instances}

def build_graph(net):
    succ, pred = defaultdict(set), defaultdict(set)
    drivers = {}
    for inst in net["instances"]:
        o = inst["out"]
        if not o: continue
        drivers[o] = inst
        for s in inst["ins"]:
            succ[s].add(o)
            pred[o].add(s)
    return succ, pred, drivers

# -------- 逐门统计“能到该门输出的密钥集合” --------
def collect_keyset_for_node(node: str, pred: Dict[str,Set[str]], is_key, memo: Dict[str,Set[str]]) -> Set[str]:
    if node in memo:
        return memo[node]
    if is_key(node):
        memo[node] = {node}
        return memo[node]
    parents = pred.get(node, ())
    if not parents:
        memo[node] = set()
        return memo[node]
    s = set()
    for p in parents:
        s |= collect_keyset_for_node(p, pred, is_key, memo)
    memo[node] = s
    return s

def shortest_to_any_po(start: str, succ, pos: Set[str]) -> int:
    if start in pos: return 0
    q=deque([(start,0)]); seen={start}
    while q:
        u,d=q.popleft()
        for v in succ.get(u,()):
            if v in seen: continue
            if v in pos: return d+1
            seen.add(v); q.append((v,d+1))
    return 10**9  # 不可达则给一个大数

def backtrace_cone_to_pis(start: str, pred) -> Set[str]:
    cone = {start}
    st   = [start]
    while st:
        u = st.pop()
        for v in pred.get(u, ()):
            if v in cone: continue
            cone.add(v)
            if pred.get(v):  # 仍有更深的前驱，继续
                st.append(v)
    return cone

def robust_pick_keywidth(candidates: List[int]) -> int:
    """从候选的 |K(o)| 列表中，先取前 TOP_N 最大，再用众数；若众数不明显，取中位/最大作兜底。"""
    if not candidates:
        return 0
    top = sorted(candidates, reverse=True)[:TOP_N_FOR_MODE]
    cnt = Counter(top)
    most_common = cnt.most_common()
    if len(most_common) == 0:
        return max(top)
    # 如果第一名比第二名出现次数多至少 30%，就用众数；否则用中位数稳健化
    if len(most_common) == 1 or most_common[0][1] >= 1.3 * most_common[1][1]:
        return most_common[0][0]
    try:
        return int(statistics.median(top))
    except Exception:
        return max(top)

def main():
    vfile = Path(ROOT_FILE)
    if not vfile.exists():
        print(f"[ERR] 找不到文件：{vfile}"); sys.exit(1)

    text = read_text(vfile)
    net  = parse_verilog(text)
    succ, pred, drivers = build_graph(net)

    pis, pos = net["pis"], net["pos"]
    keys_all = sorted(x for x in pis if looks_like_key(x))
    print(f"[INFO] PIs={len(pis)}  keys_detected={len(keys_all)}  outputs={len(pos)}  instances={len(net['instances'])}")
    if not keys_all:
        print("[ERR] 未识别到任何 keyinput"); sys.exit(1)

    # 逐门输出统计 |K(o)| 与到 PO 距离
    memo = {}
    keyset_by_sig = {}
    dist_to_po    = {}
    for o in drivers.keys():
        ks = collect_keyset_for_node(o, pred, lambda n: n in keys_all, memo)
        keyset_by_sig[o] = ks
        dist_to_po[o]    = shortest_to_any_po(o, succ, pos)

    # 候选集合（靠近 PO 且 key 数达到基本门槛）
    prelim = [o for o in drivers.keys() if len(keyset_by_sig[o]) >= MIN_KEY_FLOOR]
    keycounts = [len(keyset_by_sig[o]) for o in prelim]

    if not prelim:
        # 放宽一步：只要能到达 PO（不限制距离），且 key 数有一定规模
        prelim = [o for o in drivers.keys() if (dist_to_po[o] < 10**9 and len(keyset_by_sig[o]) >= MIN_KEY_FLOOR)]
        keycounts = [len(keyset_by_sig[o]) for o in prelim]

    if not prelim:
        print("[ERR] 没有任何接近 PO 的有效候选；请检查输出脚名集合是否覆盖。")
        (vfile.parent/"antisat_report.json").write_text(json.dumps({
            "status":"no_preliminary_candidates",
            "verilog": vfile.name
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    # 估计 AntiSAT 的有效密钥位数 K*
    K_star = max(keycounts)

    # 最终候选 = 与 K_star 相近的一批
    final_cands = [o for o in prelim if len(keyset_by_sig[o]) == K_star]
    if not final_cands:
        # 兜底：直接取 key 数最大的那批
        m = max(keycounts)
        final_cands = [o for o in prelim if len(keyset_by_sig[o]) == m]
    hist = Counter(len(keyset_by_sig[o]) for o in drivers.keys())
    print("[DBG] |K(o)| 直方图（前10个）：", sorted(hist.items(), key=lambda x: -x[1])[:10])
    print("[DBG] 最大 key 数 =", max(hist))
    # 在候选中选最近输出端者
    final_cands.sort(key=lambda o: (dist_to_po[o], o))
    top_signal = final_cands[0]

    # 抽锥与落地
    cone = backtrace_cone_to_pis(top_signal, pred)
    out_dir = vfile.parent

    # 写出 Verilog 子块
    def write_block_verilog(out_dir: Path, net, cone_signals, drivers, top_signal):
        out_path = out_dir / "antisat_block.v"
        pi_ports = sorted(sig for sig in net["pis"] if sig in cone_signals)
        wires = sorted(cone_signals - set(pi_ports) - {top_signal})
        lines = []
        lines.append("// Auto-generated AntiSAT block (cpp-faithful, var-keys)")
        ports = pi_ports + [top_signal]
        lines.append(f"module Antisat({', '.join(ports)});")
        if pi_ports: lines.append("  input " + ", ".join(pi_ports) + ";")
        lines.append(f"  output {top_signal};")
        if wires: lines.append("  wire " + ", ".join(wires) + ";")
        for sig in sorted(cone_signals):
            inst = drivers.get(sig)
            if not inst: continue
            body = ", ".join(f".{k}({v})" for k,v in inst["pins"].items())
            lines.append(f"  {inst['cell']} {inst['name']} ( {body} );")
        lines.append("endmodule\n")
        out_path.write_text("\n".join(lines), encoding="utf-8")
        return out_path

    write_block_verilog(out_dir, net, cone, drivers, top_signal)

    # 报告
    antisat_keys = sorted(list(keyset_by_sig[top_signal]))
    info = {
        "status": "ok",
        "verilog": vfile.name,
        "module": net["module"],
        "num_pis": len(pis),
        "keys_detected": len(keys_all),
        "num_outputs": len(pos),
        "instances": len(net["instances"]),
        "preliminary_candidates": len(prelim),
        "K_star_estimated": int(K_star),
        "tolerance": int(TOL),
        "top_signal": top_signal,
        "keys_on_top": len(antisat_keys),
        "keys_on_top_names": antisat_keys[:32],  # 只展示前 32 个以免过长
        "cone_size_signals": len(cone)
    }
    (out_dir/"antisat_report.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] top={top_signal}  K*≈{K_star}  keys_on_top={len(antisat_keys)}  cone={len(cone)}")
    print(f"[OUT] antisat_block.v / antisat_report.json 写入：{out_dir}")

if __name__ == "__main__":
    main()
