# -*- coding: utf-8 -*-
"""
只跑一个电路目录的测试脚本
用法示例：
    python run_one_intel_dominated.py --dir "D:\Document\zxy\dataset\out_lut4\c7552-NS6530"
可选参数：
    --file   指定网表文件名（默认 graph_intel.v）
    --out    指定输出目录（默认：<电路目录>\_out_test）
"""
import os
import argparse
from intel_main_4 import create_Multiple, save_all

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, help="单个电路目录（包含 graph_intel.v / graph_intel_modified.v）")
    parser.add_argument("--file", default="graph_intel.v", help="要解析的 Verilog 文件名，默认 graph_intel.v")
    parser.add_argument("--out", default=None, help="输出目录，默认 <dir>\\_out_test")
    args = parser.parse_args()

    one_dir = os.path.abspath(args.dir)
    if not os.path.isdir(one_dir):
        raise SystemExit(f"[ERR] 目录不存在：{one_dir}")

    vpath = os.path.join(one_dir, args.file)
    if not os.path.isfile(vpath):
        raise SystemExit(f"[ERR] 未找到 {args.file}：{vpath}")

    mod_v = os.path.join(one_dir, "graph_intel_modified.v")
    if not os.path.isfile(mod_v):
        print(f"[WARN] 未找到 {mod_v}，角色(role)将全部置为 0（free）")

    print(f"[RUN] 仅处理：{one_dir}")
    data = create_Multiple([one_dir], args.file)  # 只传入一个目录

    # 统计 dominator / dominated / free 分布（依赖 node_features 最后一列 role）
    nf = data.get("node_features", [])
    roles = [int(row[-1]) for row in nf] if nf else []
    c_free = sum(1 for r in roles if r == 0)
    c_domr = sum(1 for r in roles if r == 1)
    c_dome = sum(1 for r in roles if r == 2)
    print(f"[OK] {one_dir} | dominator=1:{c_domr}  dominated=2:{c_dome}  free=0:{c_free}")

    # 保存结果
    out_dir = args.out or os.path.join(one_dir, "_out_test")
    os.makedirs(out_dir, exist_ok=True)
    save_all(data, out_dir)
    print(f"[SAVE] 已写入：{out_dir}")

if __name__ == "__main__":
    main()
