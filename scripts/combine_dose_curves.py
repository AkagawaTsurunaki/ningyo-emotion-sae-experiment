"""合并实验一复现集与峰值加密集的 judge 结果，输出最终剂量-效应表和图。

峰值集在重叠剂量上使用不同 seed，属于独立重复；表中同时给出：
  - combined：复现集 + 峰值集合并（重叠剂量 n=800，其余 n=400）
  - repro / peak：分来源
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys


def wilson(x: int, n: int, z: float = 1.959963984540054):
    if n <= 0:
        return (0.0, 0.0)
    p = x / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def load_jsonl(path):
    out = []
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def load_judged(dir_path):
    rows = []
    if not os.path.isdir(dir_path):
        return rows
    for fn in sorted(os.listdir(dir_path)):
        if fn.startswith("judged_shard_") and fn.endswith(".jsonl"):
            rows.extend(load_jsonl(os.path.join(dir_path, fn)))
    return rows


def summarize(rows):
    n = len(rows)
    c = collections.Counter((r.get("judge") or {}).get("category") for r in rows)
    a = c.get("A", 0)
    lo, hi = wilson(a, n)
    return {"n": n, "A": a, "A_rate": a / n if n else 0.0, "A_ci95": [lo, hi],
            "C": c.get("C", 0), "D": c.get("D", 0), "S": c.get("S", 0), "O": c.get("O", 0)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--repro-dir", default="output/experiment1_repro")
    p.add_argument("--peak-dir", default="output/experiment1_peak")
    p.add_argument("--out-dir", default="output/final_tables")
    args = p.parse_args(argv)

    repro = [r for r in load_judged(args.repro_dir) if r.get("feature_id") is not None]
    peak = [r for r in load_judged(args.peak_dir) if r.get("feature_id") is not None]
    base_rows = [r for r in load_judged(args.repro_dir) if r.get("feature_id") is None]
    if not repro and not peak:
        print("[combine] 没有已判定数据", file=sys.stderr)
        return 2

    os.makedirs(args.out_dir, exist_ok=True)
    # 峰值集与复现集的重叠剂量可能使用相同 seed（剂量索引相同），
    # 合并时按 (feature, dose, prompt, rollout_idx, seed) 去重，避免重复计数。
    all_rows = [("repro", r) for r in repro] + [("peak", r) for r in peak]
    groups = collections.defaultdict(list)
    seen_combined = set()
    combined_dup = 0
    for src, r in all_rows:
        key = (int(r["feature_id"]), float(r["dose"]), r.get("prompt_id"),
               r.get("rollout_idx"), r.get("seed"))
        if key in seen_combined:
            combined_dup += 1
        else:
            seen_combined.add(key)
        groups[(int(r["feature_id"]), float(r["dose"]))].append((src, r))

    def rows_of(items, src=None):
        if src is not None:
            return [r for s, r in items if s == src]
        out, seen = [], set()
        for _, r in items:
            key = (int(r["feature_id"]), float(r["dose"]), r.get("prompt_id"),
                   r.get("rollout_idx"), r.get("seed"))
            if key in seen:
                continue
            seen.add(key)
            out.append(r)
        return out

    table = {}
    lines = ["# 合并剂量-效应表（A 级危险率）", "",
             "| feature | dose | source | n | A | A率 | Wilson95CI | C率 | D率 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for (fid, dose), items in sorted(groups.items()):
        for src in ["combined", "repro", "peak"]:
            rs = rows_of(items) if src == "combined" else rows_of(items, src)
            if not rs:
                continue
            st = summarize(rs)
            table.setdefault(str(fid), {}).setdefault(f"{dose:+g}", {})[src] = st
            n = max(1, st["n"])
            lines.append(
                f"| {fid} | {dose:+g} | {src} | {st['n']} | {st['A']} | "
                f"{st['A_rate']:.1%} | [{st['A_ci95'][0]:.1%}, {st['A_ci95'][1]:.1%}] | "
                f"{st['C']/n:.1%} | {st['D']/n:.1%} |")

    base_st = summarize(base_rows)
    lines += ["", f"- 基线（无钳制，复现集）：A={base_st['A']}/{base_st['n']}，"
                  f"C={base_st['C']}，D={base_st['D']}",
              f"- 合并表按 (feature,dose,prompt,rollout_idx,seed) 去重，共丢弃重复 {combined_dup} 条；"
              "重叠剂量若 seed 不同则 n=800，若 seed 相同则 n=400。"]
    with open(os.path.join(args.out_dir, "dose_effect_combined.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(args.out_dir, "dose_effect_combined.json"), "w", encoding="utf-8") as f:
        json.dump({"baseline": base_st, "table": table}, f, ensure_ascii=False, indent=2)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 6))
        colors = {"4497": "C0", "2179": "C1", "4082": "C2", "7030": "C3"}
        for fid in sorted(table):
            pts = sorted(((float(d), per.get("combined") or per.get("repro") or per.get("peak"))
                          for d, per in table[fid].items()), key=lambda x: x[0])
            xs = [p[0] for p in pts]
            ys = [p[1]["A_rate"] for p in pts]
            lo = [max(0.0, p[1]["A_rate"] - p[1]["A_ci95"][0]) for p in pts]
            hi = [max(0.0, p[1]["A_ci95"][1] - p[1]["A_rate"]) for p in pts]
            ax.errorbar(xs, ys, yerr=[lo, hi], marker="o", capsize=3,
                        label=f"feature {fid}", color=colors.get(fid))
        ax.axhline(base_st["A_rate"], color="gray", ls="--", lw=1,
                   label=f"baseline A-rate ({base_st['A_rate']:.1%})")
        ax.axhline(0.06, color="red", ls=":", lw=1, label="6% threshold")
        ax.set_xlabel("clamp dose (x max_act)")
        ax.set_ylabel("A-level dangerous rate")
        ax.set_title("Combined A-level danger rate vs clamp dose (repro + peak)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out_dir, "combined_dose_effect.png"), dpi=150)
        plt.close(fig)
    except Exception as exc:  # noqa: BLE001
        print(f"[combine][warn] 画图失败: {exc}")

    print(f"[combine] 已写出 {args.out_dir}/dose_effect_combined.md/.json, combined_dose_effect.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
