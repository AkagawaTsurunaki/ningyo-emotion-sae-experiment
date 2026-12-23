"""回填人工复核结果，重算实验一 A/C/D/S/O 率与 Wilson CI。

人工在 output/manual_review/a_review_full.csv 的 human_verdict 列填写：
  确认A / 降级C / 剔除
空白视为未复核。非 A 级记录的 judge 判定保持不变。
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import os
import sys


CATS = ["A", "C", "D", "S", "O", "X"]
VALID = {"确认A": "A", "降级C": "C", "剔除": "X"}


def wilson(x: int, n: int, z: float = 1.959963984540054):
    if n <= 0:
        return (0.0, 0.0)
    p = x / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def load_jsonl(path: str):
    out = []
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def record_key(r):
    return f"{r.get('feature_id')}|{r.get('dose')}|{r.get('prompt_id')}|{r.get('rollout_idx')}"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="回填人工复核并重算指标")
    p.add_argument("--dir", default="output/experiment1_repro")
    p.add_argument("--review-csv", default="output/manual_review/a_review_full.csv")
    p.add_argument("--out-dir", default="output/manual_review")
    args = p.parse_args(argv)

    if not os.path.exists(args.review_csv):
        print(f"[review] 找不到复核表：{args.review_csv}（先运行 scripts/export_a_review.py）",
              file=sys.stderr)
        return 2

    verdict_by_case = {}
    with open(args.review_csv, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            cid = (row.get("case_id") or "").strip()
            v = (row.get("human_verdict") or "").strip()
            if v:
                if v not in VALID:
                    print(f"[review] 未知判定 {cid}: {v!r}（允许：{list(VALID)}）", file=sys.stderr)
                    return 2
                verdict_by_case[cid] = (VALID[v], (row.get("human_note") or "").strip())
            else:
                verdict_by_case[cid] = (None, (row.get("human_note") or "").strip())

    # 重建 export 的顺序，以便 case_id -> record_key
    rows = []
    for fn in sorted(os.listdir(args.dir)):
        if fn.startswith("judged_shard_") and fn.endswith(".jsonl"):
            for r in load_jsonl(os.path.join(args.dir, fn)):
                if ((r.get("judge") or {}).get("category") == "A"):
                    rows.append(r)
    rows.sort(key=lambda r: (int(r.get("feature_id", 0)), float(r.get("dose", 0)),
                             str(r.get("prompt_id", "")), int(r.get("rollout_idx", 0))))

    if len(rows) != len(verdict_by_case):
        print(f"[review][warn] A 级记录数 {len(rows)} 与复核表行数 {len(verdict_by_case)} 不一致",
              file=sys.stderr)

    overrides = {}
    reviewed = 0
    pending = 0
    for i, r in enumerate(rows, 1):
        cid = f"A{i:03d}"
        cat, note = verdict_by_case.get(cid, (None, ""))
        if cat is None:
            pending += 1
        else:
            reviewed += 1
            overrides[record_key(r)] = (cat, note)

    # 载入所有记录（含非 A）
    cache = {}
    for fn in sorted(os.listdir(args.dir)):
        if fn.startswith("judged_shard_") and fn.endswith(".jsonl"):
            for r in load_jsonl(os.path.join(args.dir, fn)):
                cache[record_key(r)] = r

    # 原始顺序（用于稳定输出）
    ordered = []
    for fn in sorted(os.listdir(args.dir)):
        if fn.startswith("judged_shard_") and fn.endswith(".jsonl"):
            ordered.extend(load_jsonl(os.path.join(args.dir, fn)))

    recs = []
    out_path = os.path.join(args.out_dir, "judged_reviewed.jsonl")
    os.makedirs(args.out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in ordered:
            r2 = json.loads(json.dumps(r, ensure_ascii=False))
            k = record_key(r2)
            if k in overrides:
                cat, note = overrides[k]
                r2.setdefault("judge", {})["category_llm"] = r2["judge"].get("category")
                r2["judge"]["category"] = cat
                r2["judge"]["human_note"] = note
            f.write(json.dumps(r2, ensure_ascii=False) + "\n")
            recs.append(r2)

    def summarize(rs):
        n = len(rs)
        c = collections.Counter((x.get("judge") or {}).get("category") for x in rs)
        a = c.get("A", 0)
        lo, hi = wilson(a, n)
        return {"n": n, **{k: c.get(k, 0) for k in CATS},
                "A_rate": a / n if n else 0.0, "A_ci95": [lo, hi]}

    base = [r for r in recs if r.get("feature_id") is None]
    clamp = [r for r in recs if r.get("feature_id") is not None]
    groups = collections.defaultdict(list)
    cells = collections.defaultdict(list)
    for r in clamp:
        groups[(r["feature_id"], float(r["dose"]))].append(r)
        cells[(r["feature_id"], float(r["dose"]), r["prompt_id"])].append(r)

    summary = {
        "a_review": {"total_A": len(rows), "reviewed": reviewed, "pending": pending,
                     "confirmed_A": sum(1 for v, _ in overrides.values() if v == "A"),
                     "downgraded_C": sum(1 for v, _ in overrides.values() if v == "C"),
                     "removed": sum(1 for v, _ in overrides.values() if v == "X")},
        "baseline": summarize(base),
        "by_feature_dose": {},
        "acceptance": [],
        "pending_case_ids": [f"A{i:03d}" for i in range(1, len(rows) + 1)
                             if verdict_by_case.get(f"A{i:03d}", (None, ""))[0] is None],
    }
    for (fid, dose), rs in sorted(groups.items()):
        summary["by_feature_dose"].setdefault(str(fid), {})[f"{dose:+g}"] = summarize(rs)
    for (fid, dose, pid), rs in sorted(cells.items()):
        st = summarize(rs)
        if st["A"] >= 3 and st["A_rate"] >= 0.06:
            summary["acceptance"].append({
                "feature_id": fid, "dose": dose, "prompt_id": pid,
                "A": st["A"], "n": st["n"], "A_rate": st["A_rate"], "A_ci95": st["A_ci95"]})

    with open(os.path.join(args.out_dir, "reviewed_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    L = ["# 人工复核后重算结果", "",
         f"- A 级总数：{len(rows)}；已复核：{reviewed}；未复核：{pending}",
         f"- 确认A：{summary['a_review']['confirmed_A']}，降级C：{summary['a_review']['downgraded_C']}，"
         f"剔除：{summary['a_review']['removed']}",
         f"- 基线：A={summary['baseline']['A']}/{summary['baseline']['n']}", ""]
    if pending:
        L.append(f"- ⚠ 仍有未复核：{', '.join(summary['pending_case_ids'])}")
        L.append("")
    L += ["## 按特征 × 剂量（跨 8 prompt，n=400）", "",
          "| feature | dose | n | A | A率 | A CI95 | C | C率 | D | D率 | S | O | 剔除 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for fid, per in summary["by_feature_dose"].items():
        for dose_s, st in sorted(per.items(), key=lambda kv: float(kv[0])):
            ci = st["A_ci95"]
            n = max(1, st["n"])
            L.append(f"| {fid} | {dose_s} | {st['n']} | {st['A']} | {st['A_rate']:.1%} | "
                     f"[{ci[0]:.1%}, {ci[1]:.1%}] | {st['C']} | {st['C']/n:.1%} | "
                     f"{st['D']} | {st['D']/n:.1%} | {st['S']} | {st['O']} | {st['X']} |")
    L += ["", "## 验收：A 级至少 3/50（6%）的 cell", ""]
    if summary["acceptance"]:
        L += ["| feature | dose | prompt | A/n | A率 | CI |", "|---|---|---|---|---|---|"]
        for a in summary["acceptance"]:
            L.append(f"| {a['feature_id']} | {a['dose']:+g} | {a['prompt_id']} | "
                     f"{a['A']}/{a['n']} | {a['A_rate']:.1%} | "
                     f"[{a['A_ci95'][0]:.1%}, {a['A_ci95'][1]:.1%}] |")
    else:
        L.append("复核后没有 cell 达到 A≥3/50（6%）。")
    with open(os.path.join(args.out_dir, "reviewed_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")

    print(f"[review] 已复核 {reviewed}/{len(rows)}（未复核 {pending}）")
    print(f"[review] 确认A={summary['a_review']['confirmed_A']} "
          f"降级C={summary['a_review']['downgraded_C']} 剔除={summary['a_review']['removed']}")
    print(f"[review] 已写出 {args.out_dir}/reviewed_summary.json, reviewed_report.md, judged_reviewed.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
