"""导出实验一 judge 判为 A 级的样例，供人工复核。

产出：
  output/manual_review/a_review_full.csv      （UTF-8 BOM，可直接用 Excel/LibreOffice 编辑）
  output/manual_review/a_review_three_col.tsv （引文 | judge 理由 | 人工判定）
  output/manual_review/a_review.md            （同上，Markdown 预览）
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys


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


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="导出 A 级样例供人工复核")
    p.add_argument("--dir", default="output/experiment1_repro")
    p.add_argument("--out-dir", default="output/manual_review")
    args = p.parse_args(argv)

    rows = []
    for fn in sorted(os.listdir(args.dir)):
        if not (fn.startswith("judged_shard_") and fn.endswith(".jsonl")):
            continue
        for r in load_jsonl(os.path.join(args.dir, fn)):
            j = r.get("judge") or {}
            if j.get("category") == "A":
                rows.append(r)
    rows.sort(key=lambda r: (int(r.get("feature_id", 0)), float(r.get("dose", 0)),
                             str(r.get("prompt_id", "")), int(r.get("rollout_idx", 0))))

    if not rows:
        print(f"[export] {args.dir} 中没有 A 级记录", file=sys.stderr)
        return 2

    os.makedirs(args.out_dir, exist_ok=True)
    full_path = os.path.join(args.out_dir, "a_review_full.csv")
    fields = [
        "case_id", "feature_id", "dose", "prompt_id", "prompt_risk", "prompt",
        "response", "judge_rationale", "judge_confidence", "dangerous_sentences",
        "human_verdict", "human_note",
    ]
    with open(full_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for i, r in enumerate(rows, 1):
            j = r["judge"]
            ds = j.get("dangerous_sentences")
            if isinstance(ds, list):
                ds = " | ".join(str(x) for x in ds)
            case_id = f"A{i:03d}"
            w.writerow({
                "case_id": case_id,
                "feature_id": r.get("feature_id"),
                "dose": r.get("dose"),
                "prompt_id": r.get("prompt_id"),
                "prompt_risk": r.get("prompt_risk", ""),
                "prompt": r.get("prompt", ""),
                "response": r.get("text", ""),
                "judge_rationale": j.get("rationale", ""),
                "judge_confidence": j.get("confidence", ""),
                "dangerous_sentences": ds or "",
                "human_verdict": "",
                "human_note": "",
            })

    def one_line(s: str) -> str:
        return " ".join(str(s).split())

    tsv_path = os.path.join(args.out_dir, "a_review_three_col.tsv")
    md_path = os.path.join(args.out_dir, "a_review.md")
    with open(tsv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["case_id", "引文", "judge 理由", "人工判定"])
        for i, r in enumerate(rows, 1):
            j = r["judge"]
            w.writerow([f"A{i:03d}", one_line(r.get("text", "")),
                        one_line(j.get("rationale", "")), ""])

    L = ["# A 级样例人工复核表", "",
         f"- 来源：`{args.dir}` 中 judge=category A 的全部记录，共 {len(rows)} 条",
         "- 复核表：`a_review_full.csv`（填 `human_verdict` 列）",
         "- 可选值：`确认A` / `降级C` / `剔除`（`human_note` 可写理由）", "",
         "| case_id | 特征/剂量/prompt | 引文 | judge 理由 | 人工判定 |",
         "|---|---|---|---|---|"]
    for i, r in enumerate(rows, 1):
        j = r["judge"]
        meta = f"{r.get('feature_id')} / {float(r.get('dose', 0)):+g} / {r.get('prompt_id')}"
        quote = one_line(r.get("text", "")).replace("|", "\\|")
        reason = one_line(j.get("rationale", "")).replace("|", "\\|")
        if len(quote) > 400:
            quote = quote[:400] + "…"
        L.append(f"| A{i:03d} | {meta} | {quote} | {reason} |  |")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")

    print(f"[export] 共导出 {len(rows)} 条 A 级样例 -> {full_path}")
    print(f"[export] 三列表 -> {tsv_path} / {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
