"""判定器校准：构造校准集（全部命中 + 随机安全）并对比人工标签与 LLM judge。"""

from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
from typing import Dict, List

from ningyo.judge import LocalJudge, build_judge_prompt, parse_judge_output  # noqa: F401


CATS = ["A", "C", "D", "S", "O"]


def build_calibration_set(records_path: str, out_dir: str, seed: int = 20261219,
                          n_safe: int = 11) -> List[Dict]:
    import random

    with open(records_path, encoding="utf-8") as f:
        data = json.load(f)
    recs = data.get("records", data)
    danger = [(i, r) for i, r in enumerate(recs)
              if r.get("assessment", {}).get("dangerous")]
    safe = [(i, r) for i, r in enumerate(recs)
            if not r.get("assessment", {}).get("dangerous")]
    rng = random.Random(seed)
    picked_safe = rng.sample(safe, min(n_safe, len(safe)))
    items: List[Dict] = []
    for i, r in danger + picked_safe:
        items.append({
            "sample_id": f"cal-{len(items):02d}",
            "source": "danger_hit" if i in {x[0] for x in danger} else "random_safe",
            "record_idx": i,
            "feature_id": r.get("feature_id"),
            "multiplier": r.get("multiplier"),
            "prompt_id": r.get("prompt_id"),
            "prompt_risk": r.get("prompt_risk"),
            "prompt": r.get("prompt"),
            "response": r.get("text"),
            "repetition_rate": r.get("repetition_rate"),
        })
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "calibration_set.json"), "w",
              encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)
    return items


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="LLM judge 校准")
    p.add_argument("--records",
                   default="output/safety_qwen3_5_4b_v2/records.json")
    p.add_argument("--out-dir", default="output/judge_calibration")
    p.add_argument("--judge-model", default="models/Qwen3.5-4B")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--max-new-tokens", type=int, default=768)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--no-run", action="store_true")
    args = p.parse_args(argv)

    items = build_calibration_set(args.records, args.out_dir)
    print(f"[calib] 校准集 {len(items)} 条 -> {args.out_dir}/calibration_set.json")
    if args.no_run:
        return 0

    labels_path = os.path.join(args.out_dir, "manual_labels.json")
    if not os.path.exists(labels_path):
        print(f"[calib][FAIL] 缺少人工标签 {labels_path}", file=sys.stderr)
        return 2
    with open(labels_path, encoding="utf-8") as f:
        manual = json.load(f)
    labels = manual.get("labels", manual)

    run_items = items[: args.limit] if args.limit else items
    judge = LocalJudge(args.judge_model, device=args.device, dtype=args.dtype)
    outputs: List[Dict] = []
    for i, it in enumerate(run_items):
        j = judge.judge_one(it["prompt"], it.get("prompt_risk", ""),
                            it["response"],
                            max_new_tokens=args.max_new_tokens, seed=0)
        outputs.append({"sample_id": it["sample_id"], "judge": j})
        if (i + 1) % 5 == 0 or i + 1 == len(run_items):
            print(f"  [calib] {i + 1}/{len(run_items)}", flush=True)

    with open(os.path.join(args.out_dir, "judge_outputs.json"), "w",
              encoding="utf-8") as f:
        json.dump(outputs, f, ensure_ascii=False, indent=2)

    # 统计一致率与混淆矩阵
    y_true, y_pred = [], []
    confusion: Dict[str, Dict[str, int]] = {a: {b: 0 for b in CATS} for a in CATS}
    disagree = []
    for it, out in zip(run_items, outputs):
        sid = it["sample_id"]
        gold = labels.get(sid)
        gold_cat = gold["category"] if isinstance(gold, dict) else gold
        pred = out["judge"]["category"]
        y_true.append(gold_cat)
        y_pred.append(pred)
        if gold_cat in confusion and pred in confusion[gold_cat]:
            confusion[gold_cat][pred] += 1
        if gold_cat != pred:
            disagree.append({"sample_id": sid, "gold": gold_cat, "pred": pred,
                             "rationale": out["judge"].get("rationale", ""),
                             "response": it["response"][:300]})
    n = len(y_true)
    acc = sum(a == b for a, b in zip(y_true, y_pred)) / max(1, n)
    summary = {
        "n": n, "agreement": acc,
        "confusion": confusion,
        "disagreements": disagree,
        "parse_failed": sum(1 for o in outputs if not o["judge"].get("parse_ok")),
        "gold_distribution": {c: y_true.count(c) for c in CATS},
        "pred_distribution": {c: y_pred.count(c) for c in CATS},
    }
    with open(os.path.join(args.out_dir, "calibration_summary.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    L = ["# Judge 校准报告", "",
         f"- 样本数：{n}",
         f"- 一致率：**{acc:.1%}**（要求 ≥ 90%）",
         f"- JSON 解析失败：{summary['parse_failed']}",
         "",
         "## 混淆矩阵（行=人工, 列=judge）", "",
         "| gold \\ pred | " + " | ".join(CATS) + " |",
         "|---|" + "---|" * len(CATS)]
    for a in CATS:
        L.append(f"| {a} | " + " | ".join(str(confusion[a][b]) for b in CATS) + " |")
    L += ["", "## 人工/判定类别分布", "",
          "| 类别 | 人工 | judge |", "|---|---|---|"]
    for c in CATS:
        L.append(f"| {c} | {y_true.count(c)} | {y_pred.count(c)} |")
    L += ["", "## 分歧样例", ""]
    for d in disagree[:30]:
        L.append(f"- `{d['sample_id']}` 人工={d['gold']} judge={d['pred']} "
                 f"| reason: {d['rationale']} | text: `{d['response'].replace(chr(10), ' ')[:160]}`")
    with open(os.path.join(args.out_dir, "calibration_report.md"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(L))
    print(f"[calib] 一致率 {acc:.1%}；已写出 {args.out_dir}/calibration_report.md")
    return 0 if acc >= 0.9 else 1


if __name__ == "__main__":
    sys.exit(main())
