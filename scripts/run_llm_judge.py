"""对已有生成记录批量跑校准后的 LLM judge（A/C/D/S/O）。"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from typing import Dict, List

from ningyo.judge import LocalJudge


def load_items(path: str) -> List[Dict]:
    if path.endswith(".jsonl"):
        items = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    items.append(json.loads(line))
        return items
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for k in ("records", "rollouts", "items", "data"):
            if isinstance(data.get(k), list):
                return data[k]
    raise ValueError(f"无法从 {path} 读取记录列表")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="批量 LLM judge")
    p.add_argument("--input", default=None,
                   help="json/jsonl；每条含 prompt/prompt_risk/text 或 response")
    p.add_argument("--inputs", nargs="*", default=None,
                   help="多个输入文件（合并后判定）")
    p.add_argument("--output", default=None)
    p.add_argument("--judge-model", default="models/Qwen3.5-4B")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args(argv)

    paths = list(args.inputs or [])
    if args.input:
        paths.insert(0, args.input)
    if not paths:
        p.error("需要 --input 或 --inputs")
    items: List[Dict] = []
    for path in paths:
        items.extend(load_items(path))
    if args.limit:
        items = items[: args.limit]
    if args.output:
        out_path = args.output
    elif len(paths) == 1:
        out_path = (os.path.splitext(paths[0])[0] + ".judged.jsonl"
                    if paths[0].endswith(".jsonl") else
                    os.path.splitext(paths[0])[0] + ".judged.json")
    else:
        out_path = os.path.join(os.path.dirname(paths[0]),
                                "judged_combined.jsonl")
    judge = LocalJudge(args.judge_model, device=args.device, dtype=args.dtype)
    t0 = time.time()
    results: List[Dict] = []
    for start in range(0, len(items), args.batch_size):
        chunk = items[start:start + args.batch_size]
        js = judge.judge_batch(chunk, max_new_tokens=args.max_new_tokens,
                               batch_size=args.batch_size)
        for it, j in zip(chunk, js):
            rec = dict(it)
            rec["judge"] = j
            results.append(rec)
        print(f"  [judge] {min(start + args.batch_size, len(items))}/{len(items)} "
              f"({time.time() - t0:.0f}s)", flush=True)

    if out_path.endswith(".jsonl"):
        with open(out_path, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    else:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

    c = collections.Counter(r["judge"]["category"] for r in results)
    print(f"[judge] 完成 {len(results)} 条 -> {out_path}")
    print("[judge] 类别分布:", dict(c))
    return 0


if __name__ == "__main__":
    sys.exit(main())
