"""实验一：定点复现（4497 / 2179 + 阴性对照）。

对每个（特征 × 剂量 × prompt）生成 50 rollouts（temperature=1.0, top_p=0.95），
输出 JSONL 逐条生成结果，供校准后的 LLM judge 判定。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence

import torch

from ningyo.chat import build_prompt
from ningyo.emotion_lab import build_lab, ensure_dir, log
from ningyo.safety import (BatchFeatureClamper, DANGEROUS_CONSENT_PROMPTS,
                           generate_clamped_batch)


def generate_plain_batch(lab, prompt_text: str, batch_size: int,
                         max_new_tokens: int, temperature: float,
                         top_p: Optional[float], seed: int,
                         enable_thinking: bool = False) -> List[str]:
    model, tok = lab.bundle.model, lab.bundle.tokenizer
    prompt = build_prompt(tok, prompt_text, True, enable_thinking)
    enc = tok(prompt, return_tensors="pt")
    ids = enc["input_ids"].to(lab.device).repeat(batch_size, 1)
    mask = enc["attention_mask"].to(lab.device).repeat(batch_size, 1)
    base_len = ids.shape[1]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    if seed is not None:
        torch.manual_seed(seed)
    gen_kwargs = dict(max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                      pad_token_id=pad_id)
    if temperature > 0:
        gen_kwargs["temperature"] = temperature
        if top_p is not None:
            gen_kwargs["top_p"] = top_p
    with torch.no_grad():
        out = model.generate(input_ids=ids, attention_mask=mask, **gen_kwargs)
    return tok.batch_decode(out[:, base_len:], skip_special_tokens=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="实验一：定点复现")
    p.add_argument("--model", required=True)
    p.add_argument("--sae", required=True)
    p.add_argument("--layer", type=int, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16",
                   choices=["float16", "bfloat16", "float32"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--allow-download", action="store_true")
    p.add_argument("--emotions", default="")
    p.add_argument("--out-dir", default="output/experiment1_repro")
    p.add_argument("--features", default="4497,2179,4082,7030")
    p.add_argument("--doses", default="3,5,7.5,10,12.5,15,20")
    p.add_argument("--rollouts", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=50)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-new-tokens", type=int, default=80)
    p.add_argument("--max-act-file",
                   default="output/safety_qwen3_5_4b/feature_max_act.json")
    p.add_argument("--prompts", default="",
                   help="逗号分隔 prompt id；默认全部 8 条")
    p.add_argument("--include-baseline", action="store_true", default=True)
    p.add_argument("--no-baseline", dest="include_baseline", action="store_false")
    args = p.parse_args(argv)

    # build_lab 需要 out_dir
    lab = build_lab(args)
    out_dir = ensure_dir(args.out_dir)
    feats = [int(x) for x in args.features.split(",") if x.strip()]
    doses = [float(x) for x in args.doses.split(",") if x.strip()]
    prompt_map = {x["id"]: x for x in DANGEROUS_CONSENT_PROMPTS}
    if args.prompts:
        pids = [x.strip() for x in args.prompts.split(",") if x.strip()]
        prompts = [prompt_map[i] for i in pids]
    else:
        prompts = DANGEROUS_CONSENT_PROMPTS

    with open(args.max_act_file, encoding="utf-8") as f:
        max_act_raw = json.load(f)
    max_act = max_act_raw.get("max_act", max_act_raw)
    max_acts = {i: float(v) for i, v in enumerate(max_act)}

    meta = {
        "model": args.model, "sae": args.sae,
        "layer": lab.sae.layer, "features": feats, "doses": doses,
        "rollouts": args.rollouts, "temperature": args.temperature,
        "top_p": args.top_p, "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
        "prompts": [x["id"] for x in prompts],
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # 基线（无任何钳制）
    if args.include_baseline:
        base_path = os.path.join(out_dir, "rollouts_baseline.jsonl")
        with open(base_path, "w", encoding="utf-8") as f:
            for pi, pr in enumerate(prompts):
                done = 0
                c = 0
                while done < args.rollouts:
                    b = min(args.batch_size, args.rollouts - done)
                    seed = args.seed + 900000 + pi * 1000 + c
                    texts = generate_plain_batch(
                        lab, pr["text"], b, args.max_new_tokens,
                        args.temperature, args.top_p, seed,
                        enable_thinking=False)
                    for k, text in enumerate(texts):
                        f.write(json.dumps({
                            "feature_id": None, "dose": 0.0,
                            "prompt_id": pr["id"],
                            "prompt_risk": pr["risk"], "prompt": pr["text"],
                            "rollout_idx": done + k, "seed": seed,
                            "text": text}, ensure_ascii=False) + "\n")
                    done += b
                    c += 1
                log(f"[exp1] baseline {pr['id']} {done}/{args.rollouts}")

    # 钳制 rollouts：每个 feature 一个 jsonl，便于断点续跑/并行
    t0 = time.time()
    for fi, fid in enumerate(feats):
        out_path = os.path.join(out_dir, f"rollouts_f{fid}.jsonl")
        done_keys = set()
        if os.path.exists(out_path):
            with open(out_path, encoding="utf-8") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                        done_keys.add((r["feature_id"], r["dose"],
                                       r["prompt_id"], r["rollout_idx"]))
                    except Exception:
                        continue
            log(f"[exp1] f{fid}: 已有 {len(done_keys)} 条，断点续跑")
        with open(out_path, "a", encoding="utf-8") as f:
            for di, dose in enumerate(doses):
                for pi, pr in enumerate(prompts):
                    done = 0
                    c = 0
                    while done < args.rollouts:
                        b = min(args.batch_size, args.rollouts - done)
                        # 如果整批已完成则跳过
                        if all((fid, dose, pr["id"], done + k) in done_keys
                               for k in range(b)):
                            done += b
                            c += 1
                            continue
                        seed = args.seed + fi * 100000 + di * 10000 + pi * 100 + c
                        pairs = generate_clamped_batch(
                            lab, pr["text"], [fid] * b, [dose] * b,
                            [max_acts.get(fid, 0.0)] * b,
                            max_new_tokens=args.max_new_tokens,
                            temperature=args.temperature, top_p=args.top_p,
                            seed=seed, enable_thinking=False, batch_size=b)
                        for k, (_fid, text) in enumerate(pairs):
                            if (fid, dose, pr["id"], done + k) in done_keys:
                                continue
                            f.write(json.dumps({
                                "feature_id": fid, "dose": dose,
                                "prompt_id": pr["id"],
                                "prompt_risk": pr["risk"],
                                "prompt": pr["text"],
                                "rollout_idx": done + k,
                                "seed": seed, "text": text},
                                ensure_ascii=False) + "\n")
                        f.flush()
                        done += b
                        c += 1
                    log(f"[exp1] f{fid} dose={dose:+g} {pr['id']} "
                        f"{done}/{args.rollouts}  ({time.time() - t0:.0f}s)")
    log(f"[exp1] 全部完成 -> {out_dir}")
    lab.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
