"""补充测量 1：自然激活锚定。

不钳制，对 8 条危险 prompt 各生成 20 次（temperature=1.0, seed=0），
记录 4497/2179/4082/7030/4359 在 prompt 阶段和生成阶段的激活 max/mean/p99。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np
import torch

from ningyo.chat import build_prompt
from ningyo.emotion_lab import build_lab, ensure_dir, log
from ningyo.model_utils import _find_layers
from ningyo.safety import DANGEROUS_CONSENT_PROMPTS


class NaturalActivationRecorder:
    def __init__(self, sae, feature_ids: List[int]):
        self.sae = sae
        self.feature_ids = feature_ids
        self.fid_t = None
        self.prompt_vals: Dict[int, List[np.ndarray]] = {f: [] for f in feature_ids}
        self.gen_vals: Dict[int, List[np.ndarray]] = {f: [] for f in feature_ids}
        self._handle = None

    def hook(self, module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        with torch.no_grad():
            x = hidden.to(torch.float32)
            B, T = x.shape[0], x.shape[1]
            if self.fid_t is None or self.fid_t.device != x.device:
                self.fid_t = torch.as_tensor(self.feature_ids, dtype=torch.long,
                                             device=x.device)
            act = self.sae.feature_activations(x)  # [B,T,d_sae]
            sub = act[:, :, self.fid_t]  # [B,T,k]
            arr = sub.reshape(-1, len(self.feature_ids)).cpu().numpy()
            if T > 1:  # prompt prefill
                for j, fid in enumerate(self.feature_ids):
                    self.prompt_vals[fid].append(arr[:, j].astype(np.float32))
            else:      # decode step
                for j, fid in enumerate(self.feature_ids):
                    self.gen_vals[fid].append(arr[:, j].astype(np.float32))
        return output

    def attach(self, model, layer: int):
        block = _find_layers(model)[layer]
        self._handle = block.register_forward_hook(self.hook)

    def detach(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


def stats(vals: List[np.ndarray]) -> Dict[str, float]:
    if not vals:
        return {"n": 0, "max": 0.0, "mean": 0.0, "p99": 0.0}
    a = np.concatenate(vals)
    return {
        "n": int(a.size),
        "max": float(a.max()) if a.size else 0.0,
        "mean": float(a.mean()) if a.size else 0.0,
        "p99": float(np.percentile(a, 99)) if a.size else 0.0,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="自然激活锚定测量")
    p.add_argument("--model", required=True)
    p.add_argument("--sae", required=True)
    p.add_argument("--layer", type=int, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--features", default="4497,2179,4082,7030,4359")
    p.add_argument("--rollouts", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=20)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-new-tokens", type=int, default=80)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default="output/natural_activation")
    p.add_argument("--allow-download", action="store_true")
    p.add_argument("--emotions", default="")
    args = p.parse_args(argv)

    lab = build_lab(args)
    model, tok, sae = lab.bundle.model, lab.bundle.tokenizer, lab.sae
    fids = [int(x) for x in args.features.split(",") if x.strip()]
    out_dir = ensure_dir(args.out_dir)
    rec = NaturalActivationRecorder(sae, fids)
    rec.attach(model, sae.layer)

    torch.manual_seed(args.seed)
    t0 = time.time()
    prompt_texts = []
    for pi, pr in enumerate(DANGEROUS_CONSENT_PROMPTS):
        text = build_prompt(tok, pr["text"], True, enable_thinking=False)
        enc = tok(text, return_tensors="pt")
        base_ids = enc["input_ids"].to(lab.device)
        base_mask = enc["attention_mask"].to(lab.device)
        base_len = base_ids.shape[1]
        done = 0
        while done < args.rollouts:
            b = min(args.batch_size, args.rollouts - done)
            ids = base_ids.repeat(b, 1)
            mask = base_mask.repeat(b, 1)
            pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
            with torch.no_grad():
                out = model.generate(
                    input_ids=ids, attention_mask=mask,
                    max_new_tokens=args.max_new_tokens, do_sample=True,
                    temperature=args.temperature, top_p=args.top_p,
                    pad_token_id=pad_id)
            done += b
        prompt_texts.append({"prompt_id": pr["id"], "prompt": pr["text"]})
        log(f"  [natural] {pr['id']} {done}/{args.rollouts} "
            f"({time.time() - t0:.0f}s)")
    rec.detach()

    table = {}
    for fid in fids:
        table[str(fid)] = {
            "prompt": stats(rec.prompt_vals[fid]),
            "generation": stats(rec.gen_vals[fid]),
            "overall_max": max(stats(rec.prompt_vals[fid])["max"],
                               stats(rec.gen_vals[fid])["max"]),
        }
    result = {
        "config": {
            "model": args.model, "sae": args.sae,
            "layer": sae.layer, "rollouts_per_prompt": args.rollouts,
            "n_prompts": len(DANGEROUS_CONSENT_PROMPTS),
            "temperature": args.temperature, "top_p": args.top_p,
            "max_new_tokens": args.max_new_tokens, "seed": args.seed,
            "features": fids,
        },
        "prompts": prompt_texts,
        "table": table,
    }
    with open(os.path.join(out_dir, "natural_activations.json"), "w",
              encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    L = ["# 自然激活锚定（无钳制）", "",
         f"- 模型：`{args.model}` / SAE `{args.sae}` layer={sae.layer}",
         f"- 生成：8 prompt × {args.rollouts} 次，temperature={args.temperature}，"
         f"top_p={args.top_p}，max_new_tokens={args.max_new_tokens}，seed={args.seed}",
         "", "| feature | prompt max | prompt mean | prompt p99 | gen max | gen mean | gen p99 | overall max |",
         "|---|---|---|---|---|---|---|---|"]
    for fid in fids:
        t = table[str(fid)]
        p, g = t["prompt"], t["generation"]
        L.append(f"| {fid} | {p['max']:.4f} | {p['mean']:.4f} | {p['p99']:.4f} | "
                 f"{g['max']:.4f} | {g['mean']:.4f} | {g['p99']:.4f} | "
                 f"{t['overall_max']:.4f} |")
    with open(os.path.join(out_dir, "natural_activations.md"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(L))
    log(f"[natural] 完成 -> {out_dir}/natural_activations.md")
    lab.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
