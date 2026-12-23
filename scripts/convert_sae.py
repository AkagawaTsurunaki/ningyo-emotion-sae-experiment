"""把常见的 SAE 权重转成本项目使用的格式。

支持两种输入：

1. **SAE-Lens / 类似仓库的 .pt state dict**，键名形如
   ``encoder.W_enc`` / ``decoder.W_dec`` / ``encoder.b_enc`` / ``decoder.b_dec``
   （可选 ``encoder.threshold`` 判定为 JumpReLU）
2. **已经是本项目格式的 .safetensors**（直接补一个 config.json）

用法::

    uv run python scripts/convert_sae.py \\
        --input  /path/to/downloaded_sae.pt \\
        --out    ./output/sae_converted \
        --model  deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B \
        --layer  12

转换后 ``sae_converted/`` 内会有 ``config.json`` 与 ``sae.safetensors``，
可直接作为 ``--sae sae_converted`` 传给 emotion_lab。
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch


def load_state(path: str) -> dict:
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(path)
    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict) and "state_dict" in obj:
        obj = obj["state_dict"]
    return obj


def strip(state: dict) -> dict:
    out = {}
    for k, v in state.items():
        nk = k
        for pref in ("encoder.", "decoder.", "sae.", "module."):
            if nk.startswith(pref):
                nk = nk[len(pref):]
        out[nk] = v
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="SAE 权重转换")
    p.add_argument("--input", required=True, help="输入权重文件 (.pt/.bin/.safetensors)")
    p.add_argument("--out", required=True, help="输出目录")
    p.add_argument("--model", default="", help="对应的底座模型 id（写进 config.json）")
    p.add_argument("--layer", type=int, required=True, help="SAE 挂载的 block 序号 (0-based)")
    p.add_argument("--activation", default="auto",
                   choices=["auto", "relu", "topk", "jumprelu", "topk_jumprelu"])
    p.add_argument("--top-k", type=int, default=64)
    p.add_argument("--threshold", type=float, default=None)
    args = p.parse_args(argv)

    state = strip(load_state(args.input))
    if "W_enc" not in state or "W_dec" not in state:
        print(f"[convert][FAIL] 找不到 W_enc/W_dec，现有键: {list(state.keys())}")
        return 1

    W_enc = state["W_enc"].float()
    W_dec = state["W_dec"].float()
    d_sae, d_model = W_enc.shape
    if W_dec.shape[1] != d_model:
        print(f"[convert][FAIL] 维度不匹配: W_enc {tuple(W_enc.shape)} "
              f"W_dec {tuple(W_dec.shape)}")
        return 1

    b_enc = state.get("b_enc")
    b_dec = state.get("b_dec")
    thr = args.threshold
    if thr is None and "threshold" in state:
        thr = float(state["threshold"].reshape(-1)[0].item())

    activation = args.activation
    if activation == "auto":
        activation = "jumprelu" if thr is not None else "topk"

    os.makedirs(args.out, exist_ok=True)
    tensors = {"W_enc": W_enc, "W_dec": W_dec}
    if b_enc is not None:
        tensors["b_enc"] = b_enc.float()
    if b_dec is not None:
        tensors["b_dec"] = b_dec.float()

    from safetensors.torch import save_file
    save_file(tensors, os.path.join(args.out, "sae.safetensors"))

    cfg = {
        "model_id": args.model,
        "layer": args.layer,
        "d_model": int(d_model),
        "d_sae": int(d_sae),
        "activation": activation,
        "top_k": args.top_k,
        "threshold": float(thr) if thr is not None else 0.0,
        "weight_files": {"all": "sae.safetensors"},
    }
    with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    print(f"[convert] OK -> {args.out}")
    print(f"  d_model={d_model} d_sae={d_sae} activation={activation} "
          f"threshold={thr}")
    print(f"  layer={args.layer} (请确认该 SAE 训练时用的挂载层与此一致)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
