"""最小可运行示例：加载模型 + SAE，打印 SAE 挂载层的残差流信息。

这是 ``emotion_lab.py`` 的"冒烟测试"入口 —— 在跑完整实验前先用它确认
模型与 SAE 都能正确加载、挂载层能拿到。

用法::

    uv run python -m ningyo.demo --model models/ds-r1-qwen-1.5b \\
        --sae /path/to/sae_dir

不传 --sae 时只打印模型结构信息（可用于确认该用哪个 SAE）。
"""

from __future__ import annotations

import argparse
import os
import sys

import torch


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="SAE 挂载自检")
    p.add_argument("--model", required=True)
    p.add_argument("--sae", default=None, help="SAE 目录（含 config.json）")
    p.add_argument("--layer", type=int, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="float16")
    p.add_argument("--allow-download", action="store_true")
    args = p.parse_args(argv)

    from ningyo.model_utils import _find_layers, collect_residuals, load_model
    from ningyo.sae import SAEConfig, load_sae

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("[warn] CUDA 不可用，改用 CPU")
        device = "cpu"

    layer = args.layer
    if layer is None and args.sae:
        cfg_path = os.path.join(args.sae, "config.json")
        if os.path.exists(cfg_path):
            layer = SAEConfig.from_json(cfg_path).layer
    if layer is None:
        layer = 12

    print(f"[demo] 加载模型 {args.model} ...")
    bundle = load_model(args.model, layer=layer, device=device,
                        dtype={"float16": torch.float16,
                               "bfloat16": torch.bfloat16,
                               "float32": torch.float32}[args.dtype],
                        local_files_only=not args.allow_download)
    n_layers = len(_find_layers(bundle.model))
    print(f"[demo] 层数={n_layers}  hidden_size={bundle.d_model}  "
          f"SAE 挂载 block={bundle.layer}  device={device}")

    if not args.sae:
        print("[demo] 未指定 --sae，仅打印模型信息。")
        print(f"[demo] 请使用 0 <= layer < {n_layers} 范围内的层号。")
        return 0

    sae = load_sae(args.sae, device=device)
    print(f"[demo] SAE: d_sae={sae.d_sae} activation={sae.config.activation} "
          f"layer={sae.layer}")

    texts = ["今天上班路上一切顺利。", "听到这个消息，她忍不住哭了。"]
    res = collect_residuals(bundle, texts, batch_size=2)
    print(f"[demo] 残差流形状: {[tuple(r.shape) for r in res]}")

    with torch.no_grad():
        x = res[0].to(device)
        act = sae.feature_activations(x)
        nz = int((act > 0).sum())
        print(f"[demo] 激活稀疏度: {nz}/{act.numel()} 非零 "
              f"({100.0 * nz / act.numel():.2f}%)")
        top = act.mean(0).topk(5)
        print(f"[demo] 句均激活 top-5 特征: "
              f"{[(int(i), round(float(v), 4)) for v, i in zip(top.values, top.indices)]}")

    # --- 重建校验：验证推理路径与训练一致 ---
    print("\n[demo] 重建校验（训练/推理一致性）")
    with torch.no_grad():
        x_all = torch.cat([r.to(device) for r in res], dim=0)
        f = sae.encode(x_all)
        x_hat = sae.decode(f)
        err = (x_hat - x_all).pow(2).sum(-1)
        var = (x_all - sae.b_dec.to(x_all.device)).pow(2).sum(-1)
        fvu = float((err.sum() / var.sum().clamp_min(1e-9)).item())
        l0 = float((f > 0).sum(-1).float().mean().item())
        print(f"  FVU = {fvu:.4f}  （训练时应为 ~0.004；若接近 1.0 说明"
              f"推理路径与训练不一致）")
        print(f"  L0  = {l0:.1f}  （应等于 top_k={sae.config.top_k}）")

    # --- 特征方向范数 ---
    with torch.no_grad():
        nrm = sae.dec_norms
        print(f"  ‖W_dec[i]‖: min={float(nrm.min()):.4f} "
              f"mean={float(nrm.mean()):.4f} max={float(nrm.max()):.4f}"
              f"  （归一化训练时应全为 1.0）")

    if fvu > 0.5:
        print("\n[demo][FAIL] FVU 过高：SAE 推理路径与训练不一致，"
              "或该 SAE 根本没训好。请勿继续跑 emotion_lab。")
        return 1
    print("\n[OK] 模型与 SAE 均可正常加载，且重建自洽。")
    print("下一步：uv run python -m ningyo.emotion_lab probe --sae <sae_dir> ...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
