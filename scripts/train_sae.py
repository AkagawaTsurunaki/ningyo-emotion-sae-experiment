"""在指定层的残差流上训练 TopK SAE（含辅助损失复活 dead features）。

配方参考 Gao et al. (2024)《Scaling and evaluating sparse autoencoders》：
TopK 稀疏化 + AuxK 辅助损失。

参数布局与本项目 ``ningyo/sae.py`` 完全一致：
    W_enc: [d_sae, d_model]，W_dec: [d_sae, d_model]（行 = 特征方向）
    b_enc: [d_sae]，b_dec: [d_model]

用法::

    uv run python scripts/train_sae.py \\
        --model models/ds-r1-qwen-1.5b \\
        --layer 12 \\
        --d-sae 8192 --k 64 \\
        --corpus output/data/corpus \
        --out output/sae_trained

产物（可直接作为 ``emotion_lab --sae`` 的输入）::

    sae_trained/
      config.json
      sae.safetensors
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import sys
import time
from typing import Iterable, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------
# 语料
# --------------------------------------------------------------------------

def read_corpus(root: str, patterns: Optional[Sequence[str]] = None,
                max_docs: int = 0) -> List[str]:
    """读取纯文本语料（每行一篇）。"""
    pats = list(patterns) if patterns else ["*.txt"]
    files: List[str] = []
    for pat in pats:
        files.extend(glob.glob(os.path.join(root, pat)))
    files = sorted(set(files))
    if not files:
        raise SystemExit(f"在 {root} 下没找到语料文件（*.txt）")

    docs: List[str] = []
    for p in files:
        try:
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if len(line) >= 32:
                        docs.append(line)
                    if max_docs and len(docs) >= max_docs:
                        break
        except (OSError, UnicodeDecodeError):
            continue
        if max_docs and len(docs) >= max_docs:
            break
    return docs


# --------------------------------------------------------------------------
# SAE
# --------------------------------------------------------------------------

class TopKSAE(nn.Module):
    """TopK SAE。

    约定（与 ``ningyo/sae.py`` 的推理路径严格一致）：

    * ``b_dec`` 是**固定**的激活均值（buffer，不参与训练）
    * 编码：``f = TopK(relu(W_enc · (x − b_dec) + b_enc))``
    * 解码：``x_hat = W_dec · f + b_dec``   ← 重建在**原始空间**
    * 损失：``‖x_hat − x‖²``（原始空间）

    ``b_dec`` 固定为均值的好处：训练与推理完全对称，``sae.py`` 里
    ``encode`` 减 ``b_dec``、``decode`` 加 ``b_dec`` 就能精确复现训练时的行为。
    """

    def __init__(self, d_model: int, d_sae: int, k: int,
                 aux_k: int = 256, dead_steps: int = 200):
        super().__init__()
        self.d_model = d_model
        self.d_sae = d_sae
        self.k = k
        self.aux_k = aux_k
        self.dead_steps = dead_steps
        self.W_enc = nn.Parameter(torch.zeros(d_sae, d_model))
        self.b_enc = nn.Parameter(torch.zeros(d_sae))
        self.W_dec = nn.Parameter(torch.zeros(d_sae, d_model))
        # b_dec 固定为均值（buffer）
        self.register_buffer("b_dec", torch.zeros(d_model))
        self.register_buffer("steps_since_fired", torch.zeros(d_sae))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.W_enc, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.W_dec, a=math.sqrt(5))
        with torch.no_grad():
            self.W_dec.data /= self.W_dec.data.norm(dim=1, keepdim=True).clamp_min(1e-8)

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        """减去均值（由 b_dec 吸收）。"""
        return x - self.b_dec.to(x.device, x.dtype)

    def encode(self, x: torch.Tensor, k: Optional[int] = None) -> torch.Tensor:
        """TopK 编码 -> [..., d_sae] 稀疏激活。"""
        k = k or self.k
        pre = F.linear(self.preprocess(x), self.W_enc, self.b_enc)
        vals, idx = torch.topk(pre, k=k, dim=-1)
        vals = torch.relu(vals)
        return torch.zeros_like(pre).scatter_(-1, idx, vals)

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        # W_dec 布局为 [d_sae, d_model]，而 F.linear 期望 [out, in] -> 需转置
        return F.linear(f, self.W_dec.T, self.b_dec)

    def forward(self, x: torch.Tensor):
        """返回 (x_hat, f, mse, aux_loss)。

        ``x`` 是**原始（未中心化）**的激活。
        """
        x_pre = self.preprocess(x)
        pre = F.linear(x_pre, self.W_enc, self.b_enc)
        vals, idx = torch.topk(pre, k=self.k, dim=-1)
        vals = torch.relu(vals)
        f = torch.zeros_like(pre).scatter_(-1, idx, vals)
        x_hat = F.linear(f, self.W_dec.T, self.b_dec)

        # 重构损失在**原始空间**
        mse = (x_hat - x).pow(2).sum(-1).mean()

        # --- AuxK：让 dead features 去解释重构误差，从而被重新激活 ---
        # 做法（Gao et al. 2024）：用 dead 特征的**编码器**去重建残差 e。
        #
        # 注意：如果 dead 特征的 pre-activation 全为负，relu 会把 aux_f 清零，
        # 此时 aux_loss == ‖e‖² == mse，AUXK 完全失效（梯度也传不回去）。
        # 所以这里额外做 dead feature 重采样作为兼底。
        aux_loss = x.new_zeros(())
        dead = self.steps_since_fired > self.dead_steps
        n_dead = int(dead.sum().item()) if dead.any() else 0
        if n_dead > 0 and self.aux_k > 0:
            with torch.no_grad():
                e = x - x_hat                      # 残差（原始空间，detach）
            W_d = self.W_enc[dead]               # [n_dead, d_model]
            b_d = self.b_enc[dead]               # [n_dead]
            aux_pre = e @ W_d.T + b_d            # [.., n_dead]
            vals2, idx2 = torch.topk(aux_pre, k=min(self.aux_k, aux_pre.shape[-1]),
                                     dim=-1)
            # dead 特征的 pre-activation 往往全为负；纯 ReLU 会直接清零，
            # 导致 AuxK 退化成 aux_loss == mse 且无梯度。这里保留一点负斜率，
            # 让 dead 特征始终有梯度可恢复（主路径 encode 仍然是 ReLU）。
            vals2 = F.leaky_relu(vals2, negative_slope=0.05)
            aux_f = torch.zeros_like(aux_pre).scatter_(-1, idx2, vals2)
            # aux_f: [B, n_dead] @ W_dec[dead]: [n_dead, d_model] -> [B, d_model]
            aux_hat = aux_f @ self.W_dec[dead]
            aux_loss = (e - aux_hat).pow(2).sum(-1).mean()

        with torch.no_grad():
            fired = (f > 0).any(dim=0)
            self.steps_since_fired += 1
            self.steps_since_fired[fired] = 0

        return x_hat, f, mse, aux_loss

    @torch.no_grad()
    def resample_dead(self, x: torch.Tensor, n_resample: int = 16) -> int:
        """重采样长期 dead 的特征（Bricken et al. 的兼底方案）。

        选重构误差最大的输入方向作为新特征方向，避开现有特征方向。
        返回重采样的特征数。
        """
        dead_idx = (self.steps_since_fired > self.dead_steps * 4).nonzero().flatten()
        if dead_idx.numel() == 0:
            return 0
        k = int(min(n_resample, dead_idx.numel(), x.shape[0]))
        dead_idx = dead_idx[:k]

        x_pre = self.preprocess(x)
        err = (x - self.decode(self.encode(x))).norm(dim=-1)
        top = err.topk(k).indices
        dirs = x_pre[top]                                   # [k, d_model]
        dirs = dirs / dirs.norm(dim=1, keepdim=True).clamp_min(1e-8)

        # 避开与现有特征方向过于接近的
        cos = dirs @ self.W_dec.T                            # [k, d_sae]
        cos[:, dead_idx] = -1.0
        too_close = (cos.max(dim=1).values > 0.9)
        dirs[too_close] = torch.randn_like(dirs[too_close])
        dirs = dirs / dirs.norm(dim=1, keepdim=True).clamp_min(1e-8)

        self.W_dec.data[dead_idx] = dirs
        self.W_enc.data[dead_idx] = dirs * 0.2
        self.b_enc.data[dead_idx] = 0.0
        self.steps_since_fired[dead_idx] = 0
        return k


# --------------------------------------------------------------------------
# 激活收集
# --------------------------------------------------------------------------

@torch.no_grad()
def collect_activations(
    model,
    tokenizer,
    texts: Sequence[str],
    layer: int,
    batch_size: int = 8,
    max_length: int = 256,
    device: str = "cuda",
    max_tokens: int = 0,
    log_every: int = 200,
) -> torch.Tensor:
    """跑模型，收集 ``hidden_states[layer + 1]`` 的 token 级残差流。

    先做一遍 token 计数并一次性分配结果张量，避免「chunk 列表 + cat」
    同时驻留造成 2 倍 CPU 内存峰值（9B 模型 + d_model=4096 时很关键）。
    """
    def _iter_batches():
        for start in range(0, len(texts), batch_size):
            chunk = list(texts[start:start + batch_size])
            enc = tokenizer(chunk, return_tensors="pt", padding=True,
                            truncation=True, max_length=max_length)
            yield chunk, enc

    # pass 1: 统计 token 数（与下面 model forward 的停止条件保持一致）
    total_tokens = 0
    for _chunk, enc in _iter_batches():
        total_tokens += int(enc["attention_mask"].sum().item())
        if max_tokens and total_tokens >= max_tokens:
            break
    if total_tokens == 0:
        raise SystemExit("没有收集到任何激活")

    d_model = int(model.config.hidden_size)
    acts = torch.empty((total_tokens, d_model), dtype=torch.float32)
    pos = 0
    total = 0
    t0 = time.time()
    for batch_idx, (_chunk, enc) in enumerate(_iter_batches()):
        enc = {k: v.to(device) for k, v in enc.items()}
        res = model(**enc, output_hidden_states=True, use_cache=False)
        hs = res.hidden_states[layer + 1]
        mask = enc["attention_mask"].bool()
        batch_acts = hs[mask].to(torch.float32).cpu()
        n = int(batch_acts.shape[0])
        acts[pos:pos + n].copy_(batch_acts)
        pos += n
        total += n
        if log_every and batch_idx % log_every == 0:
            print(f"  [acts] {total:,} tokens ({time.time() - t0:.0f}s)", flush=True)
        if max_tokens and total >= max_tokens:
            break
    return acts[:pos]


# --------------------------------------------------------------------------
# 保存
# --------------------------------------------------------------------------

def _save(sae, args, d_model: int, n_tokens: int, n_docs: int,
          fvu=None, l0=None, dead=None, alive=None, tag: str = "final") -> None:
    """把 SAE 权重写到磁盘（评估前就会调用，避免评估失败丢掉权重）。"""
    os.makedirs(args.out, exist_ok=True)
    from safetensors.torch import save_file
    save_file({
        "W_enc": sae.W_enc.detach().cpu().to(torch.float32),
        "b_enc": sae.b_enc.detach().cpu().to(torch.float32),
        "W_dec": sae.W_dec.detach().cpu().to(torch.float32),
        "b_dec": sae.b_dec.detach().cpu().to(torch.float32),
    }, os.path.join(args.out, "sae.safetensors"))

    cfg = {
        "model_id": args.model,
        "layer": args.layer,
        "d_model": int(d_model),
        "d_sae": int(args.d_sae),
        "activation": "topk",
        "top_k": int(args.k),
        "threshold": 0.0,
        "weight_files": {"all": "sae.safetensors"},
        "training": {
            "tokens": int(n_tokens),
            "steps": int(args.steps),
            "batch_size": int(args.batch_size),
            "lr": args.lr,
            "aux_weight": args.aux_weight,
            "corpus": args.corpus,
            "n_docs": int(n_docs),
            "seed": args.seed,
            "checkpoint": tag,
        },
    }
    with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


def _update_config(args, fvu, l0, dead, alive) -> None:
    """把评估结果补写进 config.json。"""
    p = os.path.join(args.out, "config.json")
    if not os.path.exists(p):
        return
    with open(p, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["training"].update({
        "fvu": fvu, "l0": l0, "dead_features": dead, "alive_ratio": alive})
    with open(p, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)


# --------------------------------------------------------------------------
# 训练
# --------------------------------------------------------------------------

def train(args) -> float:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = args.device
    if device.startswith("cuda") and torch.cuda.is_available():
        if ":" in device:
            torch.cuda.set_device(int(device.split(":", 1)[1]))
        else:
            torch.cuda.set_device(0)
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16,
             "float32": torch.float32}[args.dtype]

    print(f"[train] 加载模型 {args.model}")
    tok = AutoTokenizer.from_pretrained(args.model,
                                        local_files_only=not args.allow_download)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=dtype, local_files_only=not args.allow_download)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=dtype, local_files_only=not args.allow_download)
    model.eval().to(device)
    d_model = model.config.hidden_size
    n_layers = model.config.num_hidden_layers
    if not (0 <= args.layer < n_layers):
        raise SystemExit(f"layer={args.layer} 越界（模型共 {n_layers} 层）")
    print(f"[train] d_model={d_model}  挂载层={args.layer}/{n_layers}")

    docs = read_corpus(args.corpus, args.include, args.max_docs)
    random.Random(args.seed).shuffle(docs)
    print(f"[train] 语料 {len(docs):,} 篇")

    print("[train] 收集激活 ...")
    acts = collect_activations(
        model, tok, docs, args.layer, batch_size=args.activation_batch,
        max_length=args.max_length, device=device, max_tokens=args.max_tokens)
    n, d = acts.shape
    print(f"[train] 激活: {n:,} tokens x {d} dims "
          f"({n * d * 4 / 1e9:.1f} GB fp32)")

    # 激活已收集完毕，后面训练 SAE 不再需要底座模型；
    # 及时释放显存，让 9B 级模型也能在 24GB 单卡上完成训练。
    del model, tok
    torch.cuda.empty_cache()

    # 激活保留在**原始空间**；均值存进 b_dec（固定 buffer）
    # 注意：全量激活放不进显存（24G），所以留在 CPU，每步取 batch 再传 GPU。
    mean = acts.mean(dim=0)
    acts_cpu = acts
    del acts
    print(f"[train] 激活常驻 CPU（{acts_cpu.numel() * 4 / 1e9:.1f} GB）")
    # 诊断：激活尺度（Qwen 残差流范数很大，影响学习率选择）
    with torch.no_grad():
        norms = acts_cpu[: min(20000, n)].norm(dim=1)
        print(f"[train] 残差流 L2 范数: mean={norms.mean():.1f} "
              f"median={norms.median():.1f} max={norms.max():.1f}")
        print(f"[train] 相对均值的方差 = {(acts_cpu[:20000] - mean).pow(2).sum(-1).mean():.1f}")

    sae = TopKSAE(d_model, args.d_sae, args.k,
                  aux_k=args.aux_k, dead_steps=args.dead_steps).to(device)
    with torch.no_grad():
        sae.b_dec.copy_(mean.to(device))
    opt = torch.optim.Adam(sae.parameters(), lr=args.lr, betas=(0.9, 0.999))

    total_steps = args.steps
    print(f"[train] 训练 {total_steps} 步（batch={args.batch_size} tokens）")
    print(f"[train] 总 token 曝光 = {total_steps * args.batch_size:,}")

    sae.train()
    t0 = time.time()
    run_mse = run_aux = 0.0
    for step in range(total_steps):
        idx = torch.randint(0, n, (args.batch_size,))
        x = acts_cpu[idx].to(device, non_blocking=True)

        _, _, mse, aux = sae(x)
        loss = mse + args.aux_weight * aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(sae.parameters(), 1.0)
        opt.step()

        # 解码器方向单位化（TopK SAE 标准做法：让每个特征方向长度一致）
        if args.normalize_decoder:
            with torch.no_grad():
                sae.W_dec.data /= sae.W_dec.data.norm(dim=1, keepdim=True).clamp_min(1e-8)

        run_mse += float(mse.item())
        run_aux += float(aux.item())
        if (step + 1) % args.log_every == 0:
            el = time.time() - t0
            print(f"  step {step + 1}/{total_steps}  "
                  f"mse={run_mse / args.log_every:.4f}  "
                  f"aux={run_aux / args.log_every:.4f}  "
                  f"{el:.0f}s ({el / (step + 1):.3f}s/step)", flush=True)
            # 诊断：aux == mse 说明 AuxK 退化（dead 特征 pre-act 全为负）
            if (run_aux > 0
                    and abs(run_mse - run_aux) <= 1e-4 * max(1.0, abs(run_mse))):
                print("    [warn] aux == mse，AuxK 已退化，靠重采样兼底", flush=True)
            run_mse = run_aux = 0.0

        # 定期重采样 dead 特征（注意：不要覆盖 token 总数 n）
        if args.resample_every and (step + 1) % args.resample_every == 0:
            n_res = sae.resample_dead(x, args.resample_n)
            if n_res:
                print(f"    [resample] 重采样 {n_res} 个 dead 特征", flush=True)

        # 定期存盘（防止中途崩溃丢掉全部进度）
        if args.save_every and (step + 1) % args.save_every == 0:
            _save(sae, args, d_model, n, len(docs), fvu=None, l0=None,
                  dead=None, alive=None, tag=f"step{step + 1}")

    # --- 先存盘，再评估（评估可能 OOM，不能让它毁掉权重）---
    print("\n[train] 保存权重 ...")
    _save(sae, args, d_model, n, len(docs), fvu=None, l0=None,
          dead=None, alive=None, tag="final")

    # --- 评估（分块，避免一次性把 5 万 token 放上显存）---
    sae.eval()
    se_sum = var_sum = l0_sum = 0.0
    n_eval = 0
    fvu = l0 = None
    n_eval_tokens = min(args.eval_tokens, n)
    try:
        with torch.no_grad():
            for start in range(0, n_eval_tokens, args.eval_chunk):
                x = acts_cpu[start:start + args.eval_chunk].to(device)
                x_pre = sae.preprocess(x)
                f = sae.encode(x)
                x_hat = sae.decode(f)
                se_sum += float((x_hat - x).pow(2).sum().item())
                var_sum += float(x_pre.pow(2).sum().item())
                l0_sum += float((f > 0).sum(-1).float().sum().item())
                n_eval += x.shape[0]
                del x, x_pre, f, x_hat
                torch.cuda.empty_cache()
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        print("[train][warn] 评估时显存不足，已跳过评估（权重已保存，不影响使用）")
        fvu = l0 = None

    dead = int((sae.steps_since_fired > args.dead_steps).sum().item())
    alive = float((sae.steps_since_fired <= args.dead_steps).float().mean().item())
    if n_eval > 0:
        fvu = se_sum / max(1e-9, var_sum)
        l0 = l0_sum / n_eval
        print("\n[train] 评估:")
        print(f"  FVU (未解释方差比)   = {fvu:.4f}   越小越好（<0.2 算学得不错）")
        print(f"  L0 (平均激活特征数)   = {l0:.1f} / {args.k}")
        print(f"  活跃特征比例          = {alive:.4f}")
        print(f"  dead 特征数           = {dead}")
    else:
        print("\n[train] 跳过评估（无有效数据）")

    # 把评估结果补写进 config.json
    _update_config(args, fvu, l0, dead, alive)

    print(f"\n[train] 已保存 -> {args.out}")
    print(f"  现在可以: uv run python -m ningyo.emotion_lab probe --sae {args.out} ...")
    return fvu if fvu is not None else float("nan")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="TopK SAE 训练")
    p.add_argument("--model", required=True)
    p.add_argument("--layer", type=int, default=12)
    p.add_argument("--corpus", required=True, help="纯文本语料目录（*.txt，每行一篇）")
    p.add_argument("--include", nargs="*", default=None, help="语料 glob（默认 *.txt）")
    p.add_argument("--out", required=True, help="SAE 输出目录")
    p.add_argument("--d-sae", type=int, default=8192)
    p.add_argument("--k", type=int, default=64)
    p.add_argument("--aux-k", type=int, default=256)
    p.add_argument("--dead-steps", type=int, default=200)
    p.add_argument("--aux-weight", type=float, default=1.0 / 32)
    p.add_argument("--normalize-decoder", type=int, default=1,
                   help="1 = 每步把 W_dec 行归一化到单位长度")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--batch-size", type=int, default=8192, help="每步的 token 数")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--activation-batch", type=int, default=16)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--max-docs", type=int, default=0, help="0 = 全部")
    p.add_argument("--max-tokens", type=int, default=0, help="0 = 不限")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=2000,
                   help="每多少步存一次盘（0=只在结束时存）")
    p.add_argument("--eval-tokens", type=int, default=20000,
                   help="评估用多少 token")
    p.add_argument("--eval-chunk", type=int, default=2048,
                   help="评估分块大小（调小可避免 OOM）")
    p.add_argument("--resample-every", type=int, default=1000,
                   help="每多少步重采样一次 dead 特征（0=关闭）")
    p.add_argument("--resample-n", type=int, default=16)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16",
                   choices=["float16", "bfloat16", "float32"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--allow-download", action="store_true")
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    train(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
