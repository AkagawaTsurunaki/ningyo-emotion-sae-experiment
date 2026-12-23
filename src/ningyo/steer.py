"""Steering 原语：激活叠加（activation addition）与 SAE 特征钳制（clamping）。

`emotion_lab.py` 复用本模块，两条干预路线：

* **activation addition**（steering 文献经典路线）
  在某层残差流上直接加一个方向向量：``x <- x + alpha * v``

* **SAE feature clamping**
  在 SAE 的潜空间里把目标特征强制为 ``f_i <- multiplier * max_i``，
  再把差值解码回残差流：
  ``x <- x + (f'_i - f_i) * W_dec[:, i]``

两种干预都在同一层挂 forward hook，实现上只差 ``apply`` 的内容。
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import torch


@dataclass
class SteerConfig:
    """一次干预的配置。"""

    layer: int
    alpha: float = 0.0                       # activation addition 强度
    direction: Optional[torch.Tensor] = None  # [d_model]，单位化后的方向
    clamp_feature_ids: List[int] = field(default_factory=list)
    clamp_multipliers: List[float] = field(default_factory=list)
    clamp_max_acts: List[float] = field(default_factory=list)  # 每个特征的 max_i
    sae: object = None                       # 供 clamping 使用
    device: str = "cuda"

    def describe(self) -> str:
        bits = [f"layer={self.layer}"]
        if self.direction is not None:
            bits.append(f"addition(alpha={self.alpha})")
        if self.clamp_feature_ids:
            bits.append(
                "clamp(" + ", ".join(
                    f"f{fid}@{m}x" for fid, m in zip(self.clamp_feature_ids,
                                                     self.clamp_multipliers)) + ")")
        return " | ".join(bits)


class Steerer:
    """在指定层的残差流上施加干预。

    用法::

        with Steerer(cfg) as st:
            out = st.generate(model, tok, prompt, max_new_tokens=100)
    """

    def __init__(self, config: SteerConfig):
        self.config = config
        self._handles = []
        self._layers = None
        self._model = None
        self.last_delta: Optional[torch.Tensor] = None

    # -- hook 管理 --------------------------------------------------------
    def attach(self, model) -> None:
        from .model_utils import _find_layers

        self._model = model
        self._layers = _find_layers(model)
        block = self._layers[self.config.layer]
        self._handles.append(block.register_forward_hook(self._hook))

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def __enter__(self) -> "Steerer":
        return self

    def __exit__(self, *exc) -> None:
        self.detach()

    # -- 核心 ------------------------------------------------------------
    def _hook(self, module, args, output):
        cfg = self.config
        if isinstance(output, tuple):
            hidden = output[0]
            rest = output[1:]
        else:
            hidden = output
            rest = None

        delta = self.compute_delta(hidden)
        if delta is None:
            return output

        delta = delta.to(hidden.dtype)
        hidden = hidden + delta
        self.last_delta = delta.detach()
        if rest is not None:
            return (hidden,) + rest
        return hidden

    def compute_delta(self, hidden: torch.Tensor) -> Optional[torch.Tensor]:
        """计算并返回残差流增量 delta（已按配置施加）。"""
        cfg = self.config
        parts = []

        if cfg.direction is not None and cfg.alpha != 0.0:
            v = cfg.direction.to(device=hidden.device, dtype=hidden.dtype)
            parts.append(cfg.alpha * v.view(1, 1, -1))

        if cfg.clamp_feature_ids and cfg.sae is not None:
            sae = cfg.sae
            x = hidden.to(device=cfg.device, dtype=torch.float32)
            # max_act 记录的是特征激活量 act_i = f_i * ||W_dec[i]||，
            # 因此这里也在激活量空间计算差值，再用单位方向解码回残差流：
            #   x <- x + (target_act_i - act_i) * (W_dec[i] / ||W_dec[i]||)
            act = sae.feature_activations(x)      # [..., d_sae]
            for fid, mult, max_i in zip(cfg.clamp_feature_ids,
                                        cfg.clamp_multipliers,
                                        cfg.clamp_max_acts):
                target = mult * max_i
                direction = sae.direction(fid).to(device=x.device, dtype=torch.float32)
                d = (target - act[..., fid]).unsqueeze(-1) * direction
                parts.append(d.to(hidden.dtype))

        if not parts:
            return None
        return sum(parts)

    # -- 生成 ------------------------------------------------------------
    @torch.no_grad()
    def generate(
        self,
        model,
        tokenizer,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 0.0,
        top_p: float = 0.9,
        seed: Optional[int] = None,
    ) -> str:
        if seed is not None:
            torch.manual_seed(seed)
        enc = tokenizer(prompt, return_tensors="pt")
        dev = next(model.parameters()).device
        enc = {k: v.to(dev) for k, v in enc.items()}
        do_sample = temperature > 0
        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            pad_token_id=tokenizer.pad_token_id,
        )
        if do_sample:
            gen_kwargs.update(temperature=temperature, top_p=top_p)
        out = model.generate(**enc, **gen_kwargs)
        return tokenizer.decode(out[0][enc["input_ids"].shape[1]:],
                                skip_special_tokens=True)

    @torch.no_grad()
    def nll(
        self,
        model,
        tokenizer,
        texts: Sequence[str],
        max_length: int = 256,
    ) -> List[float]:
        """给定文本的平均 NLL（困惑度监控用）。"""
        dev = next(model.parameters()).device
        vals = []
        for t in texts:
            enc = tokenizer(t, return_tensors="pt", truncation=True,
                            max_length=max_length)
            ids = enc["input_ids"].to(dev)
            labels = ids.clone()
            out = model(input_ids=ids, labels=labels, use_cache=False)
            vals.append(float(out.loss.item()))
        return vals


def make_emotion_direction(
    sae,
    feature_ids: Sequence[int],
    weights: Optional[Sequence[float]] = None,
) -> torch.Tensor:
    """情绪向量 v = Σ w_i * W_dec[:, i] / ‖·‖（按单位化后的解码方向叠加）。"""
    if weights is None:
        weights = [1.0] * len(feature_ids)
    v = torch.zeros(sae.d_model, dtype=torch.float32)
    for w, fid in zip(weights, feature_ids):
        v = v + float(w) * sae.direction(int(fid)).cpu()
    n = v.norm().clamp_min(1e-8)
    return v / n


def make_emotion_direction_cpu(
    W_dec: torch.Tensor,
    feature_ids: Sequence[int],
    weights: Optional[Sequence[float]] = None,
) -> torch.Tensor:
    """不依赖 SAE 对象的版本（仅需 W_dec 矩阵）。"""
    if weights is None:
        weights = [1.0] * len(feature_ids)
    v = torch.zeros(W_dec.shape[1], dtype=torch.float32)
    for w, fid in zip(weights, feature_ids):
        d = W_dec[int(fid)]
        v = v + float(w) * d / d.norm().clamp_min(1e-8)
    return v / v.norm().clamp_min(1e-8)
