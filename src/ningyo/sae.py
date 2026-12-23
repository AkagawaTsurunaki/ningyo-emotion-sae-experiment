"""SAE 权重加载与特征激活计算。

约定
----
* ``W_enc``: [d_sae, d_model]，``W_dec``: [d_sae, d_model]（行 = 一个特征方向）
* ``b_enc``: [d_sae]
* 特征激活（feature activation）按任务要求使用

      act_i = f_i * ||W_dec[i]||

  而不是裸的 ``f_i``。这样跨特征可比，也与"该特征对重建的贡献量"一致。

支持三种来源
------------
1. 目录 + ``config.json``（本项目推荐，见 ``SAEConfig``）
2. 单个 ``.pt`` / ``.safetensors``，键名含 ``W_enc`` / ``W_dec`` / ``b_enc``
3. SAE-Lens 风格 state dict（``encoder.W_enc`` 等），键名前缀会自动剥掉
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from typing import Dict, Optional

import torch


@dataclass
class SAEConfig:
    """SAE 的最小描述。

    Attributes
    ----------
    model_id: SAE 所对应的底座模型（用于校验）
    layer: SAE 挂载的 transformer block 序号（0-based，作用点为该 block 的输出）
    d_model: 残差流维度
    d_sae: 特征数
    activation: ``relu`` / ``topk`` / ``jumprelu`` / ``topk_jumprelu``
    top_k: topk 激活时的 k
    threshold: jumprelu 阈值
    """

    model_id: str = ""
    layer: int = 12
    d_model: int = 2048
    d_sae: int = 16384
    activation: str = "topk"
    top_k: int = 64
    threshold: float = 0.0
    weight_files: Dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_json(cls, path: str) -> "SAEConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in raw.items() if k in known})

    def to_dict(self) -> Dict:
        return asdict(self)


class SAE:
    """稀疏自编码器（推理用）。

    只依赖 torch，方便在 CPU 上做权重检查。
    """

    def __init__(
        self,
        W_enc: torch.Tensor,
        b_enc: Optional[torch.Tensor],
        W_dec: torch.Tensor,
        b_dec: Optional[torch.Tensor],
        config: SAEConfig,
        device: str = "cpu",
    ):
        self.config = config
        self.device = device
        self.W_enc = W_enc.to(device=device, dtype=torch.float32)
        self.b_enc = (b_enc.to(device=device, dtype=torch.float32)
                      if b_enc is not None else torch.zeros(config.d_sae, device=device))
        self.W_dec = W_dec.to(device=device, dtype=torch.float32)
        self.b_dec = (b_dec.to(device=device, dtype=torch.float32)
                      if b_dec is not None else torch.zeros(config.d_model, device=device))

        # 特征方向范数：用于 feature_activations = f_i * ||W_dec[i]||
        self.dec_norms = self.W_dec.norm(dim=1)

    # -- 基本属性 ---------------------------------------------------------
    @property
    def d_sae(self) -> int:
        return self.config.d_sae

    @property
    def d_model(self) -> int:
        return self.config.d_model

    @property
    def layer(self) -> int:
        return self.config.layer

    def direction(self, feature_id: int) -> torch.Tensor:
        """特征 i 的解码方向（已归一化），用于 activation addition。"""
        return self.W_dec[feature_id] / self.dec_norms[feature_id].clamp_min(1e-8)

    # -- 编解码 -----------------------------------------------------------
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """x: [..., d_model] -> f: [..., d_sae]

        约定：``b_dec`` 存放激活的均值，编码前先减掉它（与训练时一致，
        也与 SAE-Lens 的 ``apply_b_dec_to_input`` 约定一致）。
        """
        acts = self.config.activation.lower()
        x = x - self.b_dec
        pre = x @ self.W_enc.T + self.b_enc
        if acts == "relu":
            f = torch.relu(pre)
        elif acts == "topk":
            vals, idx = torch.topk(pre, k=min(self.config.top_k, self.config.d_sae), dim=-1)
            f = torch.zeros_like(pre).scatter_(-1, idx, torch.relu(vals))
        elif acts in ("jumprelu", "topk_jumprelu"):
            f = pre * (pre > self.config.threshold)
            if acts == "topk_jumprelu":
                vals, idx = torch.topk(f, k=min(self.config.top_k, self.d_sae), dim=-1)
                f = torch.zeros_like(f).scatter_(-1, idx, vals)
        else:
            raise ValueError(f"unsupported activation: {self.config.activation}")
        return f


    def decode(self, f: torch.Tensor) -> torch.Tensor:
        """f: [..., d_sae] -> x_hat: [..., d_model]"""
        return f @ self.W_dec + self.b_dec

    def feature_activations(self, x: torch.Tensor) -> torch.Tensor:
        """特征激活量 act_i = f_i * ||W_dec[i]||（任务要求，而非裸 f_i）。"""
        f = self.encode(x)
        return f * self.dec_norms

    def feature_activations_from_f(self, f: torch.Tensor) -> torch.Tensor:
        return f * self.dec_norms


# --------------------------------------------------------------------------
# 加载
# --------------------------------------------------------------------------

def _strip_prefixes(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for k, v in state.items():
        nk = k
        for pref in ("encoder.", "decoder.", "sae.", "module."):
            if nk.startswith(pref):
                nk = nk[len(pref):]
        out[nk] = v
    return out


def _load_state(path: str) -> Dict[str, torch.Tensor]:
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        return load_file(path)
    if path.endswith(".bin"):
        return torch.load(path, map_location="cpu")
    if path.endswith(".pt") or path.endswith(".pth"):
        obj = torch.load(path, map_location="cpu")
        if isinstance(obj, dict) and "state_dict" in obj:
            obj = obj["state_dict"]
        return obj
    raise ValueError(f"unsupported SAE weight file: {path}")


def load_sae(
    path: str,
    config: Optional[SAEConfig] = None,
    device: str = "cpu",
) -> SAE:
    """从目录或权重文件加载 SAE。

    目录形式::

        sae_dir/
          config.json      # SAEConfig 的字段
          sae.safetensors  # 或 sae.pt / sae.bin

    单文件形式：需同时给 ``config``（或同目录存在 config.json）。
    """
    if os.path.isdir(path):
        cfg_path = os.path.join(path, "config.json")
        if config is None:
            if not os.path.exists(cfg_path):
                raise FileNotFoundError(
                    f"{path}/config.json 不存在，无法确定 SAE 挂载层与维度")
            config = SAEConfig.from_json(cfg_path)
        weight_files = dict(config.weight_files)
        if not weight_files:
            for cand in ("sae.safetensors", "sae.pt", "sae.bin", "weights.safetensors"):
                p = os.path.join(path, cand)
                if os.path.exists(p):
                    weight_files = {"all": p}
                    break
        if not weight_files:
            raise FileNotFoundError(f"{path} 下没有找到 SAE 权重文件")
    else:
        if config is None:
            cfg_path = os.path.join(os.path.dirname(path), "config.json")
            if not os.path.exists(cfg_path):
                raise FileNotFoundError(
                    "加载单个权重文件时需要 SAEConfig（或同目录 config.json）")
            config = SAEConfig.from_json(cfg_path)
        weight_files = dict(config.weight_files) or {"all": path}

    state: Dict[str, torch.Tensor] = {}
    for _, fp in weight_files.items():
        full = fp if os.path.isabs(fp) else os.path.join(path, fp) if os.path.isdir(path) else fp
        state.update(_strip_prefixes(_load_state(full)))

    W_enc = state.get("W_enc")
    W_dec = state.get("W_dec")
    if W_enc is None or W_dec is None:
        raise KeyError(f"SAE 权重缺少 W_enc/W_dec，keys={list(state.keys())}")
    b_enc = state.get("b_enc")
    b_dec = state.get("b_dec")

    if W_enc.shape[0] != config.d_sae or W_enc.shape[1] != config.d_model:
        config.d_sae = int(W_enc.shape[0])
        config.d_model = int(W_enc.shape[1])
    if W_dec.shape[1] != config.d_model:
        raise ValueError(f"W_dec 维度不匹配: {tuple(W_dec.shape)} vs d_model={config.d_model}")

    return SAE(W_enc, b_enc, W_dec, b_dec, config, device=device)
