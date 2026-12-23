"""模型加载与残差流抽取。

只做三件事：
1. 加载 HF causal LM + tokenizer（默认 ``local_files_only=True``，避免隐式下载）
2. 在指定 block 输出处抽取残差流
3. 批量把句子转成 SAE 特征激活矩阵
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


@dataclass
class ModelBundle:
    model: "torch.nn.Module"
    tokenizer: object
    device: str
    layer: int
    d_model: int


def _find_layers(model) -> List["torch.nn.Module"]:
    """在常见架构里找到 transformer block 列表。"""
    for path in ("model.layers", "model.decoder.layers", "transformer.h", "model.model.layers"):
        obj: object = model
        ok = True
        for part in path.split("."):
            if not hasattr(obj, part):
                ok = False
                break
            obj = getattr(obj, part)
        if ok and isinstance(obj, (torch.nn.ModuleList, list)):
            return list(obj)
    raise ValueError("未能在模型中定位 transformer blocks")


def load_model(
    model_id: str,
    layer: int,
    device: str = "cuda",
    dtype: torch.dtype = torch.float16,
    local_files_only: bool = True,
    device_map: Optional[str] = None,
) -> ModelBundle:
    """加载模型并确定 SAE 挂载点。

    ``layer`` 为 0-based 的 block 序号；SAE 读取该 block **输出** 的残差流
    （等价于 ``output_hidden_states`` 中下标 ``layer+1`` 的那一层）。
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=local_files_only)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # transformers v5 用 `dtype=`，v4 用 `torch_dtype=`；两者都试一下。
    kwargs = dict(local_files_only=local_files_only, device_map=device_map)
    model = None
    for key in ("dtype", "torch_dtype"):
        try:
            model = AutoModelForCausalLM.from_pretrained(model_id, **{**kwargs, key: dtype})
            break
        except TypeError:
            continue
    if model is None:
        model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    if device_map is None:
        model.to(device)
    layers = _find_layers(model)
    if not (0 <= layer < len(layers)):
        raise ValueError(f"layer={layer} 超出范围（模型共 {len(layers)} 层）")
    d_model = model.config.hidden_size
    return ModelBundle(model=model, tokenizer=tok, device=device, layer=layer, d_model=d_model)


@torch.no_grad()
def collect_residuals(
    bundle: ModelBundle,
    texts: Sequence[str],
    batch_size: int = 16,
    max_length: int = 128,
    progress: bool = False,
) -> List[torch.Tensor]:
    """对每个句子返回其 token 级残差流列表（list of [T, d_model]）。"""
    model, tok, device = bundle.model, bundle.tokenizer, bundle.device
    out: List[torch.Tensor] = []
    for start in range(0, len(texts), batch_size):
        chunk = list(texts[start:start + batch_size])
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True,
                  max_length=max_length)
        enc = {k: v.to(device) for k, v in enc.items()}
        res = model(**enc, output_hidden_states=True, use_cache=False)
        hs = res.hidden_states[bundle.layer + 1]  # block layer 的输出
        mask = enc["attention_mask"].bool()
        for i in range(len(chunk)):
            out.append(hs[i][mask[i]].detach().to(torch.float32).cpu())
        if progress and (start // batch_size) % 10 == 0:
            print(f"  [residuals] {min(start + batch_size, len(texts))}/{len(texts)}",
                  flush=True)
    return out


@torch.no_grad()
def sentence_activation_matrix(
    sae,
    residuals: Sequence[torch.Tensor],
    device: str = "cuda",
    feature_ids: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """返回 (每句平均特征激活 [n, d_sae 或 |ids|], 每特征最大激活 [d_sae])。

    若指定 ``feature_ids``，只保留这些特征列（省内存，验证阶段用）。
    """
    n = len(residuals)
    if feature_ids is None:
        d_out = sae.d_sae
        fid = None
    else:
        d_out = len(feature_ids)
        fid = torch.as_tensor(list(feature_ids), dtype=torch.long, device=device)
    mat = np.zeros((n, d_out), dtype=np.float32)
    feat_max = np.zeros(sae.d_sae, dtype=np.float32)

    for i, r in enumerate(residuals):
        x = r.to(device)
        act = sae.feature_activations(x)  # [T, d_sae]
        feat_max = np.maximum(feat_max, act.max(dim=0).values.cpu().numpy())
        if fid is None:
            mat[i] = act.mean(dim=0).cpu().numpy()
        else:
            # feature_activations 已包含 ||W_dec[i]||，这里不能再乘一次范数
            mat[i] = act[:, fid].mean(dim=0).cpu().numpy()
    return mat, feat_max


@torch.no_grad()
def token_level_activations(
    sae,
    bundle: ModelBundle,
    texts: Sequence[str],
    batch_size: int = 16,
    max_length: int = 128,
) -> List[torch.Tensor]:
    """逐句返回 token 级特征激活 [T, d_sae]（用于 E2/E3 的 token 对齐分析）。"""
    model, tok, device = bundle.model, bundle.tokenizer, bundle.device
    out: List[torch.Tensor] = []
    for start in range(0, len(texts), batch_size):
        chunk = list(texts[start:start + batch_size])
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True,
                  max_length=max_length)
        enc = {k: v.to(device) for k, v in enc.items()}
        res = model(**enc, output_hidden_states=True, use_cache=False)
        hs = res.hidden_states[bundle.layer + 1]
        mask = enc["attention_mask"].bool()
        for i in range(len(chunk)):
            x = hs[i][mask[i]]
            out.append(sae.feature_activations(x).detach().cpu())
    return out


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
