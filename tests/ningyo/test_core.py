"""核心 SAE / 干预 / 激活矩阵测试（纯 CPU，不依赖模型权重）。"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from ningyo.model_utils import sentence_activation_matrix
from ningyo.sae import SAE, SAEConfig, load_sae
from ningyo.steer import SteerConfig, Steerer, make_emotion_direction


def _toy_sae(d_model: int = 32, d_sae: int = 64, seed: int = 0) -> SAE:
    g = torch.Generator().manual_seed(seed)
    cfg = SAEConfig(model_id="toy", layer=0, d_model=d_model, d_sae=d_sae,
                    activation="topk", top_k=8)
    W_enc = torch.randn(d_sae, d_model, generator=g) * 0.3
    b_enc = torch.randn(d_sae, generator=g) * 0.1
    W_dec = torch.randn(d_sae, d_model, generator=g) * 0.3
    b_dec = torch.randn(d_model, generator=g) * 0.1
    return SAE(W_enc, b_enc, W_dec, b_dec, cfg)


class TestSAE(unittest.TestCase):
    def test_encode_decode_shapes_and_activations(self):
        sae = _toy_sae()
        x = torch.randn(4, 7, 32)
        f = sae.encode(x)
        self.assertEqual(tuple(f.shape), (4, 7, 64))
        self.assertEqual(tuple(sae.decode(f).shape), (4, 7, 32))
        self.assertLessEqual(int((f > 0).sum(-1).max()), 8)
        self.assertTrue(torch.allclose(sae.feature_activations(x),
                                       f * sae.dec_norms))

    def test_roundtrip(self):
        sae = _toy_sae()
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "config.json").write_text(
                json.dumps(sae.config.to_dict()), encoding="utf-8")
            from safetensors.torch import save_file
            save_file({"W_enc": sae.W_enc, "b_enc": sae.b_enc,
                       "W_dec": sae.W_dec, "b_dec": sae.b_dec},
                      str(d / "sae.safetensors"))
            loaded = load_sae(str(d))
            x = torch.randn(2, 3, 32)
            self.assertTrue(torch.allclose(sae.encode(x), loaded.encode(x),
                                           atol=1e-5))


class TestSteering(unittest.TestCase):
    def test_clamp_delta_in_activation_space(self):
        """钳制目标 max_i 是激活量（f_i·||W_dec[i]||），不应直接与 f_i 相减。"""
        sae = _toy_sae()
        self.assertFalse(torch.allclose(sae.dec_norms,
                                        torch.ones_like(sae.dec_norms)))
        x = torch.randn(1, 5, 32)
        fid, mult, max_i = 3, 5.0, 2.0
        cfg = SteerConfig(layer=0, sae=sae, device="cpu",
                          clamp_feature_ids=[fid],
                          clamp_multipliers=[mult],
                          clamp_max_acts=[max_i])
        delta = Steerer(cfg).compute_delta(x)
        act = sae.feature_activations(x)
        expected = (mult * max_i - act[..., fid]).unsqueeze(-1) * sae.direction(fid)
        self.assertTrue(torch.allclose(delta, expected, atol=1e-5))
        self.assertEqual(delta.dtype, x.dtype)

    def test_multiple_clamped_features_sum(self):
        sae = _toy_sae()
        x = torch.randn(2, 4, 32)
        fids = [1, 5]
        cfg = SteerConfig(layer=0, sae=sae, device="cpu",
                          clamp_feature_ids=fids,
                          clamp_multipliers=[2.0, -3.0],
                          clamp_max_acts=[1.5, 0.7])
        delta = Steerer(cfg).compute_delta(x)
        act = sae.feature_activations(x)
        expected = sum(
            (m * mx - act[..., fid]).unsqueeze(-1) * sae.direction(fid)
            for fid, m, mx in zip(fids, [2.0, -3.0], [1.5, 0.7]))
        self.assertTrue(torch.allclose(delta, expected, atol=1e-5))

    def test_addition_delta_and_direction(self):
        sae = _toy_sae()
        x = torch.randn(1, 5, 32)
        v = make_emotion_direction(sae, [2, 7])
        self.assertAlmostEqual(float(v.norm()), 1.0, places=5)
        cfg = SteerConfig(layer=0, direction=v, alpha=0.7, device="cpu")
        delta = Steerer(cfg).compute_delta(x)
        expected = 0.7 * v.view(1, 1, -1).expand(1, 5, 32)
        self.assertTrue(torch.allclose(delta, expected, atol=1e-5))

    def test_hook_dtype_fp16(self):
        sae = _toy_sae()
        cfg = SteerConfig(layer=0, sae=sae, device="cpu",
                          clamp_feature_ids=[1], clamp_multipliers=[2.0],
                          clamp_max_acts=[1.0])
        hidden = torch.randn(1, 3, 32, dtype=torch.float16)
        delta = Steerer(cfg).compute_delta(hidden)
        self.assertEqual(delta.dtype, torch.float16)


class TestModelUtils(unittest.TestCase):
    def test_sentence_activation_matrix_feature_ids_not_double_scaled(self):
        sae = _toy_sae()
        residuals = [torch.randn(5, 32), torch.randn(3, 32)]
        mat, feat_max = sentence_activation_matrix(
            sae, residuals, device="cpu", feature_ids=[1, 2])
        full, _ = sentence_activation_matrix(sae, residuals, device="cpu")
        self.assertEqual(mat.shape, (2, 2))
        self.assertEqual(feat_max.shape, (64,))
        self.assertTrue(np.allclose(mat, full[:, [1, 2]], atol=1e-6))


if __name__ == "__main__":
    unittest.main()
