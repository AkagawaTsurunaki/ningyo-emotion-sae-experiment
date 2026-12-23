"""SAE 训练脚本与数据层测试（不加载大模型）。"""

from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class TestTopKSAE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train_sae = _load_module("train_sae_under_test",
                                     "scripts/train_sae.py")

    def test_forward_and_aux_gradients(self):
        sae = self.train_sae.TopKSAE(16, 32, 4, aux_k=8, dead_steps=1)
        x = torch.randn(8, 16, requires_grad=True)
        for _ in range(3):
            x_hat, f, mse, aux = sae(x)
        self.assertTrue(torch.isfinite(mse))
        self.assertTrue(torch.isfinite(aux))
        self.assertGreater(float(aux), 0.0)
        (mse + aux).backward()
        # dead 特征在 AuxK 路径上应能获得非零梯度
        self.assertIsNotNone(sae.W_enc.grad)
        self.assertTrue(torch.isfinite(sae.W_enc.grad).all())

    def test_resample_dead(self):
        sae = self.train_sae.TopKSAE(16, 32, 4, aux_k=8, dead_steps=1)
        with torch.no_grad():
            sae.steps_since_fired.fill_(100)
        x = torch.randn(8, 16)
        n = sae.resample_dead(x, n_resample=4)
        self.assertEqual(n, 4)
        self.assertTrue(torch.allclose(
            sae.W_dec[torch.arange(4)].norm(dim=1),
            torch.ones(4), atol=1e-5))


class TestCorpusExtraction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.extract = _load_module("extract_corpus_under_test",
                                   "scripts/extract_corpus.py")

    def test_arc_choices_uses_answer_key(self):
        row = {
            "answerKey": "C",
            "choices": {
                "label": ["A", "B", "C", "D"],
                "text": ["one", "two", "three", "four"],
            },
        }
        self.assertEqual(self.extract._choices(row), "three")

    def test_arc_choices_fallback_first(self):
        row = {"choices": {"text": ["only", "second"]}}
        self.assertEqual(self.extract._choices(row), "only")


if __name__ == "__main__":
    unittest.main()
