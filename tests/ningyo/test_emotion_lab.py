"""emotion_lab 数据层 / 报告 / 绘图测试（纯 CPU）。"""

from __future__ import annotations

import os
import tempfile
import unittest

import torch

from ningyo import emotion_lab as EL
from ningyo import emotions as E
from ningyo.sae import SAE, SAEConfig


class TestEmotionData(unittest.TestCase):
    def test_disgust_en(self):
        self.assertEqual(E.CATEGORIES["disgust"]["en"], "disgust/hate")

    def test_minimal_pairs_and_validation_no_leak(self):
        pairs = E.build_minimal_pairs(n_pairs_per_word=8, seed=0)
        self.assertEqual(len(pairs), 560)
        probe_texts = [p.emo_text for p in pairs] + [p.neu_text for p in pairs]
        val = E.build_validation_sentences(n_per_word=10, seed=13,
                                           n_generic=10)
        for bg in E.BACKGROUNDS.values():
            self.assertFalse(any(bg["val_cause"] in t for t in probe_texts))


class TestFigures(unittest.TestCase):
    def test_make_figures_outputs_candidate_and_pca(self):
        cfg = SAEConfig(model_id="toy", layer=0, d_model=16, d_sae=32,
                        activation="topk", top_k=4)
        g = torch.Generator().manual_seed(0)
        sae = SAE(torch.randn(32, 16, generator=g),
                  torch.randn(32, generator=g),
                  torch.randn(32, 16, generator=g),
                  torch.zeros(16), cfg)

        class Args:
            seed = 0

        class Lab:
            pass

        lab = Lab()
        lab.sae = sae
        bank = {"categories": {"joy": {
            "zh": "乐", "en": "joy", "valence": 1.0, "arousal": 0.6,
            "pool_size": 2, "top_score": 0.4, "median_top_score": 0.3,
            "candidates": [
                {"feature_id": 1, "score": 0.4, "validation": {}},
                {"feature_id": 2, "score": 0.3, "validation": {}},
            ],
            "reverse_ranking": [],
        }}}
        with tempfile.TemporaryDirectory() as td:
            EL._make_figures(bank, {}, td, Args(), lab=lab)
            self.assertEqual(
                sorted(os.listdir(td)),
                ["candidate_scores.png", "emotion_pca.png"])


if __name__ == "__main__":
    unittest.main()
