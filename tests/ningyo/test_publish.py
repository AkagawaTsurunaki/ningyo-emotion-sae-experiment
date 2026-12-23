"""HuggingFace 打包脚本测试（不联网、不依赖真实权重）。"""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "publish_sae_to_hf", ROOT / "scripts" / "publish_sae_to_hf.py")
publish = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(publish)


class TestPublish(unittest.TestCase):
    def test_guess_base_model(self):
        self.assertEqual(publish.guess_base_model("models/Qwen3.5-4B"),
                         "Qwen/Qwen3.5-4B")
        self.assertEqual(
            publish.guess_base_model("models/DeepSeek-R1-Distill-Qwen-1.5B"),
            "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B")
        self.assertEqual(publish.guess_base_model("some-org/some-model"),
                         "some-org/some-model")

    def test_sanitize_config_cleans_local_paths(self):
        cfg = {
            "model_id": "models/Qwen3.5-4B",
            "training": {"corpus": "output/data/corpus", "steps": 20000},
        }
        out = publish.sanitize_config(cfg, "Qwen/Qwen3.5-4B")
        self.assertEqual(out["model_id"], "Qwen/Qwen3.5-4B")
        self.assertEqual(out["base_model_repo"], "Qwen/Qwen3.5-4B")
        self.assertNotIn("output/data/corpus", out["training"]["corpus"])
        self.assertEqual(out["training"]["steps"], 20000)
        # 原始配置不被原地修改
        self.assertEqual(cfg["model_id"], "models/Qwen3.5-4B")

        nonlocal_cfg = {"training": {"corpus": "wikipedia"}}
        keep = publish.sanitize_config(nonlocal_cfg, "org/model")
        self.assertEqual(keep["training"]["corpus"], "wikipedia")

    def test_model_card_has_no_placeholders(self):
        cfg = {
            "layer": 12,
            "d_model": 1536,
            "d_sae": 8192,
            "activation": "topk",
            "top_k": 64,
            "training": {"steps": 20000, "tokens": 100, "fvu": 0.1, "l0": 64},
        }
        card = publish.build_model_card(
            cfg, "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
            "someone/ningyo-sae-deepseek-r1-qwen-1.5b",
            "https://github.com/someone/ningyo-emotion-sae-experiment")
        self.assertIn("snapshot_download(\"someone/ningyo-sae-deepseek-r1-qwen-1.5b\")", card)
        self.assertIn("https://github.com/someone/ningyo-emotion-sae-experiment", card)
        self.assertNotIn("<你的用户名>", card)
        self.assertNotIn("<这个仓库>", card)
        self.assertNotIn("load_sae(\"someone/", card)

    def test_model_card_with_repo_subdir(self):
        cfg = {"layer": 21, "d_model": 2560, "d_sae": 8192,
               "activation": "topk", "top_k": 64, "training": {}}
        card = publish.build_model_card(
            cfg, "Qwen/Qwen3.5-4B",
            "someone/ningyo-emotion-sae-models",
            "https://github.com/someone/repo", "sae_qwen3_5_4b")
        self.assertIn("# ningyo-emotion-sae-models/sae_qwen3_5_4b", card)
        self.assertIn(
            'snapshot_download("someone/ningyo-emotion-sae-models", '
            'allow_patterns=["sae_qwen3_5_4b/*"])', card)
        self.assertIn('Path(root) / "sae_qwen3_5_4b"', card)

    def test_main_packages_files(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "sae"
            out = Path(td) / "hf"
            src.mkdir()
            (src / "sae.safetensors").write_bytes(b"dummy")
            (src / "config.json").write_text(json.dumps({
                "model_id": "models/glm-4-9b-chat-hf",
                "layer": 26,
                "d_model": 4096,
                "d_sae": 16384,
                "activation": "topk",
                "top_k": 64,
                "weight_files": {"all": "sae.safetensors"},
                "training": {"steps": 10, "corpus": "./data/corpus"},
            }), encoding="utf-8")

            rc = publish.main([
                "--sae", str(src), "--out-dir", str(out),
                "--repo-id", "someone/ningyo-sae-glm4_9b",
                "--repo-subdir", "sae_glm4_9b",
                "--code-repo", "https://github.com/someone/repo",
            ])
            self.assertEqual(rc, 0)
            self.assertTrue((out / "sae.safetensors").exists())
            published = json.loads((out / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(published["model_id"], "THUDM/glm-4-9b-chat-hf")
            self.assertNotIn("./data/corpus", published["training"]["corpus"])
            card = (out / "README.md").read_text(encoding="utf-8")
            self.assertIn("someone/ningyo-sae-glm4_9b", card)
            self.assertIn('allow_patterns=["sae_glm4_9b/*"]', card)
            self.assertNotIn("<你的用户名>", card)


if __name__ == "__main__":
    unittest.main()
