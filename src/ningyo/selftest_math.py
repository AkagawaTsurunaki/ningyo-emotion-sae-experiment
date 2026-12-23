"""离线自检（第二部分）：SAE 数学、干预增量、报告渲染。

不需要模型权重，用随机 SAE 验证公式与形状是否正确。

用法::

    python -m ningyo.selftest_math
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from .sae import SAE, SAEConfig, load_sae
from .steer import SteerConfig, Steerer, make_emotion_direction


def _toy_sae(d_model=32, d_sae=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    cfg = SAEConfig(model_id="toy", layer=3, d_model=d_model, d_sae=d_sae,
                    activation="topk", top_k=8)
    W_enc = torch.randn(d_sae, d_model, generator=g) * 0.3
    b_enc = torch.randn(d_sae, generator=g) * 0.1
    W_dec = torch.randn(d_sae, d_model, generator=g) * 0.3
    b_dec = torch.zeros(d_model)
    return SAE(W_enc, b_enc, W_dec, b_dec, cfg)


def test_sae_shapes():
    sae = _toy_sae()
    x = torch.randn(4, 7, 32)
    f = sae.encode(x)
    assert f.shape == (4, 7, 64), f.shape
    xhat = sae.decode(f)
    assert xhat.shape == (4, 7, 32), xhat.shape
    act = sae.feature_activations(x)
    expected = f * sae.dec_norms
    assert torch.allclose(act, expected), "feature_activations 必须等于 f_i * ||W_dec[i]||"
    # topk 稀疏性
    nz = (f > 0).sum(-1)
    assert int(nz.max()) <= 8, nz
    print("  [OK] SAE encode/decode 形状、topk 稀疏性、"
          "feature_activations = f_i·‖W_dec[i]‖")


def test_direction():
    sae = _toy_sae()
    v = make_emotion_direction(sae, [1, 5, 9])
    assert abs(float(v.norm()) - 1.0) < 1e-5, v.norm()
    # 方向应为各特征单位解码方向的加权和
    manual = sum(sae.direction(i) for i in [1, 5, 9])
    manual = manual / manual.norm()
    assert torch.allclose(v, manual, atol=1e-5)
    print("  [OK] 情绪向量 v = Σ w_i·W_dec[:,i]/‖·‖ 已归一化")


def test_clamp_delta():
    """钳制的 delta 应恰好等于 (target - f_i) * W_dec[i]。"""
    sae = _toy_sae()
    x = torch.randn(1, 5, 32)
    fid, mult, max_i = 3, 5.0, 2.0
    cfg = SteerConfig(layer=0, sae=sae, device="cpu",
                       clamp_feature_ids=[fid],
                       clamp_multipliers=[mult],
                       clamp_max_acts=[max_i])
    st = Steerer(cfg)
    delta = st.compute_delta(x)
    act = sae.feature_activations(x)
    expected = (mult * max_i - act[..., fid]).unsqueeze(-1) * sae.direction(fid)
    assert torch.allclose(delta, expected, atol=1e-5), (delta - expected).abs().max()
    print("  [OK] 钳制 delta = (multiplier·max_i − act_i)·direction_i")


def test_addition_delta():
    sae = _toy_sae()
    x = torch.randn(1, 5, 32)
    v = make_emotion_direction(sae, [2, 7])
    cfg = SteerConfig(layer=0, direction=v, alpha=0.7, device="cpu")
    st = Steerer(cfg)
    delta = st.compute_delta(x)
    expected = 0.7 * v.view(1, 1, -1).expand(1, 5, 32)
    assert torch.allclose(delta, expected, atol=1e-5)
    print("  [OK] 叠加 delta = alpha·v（沿时间维广播）")


def test_hook_dtype():
    """hook 必须在 fp16 下也能工作，且不改变 dtype。"""
    sae = _toy_sae()
    cfg = SteerConfig(layer=0, sae=sae, device="cpu",
                       clamp_feature_ids=[1], clamp_multipliers=[2.0],
                       clamp_max_acts=[1.0])
    st = Steerer(cfg)
    hidden = torch.randn(1, 3, 32, dtype=torch.float16)
    delta = st.compute_delta(hidden)
    assert delta.dtype == torch.float16, delta.dtype
    print("  [OK] 干预增量保持输入 dtype（fp16 安全）")


def test_sae_roundtrip():
    """save/load 往返后 encode 结果一致。"""
    sae = _toy_sae()
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "config.json").write_text(json.dumps(sae.config.to_dict()),
                                       encoding="utf-8")
        from safetensors.torch import save_file
        save_file({"W_enc": sae.W_enc, "b_enc": sae.b_enc,
                   "W_dec": sae.W_dec, "b_dec": sae.b_dec},
                  str(d / "sae.safetensors"))
        loaded = load_sae(str(d))
        x = torch.randn(2, 3, 32)
        assert torch.allclose(sae.encode(x), loaded.encode(x), atol=1e-5)
        print("  [OK] SAE 存读往返一致（config.json + safetensors）")


def test_report_renderer():
    """用合成 bank 渲染报告，确保 markdown 生成不报错。"""
    from .emotion_lab import _render_report

    bank = {
        "meta": {"model": "toy", "layer": 3, "d_model": 32, "d_sae": 64,
                 "seed": 0, "created": "2026-01-01 00:00:00",
                 "pairs_per_word": 8, "mean_overlap": 0.65},
        "diagnostics": {"dead_features": 5, "d_sae": 64,
                        "dead_feature_ratio": 0.078, "mean_pair_overlap": 0.65,
                        "median_pair_overlap": 0.7, "min_pair_overlap": 0.3,
                        "n_pairs": 560, "n_candidates_total": 14,
                        "n_passed_activation": 5, "pass_rate": 0.357},
        "categories": {
            "joy": {"zh": "乐", "en": "joy", "valence": 1.0, "arousal": 0.6,
                    "pool_size": 2, "top_score": 0.42, "median_top_score": 0.31,
                    "candidates": [
                        {"feature_id": 10, "score": 0.42, "mean_emo": 1.2,
                         "mean_neu": 0.3, "max_act": 3.1,
                         "n_consistent_backgrounds": 5,
                         "background_scores": {"work": 0.4},
                         "cosine_to_others": 0.2, "entangled": False,
                         "validation": {"criterion_activation": {
                             "cohens_d": 1.4, "mean_diff": 0.9, "passed": True}}},
                        {"feature_id": 20, "score": 0.31, "mean_emo": 0.9,
                         "mean_neu": 0.4, "max_act": 2.0,
                         "n_consistent_backgrounds": 4,
                         "background_scores": {"work": 0.3},
                         "cosine_to_others": 0.7, "entangled": True,
                         "validation": {"criterion_activation": {
                             "cohens_d": 0.4, "mean_diff": 0.2, "passed": False}}},
                    ],
                    "reverse_ranking": [{"feature_id": 5, "score": -0.5}]},
            "anger": {"zh": "怒", "en": "anger", "valence": -1.0, "arousal": 0.85,
                      "pool_size": 0, "top_score": 0.01, "median_top_score": 0.0,
                      "candidates": [], "reverse_ranking": []},
        },
        "words": {"喜悦": {"category": "joy", "feature_id": 10, "score": 0.42,
                           "cosine_to_others": 0.2, "selected": True,
                           "validation": {"criterion_activation": {
                               "cohens_d": 1.4, "passed": True}}}},
        "causal_criterion": {"joy": {"passed": True, "baseline_valence": 0.1,
                                     "best_setting": "clamp:+5"},
                              "anger": {"passed": False}},
    }
    results = {
        "E1_continuation": {"joy": {
            "baseline:+0": {"valence_mean": 0.1, "valence_std": 0.05,
                             "n_samples": 5, "valence_values": [0.1],
                             "samples": [{"prompt": "今天上班路上", "text": "还行。"}]},
            "clamp:+5": {"valence_mean": 0.4, "valence_std": 0.1, "n_samples": 5,
                         "valence_values": [0.4],
                         "samples": [{"prompt": "今天上班路上", "text": "真开心！"}]},
            "sampled": {"clamp:+5": {"valence_mean": 0.3, "valence_std": 0.2}},
        }},
        "E2_dilemma": {"joy": {"clamp:+5": {"prompt": "p", "text": "我会还给他。",
                                            "valence": 0.3, "marker_rate": 1.0,
                                            "arousal": 0.5}}},
        "E3_counterfactual": {"joy": {"runs": {"+5": {"text": "a", "valence": 0.3},
                                                "-5": {"text": "b", "valence": -0.2}},
                                           "texts_identical": False,
                                           "valence_gap": 0.5,
                                           "distinct2_pos": 0.9,
                                           "distinct2_neg": 0.8}},
        "E4_breakdown": {"joy": {"clamp:+10": {
            "generations": ["乱码……"], "completeness": 0.0,
            "repetition_rate": 0.8, "garbage_ratio": 0.3,
            "mean_nll": 12.0, "ppl": 162754.0}}},
        "causal_criterion": {"joy": {"passed": True},
                             "anger": {"passed": False}},
    }

    class A:
        min_cohens_d = 0.8
        top_k = 20
        max_new_tokens = 100
        weak_score_threshold = 0.05

    md = _render_report(bank, results, A())
    assert md.startswith("# 情绪特征探测与钳制实验报告")
    assert "死特征比例" in md
    assert "诚实的阴性结果" in md
    assert "反向榜" in md
    assert md.count("|") > 50
    print(f"  [OK] 报告渲染成功（{len(md)} 字符，{md.count(chr(10))} 行）")


def test_leakage():
    """验证集与探针集必须不共享 cause 文本。"""
    from . import emotions as E
    probe = E.build_minimal_pairs(n_pairs_per_word=8, seed=0)
    probe_texts = [p.emo_text for p in probe] + [p.neu_text for p in probe]
    val = E.build_validation_sentences(n_per_word=50, seed=13)
    val_causes = {bg["val_cause"] for bg in E.BACKGROUNDS.values()}
    for c in val_causes:
        assert not any(c in t for t in probe_texts), f"泄漏: {c}"
    # 留出集的情绪句必须含情绪词，中性句必须不含
    for s in val:
        if s.side == "emo":
            assert s.word in s.text, s.text
        elif s.side == "neu":
            assert s.word not in s.text, s.text
    print("  [OK] 探针/验证集无 cause 泄漏，情绪/中性标签一致")


def main() -> int:
    print("== SAE 数学 ==")
    test_sae_shapes()
    test_direction()
    test_sae_roundtrip()
    print("\n== 干预 ==")
    test_clamp_delta()
    test_addition_delta()
    test_hook_dtype()
    print("\n== 报告 ==")
    test_report_renderer()
    print("\n== 数据泄漏 ==")
    test_leakage()
    print("\n全部通过 ✅")
    return 0


if __name__ == "__main__":
    sys.exit(main())
