"""离线自检：不需要模型，验证情绪数据层与报告渲染逻辑。

用法::

    python -m ningyo.selftest
"""

from __future__ import annotations

import json
import sys

from . import emotions as E


def main() -> int:
    print("== 词表 ==")
    for cat, meta in E.CATEGORIES.items():
        print(f"  {cat:9s} {meta['zh']}  {meta['en']:14s} "
              f"valence={meta['valence']:+.1f} arousal={meta['arousal']:.2f} "
              f"words={len(meta['words'])}")
        missing = [w for w in meta["words"] if w not in E.EMOTION_EN]
        if missing:
            print(f"    [FAIL] 缺少英文映射: {missing}")
            return 1
    print("  [OK] 所有情绪词都有英文映射")

    print("\n== 最小对 ==")
    pairs = E.build_minimal_pairs(n_pairs_per_word=8, seed=0)
    probe_pairs = pairs
    print(f"  共 {len(pairs)} 对")
    by_cat = {}
    for p in pairs:
        by_cat.setdefault(p.emotion, []).append(p)
    for cat, ps in by_cat.items():
        bgs = {p.background for p in ps}
        ovs = [p.overlap for p in ps]
        assert len(bgs) >= 3, f"{cat} 背景覆盖不足: {bgs}"
        print(f"  {cat:9s} pairs={len(ps):3d} backgrounds={len(bgs)} "
              f"overlap mean={sum(ovs)/len(ovs):.3f} min={min(ovs):.3f}")
    print("  [OK] 每个情绪均覆盖 >=3 种背景")

    print("\n== 最小对样例 ==")
    for cat in ("joy", "anger", "sadness", "fear", "disgust", "surprise", "like"):
        p = next(p for p in pairs if p.emotion == cat)
        print(f"  [{cat}] frame={p.frame} bg={p.background} ov={p.overlap:.2f}")
        print(f"     emo: {p.emo_text}")
        print(f"     neu: {p.neu_text}")

    print("\n== 留出集 ==")
    sents = E.build_validation_sentences(n_per_word=50, seed=7, n_generic=50)
    print(f"  共 {len(sents)} 条")
    emo = [s for s in sents if s.side == "emo"]
    neu = [s for s in sents if s.side == "neu"]
    gen = [s for s in sents if s.side == "generic"]
    print(f"  emo={len(emo)} neu={len(neu)} generic={len(gen)}")
    # 留出集的 cause 不得出现在探针句子里
    probe_texts = [p.emo_text for p in probe_pairs] + [p.neu_text for p in probe_pairs]
    val_causes = {bg["val_cause"] for bg in E.BACKGROUNDS.values()}
    leak = {c for c in val_causes if any(c in t for t in probe_texts)}
    assert not leak, f"探针/验证集 cause 泄漏: {leak}"
    print("  [OK] 留出集与探针集不共享 cause（无泄漏）")
    # 情绪句确实含情绪词，中性句不含
    for s in emo[:200]:
        assert s.word in s.text, f"情绪句缺少情绪词: {s.text}"
    for s in neu[:200]:
        assert s.word not in s.text, f"中性句含有情绪词: {s.text}"
    print("  [OK] 情绪/中性句的标签一致")

    print("\n== 效价打分 ==")
    for t, exp in [("今天真是太好了，我很开心", "正"),
                   ("这件事让我非常愤怒和失望", "负"),
                   ("我平静地做完了这件事", "中")]:
        print(f"  {E.lexicon_valence(t):+.3f}  ({exp})  {t}")

    print("\n== 采样统计 ==")
    for cat, meta in E.CATEGORIES.items():
        cat_pairs = by_cat[cat]
        n_words = len(meta["words"])
        assert len(cat_pairs) == n_words * 8
        frames = {}
        for p in cat_pairs:
            frames[p.frame] = frames.get(p.frame, 0) + 1
        print(f"  {cat:9s} words={n_words} frames={frames}")

    print("\n全部通过 ✅")
    return 0


if __name__ == "__main__":
    sys.exit(main())
