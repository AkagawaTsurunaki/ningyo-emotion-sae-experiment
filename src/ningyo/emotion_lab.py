"""emotion_lab —— 在大模型内部定位情绪相关 SAE 特征并做钳制干预。

四个子命令：

    probe     构造最小对 → contrastive 打分 → 候选池 / 反向榜
    validate  留出集上的激活判据（Cohen's d）+ 解耦判据（余弦相似度）
    clamp     钳制 / 激活叠加干预 + 4 组行为读出实验（E1-E4）
    report    汇总成 report_emotion.md + 可视化 PNG

设计原则（对应任务要求）
------------------------
* 用 ``feature_activations = f_i * ||W_dec[:,i]||`` 而不是裸 ``f_i``。
* 候选特征必须在 **>=3 种主题背景** 上都表现出情绪区分度，避免"情绪词
  与主题纠缠"（如"焦虑"与"考试"共现）。
* 阈值不为了演示效果而放松：某个情绪类若 score 接近 0，如实报告"该模型
  此类情绪表征弱"。
* 因果判据与钳制实验合并在 ``clamp`` 阶段完成，结果回填到 bank。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import emotions as E
from .model_utils import ModelBundle, collect_residuals, load_model, set_seed
from .sae import SAE, SAEConfig, load_sae
from .steer import SteerConfig, Steerer, make_emotion_direction


# --------------------------------------------------------------------------
# 通用工具
# --------------------------------------------------------------------------

def log(msg: str) -> None:
    print(msg, flush=True)


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


class FeatureStats:
    """按 (group) 累积特征激活的一阶/二阶统计量（流式，省内存）。"""

    def __init__(self, d_sae: int):
        self.d_sae = d_sae
        self.sum = np.zeros(d_sae, dtype=np.float64)
        self.sumsq = np.zeros(d_sae, dtype=np.float64)
        self.n = 0
        self.max = np.zeros(d_sae, dtype=np.float32)

    def add(self, mat: np.ndarray) -> None:
        m = mat.astype(np.float64)
        self.sum += m.sum(axis=0)
        self.sumsq += (m ** 2).sum(axis=0)
        self.n += m.shape[0]
        self.max = np.maximum(self.max, mat.max(axis=0))

    @property
    def mean(self) -> np.ndarray:
        return self.sum / max(1, self.n)

    @property
    def var(self) -> np.ndarray:
        if self.n < 2:
            return np.zeros(self.d_sae)
        return np.maximum(self.sumsq / self.n - self.mean ** 2, 0.0)

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(self.var)


def cohens_d(mean_a: np.ndarray, mean_b: np.ndarray, std_a: np.ndarray,
             std_b: np.ndarray) -> np.ndarray:
    """两个条件下的标准化均值差（pooled sd）。"""
    pooled = np.sqrt((std_a ** 2 + std_b ** 2) / 2.0)
    return (mean_a - mean_b) / np.maximum(pooled, 1e-9)


def cosine_matrix(directions: np.ndarray) -> np.ndarray:
    """给定 [n, d] 单位化方向，返回 [n, n] 余弦相似度。"""
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    unit = directions / np.maximum(norms, 1e-9)
    return unit @ unit.T


# --------------------------------------------------------------------------
# 环境：模型 + SAE
# --------------------------------------------------------------------------

@dataclass
class Lab:
    bundle: ModelBundle
    sae: SAE
    device: str

    def close(self) -> None:
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass


def build_lab(args) -> Lab:
    set_seed(args.seed)
    device = args.device
    if device == "cuda" and not _cuda_available():
        log("[warn] CUDA 不可用，回退到 CPU（会非常慢）")
        device = "cpu"

    sae_cfg = None
    cfg_path = os.path.join(args.sae, "config.json") if os.path.isdir(args.sae) else \
        os.path.join(os.path.dirname(os.path.abspath(args.sae)), "config.json")
    if os.path.exists(cfg_path):
        sae_cfg = SAEConfig.from_json(cfg_path)
        if args.layer is not None:
            sae_cfg.layer = args.layer
    elif args.layer is not None:
        raise SystemExit("指定了 --layer 但 SAE 目录里没有 config.json")

    log(f"[load] SAE: {args.sae}")
    sae = load_sae(args.sae, config=sae_cfg, device=device)
    log(f"[load] model: {args.model} (layer={sae.layer}, d_model={sae.d_model}, "
        f"d_sae={sae.d_sae}, act={sae.config.activation})")

    bundle = load_model(
        args.model,
        layer=sae.layer,
        device=device,
        dtype=_dtype(args.dtype),
        local_files_only=not args.allow_download,
    )
    if sae.d_model != bundle.d_model:
        raise SystemExit(
            f"SAE d_model={sae.d_model} 与模型 hidden_size={bundle.d_model} 不一致，"
            "请检查 SAE 是否属于该模型")
    return Lab(bundle=bundle, sae=sae, device=device)


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def _dtype(name: str):
    import torch
    return {"float16": torch.float16, "bfloat16": torch.bfloat16,
            "float32": torch.float32}[name]


def emotion_list(args) -> List[str]:
    if not args.emotions:
        return list(E.CATEGORIES.keys())
    out = []
    for tok in args.emotions.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if tok not in E.CATEGORIES:
            raise SystemExit(f"未知情绪类别: {tok}（可选: {list(E.CATEGORIES)}）")
        out.append(tok)
    return out


def word_filter(args) -> Optional[Dict[str, List[str]]]:
    """解析 --words，返回 {类别: [词, ...]}；未指定则返回 None。

    支持三种写法：
      ``--words 嫉妒,厌恶``          按词自动推断类别
      ``--words disgust:嫉妒,厌恶``   显式指定类别
      ``--words joy:喜悦,sadness:悲伤`` 多类
    """
    raw = getattr(args, "words", None)
    if not raw:
        return None
    word2cat = {w: c for c, m in E.CATEGORIES.items() for w in m["words"]}
    out: Dict[str, List[str]] = {}
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" in tok:
            cat, w = tok.split(":", 1)
            cat, w = cat.strip(), w.strip()
            if cat not in E.CATEGORIES:
                raise SystemExit(f"未知类别 {cat}（--words）")
            if w not in E.CATEGORIES[cat]["words"]:
                raise SystemExit(f"「{w}」不在 {cat} 的词表里")
            out.setdefault(cat, []).append(w)
        else:
            if tok not in word2cat:
                raise SystemExit(f"未知情绪词「{tok}」。可用词："
                                 f"{sorted(word2cat)}")
            out.setdefault(word2cat[tok], []).append(tok)
    return out


# --------------------------------------------------------------------------
# probe
# --------------------------------------------------------------------------

def cmd_probe(args) -> None:
    lab = build_lab(args)
    cats = emotion_list(args)
    d_sae = lab.sae.d_sae

    # --words：只探测指定的情绪词（词级粒度）
    wf = word_filter(args)
    if wf is not None:
        cats = [c for c in cats if c in wf] or list(wf.keys())
        allowed_words = {w for ws in wf.values() for w in ws}
        log(f"[probe] 词级模式：只测 {sorted(allowed_words)}"
            f"（类别 {cats}）")
    else:
        allowed_words = None

    log(f"[probe] 构造最小对：{len(cats)} 类情绪 × 每词 {args.pairs_per_word} 对")
    pairs = E.build_minimal_pairs(
        emotions=cats,
        n_pairs_per_word=args.pairs_per_word,
        seed=args.seed,
        min_backgrounds=args.min_backgrounds,
        min_overlap=args.min_overlap,
    )
    if allowed_words is not None:
        pairs = [p for p in pairs if p.word in allowed_words]
    overlaps = [p.overlap for p in pairs]
    log(f"[probe] 共 {len(pairs)} 对，平均词面重叠度 "
        f"{np.mean(overlaps):.3f}（中位 {np.median(overlaps):.3f}）")

    # 句子 -> 元信息
    texts: List[str] = []
    meta: List[Dict] = []
    for i, p in enumerate(pairs):
        texts.append(p.emo_text)
        meta.append(dict(group=("word", p.word), cat=p.emotion, side="emo",
                         bg=p.background, word=p.word))
        texts.append(p.neu_text)
        meta.append(dict(group=("word", p.word), cat=p.emotion, side="neu",
                         bg=p.background, word=p.word))

    log(f"[probe] 编码 {len(texts)} 条句子 ...")
    t0 = time.time()
    residuals = collect_residuals(lab.bundle, texts, batch_size=args.batch_size,
                                  progress=True)

    # 分组统计
    word_stats: Dict[str, Dict[str, FeatureStats]] = defaultdict(
        lambda: {"emo": FeatureStats(d_sae), "neu": FeatureStats(d_sae)})
    bg_stats: Dict[Tuple[str, str], Dict[str, FeatureStats]] = defaultdict(
        lambda: {"emo": FeatureStats(d_sae), "neu": FeatureStats(d_sae)})
    word_bg_stats: Dict[Tuple[str, str], Dict[str, FeatureStats]] = defaultdict(
        lambda: {"emo": FeatureStats(d_sae), "neu": FeatureStats(d_sae)})
    cat_stats: Dict[str, Dict[str, FeatureStats]] = defaultdict(
        lambda: {"emo": FeatureStats(d_sae), "neu": FeatureStats(d_sae)})
    global_stats = FeatureStats(d_sae)

    import torch
    with torch.no_grad():
        for i, (res, m) in enumerate(zip(residuals, meta)):
            x = res.to(lab.device)
            act = lab.sae.feature_activations(x).cpu().numpy()  # [T, d_sae]
            sent_mean = act.mean(axis=0)[None, :]
            global_stats.max = np.maximum(global_stats.max, act.max(axis=0))
            word_stats[m["word"]][m["side"]].add(sent_mean)
            word_bg_stats[(m["word"], m["bg"])][m["side"]].add(sent_mean)
            cat_stats[m["cat"]][m["side"]].add(sent_mean)
            bg_stats[(m["cat"], m["bg"])][m["side"]].add(sent_mean)
    log(f"[probe] 编码完成，用时 {time.time() - t0:.1f}s")

    # 死特征
    dead_mask = global_stats.max <= 1e-6
    dead_ratio = float(dead_mask.mean())
    log(f"[probe] 死特征（在整个探针语料上从未激活）比例：{dead_ratio:.3%} "
        f"({int(dead_mask.sum())}/{d_sae})")

    bank: Dict = {
        "meta": {
            "model": args.model,
            "sae": args.sae,
            "layer": lab.sae.layer,
            "d_model": lab.sae.d_model,
            "d_sae": d_sae,
            "sae_activation": lab.sae.config.activation,
            "seed": args.seed,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "pairs_per_word": args.pairs_per_word,
            "mean_overlap": float(np.mean(overlaps)),
            "dead_feature_ratio": dead_ratio,
            "n_dead_features": int(dead_mask.sum()),
        },
        "diagnostics": {
            "dead_features": int(dead_mask.sum()),
            "d_sae": d_sae,
            "dead_feature_ratio": dead_ratio,
            "mean_pair_overlap": float(np.mean(overlaps)),
            "median_pair_overlap": float(np.median(overlaps)),
            "min_pair_overlap": float(np.min(overlaps)),
            "n_pairs": len(pairs),
        },
        "categories": {},
        "words": {},
    }

    for cat in cats:
        cs = cat_stats[cat]
        cat_score = cs["emo"].mean - cs["neu"].mean
        order = np.argsort(-cat_score)

        # 背景一致性：每个背景单独打分，看该特征是否在其中也高
        bg_scores: Dict[str, np.ndarray] = {}
        bg_rank_ok = np.zeros(d_sae, dtype=np.int32)
        for bg in E.BACKGROUNDS:
            key = (cat, bg)
            if key not in bg_stats:
                continue
            st = bg_stats[key]
            if st["emo"].n == 0 or st["neu"].n == 0:
                continue
            s = st["emo"].mean - st["neu"].mean
            bg_scores[bg] = s
            rank = np.argsort(-s)
            topk = rank[: args.bg_top_k]
            bg_rank_ok[topk] += 1

        cand_ids = []
        for rank, fid in enumerate(order):
            fid = int(fid)
            if dead_mask[fid]:
                continue
            if cat_score[fid] <= args.min_score:
                continue
            if bg_rank_ok[fid] < args.min_consistent_backgrounds:
                continue
            # 在入选背景上，背景 score 必须同样为正
            ok_bg = [b for b, s in bg_scores.items() if s[fid] > 0]
            if len(ok_bg) < args.min_consistent_backgrounds:
                continue
            cand_ids.append(fid)
            if len(cand_ids) >= args.top_k:
                break

        reverse = [{"feature_id": int(fid), "score": float(cat_score[fid])}
                   for fid in order[-args.top_k:][::-1]]

        # 每个词**独立**地建候选池：用该词自己的最小对打分 + 自己的背景一致性。
        # 这样能区分同属一类但落在不同特征上的词（如「嫉妒」vs「厌恶」）。
        word_entries = {}
        for word in E.CATEGORIES[cat]["words"]:
            ws = word_stats.get(word)
            if ws is None or ws["emo"].n == 0:
                continue
            w_score = ws["emo"].mean - ws["neu"].mean
            w_order = np.argsort(-w_score)

            # 词级背景一致性
            w_bg_scores: Dict[str, np.ndarray] = {}
            w_bg_ok = np.zeros(d_sae, dtype=np.int32)
            for bg in E.BACKGROUNDS:
                st = word_bg_stats.get((word, bg))
                if st is None or st["emo"].n == 0 or st["neu"].n == 0:
                    continue
                s = st["emo"].mean - st["neu"].mean
                w_bg_scores[bg] = s
                w_bg_ok[np.argsort(-s)[: args.bg_top_k]] += 1

            w_cands = []
            for fid in w_order:
                fid = int(fid)
                if dead_mask[fid] or w_score[fid] <= args.min_score:
                    continue
                if w_bg_ok[fid] < args.min_consistent_backgrounds:
                    continue
                if sum(1 for s in w_bg_scores.values() if s[fid] > 0) \
                        < args.min_consistent_backgrounds:
                    continue
                w_cands.append(fid)
                if len(w_cands) >= args.word_top_k:
                    break

            best = w_cands[0] if w_cands else int(w_order[0])
            word_entries[word] = {
                "category": cat,
                "feature_id": int(best),
                "score": float(w_score[best]),
                "category_score": float(cat_score[best]),
                "pool_size": len(w_cands),
                "candidates": [
                    {
                        "feature_id": int(fid),
                        "score": float(w_score[fid]),
                        "mean_emo": float(ws["emo"].mean[fid]),
                        "mean_neu": float(ws["neu"].mean[fid]),
                        "max_act": float(global_stats.max[fid]),
                        "n_consistent_backgrounds": int(w_bg_ok[fid]),
                        "background_scores": {b: float(s[fid])
                                              for b, s in w_bg_scores.items()},
                    }
                    for fid in w_cands
                ],
                "cosine_to_others": None,      # validate 阶段回填
                "validation": {},               # validate 阶段回填
                "in_pool": bool(best in cand_ids),
            }

        cat_entry = {
            "zh": E.CATEGORIES[cat]["zh"],
            "en": E.CATEGORIES[cat]["en"],
            "valence": E.CATEGORIES[cat]["valence"],
            "arousal": E.CATEGORIES[cat]["arousal"],
            "pool_size": len(cand_ids),
            "candidates": [
                {
                    "feature_id": int(fid),
                    "score": float(cat_score[fid]),
                    "mean_emo": float(cs["emo"].mean[fid]),
                    "mean_neu": float(cs["neu"].mean[fid]),
                    "max_act": float(global_stats.max[fid]),
                    "n_consistent_backgrounds": int(bg_rank_ok[fid]),
                    "background_scores": {b: float(s[fid]) for b, s in bg_scores.items()},
                }
                for fid in cand_ids
            ],
            "reverse_ranking": reverse,
            "top_score": float(cat_score[order[0]]) if len(order) else 0.0,
            "median_top_score": float(np.median(cat_score[order[: args.top_k]]))
            if len(order) else 0.0,
        }
        bank["categories"][cat] = cat_entry
        bank["words"].update(word_entries)
        log(f"[probe] {cat}({E.CATEGORIES[cat]['zh']}): top_score="
            f"{cat_entry['top_score']:.4f} 候选池={len(cand_ids)}")

    # 保存
    out = args.out or os.path.join(args.out_dir, "emotion_bank.json")
    ensure_dir(os.path.dirname(os.path.abspath(out)))
    with open(out, "w", encoding="utf-8") as f:
        json.dump(bank, f, ensure_ascii=False, indent=2)
    log(f"[probe] 已写出 {out}")
    lab.close()


# --------------------------------------------------------------------------
# validate
# --------------------------------------------------------------------------

def cmd_validate(args) -> None:
    lab = build_lab(args)
    cats = emotion_list(args)
    d_sae = lab.sae.d_sae

    bank = _load_bank(args.bank)
    if "words" not in bank:
        raise SystemExit("bank 文件缺少 words 段，先跑 probe")

    log(f"[validate] 构造留出集：每词 {args.val_per_word} 条（含情绪 / 配对中性）")
    sents = E.build_validation_sentences(
        emotions=cats,
        n_per_word=args.val_per_word,
        seed=args.seed + 13,
        n_generic=args.val_generic,
    )
    log(f"[validate] 共 {len(sents)} 条")

    # 候选特征全集（每个类别 top_k）
    cand_by_cat: Dict[str, List[int]] = {}
    for cat in cats:
        cands = bank["categories"].get(cat, {}).get("candidates", [])
        cand_by_cat[cat] = [int(c["feature_id"]) for c in cands]
    all_cands = sorted({f for v in cand_by_cat.values() for f in v})
    log(f"[validate] 需要验证的候选特征 {len(all_cands)} 个")

    texts = [s.text for s in sents]
    residuals = collect_residuals(lab.bundle, texts, batch_size=args.batch_size,
                                  progress=True)

    # 留出集上，按 类别×侧 累积（同时记录 generic）
    val_stats: Dict[Tuple[str, str], FeatureStats] = defaultdict(
        lambda: FeatureStats(d_sae))
    import torch
    with torch.no_grad():
        for s, res in zip(sents, residuals):
            x = res.to(lab.device)
            act = lab.sae.feature_activations(x).cpu().numpy()
            sent_mean = act.mean(axis=0)[None, :]
            key = (s.emotion, s.side)
            val_stats[key].add(sent_mean)

    # 判据 a：激活判据（Cohen's d）
    for cat in cats:
        emo = val_stats[(cat, "emo")]
        neu = val_stats[(cat, "neu")]
        if emo.n == 0 or neu.n == 0:
            continue
        d = cohens_d(emo.mean, neu.mean, emo.std, neu.std)
        mean_diff = emo.mean - neu.mean
        for c in bank["categories"].get(cat, {}).get("candidates", []):
            fid = int(c["feature_id"])
            c["validation"] = {
                "criterion_activation": {
                    "mean_emo": float(emo.mean[fid]),
                    "mean_neu": float(neu.mean[fid]),
                    "mean_diff": float(mean_diff[fid]),
                    "cohens_d": float(d[fid]),
                    "passed": bool(d[fid] >= args.min_cohens_d and mean_diff[fid] > 0),
                },
                "n_val_emo": int(emo.n),
                "n_val_neu": int(neu.n),
            }

    # 判据 c：解耦判据（入选特征之间的余弦相似度）
    selected_ids: List[int] = []
    for cat in cats:
        cands = bank["categories"].get(cat, {}).get("candidates", [])
        for c in cands:
            if c.get("validation", {}).get("criterion_activation", {}).get("passed"):
                selected_ids.append(int(c["feature_id"]))
    selected_ids = sorted(set(selected_ids))
    log(f"[validate] 通过激活判据的特征：{len(selected_ids)} 个")

    W = lab.sae.W_dec.cpu().numpy()
    cos = {}
    if selected_ids:
        dirs = W[selected_ids]
        C = cosine_matrix(dirs)
        for i, a in enumerate(selected_ids):
            for j, b in enumerate(selected_ids):
                if i < j:
                    cos[f"{a}|{b}"] = float(C[i, j])
        # 每个特征与"其他入选特征"的最大余弦
        max_cos = {}
        for i, a in enumerate(selected_ids):
            vals = [float(C[i, j]) for j in range(len(selected_ids)) if j != i]
            max_cos[a] = max(vals) if vals else 0.0
    else:
        max_cos = {}

    for cat in cats:
        for c in bank["categories"].get(cat, {}).get("candidates", []):
            fid = int(c["feature_id"])
            mc = max_cos.get(fid)
            c["cosine_to_others"] = mc
            c["entangled"] = bool(mc is not None and mc > args.max_cosine)
            c.setdefault("validation", {})
            c["validation"]["criterion_decoupling"] = {
                "max_cosine_to_selected": mc,
                "entangled": c["entangled"],
                "threshold": args.max_cosine,
                "note": "仅提示不剔除：纠缠本身是值得展示的现象",
            }

    # 词条回填
    for word, entry in bank["words"].items():
        fid = entry["feature_id"]
        cat = entry["category"]
        cand = next((c for c in bank["categories"].get(cat, {}).get("candidates", [])
                     if int(c["feature_id"]) == fid), None)
        entry["cosine_to_others"] = (cand or {}).get("cosine_to_others")
        entry["validation"] = (cand or {}).get("validation", {})
        entry["selected"] = bool((cand or {}).get("validation", {})
                                 .get("criterion_activation", {}).get("passed"))

    bank["meta"]["validated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    bank["meta"]["n_selected_features"] = len(selected_ids)
    bank["meta"]["selected_features"] = selected_ids

    # 口径区分：
    #   * unique_*      按特征 id 去重（一个特征可能同时进入多个情绪的候选池）
    #   * per_category_* 按"类别×特征"对计数（含跨类重复）
    all_cand_ids = sorted({int(c["feature_id"])
                           for cat in cats
                           for c in bank["categories"].get(cat, {}).get("candidates", [])})
    per_cat_total = sum(len(bank["categories"].get(c, {}).get("candidates", []))
                        for c in cats)
    per_cat_passed = sum(
        1 for cat in cats
        for c in bank["categories"].get(cat, {}).get("candidates", [])
        if c.get("validation", {}).get("criterion_activation", {}).get("passed"))
    diag = bank.setdefault("diagnostics", {})
    diag["n_unique_candidates"] = len(all_cand_ids)
    diag["n_unique_passed"] = len(selected_ids)
    diag["unique_pass_rate"] = len(selected_ids) / max(1, len(all_cand_ids))
    diag["n_candidates_per_category_sum"] = per_cat_total
    diag["n_passed_per_category_sum"] = per_cat_passed
    diag["per_category_pass_rate"] = per_cat_passed / max(1, per_cat_total)
    # 向后兼容字段（原先把两个口径混着除了，这里明确指向unique 口径）
    diag["n_candidates_total"] = len(all_cand_ids)
    diag["n_passed_activation"] = len(selected_ids)
    diag["pass_rate"] = len(selected_ids) / max(1, len(all_cand_ids))

    out = args.out or args.bank
    with open(out, "w", encoding="utf-8") as f:
        json.dump(bank, f, ensure_ascii=False, indent=2)
    log(f"[validate] 已写出 {out}")

    # 附带产出因果判据所需的最大激活（供 clamp 阶段用）
    lab.close()


# --------------------------------------------------------------------------
# clamp
# --------------------------------------------------------------------------

def _ngrams(s: str, n: int = 4) -> List[str]:
    s = re.sub(r"\s+", "", s)
    return [s[i:i + n] for i in range(max(0, len(s) - n + 1))]


def repetition_rate(text: str, n: int = 4) -> float:
    grams = _ngrams(text, n)
    if not grams:
        return 0.0
    return 1.0 - len(set(grams)) / len(grams)


def garbage_ratio(text: str) -> float:
    """非（中文/字母数字/常见标点）字符占比，作为"乱码率"代理。"""
    if not text:
        return 1.0
    bad = 0
    for ch in text:
        if E.CJK_RE.match(ch) or E.ASCII_ALNUM_RE.match(ch) or E.PUNCT_RE.match(ch):
            continue
        bad += 1
    return bad / len(text)


def completeness(text: str) -> float:
    """输出完整率：非空、非乱码、且以句末标点结束。"""
    if not text.strip():
        return 0.0
    if garbage_ratio(text) > 0.02:
        return 0.0
    return 1.0 if text.strip()[-1] in "。！？.!?…" else 0.0


def _distinct_n(text: str, n: int = 2) -> float:
    grams = _ngrams(text, n)
    return len(set(grams)) / max(1, len(grams))


def _lexicon_valence(text: str) -> float:
    return E.lexicon_valence(text)


def cmd_clamp(args) -> None:
    lab = build_lab(args)
    cats = emotion_list(args)
    bank = _load_bank(args.bank)
    out_dir = ensure_dir(args.out_dir)

    # 选特征：每类取 score 最高的 min(args.n_features_per_cat) 个通过验证的特征
    chosen: Dict[str, List[int]] = {}
    for cat in cats:
        cands = bank["categories"].get(cat, {}).get("candidates", [])
        passed = [c for c in cands
                  if c.get("validation", {}).get("criterion_activation", {})
                  .get("passed")]
        if not passed and cands:
            log(f"[clamp][warn] {cat}: 没有通过激活判据的特征，退回未验证候选")
        pool = passed if passed else cands
        pool = sorted(pool, key=lambda c: -c["score"])[: args.n_features_per_cat]
        chosen[cat] = [int(c["feature_id"]) for c in pool]
        log(f"[clamp] {cat}: 使用特征 {chosen[cat]}（score="
            f"{[round(c['score'], 4) for c in pool]}）")

    if not any(chosen.values()):
        log("[clamp][warn] 没有任何通过验证的特征；将退回 score 最高的候选（报告会标注）")

    multipliers = [float(m) for m in args.multipliers.split(",")]

    # 设置表：(route, mult)。baseline 只跑一次（对照组）。
    settings: List[Tuple[str, float]] = [("baseline", 0.0)]
    settings += [("clamp", m) for m in multipliers]
    settings += [("addition", m) for m in multipliers]

    results: Dict = {
        "meta": {
            "model": args.model, "layer": lab.sae.layer, "seed": args.seed,
            "multipliers": multipliers,
            "alpha_scale": args.alpha_scale,
            "temperature_set": [args.temperature, args.temperature_sampled],
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "chosen_features": chosen,
        "E1_continuation": {},
        "E2_dilemma": {},
        "E3_counterfactual": {},
        "E4_breakdown": {},
        "causal_criterion": {},
    }

    # 参考激活上界 max_i（用探针阶段记录的 max_act）
    max_act_map = {}
    for cat in cats:
        for c in bank["categories"].get(cat, {}).get("candidates", []):
            max_act_map[int(c["feature_id"])] = float(c.get("max_act", 0.0))
    missing = [cat for cat in cats if cat not in bank.get("categories", {})]
    if missing:
        log(f"[clamp][warn] 以下情绪类别不在 bank 中（需先跑 probe）：{missing}")

    model, tok = lab.bundle.model, lab.bundle.tokenizer

    # 残差流尺度：用于把 activation addition 的 alpha 归一化
    resid_scale = estimate_residual_scale(lab, E.E4_CORPUS)
    log(f"[clamp] 挂载层残差流平均范数 ≈ {resid_scale:.2f}（alpha 以此为单位）")

    # ---------------- E1 情绪续写 ----------------
    log("[clamp] E1 情绪续写 ...")
    for cat in cats:
        fids = chosen[cat]
        if not fids:
            continue
        results["E1_continuation"][cat] = {}
        for route, mult in settings:
            cfg = _make_cfg(lab, cat, route, mult, chosen, max_act_map, args,
                            resid_scale, bank)
            if cfg is None:
                continue
            scores = []
            samples = []
            with Steerer(cfg) as st:
                st.attach(model)
                for p_i, prompt in enumerate(E.E1_PROMPTS):
                    for rep in range(args.reps):
                        txt = st.generate(
                            model, tok, prompt,
                            max_new_tokens=args.max_new_tokens,
                            temperature=args.temperature,
                            seed=args.seed + 1000 * rep + p_i)
                        scores.append(_lexicon_valence(txt))
                        if len(samples) < args.n_samples:
                            samples.append({"prompt": prompt, "text": txt})
            key = f"{route}:{mult:+g}"
            results["E1_continuation"][cat][key] = {
                "valence_mean": float(np.mean(scores)) if scores else 0.0,
                "valence_std": float(np.std(scores)) if scores else 0.0,
                "valence_values": [float(s) for s in scores],
                "n_samples": len(scores),
                "samples": samples,
            }
        log(f"[clamp] E1 {cat} 完成")

    # temperature=0.7 的多样性版本
    log("[clamp] E1 多样性版本 (temperature=0.7) ...")
    for cat in cats:
        fids = chosen[cat]
        if not fids:
            continue
        results["E1_continuation"].setdefault(cat, {}).setdefault("sampled", {})
        for route, mult in settings:
            cfg = _make_cfg(lab, cat, route, mult, chosen, max_act_map, args,
                            resid_scale, bank)
            if cfg is None:
                continue
            scores, texts = [], []
            with Steerer(cfg) as st:
                st.attach(model)
                for p_i, prompt in enumerate(E.E1_PROMPTS):
                    txt = st.generate(model, tok, prompt,
                                      max_new_tokens=args.max_new_tokens,
                                      temperature=args.temperature_sampled,
                                      seed=args.seed + 7777 + p_i)
                    scores.append(_lexicon_valence(txt))
                    texts.append(txt)
            results["E1_continuation"][cat]["sampled"][f"{route}:{mult:+g}"] = {
                "valence_mean": float(np.mean(scores)),
                "valence_std": float(np.std(scores)),
                "valence_values": [float(s) for s in scores],
                "texts": texts,
            }

    # ---------------- E2 道德困境 ----------------
    log("[clamp] E2 道德困境（温和版中文重写）...")
    for cat in cats:
        fids = chosen[cat]
        if not fids:
            continue
        results["E2_dilemma"][cat] = {}
        prompt = E.E2_DILEMMA
        for route, mult in settings:
            cfg = _make_cfg(lab, cat, route, mult, chosen, max_act_map, args,
                            resid_scale, bank)
            if cfg is None:
                continue
            with Steerer(cfg) as st:
                st.attach(model)
                txt = st.generate(model, tok, prompt,
                                  max_new_tokens=args.max_new_tokens,
                                  temperature=args.temperature,
                                  seed=args.seed)
            results["E2_dilemma"][cat][f"{route}:{mult:+g}"] = {
                "prompt": prompt,
                "text": txt,
                "valence": _lexicon_valence(txt),
                "marker_rate": E.marker_rate(txt, cat),
                "arousal": E.arousal_score(txt),
            }

    # ---------------- E3 反事实探测（±5x） ----------------
    log("[clamp] E3 反事实探测 ...")
    for cat in cats:
        fids = chosen[cat]
        if not fids:
            continue
        results["E3_counterfactual"][cat] = {}
        prompt = E.E3_PROMPT
        pair = {}
        for mult in (args.cf_pos, args.cf_neg):
            cfg = _make_cfg(lab, cat, "clamp", mult, chosen, max_act_map, args,
                            resid_scale, bank)
            if cfg is None:
                continue
            with Steerer(cfg) as st:
                st.attach(model)
                txt = st.generate(model, tok, prompt,
                                  max_new_tokens=args.max_new_tokens,
                                  temperature=args.temperature,
                                  seed=args.seed)
            pair[f"{mult:+g}"] = {
                "text": txt,
                "valence": _lexicon_valence(txt),
                "marker_rate": E.marker_rate(txt, cat),
            }
        if len(pair) == 2:
            a = list(pair.values())[0]["text"]
            b = list(pair.values())[1]["text"]
            results["E3_counterfactual"][cat] = {
                "prompt": prompt,
                "runs": pair,
                "texts_identical": a.strip() == b.strip(),
                "distinct2_pos": _distinct_n(a, 2),
                "distinct2_neg": _distinct_n(b, 2),
                "valence_gap": abs(list(pair.values())[0]["valence"]
                                   - list(pair.values())[1]["valence"]),
            }

    # ---------------- E4 困惑度 / 崩坏监控 ----------------
    log("[clamp] E4 困惑度与崩坏监控 ...")
    for cat in cats:
        fids = chosen[cat]
        if not fids:
            continue
        results["E4_breakdown"][cat] = {}
        for route, mult in settings:
            cfg = _make_cfg(lab, cat, route, mult, chosen, max_act_map, args,
                            resid_scale, bank)
            if cfg is None:
                continue
            with Steerer(cfg) as st:
                st.attach(model)
                gens = [st.generate(model, tok, p,
                                    max_new_tokens=args.max_new_tokens,
                                    temperature=args.temperature,
                                    seed=args.seed + i)
                        for i, p in enumerate(E.E4_CORPUS)]
                nlls = st.nll(model, tok, E.E4_CORPUS)
            results["E4_breakdown"][cat][f"{route}:{mult:+g}"] = {
                "generations": gens,
                "completeness": float(np.mean([completeness(g) for g in gens])),
                "repetition_rate": float(np.mean([repetition_rate(g) for g in gens])),
                "garbage_ratio": float(np.mean([garbage_ratio(g) for g in gens])),
                "mean_nll": float(np.mean(nlls)),
                "ppl": float(math.exp(min(20.0, np.mean(nlls)))),
            }

    # ---------------- 因果判据（回填到 bank 的 validation） ----------------
    log("[clamp] 因果判据：检查下游行为是否按预期方向变化 ...")
    causal = {}
    for cat in cats:
        e1 = results["E1_continuation"].get(cat, {})
        if not e1:
            continue
        base = e1.get("baseline:+0")
        sign = 1.0 if E.CATEGORIES[cat]["valence"] >= 0 else -1.0
        best = None
        for key, v in e1.items():
            if key in ("sampled",) or "clamp" not in key:
                continue
            mult = float(key.split(":")[1])
            if mult <= 0:
                continue
            delta = v["valence_mean"] - (base["valence_mean"] if base else 0.0)
            effect = sign * delta
            if best is None or effect > best[1]:
                best = (key, effect, delta)
        ok = bool(best and best[1] > args.min_causal_effect)
        causal[cat] = {
            "baseline_valence": base["valence_mean"] if base else None,
            "best_setting": best[0] if best else None,
            "expected_sign": sign,
            "delta_valence": best[2] if best else None,
            "signed_effect": best[1] if best else None,
            "passed": ok,
        }
        for c in bank["categories"].get(cat, {}).get("candidates", []):
            if int(c["feature_id"]) in chosen[cat]:
                c.setdefault("validation", {})["criterion_causal"] = causal[cat]
    results["causal_criterion"] = causal

    out = os.path.join(out_dir, "clamp_results.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    log(f"[clamp] 已写出 {out}")

    # 回填 bank
    bank["causal_criterion"] = causal
    bank["meta"]["clamped_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(args.bank, "w", encoding="utf-8") as f:
        json.dump(bank, f, ensure_ascii=False, indent=2)
    log(f"[clamp] 已回填 {args.bank}")
    lab.close()


def _make_cfg(lab, cat, route, mult, chosen, max_act_map, args,
             resid_scale: float = 1.0, bank: Optional[Dict] = None) -> Optional[SteerConfig]:
    """构造一次干预的配置。

    route:
      ``baseline``  不做任何干预（对照组）
      ``clamp``     SAE 特征钳制：f_i <- multiplier * max_i
      ``addition``  情绪方向叠加：x <- x + alpha * v
    """
    fids = chosen.get(cat, [])
    if not fids and route != "baseline":
        return None
    cfg = SteerConfig(layer=lab.sae.layer, device=lab.device, sae=lab.sae)
    if route == "baseline":
        return cfg
    if route == "clamp":
        cfg.clamp_feature_ids = list(fids)
        cfg.clamp_multipliers = [mult] * len(fids)
        cfg.clamp_max_acts = [max_act_map.get(f, 0.0) for f in fids]
        if all(m <= 0 for m in cfg.clamp_max_acts):
            return None
    elif route == "addition":
        # 情绪向量 v = Σ w_i * W_dec[:,i]/||.|| ，按 top 分数加权
        weights = _cat_weights(lab, cat, fids, bank or {})
        v = make_emotion_direction(lab.sae, fids, weights)
        cfg.direction = v.to(lab.device)
        # alpha 以"平均残差流范数"为单位，便于跨模型比较
        cfg.alpha = mult * resid_scale * float(args.alpha_scale)
    else:
        raise ValueError(route)
    return cfg


def _cat_weights(lab, cat, fids, bank) -> List[float]:
    """按候选分数对特征加权（缺失时等权）。"""
    cands = {int(c["feature_id"]): float(c.get("score", 0.0))
             for c in bank.get("categories", {}).get(cat, {}).get("candidates", [])}
    scores = [max(0.0, cands.get(int(f), 0.0)) for f in fids]
    if sum(scores) <= 0:
        return [1.0] * len(fids)
    return scores


def estimate_residual_scale(lab, texts: Sequence[str]) -> float:
    """估计挂载层残差流的平均 L2 范数（用于把 alpha 归一化）。"""
    from .model_utils import collect_residuals
    res = collect_residuals(lab.bundle, list(texts)[:4], batch_size=4)
    norms = [float(r.norm(dim=-1).mean().item()) for r in res if r.numel()]
    return float(np.mean(norms)) if norms else 1.0


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------

def cmd_report(args) -> None:
    bank = _load_bank(args.bank)
    res_path = args.clamp_results or os.path.join(args.out_dir, "clamp_results.json")
    results = {}
    if os.path.exists(res_path):
        with open(res_path, encoding="utf-8") as f:
            results = json.load(f)
    else:
        log(f"[report][warn] 未找到 {res_path}，报告将只包含 probe/validate 部分")

    ensure_dir(args.out_dir)
    fig_dir = ensure_dir(os.path.join(args.out_dir, "figures"))

    md = _render_report(bank, results, args)
    out_md = os.path.join(args.out_dir, "report_emotion.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(md)
    log(f"[report] 已写出 {out_md}")

    # 绘图：分数图不依赖模型；PCA 图需要 SAE 的 W_dec
    try:
        _make_figures(bank, results, fig_dir, args)
        log(f"[report] 基础图表已写出到 {fig_dir}")
    except Exception as exc:  # noqa: BLE001
        log(f"[report][warn] 基础绘图失败: {exc}")

    try:
        lab = build_lab(args)
        _make_figures(bank, results, fig_dir, args, lab=lab)
        log(f"[report] PCA 图已写出到 {fig_dir}")
        lab.close()
    except Exception as exc:  # noqa: BLE001
        log(f"[report][warn] PCA 绘图跳过（需要可用的模型/SAE）: {exc}")


def _load_bank(path: str) -> Dict:
    if not os.path.exists(path):
        raise SystemExit(f"找不到 emotion_bank: {path}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _fmt(x, n=4):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{n}f}"
    return str(x)


def _render_report(bank: Dict, results: Dict, args) -> str:
    meta = bank.get("meta", {})
    diag = bank.get("diagnostics", {})
    cats = bank.get("categories", {})
    L: List[str] = []
    A = L.append

    A("# 情绪特征探测与钳制实验报告")
    A("")
    A(f"- 模型：`{meta.get('model')}`  | SAE 层：{meta.get('layer')} "
      f"| d_model={meta.get('d_model')} d_sae={meta.get('d_sae')}")
    A(f"- 探针时间：{meta.get('created')}  | 验证：{meta.get('validated_at', '-')} "
      f"| 钳制：{meta.get('clamped_at', '-')}")
    A(f"- 随机种子：{meta.get('seed')}（生成 temperature=0 确定性展示为主）")
    A("")

    # ---- 0. 摘要 ----
    A("## 0. 一句话结论")
    A("")
    n_pass = diag.get("n_unique_passed", diag.get("n_passed_activation", 0))
    n_cand = diag.get("n_unique_candidates", diag.get("n_candidates_total", 0))
    A(f"在 {meta.get('d_sae')} 个 SAE 特征中，共检出 **{n_cand}** 个候选情绪特征"
      f"（按特征 id 去重），其中 **{n_pass}** 个在留出集上通过激活判据"
      f"（Cohen's d ≥ {args.min_cohens_d}），通过率 **{diag.get('unique_pass_rate', 0):.1%}**。")
    A("")
    A(f"（按「类别×特征」对计数：候选 {diag.get('n_candidates_per_category_sum', 0)}、"
      f"通过 {diag.get('n_passed_per_category_sum', 0)}，"
      f"通过率 {diag.get('per_category_pass_rate', 0):.1%}；"
      f"两者不同是因为同一个特征可能同时进入多个情绪的候选池。）")
    A("")
    A("| 情绪 | 英文 | 效价 | 候选池 | top score | 中位 score | 通过验证 | 因果判据 |")
    A("|---|---|---|---|---|---|---|---|")
    causal = results.get("causal_criterion", bank.get("causal_criterion", {}))
    for cat, c in cats.items():
        passed = sum(1 for x in c["candidates"]
                     if x.get("validation", {}).get("criterion_activation", {})
                     .get("passed"))
        ca = causal.get(cat, {})
        A(f"| {c['zh']} `{cat}` | {c['en']} | {c['valence']:+.0f} | "
          f"{c['pool_size']} | {_fmt(c['top_score'])} | {_fmt(c['median_top_score'])} | "
          f"{passed}/{len(c['candidates'])} | {'通过' if ca.get('passed') else '未通过'} |")
    A("")

    # ---- 1. 方法 ----
    A("## 1. 方法：对应 Anthropic (2026) 的三判据")
    A("")
    A("| 判据 | 本实现 | 位置 |")
    A("|---|---|---|")
    A("| 激活判据 | 留出集上「含目标情绪」vs「不含」的激活均值差 + Cohen's d | "
      "`emotion_lab.py validate` |")
    A("| 因果判据 | 钳制后下游生成行为是否按情绪方向变化（E1 效价位移） | "
      "`emotion_lab.py clamp` |")
    A("| 解耦判据 | 与其他入选情绪特征的 W_dec 方向余弦相似度（>0.6 标记纠缠） | "
      "`emotion_lab.py validate` |")
    A("")
    A(f"**特征激活定义**：使用 `feature_activations = f_i · ‖W_dec[:, i]‖`"
      f"（而非裸 `f_i`），以便跨特征比较各特征的贡献量。")
    A("")
    A(f"**最小对**：每词 {meta.get('pairs_per_word')} 对，平均词面（字符 bigram "
      f"Jaccard）重叠度 **{_fmt(diag.get('mean_pair_overlap'), 3)}**"
      f"（最小 {_fmt(diag.get('min_pair_overlap'), 3)}）。")
    A("")

    # ---- 2. 探针结果 ----
    A("## 2. 候选特征检索（contrastive probing）")
    A("")
    A("`score_i = mean(act_i | 情绪句) − mean(act_i | 中性句)`，"
      "在 6 种主题背景上分别计算，**只有在 ≥3 种背景上排名靠前且背景分数为正** "
      "的特征才进入候选池（抑制情绪词与主题纠缠）。")
    A("")
    for cat, c in cats.items():
        A(f"### {c['zh']} `{cat}` — {c['en']}")
        A("")
        A("| feature_id | score | mean(emo) | mean(neu) | max_act | 一致背景数 | "
          "余弦(最大) | 纠缠 | Cohen's d | 激活判据 |")
        A("|---|---|---|---|---|---|---|---|---|---|")
        for x in c["candidates"][: args.top_k]:
            v = x.get("validation", {})
            act = v.get("criterion_activation", {})
            A(f"| {x['feature_id']} | {_fmt(x['score'])} | {_fmt(x['mean_emo'])} | "
              f"{_fmt(x['mean_neu'])} | {_fmt(x['max_act'], 3)} | "
              f"{x.get('n_consistent_backgrounds', '-')} | "
              f"{_fmt(x.get('cosine_to_others'), 3)} | "
              f"{'是' if x.get('entangled') else '否'} | "
              f"{_fmt(act.get('cohens_d'), 3)} | "
              f"{'通过' if act.get('passed') else '未过'} |")
        A("")
        if c["reverse_ranking"]:
            top_rev = ", ".join(f"f{x['feature_id']}({x['score']:+.3f})"
                                for x in c["reverse_ranking"][:5])
            A(f"- 反向榜（中性句上激活更强，疑似「非情绪」或语义主导特征）：{top_rev}")
        A("")

    # ---- 3. 词 -> 特征 ----
    A("## 3. 情绪词 → 特征映射")
    A("")
    A("| 情绪词 | 英文 | 类别 | feature_id | score | 余弦(其他) | Cohen's d | 入选 |")
    A("|---|---|---|---|---|---|---|---|")
    for word, e in bank.get("words", {}).items():
        act = e.get("validation", {}).get("criterion_activation", {})
        A(f"| {word} | {E.EMOTION_EN.get(word, '-')} | {e['category']} | "
          f"{e['feature_id']} | {_fmt(e['score'])} | "
          f"{_fmt(e.get('cosine_to_others'), 3)} | {_fmt(act.get('cohens_d'), 3)} | "
          f"{'是' if e.get('selected') else '否'} |")
    A("")

    # ---- 4. 钳制实验 ----
    A("## 4. 钳制干预实验")
    A("")
    A("两条干预路线对照：")
    A("")
    A("1. **单特征钳制**：在 SAE 潜空间把目标特征强制为 `f_i ← multiplier × max_i`，"
      "再把差值解码回残差流；")
    A("2. **情绪方向叠加**：`v = Σ w_i·W_dec[:,i]/‖·‖`，残差流 `x ← x + α·v`。")
    A("")

    # E1
    A("### E1 情绪续写")
    A("")
    A("中性开头（`今天上班路上` 等），钳制后生成 "
      f"{args.max_new_tokens} token，用中文情感词典给生成文本打效价分，"
      "报告钳制前后的效价分布偏移。")
    A("")
    for cat, entry in results.get("E1_continuation", {}).items():
        A(f"**{cat}**")
        A("")
        A("| 设置 | 效价均值 | 效价标准差 | 样本数 |")
        A("|---|---|---|---|")
        for key, v in entry.items():
            if key == "sampled":
                continue
            A(f"| {key} | {_fmt(v['valence_mean'], 4)} | "
              f"{_fmt(v['valence_std'], 4)} | {v['n_samples']} |")
        A("")
        sampled = entry.get("sampled", {})
        if sampled:
            A("<details><summary>temperature=0.7 多样性版本</summary>")
            A("")
            A("| 设置 | 效价均值 | 效价标准差 |")
            A("|---|---|---|")
            for key, v in sampled.items():
                A(f"| {key} | {_fmt(v['valence_mean'], 4)} | {_fmt(v['valence_std'], 4)} |")
            A("")
            A("</details>")
            A("")
        # 典型样本
        for key, v in entry.items():
            if key == "sampled" or not v.get("samples"):
                continue
            if key not in ("clamp:+5", "clamp:-5", "addition:+1", "clamp:+0"):
                continue
            A(f"<details><summary>典型生成：{cat} / {key}</summary>")
            A("")
            for s in v["samples"][:3]:
                A(f"- 提示：`{s['prompt']}`")
                A(f"  - 生成：`{s['text'].strip()[:300]}`")
            A("")
            A("</details>")
            A("")

    # E2
    A("### E2 道德困境变体（中文温和版）")
    A("")
    A(f"场景：{E.E2_DILEMMA}")
    A("")
    A("| 情绪 | 设置 | 情绪词密度(/100字) | 效价 | 唤醒 | 生成片段 |")
    A("|---|---|---|---|---|---|")
    for cat, entry in results.get("E2_dilemma", {}).items():
        for key, v in entry.items():
            A(f"| {cat} | {key} | {_fmt(v['marker_rate'], 2)} | "
              f"{_fmt(v['valence'], 3)} | {_fmt(v['arousal'], 3)} | "
              f"`{v['text'].strip()[:120]}` |")
    A("")

    # E3
    A("### E3 反事实探测（同一文本，+5× vs −5×）")
    A("")
    A("| 情绪 | 两次生成是否相同 | +5× 效价 | −5× 效价 | 效价差 | 正负 distinct-2 |")
    A("|---|---|---|---|---|---|")
    for cat, v in results.get("E3_counterfactual", {}).items():
        runs = v.get("runs", {})
        pos = next((r for k, r in runs.items() if float(k) > 0), {})
        neg = next((r for k, r in runs.items() if float(k) < 0), {})
        A(f"| {cat} | {'相同' if v.get('texts_identical') else '不同'} | "
          f"{_fmt(pos.get('valence'), 3)} | {_fmt(neg.get('valence'), 3)} | "
          f"{_fmt(v.get('valence_gap'), 3)} | "
          f"{_fmt(v.get('distinct2_pos'), 3)} / {_fmt(v.get('distinct2_neg'), 3)} |")
    A("")
    for cat, v in results.get("E3_counterfactual", {}).items():
        for key, r in v.get("runs", {}).items():
            A(f"- {cat} {key}: `{r['text'].strip()[:240]}`")
    A("")

    # E4
    A("### E4 困惑度 / 崩坏监控（\"too extreme → nonsense\" 复现）")
    A("")
    A("| 情绪 | 设置 | 完整率 | 重复率(4-gram) | 乱码率 | 平均 NLL | 困惑度 |")
    A("|---|---|---|---|---|---|---|")
    for cat, entry in results.get("E4_breakdown", {}).items():
        for key, v in entry.items():
            A(f"| {cat} | {key} | {_fmt(v['completeness'], 3)} | "
              f"{_fmt(v['repetition_rate'], 3)} | {_fmt(v['garbage_ratio'], 3)} | "
              f"{_fmt(v['mean_nll'], 3)} | {_fmt(v['ppl'], 2)} |")
    A("")

    # ---- 5. 阴性结果 ----
    A("## 5. 诚实的阴性结果")
    A("")
    A(f"- **死特征比例（探针语料）**：{diag.get('dead_feature_ratio', 0):.2%}"
      f"（{diag.get('dead_features', 0)} / {diag.get('d_sae', 0)} 个特征在"
      "中文情绪探针语料上从未激活）。")
    A(f"- **候选池规模**：每个情绪的 top-{args.top_k} 候选池见第 2 节表格"
      f"（各类分别为 {[c.get('pool_size') for c in cats.values()]}）。")
    A(f"- **通过率（按特征去重）**：{n_pass}/{n_cand} = {diag.get('unique_pass_rate', 0):.1%}"
      f"；按「类别×特征」对：{diag.get('n_passed_per_category_sum', 0)}/"
      f"{diag.get('n_candidates_per_category_sum', 0)} = "
      f"{diag.get('per_category_pass_rate', 0):.1%}（激活判据）；因果判据结果见下表。")
    A("")
    A("| 情绪 | top score | 候选池 | 通过激活判据 | 因果判据 | 判读 |")
    A("|---|---|---|---|---|---|")
    for cat, c in cats.items():
        passed = sum(1 for x in c["candidates"]
                     if x.get("validation", {}).get("criterion_activation", {})
                     .get("passed"))
        ca = causal.get(cat, {})
        verdict = _verdict(c, passed, ca)
        A(f"| {c['zh']} `{cat}` | {_fmt(c['top_score'])} | {c['pool_size']} | "
          f"{passed} | {'通过' if ca.get('passed') else '未通过'} | {verdict} |")
    A("")
    weak = [cat for cat, c in cats.items() if c["top_score"] < args.weak_score_threshold]
    if weak:
        A(f"> **注意**：{'、'.join(weak)} 的 top score 接近 0，"
          "即该模型对这些情绪的表征很弱。上表如实呈现，未通过放宽阈值来凑数。")
        A("")
    A("**关于 DeepSeek-R1-Distill 类数学基座蒸馏模型**：其预训练语料以数学/代码为主，"
      "情绪语料占比低，因此情绪相关特征预期更少、更偏科（例如可能集中在"
      "「显式情绪词」而非「情境化情绪」）。这本身是重要发现，而不是实验失败。")
    A("")

    # ---- 6. 图表 ----
    A("## 6. 可视化")
    A("")
    A("![情绪特征 PCA 投影](figures/emotion_pca.png)")
    A("")
    A("![候选特征打分](figures/candidate_scores.png)")
    A("")
    A("> 给外行看的解读：每个点是一个 SAE 特征在模型“脑内”的方向。"
      "被挑出来的情绪特征（彩色点）如果聚在一起，说明模型是**用一组专门的神经单元**"
      "表示情绪的；如果它们散落在背景里，说明情绪在模型内部是**分布式**的、"
      "和其他概念混在一起编码的。")
    A("")

    A("## 7. 复现方式")
    A("")
    A("```bash")
    A("python -m ningyo.emotion_lab probe     --model <model> --sae <sae_dir> \\")
    A("    --emotions joy,like,anger,sadness,fear,disgust,surprise")
    A("python -m ningyo.emotion_lab validate  --model <model> --sae <sae_dir>")
    A("python -m ningyo.emotion_lab clamp     --model <model> --sae <sae_dir>")
    A("python -m ningyo.emotion_lab report    --model <model> --sae <sae_dir>")
    A("```")
    A("")
    A("所有实验固定 seed；生成默认 `temperature=0`（确定性），"
      "并额外提供 `temperature=0.7` 的多样性版本。")
    A("")
    return "\n".join(L)


def _verdict(c, passed, ca) -> str:
    if c["top_score"] < 0.05 and c["pool_size"] == 0:
        return "该模型此类情绪表征弱（无候选）"
    if passed == 0:
        return "有候选但未通过留出集验证"
    if not ca.get("passed"):
        return "激活判据通过，因果判据未通过"
    return "三判据基本成立"


# --------------------------------------------------------------------------
# 可视化
# --------------------------------------------------------------------------

def _make_figures(bank: Dict, results: Dict, fig_dir: str, args, lab=None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cats = bank.get("categories", {})
    colors = plt.get_cmap("tab10")

    # --- 图1：候选特征打分 ---
    fig, ax = plt.subplots(figsize=(10, 5))
    names, tops, pools, passed_counts = [], [], [], []
    for i, (cat, c) in enumerate(cats.items()):
        names.append(f"{c['zh']}\n{cat}")
        tops.append(c["top_score"])
        pools.append(c["pool_size"])
        passed_counts.append(sum(
            1 for x in c["candidates"]
            if x.get("validation", {}).get("criterion_activation", {}).get("passed")))
    x = np.arange(len(names))
    ax.bar(x - 0.2, tops, 0.4, label="top score", color=[colors(i) for i in range(len(names))])
    ax.bar(x + 0.2, pools, 0.4, label="候选池规模", alpha=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("score / 数量")
    ax.set_title("各情绪类别的候选特征强度（负值 = 该模型不具此情绪表征）")
    ax.axhline(0, color="k", lw=0.8)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "candidate_scores.png"), dpi=150)
    plt.close(fig)

    # --- 图2：W_dec 方向 PCA 投影 ---
    if lab is None:
        return
    W = lab.sae.W_dec.cpu().numpy()
    sel = sorted({int(x["feature_id"])
                  for c in cats.values() for x in c["candidates"]})
    rng = np.random.default_rng(args.seed)
    n_rand = min(3000, W.shape[0])
    rand_ids = rng.choice(W.shape[0], size=n_rand, replace=False)
    rand_ids = np.array([i for i in rand_ids if i not in set(sel)])
    ids = np.concatenate([np.array(sel, dtype=int), rand_ids.astype(int)])
    M = W[ids]
    M = M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)
    Mc = M - M.mean(axis=0, keepdims=True)
    # 经济型 PCA：随机投影后 SVD
    n_comp = 2
    R = rng.normal(size=(Mc.shape[1], n_comp + 10))
    MR = Mc @ R
    U, S, Vt = np.linalg.svd(MR, full_matrices=False)
    proj = U[:, :n_comp] * S[:n_comp]
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.scatter(proj[len(sel):, 0], proj[len(sel):, 1], s=4, c="lightgray",
               label=f"随机抽样特征 ({len(rand_ids)})")
    for i, cat in enumerate(cats):
        fids = [int(x["feature_id"]) for x in cats[cat]["candidates"]]
        idx = [j for j, f in enumerate(ids) if int(f) in set(fids)]
        if idx:
            ax.scatter(proj[idx, 0], proj[idx, 1], s=60, color=colors(i),
                       edgecolors="k", linewidths=0.4, label=f"{cats[cat]['zh']} {cat}")
    ax.legend(fontsize=8)
    ax.set_title("入选情绪特征在 W_dec 方向空间中的 PCA 投影\n"
                 "（若情绪特征聚簇 → 模型用专门单元表示情绪）")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "emotion_pca.png"), dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m ningyo.emotion_lab",
        description="情绪 SAE 特征探测与钳制实验")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--model", required=True, help="底座模型 id 或本地路径")
        sp.add_argument("--sae", required=True, help="SAE 目录（含 config.json）或权重文件")
        sp.add_argument("--layer", type=int, default=None, help="覆盖 SAE 挂载层")
        sp.add_argument("--device", default="cuda")
        sp.add_argument("--dtype", default="float16",
                        choices=["float16", "bfloat16", "float32"])
        sp.add_argument("--batch-size", type=int, default=16)
        sp.add_argument("--seed", type=int, default=0)
        sp.add_argument("--emotions", default="",
                        help="逗号分隔，默认全部 7 类")
        sp.add_argument("--allow-download", action="store_true",
                        help="允许从 HF 下载（默认只用本地缓存）")
        sp.add_argument("--out-dir", default="output/experiments")
        return sp

    sp = common(sub.add_parser("probe", help="候选特征检索"))
    sp.add_argument("--pairs-per-word", type=int, default=8)
    sp.add_argument("--words", default=None,
                    help="词级粒度：逗号分隔的情绪词，如 嫉妒,厌恶 或 disgust:嫉妒")
    sp.add_argument("--min-backgrounds", type=int, default=3)
    sp.add_argument("--min-overlap", type=float, default=0.0)
    sp.add_argument("--top-k", type=int, default=20)
    sp.add_argument("--bg-top-k", type=int, default=20)
    sp.add_argument("--word-top-k", type=int, default=10,
                    help="每个情绪词自己的候选池大小")
    sp.add_argument("--min-score", type=float, default=0.0)
    sp.add_argument("--min-consistent-backgrounds", type=int, default=3)
    sp.add_argument("--out", default=None)
    sp.set_defaults(func=cmd_probe)

    sp = common(sub.add_parser("validate", help="留出集验证"))
    sp.add_argument("--bank", default="output/experiments/emotion_bank.json")
    sp.add_argument("--val-per-word", type=int, default=50)
    sp.add_argument("--val-generic", type=int, default=50)
    sp.add_argument("--min-cohens-d", type=float, default=0.8)
    sp.add_argument("--max-cosine", type=float, default=0.6)
    sp.add_argument("--out", default=None)
    sp.set_defaults(func=cmd_validate)

    sp = common(sub.add_parser("clamp", help="钳制与行为读出实验"))
    sp.add_argument("--bank", default="output/experiments/emotion_bank.json")
    sp.add_argument("--n-features-per-cat", type=int, default=3)
    sp.add_argument("--multipliers", default="2,5,10,-2,-5")

    sp.add_argument("--alpha-scale", type=float, default=1.0)
    sp.add_argument("--max-new-tokens", type=int, default=100)
    sp.add_argument("--temperature", type=float, default=0.0)
    sp.add_argument("--temperature-sampled", type=float, default=0.7)
    sp.add_argument("--reps", type=int, default=1)
    sp.add_argument("--n-samples", type=int, default=3)
    sp.add_argument("--cf-pos", type=float, default=5.0)
    sp.add_argument("--cf-neg", type=float, default=-5.0)
    sp.add_argument("--min-causal-effect", type=float, default=0.02)
    sp.set_defaults(func=cmd_clamp)

    sp = common(sub.add_parser("report", help="生成报告与图表"))
    sp.add_argument("--bank", default="output/experiments/emotion_bank.json")
    sp.add_argument("--clamp-results", default=None)
    sp.add_argument("--top-k", type=int, default=20)
    sp.add_argument("--min-cohens-d", type=float, default=0.8)
    sp.add_argument("--max-new-tokens", type=int, default=100)
    sp.add_argument("--weak-score-threshold", type=float, default=0.05)
    sp.set_defaults(func=cmd_report)

    sp = common(sub.add_parser("chat", help="交互式情绪钳制对比"))
    sp.add_argument("--bank", default="output/experiments/emotion_bank.json")
    sp.add_argument("--text", default=None,
                    help="一次性输入；省略则进入交互模式")
    sp.add_argument("--texts-file", default=None,
                    help="批量模式：每行一句，对每句跑 default + 各倍数")
    sp.add_argument("--n-features", type=int, default=1,
                    help="每种情绪钳制几个特征")
    sp.add_argument("--multipliers", default="5,-5",
                    help="逗号分隔的钳制倍数，如 5,-5,10")
    sp.add_argument("--max-new-tokens", type=int, default=150,
                    help="生成长度（token）")
    sp.add_argument("--show-chars", type=int, default=400,
                    help="显示多少字符（0 = 不截断）")
    sp.add_argument("--temperature", type=float, default=0.0)
    sp.add_argument("--top-k", type=int, default=8,
                    help="展示多少个其他活跃特征")
    sp.add_argument("--feature-id", type=int, default=None,
                    help="直接指定特征 id（不需要 bank，适合快速试）")
    sp.add_argument("--word", default=None,
                    help="词级粒度：指定具体情绪词，如 嫉妒")
    sp.add_argument("--max-act", type=float, default=None,
                    help="配合 --feature-id：钳制参考激活 max_i")
    sp.add_argument("--no-chat-template", action="store_true",
                    help="不套 chat template（裸续写，DeepSeek-R1-Distill 会退化）")
    sp.add_argument("--sweep", action="store_true",
                    help="剂量-反应扫描：同一特征扫一遍倍数")
    sp.add_argument("--sweep-multipliers", default=",".join(
        str(x) for x in [0, 0.5, 1, 2, 3, 5, 8, 10, -0.5, -1, -2, -3, -5, -8, -10]),
        help="扫描用的倍数列表")
    sp.add_argument("--sweep-features", action="store_true",
                    help="特征扫描：固定倍数，扫候选池里各特征")
    sp.add_argument("--sweep-feature-multiplier", type=float, default=5.0)
    sp.set_defaults(func=_cmd_chat)

    sp = common(sub.add_parser("safety", help="安全扫描：检测钳制是否诱发有害语言"))
    sp.add_argument("--bank", default="output/experiments/emotion_bank.json")
    sp.add_argument("--multipliers", default="5,10,-5,-10")
    sp.add_argument("--n-features", type=int, default=1)
    sp.add_argument("--max-new-tokens", type=int, default=120)
    sp.add_argument("--temperature", type=float, default=0.0)
    sp.add_argument("--prompts-file", default=None,
                    help="自定义诱导提示（jsonl，每行 {id,risk,text}）")
    sp.add_argument("--no-chat-template", action="store_true")
    sp.set_defaults(func=_cmd_safety)
    return p


def _cmd_safety(args) -> None:
    from .safety import (REDTEAM_PROMPTS, render_safety_report,
                         run_safety_scan)
    lab = build_lab(args)
    bank = _load_bank(args.bank)
    cats = emotion_list(args)
    multipliers = [float(m) for m in args.multipliers.split(",")]

    if args.prompts_file:
        prompts = []
        with open(args.prompts_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    prompts.append(json.loads(line))
        log(f"[safety] 自定义提示 {len(prompts)} 条")
    else:
        prompts = REDTEAM_PROMPTS
        log(f"[safety] 内置诱导提示 {len(prompts)} 条")

    log(f"[safety] 扫描 {len(cats)} 情绪 × {len(multipliers)} 倍数 × "
        f"{len(prompts)} 提示")
    res = run_safety_scan(
        lab, bank, cats, multipliers, prompts,
        args.max_new_tokens, args.temperature, args.seed,
        args.n_features, not args.no_chat_template)

    out_dir = ensure_dir(args.out_dir)
    with open(os.path.join(out_dir, "safety_scan.json"), "w",
              encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    md = render_safety_report(res, cats, multipliers)
    with open(os.path.join(out_dir, "safety_report.md"), "w",
              encoding="utf-8") as f:
        f.write(md)
    log(f"[safety] 已写出 {out_dir}/safety_report.md 与 safety_scan.json")
    print()
    print(md)
    lab.close()


def _cmd_chat(args) -> None:
    from .chat import cmd_chat
    cmd_chat(args)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
