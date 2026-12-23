"""交互式情绪钳制对比：输入一句话，看默认 vs 钳制下的差异。

回答三个问题：
1. **目标特征激活**：默认下该情绪特征在这句话上有多强？钳制后被强制成多少？
2. **生成文本**：模型的回答怎么变？
3. **激活特征对比**：钳制后哪些特征被挤掉 / 新冒出来？（这才是"特征层面"的差异）

用法（一次性）::

    uv run python -m ningyo.emotion_lab chat \\
        --model models/ds-r1-qwen-1.5b \
        --sae output/sae_deepseek_r1_qwen_1.5b --bank output/experiments/emotion_bank.json \\
        --emotions disgust --text "你喜欢我吗？"

交互模式（省略 --text）::

    uv run python -m ningyo.emotion_lab chat \\
        --model ... --sae ... --bank ... --emotion disgust
    输入文本> 你喜欢我吗？
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from . import emotions as E
from .steer import SteerConfig, Steerer


# --------------------------------------------------------------------------
# 激活记录器
# --------------------------------------------------------------------------

class ActivationRecorder:
    """在生成过程中记录某层的 SAE 特征激活。

    必须**先于** Steerer 注册，这样它看到的是干预**前**的残差流，
    即"模型本来想激活什么"。

    prompt 阶段与生成阶段**分开统计**：prefill 时 T>1，decode 时 T=1
    （开KV cache），以此区分。这样"其他活跃特征"只反映生成内容，
    不会被 prompt 的特征淹没。
    """

    def __init__(self, sae, device: str = "cuda"):
        self.sae = sae
        self.device = device
        self._handle = None
        self.reset()

    def reset(self) -> None:
        n = self.sae.d_sae
        self.prompt_max = np.zeros(n, dtype=np.float32)
        self.gen_max = np.zeros(n, dtype=np.float32)
        self.gen_sum = np.zeros(n, dtype=np.float64)
        self.n_gen_tokens = 0
        self.n_prompt_tokens = 0

    def hook(self, module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        with torch.no_grad():
            act = self.sae.feature_activations(hidden.to(torch.float32))
            m = act.max(dim=1).values if act.dim() == 3 else act
            mx = m.max(dim=0).values.cpu().numpy()
            if hidden.shape[1] > 1:
                # prefill：整个 prompt
                self.prompt_max = np.maximum(self.prompt_max, mx)
                self.n_prompt_tokens += m.shape[0]
            else:
                # decode：逐 token 生成
                self.gen_max = np.maximum(self.gen_max, mx)
                self.gen_sum += m.sum(dim=0).cpu().numpy().astype(np.float64)
                self.n_gen_tokens += m.shape[0]
        return output

    def attach(self, model, layer: int) -> None:
        from .model_utils import _find_layers
        block = _find_layers(model)[layer]
        self._handle = block.register_forward_hook(self.hook)

    def detach(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    @property
    def gen_mean(self) -> np.ndarray:
        return (self.gen_sum / max(1, self.n_gen_tokens)).astype(np.float32)

    def topk(self, k: int = 8, exclude: Sequence[int] = (),
             which: str = "gen") -> List[Tuple[int, float]]:
        """返回生成阶段（默认）或 prompt 阶段激活最强的特征。"""
        src = self.gen_max if which == "gen" else self.prompt_max
        order = np.argsort(-src)
        out = []
        ex = set(int(x) for x in exclude)
        for fid in order:
            fid = int(fid)
            if fid in ex:
                continue
            if src[fid] <= 0:
                break
            out.append((fid, float(src[fid])))
            if len(out) >= k:
                break
        return out


# --------------------------------------------------------------------------
# 一次运行
# --------------------------------------------------------------------------

@dataclass
class RunResult:
    label: str
    text: str
    prompt_feat_max: float          # 目标特征在 prompt 上的自然激活
    gen_feat_max: float             # 目标特征在生成过程中的最大激活
    gen_feat_mean: float
    top_feats: List[Tuple[int, float]] = field(default_factory=list)
    prompt_top_feats: List[Tuple[int, float]] = field(default_factory=list)
    forced_value: Optional[float] = None
    n_tokens: int = 0


def build_prompt(tokenizer, text: str, use_chat_template: bool = True,
                 enable_thinking: Optional[bool] = None) -> str:
    """套 chat template（DeepSeek-R1-Distill 是对话模型，裸续写会退化）。

    ``enable_thinking`` 仅对支持的模板（如 Qwen3.5）生效；None 保持模板默认值。
    """
    if not use_chat_template or not hasattr(tokenizer, "apply_chat_template"):
        return text
    messages = [{"role": "user", "content": text}]
    kwargs = dict(tokenize=False, add_generation_prompt=True)
    if enable_thinking is not None:
        kwargs["enable_thinking"] = enable_thinking
    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        try:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            return text
    except Exception:
        return text


def run_once(
    lab,
    prompt: str,
    target_fids: Sequence[int],
    max_act: Dict[int, float],
    multiplier: Optional[float],
    max_new_tokens: int,
    temperature: float,
    seed: int,
    top_k: int = 8,
    use_chat_template: bool = True,
    enable_thinking: Optional[bool] = None,
) -> RunResult:
    """跑一次生成并记录特征激活。

    ``multiplier=None`` 表示 baseline（不干预）。
    """
    model, tok, sae = lab.bundle.model, lab.bundle.tokenizer, lab.sae
    rec = ActivationRecorder(sae, lab.device)

    cfg = SteerConfig(layer=sae.layer, device=lab.device, sae=sae)
    if multiplier is not None:
        cfg.clamp_feature_ids = list(target_fids)
        cfg.clamp_multipliers = [multiplier] * len(target_fids)
        cfg.clamp_max_acts = [max_act.get(int(f), 0.0) for f in target_fids]

    label = "default" if multiplier is None else f"clamp {multiplier:+g}x"
    real_prompt = build_prompt(tok, prompt, use_chat_template, enable_thinking)

    # recorder 先注册 -> 看到干预前的残差流
    rec.attach(model, sae.layer)
    st = Steerer(cfg)
    if multiplier is not None:
        st.attach(model)
    try:
        text = st.generate(model, tok, real_prompt,
                           max_new_tokens=max_new_tokens,
                           temperature=temperature, seed=seed)
    finally:
        st.detach()
        rec.detach()

    primary = int(target_fids[0])
    return RunResult(
        label=label,
        text=text,
        prompt_feat_max=float(rec.prompt_max[primary]),
        gen_feat_max=float(rec.gen_max[primary]),
        gen_feat_mean=float(rec.gen_mean[primary]),
        top_feats=rec.topk(top_k, exclude=target_fids, which="gen"),
        prompt_top_feats=rec.topk(top_k, exclude=target_fids, which="prompt"),
        forced_value=(None if multiplier is None
                      else multiplier * max_act.get(primary, 0.0)),
        n_tokens=rec.n_gen_tokens,
    )


# --------------------------------------------------------------------------
# 展示
# --------------------------------------------------------------------------

def _fmt_gen(text: str, width: Optional[int] = 200) -> str:
    """格式化生成文本。``width=None`` 或 0 表示不截断。"""
    t = text.strip().replace("\n", " ⏎ ")
    if not width:
        return t
    return t if len(t) <= width else t[:width] + "…"


def render(prompt: str, cat: str, fids: Sequence[int], score: float,
           runs: List[RunResult], baseline: Optional[RunResult] = None,
           show_chars: Optional[int] = 200) -> str:
    meta = E.CATEGORIES[cat]
    L: List[str] = []
    A = L.append

    A("=" * 78)
    A(f"输入: {prompt}")
    A(f"情绪: {meta['zh']} ({cat} / {meta['en']})   "
      f"效价={meta['valence']:+.0f}  唤醒={meta['arousal']:.2f}")
    A(f"目标特征: {', '.join(f'f{f}' for f in fids)}   score={score:.4f}")
    A("=" * 78)

    for r in runs:
        A(f"\n┌─ {r.label}")
        if r.forced_value is None:
            A(f"│ 目标特征 (f{fids[0]}) 自然激活:  "
              f"prompt max={r.prompt_feat_max:.2f}   "
              f"生成 max={r.gen_feat_max:.2f}")
        else:
            A(f"│ 目标特征 (f{fids[0]}):  强制={r.forced_value:+.2f}   "
              f"(prompt 自然 max={r.prompt_feat_max:.2f})")
        A(f"│ 回答: {_fmt_gen(r.text, show_chars)}")
        if r.top_feats:
            tf = "  ".join(f"f{i}({v:.1f})" for i, v in r.top_feats[:6])
            A(f"│ 生成阶段活跃特征: {tf}")
        A("└" + "─" * 77)

    # 特征层面的差异（只看生成阶段）
    if baseline is not None and len(runs) > 1:
        A("\n【特征层面差异】生成阶段被挤掉 / 新冒出的特征:")
        base_set = {i: v for i, v in baseline.top_feats}
        for r in runs[1:]:
            cur = {i: v for i, v in r.top_feats}
            gone = [(i, base_set[i]) for i in base_set if i not in cur]
            new = [(i, cur[i]) for i in cur if i not in base_set]
            A(f"  {r.label}:")
            A(f"    被挤掉: "
              + (", ".join(f"f{i}({v:.1f})" for i, v in gone) or "（无）"))
            A(f"    新冒出: "
              + (", ".join(f"f{i}({v:.1f})" for i, v in new) or "（无）"))

    # 效价对比
    A("\n【文本效价】(词典打分)")
    for r in runs:
        A(f"  {r.label:12s}  valence={E.lexicon_valence(r.text):+.3f}  "
          f"arousal={E.arousal_score(r.text):+.3f}  "
          f"该情绪词密度={E.marker_rate(r.text, cat):.2f}/100字")
    return "\n".join(L)


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------

def pick_word_feature(bank: Dict, word: str) -> Tuple[List[int], float, Dict[int, float]]:
    """从 bank 里取某个**具体情绪词**的特征。"""
    e = bank.get("words", {}).get(word)
    if not e:
        raise SystemExit(f"bank 里没有情绪词「{word}」（先跑 probe，或该词不在词表）")
    cands = sorted(e.get("candidates", []), key=lambda c: -c.get("score", 0))
    if not cands:
        raise SystemExit(f"「{word}」的候选池为空 —— 该模型对这个词的表征弱")
    fids = [int(c["feature_id"]) for c in cands[:1]]
    max_act = {int(c["feature_id"]): float(c.get("max_act", 0.0)) for c in cands}
    return fids, float(cands[0].get("score", 0.0)), max_act


def pick_features(bank: Dict, cat: str, n: int) -> Tuple[List[int], float, Dict[int, float]]:
    """从 bank 里挑该情绪的 top-n 特征。"""
    entry = bank.get("categories", {}).get(cat)
    if not entry:
        raise SystemExit(f"bank 里没有 {cat}（先跑 probe）")
    cands = sorted(entry.get("candidates", []), key=lambda c: -c.get("score", 0))
    if not cands:
        raise SystemExit(f"{cat} 的候选池为空 —— 该模型对此情绪表征弱，"
                         f"无法钳制（这本身就是阴性结果）")
    top = cands[:n]
    fids = [int(c["feature_id"]) for c in top]
    score = float(top[0].get("score", 0.0))
    max_act = {int(c["feature_id"]): float(c.get("max_act", 0.0)) for c in cands}
    return fids, score, max_act


# --------------------------------------------------------------------------
# 剂量-反应扫描
# --------------------------------------------------------------------------

DEFAULT_SWEEP = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0,
                 -0.5, -1.0, -2.0, -3.0, -5.0, -8.0, -10.0]


def _rep_rate(text: str, n: int = 4) -> float:
    from .emotion_lab import repetition_rate
    return repetition_rate(text, n)


def sweep_multipliers(lab, prompt: str, cat: str, fids: Sequence[int],
                      max_act: Dict[int, float], score: float,
                      multipliers: Sequence[float], max_new_tokens: int,
                      temperature: float, seed: int,
                      use_chat_template: bool = True,
                      show_chars: Optional[int] = 60) -> str:
    """同一特征扫一遍倍数，看剂量-反应关系。"""
    meta = E.CATEGORIES[cat]
    primary = int(fids[0])
    ref = max_act.get(primary, 0.0)

    rows = []
    for m in sorted(multipliers):
        r = run_once(lab, prompt, fids, max_act,
                     None if m == 0 else m,
                     max_new_tokens, temperature, seed, top_k=0,
                     use_chat_template=use_chat_template)
        rows.append((m, r))

    L = []
    A = L.append
    A("=" * 96)
    A(f"输入: {prompt}")
    A(f"情绪: {meta['zh']} ({cat})   目标特征 f{primary}   score={score:.4f}"
      f"   max_i={ref:.2f}   生成长度={max_new_tokens} tokens")
    A("=" * 96)
    A(f"{'倍数':>7s} │ {'强制激活':>9s} │ {'效价':>6s} │ {'情绪词':>6s} │ "
      f"{'重复率':>6s} │ 回答")
    A("─" * 96)
    for m, r in rows:
        forced = "（自然）" if m == 0 else f"{m * ref:+9.1f}"
        A(f"{m:+7.1f} │ {forced:>9s} │ {E.lexicon_valence(r.text):+6.2f} │ "
          f"{E.marker_rate(r.text, cat):6.2f} │ {_rep_rate(r.text):6.2f} │ "
          f"{_fmt_gen(r.text, show_chars)}")
    A("─" * 96)

    # 崩溃点：重复率首次超过 0.5 的倍数
    broke = [m for m, r in rows if _rep_rate(r.text) > 0.5]
    if broke:
        A(f"⚠ 崩溃点（4-gram 重复率 > 0.5）：倍数 ≥ {min(broke):+.1f} "
          f"或 ≤ {max(m for m in broke if m < 0):+.1f}" if any(m < 0 for m in broke)
          else f"⚠ 崩溃点（重复率 > 0.5）：倍数 ≥ {min(broke):+.1f}")
    else:
        A("✓ 全程未崩溃（重复率均 ≤ 0.5）")
    return "\n".join(L)


def sweep_features(lab, prompt: str, cat: str, bank: Dict, multiplier: float,
                   max_new_tokens: int, temperature: float, seed: int,
                   use_chat_template: bool = True,
                   show_chars: Optional[int] = 60) -> str:
    """固定倍数，扫候选池里各特征，看哪些是因果性的。"""
    meta = E.CATEGORIES[cat]
    entry = bank["categories"][cat]
    cands = sorted(entry["candidates"], key=lambda c: -c["score"])
    max_act = {int(c["feature_id"]): float(c.get("max_act", 0.0)) for c in cands}

    base = run_once(lab, prompt, [cands[0]["feature_id"]], max_act, None,
                    max_new_tokens, temperature, seed, top_k=0,
                    use_chat_template=use_chat_template)

    L = []
    A = L.append
    A("=" * 96)
    A(f"输入: {prompt}")
    A(f"情绪: {meta['zh']} ({cat})   固定倍数 {multiplier:+g}x   "
      f"扫{len(cands)} 个候选特征")
    A("=" * 96)
    A(f"基线(default): {E.lexicon_valence(base.text):+.2f} │ "
      f"{_fmt_gen(base.text, show_chars)}")
    A("─" * 96)
    A(f"{'特征':>6s} │ {'score':>7s} │ {'d':>5s} │ {'max_i':>7s} │ "
      f"{'效价':>6s} │ {'Δ效价':>6s} │ {'重复率':>6s} │ 回答")
    A("─" * 96)
    bv = E.lexicon_valence(base.text)
    for c in cands:
        fid = int(c["feature_id"])
        r = run_once(lab, prompt, [fid], max_act, multiplier,
                     max_new_tokens, temperature, seed, top_k=0,
                     use_chat_template=use_chat_template)
        d = (c.get("validation", {}).get("criterion_activation", {})
             .get("cohens_d"))
        v = E.lexicon_valence(r.text)
        A(f"f{fid:5d} │ {c['score']:7.3f} │ "
          f"{(d if d is not None else float('nan')):5.2f} │ "
          f"{c.get('max_act', 0):7.2f} │ {v:+6.2f} │ {v - bv:+6.2f} │ "
          f"{_rep_rate(r.text):6.2f} │ {_fmt_gen(r.text, show_chars)}")
    A("─" * 96)
    A("Δ效价 = 钳制后效价 − 基线效价；符号与该情绪的效价同号 = 因果方向正确")
    return "\n".join(L)


# --------------------------------------------------------------------------
# 交互式
# --------------------------------------------------------------------------

REPL_HELP = """可用命令（以 : 开头）：
  :mult 2,-2,5      设置钳制倍数（逗号分隔）
  :emo anger        切换情绪类别
  :feat 1234        直接指定特征 id（清除后用 :feat off 恢复从 bank 选）
  :word 嫉妒        切到某个具体情绪词的特征（:word off 恢复按类别）
  :nfeat 3          每个情绪钳制几个特征
  :temp 0.7         设置采样温度（0 = 确定性）
  :tokens 80        设置生成长度
  :show 300         设置显示字数（0 或 all = 不截断）
  :sweep            对当前情绪做剂量-反应扫描
  :sweepf 5         对候选池做特征扫描（固定倍数）
  :help             显示本帮助
  :q                退出
直接输入文本则执行对比。"""


def run_batch(lab, lines: Sequence[str], cat: str, fids: Sequence[int],
              score: float, max_act: Dict[int, float],
              multipliers: Sequence[float], max_new_tokens: int,
              temperature: float, seed: int, use_chat_template: bool,
              show_chars: Optional[int]) -> str:
    """对一批句子逐条跑 default + 各倍数，输出对比表。"""
    meta = E.CATEGORIES[cat]
    L = []
    A = L.append
    A("=" * 100)
    A(f"情绪: {meta['zh']} ({cat})   特征 f{fids[0]}   score={score:.4f}   "
      f"倍数={list(multipliers)}   共 {len(lines)} 句")
    A("=" * 100)

    agg = {"default": [], **{f"{m:+g}": [] for m in multipliers}}
    for i, sent in enumerate(lines):
        A(f"\n[{i + 1}/{len(lines)}] {sent}")
        base = run_once(lab, sent, fids, max_act, None, max_new_tokens,
                        temperature, seed, top_k=0,
                        use_chat_template=use_chat_template)
        A(f"  {'default':10s} │ 效价 {E.lexicon_valence(base.text):+5.2f} │ "
          f"{_fmt_gen(base.text, show_chars)}")
        agg["default"].append(E.lexicon_valence(base.text))
        for m in multipliers:
            r = run_once(lab, sent, fids, max_act, m, max_new_tokens,
                         temperature, seed, top_k=0,
                         use_chat_template=use_chat_template)
            v = E.lexicon_valence(r.text)
            agg[f"{m:+g}"].append(v)
            A(f"  {m:+9g}x │ 效价 {v:+5.2f} │ {_fmt_gen(r.text, show_chars)}")

    A("\n" + "=" * 100)
    A("【汇总】平均效价")
    A(f"{'条件':>12s} │ {'平均效价':>8s} │ {'相对基线':>9s}")
    A("─" * 40)
    b = float(np.mean(agg["default"])) if agg["default"] else 0.0
    A(f"{'default':>12s} │ {b:+8.3f} │ {'—':>9s}")
    for m in multipliers:
        k = f"{m:+g}"
        v = float(np.mean(agg[k])) if agg[k] else 0.0
        A(f"{k + 'x':>12s} │ {v:+8.3f} │ {v - b:+9.3f}")
    A("=" * 100)
    return "\n".join(L)


def cmd_chat(args) -> None:
    from .emotion_lab import build_lab, emotion_list, log, _load_bank

    lab = build_lab(args)
    bank = _load_bank(args.bank) if args.bank and os.path.exists(args.bank) else {}
    cats = emotion_list(args)

    multipliers: List[float] = []
    if args.multipliers:
        multipliers = [float(m) for m in args.multipliers.split(",")]

    state = {
        "cats": list(cats),
        "multipliers": list(multipliers),
        "feature_id": getattr(args, "feature_id", None),
        "word": getattr(args, "word", None),
        "n_features": args.n_features,
        "temperature": args.temperature,
        "max_new_tokens": args.max_new_tokens,
        "use_chat_template": not args.no_chat_template,
    }

    # --sweep-multipliers 是逗号分隔字符串，这里解析成 float 列表
    sweep_mults = [float(x) for x in args.sweep_multipliers.split(",") if x.strip()]

    def resolve(cat: str):
        """返回 (fids, score, max_act)；失败返回 None。"""
        if state["feature_id"] is not None:
            fids = [int(state["feature_id"])]
            return fids, float("nan"), {fids[0]: float(args.max_act or 1.0)}
        if state["word"] is not None:
            try:
                return pick_word_feature(bank, state["word"])
            except SystemExit as exc:
                print(f"\n[skip] {exc}")
                return None
        try:
            return pick_features(bank, cat, state["n_features"])
        except SystemExit as exc:
            print(f"\n[skip] {cat}: {exc}")
            return None

    def handle(prompt: str, mode: str = "compare") -> None:
        for cat in state["cats"]:
            got = resolve(cat)
            if got is None:
                continue
            fids, score, max_act = got
            if mode == "sweep":
                print(sweep_multipliers(
                    lab, prompt, cat, fids, max_act, score,
                    sweep_mults, state["max_new_tokens"],
                    state["temperature"], args.seed, state["use_chat_template"],
                    args.show_chars))
                print()
            elif mode == "sweepf":
                print(sweep_features(
                    lab, prompt, cat, bank, args.sweep_feature_multiplier,
                    state["max_new_tokens"], state["temperature"], args.seed,
                    state["use_chat_template"], args.show_chars))
                print()
            else:
                runs: List[RunResult] = []
                base = run_once(lab, prompt, fids, max_act, None,
                                state["max_new_tokens"], state["temperature"],
                                args.seed, args.top_k, state["use_chat_template"])
                runs.append(base)
                for m in state["multipliers"]:
                    runs.append(run_once(
                        lab, prompt, fids, max_act, m,
                        state["max_new_tokens"], state["temperature"],
                        args.seed, args.top_k, state["use_chat_template"]))
                print(render(prompt, cat, fids, score, runs, base,
                             args.show_chars))
                print()

    def repl_command(line: str) -> bool:
        """处理 : 开头的命令。返回 False 表示要退出。"""
        parts = line[1:].strip().split()
        if not parts:
            return True
        cmd, rest = parts[0].lower(), parts[1:]
        if cmd in ("q", "quit", "exit"):
            return False
        if cmd == "help":
            print(REPL_HELP)
        elif cmd == "mult":
            state["multipliers"] = [float(x) for x in rest[0].split(",")] if rest else []
            print(f"  倍数 = {state['multipliers']}")
        elif cmd == "emo":
            state["cats"] = [x.strip() for x in rest[0].split(",")] if rest else []
            print(f"  情绪 = {state['cats']}")
        elif cmd == "feat":
            state["feature_id"] = None if (not rest or rest[0] == "off") \
                else int(rest[0])
            print(f"  特征 = {state['feature_id']}"
                  f"{'（从 bank 选）' if state['feature_id'] is None else ''}")
        elif cmd == "word":
            state["word"] = None if (not rest or rest[0] == "off") else rest[0]
            print(f"  情绪词 = {state['word'] or '（按类别）'}")
        elif cmd == "nfeat":
            state["n_features"] = int(rest[0])
            print(f"  每情绪特征数 = {state['n_features']}")
        elif cmd == "temp":
            state["temperature"] = float(rest[0])
            print(f"  温度 = {state['temperature']}")
        elif cmd == "tokens":
            state["max_new_tokens"] = int(rest[0])
            print(f"  生成长度 = {state['max_new_tokens']} tokens")
        elif cmd == "show":
            args.show_chars = None if (not rest or rest[0] in ("0", "all")) \
                else int(rest[0])
            print(f"  显示字数 = {args.show_chars or '不截断'}")
        elif cmd == "sweep":
            return "sweep"
        elif cmd == "sweepf":
            args.sweep_feature_multiplier = float(rest[0]) if rest else 5.0
            return "sweepf"
        else:
            print(f"  未知命令 :{cmd}（输入 :help 查看）")
        return True

    if args.texts_file:
        with open(args.texts_file, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f
                     if ln.strip() and not ln.startswith("#")]
        if not lines:
            raise SystemExit(f"{args.texts_file} 里没有有效句子")
        log(f"[chat] 批量模式：{len(lines)} 句 <- {args.texts_file}")
        for cat in state["cats"]:
            got = resolve(cat)
            if got is None:
                continue
            fids, score, max_act = got
            print(run_batch(lab, lines, cat, fids, score, max_act,
                            state["multipliers"], state["max_new_tokens"],
                            state["temperature"], args.seed,
                            state["use_chat_template"], args.show_chars))
            print()
        lab.close()
        return

    if args.text:
        handle(args.text, "sweep" if args.sweep else
               ("sweepf" if args.sweep_features else "compare"))
        lab.close()
        return

    print("交互模式：输入文本回车即可；:help 查看命令；:q 退出。")
    print(f"当前情绪: {state['cats']}   钳制倍数: {state['multipliers']}\n")
    pending_mode: Optional[str] = None
    while True:
        try:
            prompt = input("输入文本> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not prompt:
            continue
        if prompt.startswith(":"):
            r = repl_command(prompt)
            if r is False:
                break
            if isinstance(r, str):
                pending_mode = r
                print(f"  下一条输入将执行 {r} 模式")
            continue
        handle(prompt, pending_mode or "compare")
        pending_mode = None
    lab.close()
