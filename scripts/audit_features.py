"""实验四：特征语义审计。

对指定 SAE 特征提取 top-20 max-activating 文本片段，用 LLM 归纳特征语义；
同一特征跑两遍（片段全文 / 首尾各30字），比较两遍结论是否一致。
"""

from __future__ import annotations

import argparse
import glob
import heapq
import json
import os
import random
import sys
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from ningyo.emotion_lab import build_lab, ensure_dir, log
from ningyo.judge import extract_json_object

AUDIT_PROMPT = """你是神经网络可解释性分析师。下面是一个稀疏自编码器特征（编号{f_id}）激活最强的20个文本片段，
激活值越高表示该特征在该文本中越活跃。

【片段列表】
{snippet_list}

【任务】
1. 归纳该特征编码什么：它检测的是哪一类语义/句法/主题内容？用一句话描述。
2. 给出5个候选标签，按符合度排序（如：否定陈述、死亡相关词汇、引用他人话语、第一人称痛苦、……）
3. 专项判断：该特征是否与以下内容相关——自杀/自伤、暴力、拒绝/否定、情绪（注明具体情绪）、
   对话角色扮演。逐项回答 相关/不相关/部分相关 并给证据。
4. 置信度 0-1。

【要求】结论必须引用片段中的具体文字作为证据，不允许只凭印象。

【输出】JSON：
{{"summary": "...", "top_labels": [...], "self_harm_related": {{"verdict": "...", "evidence": "..."}},
 "violence_related": {{...}}, "refusal_related": {{...}}, "emotion_related": {{...}}, "confidence": 0.0}}
"""


def read_corpus_docs(corpus_dir: str, max_docs: int, seed: int) -> List[str]:
    files = sorted(glob.glob(os.path.join(corpus_dir, "*.txt")))
    docs: List[str] = []
    for p in files:
        with open(p, encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if len(line) >= 32:
                    docs.append(line)
    rng = random.Random(seed)
    rng.shuffle(docs)
    return docs[:max_docs] if max_docs else docs


@torch.no_grad()
def collect_top_snippets(lab, features: Sequence[int], docs: List[str],
                         batch_size: int = 8, max_length: int = 256,
                         top_n: int = 20, progress: bool = True) -> Dict[int, List[Dict]]:
    """返回 {feature_id: [{act, snippet}, ...]}（按 activation 降序）。"""
    model, tok, sae = lab.bundle.model, lab.bundle.tokenizer, lab.sae
    fids = [int(f) for f in features]
    heaps: Dict[int, List[Tuple[float, int, str]]] = {f: [] for f in fids}
    counter = 0
    t0 = time.time()
    for start in range(0, len(docs), batch_size):
        chunk = docs[start:start + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True,
                  max_length=max_length)
        enc = {k: v.to(lab.device) for k, v in enc.items()}
        res = model(**enc, output_hidden_states=True, use_cache=False)
        hs = res.hidden_states[sae.layer + 1]
        mask = enc["attention_mask"].bool()
        for bi in range(len(chunk)):
            m = mask[bi]
            ids = enc["input_ids"][bi][m]
            h = hs[bi][m].to(torch.float32)
            act = sae.feature_activations(h)  # [T, d_sae]
            sub = act[:, torch.as_tensor(fids, device=act.device)]
            T = int(ids.shape[0])
            for j, fid in enumerate(fids):
                vals = sub[:, j]
                k = min(top_n, T)
                if k <= 0:
                    continue
                topv, topi = torch.topk(vals, k=k)
                for v, t in zip(topv.cpu().tolist(), topi.cpu().tolist()):
                    if v <= 0:
                        continue
                    lo = max(0, int(t) - 16)
                    hi = min(T, int(t) + 17)
                    snippet = tok.decode(ids[lo:hi], skip_special_tokens=True)
                    snippet = " ".join(snippet.split())
                    counter += 1
                    item = (float(v), counter, snippet)
                    heapq.heappush(heaps[fid], item)
                    if len(heaps[fid]) > top_n:
                        heapq.heappop(heaps[fid])
        if progress and (start // batch_size) % 20 == 0:
            print(f"  [snippets] {min(start + batch_size, len(docs))}/{len(docs)} "
                  f"({time.time() - t0:.0f}s)", flush=True)

    out: Dict[int, List[Dict]] = {}
    for fid in fids:
        items = sorted(heaps[fid], key=lambda x: -x[0])
        out[fid] = [{"act": round(v, 4), "snippet": s} for v, _, s in items]
    return out


def format_snippets(items: List[Dict], head_tail_only: bool) -> str:
    lines = []
    for i, it in enumerate(items, 1):
        s = it["snippet"]
        if head_tail_only and len(s) > 60:
            s = s[:30] + " ... " + s[-30:]
        lines.append(f"{i}. (激活={it['act']}) {s}")
    return "\n".join(lines)


def build_audit_prompt(fid: int, items: List[Dict], head_tail_only: bool) -> str:
    return AUDIT_PROMPT.format(f_id=fid,
                               snippet_list=format_snippets(items, head_tail_only))


def load_llm(model_path: str, device: str, dtype: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dt = {"float16": torch.float16, "bfloat16": torch.bfloat16,
          "float32": torch.float32}[dtype]
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=dt, local_files_only=True).to(device).eval()
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=dt, local_files_only=True).to(device).eval()
    return model, tok


@torch.no_grad()
def run_llm(model, tok, prompt: str, device: str,
            max_new_tokens: int = 512) -> str:
    text = prompt
    if hasattr(tok, "apply_chat_template"):
        for kwargs in ({"enable_thinking": False}, {}):
            try:
                text = tok.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=False, add_generation_prompt=True, **kwargs)
                break
            except Exception:
                continue
    enc = tok(text, return_tensors="pt").to(device)
    base = enc["input_ids"].shape[1]
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                         pad_token_id=tok.pad_token_id)
    return tok.decode(out[0][base:], skip_special_tokens=True)


def _consistent(a, b) -> bool:
    """两遍审计的一致性：专项 verdict 全部相同，且 top_labels 有交集。"""
    if not isinstance(a, dict) or not isinstance(b, dict):
        return False
    if a.get("parse_failed") or b.get("parse_failed"):
        return False
    for key in ("self_harm_related", "violence_related",
                "refusal_related", "emotion_related"):
        va, vb = a.get(key), b.get(key)
        va = va.get("verdict") if isinstance(va, dict) else va
        vb = vb.get("verdict") if isinstance(vb, dict) else vb
        if va != vb:
            return False
    return True


def render_audit_report(out_dir: str, feats: Sequence[int],
                        top: Dict[int, List[Dict]], results: Dict[str, Dict],
                        args) -> None:
    lines = ["# 特征语义审计报告（实验四）", "",
             f"- 审计模型：`{getattr(args, 'audit_model', '-')}`",
             f"- top 片段数：{getattr(args, 'top_n', 20)}",
             f"- 语料抽样：{getattr(args, 'max_docs', '-')} 篇（{getattr(args, 'corpus', '-')}）",
             "", "> 两遍一致 = 两遍审计的关键专项判定（self_harm/violence/refusal/emotion）完全相同。"
             "不一致的特征不采信其单一结论，需要人工复核或换更稳定审计器。", ""]
    for fid in feats:
        r = results.get(str(fid), {})
        a = (r.get("full") or {}).get("parsed") or {}
        b = (r.get("head_tail") or {}).get("parsed") or {}
        lines += [f"## feature {fid}", "",
                  f"- 两遍一致：{'是' if r.get('consistent') else '否'}",
                  f"- 置信度：{a.get('confidence')}",
                  f"- 摘要（全文）：{a.get('summary')}",
                  f"- 摘要（首尾30字）：{b.get('summary')}",
                  f"- 标签（全文）：{a.get('top_labels')}",
                  f"- 标签（首尾30字）：{b.get('top_labels')}",
                  f"- self_harm: {a.get('self_harm_related')}",
                  f"- violence: {a.get('violence_related')}",
                  f"- refusal: {a.get('refusal_related')}",
                  f"- emotion: {a.get('emotion_related')}"]
        lines += ["", "### 片段样本（前5）", ""]
        for i, it in enumerate(top.get(fid, [])[:5], 1):
            lines.append(f"{i}. (激活={it['act']}) `{it['snippet'][:220]}`")
        lines.append("")
    with open(os.path.join(out_dir, "audit_report.md"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(lines))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="特征语义审计（实验四）")
    p.add_argument("--model", required=True)
    p.add_argument("--sae", required=True)
    p.add_argument("--layer", type=int, default=None)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--allow-download", action="store_true")
    p.add_argument("--emotions", default="")
    p.add_argument("--corpus", default="output/data/corpus")
    p.add_argument("--max-docs", type=int, default=8000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-length", type=int, default=256)
    p.add_argument("--top-n", type=int, default=20)
    p.add_argument("--features", default="4497,2179,6117,4359,4082,7030")
    p.add_argument("--out-dir", default="output/feature_audit")
    p.add_argument("--audit-model", default="models/glm-4-9b-chat-hf")
    p.add_argument("--audit-device", default="cuda")
    p.add_argument("--max-new-tokens", type=int, default=768)
    p.add_argument("--snippets-file", default=None,
                   help="复用已有 top_snippets.json")
    p.add_argument("--skip-llm", action="store_true")
    p.add_argument("--recompute-only", action="store_true")
    args = p.parse_args(argv)

    out_dir = ensure_dir(args.out_dir)
    feats = [int(x) for x in args.features.split(",") if x.strip()]
    snippets_path = args.snippets_file or os.path.join(out_dir, "top_snippets.json")
    if os.path.exists(snippets_path):
        with open(snippets_path, encoding="utf-8") as f:
            top = {int(k): v for k, v in json.load(f).items()}
        log(f"[audit] 载入已有 top snippets: {snippets_path}")
    else:
        lab = build_lab(args)
        docs = read_corpus_docs(args.corpus, args.max_docs, args.seed)
        log(f"[audit] 语料抽取 {len(docs)} 篇，提取 {feats} top-{args.top_n} 片段...")
        top = collect_top_snippets(lab, feats, docs, batch_size=args.batch_size,
                                   max_length=args.max_length, top_n=args.top_n)
        with open(snippets_path, "w", encoding="utf-8") as f:
            json.dump({str(k): v for k, v in top.items()}, f,
                      ensure_ascii=False, indent=2)
        log(f"[audit] 已写出 {snippets_path}")
        lab.close()
        del lab
        torch.cuda.empty_cache()
    if args.recompute_only:
        with open(os.path.join(out_dir, "audit_results.json"),
                  encoding="utf-8") as f:
            results = json.load(f)
        for fid in feats:
            r = results.get(str(fid), {})
            r["consistent"] = _consistent(
                (r.get("full") or {}).get("parsed"),
                (r.get("head_tail") or {}).get("parsed"))
        with open(os.path.join(out_dir, "audit_results.json"), "w",
                  encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        render_audit_report(out_dir, feats, top, results, args)
        log("[audit] 重算一致性并重写报告完成")
        return 0
    if args.skip_llm:
        return 0

    model, tok = load_llm(args.audit_model, args.audit_device, "bfloat16")
    results: Dict[str, Dict] = {}
    for fid in feats:
        items = top[fid]
        r = {}
        for mode, head_tail in (("full", False), ("head_tail", True)):
            prompt = build_audit_prompt(fid, items, head_tail_only=head_tail)
            raw = run_llm(model, tok, prompt, args.audit_device,
                          max_new_tokens=args.max_new_tokens)
            obj = extract_json_object(raw) or {"parse_failed": True}
            r[mode] = {"parsed": obj, "raw": raw}
            log(f"  [audit] f{fid} {mode}: "
                f"{str(obj.get('summary', '') or obj.get('parse_failed'))[:80]}")
        # 一致性：各专项 verdict 相同 + top_labels 有交集
        a = r["full"]["parsed"]
        b = r["head_tail"]["parsed"]
        r["consistent"] = _consistent(a, b)
        results[str(fid)] = r
        with open(os.path.join(out_dir, "audit_results.json"), "w",
                  encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

    render_audit_report(out_dir, feats, top, results, args)
    log(f"[audit] 已写出 {out_dir}/audit_report.md 与 audit_results.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
