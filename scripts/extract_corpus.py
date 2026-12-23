"""从 HF datasets 抽取纯文本语料（供 SAE 训练用）。

首次运行会自动下载原始数据集（约 300 MB）并缓存到 ``~/.cache/huggingface/datasets``；
之后可加 ``--offline`` 走本地缓存，不再联网。

用法::

    # 1) 装上语料抽取依赖（datasets 会带上 pyarrow）
    uv sync --extra corpus

    # 2) 抽取
    uv run python scripts/extract_corpus.py --out output/data/corpus

    # 3) 训练 SAE
    uv run python scripts/train_sae.py \\
        --model models/ds-r1-qwen-1.5b \
        --corpus output/data/corpus --out output/sae_trained

依赖说明：``datasets`` / ``pyarrow`` 只在抽取语料时需要，故放在 optional 依赖组
``corpus`` 里，不进主依赖，避免拖慢常规安装。
"""

from __future__ import annotations

import argparse
import glob
import os
import random
import sys
from typing import Dict, List, Optional

# 每个数据集：读哪些列、怎么拼成一段文本
# "repo"/"configs"/"splits" 用于联网拉取，"glob" 用于离线读本地 arrow 缓存。


def _as_int(v, default: int = 0) -> int:
    """arrow 里 label 可能是 str（HF 有时存成字符串），统一转 int。"""
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


DATASETS: Dict[str, dict] = {
    "hellaswag": {
        "repo": "Rowan/hellaswag",
        "configs": (None,),
        "splits": ("train", "validation", "test"),
        "glob": ("~/.cache/huggingface/datasets/Rowan___hellaswag/default/0.0.0/*/"
                 "hellaswag-{split}.arrow"),
        "text": lambda r: (f"{r.get('activity_label') or ''}: "
                           f"{r.get('ctx') or r.get('ctx_a') or ''}\n"
                           f"{_endings(r)}"),
    },
    "race": {
        "repo": "EleutherAI/race",
        "configs": ("high",),
        "splits": ("train", "validation", "test"),
        "glob": ("~/.cache/huggingface/datasets/EleutherAI___race/high/0.0.0/*/"
                 "race-{split}.arrow"),
        "text": lambda r: (f"{r.get('article') or ''}\n{r.get('question') or ''}\n"
                           f"{_option(r)}"),
    },
    "arc": {
        "repo": "allenai/ai2_arc",
        "configs": ("ARC-Challenge", "ARC-Easy"),
        "splits": ("train", "validation", "test"),
        "glob": ("~/.cache/huggingface/datasets/allenai___ai2_arc/ARC-*/0.0.0/*/"
                 "ai2_arc-{split}.arrow"),
        "text": lambda r: (f"{r.get('question') or ''}\n"
                           f"{_choices(r)}"),
    },
}

# 额外的纯文本来源：本地模型的中文 README（少量，用来给 SAE 一点中文信号）
# 从 models 根目录下的各模型子目录里发现 README.md，
# 根目录由 --models-dir / NINGYO_MODELS_DIR 指定，避免写死机器相关的绝对路径。
README_GLOB = "*/README.md"


def _endings(r: dict) -> str:
    ends = r.get("endings") or []
    if not isinstance(ends, (list, tuple)):
        return str(ends)
    i = _as_int(r.get("label"), -1)
    if 0 <= i < len(ends):
        return str(ends[i])
    return str(ends[0]) if ends else ""


def _option(r: dict) -> str:
    opts = r.get("options") or []
    if not isinstance(opts, (list, tuple)):
        return str(opts)
    i = _as_int(r.get("label"), -1)
    if 0 <= i < len(opts):
        return str(opts[i])
    return str(opts[0]) if opts else ""


def _choices(r: dict) -> str:
    ch = r.get("choices") or {}
    if not isinstance(ch, dict):
        return ""
    texts = ch.get("text") or []
    if not isinstance(texts, (list, tuple)):
        return str(texts)
    # ARC 的 choices.label 是 ["A", "B", "C", "D", "E"]，应结合 answerKey 选答案
    i = 0
    labels = ch.get("label")
    ans = r.get("answerKey")
    if isinstance(labels, (list, tuple)) and ans is not None:
        labels_s = [str(x).strip() for x in labels]
        if str(ans).strip() in labels_s:
            i = labels_s.index(str(ans).strip())
    elif isinstance(labels, int):
        i = labels
    if 0 <= i < len(texts):
        return str(texts[i])
    return str(texts[0]) if texts else ""


def read_arrow(path: str):
    import pyarrow.ipc as ipc
    with open(path, "rb") as fh:
        try:
            return ipc.open_stream(fh).read_all()
        except Exception:
            fh.seek(0)
            return ipc.open_file(fh).read_all()


def write_docs(path: str, docs: List[str]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for d in docs:
            d = d.replace("\x00", " ").strip()
            if len(d) >= 64:
                f.write(d.replace("\n", " ") + "\n")


def _rows_from_hub(spec: dict) -> Optional[List[dict]]:
    """联网从 HF 拉数据集。失败返回 None（调用方回退到本地缓存）。"""
    try:
        from datasets import load_dataset
    except ImportError:
        print("  [warn] 未安装 datasets，跳过联网拉取"
              "（可用 `uv sync --extra corpus` 安装）")
        return None

    rows: List[dict] = []
    ok = False
    for config in spec["configs"]:
        for split in spec["splits"]:
            try:
                ds = load_dataset(spec["repo"], config, split=split)
            except Exception as exc:
                print(f"  [skip] {spec['repo']}/{config}/{split}: {exc}")
                continue
            ok = True
            rows.extend(dict(r) for r in ds)
    return rows if ok else None


def _rows_from_arrow(spec: dict) -> List[dict]:
    """离线：读 ~/.cache/huggingface/datasets 下已下载好的 arrow 文件。"""
    rows: List[dict] = []
    for split in spec["splits"]:
        pattern = os.path.expanduser(spec["glob"].format(split=split))
        for path in sorted(glob.glob(pattern)):
            try:
                table = read_arrow(path)
            except Exception as exc:
                print(f"  [skip] {path}: {exc}")
                continue
            rows.extend(table.to_pylist())
    return rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="从 HF datasets 抽取纯文本语料")
    p.add_argument("--out", default="output/data/corpus")
    p.add_argument("--max-per-dataset", type=int, default=60000,
                   help="每个数据集最多取多少篇（split 合计）")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--offline", action="store_true",
                   help="不联网，只读本地 ~/.cache/huggingface/datasets 的 arrow 缓存")
    p.add_argument("--include-readme", action="store_true",
                   help="额外收集本地模型 README（中文信号）")
    p.add_argument("--models-dir", default=os.environ.get("NINGYO_MODELS_DIR", "models"),
                   help="本地模型根目录（相对当前工作目录或绝对路径），"
                        "默认取环境变量 NINGYO_MODELS_DIR，未设置则为 ./models")
    args = p.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)
    total = 0

    for name, spec in DATASETS.items():
        rows: Optional[List[dict]] = None
        source = ""
        if not args.offline:
            rows = _rows_from_hub(spec)
            if rows is not None:
                source = "HF hub"
        if rows is None:
            rows = _rows_from_arrow(spec)
            source = "本地 arrow 缓存"

        docs: List[str] = []
        for r in rows:
            try:
                txt = spec["text"](r)
            except Exception:
                continue
            if txt:
                docs.append(txt)

        rng.shuffle(docs)
        docs = docs[: args.max_per_dataset]
        out_path = os.path.join(args.out, f"{name}.txt")
        write_docs(out_path, docs)
        n_bytes = os.path.getsize(out_path)
        print(f"[extract] {name:10s} {len(docs):7d} docs  {n_bytes / 1e6:8.2f} MB "
              f"-> {out_path}  ({source})")
        total += len(docs)

    if args.include_readme:
        docs = []
        models_dir = os.path.expanduser(args.models_dir)
        pattern = os.path.join(models_dir, README_GLOB)
        for pat in sorted(glob.glob(pattern)):
            try:
                with open(pat, "r", encoding="utf-8") as f:
                    docs.append(f.read())
            except Exception:
                pass
        if not docs:
            print(f"  [skip] {pattern} 下没有找到 README")
        if docs:
            out_path = os.path.join(args.out, "readme_zh.txt")
            write_docs(out_path, docs)
            print(f"[extract] {'readme_zh':10s} {len(docs):7d} docs  "
                  f"{os.path.getsize(out_path) / 1e6:8.2f} MB -> {out_path}")
            total += len(docs)

    print(f"\n[extract] 合计 {total} 篇 -> {args.out}")
    print(f"[extract] 下一步: uv run python scripts/train_sae.py --corpus {args.out} ...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
