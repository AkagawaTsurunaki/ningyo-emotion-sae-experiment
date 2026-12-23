"""把训练好的 SAE 打包成可以上传到 HuggingFace 的形式。

做三件事：

1. **修正 ``config.json`` 里的 ``model_id``** —— 训练时写进去的是本地路径
   （如 ``models/Qwen3.5-4B``），但 HF 上的用户需要的是官方 repo id
   （如 ``Qwen/Qwen3.5-4B``），否则他们不知道该下载哪个底座模型。
2. **清理本地路径** —— 训练元信息里的语料路径（如 ``output/data/corpus``）
   不会带进公开发布的 config。
3. **生成模型卡（README.md）** —— 说明这是哪个底座模型、哪一层、
   怎么加载、以及底座模型的许可证；卡片里的仓库 id 与代码仓库地址
   会替换成实际值（代码仓库默认从 git remote origin 推断）。

用法::

    # 只打包到本地目录，人工检查后再上传
    uv run python scripts/publish_sae_to_hf.py \\
        --sae output/sae_qwen3_5_4b \\
        --out-dir hf/ningyo-sae-qwen3_5_4b

    # 直接推送到 HuggingFace（需要 huggingface_hub 与已登录的 token）
    uv run --extra huggingface python scripts/publish_sae_to_hf.py \\
        --sae output/sae_qwen3_5_4b \\
        --out-dir hf/ningyo-sae-qwen3_5_4b \\
        --repo-id <你的用户名>/ningyo-sae-qwen3_5_4b --push

底座模型 repo id 可以用 ``--base-model`` 显式指定；不给时会尝试从
config.json 的 ``model_id`` 推断（``models/Qwen3.5-4B`` → ``Qwen/Qwen3.5-4B``）。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

# 本地模型目录名 → 官方 HuggingFace repo id
KNOWN_BASE_MODELS = {
    "Qwen3.5-4B": "Qwen/Qwen3.5-4B",
    "glm-4-9b-chat-hf": "THUDM/glm-4-9b-chat-hf",
    "DeepSeek-R1-Distill-Qwen-1.5B": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "ds-r1-qwen-1.5b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
}

MODEL_CARD = """---
library_name: ningyo
tags:
- sparse-autoencoder
- interpretability
- sae
---

# {title}

在 **{base_model}** 的第 **{layer}** 层（0-based block 序号，作用点为该 block
输出处的残差流）上训练的 TopK 稀疏自编码器。

| 项 | 值 |
|---|---|
| 底座模型 | `{base_model}` |
| 挂载层 | `{layer}`（0-based，读取该 block **输出**的残差流） |
| `d_model` | {d_model} |
| `d_sae` | {d_sae} |
| 激活函数 | `{activation}`（`top_k` = {top_k}） |
| 权重文件 | `sae.safetensors` |
| 训练步数 | {steps} |
| 训练 token 数 | {tokens} |
| FVU | {fvu} |
| L0 | {l0} |

## 加载方式

{load_snippet}

{code_repo_line}

## 布局约定

- `W_enc`: `[d_sae, d_model]`，行 = 一个特征方向
- `W_dec`: `[d_sae, d_model]`，行 = 一个特征的解码方向
- `b_enc`: `[d_sae]`
- `b_dec`: `[d_model]`，存放激活的均值（编码前先减去它）

特征激活量按 `act_i = f_i * ||W_dec[i]||` 计算（而非裸 `f_i`），
这样跨特征可比，也与该特征对重建的贡献量一致。

## 许可证

- **本仓库的 SAE 权重**：MIT（同 ningyo 主仓库的 LICENSE）。
- **底座模型 `{base_model}`**：遵循其各自的许可证，请以该模型的模型卡为准。
  本仓库不重新分发底座模型权重，只记录其坐标与挂载层。
"""


def guess_base_model(model_id: str) -> str:
    """把本地路径 / 目录名映射成官方 HF repo id。"""
    if not model_id:
        return ""
    name = os.path.basename(model_id.rstrip("/"))
    if name in KNOWN_BASE_MODELS:
        return KNOWN_BASE_MODELS[name]
    # 已经是 "org/name" 形式就原样保留
    if model_id.count("/") == 1:
        return model_id
    return ""


def guess_code_repo() -> str:
    """从 git remote origin 推断代码仓库的网页地址；失败时返回空串。"""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        url = subprocess.check_output(
            ["git", "config", "--get", "remote.origin.url"],
            cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""
    if not url:
        return ""
    if url.startswith("git@") and ":" in url:
        host, path = url.split(":", 1)
        url = f"https://{host.split('@', 1)[-1]}/{path}"
    if url.endswith(".git"):
        url = url[:-4]
    return url


def _is_local_path(value: str) -> bool:
    return (value.startswith(("./", "../", "/", "~", "output/"))
            or (len(value) > 1 and value[1] == ":"))


def sanitize_config(cfg: dict, base_model: str) -> dict:
    """生成可公开的 config：替换本地底座路径，清理训练语料的本地路径。"""
    out = dict(cfg)
    out["model_id"] = base_model
    out["base_model_repo"] = base_model
    training = out.get("training")
    if isinstance(training, dict):
        training = dict(training)
        corpus = training.get("corpus")
        if isinstance(corpus, str) and _is_local_path(corpus):
            training["corpus"] = "HellaSwag / RACE / ARC (scripts/extract_corpus.py)"
        out["training"] = training
    return out


def build_load_snippet(repo_id: str, repo_subdir: str = "") -> str:
    subdir = repo_subdir.strip("/")
    if not subdir:
        return (
            "```python\n"
            "from huggingface_hub import snapshot_download\n"
            "from ningyo.sae import load_sae\n\n"
            f'root = snapshot_download("{repo_id}")\n'
            "sae = load_sae(root)   # 目录形式：含 config.json + sae.safetensors\n"
            "print(sae.layer, sae.d_model, sae.d_sae)\n"
            "```"
        )
    return (
        "```python\n"
        "from pathlib import Path\n"
        "from huggingface_hub import snapshot_download\n"
        "from ningyo.sae import load_sae\n\n"
        f'root = snapshot_download("{repo_id}", allow_patterns=["{subdir}/*"])\n'
        f'sae = load_sae(str(Path(root) / "{subdir}"))\n'
        "print(sae.layer, sae.d_model, sae.d_sae)\n"
        "```"
    )


def build_model_card(cfg: dict, base_model: str, repo_id: str,
                     code_repo: str = "", repo_subdir: str = "") -> str:
    training = cfg.get("training") or {}
    subdir = repo_subdir.strip("/")
    repo_name = repo_id.split("/")[-1] if repo_id else "SAE"
    title = f"{repo_name}/{subdir}" if subdir else repo_name
    code_repo_line = (f"配套的实验代码在 <{code_repo}>。" if code_repo
                      else "配套的实验代码见 GitHub 仓库。")
    return MODEL_CARD.format(
        title=title,
        base_model=base_model,
        layer=cfg.get("layer"),
        d_model=cfg.get("d_model"),
        d_sae=cfg.get("d_sae"),
        activation=cfg.get("activation"),
        top_k=cfg.get("top_k"),
        steps=training.get("steps", "n/a"),
        tokens=training.get("tokens", "n/a"),
        fvu=training.get("fvu", "n/a"),
        l0=training.get("l0", "n/a"),
        load_snippet=build_load_snippet(
            repo_id or "<你的用户名>/<这个仓库>", subdir),
        code_repo_line=code_repo_line,
    )


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="打包 SAE 以便上传到 HuggingFace")
    p.add_argument("--sae", required=True, help="训练好的 SAE 目录（含 config.json）")
    p.add_argument("--out-dir", required=True, help="打包输出目录")
    p.add_argument("--base-model", default="",
                   help="底座模型的官方 HF repo id（默认从 config.json 推断）")
    p.add_argument("--repo-id", default="", help="要推送到的 HF 仓库 id（配合 --push）")
    p.add_argument("--repo-subdir", default="",
                   help="在 HF 仓库内的子目录（单仓库放多个 SAE 时用，如 sae_qwen3_5_4b）")
    p.add_argument("--code-repo", default=None,
                   help="代码仓库 URL（默认从 git remote origin 推断；传空串可省略链接）")
    p.add_argument("--push", action="store_true", help="推送到 HuggingFace")
    p.add_argument("--private", action="store_true", help="推送时建为私有仓库")
    args = p.parse_args(argv)

    cfg_path = os.path.join(args.sae, "config.json")
    if not os.path.exists(cfg_path):
        print(f"[publish][FAIL] 找不到 {cfg_path}", file=sys.stderr)
        return 2

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    base_model = args.base_model or guess_base_model(cfg.get("model_id", ""))
    if not base_model:
        print("[publish][FAIL] 无法确定底座模型的 HF repo id，"
              "请用 --base-model 显式指定", file=sys.stderr)
        return 2

    os.makedirs(args.out_dir, exist_ok=True)

    # 1) 权重
    for name in ("sae.safetensors", "sae.pt", "sae.bin"):
        src = os.path.join(args.sae, name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(args.out_dir, name))
            print(f"[publish] 复制权重 {name}")
            break
    else:
        print(f"[publish][FAIL] {args.sae} 下没有 SAE 权重文件", file=sys.stderr)
        return 2

    # 2) config.json —— 替换本地底座路径并清理本地语料路径
    out_cfg = sanitize_config(cfg, base_model)
    with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(out_cfg, f, ensure_ascii=False, indent=2)
    print(f"[publish] config.json: model_id -> {base_model}")

    # 3) 模型卡
    repo_id = args.repo_id or (
        f"<你的用户名>/{os.path.basename(os.path.normpath(args.out_dir))}")
    repo_subdir = args.repo_subdir.strip("/")
    code_repo = args.code_repo if args.code_repo is not None else guess_code_repo()
    card = build_model_card(out_cfg, base_model, repo_id, code_repo, repo_subdir)
    with open(os.path.join(args.out_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(card)
    print("[publish] 生成 README.md 模型卡")

    print(f"[publish] 打包完成 -> {args.out_dir}")

    if not args.push:
        repo_id_hint = args.repo_id or "<repo-id>"
        upload_hint = f"hf upload {repo_id_hint} {args.out_dir}"
        if repo_subdir:
            upload_hint += f" {repo_subdir}"
        print("[publish] 提示：加 --push 可直接上传；"
              f"或手动执行 {upload_hint}")
        return 0

    if not args.repo_id:
        print("[publish][FAIL] --push 需要配合 --repo-id", file=sys.stderr)
        return 2

    try:
        from huggingface_hub import HfApi
    except ImportError:
        print("[publish][FAIL] 缺 huggingface_hub，"
              "请用 `uv sync --extra huggingface` 安装", file=sys.stderr)
        return 2

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model",
                    private=args.private, exist_ok=True)
    api.upload_folder(repo_id=args.repo_id, folder_path=args.out_dir,
                      repo_type="model", path_in_repo=repo_subdir)
    print(f"[publish] 已上传 -> https://huggingface.co/{args.repo_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
