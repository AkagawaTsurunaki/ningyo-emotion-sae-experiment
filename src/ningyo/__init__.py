def main(argv=None) -> int:
    """项目 CLI 入口（pyproject 的 ``ningyo`` 脚本指向这里）。"""
    from .emotion_lab import main as _main

    return _main(argv)
