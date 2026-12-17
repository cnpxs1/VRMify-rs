# -*- coding: utf-8 -*-
"""定位原版 Python oracle 工作区。

优先读环境变量 VRMIFY_ORACLE；否则依次找仓库同级的 VRMify-oracle、
仓库内的 oracle/、以及 dev 工作区自身（兼容尚未拆分 oracle 时）。
找到后把 oracle 根目录插进 sys.path，对照脚本即可照常 import formats / convert。
"""
from __future__ import annotations

import os
from pathlib import Path


def find_oracle_root(dev_root: Path) -> Path:
    """返回可用的 oracle 根目录；找不到时给出中文错误。"""
    candidates: list[Path] = []
    env = os.environ.get("VRMIFY_ORACLE")
    if env:
        candidates.append(Path(env))
    candidates.extend([dev_root.parent / "VRMify-oracle", dev_root / "oracle", dev_root])
    for candidate in candidates:
        try:
            root = candidate.resolve()
        except OSError:
            continue
        if (root / "formats" / "pmxio.py").is_file() and (root / "convert" / "vrmconv").is_dir():
            return root
    raise SystemExit(
        "找不到 Python oracle：请设置 VRMIFY_ORACLE 指向原版工作区，例如 D:\\Code\\VRMify-oracle"
    )
