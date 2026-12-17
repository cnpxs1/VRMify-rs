# -*- coding: utf-8 -*-
"""PMX 直通预览（convert/pmx_preview.py）对照：Python 基线 vs Rust pmx-preview。

用法：py -3 tools/rust_parity/check_pmx_preview.py [--binary target/debug/vrmify.exe]

对 `.docs/extracted` 下所有 PMX 生成两边的预览 GLB，用 compare_vrm.py 做语义比较
（忽略 PNG 编码差异；accessor 数值、图片像素、JSON 结构一致）。缺少模型时跳过。
"""
from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from oracle_root import find_oracle_root  # noqa: E402

ORACLE = find_oracle_root(ROOT)
sys.path.insert(0, str(ORACLE))

from convert import pmx_preview  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default=str(ROOT / "target" / "debug" /
                                             ("vrmify.exe" if os.name == "nt" else "vrmify")))
    ns = ap.parse_args()
    base = ROOT / ".docs" / "baseline"
    out = ROOT / ".docs" / "rust_out"
    base.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(str(ROOT / ".docs" / "extracted" / "**" / "*.pmx"), recursive=True))
    if not files:
        print("没有找到 .docs/extracted 参考模型，跳过")
        return 0
    ok = 0
    for p in files:
        stem = os.path.splitext(os.path.basename(p))[0]
        py = base / (stem + ".pmxpreview.glb")
        rs = out / (stem + ".pmxpreview.glb")
        if not py.exists():
            pmx_preview.build_glb(p, str(py))
        r = subprocess.run([ns.binary, "pmx-preview", p, "--out", str(rs)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            print("FAIL(run)", stem, r.stderr[:200])
            continue
        c = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "rust_parity" / "compare_vrm.py"),
             str(py), str(rs)], capture_output=True, text=True, timeout=600)
        lines = [x for x in c.stdout.splitlines() if x.startswith("JSON")]
        if c.returncode == 0:
            ok += 1
            print("OK   %s | %s" % (stem, lines[0] if lines else ""))
        else:
            print("DIFF %s | %s" % (stem, lines[0] if lines else c.stderr[:200]))
    print("== %d/%d 一致" % (ok, len(files)))
    return 0 if ok == len(files) else 1


if __name__ == "__main__":
    raise SystemExit(main())
