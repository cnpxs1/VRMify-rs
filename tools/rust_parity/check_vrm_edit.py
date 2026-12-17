# -*- coding: utf-8 -*-
"""Tune（convert/vrm_edit.py）对照脚本：Python 版 vs Rust 版 describe / apply。

用法：py -3 tools/rust_parity/check_vrm_edit.py [--binary target/debug/vrmify.exe]

对 `.docs/baseline` 下所有 *.vrm 基准：
  1. describe 输出必须完全相同；
  2. 同一份 edits（标题、表情指定、强度、视线、物理全局/链覆盖、缩略图）分别由
     Python / Rust apply 到副本，再用 compare_vrm.py 做语义比较；
  3. 再套一次同样的 edits（幂等），并验证空 edits 能还原回基准。
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from oracle_root import find_oracle_root  # noqa: E402

ORACLE = find_oracle_root(ROOT)
sys.path.insert(0, str(ORACLE))

from convert import vrm_edit  # noqa: E402


def make_edits(info, model_key, thumb_path):
    presets = info.get("presets") or []
    assign = info.get("assign") or {}
    exprs = info.get("expressions") or []
    edits = {"title": "Tune 对照标题"}
    em = {}
    if assign:
        k = next(iter(assign))
        em[k] = ""
        if len(assign) > 1 and exprs:
            k2 = list(assign)[1]
            em[k2] = exprs[0]["id"]
    edits["expressions"] = em
    if presets:
        edits["intensity"] = {presets[0]: 0.5, presets[1]: 1.2}
    if info.get("look") is not None:
        edits["lookAt"] = {"h": 15.0, "down": 8.0, "up": 7.0}
    springs = info.get("springs") or []
    if springs:
        chains = {springs[0]["key"]: {"stiffness": 1.2, "gravity": -0.03}}
        if len(springs) > 1:
            chains[springs[1]["key"]] = {"off": True}
        edits["spring"] = {"stiffness": 0.9, "drag": 1.1, "gravity": 0.05,
                           "chains": chains}
    edits["thumbnails"] = {model_key: {"path": str(thumb_path)}}
    return edits


def run_compare(a, b):
    r = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "rust_parity" / "compare_vrm.py"), str(a), str(b)],
        capture_output=True, text=True, timeout=600)
    lines = [x for x in r.stdout.splitlines() if x.strip()]
    return r.returncode == 0, (lines[2] if len(lines) > 2 else r.stderr[:200]), lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default=str(ROOT / "target" / "debug" /
                                             ("vrmify.exe" if os.name == "nt" else "vrmify")))
    ap.add_argument("only", nargs="*")
    ns = ap.parse_args()
    from PIL import Image
    work = ROOT / ".docs" / "tune_parity"
    if work.exists():
        shutil.rmtree(work)
    (work / "py").mkdir(parents=True)
    (work / "rs").mkdir(parents=True)
    thumb = work / "thumb.png"
    Image.new("RGBA", (16, 16), (250, 70, 90, 255)).save(thumb)
    files = sorted((ROOT / ".docs" / "baseline").glob("*.vrm"))
    files = [p for p in files if p.name.endswith((".vrm0.vrm", ".vrm1.vrm"))]
    if ns.only:
        files = [p for p in files if any(x in p.name for x in ns.only)]
    if not files:
        print("没有找到 .docs/baseline 基准，跳过")
        return 0
    failed = 0
    for p in files:
        name = p.name
        info = vrm_edit.describe(str(p))
        r = subprocess.run([ns.binary, "describe", str(p)], capture_output=True, text=True)
        if r.returncode != 0:
            print("FAIL(run describe)", name, r.stderr[:200]); failed += 1; continue
        rs = json.loads(r.stdout)
        if info != rs:
            print("FAIL(describe)", name); failed += 1; continue
        f_suffix = p.suffixes[-2] + ".vrm"  # 例如 .vrm1.vrm
        key = p.name[:-len(f_suffix)]
        edits = make_edits(info, p.stem, thumb)
        ep = work / (name + ".edits.json")
        ep.write_text(json.dumps(edits, ensure_ascii=False), encoding="utf-8")
        pyf = work / "py" / name
        rsf = work / "rs" / name
        shutil.copyfile(p, pyf)
        shutil.copyfile(p, rsf)
        try:
            vrm_edit.apply(str(pyf), copy.deepcopy(edits))
        except Exception as e:  # noqa: BLE001
            print("FAIL(python apply)", name, e); failed += 1; continue
        rr = subprocess.run([ns.binary, "apply", str(rsf), str(ep)], capture_output=True, text=True)
        if rr.returncode != 0:
            print("FAIL(rust apply)", name, rr.stderr[:300]); failed += 1; continue
        ok, summary, lines = run_compare(pyf, rsf)
        if not ok:
            print("FAIL(apply result differs)", name, summary)
            for x in lines[2:8]:
                print("   ", x)
            failed += 1; continue
        # 第二次套用同一 edits：两边结果应继续一致（且 Python 的基准值不会丢失）
        vrm_edit.apply(str(pyf), copy.deepcopy(edits))
        rr = subprocess.run([ns.binary, "apply", str(rsf), str(ep)], capture_output=True, text=True)
        if rr.returncode != 0:
            print("FAIL(rust apply #2)", name, rr.stderr[:300]); failed += 1; continue
        ok, summary, lines = run_compare(pyf, rsf)
        if not ok:
            print("FAIL(apply twice differs)", name, summary); failed += 1; continue
        # 空 edits：两边都还原回基准（不留 extras 痕迹）。
        ep.write_text("{}", encoding="utf-8")
        vrm_edit.apply(str(pyf), {})
        rr = subprocess.run([ns.binary, "apply", str(rsf), str(ep)], capture_output=True, text=True)
        if rr.returncode != 0:
            print("FAIL(rust apply empty)", name, rr.stderr[:300]); failed += 1; continue
        ok, summary2, lines = run_compare(pyf, rsf)
        ok_base, summary_base, _ = run_compare(p, rsf)
        if not ok or not ok_base:
            print("FAIL(empty restore differs)", name, summary2, summary_base); failed += 1; continue
        print("OK  ", name, "| describe 一致 |", summary)
    print("== %d/%d 通过" % (len(files) - failed, len(files)))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
