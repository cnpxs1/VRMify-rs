# -*- coding: utf-8 -*-
"""开发用对照脚本：比较两个 VRM/GLB 的语义是否一致（Python 基线 vs Rust 输出）。

用法：
    py -3 tools/rust_parity/compare_vrm.py A.vrm B.vrm [--tolerance 1e-5]

比较内容：
  * glTF JSON（对象键顺序无关；数组顺序有关），浮点数按容差比较；
  * BIN 负载：先比长度与字节；字节不同时逐个 accessor 读出数值定位差异；
  * 最后按常见结构输出差异数量与第一处差异路径。
缺少 .docs 时本脚本不参与运行时，仅开发对照用。
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from formats import vrmio  # noqa: E402


def _close(a, b, tol):
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def compare_json(a, b, path, tol, out, limit=30):
    """递归比较；把差异写入 out[(path)]。返回是否一致。"""
    if isinstance(a, bool) or isinstance(b, bool):
        if a != b:
            out.append("%s: %r != %r" % (path, a, b))
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, int) and isinstance(b, int):
            ok = a == b
        else:
            ok = _close(float(a), float(b), tol)
        if not ok and len(out) < limit:
            out.append("%s: %r != %r" % (path, a, b))
        return ok
    if type(a) is not type(b):
        out.append("%s: 类型不同 %s != %s" % (path, type(a).__name__, type(b).__name__))
        return False
    if isinstance(a, dict):
        ka, kb = set(a), set(b)
        if ka != kb:
            if len(out) < limit:
                out.append("%s: 键不同，仅 A 有 %s，仅 B 有 %s" % (path, sorted(ka - kb), sorted(kb - ka)))
            return False
        ok = True
        for k in a:
            ok = compare_json(a[k], b[k], "%s.%s" % (path, k), tol, out, limit) and ok
        return ok
    if isinstance(a, list):
        if len(a) != len(b):
            if len(out) < limit:
                out.append("%s: 长度 %d != %d" % (path, len(a), len(b)))
            return False
        ok = True
        for i, (x, y) in enumerate(zip(a, b)):
            ok = compare_json(x, y, "%s[%d]" % (path, i), tol, out, limit) and ok
        return ok
    if a != b and len(out) < limit:
        out.append("%s: %r != %r" % (path, a, b))
    return a == b


def compare_accessors(ga, ba, gb, bb, tol, out, limit=20):
    """JSON 元数据相同时，逐个访问器比较实际数值（定位 BIN 差异）。"""
    accs = ga.get("accessors") or []
    if len(accs) != len(gb.get("accessors") or []):
        return
    bad = 0
    for i, (aa, ab) in enumerate(zip(accs, gb["accessors"])):
        if aa.get("componentType") != ab.get("componentType") or aa.get("count") != ab.get("count"):
            continue
        try:
            va = vrmio.read_accessor(ga, ba, i)
            vb = vrmio.read_accessor(gb, bb, i)
        except Exception as e:  # noqa: BLE001
            if len(out) < limit:
                out.append("accessor[%d] 读取失败：%s" % (i, e))
            return
        if len(va) != len(vb):
            bad += 1
            if len(out) < limit:
                out.append("accessor[%d] 长度 %d != %d" % (i, len(va), len(vb)))
            continue
        n = len(va)
        for k in range(n):
            if not _close(float(va[k]), float(vb[k]), tol):
                bad += 1
                if len(out) < limit:
                    out.append("accessor[%d] 第 %d 个分量：%r != %r（count=%s type=%s）"
                               % (i, k, va[k], vb[k], aa.get("count"), aa.get("type")))
                break
    if bad:
        out.append("共 %d 个 accessor 数值不同" % bad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--tolerance", type=float, default=1e-5)
    ap.add_argument("--max-diffs", type=int, default=30)
    ns = ap.parse_args()
    ga, ba = vrmio.read_glb(ns.a)
    gb, bb = vrmio.read_glb(ns.b)
    diffs = []
    ok_json = compare_json(ga, gb, "$", ns.tolerance, diffs, ns.max_diffs)
    same_bin = ba == bb
    if not ok_json or not same_bin:
        compare_accessors(ga, ba, gb, bb, ns.tolerance, diffs, ns.max_diffs)
    print("A: %s (%d bytes BIN, %d nodes, %d meshes, %d materials)" % (
        Path(ns.a).name, len(ba), len(ga.get("nodes") or []), len(ga.get("meshes") or []),
        len(ga.get("materials") or [])))
    print("B: %s (%d bytes BIN, %d nodes, %d meshes, %d materials)" % (
        Path(ns.b).name, len(bb), len(gb.get("nodes") or []), len(gb.get("meshes") or []),
        len(gb.get("materials") or [])))
    print("JSON 一致：%s；BIN 字节一致：%s" % (ok_json, same_bin))
    for d in diffs[:ns.max_diffs]:
        print("  " + d)
    if diffs:
        print("共记录 %d 条差异（最多显示 %d 条）" % (len(diffs), ns.max_diffs))
    return 0 if ok_json and same_bin else 1


if __name__ == "__main__":
    raise SystemExit(main())
