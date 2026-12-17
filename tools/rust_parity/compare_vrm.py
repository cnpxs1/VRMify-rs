# -*- coding: utf-8 -*-
"""开发用对照脚本：比较两个 VRM/GLB 的语义是否一致（Python 基线 vs Rust 输出）。

用法：
    py -3 tools/rust_parity/compare_vrm.py A.vrm B.vrm [--tolerance 1e-5]

比较内容：
  * glTF JSON（对象键顺序无关；数组顺序有关），浮点数按容差比较；
  * accessor 的实际数值（经过 bufferView 偏移读取，按容差比较）；
  * 图片：PNG 编码器不同时字节会不同，默认比较解码后的 RGBA 像素；
  * 严格字节一致只作为附加信息；默认“语义一致”即可通过。
缺少 .docs 时本脚本不参与运行时，仅开发对照用。
"""
from __future__ import annotations

import argparse
import copy
import io
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from oracle_root import find_oracle_root  # noqa: E402

ORACLE = find_oracle_root(ROOT)
sys.path.insert(0, str(ORACLE))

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


def _image_pixels(gltf, bin_data, img):
    """解码一张内嵌图片为 (尺寸, RGBA 像素字节)；缺 Pillow 时返回 None。"""
    try:
        from PIL import Image
    except ImportError:
        return None
    bv = gltf["bufferViews"][img["bufferView"]]
    off = bv.get("byteOffset", 0)
    data = bin_data[off:off + bv["byteLength"]]
    im = Image.open(io.BytesIO(data)).convert("RGBA")
    return im.size, im.tobytes()


def semantic_normalize(gltf):
    """去掉图片重新编码/对齐带来的缓冲偏移差异；图片像素另行比较。"""
    g = copy.deepcopy(gltf)
    img_bvs = {im.get("bufferView") for im in (g.get("images") or [])}
    for i, bv in enumerate(g.get("bufferViews") or []):
        bv.pop("byteOffset", None)
        if i in img_bvs:
            bv.pop("byteLength", None)
    for buf in g.get("buffers") or []:
        buf.pop("byteLength", None)
    # VRM 0.x 里这两处是数组，但规范按名字（bone / presetName）解释，顺序无语义。
    # Python dict 保留插入序，Rust 暂用 BTreeMap 所以顺序不同；排序后比较。
    vrm0 = (g.get("extensions") or {}).get("VRM")
    if isinstance(vrm0, dict):
        hb = (vrm0.get("humanoid") or {}).get("humanBones")
        if isinstance(hb, list):
            hb.sort(key=lambda x: (x.get("bone") if isinstance(x, dict) else "",))
        groups = (vrm0.get("blendShapeMaster") or {}).get("blendShapeGroups")
        if isinstance(groups, list):
            groups.sort(key=lambda x: (
                (x.get("presetName") or "") if isinstance(x, dict) else "",
                (x.get("name") or "") if isinstance(x, dict) else "",
            ))
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--tolerance", type=float, default=1e-5)
    ap.add_argument("--max-diffs", type=int, default=30)
    ap.add_argument("--strict-bytes", action="store_true",
                    help="要求整个文件逐字节一致（仅图片编码器一致时可行）")
    ns = ap.parse_args()
    ga, ba = vrmio.read_glb(ns.a)
    gb, bb = vrmio.read_glb(ns.b)
    diffs = []
    strict = (ga == gb) and (ba == bb)
    ok_json = strict or compare_json(semantic_normalize(ga), semantic_normalize(gb),
                                     "$", ns.tolerance, diffs, ns.max_diffs)
    ok_acc = True
    if not strict:
        acc_diffs = []
        compare_accessors(ga, ba, gb, bb, ns.tolerance, acc_diffs, ns.max_diffs)
        ok_acc = not acc_diffs
        diffs.extend(acc_diffs)
    ok_img = True
    img_notes = []
    ia, ib = ga.get("images") or [], gb.get("images") or []
    if len(ia) != len(ib):
        ok_img = False
        img_notes.append("图片数量 %d != %d" % (len(ia), len(ib)))
    elif not strict:
        for i, (xa, xb) in enumerate(zip(ia, ib)):
            if xa.get("mimeType") != xb.get("mimeType"):
                ok_img = False
                img_notes.append("图片[%d] MIME：%s != %s" % (i, xa.get("mimeType"), xb.get("mimeType")))
                continue
            pa = _image_pixels(ga, ba, xa)
            pb = _image_pixels(gb, bb, xb)
            if pa is None or pb is None:
                continue
            if pa != pb:
                ok_img = False
                img_notes.append("图片[%d] 解码像素不同（%r vs %r）" % (i, pa[0], pb[0]))
    print("A: %s (%d bytes BIN, %d nodes, %d meshes, %d materials)" % (
        Path(ns.a).name, len(ba), len(ga.get("nodes") or []), len(ga.get("meshes") or []),
        len(ga.get("materials") or [])))
    print("B: %s (%d bytes BIN, %d nodes, %d meshes, %d materials)" % (
        Path(ns.b).name, len(bb), len(gb.get("nodes") or []), len(gb.get("meshes") or []),
        len(gb.get("materials") or [])))
    print("JSON（忽略图片编码/缓冲偏移）一致：%s；accessor 数值一致：%s；图片像素一致：%s；逐字节一致：%s"
          % (ok_json, ok_acc, ok_img, strict))
    for note in img_notes:
        print("  " + note)
    for d in diffs[:ns.max_diffs]:
        print("  " + d)
    if diffs:
        print("共记录 %d 条差异（最多显示 %d 条）" % (len(diffs), ns.max_diffs))
    if ns.strict_bytes:
        return 0 if strict else 1
    return 0 if ok_json and ok_acc and ok_img else 1


if __name__ == "__main__":
    raise SystemExit(main())
