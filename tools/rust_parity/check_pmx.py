# -*- coding: utf-8 -*-
"""仅供开发使用的对照脚本：Python pmxio.read_pmx 对 Rust vrmify-formats。

在仓库根目录运行：
    py -3 tools/rust_parity/check_pmx.py [--binary target/debug/vrmify.exe] [PMX ...]

不传 PMX 路径时扫描 `.docs/extracted` 下所有 *.pmx，逐字段比较解析结果。
`.docs/` 下是有授权的第三方模型，已被 git 忽略；本脚本不参与运行时。
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from oracle_root import find_oracle_root  # noqa: E402

ORACLE = find_oracle_root(ROOT)
sys.path.insert(0, str(ORACLE))

from formats import pmxio  # noqa: E402


def _vec(v):
    return [float(x) for x in v]


def _norm_morph_offset(kind, off):
    if kind == 1:
        return {"Vertex": {"index": int(off[0]), "value": _vec(off[1])}}
    if kind in (3, 4, 5, 6, 7):
        return {"Uv": {"index": int(off[0]), "value": _vec(off[1])}}
    if kind == 0:
        return {"Group": {"index": int(off[0]), "value": float(off[1])}}
    if kind == 2:
        return {
            "Bone": {
                "index": int(off[0]),
                "translation": _vec(off[1]),
                "rotation": _vec(off[2]),
            }
        }
    if kind == 8:
        return {
            "Material": {
                "index": int(off[0]),
                "op": int(off[1]),
                "values": [float(x) for x in off[2]],
            }
        }
    if kind == 9:
        return {"Flip": {"index": int(off[0]), "value": float(off[1])}}
    if kind == 10:
        return {
            "Impulse": {
                "index": int(off[0]),
                "local": int(off[1]),
                "velocity": _vec(off[2]),
                "torque": _vec(off[3]),
            }
        }
    raise AssertionError("unknown morph kind %r" % kind)


def normalize_model(m):
    """Python 模型 dict → Rust Model (#[derive(Serialize)]) 产生的 JSON 形状。"""
    d = {k: m.get(k) for k in (
        "version", "enc", "add_uv", "name", "name_en", "comment", "comment_en",
        "textures", "materials", "frames", "rigid_bodies", "joints",
        "soft_bodies", "trailing",
    )}
    d["sizes"] = [int(x) for x in m["sizes"]]
    d["consumed"] = int(m["consumed"])
    d["filesize"] = int(m["filesize"])
    d["faces"] = [int(x) for x in m["faces"]]
    d["vertices"] = [
        {
            "pos": _vec(v["pos"]), "normal": _vec(v["normal"]), "uv": _vec(v["uv"]),
            "add_uv": [_vec(a) for a in v["add_uv"]],
            "wtype": int(v["wtype"]), "wbones": [int(x) for x in v["wbones"]],
            "wweights": [float(x) for x in v["wweights"]],
            "sdef": None if v["sdef"] is None else [_vec(x) for x in v["sdef"]],
            "edge": float(v["edge"]),
        }
        for v in m["vertices"]
    ]
    d["bones"] = []
    for b in m["bones"]:
        nb = {k: b[k] for k in (
            "name", "name_en", "parent", "layer", "flag", "tail_kind",
            "inherit_rot", "inherit_mov", "external",
        )}
        nb["pos"] = _vec(b["pos"])
        tail = b["tail"]
        nb["tail"] = {"Bone": int(tail)} if b["tail_kind"] else {"Offset": _vec(tail)}
        if b["inherit_rot"] is not None:
            nb["inherit_rot"] = [int(b["inherit_rot"][0]), float(b["inherit_rot"][1])]
        if b["inherit_mov"] is not None:
            nb["inherit_mov"] = [int(b["inherit_mov"][0]), float(b["inherit_mov"][1])]
        nb["fixed_axis"] = None if b["fixed_axis"] is None else _vec(b["fixed_axis"])
        nb["local_axis"] = None if b["local_axis"] is None else [_vec(b["local_axis"][0]), _vec(b["local_axis"][1])]
        ik = b["ik"]
        if ik is None:
            nb["ik"] = None
        else:
            nb["ik"] = {
                "target": int(ik["target"]), "iterations": int(ik["iterations"]),
                "limit_angle": float(ik["limit_angle"]),
                "links": [
                    {"bone": int(l["bone"]),
                     "min": None if l["min"] is None else _vec(l["min"]),
                     "max": None if l["max"] is None else _vec(l["max"])}
                    for l in ik["links"]
                ],
            }
        d["bones"].append(nb)
    d["morphs"] = [
        {
            "name": mo["name"], "name_en": mo["name_en"], "panel": int(mo["panel"]),
            "kind": int(mo["kind"]),
            "offsets": [_norm_morph_offset(mo["kind"], o) for o in mo["offsets"]],
        }
        for mo in m["morphs"]
    ]
    d["materials"] = [
        {
            "name": mm["name"], "name_en": mm["name_en"],
            "diffuse": _vec(mm["diffuse"]), "specular": _vec(mm["specular"]),
            "shininess": float(mm["shininess"]), "ambient": _vec(mm["ambient"]),
            "flag": int(mm["flag"]), "edge_color": _vec(mm["edge_color"]),
            "edge_size": float(mm["edge_size"]), "tex": int(mm["tex"]),
            "sph": int(mm["sph"]), "sph_mode": int(mm["sph_mode"]),
            "toon_flag": int(mm["toon_flag"]), "toon": int(mm["toon"]),
            "memo": mm["memo"], "faces": int(mm["faces"]),
        }
        for mm in m["materials"]
    ]
    d["frames"] = [
        {"name": f["name"], "name_en": f["name_en"], "special": int(f["special"]),
         "items": [[int(t), int(i)] for t, i in f["items"]]}
        for f in m["frames"]
    ]
    d["rigid_bodies"] = [
        {
            "name": rb["name"], "name_en": rb["name_en"], "bone": int(rb["bone"]),
            "group": int(rb["group"]), "mask": int(rb["mask"]), "shape": int(rb["shape"]),
            "size": _vec(rb["size"]), "pos": _vec(rb["pos"]), "rot": _vec(rb["rot"]),
            "mass": float(rb["mass"]), "move_damp": float(rb["move_damp"]),
            "rot_damp": float(rb["rot_damp"]), "repulsion": float(rb["repulsion"]),
            "friction": float(rb["friction"]), "mode": int(rb["mode"]),
        }
        for rb in m["rigid_bodies"]
    ]
    d["joints"] = [
        {
            "name": j["name"], "name_en": j["name_en"], "type": int(j["type"]),
            "rb_a": int(j["rb_a"]), "rb_b": int(j["rb_b"]),
            "pos": _vec(j["pos"]), "rot": _vec(j["rot"]),
            "move_min": _vec(j["move_min"]), "move_max": _vec(j["move_max"]),
            "rot_min": _vec(j["rot_min"]), "rot_max": _vec(j["rot_max"]),
            "spring_move": _vec(j["spring_move"]), "spring_rot": _vec(j["spring_rot"]),
        }
        for j in m["joints"]
    ]
    tr = m.get("trailing")
    d["trailing"] = None if tr is None else [int(tr[0]), tr[1]]
    return d


def compare(a, b, path="$"):
    """比较两个 JSON 值；浮点数按 f32（文件精度）比较。"""
    if isinstance(a, bool) or isinstance(b, bool):
        if a != b:
            return "%s: %r != %r" % (path, a, b)
        return None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, int) and isinstance(b, int):
            if a != b:
                return "%s: %r != %r" % (path, a, b)
            return None
        fa = struct.pack("<f", float(a))
        fb = struct.pack("<f", float(b))
        if fa != fb:
            return "%s: %r != %r" % (path, a, b)
        return None
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return "%s: keys differ: %s vs %s" % (path, sorted(set(a) - set(b)), sorted(set(b) - set(a)))
        for k in a:
            err = compare(a[k], b[k], "%s.%s" % (path, k))
            if err:
                return err
        return None
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return "%s: length %d != %d" % (path, len(a), len(b))
        for i, (x, y) in enumerate(zip(a, b)):
            err = compare(x, y, "%s[%d]" % (path, i))
            if err:
                return err
        return None
    if a != b:
        return "%s: %r != %r" % (path, a, b)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", default=str(ROOT / "target" / "debug" / ("vrmify.exe" if os.name == "nt" else "vrmify")))
    ap.add_argument("--no-write", action="store_true", help="只比较读取结果，跳过写出字节对照")
    ap.add_argument("pmx", nargs="*")
    ns = ap.parse_args()
    files = [Path(p) for p in ns.pmx]
    if not files:
        files = sorted((ROOT / ".docs" / "extracted").rglob("*.pmx"))
    if not files:
        print("no PMX files found under .docs/extracted")
        return 2
    outdir = ROOT / ".docs" / "parity"
    outdir.mkdir(parents=True, exist_ok=True)
    failed = 0
    for p in files:
        out = outdir / (p.stem + ".rust.json")
        proc = subprocess.run([ns.binary, "dump", str(p), "-o", str(out)], capture_output=True, text=True)
        if proc.returncode != 0:
            print("FAIL(rust) %s: %s" % (p.name, proc.stderr.strip()))
            failed += 1
            continue
        py = normalize_model(pmxio.read_pmx(str(p)))
        with open(out, "r", encoding="utf-8") as f:
            rs = json.load(f)
        # serde_json 写出的数字按字面解析为 int 或 float；
        # compare() 只在两边都是 int 时才按整数精确比较。
        err = compare(py, rs)
        if err:
            print("FAIL %s: %s" % (p.name, err))
            failed += 1
        else:
            if ns.no_write:
                print("OK   %s (%d vertices)" % (p.name, len(py["vertices"])))
                continue
            # 写出对照：Rust read→write 的字节，应与 Python 对同一文件 read→write 的字节完全一致。
            rust_pmx = outdir / (p.stem + ".rust.pmx")
            proc = subprocess.run([ns.binary, "rewrite", str(p), "-o", str(rust_pmx)], capture_output=True, text=True)
            if proc.returncode != 0:
                print("FAIL(rust write) %s: %s" % (p.name, proc.stderr.strip()))
                failed += 1
                continue
            py_pmx = outdir / (p.stem + ".py.pmx")
            pmxio.write_pmx(pmxio.read_pmx(str(rust_pmx)), str(py_pmx))
            if rust_pmx.read_bytes() != py_pmx.read_bytes():
                print("FAIL(write bytes differ) %s" % p.name)
                failed += 1
                continue
            print("OK   %s (%d vertices, 写出字节一致)" % (p.name, len(py["vertices"])))
    print("== %d/%d ok" % (len(files) - failed, len(files)))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
