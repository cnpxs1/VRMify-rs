# -*- coding: utf-8 -*-
"""仅供开发使用的对照脚本：Python autophys / checks 对 Rust vrmify-core。

在仓库根目录运行：
    py -3 tools/rust_parity/check_autophys_checks.py

会扫描 `.docs/extracted/**/*.pmx`（第三方模型已被 git 忽略；目录不存在时跳过）：
  * 比较 `autophys.needed(model)` 的结果；
  * 按 `pmx2vrm.convert` 的流程算出 `checks.report` 的全部输入，导出给 Rust 示例，
    再比较 `follow` / `odd_bones` 的逐项结果以及 `report` 的告警日志（文案与计数）。

`autophys.synthesize` 的小型无刚体模型对照在 Rust 单元测试与
`crates/vrmify-core/tests/autophys_checks.rs` 中覆盖；本脚本的真实 PMX 中没有摆动骨的正向例子
（弓 / 镰 的 synthesize 返回 (0, 0)），所以只核对其 needed 与 report 输入。
"""
from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from oracle_root import find_oracle_root  # noqa: E402

ORACLE = find_oracle_root(ROOT)
sys.path.insert(0, str(ORACLE))

from convert import rules as rules_mod  # noqa: E402
from convert.vrmconv import autophys, checks, mesh, skeleton  # noqa: E402
from formats import pmxio  # noqa: E402


def _rust(args: list[str]) -> str:
    """运行 Rust 对照示例并返回标准输出（失败时带出 stderr）。"""
    cmd = [
        "cargo",
        "run",
        "-q",
        "-p",
        "vrmify-core",
        "--example",
        "autophys_checks_probe",
        "--",
        *args,
    ]
    proc = subprocess.run(
        cmd,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "Rust 对照示例运行失败（退出码 %d）：\n%s" % (proc.returncode, proc.stderr[-4000:])
        )
    return proc.stdout


def _noop(_msg, _tag=None):
    """静默日志回调（与 pmx2vrm 的 log 参数同接口）。"""
    return None


def _scale(model) -> float:
    """按 pmx2vrm 的 auto 缩放规则计算 PMX → 米的比例。"""
    verts = model["vertices"]
    faces = model["faces"]
    nvert = len(verts)
    used = {i for i in faces if 0 <= i < nvert}
    if getattr(verts, "is_compact", False):
        if nvert and (not used or len(used) == nvert):
            ys = verts.pnu[1::8]
            height = max(ys) - min(ys)
        elif used:
            pnu = verts.pnu
            ymin = float("inf")
            ymax = -float("inf")
            for i in used:
                y = pnu[i * 8 + 1]
                if y < ymin:
                    ymin = y
                if y > ymax:
                    ymax = y
            height = ymax - ymin
        else:
            height = 0.0
    else:
        if used and len(used) < nvert:
            ys = [verts[i]["pos"][1] for i in used]
        else:
            ys = [v["pos"][1] for v in verts]
        height = (max(ys) - min(ys)) if ys else 0.0
    return (1.6 / height) if height > 1e-6 else 0.08


def _vecs(seq):
    """把 Vec3View / 位置列表物化成 JSON 友好的 [[x, y, z], ...]。"""
    return [[float(p[0]), float(p[1]), float(p[2])] for p in seq]


def _weights(wtable):
    """把权重表物化成 [[[骨索引, 权重], ...], ...]。"""
    return [[[int(b), float(w)] for b, w in wl] for wl in wtable]


def _odd_json(rows):
    """把 Python checks.odd_bones 的四元组转成与 Rust 输出相同的结构。"""
    out = []
    for slot, bone_idx, why, value in rows:
        if why == "seg":
            value = [str(value[0]), float(value[1])]
        else:
            value = float(value)
        out.append(
            {
                "slot": str(slot),
                "bone": int(bone_idx),
                "reason": str(why),
                "value": value,
            }
        )
    return out


def python_case(path: Path):
    """按 pmx2vrm 流程算出 checks.report 的输入，并返回 Python 侧期望输出。"""
    model = pmxio.read_pmx(str(path), compact=True)
    rs = rules_mod.resolve(None, model=model, path=str(path), log=_noop)
    skeleton.fix_facing(model, _noop, rules=rs)
    verts = model["vertices"]
    bones = model["bones"]
    scale = _scale(model)
    is1 = True

    raw_weights = mesh.vertex_weights(verts, len(bones), {})
    weighted = {b for wl in raw_weights for b, w in wl if w > 0.0}
    bs = skeleton.prepare_bones(bones, is1, _noop, weighted=weighted, rules=rs)
    skeleton.attach_full_knee_grants(
        bones, bs, weighted, model.get("rigid_bodies"), _noop
    )
    vweights = mesh.vertex_weights(verts, len(bones), bs.alias, base=raw_weights)
    vweights = skeleton.remap_waist_weights(bones, bs, vweights, _noop)
    vweights = mesh.repair_face_weights(model, bs, vweights, _noop)
    glob, bpos, vpos, vnrm, vmat = skeleton.apply_tpose(
        verts, bones, bs, vweights, True, _noop
    )

    need = autophys.needed(model)
    syn = None
    if need:
        syn = autophys.synthesize(
            model, bs.parents, bs.alias, bs.human_b, _noop, rules=rs
        )
    vweights = skeleton.split_partial(
        bones, bs, vweights, model.get("rigid_bodies"), _noop
    )

    py_follow = checks.follow(bones, bs, raw_weights, vweights)
    height = checks._vpos_height(vpos)
    py_odd = checks.odd_bones(bs, bpos, vpos, _height=height)
    py_logs: list[list] = []

    def capture(msg, tag=None):
        py_logs.append([msg, tag])

    checks.report(bones, bs, raw_weights, vweights, bpos, vpos, scale, capture)

    dump = {
        "name": path.name,
        "bones": [
            {
                "name": b["name"],
                "parent": int(b["parent"]),
                "inherit_rot": (
                    [int(b["inherit_rot"][0]), float(b["inherit_rot"][1])]
                    if b.get("inherit_rot")
                    else None
                ),
            }
            for b in bones
        ],
        "bs": {
            "parents": [int(p) for p in bs.parents],
            "alias": [[int(k), int(v)] for k, v in bs.alias.items()],
            "human_b": [[str(k), int(v)] for k, v in bs.human_b.items()],
        },
        "raw_weights": _weights(raw_weights),
        "vweights": _weights(vweights),
        "bpos": _vecs(bpos),
        "vpos": _vecs(vpos),
        "scale": float(scale),
    }
    expected = {
        "name": path.name,
        "follow": [
            [int(c), int(b), str(h), float(w), float(g)]
            for c, b, h, w, g in py_follow
        ],
        "odd": _odd_json(py_odd),
        "logs": py_logs,
    }
    del model, verts, raw_weights, vweights, glob, vnrm, vmat, bpos, vpos
    return dump, expected, need, syn


def _num_close(a: float, b: float, tol: float = 1e-9) -> bool:
    if a == b:
        return True
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def compare_report(expected: dict, actual: dict) -> list[str]:
    """返回人类可读的差异列表（为空表示一致）。"""
    diffs: list[str] = []
    ef, af = expected["follow"], actual["follow"]
    if len(ef) != len(af):
        diffs.append("follow 条数不同：python=%d rust=%d" % (len(ef), len(af)))
    for i, (e, a) in enumerate(zip(ef, af)):
        if e[0] != a["count"] or e[1] != a["bone"] or e[2] != a["slot"]:
            diffs.append("follow[%d] 键不同：python=%r rust=%r" % (i, e, a))
        elif not (_num_close(e[3], a["want"]) and _num_close(e[4], a["got"])):
            diffs.append("follow[%d] 比例不同：python=%r rust=%r" % (i, e, a))
    eo, ao = expected["odd"], actual["odd"]
    if len(eo) != len(ao):
        diffs.append("odd_bones 条数不同：python=%d rust=%d" % (len(eo), len(ao)))
    for i, (e, a) in enumerate(zip(eo, ao)):
        same_value = False
        if isinstance(e["value"], list) and isinstance(a["value"], list):
            same_value = (
                len(e["value"]) == len(a["value"]) == 2
                and e["value"][0] == a["value"][0]
                and _num_close(e["value"][1], a["value"][1])
            )
        elif not isinstance(e["value"], list) and not isinstance(a["value"], list):
            same_value = _num_close(e["value"], a["value"])
        if (
            e["slot"] != a["slot"]
            or e["bone"] != a["bone"]
            or e["reason"] != a["reason"]
            or not same_value
        ):
            diffs.append("odd_bones[%d] 不同：python=%r rust=%r" % (i, e, a))
    if expected["logs"] != actual["logs"]:
        diffs.append(
            "report 日志不同：\npython=%s\nrust=%s"
            % (
                json.dumps(expected["logs"], ensure_ascii=False, indent=2),
                json.dumps(actual["logs"], ensure_ascii=False, indent=2),
            )
        )
    return diffs


def _f32(x: float) -> float:
    """把数值舍入为 f32 再提升回 Python float，模拟 PMX 里存的是 f32。"""
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def synthetic_synth_case():
    """构造一个无刚体的小模型，返回 synthesize 的转储与 Python 期望结果。"""
    name = "合成无刚体小模型"
    bone_defs = [
        ("下半身", -1, (0.0, 0.9, 0.0)),
        ("上半身", 0, (0.0, 1.0, 0.0)),
        ("上半身2", 1, (0.0, 1.1, 0.0)),
        ("頭", 2, (0.0, 1.2, 0.0)),
        ("左腕", 2, (0.1, 1.3, 0.0)),
        ("左ひじ", 4, (0.3, 1.3, 0.0)),
        ("左手首", 5, (0.5, 1.3, 0.0)),
        ("左足", 0, (0.1, 0.9, 0.0)),
        ("左ひざ", 7, (0.1, 0.5, 0.0)),
        ("左足首", 8, (0.1, 0.1, 0.0)),
        ("hair_1", 3, (0.0, 1.3, 0.0)),
        ("hair_2", 10, (0.0, 0.8, 0.0)),
        ("skirt_1", 0, (0.0, 0.85, 0.0)),
    ]
    bones = []
    for nm, parent, pos in bone_defs:
        bones.append(
            {
                "name": nm,
                "name_en": nm,
                "pos": tuple(_f32(c) for c in pos),
                "parent": parent,
                "tail_kind": 0,
                "tail": (0.0, 0.0, 0.0),
            }
        )
    vertices = [
        {
            "pos": tuple(_f32(c) for c in (0.3, 1.0, 0.0)),
            "wtype": 0,
            "wbones": [11],
            "wweights": [],
        },
        {
            "pos": tuple(_f32(c) for c in (0.0, 0.8, 0.0)),
            "wtype": 0,
            "wbones": [11],
            "wweights": [],
        },
        {
            "pos": (0.0, 0.0, 0.0),
            "wtype": 0,
            "wbones": [10],
            "wweights": [],
        },
    ]
    human_b = {
        "hips": 0,
        "spine": 1,
        "upperChest": 2,
        "head": 3,
        "leftUpperArm": 4,
        "leftLowerArm": 5,
        "leftHand": 6,
        "leftUpperLeg": 7,
        "leftLowerLeg": 8,
        "leftFoot": 9,
    }
    parents = [b["parent"] for b in bones]
    alias = {}
    model = {"bones": bones, "vertices": vertices, "rigid_bodies": []}
    logs = []

    def capture(msg, tag=None):
        logs.append([msg, tag])

    result = autophys.synthesize(model, parents, alias, human_b, capture, rules=None)
    expected = {
        "name": name,
        "count": [int(result[0]), int(result[1])],
        "rigid_bodies": [
            {
                "name": str(rb["name"]),
                "name_en": str(rb["name_en"]),
                "bone": int(rb["bone"]),
                "group": int(rb["group"]),
                "mask": int(rb["mask"]),
                "shape": int(rb["shape"]),
                "size": [float(x) for x in rb["size"]],
                "pos": [float(x) for x in rb["pos"]],
                "rot": [float(x) for x in rb["rot"]],
                "mass": float(rb["mass"]),
                "move_damp": float(rb["move_damp"]),
                "rot_damp": float(rb["rot_damp"]),
                "repulsion": float(rb["repulsion"]),
                "friction": float(rb["friction"]),
                "mode": int(rb["mode"]),
            }
            for rb in model["rigid_bodies"]
        ],
        "tails": [
            {
                "tail_kind": int(b["tail_kind"]),
                "tail": [float(x) for x in b["tail"]],
            }
            for b in bones
        ],
        "logs": logs,
    }
    dump = {
        "name": name,
        "bones": [
            {
                "name": b["name"],
                "parent": b["parent"],
                "pos": list(b["pos"]),
                "tail_kind": 0,
                "tail": [0.0, 0.0, 0.0],
            }
            for b in bones
        ],
        "vertices": [
            {
                "pos": list(v["pos"]),
                "wbones": v["wbones"],
                "wweights": v["wweights"],
            }
            for v in vertices
        ],
        "parents": parents,
        "alias": [[int(k), int(v)] for k, v in alias.items()],
        "human_b": [[k, int(v)] for k, v in human_b.items()],
    }
    return dump, expected


def _flatten_numbers(x):
    """把标量 / 嵌套数组摊平成 float 列表，便于逐项近似比较。"""
    if isinstance(x, (list, tuple)):
        out = []
        for item in x:
            out.extend(_flatten_numbers(item))
        return out
    return [float(x)]


def compare_synth(expected: dict, actual: dict) -> list[str]:
    """比较 synthesize 的刚体、tail 和日志；浮点按 f32 写回的误差范围近似比较。"""
    diffs = []
    if expected["count"] != actual["count"]:
        diffs.append(
            "synthesize 返回计数不同：python=%r rust=%r"
            % (expected["count"], actual["count"])
        )
    exact_fields = ("name", "name_en", "bone", "group", "mask", "shape", "mode")
    numeric_fields = (
        "size",
        "pos",
        "rot",
        "mass",
        "move_damp",
        "rot_damp",
        "repulsion",
        "friction",
    )
    er, ar = expected["rigid_bodies"], actual["rigid_bodies"]
    if len(er) != len(ar):
        diffs.append("刚体数量不同：python=%d rust=%d" % (len(er), len(ar)))
    for i, (e, a) in enumerate(zip(er, ar)):
        for field in exact_fields:
            if e[field] != a[field]:
                diffs.append(
                    "刚体[%d].%s 不同：python=%r rust=%r"
                    % (i, field, e[field], a[field])
                )
        for field in numeric_fields:
            ev = _flatten_numbers(e[field])
            av = _flatten_numbers(a[field])
            if len(ev) != len(av) or not all(
                _num_close(x, y, 1e-5) for x, y in zip(ev, av)
            ):
                diffs.append(
                    "刚体[%d].%s 不同：python=%r rust=%r"
                    % (i, field, e[field], a[field])
                )
    et, at = expected["tails"], actual["tails"]
    for i, (e, a) in enumerate(zip(et, at)):
        if e["tail_kind"] != a["tail_kind"] or not all(
            _num_close(x, y, 1e-5)
            for x, y in zip(e["tail"], _flatten_numbers(a["tail"]))
        ):
            diffs.append("骨骼[%d] tail 不同：python=%r rust=%r" % (i, e, a))
    if expected["logs"] != actual["logs"]:
        diffs.append(
            "synthesize 日志不同：\npython=%s\nrust=%s"
            % (
                json.dumps(expected["logs"], ensure_ascii=False),
                json.dumps(actual["logs"], ensure_ascii=False),
            )
        )
    return diffs


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    base = ROOT / ".docs" / "extracted"
    pmxs = sorted(base.rglob("*.pmx")) if base.is_dir() else []
    if not pmxs:
        print("跳过：未找到 .docs/extracted 下的 PMX（第三方模型不入库）")
        return 0

    failures = 0
    # 1. needed：直接让 Rust 示例读真实 PMX。
    expected_needed = [autophys.needed(pmxio.read_pmx(str(p))) for p in pmxs]
    try:
        out = json.loads(_rust(["needed", *[str(p) for p in pmxs]]))
    except Exception as exc:  # 编译失败等环境问题给出明确提示
        print("无法完成 needed 对照：%s" % exc)
        return 2
    for p, want, item in zip(pmxs, expected_needed, out):
        got = bool(item["needed"])
        ok = got == want
        failures += not ok
        print(
            "MODEL %s  needed: python=%s rust=%s  %s"
            % (p.name, want, got, "OK" if ok else "不一致")
        )

    # 2. checks.report / follow / odd_bones：真实 PMX 的输入转储交给 Rust 执行。
    with tempfile.TemporaryDirectory(prefix="vrmify_checks_parity_") as tmp:
        for idx, p in enumerate(pmxs):
            try:
                dump, expected, need, syn = python_case(p)
            except Exception as exc:
                print("MODEL %s  计算 Python 输入失败，跳过：%r" % (p.name, exc))
                failures += 1
                continue
            path = Path(tmp) / ("case_%d.json" % idx)
            with path.open("w", encoding="utf-8") as f:
                # 示例按「多个案例的数组」读取，这里每个文件只放当前模型这一例。
                json.dump([dump], f, ensure_ascii=False, separators=(",", ":"))
            del dump
            try:
                raw = _rust(["report", str(path)])
                actual_list = json.loads(raw)
                actual = actual_list[0]
            except Exception as exc:
                print("MODEL %s  Rust report 运行失败：%s" % (p.name, exc))
                failures += 1
                continue
            try:
                path.unlink()
            except OSError:
                pass
            diffs = compare_report(expected, actual)
            warn_count = sum(1 for _msg, tag in actual["logs"] if tag == "warn")
            want_warn = sum(1 for _msg, tag in expected["logs"] if tag == "warn")
            warn_ok = warn_count == want_warn
            failures += (not warn_ok) + bool(diffs)
            print(
                "MODEL %s  needed=%s syn=%r follow=%d odd=%d 告警: python=%d rust=%d  %s"
                % (
                    p.name,
                    need,
                    syn,
                    len(actual["follow"]),
                    len(actual["odd"]),
                    want_warn,
                    warn_count,
                    "OK" if (not diffs and warn_ok) else "不一致",
                )
            )
            for d in diffs[:10]:
                print("   ", d)

    # 3. synthesize：小型无刚体模型（含链尾 tail 估计、头部 / 躯干 / 肢体碰撞体）。
    try:
        dump, expected_synth = synthetic_synth_case()
        with tempfile.TemporaryDirectory(prefix="vrmify_synth_parity_") as tmp:
            path = Path(tmp) / "synth.json"
            with path.open("w", encoding="utf-8") as f:
                json.dump([dump], f, ensure_ascii=False, separators=(",", ":"))
            actual_synth = json.loads(_rust(["synth", str(path)]))[0]
        sdiff = compare_synth(expected_synth, actual_synth)
        failures += bool(sdiff)
        print(
            "SYNTH 小型无刚体模型  synthesize=%r 刚体=%d tail=%r 日志=%d  %s"
            % (
                tuple(actual_synth["count"]),
                len(actual_synth["rigid_bodies"]),
                [
                    (t["tail_kind"], [round(x, 5) for x in t["tail"]])
                    for t in actual_synth["tails"]
                    if t["tail_kind"] or any(t["tail"])
                ],
                len(actual_synth["logs"]),
                "OK" if not sdiff else "不一致",
            )
        )
        for d in sdiff[:10]:
            print("   ", d)
    except Exception as exc:
        print("synthesize 小型模型对照失败：%s" % exc)
        failures += 1

    if failures:
        print("对照完成：%d 处不一致" % failures)
        return 1
    print("对照完成：needed、follow、odd_bones、report 日志全部一致")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
