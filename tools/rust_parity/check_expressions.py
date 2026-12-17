# -*- coding: utf-8 -*-
"""仅供开发使用的对照脚本：Python 表情展开对 Rust `vrmify-core::expressions::_flatten_morphs`。

在仓库根目录运行：
    py -3 tools/rust_parity/check_expressions.py [PMX ...]

不传 PMX 时扫描 `.docs/extracted/**/*.pmx`（这些第三方模型已被 git 忽略）。
对每个模型比较：
  * 展开后的表情名字与顺序；
  * 源 PMX 面板号；
  * 每个表情的顶点偏移（按顶点号、绝对 / 相对容差）；
  * 材质表情操作项（材质号、运算、28 个值、比率）；
  * UV 偏移（按顶点号、容差）。

两侧都用「给 model 但不给 weights / human_b / alias」的默认参数调用，因此不做调姿骨骼
表情过滤；模型里有骨骼表情时两侧都会惰性计算裸权重（本脚本对大模型可能较慢）。
模型或 Rust 示例编译失败时跳过并给出提示，不参与运行时。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from oracle_root import find_oracle_root  # noqa: E402

ORACLE = find_oracle_root(ROOT)
sys.path.insert(0, str(ORACLE))

from convert.vrmconv import expressions  # noqa: E402
from formats import pmxio  # noqa: E402

ATOL_DELTA = 2e-5
RTOL_DELTA = 2e-4
ATOL_OP = 1e-6
ATOL_UV = 2e-5
RTOL_UV = 2e-4


def python_dump(path: Path) -> list[dict]:
    m = pmxio.read_pmx(str(path), compact=False)
    panels: list[int] = []
    flat = expressions._flatten_morphs(m["morphs"], m, out_panels=panels)
    out: list[dict] = []
    for i, (name, deltas, ops, uvs) in enumerate(flat):
        out.append(
            {
                "name": name,
                "panel": panels[i],
                "deltas": [[v, [d[0], d[1], d[2]]] for v, d in deltas.items()],
                "ops": [
                    [mi, op, list(vals), rate] for mi, op, vals, rate in ops
                ],
                "uvs": [[v, [d[0], d[1]]] for v, d in uvs.items()],
            }
        )
    return out


def run_rust(exe: str | None, paths: list[Path]):
    argv = [
        "cargo",
        "run",
        "-q",
        "-p",
        "vrmify-core",
        "--example",
        "expressions_dump",
        "--",
    ]
    if exe:
        argv = [exe]
    argv += [str(p) for p in paths]
    proc = subprocess.run(
        argv,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "运行 Rust 示例失败（退出码 %d）：\n%s"
            % (proc.returncode, proc.stderr[-2000:])
        )
    try:
        return json.loads(proc.stdout)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "Rust 示例输出不是合法 JSON：%s\nstdout 开头：%r\nstderr 末尾：%s"
            % (exc, proc.stdout[:300], proc.stderr[-1000:])
        )


def close(a: float, b: float, atol: float, rtol: float) -> bool:
    return abs(a - b) <= atol + rtol * max(abs(a), abs(b))


def compare_morph(want: dict, got: dict, label: str, diffs: list[str], stats: dict):
    if want["name"] != got.get("name"):
        diffs.append("%s 名字：python=%r rust=%r" % (label, want["name"], got.get("name")))
    if want["panel"] != got.get("panel"):
        diffs.append("%s 面板：python=%r rust=%r" % (label, want["panel"], got.get("panel")))
    wd = {int(v): d for v, d in want["deltas"]}
    gd = {int(v): d for v, d in (got.get("deltas") or [])}
    if set(wd) != set(gd):
        diffs.append(
            "%s 偏移顶点集合不同：仅 Python %s；仅 Rust %s"
            % (
                label,
                sorted(set(wd) - set(gd))[:6],
                sorted(set(gd) - set(wd))[:6],
            )
        )
    for v in sorted(set(wd) & set(gd)):
        for k in range(3):
            a, b = float(wd[v][k]), float(gd[v][k])
            stats["delta_max"] = max(stats["delta_max"], abs(a - b))
            stats["delta_count"] += 1
            if not close(a, b, ATOL_DELTA, RTOL_DELTA):
                if len(diffs) < 12:
                    diffs.append(
                        "%s 顶点 %d 分量 %d：python=%r rust=%r" % (label, v, k, a, b)
                    )
                stats["bad"] += 1
    wo, go = want["ops"], got.get("ops") or []
    if len(wo) != len(go):
        diffs.append("%s 材质操作数：python=%d rust=%d" % (label, len(wo), len(go)))
    for oi, (a, b) in enumerate(zip(wo, go)):
        if int(a[0]) != int(b[0]) or int(a[1]) != int(b[1]):
            diffs.append("%s op[%d] 材质/运算：python=%r rust=%r" % (label, oi, a[:2], b[:2]))
        for k in range(28):
            stats["op_max"] = max(stats["op_max"], abs(float(a[2][k]) - float(b[2][k])))
            if not close(float(a[2][k]), float(b[2][k]), ATOL_OP, 1e-5):
                if len(diffs) < 12:
                    diffs.append(
                        "%s op[%d] 值[%d]：python=%r rust=%r" % (label, oi, k, a[2][k], b[2][k])
                    )
                stats["bad"] += 1
        stats["op_max"] = max(stats["op_max"], abs(float(a[3]) - float(b[3])))
        if not close(float(a[3]), float(b[3]), 1e-9, 1e-9):
            diffs.append("%s op[%d] 比率：python=%r rust=%r" % (label, oi, a[3], b[3]))
    wu = {int(v): d for v, d in want["uvs"]}
    gu = {int(v): d for v, d in (got.get("uvs") or [])}
    if set(wu) != set(gu):
        diffs.append("%s UV 顶点集合不同" % label)
    for v in sorted(set(wu) & set(gu)):
        for k in range(2):
            a, b = float(wu[v][k]), float(gu[v][k])
            stats["uv_max"] = max(stats["uv_max"], abs(a - b))
            if not close(a, b, ATOL_UV, RTOL_UV):
                if len(diffs) < 12:
                    diffs.append(
                        "%s UV 顶点 %d 分量 %d：python=%r rust=%r" % (label, v, k, a, b)
                    )
                stats["bad"] += 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="*")
    parser.add_argument("--exe", default=None, help="已经编译好的 expressions_dump.exe")
    args = parser.parse_args()
    if args.models:
        paths = [Path(p) for p in args.models]
    else:
        paths = sorted((ROOT / ".docs" / "extracted").glob("**/*.pmx"))
    paths = [p for p in paths if p.exists()]
    if not paths:
        print("跳过：没有找到 PMX 模型（.docs/extracted 下为空或缺失）")
        return 0
    print("对照模型 %d 个：" % len(paths))
    for p in paths:
        print("  " + (str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)))
    try:
        rust = run_rust(args.exe, paths)
    except Exception as exc:  # noqa: BLE001
        print("跳过：%s" % exc)
        return 0
    if len(rust) != len(paths):
        print("Rust 输出条数 %d 与模型数 %d 不匹配" % (len(rust), len(paths)))
        return 1

    checked = failed = morphs_checked = 0
    for path, got in zip(paths, rust):
        if isinstance(got, dict) and "error" in got:
            print("跳过 %s：Rust 读取失败：%s" % (path.name, got["error"]))
            continue
        want = python_dump(path)
        gflat = got.get("morphs") or []
        diffs: list[str] = []
        stats = {"delta_max": 0.0, "delta_count": 0, "op_max": 0.0, "uv_max": 0.0, "bad": 0}
        if len(want) != len(gflat):
            diffs.append("表情数量：python=%d rust=%d" % (len(want), len(gflat)))
        for i, (w, g) in enumerate(zip(want, gflat)):
            compare_morph(w, g, "flat[%d]" % i, diffs, stats)
        checked += 1
        morphs_checked += len(want)
        print(
            "%s：%s · 展开 %d 个 · 偏移 %d 个分量 max|Δ|=%.3g · 材质值 max|Δ|=%.3g · UV max|Δ|=%.3g"
            % (
                path.name,
                "一致" if not diffs else "不一致",
                len(want),
                stats["delta_count"],
                stats["delta_max"],
                stats["op_max"],
                stats["uv_max"],
            )
        )
        for d in diffs[:12]:
            print("    " + d)
        if diffs:
            failed += 1
    print("对照完成：模型 %d 个（不一致 %d）· 表情 %d 个" % (checked, failed, morphs_checked))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
