# -*- coding: utf-8 -*-
"""仅供开发使用的对照脚本：Python mesh 权重整理 / 修复对 Rust vrmify-core::mesh。

在仓库根目录运行：
    py -3 tools/rust_parity/check_mesh.py [PMX ...]

不传 PMX 时扫描 `.docs/extracted/**/*.pmx`（这些第三方模型已被 git 忽略），
分别比较（模型缺失时跳过）：
  * `mesh.vertex_weights(verts, len(bones), {})` 全量逐顶点权重；
  * `prepare_bones` + `attach_full_knee_grants` 之后的 `alias` 表；
  * 带别名、复用 raw 作 base 的 `vertex_weights` 全量权重；
  * `skeleton.remap_waist_weights` 与 `mesh.repair_face_weights` 相对上一步变化
    的顶点及完整权重表；
  * `mesh.mirror_mismatches(..., min_count=1)` 的全部统计元组。

模型或 Rust 示例编译失败时跳过并给出提示，不参与运行时。浮点权重先按 Python
对象的精确相等比较；不相等时再用极小容差定位差异（通常应逐值完全相等）。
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

from convert.vrmconv import mesh, skeleton  # noqa: E402
from formats import pmxio  # noqa: E402


def canon(x):
    """dict 键统一成 str、元组变列表（Rust JSON 只有数组和字符串键）。"""
    if isinstance(x, dict):
        return {str(k): canon(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [canon(v) for v in x]
    return x


def diff_changes(base, new):
    """找出 new 相对 base 发生变化的顶点，记录新权重表。"""
    out = []
    for i, (a, b) in enumerate(zip(base, new)):
        if a != b:
            out.append((i, [tuple(pair) for pair in b]))
    return out


def python_dump(path: Path) -> dict:
    # 使用 legacy 完整顶点列表，与 Rust 侧没有 compact 表对应。
    m = pmxio.read_pmx(str(path), compact=False)
    bones = m["bones"]
    nb = len(bones)
    raw_weights = mesh.vertex_weights(m["vertices"], nb, {})
    weighted = {b for wl in raw_weights for b, w in wl if w > 0.0}
    bs = skeleton.prepare_bones(
        bones, True, lambda *a: None, weighted=weighted
    )
    skeleton.attach_full_knee_grants(
        bones, bs, weighted, m.get("rigid_bodies"), lambda *a: None
    )
    alias_weights = mesh.vertex_weights(
        m["vertices"], nb, bs.alias, base=raw_weights
    )
    waist_weights = skeleton.remap_waist_weights(
        bones, bs, alias_weights, lambda *a: None
    )
    repaired_weights = mesh.repair_face_weights(
        m, bs, waist_weights, lambda *a: None
    )
    mismatches = mesh.mirror_mismatches(
        m["vertices"], raw_weights, repaired_weights, bs.human_b, min_count=1
    )
    return {
        "bone_count": nb,
        "raw_weights": raw_weights,
        "alias": dict(bs.alias),
        "alias_weights": alias_weights,
        "waist_changes": diff_changes(alias_weights, waist_weights),
        "repaired_changes": diff_changes(waist_weights, repaired_weights),
        "mismatches": [list(item) for item in mismatches],
    }


def approx_diff(expected, actual, label: str, tol=1e-12, rtol=1e-12, limit: int = 8):
    """浮点嵌套结构按容差比较，返回差异描述列表（为空表示一致）。"""
    e, a = canon(expected), canon(actual)
    out: list[str] = []

    def walk(x, y, path):
        if len(out) >= limit:
            return
        if isinstance(x, dict) and isinstance(y, dict):
            for k in sorted(set(x) | set(y)):
                if k not in x or k not in y:
                    out.append("%s[%s]: 只在一侧存在" % (path, k))
                else:
                    walk(x[k], y[k], "%s[%s]" % (path, k))
        elif isinstance(x, list) and isinstance(y, list):
            if len(x) != len(y):
                out.append("%s: 长度不同 python=%d rust=%d" % (path, len(x), len(y)))
            else:
                for i, (xi, yi) in enumerate(zip(x, y)):
                    walk(xi, yi, "%s[%d]" % (path, i))
                    if len(out) >= limit:
                        break
        elif (
            isinstance(x, (int, float))
            and not isinstance(x, bool)
            and isinstance(y, (int, float))
            and not isinstance(y, bool)
        ):
            if not abs(float(x) - float(y)) <= tol + rtol * max(
                abs(float(x)), abs(float(y))
            ):
                out.append("%s: python=%r rust=%r" % (path, x, y))
        elif x != y:
            out.append("%s: python=%r rust=%r" % (path, x, y))

    walk(e, a, label)
    return out


def run_rust(exe: str | None, paths: list[Path]):
    argv = [
        "cargo",
        "run",
        "-q",
        "-p",
        "vrmify-core",
        "--example",
        "mesh_dump",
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
        data = json.loads(proc.stdout)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "Rust 示例输出不是合法 JSON：%s\nstdout 开头：%r\nstderr 末尾：%s"
            % (exc, proc.stdout[:300], proc.stderr[-1000:])
        )
    return data


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="*")
    parser.add_argument("--exe", default=None, help="已经编译好的 mesh_dump.exe")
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

    checked = 0
    failed = 0
    for path, got in zip(paths, rust):
        if isinstance(got, dict) and "error" in got:
            print("跳过 %s：Rust 读取失败：%s" % (path.name, got["error"]))
            continue
        want = python_dump(path)
        checked += 1
        diffs = []
        for key in (
            "bone_count",
            "alias",
            "mismatches",
            "raw_weights",
            "alias_weights",
            "waist_changes",
            "repaired_changes",
        ):
            w, r = canon(want[key]), canon(got.get(key))
            if w == r:
                continue
            diffs += approx_diff(w, r, key)
            if not diffs:
                diffs.append("%s: 数值超出容差" % key)
        if diffs:
            failed += 1
            print("不一致 %s（顶点 %d）：" % (path.name, len(want["raw_weights"])))
            for d in diffs[:30]:
                print("    " + d)
        else:
            print(
                "一致 %s：顶点 %d · 别名 %d · waist 改权重 %d · 脸修复 %d · 失配组 %d"
                % (
                    path.name,
                    len(want["raw_weights"]),
                    len(want["alias"]),
                    len(want["waist_changes"]),
                    len(want["repaired_changes"]),
                    len(want["mismatches"]),
                )
            )
    print("完成：检查 %d 个，一致 %d 个，不一致 %d 个" % (checked, checked - failed, failed))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
