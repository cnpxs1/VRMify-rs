# -*- coding: utf-8 -*-
"""仅供开发使用的对照脚本：Python humanoid/skeleton 对 Rust vrmify-core。

在仓库根目录运行：
    py -3 tools/rust_parity/check_skeleton.py [PMX ...]

不传 PMX 时扫描 `.docs/extracted/**/*.pmx`（这些第三方模型已被 git 忽略），
分别比较：
  * `_map_humanoid` 的 human_1 / human_0（VRM 1.0 与 0.x 两套手指槽位）；
  * `prepare_bones` 的 parents / alias / human_b / required / order / remap / ik_follow；
  * 再调用 `attach_full_knee_grants` 后的 parents / order / remap / changed。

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

from convert.vrmconv import humanoid, mesh, skeleton  # noqa: E402
from formats import pmxio  # noqa: E402


def canon(x):
    """dict 键统一成 str（Rust JSON 对象的键只能是字符串）。"""
    if isinstance(x, dict):
        return {str(k): canon(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [canon(v) for v in x]
    return x


def python_dump(path: Path) -> dict:
    m = pmxio.read_pmx(str(path))
    bones = m["bones"]
    nb = len(bones)
    raw_weights = mesh.vertex_weights(m["vertices"], nb, {})
    weighted = {b for wl in raw_weights for b, w in wl if w > 0.0}
    human_1 = humanoid._map_humanoid(bones, True, {})
    human_0 = humanoid._map_humanoid(bones, False, {})
    bs = skeleton.prepare_bones(
        bones, True, lambda *a: None, weighted=weighted
    )
    out = {
        "bone_count": nb,
        "weighted": sorted(weighted),
        "human_1": human_1,
        "human_0": human_0,
        "parents": list(bs.parents),
        "alias": dict(bs.alias),
        "human_b": dict(bs.human_b),
        "required": list(bs.required),
        "order": list(bs.order),
        "remap": [bs.remap[i] for i in range(nb)],
        "ik_follow": dict(getattr(bs, "ik_follow", {}) or {}),
    }
    changed = skeleton.attach_full_knee_grants(
        bones, bs, weighted, m.get("rigid_bodies"), lambda *a: None
    )
    out.update(
        {
            "knee_changed": changed,
            "full_grant_follow": dict(getattr(bs, "full_grant_follow", {}) or {}),
            "parents_after_knee": list(bs.parents),
            "order_after_knee": list(bs.order),
            "remap_after_knee": [bs.remap[i] for i in range(nb)],
        }
    )
    out["tpose_glob"] = skeleton._tpose_globals(
        bones, bs.parents, bs.order, bs.human_b, lambda *a: None
    )
    return out


def summarize_diff(expected, actual, label: str, limit: int = 5):
    """返回差异描述列表（为空表示一致）。"""
    e, a = canon(expected), canon(actual)
    if e == a:
        return []
    if isinstance(e, dict) and isinstance(a, dict):
        out = []
        for k in sorted(set(e) | set(a)):
            if e.get(k) != a.get(k):
                out.append("%s[%s]: python=%r rust=%r" % (label, k, e.get(k), a.get(k)))
                if len(out) >= limit:
                    break
        return out
    if isinstance(e, list) and isinstance(a, list):
        out = []
        if len(e) != len(a):
            out.append("%s: 长度不同 python=%d rust=%d" % (label, len(e), len(a)))
        for i in range(min(len(e), len(a))):
            if e[i] != a[i]:
                out.append("%s[%d]: python=%r rust=%r" % (label, i, e[i], a[i]))
                if len(out) >= limit:
                    break
        return out
    return ["%s: python=%r rust=%r" % (label, e, a)]


def approx_diff(expected, actual, label: str, tol=1e-5, rtol=1e-5, limit: int = 5):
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
        elif isinstance(x, (int, float)) and isinstance(y, (int, float)):
            if not abs(float(x) - float(y)) <= tol + rtol * max(abs(float(x)), abs(float(y))):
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
        "skeleton_dump",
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
        raise RuntimeError("运行 Rust 示例失败（退出码 %d）：\n%s" % (proc.returncode, proc.stderr[-2000:]))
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
    parser.add_argument("--exe", default=None, help="已经编译好的 skeleton_dump.exe")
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
        print("  " + str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else "  " + str(p))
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
        for key in want:
            if key == "tpose_glob":
                diffs += approx_diff(want[key], got.get(key), key)
            else:
                diffs += summarize_diff(want[key], got.get(key), key)
        if diffs:
            failed += 1
            print("不一致 %s（骨 %d）：" % (path.name, want["bone_count"]))
            for d in diffs[:30]:
                print("    " + d)
        else:
            print(
                "一致 %s：骨 %d · human_1 %d · human_b %d · alias %d · ik_follow %d · 膝改挂 %d"
                % (
                    path.name,
                    want["bone_count"],
                    len(want["human_1"]),
                    len(want["human_b"]),
                    len(want["alias"]),
                    len(want["ik_follow"]),
                    len(want["knee_changed"]),
                )
            )
    print("完成：检查 %d 个，一致 %d 个，不一致 %d 个" % (checked, checked - failed, failed))
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
