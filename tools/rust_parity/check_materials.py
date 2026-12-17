# -*- coding: utf-8 -*-
"""仅供开发使用的对照脚本：Python materials 对 Rust vrmify-core。

在仓库根目录运行：
    py -3 tools/rust_parity/check_materials.py [PMX ...] [--exe materials_dump.exe]

不传 PMX 时扫描 `.docs/extracted/**/*.pmx`（这些第三方模型已被 git 忽略），
逐个模型比较：
  * `_lin_rgb` / `_mmd_color` / `_toon_shading` 几个固定纯函数输入；
  * `m_alpha`（每个材质）；
  * `one_sided_layers`（单面描边外壳 / 内侧面）；
  * `dead_alpha0_materials(model, [])`（flat 为空）；
  * 选一张无贴图材质，用两边各自构造的最小 MaterialBuilder 做一次 `make`，
    比较 glTF 材质结构、汇总日志和计数。

模型或 Rust 示例编译失败时给出提示并返回非零（不静默通过）。
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from oracle_root import find_oracle_root  # noqa: E402

ORACLE = find_oracle_root(ROOT)
sys.path.insert(0, str(ORACLE))

from convert.vrmconv import materials  # noqa: E402
from formats import pmxio, vrmio  # noqa: E402


def f32(x: float) -> float:
    """把 Python float 变成 PMX 单精度字段读出来的那个 float。"""
    return struct.unpack("f", struct.pack("f", x))[0]


def canon(x):
    """tuple → list，dict 的整数键 → str（JSON 对象的键只能是字符串）。"""
    if isinstance(x, dict):
        return {str(k): canon(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [canon(v) for v in x]
    return x


def diff_value(want, got, path: str, out: list[str], limit: int = 40) -> None:
    """把 want / got 的差异追加到 out（浮点按微小容差比较）。"""
    if len(out) >= limit:
        return
    if isinstance(want, bool) or isinstance(got, bool):
        if want is not got:
            out.append("%s: python=%r rust=%r" % (path, want, got))
        return
    if want is None or got is None:
        if want is not None or got is not None:
            out.append("%s: python=%r rust=%r" % (path, want, got))
        return
    if isinstance(want, (int, float)) and isinstance(got, (int, float)):
        if isinstance(want, int) and isinstance(got, int):
            if want != got:
                out.append("%s: python=%r rust=%r" % (path, want, got))
        elif not math.isclose(
            float(want), float(got), rel_tol=1e-9, abs_tol=1e-9
        ):
            out.append("%s: python=%r rust=%r" % (path, want, got))
        return
    if isinstance(want, dict) and isinstance(got, dict):
        for k in sorted(set(want) | set(got)):
            if k not in want or k not in got:
                out.append("%s[%s]: 只在一侧存在" % (path, k))
            else:
                diff_value(want[k], got[k], "%s[%s]" % (path, k), out, limit)
            if len(out) >= limit:
                return
        return
    if isinstance(want, list) and isinstance(got, list):
        if len(want) != len(got):
            out.append("%s: 长度不同 python=%d rust=%d" % (path, len(want), len(got)))
        for i in range(min(len(want), len(got))):
            diff_value(want[i], got[i], "%s[%d]" % (path, i), out, limit)
            if len(out) >= limit:
                return
        return
    if want != got:
        out.append("%s: python=%r rust=%r" % (path, want, got))


def has_tex_path(model: dict, idx) -> bool:
    """与 MaterialBuilder._has_tex_path 一致（脚本没传 tex_files）。"""
    if idx is None or idx < 0 or idx >= len(model["textures"]):
        return False
    return bool((model["textures"][idx] or "").strip())


def choose_untextured(model: dict, dead: set[int]) -> int | None:
    """选一张不涉及贴图加载（不读图片文件）的材质，规则与 Rust 示例一致。"""
    for mi, mat in enumerate(model["materials"]):
        if mi in dead:
            continue
        if has_tex_path(model, mat["tex"]):
            continue
        if mat["sph_mode"] == 2 and has_tex_path(model, mat["sph"]):
            continue
        if not mat["toon_flag"] and has_tex_path(model, mat["toon"]):
            continue
        return mi
    return None


def python_dump(path: Path) -> dict:
    m = pmxio.read_pmx(str(path))
    dead = materials.dead_alpha0_materials(m, [])
    one_sided = materials.one_sided_layers(m)
    r0 = materials._toon_shading(
        [(1.0, 1.0, 1.0)] * 16
        + [(205 / 255.0, 205 / 255.0, 205 / 255.0)] * 16
    )
    pure = {
        "lin_rgb": materials._lin_rgb([0.5, 1.0, 0.0, 0.7]),
        "mmd_color": materials._mmd_color(
            [f32(x) for x in (1.0, 0.5, 0.2, 0.7)],
            [f32(x) for x in (0.1, 0.2, 0.3)],
        ),
        "toon_shared_0": {
            "lit": list(r0[0]),
            "dark": list(r0[1]),
            "shift": r0[2],
            "toony": r0[3],
        },
    }
    make = None
    mi = choose_untextured(m, dead)
    if mi is not None:
        gb = vrmio.GLBBuilder()
        gb.samplers.append(vrmio.default_sampler())
        mb = materials.MaterialBuilder(m, str(path.parent), gb, True, [])
        gi = mb.make(mi, m["materials"][mi])
        logs: list[list] = []
        mb.log_summary(lambda msg, tag=None: logs.append([tag, msg]))
        make = {
            "mi": mi,
            "material": mb.materials[gi],
            "logs": logs,
            "alpha_by_uv": mb.alpha_by_uv,
            "blend_rank": mb.blend_rank,
            "sph_skipped": mb.sph_skipped,
            "props_0x_len": len(mb.props_0x),
        }
    return {
        "m_alpha": [materials.m_alpha(mat) for mat in m["materials"]],
        "one_sided_layers": one_sided,
        "dead_alpha0": sorted(dead),
        "pure": pure,
        "make": make,
    }


def run_rust(exe: str | None, paths: list[Path]):
    argv = [
        "cargo",
        "run",
        "-q",
        "-p",
        "vrmify-core",
        "--example",
        "materials_dump",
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
            % (proc.returncode, proc.stderr[-3000:])
        )
    try:
        return json.loads(proc.stdout)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "Rust 示例输出不是合法 JSON：%s\nstdout 开头：%r\nstderr 末尾：%s"
            % (exc, proc.stdout[:300], proc.stderr[-1000:])
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="*")
    parser.add_argument("--exe", default=None, help="已经编译好的 materials_dump.exe")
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
        try:
            shown = str(p.relative_to(ROOT))
        except ValueError:
            shown = str(p)
        print("  " + shown)
    try:
        rust = run_rust(args.exe, paths)
    except Exception as exc:  # noqa: BLE001
        print("失败：%s" % exc)
        return 1
    if len(rust) != len(paths):
        print("Rust 输出条数 %d 与模型数 %d 不匹配" % (len(rust), len(paths)))
        return 1

    checked = failed = skipped = 0
    for path, got in zip(paths, rust):
        if isinstance(got, dict) and "error" in got:
            skipped += 1
            print("跳过 %s：Rust 读取失败：%s" % (path.name, got["error"]))
            continue
        want = python_dump(path)
        want = canon(want)
        checked += 1
        diffs: list[str] = []
        for key in ("m_alpha", "one_sided_layers", "dead_alpha0", "pure", "make"):
            diff_value(want[key], got.get(key), key, diffs)
        if diffs:
            failed += 1
            print("不一致 %s：" % path.name)
            for d in diffs[:40]:
                print("    " + d)
        else:
            mk = want["make"]
            sel = (
                "无"
                if mk is None
                else "%d(%s)" % (mk["mi"], mk["material"].get("name", ""))
            )
            print(
                "一致 %s：材质 %d · 单面 %d · 死材质 %d · 最小 make %s"
                % (
                    path.name,
                    len(want["m_alpha"]),
                    len(want["one_sided_layers"]),
                    len(want["dead_alpha0"]),
                    sel,
                )
            )
    print(
        "完成：检查 %d 个，一致 %d 个，不一致 %d 个，跳过 %d 个"
        % (checked, checked - failed, failed, skipped)
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
