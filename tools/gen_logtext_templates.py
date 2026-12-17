# -*- coding: utf-8 -*-
"""从 Python 原版的 convert/logtext.py 生成 Rust 的日志英文模板。

用法（在仓库根目录；默认从独立 oracle 工作区读取模板）：
    py -3 tools/gen_logtext_templates.py [--source D:\\Code\\VRMify-oracle\\convert\\logtext.py]

只生成 `crates/vrmify-core/src/logtext_templates.rs`；匹配算法在 logtext.rs 里手写。
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "crates" / "vrmify-core" / "src" / "logtext_templates.rs"


def rust_string(s: str) -> str:
    """把字符串写成 Rust 普通字符串字面量（保留中文，不用 JSON 的 \\uXXXX 写法）。"""
    out = ['"']
    for ch in s:
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ord(ch) < 0x20:
            out.append("\\u{%x}" % ord(ch))
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="")
    a = ap.parse_args()
    if a.source:
        source = Path(a.source).resolve()
    else:
        sys.path.insert(0, str(ROOT / "tools" / "rust_parity"))
        from oracle_root import find_oracle_root

        source = find_oracle_root(ROOT) / "convert" / "logtext.py"
    spec = importlib.util.spec_from_file_location("python_logtext", source)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    lines = [
        "// 本文件由 tools/gen_logtext_templates.py 从原版 convert/logtext.py 的 TEMPLATES 生成。",
        "// 不要在 Rust 手改模板；上游更新模板后重新运行生成器。",
        "",
        "pub(crate) const TEMPLATES: &[(&str, &str)] = &[",
    ]
    for zh, en in mod.TEMPLATES.items():
        lines.append(f"    ({rust_string(zh)}, {rust_string(en)}),")
    lines.append("];")
    lines.append("")
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"写入 {OUT}：{len(mod.TEMPLATES)} 条模板")


if __name__ == "__main__":
    main()
