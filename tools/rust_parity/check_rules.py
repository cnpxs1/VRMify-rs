# -*- coding: utf-8 -*-
"""仅供开发使用的对照脚本：Python convert.rules 对 Rust vrmify-rules。

在仓库根目录先构建对照 CLI（只需一次）：

    cargo build -p vrmify-rules --example rules_parity

再运行：

    py -3 tools/rust_parity/check_rules.py

脚本会在临时目录里生成规则文件，构造覆盖 validate / merge / when /
snapshot（RuleSet 解析结果）/ scan / compute_sig / default_raw 的请求，
分别交给 Python oracle 与 Rust 对照 CLI 处理并逐项比较。

比较时的少量归一化（不影响行为验证）：
  * 正则语法错误的具体引擎报错文本只比较到“正则语法错误：”；
  * JSON 解析/校验失败日志的错误详情只比较到“格式有误已跳过（”；
  * RuleEntry.path 只比较文件名部分（两边都应是同一路径的绝对形式）。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from oracle_root import find_oracle_root  # noqa: E402

ORACLE = find_oracle_root(ROOT)
sys.path.insert(0, str(ORACLE))

from convert import rules  # noqa: E402


# ---------------------------------------------------------------- 归一化 --

def _norm_regex_error(text: str) -> str:
    marker = "正则语法错误："
    if marker in text:
        return text.split(marker, 1)[0] + marker + "…"
    return text


def _norm_logs(logs):
    out = []
    for tag, msg in logs:
        if "格式有误已跳过（" in msg:
            msg = msg.split("格式有误已跳过（", 1)[0] + "格式有误已跳过（…）"
        elif "已回退默认规则（" in msg:
            msg = msg.split("已回退默认规则（", 1)[0] + "已回退默认规则（…）"
        out.append([tag, msg])
    return out


def _norm_entry(e):
    return {
        "file": e.get("file"),
        "name": e.get("name"),
        "description": e.get("description"),
        "enabled": bool(e.get("enabled")),
        "ok": bool(e.get("ok")),
        "errors_count": len(e.get("errors") or []),
        "sections": list(e.get("sections") or []),
        "conditional": bool(e.get("conditional")),
        "data": e.get("data"),
        "path_file": str(e.get("path") or "").replace("\\", "/").rsplit("/", 1)[-1],
    }


def _jsonable(value):
    return json.loads(json.dumps(value, ensure_ascii=False))


# ------------------------------------------------------- Python 结果形状 --

def _pat(p):
    return None if p is None else p.pattern


def snapshot(rs) -> dict:
    """RuleSet → 与 Rust 对照程序 snapshot() 相同的归一化字典。"""
    combos = {}
    for preset, seq in rs.combos.items():
        combos[preset] = [
            [
                int(panel),
                [
                    [list(cand) if isinstance(cand, tuple) else cand, float(w)]
                    for cand, w in cands
                ],
            ]
            for panel, cands in seq
        ]

    bone_reparent = [
        {
            "match": r["match"].pattern,
            "exclude": _pat(r.get("exclude")),
            "to": r["to"],
        }
        for r in rs.bone_reparent
    ]

    mat_overrides = []
    for ov in rs.mat_overrides:
        item = {"match": ov["match"].pattern, "exclude": _pat(ov.get("exclude"))}
        for k, v in ov.items():
            if k not in ("match", "exclude"):
                item[k] = v
        mat_overrides.append(item)

    phys_classify = {k: p.pattern for k, p in rs.phys_classify.items()}

    chain = []
    for ov in rs.phys_chain_overrides:
        item = {"match": ov["match"].pattern, "exclude": _pat(ov.get("exclude"))}
        for k, v in ov.items():
            if k in ("match", "exclude"):
                continue
            item[k] = sorted(v) if k == "exclude_collider_roles" else v
        chain.append(item)

    return {
        "applied": list(rs.applied),
        "mmd_to_vrm": dict(rs.mmd_to_vrm),
        "alt_to_vrm": dict(rs.alt_to_vrm),
        "en_prefix_re": rs.en_prefix_re.pattern,
        "en_bones": dict(rs.en_bones),
        "en_limbs": dict(rs.en_limbs),
        "en_fingers": dict(rs.en_fingers),
        "bone_reparent": bone_reparent,
        "preset_1_0": dict(rs.preset_1_0),
        "preset_0_x": dict(rs.preset_0_x),
        "preset_cn": dict(rs.preset_cn),
        "combos": combos,
        "hl_off_re": rs.hl_off_re.pattern,
        "hl_mat_re": rs.hl_mat_re.pattern,
        "hl_hi_re": rs.hl_hi_re.pattern,
        "hl_eye_re": rs.hl_eye_re.pattern,
        "hl_not_re": rs.hl_not_re.pattern,
        "hl_exact_mats": sorted(rs.hl_exact_mats),
        "tongue": list(rs.tongue),
        "prune_dead_alpha0": bool(rs.prune_dead_alpha0),
        "ignore_global_alpha_morph": bool(rs.ignore_global_alpha_morph),
        "outline_width_mm": None if rs.outline_width_mm is None else float(rs.outline_width_mm),
        "outline_skip_transparent": bool(rs.outline_skip_transparent),
        "mat_overrides": mat_overrides,
        "phys_classify": phys_classify,
        "phys_policies": rs.phys_policies,
        "phys_guards": rs.phys_guards,
        "phys_chain_overrides": chain,
        "auto_swing_re": rs.auto_swing_re.pattern,
        "auto_never_re": rs.auto_never_re.pattern,
        "auto_face_re": rs.auto_face_re.pattern,
        "auto_hair_re": rs.auto_hair_re.pattern,
        "auto_skirt_re": rs.auto_skirt_re.pattern,
    }


def py_handle(op: dict) -> dict:
    """按对照 CLI 的请求格式执行同一种操作。"""
    name = op.get("op")
    if name == "default_raw":
        return {"data": rules.default_raw()}
    if name == "validate":
        return {"errors": rules.validate_overlay(op.get("data"))}
    if name == "merge":
        base = rules.default_raw() if op.get("base") == "default" else op.get("base")
        return {"data": rules.merge_data(base, op.get("overlay"))}
    if name == "when":
        result = rules.matches_when(op.get("when"), op.get("model"), path=op.get("path"))
        return {"result": bool(result)}
    if name == "regex":
        import re as _re

        try:
            pat = _re.compile(op.get("pattern") or "", _re.I if op.get("ci") else 0)
        except _re.error:
            return {"error": "invalid"}
        return {"result": bool(pat.search(op.get("text") or ""))}
    if name == "snapshot":
        logs = []

        def log(msg, tag=None):
            logs.append([tag, msg])

        rs = rules.resolve(
            op.get("spec"), model=op.get("model"), path=op.get("path"), log=log
        )
        return {"snapshot": snapshot(rs), "logs": logs}
    if name == "scan":
        entries = rules.scan_dir(op.get("dir"), disabled=op.get("disabled") or ())
        return {"entries": entries}
    if name == "sig":
        return {"sig": rules.compute_sig(op.get("entries") or [])}
    return {"error": "未知操作：%s" % (name,)}


# ------------------------------------------------------------ 用例构造 --

def _write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def build_cases(tmp: Path):
    cases = []

    def add(label, op):
        cases.append((label, op))

    default = rules.default_raw()

    # ---------------- 内置与校验 ----------------
    add("default_raw", {"op": "default_raw"})
    add("validate:default", {"op": "validate", "data": default})

    good_validation = {
        "version": 1,
        "name": "合法补丁",
        "when": {
            "mat_all": ["Face", "Hair"],
            "bone_all": ["左袖_0"],
            "file_re": r"^hero_.*\.pmx$",
            "bone_re": "腕",
            "file_re2": None,
        },
        "bones": {
            "mmd_to_vrm": {"测试头": "head", "左肘": None},
            "en_prefixes": {"append": [r"character\d*"]},
            "reparent": {
                "append": [{"match": r"^袖章_", "exclude": r"右", "to": "leftLowerArm"}]
            },
        },
        "expressions": {
            "combos": {
                "sad": {
                    "eye": {
                        "prepend": [["新哭眼", 0.75]],
                        "remove": [["垂れ目", 0.6]],
                    }
                }
            },
            "extras": {"hide_highlight_exact_mats": {"append": ["custom_hi"]}},
        },
        "materials": {
            "outline_width_mm": 0.4,
            "outline_skip_transparent": True,
            "overrides": [
                {
                    "match": r"^Face$",
                    "double_sided": False,
                    "alpha_mode": "OPAQUE",
                    "outline": False,
                    "shade_shift": 0.15,
                    "shade_toony": 0.2,
                    "shade_scale": 0.95,
                },
                {
                    "match": r"Hair$",
                    "outline": True,
                    "outline_width_mm": 0.25,
                    "outline_color": [0.1, 0.2, 0.3],
                },
            ],
        },
        "physics": {
            "guards": {"hit_len_ratio": 0.65, "prune_unreachable_colliders": False},
            "chain_overrides": [
                {"match": r"^邪魔", "enabled": False},
                {
                    "match": r"^左袖_",
                    "pin_roots": 1,
                    "center": "parent",
                    "exclude_collider_roles": ["arm", "hand"],
                    "kind": "ribbon",
                    "collide": True,
                    "omega": 0.8,
                    "drag": 0.72,
                    "gravity": 0.05,
                    "hit_max": 0.02,
                },
            ],
        },
    }
    # 去掉刻意放入的未知键 file_re2，另做非法用例。
    good_validation["when"].pop("file_re2", None)
    add("validate:phase_b_good", {"op": "validate", "data": good_validation})
    add("validate:nullable_good", {
        "op": "validate",
        "data": {
            "version": 1,
            "physics": {
                "policies": {"hair": {"omega_max": None}},
                "guards": {
                    "max_osc_hz": None,
                    "gravity_rest_budget": None,
                    "short_skirt_len": None,
                    "short_skirt_omega_max": None,
                    "narrow_joint_deg": None,
                    "long_chain_joints": None,
                    "hair_arm_collide": False,
                    "leg_proxy": False,
                    "leg_proxy_max": 0.5,
                },
            },
        },
    })
    add("validate:version_null", {"op": "validate", "data": {"version": None}})
    add("validate:empty", {"op": "validate", "data": {}})

    bad_cases = [
        "not a dict",
        {"version": 99},
        {"version": "1"},
        {"version": True},
        {"unknown_top_key": 1},
        {"when": {"bone_re": "[unclosed"}},
        {"when": {"mat_all": []}},
        {"when": {"mat_all": [123]}},
        {"when": {"bone_all": [""]}},
        {"when": {"bone_all": ["  "]}},
        {"when": {"file_re": "[unclosed"}},
        {"when": {"model_hash": "deadbeef"}},
        {"when": []},
        {"expressions": {"combos": {"sad": {"nose": [["x", 1.0]]}}}},
        {"expressions": {"combos": {"bogus_preset": {"eye": [["x", 1.0]]}}}},
        {"expressions": {"extra_list_bad": 1}},
        {"expressions": {"extras": {"hide_highlight_mat_re": "(bad"}}},
        {"expressions": {"extras": {"hide_highlight_exact_mats": [123]}}},
        {"expressions": {"extras": {"tongue": {"append": [None]}}}},
        {"expressions": {"preset_1_0": {"a": 123}}},
        {"materials": {"prune_dead_alpha0": "yes"}},
        {"materials": {"prune_dead_alpha0": None}},
        {"materials": {"outline_width_mm": 5.0}},
        {"materials": {"outline_skip_transparent": "yes"}},
        {"materials": {"overrides": [{"match": "^a", "alpha_mode": "ADD"}]}},
        {"materials": {"overrides": [{"match": "^a", "outline_color": [0.5, 0.5]}]}},
        {"materials": {"overrides": [{"match": "^a", "outline_color": [1.5, 0.0, 0.0]}]}},
        {"materials": {"overrides": [{"match": "^a", "shade_scale": 1.2}]}},
        {"materials": {"overrides": [{"match": "^a", "outline_width_mm": -0.1}]}},
        {"materials": {"overrides": [{"match": "^a", "double_sided": "no"}]}},
        {"bones": {"mmd_to_vrm": {"a": 123}}},
        {"bones": {"en_prefixes": ["(?i)bad_inline_flag"]}},
        {"bones": {"reparent": [{"match": "^a"}]}},
        {"bones": {"reparent": [{"match": "[bad", "to": "head"}]}},
        {"bones": {"reparent": [{"match": "^a", "to": "head", "extra": 1}]}},
        {"physics": {"policies": {"unknown_kind": {"drag": 0.5}}}},
        {"physics": {"policies": {"hair": {"unknown_field": 1}}}},
        {"physics": {"policies": {"hair": {"drag": 1.2}}}},
        {"physics": {"guards": {"unknown_guard": 1}}},
        {"physics": {"guards": {"max_osc_hz": 15.0}}},
        {"physics": {"guards": {"bust_max_bones": 1.5}}},
        {"physics": {"guards": {"prune_unreachable_colliders": "yes"}}},
        {"physics": {"guards": {"hair_arm_collide": None}}},
        {"physics": {"guards": {"shrink_leg_col_kinds": [123]}}},
        {"physics": {"guards": {"shrink_leg_col_kinds": ["not_a_kind"]}}},
        {"physics": {"chain_overrides": [{"match": "^a", "pin_roots": 1.5}]}},
        {"physics": {"chain_overrides": [{"match": "^a", "pin_roots": 9}]}},
        {"physics": {"chain_overrides": [{"match": "^a", "kind": "unknown"}]}},
        {"physics": {"chain_overrides": [{"match": "^a", "exclude_collider_roles": ["wing"]}]}},
        {"physics": {"chain_overrides": [{"match": "^a", "center": ""}]}},
        {"physics": {"chain_overrides": [{"match": "^a", "drag": 1.1}]}},
        {"physics": {"chain_overrides": [{"match": "^a", "unknown_k": 1}]}},
    ]
    for i, case in enumerate(bad_cases):
        add("validate:bad_%02d" % i, {"op": "validate", "data": case})

    # ---------------- 正则匹配语义（默认规则里的复杂模式） ----------------
    default_rs = rules.default_ruleset()
    regex_samples = [
        ("classify:bust", default_rs.phys_classify["bust"].pattern,
         ["胸部", "Bust_01", "mune", "nothing"]),
        ("classify:tail_cape", default_rs.phys_classify["tail_cape"].pattern,
         ["tail", "Tails", "myTail", "TailBone", "尾", "しっぽ", "wings", "Wing_01",
          "myWing", "tailx"]),
        ("classify:ribbon", default_rs.phys_classify["ribbon"].pattern,
         ["ribbon", "Ribbon_01", "myBow", "Bow", "bowtie", "リボン", "飘带", "piao",
          "belt", "unknown"]),
        ("classify:skirt", default_rs.phys_classify["skirt"].pattern,
         ["skirt", "Skirt01", "スカート", "dress", "suso", "unknown"]),
        ("classify:sleeve", default_rs.phys_classify["sleeve"].pattern,
         ["sleeve", "左袖", "sode", "cuff", "xwd_01", "wd_", "awd_"]),
        ("classify:soft_tissue", default_rs.phys_classify["soft_tissue"].pattern,
         ["ふくらはぎ", "太もも", "尻肉", "other"]),
        ("extras:hl_mat", default_rs.hl_mat_re.pattern,
         ["EyeHi", "eyehigh", "目光", "high_light", "目hl", "eyehix"]),
        ("extras:hl_hi", default_rs.hl_hi_re.pattern,
         ["hi", "hi01", "xhi", "hi_01", "hl2"]),
        ("extras:hl_off", default_rs.hl_off_re.pattern,
         ["eyehi", "eye_hi1", "eye hi2", "ハイライト消し", "highlight_off",
          "ハイライト", "eye_hi_off"]),
        ("extras:hl_eye", default_rs.hl_eye_re.pattern, ["目", "eye", "瞳", "other"]),
        ("extras:hl_not", default_rs.hl_not_re.pattern, ["髪", "hair", "Hair", "other"]),
        ("autophys:swing", default_rs.auto_swing_re.pattern,
         ["hair1", "髪1", "jacket_l", "cape", "tail", "unknown"]),
        ("autophys:never", default_rs.auto_never_re.pattern,
         ["root", "ik_01", "_ik", "helper", "胸", "unknown"]),
        ("autophys:face", default_rs.auto_face_re.pattern,
         ["eye_L", "目", "jaw", "face", "unknown"]),
        ("autophys:hair", default_rs.auto_hair_re.pattern,
         ["hair1", "髪", "bang", "unknown"]),
        ("autophys:skirt", default_rs.auto_skirt_re.pattern,
         ["skirt", "スカート", "suso", "unknown"]),
        ("bones:en_prefix", default_rs.en_prefix_re.pattern,
         ["character1bone", "character1Bone", "chrArm", "xcharacter1bone", "jbip", "j0"]),
    ]
    for label, pattern, texts in regex_samples:
        for i, text in enumerate(texts):
            add("regex:%s:%d" % (label, i), {
                "op": "regex", "pattern": pattern, "text": text, "ci": True,
            })

    # ---------------- 合并 ----------------
    merge_patch = {
        "version": 1,
        "name": "测试补丁",
        "description": "顶层元信息不参与合并",
        "when": {"bone_re": "never"},
        "bones": {"mmd_to_vrm": {"测试头": "head", "左肘": None}},
        "expressions": {
            "combos": {
                "sad": {
                    "eye": {
                        "prepend": [["新哭眼", 0.75]],
                        "remove": [["垂れ目", 0.6]],
                    },
                }
            },
            "extras": {"hide_highlight_exact_mats": {"append": ["custom_hi"]}},
        },
        "physics": {"policies": {"hair": {"drag": 0.75, "gravity": 0.04}}},
    }
    add("merge:incremental_patch", {"op": "merge", "base": "default", "overlay": merge_patch})

    off_patch = {
        "version": 1,
        "physics": {
            "policies": {"hair": {"omega_max": None}},
            "guards": {
                "max_osc_hz": None,
                "gravity_rest_budget": None,
                "short_skirt_len": None,
                "short_skirt_omega_max": None,
                "narrow_joint_deg": None,
                "long_chain_joints": None,
                "hair_arm_collide": False,
                "leg_proxy": False,
                "leg_proxy_max": 0.5,
            },
        },
    }
    add("merge:nullable_guards", {"op": "merge", "base": "default", "overlay": off_patch})

    promo = {
        "version": 1,
        "name": "顶层元信息",
        "bones": {"en_bones": {"name": "head", "version": "neck"}},
        "expressions": {
            "combos": {
                "sad": {
                    "eye": {"prepend": [["たれ目", 0.6], ["たれ目", 0.6]]},
                }
            },
        },
    }
    add("merge:prepend_promotion", {"op": "merge", "base": "default", "overlay": promo})

    m1 = rules.merge_data(default, good_validation)
    patch2 = {
        "version": 1,
        "bones": {"reparent": {"append": [{"match": r"^徽章$", "to": "chest"}]}},
        "materials": {"outline_width_mm": None},
        "physics": {"chain_overrides": {"prepend": [{"match": r"^特链", "enabled": False}]}},
    }
    add("merge:phase_b_list_patch", {"op": "merge", "base": m1, "overlay": patch2})

    add("merge:custom_lists", {
        "op": "merge",
        "base": {"a": [1, True, 2, {"k": [1]}], "d": {"x": 1}, "s": "old"},
        "overlay": {
            "a": {"remove": [1.0], "prepend": [2, 3, 3], "append": [True, 4]},
            "d": {"y": {"z": None}},
            "s": {"append": ["x"]},
            "fresh": {"n": None, "v": 2},
            "newlist": {"append": ["p"]},
        },
    })
    add("merge:non_dict_overlay", {"op": "merge", "base": "default", "overlay": [1, 2]})

    # ---------------- 条件指纹 ----------------
    m_hit = {"bones": [{"name": "SpecialBone_01"}], "materials": [{"name": "SpecialMat"}]}
    m_miss = {"bones": [{"name": "SpecialBone_01"}], "materials": [{"name": "OtherMat"}]}
    when_basic = {"bone_re": "SpecialBone", "mat_re": "SpecialMat"}
    add("when:basic_hit", {"op": "when", "when": when_basic, "model": m_hit})
    add("when:basic_miss", {"op": "when", "when": when_basic, "model": m_miss})

    when_all = {
        "mat_all": ["face", "hair_en"],
        "bone_all": ["左袖_0", "root_en"],
        "file_re": r"^hero_v\d+\.pmx$",
    }
    m_all = {
        "materials": [{"name": "Face", "name_en": ""}, {"name": "髪", "name_en": "Hair_EN"}],
        "bones": [{"name": "左袖_0", "name_en": ""}, {"name": "根", "name_en": "Root_EN"}],
    }
    add("when:all_and_file_hit", {
        "op": "when", "when": when_all, "model": m_all, "path": r"C:\models\Hero_v2.pmx",
    })
    add("when:all_no_path", {"op": "when", "when": when_all, "model": m_all, "path": None})
    add("when:file_only_other_dir", {
        "op": "when", "when": when_all, "model": m_all, "path": r"C:\hero_v2\other.pmx",
    })
    m_miss_mat = {"materials": [{"name": "Face", "name_en": ""}], "bones": m_all["bones"]}
    add("when:all_miss_mat", {
        "op": "when", "when": when_all, "model": m_miss_mat, "path": "Hero_v2.pmx",
    })
    m_miss_bone = {"materials": m_all["materials"], "bones": [{"name": "左袖_0", "name_en": ""}]}
    add("when:all_miss_bone", {
        "op": "when", "when": when_all, "model": m_miss_bone, "path": "Hero_v2.pmx",
    })

    when_named = {
        "bone_re": "sleeve",
        "mat_re": "hair_en",
        "morph_re": "^blink$",
        "comment_re": "sample\\s+comment",
        "name_re": "hero\\s+model",
    }
    m_named = {
        "name": "模型",
        "name_en": "Hero model",
        "comment": "测试注释",
        "comment_en": "sample comment",
        "bones": [{"name": "センター", "name_en": "Center"}, {"name": "左袖_0", "name_en": "LeftSleeve"}],
        "materials": [{"name": "Face", "name_en": ""}, {"name": "髪", "name_en": "Hair_EN"}],
        "morphs": [{"name": "まばたき", "name_en": "Blink"}, {"name": "あ", "name_en": "A"}],
    }
    add("when:named_fields_hit", {"op": "when", "when": when_named, "model": m_named})
    miss_named = dict(when_named)
    miss_named["morph_re"] = "なまえ"
    add("when:named_fields_miss", {"op": "when", "when": miss_named, "model": m_named})
    add("when:empty", {"op": "when", "when": {}, "model": m_named})
    add("when:null", {"op": "when", "when": None, "model": None})
    add("when:no_model_file_only", {
        "op": "when", "when": {"file_re": "hero"}, "model": None, "path": "hero.pmx",
    })
    add("when:no_model_needs_model", {
        "op": "when", "when": {"file_re": "hero", "bone_re": "x"}, "model": None,
        "path": "hero.pmx",
    })
    add("when:empty_model_with_bone", {
        "op": "when", "when": {"bone_re": "x"}, "model": {}, "path": "hero.pmx",
    })

    # ---------------- 临时规则文件 ----------------
    rules_dir = tmp / "rules"
    rules_dir.mkdir(parents=True, exist_ok=True)
    _write_json(rules_dir / "01_good.json", {
        "version": 1,
        "name": "柔和物理",
        "description": "  首尾空白的描述  ",
        "physics": {"policies": {"hair": {"drag": 0.7}}},
        "materials": {"prune_dead_alpha0": False},
        "expressions": {
            "combos": {"sad": {"eye": {"prepend": [["新哭眼", 0.75]], "remove": [["垂れ目", 0.6]]}}},
            "extras": {"hide_highlight_exact_mats": {"append": ["Custom_HI"]}},
        },
    })
    (rules_dir / "02_bad_json.json").write_text("{broken", encoding="utf-8")
    _write_json(rules_dir / "03_bad_re.json", {
        "version": 1,
        "physics": {"classify": {"bust": "[oops"}},
    })
    _write_json(rules_dir / "04_conditional.json", {
        "version": 1,
        "when": {"bone_re": "SpecialBone", "mat_re": "SpecialMat"},
        "materials": {"prune_dead_alpha0": False},
    })
    _write_json(rules_dir / "05_disabled.json", {
        "version": 1,
        "materials": {"outline_width_mm": 0.5},
    })
    _write_json(rules_dir / "10_rich.json", {
        "version": 1,
        "name": "  富规则  ",
        "description": " 描述 ",
        "bones": {
            "mmd_to_vrm": {"测试头": "head", "左肘": None},
            "en_prefixes": {"append": ["custompref"]},
            "en_bones": {"名称": "head"},
            "reparent": {"append": [{"match": r"^徽章$", "to": "chest"}]},
        },
        "expressions": {
            "preset_1_0": {"新表情": "happy"},
            "preset_0_x": {"新表情0": "joy"},
            "preset_cn": {"笑": "happy"},
            "combos": {
                "sad": {
                    "eye": {
                        "prepend": [["新哭眼", 0.75]],
                        "remove": [["垂れ目", 0.6]],
                    }
                }
            },
            "extras": {
                "hide_highlight_morph_re": "高光消し",
                "hide_highlight_exact_mats": {"append": ["Custom_HI"]},
                "tongue": {"append": ["舌出し"]},
            },
        },
        "materials": {
            "outline_width_mm": 0.4,
            "outline_skip_transparent": True,
            "overrides": [
                {
                    "match": r"^Face$",
                    "double_sided": False,
                    "alpha_mode": "OPAQUE",
                    "outline": False,
                    "shade_shift": 0.15,
                    "shade_toony": 0.2,
                    "shade_scale": 0.95,
                },
                {
                    "match": r"Hair$",
                    "exclude": "bangs",
                    "outline": True,
                    "outline_width_mm": 0.25,
                    "outline_color": [0.1, 0.2, 0.3],
                },
            ],
        },
        "physics": {
            "classify": {"bust": "(?i)bust"},
            "policies": {"hair": {"drag": 0.75, "gravity": 0.04, "omega_max": None}},
            "guards": {
                "hit_len_ratio": 0.65,
                "prune_unreachable_colliders": False,
                "max_osc_hz": None,
            },
            "chain_overrides": [
                {"match": r"^邪魔", "enabled": False},
                {
                    "match": r"^左袖_",
                    "pin_roots": 1,
                    "center": "parent",
                    "exclude_collider_roles": ["hand", "arm"],
                    "kind": "ribbon",
                    "collide": True,
                    "omega": 0.8,
                    "drag": 0.72,
                    "gravity": 0.05,
                    "hit_max": 0.02,
                },
            ],
        },
    })
    _write_json(rules_dir / "11_nulloutline.json", {
        "version": 1,
        "materials": {"outline_width_mm": None},
    })
    _write_json(rules_dir / "12_notobject.json", [1, 2])
    _write_json(rules_dir / "notes.txt", {"ignored": True})
    (rules_dir / "subdir.json").mkdir(exist_ok=True)

    extra_path = tmp / "extra.json"
    _write_json(extra_path, {
        "version": 1,
        "physics": {"policies": {"hair": {"drag": 0.5}}},
    })
    missing_path = tmp / "missing.json"

    conditional_path = str(rules_dir / "04_conditional.json")
    add("snapshot:default", {"op": "snapshot", "spec": None, "model": None, "path": None})
    add("snapshot:single_good_file", {
        "op": "snapshot", "spec": str(rules_dir / "01_good.json"), "model": None, "path": None,
    })
    add("snapshot:conditional_hit", {
        "op": "snapshot", "spec": conditional_path, "model": m_hit, "path": None,
    })
    add("snapshot:conditional_miss", {
        "op": "snapshot", "spec": conditional_path, "model": m_miss, "path": None,
    })
    add("snapshot:conditional_no_model", {
        "op": "snapshot", "spec": conditional_path, "model": None, "path": None,
    })
    add("snapshot:rich_file", {
        "op": "snapshot", "spec": str(rules_dir / "10_rich.json"), "model": None, "path": None,
    })
    add("snapshot:list_spec", {
        "op": "snapshot",
        "spec": [str(rules_dir / "10_rich.json"), str(rules_dir / "11_nulloutline.json")],
        "model": None,
        "path": None,
    })
    add("snapshot:list_with_missing", {
        "op": "snapshot",
        "spec": [str(rules_dir / "10_rich.json"), str(missing_path)],
        "model": None,
        "path": None,
    })
    add("snapshot:missing_file", {
        "op": "snapshot", "spec": str(missing_path), "model": None, "path": None,
    })
    add("snapshot:dir_default", {
        "op": "snapshot", "spec": {"dir": str(rules_dir), "disabled": []},
        "model": None, "path": None,
    })
    add("snapshot:dir_disabled", {
        "op": "snapshot",
        "spec": {"dir": str(rules_dir), "disabled": ["01_good.json", "05_disabled.json"]},
        "model": m_hit,
        "path": None,
    })
    add("snapshot:dir_disabled_miss", {
        "op": "snapshot",
        "spec": {"dir": str(rules_dir), "disabled": ["01_good.json", "05_disabled.json"]},
        "model": m_miss,
        "path": None,
    })
    add("snapshot:dir_extra", {
        "op": "snapshot",
        "spec": {
            "dir": str(rules_dir),
            "disabled": ["01_good.json", "05_disabled.json", "10_rich.json"],
            "extra": str(extra_path),
        },
        "model": m_miss,
        "path": None,
    })
    add("snapshot:dir_extra_list", {
        "op": "snapshot",
        "spec": {
            "dir": str(rules_dir),
            "disabled": ["01_good.json", "05_disabled.json", "10_rich.json"],
            "extra": [str(extra_path), str(rules_dir / "01_good.json")],
        },
        "model": m_miss,
        "path": None,
    })
    add("snapshot:empty_list", {"op": "snapshot", "spec": [], "model": None, "path": None})
    add("snapshot:empty_object", {"op": "snapshot", "spec": {}, "model": None, "path": None})
    add("snapshot:empty_string", {"op": "snapshot", "spec": "", "model": None, "path": None})
    add("snapshot:unknown_spec_type", {
        "op": "snapshot", "spec": 123, "model": None, "path": None,
    })
    add("snapshot:dir_nonexistent", {
        "op": "snapshot", "spec": {"dir": str(tmp / "no_such_dir"), "disabled": []},
        "model": None, "path": None,
    })

    # ---------------- 目录扫描与指纹 ----------------
    add("scan:dir", {"op": "scan", "dir": str(rules_dir), "disabled": []})
    add("scan:dir_disabled", {
        "op": "scan", "dir": str(rules_dir), "disabled": ["05_disabled.json", "10_rich.json"],
    })
    add("scan:nonexistent", {"op": "scan", "dir": str(tmp / "no_such_dir"), "disabled": []})
    add("scan:empty_path", {"op": "scan", "dir": "", "disabled": []})

    all_entries = rules.scan_dir(str(rules_dir), disabled=[])
    add("sig:all", {"op": "sig", "entries": _jsonable(all_entries)})
    some_entries = rules.scan_dir(str(rules_dir), disabled=["05_disabled.json", "10_rich.json"])
    add("sig:disabled", {"op": "sig", "entries": _jsonable(some_entries)})
    add("sig:empty", {"op": "sig", "entries": []})

    return cases


# ------------------------------------------------------------------ 比较 --

def _canonical(op: dict, result: dict):
    name = op.get("op")
    if name == "validate":
        return {"errors": sorted(_norm_regex_error(e) for e in result.get("errors", []))}
    if name == "snapshot":
        out = dict(result)
        out["logs"] = _norm_logs(out.get("logs") or [])
        return _jsonable(out)
    if name == "scan":
        return {"entries": [_norm_entry(e) for e in result.get("entries", [])]}
    if name == "regex":
        if "error" in result:
            return {"error": True}
        return {"result": bool(result.get("result"))}
    return _jsonable(result)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--binary",
        default=str(
            ROOT / "target" / "debug" / "examples"
            / ("rules_parity.exe" if os.name == "nt" else "rules_parity")
        ),
    )
    ap.add_argument("--build", action="store_true", help="运行前先 cargo build 对照 CLI")
    ns = ap.parse_args()

    binary = Path(ns.binary)
    if ns.build or not binary.is_file():
        cargo = shutil.which("cargo")
        if not cargo:
            print("找不到 cargo，无法构建对照 CLI")
            return 2
        print("构建对照 CLI：cargo build -p vrmify-rules --example rules_parity ...")
        proc = subprocess.run(
            [cargo, "build", "-p", "vrmify-rules", "--example", "rules_parity"],
            cwd=str(ROOT),
        )
        if proc.returncode != 0:
            print("构建失败")
            return proc.returncode

    with tempfile.TemporaryDirectory(prefix="vrmify_rules_parity_") as tmpdir:
        tmp = Path(tmpdir)
        cases = build_cases(tmp)
        ops = [op for _, op in cases]
        request_path = tmp / "request.json"
        response_path = tmp / "response.json"
        request_path.write_text(json.dumps(ops, ensure_ascii=False), encoding="utf-8")

        proc = subprocess.run(
            [str(binary), str(request_path), str(response_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            print("Rust 对照 CLI 失败（exit %d）：%s" % (proc.returncode, proc.stderr.strip()))
            return 2
        rust_results = json.loads(response_path.read_text(encoding="utf-8"))
        if len(rust_results) != len(cases):
            print("结果数量不符：期望 %d，得到 %d" % (len(cases), len(rust_results)))
            return 2

        failed = 0
        for (label, op), rs in zip(cases, rust_results):
            py = py_handle(op)
            expected = _canonical(op, py)
            actual = _canonical(op, rs)
            if expected == actual:
                print("OK   %s" % label)
            else:
                failed += 1
                print("FAIL %s" % label)
                print("  python: %s" % json.dumps(expected, ensure_ascii=False, sort_keys=True)[:1200])
                print("  rust  : %s" % json.dumps(actual, ensure_ascii=False, sort_keys=True)[:1200])
        print("== %d/%d ok" % (len(cases) - failed, len(cases)))
        return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
