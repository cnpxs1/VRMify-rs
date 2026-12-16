//! 从 Python `tests/test_rules.py` 移植的行为测试（不依赖 Python 运行时）。
//!
//! 覆盖：默认规则不变量、增量合并/可空字段/列表补丁、校验错误用例、
//! 目录坏文件跳过、条件指纹、Phase B 全原语、规则束 spec 形式、
//! 目录扫描、MD5 指纹、示例模板和文档示例。

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use md5::{Digest, Md5};
use serde_json::{json, Value};
use vrmify_formats::model::{Bone, Material, Model, Morph, Tail};
use vrmify_rules::{
    compute_sig, default_raw, default_ruleset, ensure_rules_dir, matches_when, merge_data,
    read_overlay_file, resolve, scan_dir, validate_overlay, ComboCandidate, RuleBundle, RuleEntry,
    RuleSet, EXAMPLE_CONTENT, EXAMPLE_FILENAME,
};

/// 测试专用临时目录：进程退出/用例结束自动清理。
struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let mut p = std::env::temp_dir();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        p.push(format!(
            "vrmify_rules_rs_{tag}_{}_{}_{}",
            std::process::id(),
            nanos,
            COUNTER.fetch_add(1, Ordering::SeqCst)
        ));
        fs::create_dir_all(&p).expect("创建临时目录失败");
        TempDir { path: p }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn write_json(path: &Path, value: &Value) {
    let text = serde_json::to_string_pretty(value).expect("序列化 JSON 失败");
    fs::write(path, text.as_bytes()).expect("写入测试规则文件失败");
}

fn material(name: &str, name_en: &str) -> Material {
    Material {
        name: name.to_string(),
        name_en: name_en.to_string(),
        diffuse: [0.0; 4],
        specular: [0.0; 3],
        shininess: 0.0,
        ambient: [0.0; 3],
        flag: 0,
        edge_color: [0.0; 4],
        edge_size: 0.0,
        tex: -1,
        sph: -1,
        sph_mode: 0,
        toon_flag: 0,
        toon: -1,
        memo: String::new(),
        faces: 0,
    }
}

fn bone(name: &str, name_en: &str) -> Bone {
    Bone {
        name: name.to_string(),
        name_en: name_en.to_string(),
        pos: [0.0; 3],
        parent: -1,
        layer: 0,
        flag: 0,
        tail_kind: 0,
        tail: Tail::Offset([0.0; 3]),
        inherit_rot: None,
        inherit_mov: None,
        fixed_axis: None,
        local_axis: None,
        external: None,
        ik: None,
    }
}

fn morph(name: &str, name_en: &str) -> Morph {
    Morph {
        name: name.to_string(),
        name_en: name_en.to_string(),
        panel: 0,
        kind: 0,
        offsets: Vec::new(),
    }
}

fn named_model(name: &str, name_en: &str, comment: &str, comment_en: &str) -> Model {
    let mut m = Model::new(name);
    m.name_en = name_en.to_string();
    m.comment = comment.to_string();
    m.comment_en = comment_en.to_string();
    m
}

#[test]
fn default_json_is_valid_and_compiles() {
    let raw = default_raw();
    assert!(validate_overlay(&raw).is_empty());
    let rs = default_ruleset();
    // 惊讶组合不张嘴（面板 3 为嘴），避免与口型叠加撑裂。
    let surprised = rs
        .combos
        .get("surprised")
        .expect("默认规则应有 surprised 组合");
    assert!(!surprised.iter().any(|(panel, _)| *panel == 3));
    assert!(!rs.hl_exact_mats.is_empty());
    assert!(rs.hl_exact_mats.contains("hi"));
    assert!(rs.hl_mat_re.is_match("目光"));
    assert_eq!(rs.mmd_to_vrm.get("頭").map(String::as_str), Some("head"));
    assert_eq!(
        rs.mmd_to_vrm.get("左ひじ").map(String::as_str),
        Some("leftLowerArm")
    );
    assert_eq!(rs.prune_dead_alpha0, true);
    assert_eq!(rs.ignore_global_alpha_morph, true);
    assert_eq!(rs.outline_width_mm, None);
    assert_eq!(rs.outline_skip_transparent, false);
    assert_eq!(rs.phys_policies["hair"]["drag"], json!(0.64));
    assert_eq!(
        rs.get_path("physics.policies.hair.drag")
            .and_then(Value::as_f64),
        Some(0.64)
    );
    assert_eq!(rs.get_f64("physics.guards.max_osc_hz"), Some(8.0));
    assert_eq!(rs.get_bool("materials.prune_dead_alpha0"), Some(true));
    assert_eq!(rs.get_str("name"), Some("内置默认规则"));
    assert!(rs.get_path("materials.overrides").unwrap().is_array());
    // 缓存返回同一份默认值；每次 default_raw 都是可独立修改的深拷贝。
    let mut raw2 = default_raw();
    raw2["name"] = json!("改过");
    assert_ne!(default_raw()["name"], json!("改过"));
}

#[test]
fn incremental_dict_and_list_patch_and_null_delete() {
    let base = default_raw();
    let patch = json!({
        "version": 1,
        "name": "测试补丁",
        "bones": {"mmd_to_vrm": {"测试头": "head", "左肘": null}},
        "expressions": {
            "combos": {
                "sad": {
                    "eye": {"prepend": [["新哭眼", 0.75]], "remove": [["垂れ目", 0.6]]},
                }
            },
            "extras": {
                "hide_highlight_exact_mats": {"append": ["custom_hi"]},
            },
        },
        "physics": {"policies": {"hair": {"drag": 0.75, "gravity": 0.04}}},
    });
    assert!(validate_overlay(&patch).is_empty());
    let merged = merge_data(&base, &patch);
    assert_eq!(merged["bones"]["mmd_to_vrm"]["测试头"], "head");
    assert!(merged["bones"]["mmd_to_vrm"].get("左肘").is_none());
    assert_eq!(
        merged["expressions"]["combos"]["sad"]["eye"][0],
        json!(["新哭眼", 0.75])
    );
    assert!(!merged["expressions"]["combos"]["sad"]["eye"]
        .as_array()
        .unwrap()
        .contains(&json!(["垂れ目", 0.6])));
    assert!(merged["expressions"]["extras"]["hide_highlight_exact_mats"]
        .as_array()
        .unwrap()
        .contains(&json!("custom_hi")));
    assert_eq!(merged["physics"]["policies"]["hair"]["drag"], 0.75);
    assert_eq!(
        merged["physics"]["policies"]["hair"]["omega"],
        base["physics"]["policies"]["hair"]["omega"]
    );
    // 顶层元信息不参与合并。
    assert_eq!(merged["name"], base["name"]);

    let gpatch = json!({
        "version": 1,
        "physics": {"guards": {"hit_len_ratio": 0.65, "prune_unreachable_colliders": false}},
    });
    assert!(validate_overlay(&gpatch).is_empty());
    let rs = RuleSet::new(merge_data(&base, &gpatch));
    assert!((rs.get_f64("physics.guards.hit_len_ratio").unwrap() - 0.65).abs() < 1e-12);
    assert_eq!(rs.phys_guards["prune_unreachable_colliders"], json!(false));
}

#[test]
fn validation_catches_errors() {
    let bad_cases = [
        json!("not a dict"),
        json!({"version": 99}),
        json!({"unknown_top_key": 1}),
        json!({"when": {"bone_re": "[unclosed"}}),
        json!({"expressions": {"combos": {"sad": {"nose": [["x", 1.0]]}}}}),
        json!({"expressions": {"extras": {"hide_highlight_mat_re": "(bad"}}}),
        json!({"materials": {"prune_dead_alpha0": "yes"}}),
        json!({"physics": {"policies": {"hair": {"drag": 1.2}}}}),
        json!({"physics": {"guards": {"unknown_guard": 1}}}),
        json!({"physics": {"guards": {"max_osc_hz": 15.0}}}),
        json!({"physics": {"guards": {"bust_max_bones": 1.5}}}),
        json!({"physics": {"guards": {"prune_unreachable_colliders": "yes"}}}),
        json!({"physics": {"guards": {"hair_arm_collide": null}}}),
        json!({"physics": {"guards": {"shrink_leg_col_kinds": [123]}}}),
        json!({"physics": {"guards": {"shrink_leg_col_kinds": ["not_a_kind"]}}}),
        json!({"physics": {"policies": {"unknown_kind": {"drag": 0.5}}}}),
        json!({"physics": {"policies": {"hair": {"unknown_field": 1}}}}),
        json!({"expressions": {"combos": {"bogus_preset": {"eye": [["x", 1.0]]}}}}),
        json!({"expressions": {"extras": {"hide_highlight_exact_mats": [123]}}}),
        json!({"expressions": {"extras": {"tongue": {"append": [null]}}}}),
        json!({"expressions": {"preset_1_0": {"a": 123}}}),
        json!({"bones": {"mmd_to_vrm": {"a": 123}}}),
        json!({"bones": {"en_prefixes": ["(?i)bad_inline_flag"]}}),
        json!({"materials": {"prune_dead_alpha0": null}}),
    ];
    for case in &bad_cases {
        assert!(!validate_overlay(case).is_empty(), "应报错：{case}");
    }
    // 再抽查几条关键消息的关键词，确保不是误报别的原因。
    let errs = validate_overlay(&json!({"version": 99}));
    assert!(errs.iter().any(|e| e.contains("version=99")));
    let errs = validate_overlay(&json!({"unknown_top_key": 1}));
    assert!(errs.iter().any(|e| e.contains("未知的顶层字段")));
    let errs = validate_overlay(&json!({"physics": {"guards": {"max_osc_hz": 15.0}}}));
    assert!(errs.iter().any(|e| e.contains("0.5～14.5")));
    let errs = validate_overlay(&json!({"bones": {"en_prefixes": ["(?i)bad_inline_flag"]}}));
    assert!(errs.iter().any(|e| e.contains("正则语法错误")));
    assert!(validate_overlay(&json!({"version": null})).is_empty());
    assert!(validate_overlay(&json!({})).is_empty());
}

#[test]
fn nullable_guards_prepend_promotion_nested_meta_and_fallback() {
    let base = default_raw();
    let off_patch = json!({
        "version": 1,
        "physics": {
            "policies": {"hair": {"omega_max": null}},
            "guards": {
                "max_osc_hz": null,
                "gravity_rest_budget": null,
                "short_skirt_len": null,
                "short_skirt_omega_max": null,
                "narrow_joint_deg": null,
                "long_chain_joints": null,
                "hair_arm_collide": false,
                "leg_proxy": false,
                "leg_proxy_max": 0.5,
            },
        },
    });
    assert!(validate_overlay(&off_patch).is_empty());
    let merged = merge_data(&base, &off_patch);
    assert!(merged["physics"]["policies"]["hair"]["omega_max"].is_null());
    for key in [
        "max_osc_hz",
        "gravity_rest_budget",
        "short_skirt_len",
        "narrow_joint_deg",
        "long_chain_joints",
    ] {
        assert!(
            merged["physics"]["guards"][key].is_null(),
            "{key} 应保留 null"
        );
    }
    let rs = RuleSet::new(merged);
    assert!(rs.phys_policies["hair"]["omega_max"].is_null());
    assert!(rs.phys_guards["max_osc_hz"].is_null());
    assert!(rs.phys_guards["gravity_rest_budget"].is_null());
    assert!(rs.phys_guards["short_skirt_len"].is_null());
    assert_eq!(rs.phys_guards["hair_arm_collide"], json!(false));
    assert_eq!(rs.phys_guards["leg_proxy"], json!(false));
    assert_eq!(rs.phys_guards["leg_proxy_max"], json!(0.5));

    let promo = json!({
        "version": 1,
        "name": "顶层元信息",
        "bones": {"en_bones": {"name": "head", "version": "neck"}},
        "expressions": {
            "combos": {"sad": {"eye": {"prepend": [["たれ目", 0.6], ["たれ目", 0.6]]}}},
        },
    });
    assert!(validate_overlay(&promo).is_empty());
    let m2 = merge_data(&base, &promo);
    assert_eq!(m2["bones"]["en_bones"]["name"], "head");
    assert_eq!(m2["bones"]["en_bones"]["version"], "neck");
    let sad_eye = m2["expressions"]["combos"]["sad"]["eye"]
        .as_array()
        .unwrap();
    assert_eq!(sad_eye[0], json!(["たれ目", 0.6]));
    assert_eq!(
        sad_eye
            .iter()
            .filter(|x| **x == json!(["たれ目", 0.6]))
            .count(),
        1
    );
    let rs2 = RuleSet::new(m2);
    let seq = rs2.combos.get("sad").expect("应有 sad 组合");
    let (_, cands) = seq
        .iter()
        .find(|(panel, _)| *panel == 2)
        .expect("eye 对应面板 2");
    assert_eq!(cands[0], (ComboCandidate::Name("たれ目".to_string()), 0.6));
    assert_eq!(
        cands
            .iter()
            .filter(|(c, _)| *c == ComboCandidate::Name("たれ目".to_string()))
            .count(),
        1
    );

    // 构造一个“校验通过但编译失败”的条目，验证回退默认 + 警告日志。
    let bad_bundle = RuleBundle::new(vec![RuleEntry {
        file: "corrupt.json".to_string(),
        path: PathBuf::from("corrupt.json"),
        name: "corrupt".to_string(),
        description: String::new(),
        enabled: true,
        ok: true,
        errors: Vec::new(),
        sections: vec!["physics".to_string()],
        conditional: false,
        data: Some(json!({"physics": {"classify": {"bust": "[unclosed_regex"}}})),
    }]);
    let mut logs: Vec<(Option<String>, String)> = Vec::new();
    {
        let mut logger = |msg: &str, tag: Option<&str>| {
            logs.push((tag.map(str::to_string), msg.to_string()));
        };
        let fallback = bad_bundle.resolve_for_model(None, None, Some(&mut logger));
        assert!(fallback.applied.is_empty());
        assert_eq!(
            fallback.phys_classify["bust"].source(),
            default_ruleset().phys_classify["bust"].source()
        );
    }
    assert!(
        logs.iter()
            .any(|(tag, msg)| tag.as_deref() == Some("warn") && msg.contains("回退默认规则")),
        "应有回退警告日志：{logs:?}"
    );
}

#[test]
fn bad_files_skipped_in_dir() {
    let tmp = TempDir::new("badfiles");
    fs::write(tmp.path().join("01_bad_json.json"), b"{broken").unwrap();
    write_json(
        &tmp.path().join("02_bad_re.json"),
        &json!({"version": 1, "physics": {"classify": {"bust": "[oops"}}}),
    );
    write_json(
        &tmp.path().join("03_good.json"),
        &json!({"version": 1, "materials": {"prune_dead_alpha0": false}}),
    );
    let spec = json!({"dir": tmp.path().to_string_lossy(), "disabled": []});
    let mut logs: Vec<(Option<String>, String)> = Vec::new();
    let rs;
    {
        let mut logger = |msg: &str, tag: Option<&str>| {
            logs.push((tag.map(str::to_string), msg.to_string()));
        };
        rs = resolve(Some(&spec), None, None, Some(&mut logger));
    }
    assert!(!rs.prune_dead_alpha0);
    assert_eq!(rs.applied, vec!["03_good.json".to_string()]);
    let warns: Vec<_> = logs
        .iter()
        .filter(|(tag, _)| tag.as_deref() == Some("warn"))
        .collect();
    assert_eq!(warns.len(), 2, "两个坏文件应各产出一条警告：{logs:?}");
    // 至少有一条普通“已应用”日志。
    assert!(logs
        .iter()
        .any(|(tag, msg)| tag.is_none() && msg.contains("已应用 1 个自定义规则")));
}

#[test]
fn conditional_when_fingerprint() {
    let tmp = TempDir::new("when");
    let p = tmp.path().join("special.json");
    write_json(
        &p,
        &json!({
            "version": 1,
            "when": {"bone_re": "SpecialBone", "mat_re": "SpecialMat"},
            "materials": {"prune_dead_alpha0": false},
        }),
    );
    let mut m_hit = Model::new("命中");
    m_hit.bones = vec![bone("SpecialBone_01", "")];
    m_hit.materials = vec![material("SpecialMat", "")];
    let mut m_miss = Model::new("未命中");
    m_miss.bones = vec![bone("SpecialBone_01", "")];
    m_miss.materials = vec![material("OtherMat", "")];

    let spec = json!(p.to_string_lossy());
    let rs_hit = resolve(Some(&spec), Some(&m_hit), None, None);
    let rs_miss = resolve(Some(&spec), Some(&m_miss), None, None);
    assert!(!rs_hit.prune_dead_alpha0);
    assert_eq!(rs_hit.applied, vec!["special.json".to_string()]);
    assert!(rs_miss.prune_dead_alpha0);
    assert!(rs_miss.applied.is_empty());
}

#[test]
fn phase_b_primitives_validation_and_merge() {
    let base = default_raw();
    let good = json!({
        "version": 1,
        "name": "Phase B 全原语",
        "when": {
            "mat_all": ["Face", "Hair"],
            "bone_all": ["左袖_0"],
            "file_re": r"^hero_.*\.pmx$",
        },
        "bones": {
            "reparent": [
                {"match": r"^袖章_", "exclude": r"右", "to": "leftLowerArm"},
            ],
        },
        "materials": {
            "outline_width_mm": 0.4,
            "outline_skip_transparent": true,
            "overrides": [
                {
                    "match": r"^Face$",
                    "double_sided": false,
                    "alpha_mode": "OPAQUE",
                    "outline": false,
                    "shade_shift": 0.15,
                    "shade_toony": 0.2,
                    "shade_scale": 0.95,
                },
                {
                    "match": r"Hair$",
                    "outline": true,
                    "outline_width_mm": 0.25,
                    "outline_color": [0.1, 0.2, 0.3],
                },
            ],
        },
        "physics": {
            "chain_overrides": [
                {"match": r"^邪魔", "enabled": false},
                {
                    "match": r"^左袖_",
                    "pin_roots": 1,
                    "center": "parent",
                    "exclude_collider_roles": ["arm", "hand"],
                    "kind": "ribbon",
                    "collide": true,
                    "omega": 0.8,
                    "drag": 0.72,
                    "gravity": 0.05,
                    "hit_max": 0.02,
                },
            ],
        },
    });
    assert!(validate_overlay(&good).is_empty());
    let m1 = merge_data(&base, &good);
    let rs1 = RuleSet::new(m1.clone());
    assert_eq!(rs1.bone_reparent.len(), 1);
    assert_eq!(rs1.bone_reparent[0].match_re.source(), r"^袖章_");
    assert_eq!(rs1.bone_reparent[0].to, "leftLowerArm");
    assert!(rs1.bone_reparent[0].matches("袖章_01"));
    assert!(!rs1.bone_reparent[0].matches("右袖章"));
    assert_eq!(rs1.outline_width_mm, Some(0.4));
    assert!(rs1.outline_skip_transparent);
    assert_eq!(rs1.mat_overrides.len(), 2);
    let ov0 = &rs1.mat_overrides[0];
    assert_eq!(ov0.match_re.source(), r"^Face$");
    assert_eq!(ov0.double_sided, Some(false));
    assert_eq!(ov0.alpha_mode.as_deref(), Some("OPAQUE"));
    assert_eq!(ov0.outline, Some(false));
    assert_eq!(ov0.outline_width_mm, None);
    assert_eq!(ov0.shade_shift, Some(0.15));
    assert_eq!(ov0.shade_toony, Some(0.2));
    assert_eq!(ov0.shade_scale, Some(0.95));
    assert_eq!(ov0.outline_color, None);
    let ov1 = &rs1.mat_overrides[1];
    assert_eq!(ov1.outline, Some(true));
    assert_eq!(ov1.outline_width_mm, Some(0.25));
    assert_eq!(ov1.outline_color, Some(vec![0.1, 0.2, 0.3]));
    assert!(ov1.matches("Hair"));
    assert_eq!(rs1.phys_chain_overrides.len(), 2);
    let cov0 = &rs1.phys_chain_overrides[0];
    assert_eq!(cov0.enabled, Some(false));
    assert_eq!(cov0.match_re.source(), r"^邪魔");
    let cov1 = &rs1.phys_chain_overrides[1];
    assert_eq!(cov1.pin_roots, Some(1));
    assert_eq!(cov1.center.as_deref(), Some("parent"));
    assert_eq!(
        cov1.exclude_collider_roles
            .as_ref()
            .unwrap()
            .iter()
            .cloned()
            .collect::<BTreeSet<_>>(),
        ["arm".to_string(), "hand".to_string()]
            .into_iter()
            .collect::<BTreeSet<_>>()
    );
    assert_eq!(cov1.kind.as_deref(), Some("ribbon"));
    assert_eq!(cov1.collide, Some(true));
    assert_eq!(cov1.omega, Some(0.8));
    assert_eq!(cov1.drag, Some(0.72));
    assert_eq!(cov1.gravity, Some(0.05));
    assert_eq!(cov1.hit_max, Some(0.02));
    assert!(cov1.matches_names(["左袖_1", "leftSleeve"]));
    assert!(!cov1.matches_names(["other"]));

    // 可空字段 materials.outline_width_mm: null 显式置空；列表支持 append/prepend/remove。
    let patch2 = json!({
        "version": 1,
        "bones": {"reparent": {"append": [{"match": r"^徽章$", "to": "chest"}]}},
        "materials": {"outline_width_mm": null},
        "physics": {"chain_overrides": {"prepend": [{"match": r"^特链", "enabled": false}]}},
    });
    assert!(validate_overlay(&patch2).is_empty());
    let m2 = merge_data(&m1, &patch2);
    assert!(m2["materials"]["outline_width_mm"].is_null());
    let rs2 = RuleSet::new(m2);
    assert_eq!(rs2.outline_width_mm, None);
    assert_eq!(rs2.bone_reparent.len(), 2);
    assert_eq!(rs2.phys_chain_overrides.len(), 3);
    assert_eq!(rs2.phys_chain_overrides[0].match_re.source(), r"^特链");

    let bad_cases = [
        json!({"when": {"mat_all": []}}),
        json!({"when": {"mat_all": [123]}}),
        json!({"when": {"bone_all": [""]}}),
        json!({"when": {"file_re": "[unclosed"}}),
        json!({"when": {"model_hash": "deadbeef"}}),
        json!({"bones": {"reparent": [{"match": "^a"}]}}),
        json!({"bones": {"reparent": [{"match": "[bad", "to": "head"}]}}),
        json!({"bones": {"reparent": [{"match": "^a", "to": "head", "extra": 1}]}}),
        json!({"materials": {"outline_width_mm": 5.0}}),
        json!({"materials": {"outline_skip_transparent": "yes"}}),
        json!({"materials": {"overrides": [{"match": "^a", "alpha_mode": "ADD"}]}}),
        json!({"materials": {"overrides": [{"match": "^a", "outline_color": [0.5, 0.5]}]}}),
        json!({"materials": {"overrides": [{"match": "^a", "outline_color": [1.5, 0.0, 0.0]}]}}),
        json!({"materials": {"overrides": [{"match": "^a", "shade_scale": 1.2}]}}),
        json!({"materials": {"overrides": [{"match": "^a", "outline_width_mm": -0.1}]}}),
        json!({"materials": {"overrides": [{"match": "^a", "double_sided": "no"}]}}),
        json!({"physics": {"chain_overrides": [{"match": "^a", "pin_roots": 1.5}]}}),
        json!({"physics": {"chain_overrides": [{"match": "^a", "pin_roots": 9}]}}),
        json!({"physics": {"chain_overrides": [{"match": "^a", "kind": "unknown"}]}}),
        json!({"physics": {"chain_overrides": [{"match": "^a", "exclude_collider_roles": ["wing"]}]}}),
        json!({"physics": {"chain_overrides": [{"match": "^a", "center": ""}]}}),
        json!({"physics": {"chain_overrides": [{"match": "^a", "drag": 1.1}]}}),
        json!({"physics": {"chain_overrides": [{"match": "^a", "unknown_k": 1}]}}),
    ];
    for case in &bad_cases {
        assert!(!validate_overlay(case).is_empty(), "应报错：{case}");
    }
}

#[test]
fn when_mat_all_bone_all_and_file_re() {
    let when = json!({
        "mat_all": ["face", "hair_en"],
        "bone_all": ["左袖_0", "root_en"],
        "file_re": r"^hero_v\d+\.pmx$",
    });
    let mut m_ok = Model::new("模型");
    m_ok.materials = vec![material("Face", ""), material("髪", "Hair_EN")];
    m_ok.bones = vec![bone("左袖_0", ""), bone("根", "Root_EN")];
    assert!(matches_when(
        Some(&when),
        Some(&m_ok),
        Some(r"C:\models\Hero_v2.pmx")
    ));
    assert!(!matches_when(Some(&when), Some(&m_ok), None));
    assert!(!matches_when(
        Some(&when),
        Some(&m_ok),
        Some(r"C:\hero_v2\other.pmx")
    ));
    let mut m_miss_mat = m_ok.clone();
    m_miss_mat.materials.pop();
    assert!(!matches_when(
        Some(&when),
        Some(&m_miss_mat),
        Some("Hero_v2.pmx")
    ));
    let mut m_miss_bone = m_ok.clone();
    m_miss_bone.bones.pop();
    assert!(!matches_when(
        Some(&when),
        Some(&m_miss_bone),
        Some("Hero_v2.pmx")
    ));

    // 注释/名称与表情条件。
    let mut m = named_model("模型", "Hero model", "测试注释", "sample comment");
    m.bones = vec![bone("センター", "Center"), bone("左袖_0", "LeftSleeve")];
    m.materials = vec![material("Face", ""), material("髪", "Hair_EN")];
    m.morphs = vec![morph("まばたき", "Blink")];
    let when_named = json!({
        "bone_re": "sleeve",
        "mat_re": "hair_en",
        "morph_re": "^blink$",
        "comment_re": "sample\\s+comment",
        "name_re": "hero\\s+model",
    });
    assert!(matches_when(Some(&when_named), Some(&m), None));
    assert!(matches_when(
        Some(&json!({"name_re": "模型"})),
        Some(&m),
        None
    ));
    assert!(!matches_when(
        Some(&json!({"morph_re": "なまえ"})),
        Some(&m),
        None
    ));
    // 无模型时仅 file_re 能单独决定结果。
    assert!(matches_when(
        Some(&json!({"file_re": "hero"})),
        None,
        Some("hero.pmx")
    ));
    assert!(!matches_when(
        Some(&json!({"file_re": "hero", "bone_re": "x"})),
        None,
        Some("hero.pmx")
    ));
}

#[test]
fn spec_forms_scan_sig_and_example_dir() {
    let tmp = TempDir::new("bundle");
    let rules_dir = tmp.path().join("rules");
    fs::create_dir_all(&rules_dir).unwrap();
    write_json(
        &rules_dir.join("a.json"),
        &json!({"version": 1, "materials": {"prune_dead_alpha0": false}}),
    );
    write_json(
        &rules_dir.join("b.json"),
        &json!({"version": 1, "materials": {"outline_width_mm": 0.2}}),
    );
    write_json(
        &rules_dir.join("c_bad.json"),
        &json!({"version": 1, "materials": {"outline_width_mm": 9.0}}),
    );
    write_json(
        &rules_dir.join("ignored.txt"),
        &json!({"version": 1, "materials": {"prune_dead_alpha0": false}}),
    );
    // 带 BOM 的文件应能读取，name 去空白后生效。
    let bom_text = "\u{feff}{\"version\":1,\"name\":\"  BOM 规则  \",\"materials\":{\"outline_skip_transparent\":true}}";
    fs::write(rules_dir.join("d_bom.json"), bom_text.as_bytes()).unwrap();

    let entries = scan_dir(&rules_dir, &[]);
    let files: Vec<&str> = entries.iter().map(|e| e.file.as_str()).collect();
    assert_eq!(files, ["a.json", "b.json", "c_bad.json", "d_bom.json"]);
    assert!(entries.iter().all(|e| e.enabled));
    assert!(entries[0].ok && entries[1].ok && entries[3].ok);
    assert!(!entries[2].ok && !entries[2].errors.is_empty());
    assert_eq!(entries[3].name, "BOM 规则");
    assert_eq!(entries[3].description, "");
    assert_eq!(
        entries[3].sections,
        vec!["materials".to_string()],
        "sections 只列非空段"
    );
    assert_eq!(entries[3].conditional, false);
    assert!(entries[0].data.is_some());
    assert!(entries[2].data.is_none());

    let disabled = vec!["b.json".to_string(), "c_bad.json".to_string()];
    let entries_dis = scan_dir(&rules_dir, &disabled);
    assert_eq!(entries_dis.len(), 4);
    assert!(entries_dis[1].enabled == false);
    assert!(entries_dis[2].enabled == false);
    assert!(entries_dis[0].enabled && entries_dis[3].enabled);

    // 字符串目录 spec。
    let spec_dir = json!(rules_dir.to_string_lossy());
    let mut logs: Vec<(Option<String>, String)> = Vec::new();
    let rs;
    {
        let mut logger = |msg: &str, tag: Option<&str>| {
            logs.push((tag.map(str::to_string), msg.to_string()));
        };
        rs = resolve(Some(&spec_dir), None, None, Some(&mut logger));
    }
    assert_eq!(
        rs.applied,
        vec![
            "a.json".to_string(),
            "b.json".to_string(),
            "d_bom.json".to_string()
        ]
    );
    assert!(!rs.prune_dead_alpha0);
    assert_eq!(rs.outline_width_mm, Some(0.2));
    assert!(rs.outline_skip_transparent);
    assert_eq!(
        logs.iter()
            .filter(|(tag, _)| tag.as_deref() == Some("warn"))
            .count(),
        1
    );

    // 对象 spec：dir + disabled 只影响 dir 内的文件。
    let spec_dir_disabled =
        json!({"dir": rules_dir.to_string_lossy(), "disabled": ["a.json", "d_bom.json"]});
    let rs = resolve(Some(&spec_dir_disabled), None, None, None);
    assert_eq!(rs.applied, vec!["b.json".to_string()]);
    assert!(rs.prune_dead_alpha0);
    assert_eq!(rs.outline_width_mm, Some(0.2));

    // extra 可以是单个路径字符串或路径数组。
    let extra = tmp.path().join("extra.json");
    write_json(
        &extra,
        &json!({"version": 1, "physics": {"policies": {"hair": {"drag": 0.5}}, "guards": {"leg_proxy": false}}}),
    );
    let spec_extra_str = json!({
        "dir": rules_dir.to_string_lossy(),
        "disabled": ["a.json", "b.json", "c_bad.json", "d_bom.json"],
        "extra": extra.to_string_lossy(),
    });
    let rs = resolve(Some(&spec_extra_str), None, None, None);
    assert_eq!(rs.applied, vec!["extra.json".to_string()]);
    assert_eq!(rs.phys_policies["hair"]["drag"], json!(0.5));
    assert_eq!(rs.phys_guards["leg_proxy"], json!(false));
    assert!(rs.prune_dead_alpha0);

    let spec_extra_list = json!({
        "dir": rules_dir.to_string_lossy(),
        "disabled": ["a.json", "b.json", "c_bad.json", "d_bom.json"],
        "extra": [extra.to_string_lossy(), rules_dir.join("a.json").to_string_lossy()],
    });
    let rs = resolve(Some(&spec_extra_list), None, None, None);
    assert_eq!(
        rs.applied,
        vec!["extra.json".to_string(), "a.json".to_string()]
    );
    assert!(!rs.prune_dead_alpha0);
    assert_eq!(rs.phys_policies["hair"]["drag"], json!(0.5));

    // 列表 spec 依次加载文件/目录；不存在的路径生成 enabled=true、ok=false 的条目。
    let missing = tmp.path().join("missing.json");
    let spec_list = json!([
        rules_dir.join("a.json").to_string_lossy(),
        missing.to_string_lossy()
    ]);
    let bundle = RuleBundle::from_spec(Some(&spec_list));
    assert_eq!(bundle.entries.len(), 2);
    assert!(bundle.entries[0].ok && bundle.entries[0].enabled);
    assert!(!bundle.entries[1].ok && bundle.entries[1].enabled);
    assert_eq!(
        bundle.entries[1].errors,
        vec![format!("文件不存在：{}", missing.to_string_lossy())]
    );
    let mut logs: Vec<(Option<String>, String)> = Vec::new();
    let rs;
    {
        let mut logger = |msg: &str, tag: Option<&str>| {
            logs.push((tag.map(str::to_string), msg.to_string()));
        };
        rs = bundle.resolve_for_model(None, None, Some(&mut logger));
    }
    assert_eq!(rs.applied, vec!["a.json".to_string()]);
    assert!(logs.iter().any(|(tag, msg)| {
        tag.as_deref() == Some("warn") && msg.contains("missing.json") && msg.contains("文件不存在")
    }));

    // from_path / from_dir 便捷入口。
    let by_path = RuleBundle::from_path(rules_dir.join("a.json"));
    assert_eq!(
        by_path.resolve(None, None, None).applied,
        vec!["a.json".to_string()]
    );
    let by_dir = RuleBundle::from_dir(&rules_dir, &[]);
    assert_eq!(by_dir.entries.len(), 4);
    let empty_bundle = RuleBundle::from_spec(Some(&json!({})));
    assert!(empty_bundle.entries.is_empty());
    assert_eq!(empty_bundle.sig, compute_sig(&[]));

    // 内容指纹：空列表是 md5("v1") 的前 12 位；与独立计算一致且受启停影响。
    let mut h = Md5::new();
    h.update(b"v1");
    let empty_hex: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(compute_sig(&[]), empty_hex[..12].to_string());

    let mut h = Md5::new();
    h.update(b"v1");
    for it in entries.iter().filter(|e| e.enabled && e.ok) {
        let raw = fs::read(&it.path).unwrap();
        h.update(b"\0");
        h.update(it.file.as_bytes());
        h.update(b"\x01");
        h.update(&raw);
    }
    let expected: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(compute_sig(&entries), expected[..12].to_string());
    assert_eq!(compute_sig(&entries).len(), 12);
    assert_ne!(compute_sig(&entries), compute_sig(&entries_dis));
    // 固定黄金值：md5(b"v1\0a.json\x01{\"version\":1}") 的前 12 位。
    let golden_tmp = TempDir::new("golden");
    let golden_path = golden_tmp.path().join("a.json");
    fs::write(&golden_path, b"{\"version\":1}").unwrap();
    let golden_entry = RuleEntry {
        file: "a.json".to_string(),
        path: golden_path,
        name: "a".to_string(),
        description: String::new(),
        enabled: true,
        ok: true,
        errors: Vec::new(),
        sections: Vec::new(),
        conditional: false,
        data: Some(json!({"version": 1})),
    };
    assert_eq!(compute_sig(&[golden_entry]), "60b487da8580");
    // 未启用或不合法的条目不参与指纹。
    let mut disabled_entry = RuleEntry {
        file: "a.json".to_string(),
        path: golden_tmp.path().join("a.json"),
        name: "a".to_string(),
        description: String::new(),
        enabled: false,
        ok: true,
        errors: Vec::new(),
        sections: Vec::new(),
        conditional: false,
        data: None,
    };
    assert_eq!(compute_sig(&[disabled_entry.clone()]), empty_hex[..12]);
    disabled_entry.enabled = true;
    disabled_entry.ok = false;
    assert_eq!(compute_sig(&[disabled_entry]), empty_hex[..12]);

    // ensure_rules_dir：空目录写入示例；已有 .json 时不写。
    let fresh = tmp.path().join("fresh_rules");
    let ret = ensure_rules_dir(&fresh).expect("创建规则目录");
    assert_eq!(ret, fresh);
    let example_path = fresh.join(EXAMPLE_FILENAME);
    assert!(example_path.is_file());
    let content = fs::read_to_string(&example_path).unwrap();
    assert_eq!(content.replace("\r\n", "\n"), EXAMPLE_CONTENT);
    // 再调用不会覆盖已有内容。
    fs::write(&example_path, b"custom").unwrap();
    ensure_rules_dir(&fresh).unwrap();
    assert_eq!(fs::read(&example_path).unwrap(), b"custom");

    let occupied = tmp.path().join("occupied_rules");
    fs::create_dir_all(&occupied).unwrap();
    fs::write(occupied.join("Some.JSON"), b"{}").unwrap();
    ensure_rules_dir(&occupied).unwrap();
    assert!(!occupied.join(EXAMPLE_FILENAME).exists());

    // read_overlay_file 对 BOM 文件的 stem/trim 行为。
    let info = read_overlay_file(&rules_dir.join("d_bom.json"));
    assert!(info.ok);
    assert_eq!(info.name, "BOM 规则");
    assert_eq!(info.file, "d_bom.json");
    assert!(!info.enabled, "read_overlay_file 本身不决定启用状态");
}

#[test]
fn docs_rules_json_examples_are_valid() {
    let doc_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/rules.md");
    let text = fs::read_to_string(&doc_path).expect("读取 docs/rules.md 失败");
    let mut blocks: Vec<String> = Vec::new();
    let mut rest = text.as_str();
    while let Some(start) = rest.find("```json") {
        let after = &rest[start + "```json".len()..];
        // 跳过语言标记后的换行（兼容 \r\n）。
        let body_start = after.find('\n').map(|i| i + 1).unwrap_or(after.len());
        let body = &after[body_start..];
        let Some(end) = body.find("```") else {
            break;
        };
        blocks.push(body[..end].to_string());
        rest = &body[end + 3..];
    }
    assert!(blocks.len() >= 4, "docs/rules.md 应至少有 4 个 JSON 示例");
    for (i, blk) in blocks.iter().enumerate() {
        let data: Value = serde_json::from_str(blk)
            .unwrap_or_else(|e| panic!("docs/rules.md 第 {} 个 JSON 块解析失败：{e}", i + 1));
        assert_eq!(
            validate_overlay(&data),
            Vec::<String>::new(),
            "docs/rules.md 第 {} 个 JSON 块应通过校验",
            i + 1
        );
    }
}
