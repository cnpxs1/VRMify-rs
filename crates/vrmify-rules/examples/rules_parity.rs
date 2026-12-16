//! 仅供开发对照的规则 CLI（不作为正式命令）：
//!
//! ```text
//! cargo build -p vrmify-rules --example rules_parity
//! target/debug/examples/rules_parity.exe <请求.json> [输出.json]
//! ```
//!
//! 请求是一个 JSON 数组，每项含 `op` 字段：`default_raw` / `validate` /
//! `merge` / `when` / `snapshot` / `scan` / `sig`。输出与请求等长的结果数组。
//! 配套脚本 `tools/rust_parity/check_rules.py` 用 Python `convert.rules`
//! oracle 生成同类结果并逐项比较。

use std::env;
use std::fs;
use std::path::Path;
use std::process::ExitCode;

use serde_json::{json, Map, Value};
use vrmify_formats::model::{Bone, Material, Model, Morph, Tail};
use vrmify_rules::{
    compute_sig, default_raw, default_ruleset, matches_when, merge_data, resolve, scan_dir,
    validate_overlay, ComboCandidate, Pattern, RuleEntry, RuleSet,
};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("用法：rules_parity <请求.json> [输出.json]");
        return ExitCode::from(2);
    }
    let text = match fs::read_to_string(&args[1]) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("读取请求失败：{e}");
            return ExitCode::from(2);
        }
    };
    let request: Value = match serde_json::from_str(&text) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("请求 JSON 解析失败：{e}");
            return ExitCode::from(2);
        }
    };
    let Some(ops) = request.as_array() else {
        eprintln!("请求顶层应为数组");
        return ExitCode::from(2);
    };
    let mut results: Vec<Value> = Vec::with_capacity(ops.len());
    for op in ops {
        results.push(handle(op));
    }
    let output = serde_json::to_string_pretty(&Value::Array(results)).expect("序列化结果失败");
    if let Some(out_path) = args.get(2) {
        if let Err(e) = fs::write(out_path, output.as_bytes()) {
            eprintln!("写出结果失败：{e}");
            return ExitCode::from(2);
        }
    } else {
        println!("{output}");
    }
    ExitCode::SUCCESS
}

fn handle(op: &Value) -> Value {
    let name = op.get("op").and_then(Value::as_str).unwrap_or("");
    match name {
        "default_raw" => json!({"data": default_raw()}),
        "validate" => {
            let data = op.get("data").cloned().unwrap_or(Value::Null);
            json!({"errors": validate_overlay(&data)})
        }
        "merge" => {
            let base = match op.get("base") {
                Some(Value::String(s)) if s == "default" => default_raw(),
                Some(v) => v.clone(),
                None => Value::Null,
            };
            let overlay = op.get("overlay").cloned().unwrap_or(Value::Null);
            json!({"data": merge_data(&base, &overlay)})
        }
        "when" => {
            let when = op.get("when");
            let model = make_model(op.get("model"));
            let path = op.get("path").and_then(Value::as_str);
            let result = matches_when(when, model.as_ref(), path);
            json!({"result": result})
        }
        "regex" => {
            let pattern = op.get("pattern").and_then(Value::as_str).unwrap_or("");
            let text = op.get("text").and_then(Value::as_str).unwrap_or("");
            let ci = op.get("ci").and_then(Value::as_bool).unwrap_or(false);
            let compiled = if ci {
                Pattern::compile_ci(pattern)
            } else {
                Pattern::compile(pattern)
            };
            match compiled {
                Ok(p) => json!({"result": p.search(text)}),
                Err(e) => json!({"error": e.to_string()}),
            }
        }
        "snapshot" => {
            let spec = op.get("spec").cloned().unwrap_or(Value::Null);
            let model = make_model(op.get("model"));
            let path = op.get("path").and_then(Value::as_str);
            let mut logs: Vec<(Option<String>, String)> = Vec::new();
            let rs = if spec.is_null() {
                default_ruleset()
            } else {
                let mut logger = |msg: &str, tag: Option<&str>| {
                    logs.push((tag.map(str::to_string), msg.to_string()));
                };
                let spec_ref = spec.clone();
                resolve(Some(&spec_ref), model.as_ref(), path, Some(&mut logger))
            };
            json!({"snapshot": snapshot(&rs), "logs": logs})
        }
        "scan" => {
            let dir = op.get("dir").and_then(Value::as_str).unwrap_or("");
            let disabled: Vec<String> = op
                .get("disabled")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_str().map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            let entries = scan_dir(Path::new(dir), &disabled);
            json!({"entries": serde_json::to_value(&entries).unwrap_or(Value::Null)})
        }
        "sig" => {
            let entries_val = op.get("entries").cloned().unwrap_or(Value::Null);
            match serde_json::from_value::<Vec<RuleEntry>>(entries_val) {
                Ok(entries) => json!({"sig": compute_sig(&entries)}),
                Err(e) => json!({"error": e.to_string()}),
            }
        }
        _ => json!({"error": format!("未知操作：{name}")}),
    }
}

/// 从简化模型 JSON 构造 `Model`；只填 `matches_when` 会读取的命名字段。
/// 空对象与 `null` 都对应 Python 的假值模型（返回 `None`）。
fn make_model(v: Option<&Value>) -> Option<Model> {
    let v = v?;
    let obj = v.as_object()?;
    if obj.is_empty() {
        return None;
    }
    let text = |key: &str| {
        obj.get(key)
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string()
    };
    let mut m = Model::new("");
    m.name = text("name");
    m.name_en = text("name_en");
    m.comment = text("comment");
    m.comment_en = text("comment_en");
    if let Some(bones) = obj.get("bones").and_then(Value::as_array) {
        for b in bones {
            m.bones.push(Bone {
                name: b
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                name_en: b
                    .get("name_en")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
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
            });
        }
    }
    if let Some(materials) = obj.get("materials").and_then(Value::as_array) {
        for mat in materials {
            m.materials.push(Material {
                name: mat
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                name_en: mat
                    .get("name_en")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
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
            });
        }
    }
    if let Some(morphs) = obj.get("morphs").and_then(Value::as_array) {
        for mo in morphs {
            m.morphs.push(Morph {
                name: mo
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                name_en: mo
                    .get("name_en")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                panel: 0,
                kind: 0,
                offsets: Vec::new(),
            });
        }
    }
    Some(m)
}

/// RuleSet → 与 Python 脚本 `snapshot()` 相同形状的归一化 JSON。
fn snapshot(rs: &RuleSet) -> Value {
    let combos: Map<String, Value> = rs
        .combos
        .iter()
        .map(|(preset, seq)| {
            let seq_json: Vec<Value> = seq
                .iter()
                .map(|(panel, cands)| {
                    let cands_json: Vec<Value> = cands
                        .iter()
                        .map(|(cand, weight)| {
                            let c = match cand {
                                ComboCandidate::Name(s) => json!(s),
                                ComboCandidate::Names(names) => json!(names),
                            };
                            json!([c, weight])
                        })
                        .collect();
                    json!([panel, cands_json])
                })
                .collect();
            (preset.clone(), Value::Array(seq_json))
        })
        .collect();

    let hl_exact: Vec<String> = {
        let mut v: Vec<String> = rs.hl_exact_mats.iter().cloned().collect();
        v.sort();
        v
    };

    let bone_reparent: Vec<Value> = rs
        .bone_reparent
        .iter()
        .map(|r| {
            json!({
                "match": r.match_re.source(),
                "exclude": r.exclude.as_ref().map(|p| p.source()),
                "to": r.to,
            })
        })
        .collect();

    let mat_overrides: Vec<Value> = rs
        .mat_overrides
        .iter()
        .map(|ov| {
            let mut m = Map::new();
            m.insert("match".into(), json!(ov.match_re.source()));
            m.insert(
                "exclude".into(),
                json!(ov.exclude.as_ref().map(|p| p.source())),
            );
            if let Some(v) = ov.double_sided {
                m.insert("double_sided".into(), json!(v));
            }
            if let Some(v) = &ov.alpha_mode {
                m.insert("alpha_mode".into(), json!(v));
            }
            if let Some(v) = ov.outline {
                m.insert("outline".into(), json!(v));
            }
            if let Some(v) = ov.outline_width_mm {
                m.insert("outline_width_mm".into(), json!(v));
            }
            if let Some(v) = &ov.outline_color {
                m.insert("outline_color".into(), json!(v));
            }
            if let Some(v) = ov.shade_shift {
                m.insert("shade_shift".into(), json!(v));
            }
            if let Some(v) = ov.shade_toony {
                m.insert("shade_toony".into(), json!(v));
            }
            if let Some(v) = ov.shade_scale {
                m.insert("shade_scale".into(), json!(v));
            }
            Value::Object(m)
        })
        .collect();

    let phys_classify: Map<String, Value> = rs
        .phys_classify
        .iter()
        .map(|(k, p)| (k.clone(), json!(p.source())))
        .collect();

    let phys_chain_overrides: Vec<Value> = rs
        .phys_chain_overrides
        .iter()
        .map(|ov| {
            let mut m = Map::new();
            m.insert("match".into(), json!(ov.match_re.source()));
            m.insert(
                "exclude".into(),
                json!(ov.exclude.as_ref().map(|p| p.source())),
            );
            if let Some(v) = ov.enabled {
                m.insert("enabled".into(), json!(v));
            }
            if let Some(v) = ov.collide {
                m.insert("collide".into(), json!(v));
            }
            if let Some(v) = &ov.kind {
                m.insert("kind".into(), json!(v));
            }
            if let Some(v) = ov.pin_roots {
                m.insert("pin_roots".into(), json!(v));
            }
            if let Some(v) = &ov.center {
                m.insert("center".into(), json!(v));
            }
            if let Some(v) = &ov.exclude_collider_roles {
                let mut roles: Vec<String> = v.iter().cloned().collect();
                roles.sort();
                m.insert("exclude_collider_roles".into(), json!(roles));
            }
            for (k, v) in [
                ("omega", ov.omega),
                ("drag", ov.drag),
                ("gravity", ov.gravity),
                ("hit_max", ov.hit_max),
            ] {
                if let Some(v) = v {
                    m.insert(k.into(), json!(v));
                }
            }
            Value::Object(m)
        })
        .collect();

    json!({
        "applied": rs.applied,
        "mmd_to_vrm": rs.mmd_to_vrm,
        "alt_to_vrm": rs.alt_to_vrm,
        "en_prefix_re": rs.en_prefix_re.source(),
        "en_bones": rs.en_bones,
        "en_limbs": rs.en_limbs,
        "en_fingers": rs.en_fingers,
        "bone_reparent": bone_reparent,
        "preset_1_0": rs.preset_1_0,
        "preset_0_x": rs.preset_0_x,
        "preset_cn": rs.preset_cn,
        "combos": combos,
        "hl_off_re": rs.hl_off_re.source(),
        "hl_mat_re": rs.hl_mat_re.source(),
        "hl_hi_re": rs.hl_hi_re.source(),
        "hl_eye_re": rs.hl_eye_re.source(),
        "hl_not_re": rs.hl_not_re.source(),
        "hl_exact_mats": hl_exact,
        "tongue": rs.tongue,
        "prune_dead_alpha0": rs.prune_dead_alpha0,
        "ignore_global_alpha_morph": rs.ignore_global_alpha_morph,
        "outline_width_mm": rs.outline_width_mm,
        "outline_skip_transparent": rs.outline_skip_transparent,
        "mat_overrides": mat_overrides,
        "phys_classify": phys_classify,
        "phys_policies": rs.phys_policies,
        "phys_guards": rs.phys_guards,
        "phys_chain_overrides": phys_chain_overrides,
        "auto_swing_re": rs.auto_swing_re.source(),
        "auto_never_re": rs.auto_never_re.source(),
        "auto_face_re": rs.auto_face_re.source(),
        "auto_hair_re": rs.auto_hair_re.source(),
        "auto_skirt_re": rs.auto_skirt_re.source(),
    })
}
