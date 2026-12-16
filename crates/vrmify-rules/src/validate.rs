//! 规则 JSON 的结构与取值校验（对应 Python `validate_overlay`）。
//!
//! 校验不修改数据；返回的错误消息数组为空表示通过。每条消息的关键词、
//! 字段路径和取值范围都与 Python 版保持同义，便于界面直接展示给用户。

use serde_json::Value;

use crate::constants::*;
use crate::merge::is_list_patch;
use crate::pattern::Pattern;
use crate::util::{is_py_int, is_py_number, py_number, py_repr};

/// 校验单份规则 JSON，返回错误消息列表（空列表表示通过）。
pub fn validate_overlay(data: &Value) -> Vec<String> {
    let mut errors: Vec<String> = Vec::new();
    let Some(root) = data.as_object() else {
        return vec!["顶层必须是 JSON 对象（{...}）".to_string()];
    };

    // ---- version
    if let Some(ver) = root.get("version") {
        if !ver.is_null() && (!is_py_int(ver) || ver.as_i64() != Some(SUPPORTED_VERSION)) {
            errors.push(format!(
                "不支持的规则版本 version={}（当前支持 {}）",
                py_repr(ver),
                SUPPORTED_VERSION
            ));
        }
    }

    // ---- 顶层未知字段
    let unknown = unknown_keys(root.keys().map(String::as_str), TOP_KEYS);
    if !unknown.is_empty() {
        errors.push(format!("未知的顶层字段：{}", unknown.join(", ")));
    }

    // ---- when
    if let Some(when) = root.get("when") {
        if !when.is_null() {
            match when.as_object() {
                None => errors.push("when 应为对象或 null".to_string()),
                Some(wmap) => {
                    let bad = unknown_keys(wmap.keys().map(String::as_str), WHEN_KEYS);
                    if !bad.is_empty() {
                        errors.push(format!("when 包含未知字段：{}", bad.join(", ")));
                    }
                    for (k, v) in wmap {
                        if v.is_null() {
                            continue;
                        }
                        if WHEN_RE_KEYS.contains(&k.as_str()) {
                            check_regex(v, &format!("when.{k}"), &mut errors);
                        } else if WHEN_ALL_KEYS.contains(&k.as_str()) {
                            let ok = v
                                .as_array()
                                .map(|arr| {
                                    !arr.is_empty()
                                        && arr.iter().all(|x| {
                                            x.as_str()
                                                .map(|s| !s.trim().is_empty())
                                                .unwrap_or(false)
                                        })
                                })
                                .unwrap_or(false);
                            if !ok {
                                errors.push(format!("when.{k} 应为非空字符串列表"));
                            }
                        }
                    }
                }
            }
        }
    }

    // ---- bones
    if let Some(bones) = root.get("bones") {
        if !bones.is_null() {
            match bones.as_object() {
                None => errors.push("bones 应为对象".to_string()),
                Some(b) => {
                    let bad = unknown_keys(b.keys().map(String::as_str), BONE_KEYS);
                    if !bad.is_empty() {
                        errors.push(format!("bones 包含未知字段：{}", bad.join(", ")));
                    }
                    for k in BONE_MAP_KEYS {
                        if let Some(v) = b.get(*k) {
                            if !v.is_null() {
                                check_str_map(v, &format!("bones.{k}"), &mut errors);
                            }
                        }
                    }
                    if let Some(v) = b.get("en_prefixes") {
                        if !v.is_null() {
                            validate_list_or_patch(
                                v,
                                "bones.en_prefixes",
                                &mut errors,
                                Some(check_en_prefix),
                            );
                        }
                    }
                    if let Some(v) = b.get("reparent") {
                        if !v.is_null() {
                            validate_list_or_patch(
                                v,
                                "bones.reparent",
                                &mut errors,
                                Some(validate_reparent_item),
                            );
                        }
                    }
                }
            }
        }
    }

    // ---- expressions
    if let Some(expr) = root.get("expressions") {
        if !expr.is_null() {
            match expr.as_object() {
                None => errors.push("expressions 应为对象".to_string()),
                Some(e) => {
                    let bad = unknown_keys(e.keys().map(String::as_str), EXPR_KEYS);
                    if !bad.is_empty() {
                        errors.push(format!("expressions 包含未知字段：{}", bad.join(", ")));
                    }
                    for k in EXPR_MAP_KEYS {
                        if let Some(v) = e.get(*k) {
                            if !v.is_null() {
                                check_str_map(v, &format!("expressions.{k}"), &mut errors);
                            }
                        }
                    }
                    if let Some(combos) = e.get("combos") {
                        if !combos.is_null() {
                            match combos.as_object() {
                                None => errors.push("expressions.combos 应为字典".to_string()),
                                Some(cm) => {
                                    for (preset, parts) in cm {
                                        if !COMBO_PRESETS.contains(&preset.as_str()) {
                                            errors.push(format!(
                                                "expressions.combos 包含不支持的预设：{}（支持：{}）",
                                                preset,
                                                COMBO_PRESETS.join("/")
                                            ));
                                            continue;
                                        }
                                        if parts.is_null() {
                                            continue;
                                        }
                                        let Some(parts_map) = parts.as_object() else {
                                            errors.push(format!(
                                                "expressions.combos.{preset} 应为 {{brow/eye/mouth: [...]}} 对象"
                                            ));
                                            continue;
                                        };
                                        for (pk, pv) in parts_map {
                                            if panel_num(pk).is_none() {
                                                errors.push(format!(
                                                    "expressions.combos.{preset}.{pk} 面板名应为 brow / eye / mouth"
                                                ));
                                                continue;
                                            }
                                            if !pv.is_null() {
                                                validate_list_or_patch(
                                                    pv,
                                                    &format!("expressions.combos.{preset}.{pk}"),
                                                    &mut errors,
                                                    Some(validate_combo_item),
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if let Some(extras) = e.get("extras") {
                        if !extras.is_null() {
                            match extras.as_object() {
                                None => {
                                    errors.push("expressions.extras 应为对象".to_string());
                                }
                                Some(ex) => {
                                    let bad = unknown_keys(
                                        ex.keys().map(String::as_str),
                                        EXPR_EXTRA_KEYS,
                                    );
                                    if !bad.is_empty() {
                                        errors.push(format!(
                                            "expressions.extras 包含未知字段：{}",
                                            bad.join(", ")
                                        ));
                                    }
                                    for k in EXPR_EXTRA_RE_KEYS {
                                        if let Some(v) = ex.get(*k) {
                                            if !v.is_null() {
                                                check_regex(
                                                    v,
                                                    &format!("expressions.extras.{k}"),
                                                    &mut errors,
                                                );
                                            }
                                        }
                                    }
                                    for k in EXPR_EXTRA_LIST_KEYS {
                                        if let Some(v) = ex.get(*k) {
                                            if !v.is_null() {
                                                validate_list_or_patch(
                                                    v,
                                                    &format!("expressions.extras.{k}"),
                                                    &mut errors,
                                                    Some(check_nonempty_str),
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // ---- materials
    if let Some(mats) = root.get("materials") {
        if !mats.is_null() {
            match mats.as_object() {
                None => errors.push("materials 应为对象".to_string()),
                Some(m) => {
                    let bad = unknown_keys(m.keys().map(String::as_str), MAT_KEYS);
                    if !bad.is_empty() {
                        errors.push(format!("materials 包含未知字段：{}", bad.join(", ")));
                    }
                    for k in MAT_BOOL_KEYS {
                        if let Some(v) = m.get(*k) {
                            if !v.is_boolean() {
                                errors.push(format!("materials.{k} 应为布尔值"));
                            }
                        }
                    }
                    if let Some(v) = m.get("outline_width_mm") {
                        if !v.is_null() {
                            check_num(
                                v,
                                0.0,
                                3.0,
                                "materials.outline_width_mm",
                                &mut errors,
                                false,
                            );
                        }
                    }
                    if let Some(v) = m.get("overrides") {
                        if !v.is_null() {
                            validate_list_or_patch(
                                v,
                                "materials.overrides",
                                &mut errors,
                                Some(validate_mat_override),
                            );
                        }
                    }
                }
            }
        }
    }

    // ---- physics
    if let Some(phys) = root.get("physics") {
        if !phys.is_null() {
            match phys.as_object() {
                None => errors.push("physics 应为对象".to_string()),
                Some(p) => {
                    let bad = unknown_keys(p.keys().map(String::as_str), PHYS_KEYS);
                    if !bad.is_empty() {
                        errors.push(format!("physics 包含未知字段：{}", bad.join(", ")));
                    }
                    validate_physics_classify(p.get("classify"), &mut errors);
                    validate_physics_policies(p.get("policies"), &mut errors);
                    validate_physics_guards(p.get("guards"), &mut errors);
                    validate_physics_autophys(p.get("autophys"), &mut errors);
                    if let Some(covs) = p.get("chain_overrides") {
                        if !covs.is_null() {
                            validate_list_or_patch(
                                covs,
                                "physics.chain_overrides",
                                &mut errors,
                                Some(validate_chain_override),
                            );
                        }
                    }
                }
            }
        }
    }

    errors
}

fn validate_physics_classify(v: Option<&Value>, errors: &mut Vec<String>) {
    let Some(cls) = v else { return };
    if cls.is_null() {
        return;
    }
    let Some(cmap) = cls.as_object() else {
        errors.push("physics.classify 应为对象".to_string());
        return;
    };
    let bad = unknown_keys(cmap.keys().map(String::as_str), CLASSIFY_KEYS);
    if !bad.is_empty() {
        errors.push(format!("physics.classify 包含未知字段：{}", bad.join(", ")));
    }
    for (k, val) in cmap {
        if CLASSIFY_KEYS.contains(&k.as_str()) && !val.is_null() {
            check_regex(val, &format!("physics.classify.{k}"), errors);
        }
    }
}

fn validate_physics_policies(v: Option<&Value>, errors: &mut Vec<String>) {
    let Some(pols) = v else { return };
    if pols.is_null() {
        return;
    }
    let Some(pmap) = pols.as_object() else {
        errors.push("physics.policies 应为对象".to_string());
        return;
    };
    for (pname, pval) in pmap {
        if !POLICY_KINDS.contains(&pname.as_str()) {
            errors.push(format!(
                "physics.policies 包含未知类别：{}（支持：{}）",
                pname,
                POLICY_KINDS.join("/")
            ));
            continue;
        }
        if pval.is_null() {
            continue;
        }
        let Some(pfields) = pval.as_object() else {
            errors.push(format!("physics.policies.{pname} 应为对象"));
            continue;
        };
        let allowed = policy_keys();
        let bad = unknown_keys(pfields.keys().map(String::as_str), &allowed);
        if !bad.is_empty() {
            errors.push(format!(
                "physics.policies.{pname} 包含未知字段：{}",
                bad.join(", ")
            ));
        }
        for (fk, fv) in pfields {
            if fk == "collide" {
                if !fv.is_boolean() {
                    errors.push(format!("physics.policies.{pname}.collide 应为布尔值"));
                }
            } else if let Some((lo, hi, allow_none)) = policy_num_range(fk) {
                if fv.is_null() && allow_none {
                    continue;
                }
                let bad_num = !is_py_number(fv)
                    || py_number(fv).map(|x| !(lo <= x && x <= hi)).unwrap_or(true);
                if bad_num {
                    errors.push(format!(
                        "physics.policies.{pname}.{fk} 应在 {}～{} 之间",
                        fmt_range_num(lo),
                        fmt_range_num(hi)
                    ));
                }
            }
        }
    }
}

/// 策略字段集合（`_POLICY_KEYS = _POLICY_NUM_RANGES ∪ {"collide"}`）。
fn policy_keys() -> Vec<&'static str> {
    let mut keys: Vec<&'static str> = POLICY_NUM_RANGES.iter().map(|(k, _, _, _)| *k).collect();
    keys.push("collide");
    keys
}

fn validate_physics_guards(v: Option<&Value>, errors: &mut Vec<String>) {
    let Some(guards) = v else { return };
    if guards.is_null() {
        return;
    }
    let Some(gmap) = guards.as_object() else {
        errors.push("physics.guards 应为对象".to_string());
        return;
    };
    let allowed: Vec<&str> = GUARD_NUM_RANGES
        .iter()
        .map(|(k, _, _, _, _)| *k)
        .chain(GUARD_BOOL_KEYS.iter().copied())
        .chain(std::iter::once("shrink_leg_col_kinds"))
        .collect();
    let bad = unknown_keys(gmap.keys().map(String::as_str), &allowed);
    if !bad.is_empty() {
        errors.push(format!("physics.guards 包含未知字段：{}", bad.join(", ")));
    }
    for (gk, gv) in gmap {
        if let Some((lo, hi, allow_none, must_int)) = guard_num_range(gk) {
            if gv.is_null() && allow_none {
                continue;
            }
            let bad_t = if must_int {
                !is_py_int(gv)
            } else {
                !is_py_number(gv)
            };
            if bad_t || py_number(gv).map(|x| !(lo <= x && x <= hi)).unwrap_or(true) {
                errors.push(format!(
                    "physics.guards.{gk} 应在 {}～{} 之间",
                    fmt_range_num(lo),
                    fmt_range_num(hi)
                ));
            }
        } else if GUARD_BOOL_KEYS.contains(&gk.as_str()) {
            if !gv.is_boolean() {
                errors.push(format!("physics.guards.{gk} 应为布尔值"));
            }
        } else if gk == "shrink_leg_col_kinds" && !gv.is_null() {
            validate_list_or_patch(
                gv,
                "physics.guards.shrink_leg_col_kinds",
                errors,
                Some(check_policy_kind),
            );
        }
    }
}

fn validate_physics_autophys(v: Option<&Value>, errors: &mut Vec<String>) {
    let Some(ap) = v else { return };
    if ap.is_null() {
        return;
    }
    let Some(amap) = ap.as_object() else {
        errors.push("physics.autophys 应为对象".to_string());
        return;
    };
    let bad = unknown_keys(amap.keys().map(String::as_str), AUTOPHYS_KEYS);
    if !bad.is_empty() {
        errors.push(format!("physics.autophys 包含未知字段：{}", bad.join(", ")));
    }
    for (k, val) in amap {
        if AUTOPHYS_KEYS.contains(&k.as_str()) && !val.is_null() {
            check_regex(val, &format!("physics.autophys.{k}"), errors);
        }
    }
}

/// 排序后的未知键（`sorted(set(it) - allowed)`）。
fn unknown_keys<'a, I>(keys: I, allowed: &[&str]) -> Vec<String>
where
    I: Iterator<Item = &'a str>,
{
    let mut bad: Vec<String> = keys
        .filter(|k| !allowed.contains(k))
        .map(str::to_string)
        .collect();
    bad.sort();
    bad
}

fn fmt_range_num(v: f64) -> String {
    // 所有区间端点用 Rust 的 Display 输出都与 Python `%g` 一致（如 20.0 → 20）。
    format!("{v}")
}

fn check_regex(pattern: &Value, where_: &str, errors: &mut Vec<String>) {
    let Some(s) = pattern.as_str() else {
        errors.push(format!("{where_} 应为正则字符串"));
        return;
    };
    if let Err(e) = Pattern::compile(s) {
        errors.push(format!("{where_} 正则语法错误：{e}"));
    }
}

fn check_en_prefix(pattern: &Value, where_: &str, errors: &mut Vec<String>) {
    let Some(s) = pattern.as_str() else {
        errors.push(format!("{where_} 应为非空正则字符串"));
        return;
    };
    if s.is_empty() {
        errors.push(format!("{where_} 应为非空正则字符串"));
        return;
    }
    if let Err(e) = Pattern::compile(s) {
        errors.push(format!("{where_} 正则语法错误：{e}"));
        return;
    }
    let wrapped = format!("^(?:{s})(?=[a-z])");
    if let Err(e) = Pattern::compile(&wrapped) {
        errors.push(format!("{where_} 正则语法错误：{e}"));
    }
}

fn check_nonempty_str(val: &Value, where_: &str, errors: &mut Vec<String>) {
    let ok = val.as_str().map(|s| !s.trim().is_empty()).unwrap_or(false);
    if !ok {
        errors.push(format!("{where_} 应为非空字符串"));
    }
}

fn check_policy_kind(val: &Value, where_: &str, errors: &mut Vec<String>) {
    let ok = val
        .as_str()
        .map(|s| POLICY_KINDS.contains(&s))
        .unwrap_or(false);
    if !ok {
        errors.push(format!(
            "{where_} 应为合法物理类别（{}）",
            POLICY_KINDS.join("/")
        ));
    }
}

fn check_str_map(val: &Value, where_: &str, errors: &mut Vec<String>) {
    let Some(map) = val.as_object() else {
        errors.push(format!("{where_} 应为字典"));
        return;
    };
    for (k, v) in map {
        if !v.is_null() && !v.is_string() {
            errors.push(format!("{where_}.{k} 应为字符串或 null"));
        }
    }
}

fn validate_list_or_patch(
    val: &Value,
    where_: &str,
    errors: &mut Vec<String>,
    elem_check: Option<fn(&Value, &str, &mut Vec<String>)>,
) {
    if let Some(arr) = val.as_array() {
        if let Some(check) = elem_check {
            for (i, it) in arr.iter().enumerate() {
                check(it, &format!("{where_}[{i}]"), errors);
            }
        }
        return;
    }
    if is_list_patch(val) {
        if let Some(map) = val.as_object() {
            for (op, items) in map {
                let Some(arr) = items.as_array() else {
                    errors.push(format!("{where_}.{op} 应为列表"));
                    continue;
                };
                if let Some(check) = elem_check {
                    if op != "remove" {
                        for (i, it) in arr.iter().enumerate() {
                            check(it, &format!("{where_}.{op}[{i}]"), errors);
                        }
                    }
                }
            }
        }
        return;
    }
    errors.push(format!(
        "{where_} 应为列表或 {{append/prepend/remove}} 补丁对象"
    ));
}

fn validate_combo_item(it: &Value, where_: &str, errors: &mut Vec<String>) {
    let Some(arr) = it.as_array() else {
        errors.push(format!("{where_} 应为 [表情名或名列表, 权重]"));
        return;
    };
    if arr.len() != 2 {
        errors.push(format!("{where_} 应为 [表情名或名列表, 权重]"));
        return;
    }
    let cand = &arr[0];
    let w = &arr[1];
    let cand_ok = cand.is_string()
        || cand
            .as_array()
            .map(|names| !names.is_empty() && names.iter().all(Value::is_string))
            .unwrap_or(false);
    if !cand_ok {
        errors.push(format!("{where_}[0] 应为字符串或字符串列表"));
    }
    let weight_ok = is_py_number(w) && py_number(w).map(|x| 0.0 <= x && x <= 2.0).unwrap_or(false);
    if !weight_ok {
        errors.push(format!("{where_}[1] 权重应在 0～2 之间"));
    }
}

fn check_num(
    val: &Value,
    lo: f64,
    hi: f64,
    where_: &str,
    errors: &mut Vec<String>,
    must_int: bool,
) {
    let bad_t = if must_int {
        !is_py_int(val)
    } else {
        !is_py_number(val)
    };
    if bad_t
        || py_number(val)
            .map(|x| !(lo <= x && x <= hi))
            .unwrap_or(true)
    {
        errors.push(format!(
            "{where_} 应在 {}～{} 之间",
            fmt_range_num(lo),
            fmt_range_num(hi)
        ));
    }
}

fn validate_reparent_item(it: &Value, where_: &str, errors: &mut Vec<String>) {
    let Some(obj) = it.as_object() else {
        errors.push(format!("{where_} 应为对象"));
        return;
    };
    let bad = unknown_keys(obj.keys().map(String::as_str), REPARENT_KEYS);
    if !bad.is_empty() {
        errors.push(format!("{where_} 包含未知字段：{}", bad.join(", ")));
    }
    match obj.get("match") {
        Some(m) if m.as_str().map(|s| !s.is_empty()).unwrap_or(false) => {
            check_regex(m, &format!("{where_}.match"), errors);
        }
        _ => errors.push(format!("{where_}.match 应为非空正则字符串")),
    }
    if let Some(ex) = obj.get("exclude") {
        if !ex.is_null() {
            check_regex(ex, &format!("{where_}.exclude"), errors);
        }
    }
    match obj.get("to") {
        Some(to) => check_nonempty_str(to, &format!("{where_}.to"), errors),
        None => errors.push(format!("{where_}.to 应为非空字符串")),
    }
}

fn validate_mat_override(it: &Value, where_: &str, errors: &mut Vec<String>) {
    let Some(obj) = it.as_object() else {
        errors.push(format!("{where_} 应为对象"));
        return;
    };
    let bad = unknown_keys(obj.keys().map(String::as_str), MAT_OV_KEYS);
    if !bad.is_empty() {
        errors.push(format!("{where_} 包含未知字段：{}", bad.join(", ")));
    }
    match obj.get("match") {
        Some(m) if m.as_str().map(|s| !s.is_empty()).unwrap_or(false) => {
            check_regex(m, &format!("{where_}.match"), errors);
        }
        _ => errors.push(format!("{where_}.match 应为非空正则字符串")),
    }
    if let Some(ex) = obj.get("exclude") {
        if !ex.is_null() {
            check_regex(ex, &format!("{where_}.exclude"), errors);
        }
    }
    for bk in ["double_sided", "outline"] {
        if let Some(v) = obj.get(bk) {
            if !v.is_null() && !v.is_boolean() {
                errors.push(format!("{where_}.{bk} 应为布尔值"));
            }
        }
    }
    if let Some(v) = obj.get("alpha_mode") {
        if !v.is_null() {
            let ok = v
                .as_str()
                .map(|s| MAT_ALPHA_MODES.contains(&s))
                .unwrap_or(false);
            if !ok {
                errors.push(format!("{where_}.alpha_mode 应为 OPAQUE / MASK / BLEND"));
            }
        }
    }
    if let Some(v) = obj.get("outline_width_mm") {
        if !v.is_null() {
            check_num(
                v,
                0.0,
                3.0,
                &format!("{where_}.outline_width_mm"),
                errors,
                false,
            );
        }
    }
    if let Some(v) = obj.get("outline_color") {
        if !v.is_null() {
            let ok = v
                .as_array()
                .map(|arr| {
                    arr.len() == 3
                        && arr.iter().all(|x| {
                            is_py_number(x)
                                && py_number(x).map(|f| 0.0 <= f && f <= 1.0).unwrap_or(false)
                        })
                })
                .unwrap_or(false);
            if !ok {
                errors.push(format!(
                    "{where_}.outline_color 应为 3 个 0～1 数值的 RGB 列表"
                ));
            }
        }
    }
    for (k, lo, hi) in [
        ("shade_shift", -1.0, 1.0),
        ("shade_toony", 0.0, 1.0),
        ("shade_scale", 0.0, 1.0),
    ] {
        if let Some(v) = obj.get(k) {
            if !v.is_null() {
                check_num(v, lo, hi, &format!("{where_}.{k}"), errors, false);
            }
        }
    }
}

fn validate_chain_override(it: &Value, where_: &str, errors: &mut Vec<String>) {
    let Some(obj) = it.as_object() else {
        errors.push(format!("{where_} 应为对象"));
        return;
    };
    let bad = unknown_keys(obj.keys().map(String::as_str), CHAIN_OV_KEYS);
    if !bad.is_empty() {
        errors.push(format!("{where_} 包含未知字段：{}", bad.join(", ")));
    }
    match obj.get("match") {
        Some(m) if m.as_str().map(|s| !s.is_empty()).unwrap_or(false) => {
            check_regex(m, &format!("{where_}.match"), errors);
        }
        _ => errors.push(format!("{where_}.match 应为非空正则字符串")),
    }
    if let Some(ex) = obj.get("exclude") {
        if !ex.is_null() {
            check_regex(ex, &format!("{where_}.exclude"), errors);
        }
    }
    for bk in ["enabled", "collide"] {
        if let Some(v) = obj.get(bk) {
            if !v.is_null() && !v.is_boolean() {
                errors.push(format!("{where_}.{bk} 应为布尔值"));
            }
        }
    }
    if let Some(v) = obj.get("kind") {
        if !v.is_null() {
            check_policy_kind(v, &format!("{where_}.kind"), errors);
        }
    }
    if let Some(v) = obj.get("pin_roots") {
        if !v.is_null() {
            check_num(v, 0.0, 8.0, &format!("{where_}.pin_roots"), errors, true);
        }
    }
    if let Some(v) = obj.get("center") {
        if !v.is_null() {
            check_nonempty_str(v, &format!("{where_}.center"), errors);
        }
    }
    if let Some(v) = obj.get("exclude_collider_roles") {
        if !v.is_null() {
            match v.as_array() {
                None => {
                    errors.push(format!("{where_}.exclude_collider_roles 应为列表"));
                }
                Some(roles) => {
                    for (j, r) in roles.iter().enumerate() {
                        let ok = r
                            .as_str()
                            .map(|s| COLLIDER_ROLE_BUCKETS.contains(&s))
                            .unwrap_or(false);
                        if !ok {
                            errors.push(format!(
                                "{where_}.exclude_collider_roles[{j}] 应为 {}",
                                COLLIDER_ROLE_BUCKETS.join("/")
                            ));
                        }
                    }
                }
            }
        }
    }
    for nk in CHAIN_OV_NUM_KEYS {
        if let Some(v) = obj.get(*nk) {
            if !v.is_null() {
                let (lo, hi, _) = policy_num_range(nk).expect("链覆写数值键都有区间定义");
                check_num(v, lo, hi, &format!("{where_}.{nk}"), errors, false);
            }
        }
    }
}
