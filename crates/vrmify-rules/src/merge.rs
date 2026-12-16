//! 规则 JSON 的增量合并。
//!
//! 语义与 Python `merge_data` / `_merge_list` 逐分支对应：
//!
//! * 顶层元信息 `version/name/description/when` 不参与合并；
//! * 开放词典递归合并，`null` 删除键；
//! * 定型结构体的可空字段（`materials.outline_width_mm`、
//!   `physics.guards` 的八个可空护栏、`physics.policies.*.omega_max`）
//!   遇到 `null` 时显式保留为 `null`；
//! * 列表可用 `{"append","prepend","remove"}` 补丁编辑，规则与 Python
//!   一致：先按值删除，再 prepend（去重并提到最前），最后 append（已存在
//!   则跳过）。`remove` 按 Python 相等语义比较（`1 == 1.0`）。

use serde_json::Value;

use crate::constants::{guard_num_range, META_KEYS};
use crate::util::py_eq;

/// 判断某值是否为列表补丁对象：非空字典，且所有键都在
/// `append/prepend/remove` 中。
pub fn is_list_patch(val: &Value) -> bool {
    match val.as_object() {
        Some(map) => {
            !map.is_empty()
                && map
                    .keys()
                    .all(|k| matches!(k.as_str(), "append" | "prepend" | "remove"))
        }
        None => false,
    }
}

/// 可空记录字段判断，对应 Python `_is_nullable_record_field`。
pub fn is_nullable_record_field(path: &[String]) -> bool {
    match path {
        [section, key] if section == "materials" && key == "outline_width_mm" => true,
        [section, sub, key] if section == "physics" && sub == "guards" => guard_num_range(key)
            .map(|(_, _, allow, _)| allow)
            .unwrap_or(false),
        [section, sub, _kind, key]
            if section == "physics" && sub == "policies" && key == "omega_max" =>
        {
            true
        }
        _ => false,
    }
}

/// 列表补丁合并，对应 Python `_merge_list(base, patch)`。
pub fn merge_list(base: &Value, patch: &Value) -> Value {
    // 直接写数组表示整表替换（深拷贝）。
    if let Some(items) = patch.as_array() {
        return Value::Array(items.clone());
    }
    let mut out: Vec<Value> = base.as_array().cloned().unwrap_or_default();
    let Some(patch_map) = patch.as_object() else {
        return Value::Array(out);
    };

    if let Some(rem) = patch_map.get("remove").and_then(Value::as_array) {
        out.retain(|x| !rem.iter().any(|r| py_eq(x, r)));
    }
    if let Some(pre) = patch_map.get("prepend").and_then(Value::as_array) {
        let mut leading: Vec<Value> = Vec::new();
        for x in pre {
            if !leading.iter().any(|y| py_eq(y, x)) {
                leading.push(x.clone());
            }
        }
        let mut merged = leading.clone();
        for x in out {
            if !leading.iter().any(|y| py_eq(y, &x)) {
                merged.push(x);
            }
        }
        out = merged;
    }
    if let Some(app) = patch_map.get("append").and_then(Value::as_array) {
        for x in app {
            if !out.iter().any(|y| py_eq(y, x)) {
                out.push(x.clone());
            }
        }
    }
    Value::Array(out)
}

/// 把 `overlay` 增量合并进 `base`，返回新值且不修改入参。
pub fn merge_data(base: &Value, overlay: &Value) -> Value {
    merge_data_inner(base, overlay, true, &[])
}

fn merge_data_inner(base: &Value, overlay: &Value, top: bool, path: &[String]) -> Value {
    let mut out = base.clone();
    let Some(overlay_map) = overlay.as_object() else {
        return out;
    };
    if !out.is_object() {
        // Python 原版对非字典 base 赋值也会报错；这里保持不崩溃并返回原值。
        return out;
    }

    // 逐键复制 overlay，避免同时持有 out 的不可变借用和可变借用。
    let entries: Vec<(String, Value)> = overlay_map
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    for (k, v) in entries {
        if top && META_KEYS.contains(&k.as_str()) {
            continue;
        }
        let mut child_path = path.to_vec();
        child_path.push(k.clone());

        let out_map = out.as_object_mut().expect("上面已确认 out 是对象");
        if v.is_null() {
            if is_nullable_record_field(&child_path) {
                out_map.insert(k, Value::Null);
            } else {
                out_map.remove(&k);
            }
            continue;
        }

        let existing = out_map.get(&k).cloned();
        match existing {
            Some(old) if old.is_array() && (v.is_array() || is_list_patch(&v)) => {
                out_map.insert(k, merge_list(&old, &v));
            }
            Some(old) if old.is_object() && v.is_object() => {
                out_map.insert(k, merge_data_inner(&old, &v, false, &child_path));
            }
            Some(old) => {
                if is_list_patch(&v) {
                    out_map.insert(k, merge_list(&Value::Array(Vec::new()), &v));
                } else {
                    out_map.insert(k, v.clone());
                }
                // `old` 仅用于判断分支；显式忽略以保留语义痕迹。
                let _ = old;
            }
            None => {
                if is_list_patch(&v) {
                    out_map.insert(k, merge_list(&Value::Array(Vec::new()), &v));
                } else {
                    out_map.insert(k, v.clone());
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn 递归合并_null删除与元信息跳过() {
        let base = json!({
            "version": 1,
            "name": "base",
            "bones": {"mmd_to_vrm": {"头": "head", "左肘": "leftElbow"}, "en_bones": {"name": "head"}},
            "expressions": {"extras": {"tongue": ["a"]}},
        });
        let overlay = json!({
            "version": 1,
            "name": "patch",
            "description": "ignored",
            "when": {"bone_re": "x"},
            "bones": {"mmd_to_vrm": {"头": "HEAD", "左肘": null}},
            "expressions": {"extras": {"tongue": {"append": ["b", "a"]}}},
        });
        let merged = merge_data(&base, &overlay);
        assert_eq!(merged["name"], "base");
        assert!(merged.get("description").is_none());
        assert!(merged.get("when").is_none());
        assert_eq!(merged["bones"]["mmd_to_vrm"]["头"], "HEAD");
        assert!(merged["bones"]["mmd_to_vrm"].get("左肘").is_none());
        assert_eq!(merged["bones"]["en_bones"]["name"], "head");
        assert_eq!(merged["expressions"]["extras"]["tongue"], json!(["a", "b"]));
        // 入参不被修改。
        assert_eq!(base["bones"]["mmd_to_vrm"]["头"], "head");
        assert_eq!(overlay["bones"]["mmd_to_vrm"]["头"], "HEAD");
    }

    #[test]
    fn 列表补丁_remove_prepend_append_语义() {
        let base = json!(["a", "b", "c"]);
        let result = merge_list(
            &base,
            &json!({"remove": ["b"], "prepend": ["x", "x"], "append": ["c", "y", "x"]}),
        );
        assert_eq!(result, json!(["x", "a", "c", "y"]));
        // 整表替换。
        assert_eq!(merge_list(&base, &json!(["z"])), json!(["z"]));
        // 对空表应用补丁。
        assert_eq!(
            merge_list(&json!([]), &json!({"prepend": ["p"], "append": ["a"]})),
            json!(["p", "a"])
        );
        // 数字与布尔按 Python 相等语义去重。
        assert_eq!(
            merge_list(&json!([1, true, 2]), &json!({"remove": [1.0]})),
            json!([2])
        );
        assert_eq!(
            merge_list(&json!([1.0]), &json!({"append": [1]})),
            json!([1.0])
        );
    }

    #[test]
    fn 可空字段写入_null_其他字段_null_删除() {
        let base = json!({
            "materials": {"outline_width_mm": 0.4, "prune_dead_alpha0": true},
            "physics": {
                "policies": {"hair": {"omega_max": 1.1, "drag": 0.6}},
                "guards": {"max_osc_hz": 8.0, "hair_arm_collide": true}
            }
        });
        let patch = json!({
            "materials": {"outline_width_mm": null},
            "physics": {
                "policies": {"hair": {"omega_max": null, "drag": null}},
                "guards": {"max_osc_hz": null, "hair_arm_collide": null}
            }
        });
        let merged = merge_data(&base, &patch);
        assert!(merged["materials"]["outline_width_mm"].is_null());
        assert!(merged["materials"]["prune_dead_alpha0"] == json!(true));
        assert!(merged["physics"]["policies"]["hair"]["omega_max"].is_null());
        assert!(merged["physics"]["policies"]["hair"].get("drag").is_none());
        assert!(merged["physics"]["guards"]["max_osc_hz"].is_null());
        assert!(merged["physics"]["guards"]
            .get("hair_arm_collide")
            .is_none());
    }

    #[test]
    fn 新键直接拷贝且不递归处理_null() {
        let base = json!({"a": 1});
        let patch = json!({"fresh": {"x": null, "y": 2}, "list": {"append": ["z"]}});
        let merged = merge_data(&base, &patch);
        assert!(merged["fresh"]["x"].is_null());
        assert_eq!(merged["fresh"]["y"], 2);
        assert_eq!(merged["list"], json!(["z"]));
    }

    #[test]
    fn 已存在列表与补丁分支判断() {
        let base = json!({"x": [1, 2], "d": {"k": 1}});
        let patch = json!({"x": {"append": [3]}, "d": {"k": 2}});
        let merged = merge_data(&base, &patch);
        assert_eq!(merged["x"], json!([1, 2, 3]));
        assert_eq!(merged["d"]["k"], 2);
        assert_eq!(
            merge_list(&json!([1, 2]), &json!({"remove": [1, 2]})),
            json!([])
        );
        assert!(is_list_patch(&json!({"append": []})));
        assert!(!is_list_patch(&json!({})));
        assert!(!is_list_patch(&json!({"other": []})));
    }
}
