//! VRM 扩展本体：VRM 1.0 的 VRMC_vrm、VRM 0.x 的 VRM
//! （meta / humanoid / firstPerson / lookAt / 表情），移植自 `convert/vrmconv/vrm_ext.py`。

use std::collections::BTreeMap;

use serde_json::{json, Map, Value};

fn look_deg(look: Option<&Value>) -> (f64, f64, f64, f64) {
    let get = |key: &str| -> f64 {
        look.and_then(|v| v.get(key))
            .and_then(|v| v.as_f64())
            .unwrap_or(10.0)
    };
    (
        get("lookLeft"),
        get("lookRight"),
        get("lookDown"),
        get("lookUp"),
    )
}

fn degmap(xr: i64, yr: f64) -> Value {
    json!({
        "curve": [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0],
        "xRange": xr,
        "yRange": yr,
    })
}

fn pick(meta: &Value, key: &str, allowed: &[&str], default: &str) -> Value {
    match meta.get(key).and_then(|v| v.as_str()) {
        Some(s) if allowed.contains(&s) => Value::String(s.to_string()),
        _ => Value::String(default.to_string()),
    }
}

/// 与 Python 的 `x or fallback` 等价：字符串非空、数字非零、数组/对象非空、
/// true 视为真；null/false/空字符串/0/空容器视为假。
fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().map(|x| x != 0.0).unwrap_or(false),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

/// 取 meta 字段的“真值字符串”：缺失、null、空串时返回 fallback。
fn meta_str_or(meta: &Value, key: &str, fallback: &str) -> String {
    match meta.get(key) {
        Some(Value::String(s)) if !s.is_empty() => s.clone(),
        Some(Value::Number(n)) => n.to_string(),
        Some(Value::Bool(true)) => "True".to_string(),
        _ => fallback.to_string(),
    }
}

/// 取 meta 字段的字符串值，缺失/非字符串时返回空串。
fn meta_str(meta: &Value, key: &str) -> String {
    match meta.get(key) {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Number(n)) => n.to_string(),
        Some(Value::Bool(true)) => "True".to_string(),
        _ => String::new(),
    }
}

fn human_bones_map(human: &BTreeMap<String, usize>) -> Value {
    let mut m = Map::new();
    for (k, v) in human {
        m.insert(k.clone(), json!({"node": *v}));
    }
    Value::Object(m)
}

/// 构建 VRM 1.0 的 `VRMC_vrm` 扩展。
///
/// `meta` 是用户给的作者 / 许可等字段；`expr` 至少含 `preset`、`custom`；
/// `mesh_nodes` 是网格节点号；`look` 为 `morphbake.eye_look_range` 的结果或 None。
pub fn build_vrm1(
    meta: &Value,
    title: &str,
    human: &BTreeMap<String, usize>,
    mesh_nodes: &[usize],
    expr: &Value,
    look: Option<&Value>,
) -> Value {
    let author = meta_str(meta, "author");
    let mut root = Map::new();
    root.insert("specVersion".into(), json!("1.0"));
    root.insert(
        "humanoid".into(),
        json!({"humanBones": human_bones_map(human)}),
    );

    let mut m = Map::new();
    m.insert("name".into(), json!(title));
    m.insert("version".into(), json!(meta_str_or(meta, "version", "1")));
    m.insert(
        "authors".into(),
        json!(if author.is_empty() {
            vec!["unknown".to_string()]
        } else {
            vec![author]
        }),
    );
    m.insert(
        "copyrightInformation".into(),
        json!(meta_str(meta, "copyright")),
    );
    m.insert(
        "contactInformation".into(),
        json!(meta_str(meta, "contact")),
    );
    m.insert("thirdPartyLicenses".into(), json!(""));
    m.insert(
        "licenseUrl".into(),
        json!(meta_str_or(
            meta,
            "license_url",
            "https://vrm.dev/licenses/1.0/"
        )),
    );
    m.insert(
        "avatarPermission".into(),
        pick(
            meta,
            "avatar_permission",
            &["onlyAuthor", "onlySeparatelyLicensedPerson", "everyone"],
            "everyone",
        ),
    );
    m.insert("allowExcessivelyViolentUsage".into(), json!(false));
    m.insert("allowExcessivelySexualUsage".into(), json!(false));
    m.insert(
        "commercialUsage".into(),
        pick(
            meta,
            "commercial_usage",
            &["personalNonProfit", "personalProfit", "corporation"],
            "personalNonProfit",
        ),
    );
    m.insert("allowPoliticalOrReligiousUsage".into(), json!(false));
    m.insert("allowAntisocialOrHateUsage".into(), json!(false));
    m.insert(
        "creditNotation".into(),
        pick(
            meta,
            "credit_notation",
            &["required", "unnecessary"],
            "required",
        ),
    );
    m.insert(
        "allowRedistribution".into(),
        json!(truthy(meta.get("allow_redistribution"))),
    );
    m.insert(
        "modification".into(),
        pick(
            meta,
            "modification",
            &[
                "prohibited",
                "allowModification",
                "allowModificationRedistribution",
            ],
            "prohibited",
        ),
    );
    root.insert("meta".into(), Value::Object(m));
    root.insert(
        "firstPerson".into(),
        json!({"meshAnnotations": mesh_nodes.iter().map(|n| json!({"node": n, "type": "auto"})).collect::<Vec<_>>()}),
    );

    let preset = expr.get("preset").filter(|v| truthy(Some(v)));
    let custom = expr.get("custom").filter(|v| truthy(Some(v)));
    if preset.is_some() || custom.is_some() {
        let mut ex = Map::new();
        if let Some(p) = preset {
            ex.insert("preset".into(), p.clone());
        }
        if let Some(c) = custom {
            ex.insert("custom".into(), c.clone());
        }
        root.insert("expressions".into(), Value::Object(ex));
    }
    if human.contains_key("leftEye") || human.contains_key("rightEye") {
        let (left, _right, down, up) = look_deg(look);
        root.insert(
            "lookAt".into(),
            json!({
                "type": "bone",
                "offsetFromHeadBone": [0.0, 0.06, 0.0],
                "rangeMapHorizontalInner": {"inputMaxValue": 90.0, "outputScale": left},
                "rangeMapHorizontalOuter": {"inputMaxValue": 90.0, "outputScale": left},
                "rangeMapVerticalDown": {"inputMaxValue": 90.0, "outputScale": down},
                "rangeMapVerticalUp": {"inputMaxValue": 90.0, "outputScale": up},
            }),
        );
    }
    Value::Object(root)
}

/// 构建 VRM 0.x 的 `VRM` 扩展。
///
/// `material_props` 对应 `MaterialBuilder.props_0x`；
/// `secondary` 是 `springbone_v0.to_secondary` 的结果（没有物理时为 None）。
pub fn build_vrm0(
    meta: &Value,
    title: &str,
    human: &BTreeMap<String, usize>,
    expr: &Value,
    material_props: &Value,
    look: Option<&Value>,
    n_meshes: usize,
    secondary: Option<&Value>,
) -> Value {
    let avatar_permission = meta
        .get("avatar_permission")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let allowed_user_name = match avatar_permission {
        "onlySeparatelyLicensedPerson" => "ExplicitlyLicensedPerson",
        "onlyAuthor" => "OnlyAuthor",
        _ => "Everyone",
    };
    let commercial_usage = meta
        .get("commercial_usage")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let commercial = if commercial_usage == "personalProfit" || commercial_usage == "corporation" {
        "Allow"
    } else {
        "Disallow"
    };
    let license_name =
        if truthy(meta.get("license_url")) || truthy(meta.get("allow_redistribution")) {
            "Other"
        } else {
            "Redistribution_Prohibited"
        };
    let (left, _right, down, up) = look_deg(look);
    let has_eye = human.contains_key("leftEye") || human.contains_key("rightEye");

    let human_bones: Vec<Value> = human
        .iter()
        .map(|(k, v)| json!({"bone": k, "node": *v, "useDefaultValues": true}))
        .collect();
    let mesh_annotations: Vec<Value> = (0..n_meshes)
        .map(|k| json!({"firstPersonFlag": "Auto", "mesh": k}))
        .collect();
    let first_person = json!({
        "firstPersonBone": human.get("head").copied().unwrap_or(0),
        "firstPersonBoneOffset": {"x": 0.0, "y": 0.06, "z": 0.0},
        "meshAnnotations": mesh_annotations,
        "lookAtTypeName": if has_eye { "Bone" } else { "BlendShape" },
        "lookAtHorizontalInner": degmap(90, left),
        "lookAtHorizontalOuter": degmap(90, left),
        "lookAtVerticalDown": degmap(90, down),
        "lookAtVerticalUp": degmap(90, up),
    });

    let secondary = secondary
        .cloned()
        .unwrap_or_else(|| json!({"boneGroups": [], "colliderGroups": []}));
    let blend_groups = expr
        .get("blend_groups")
        .cloned()
        .unwrap_or(Value::Array(vec![]));

    json!({
        "exporterVersion": "VRMify",
        "specVersion": "0.0",
        "meta": {
            "title": title,
            "version": meta_str_or(meta, "version", "1"),
            "author": meta_str(meta, "author"),
            "contactInformation": meta_str(meta, "contact"),
            "reference": "",
            "allowedUserName": allowed_user_name,
            "violentUssageName": "Disallow",
            "sexualUssageName": "Disallow",
            "commercialUssageName": commercial,
            "otherPermissionUrl": "",
            "licenseName": license_name,
            "otherLicenseUrl": meta_str(meta, "license_url"),
        },
        "humanoid": {
            "humanBones": human_bones,
            "armStretch": 0.05, "legStretch": 0.05,
            "upperArmTwist": 0.5, "lowerArmTwist": 0.5,
            "upperLegTwist": 0.5, "lowerLegTwist": 0.5,
            "feetSpacing": 0.0, "hasTranslationDoF": false,
        },
        "firstPerson": first_person,
        "blendShapeMaster": {"blendShapeGroups": blend_groups},
        "secondaryAnimation": secondary,
        "materialProperties": material_props,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vrm1_meta_defaults() {
        let human: BTreeMap<String, usize> = [("head".to_string(), 3), ("hips".to_string(), 1)]
            .into_iter()
            .collect();
        let expr = json!({"preset": {}, "custom": {}});
        let v = build_vrm1(&json!({}), "t", &human, &[9], &expr, None);
        assert_eq!(v["specVersion"], "1.0");
        assert_eq!(v["meta"]["name"], "t");
        assert_eq!(v["meta"]["authors"], json!(["unknown"]));
        assert_eq!(v["meta"]["avatarPermission"], "everyone");
        assert_eq!(v["meta"]["commercialUsage"], "personalNonProfit");
        assert_eq!(v["meta"]["modification"], "prohibited");
        assert_eq!(v["meta"]["version"], "1");
        assert_eq!(v["meta"]["allowRedistribution"], false);
        assert_eq!(v["humanoid"]["humanBones"]["head"]["node"], 3);
        assert_eq!(v["firstPerson"]["meshAnnotations"][0]["type"], "auto");
        assert!(v.get("expressions").is_none());
        assert!(v.get("lookAt").is_none());
    }

    #[test]
    fn vrm1_look_and_meta_pick() {
        let human: BTreeMap<String, usize> = [("leftEye".to_string(), 7)].into_iter().collect();
        let expr = json!({"preset": {"aa": {"morphTargetBinds": []}}, "custom": {}});
        let look = json!({"lookLeft": 12.0, "lookRight": 12.0, "lookDown": 8.0, "lookUp": 9.0});
        let meta = json!({"author": "a", "avatar_permission": "bad", "commercial_usage": "corporation",
                          "allow_redistribution": true, "version": ""});
        let v = build_vrm1(&meta, "T", &human, &[], &expr, Some(&look));
        assert_eq!(v["meta"]["avatarPermission"], "everyone");
        assert_eq!(v["meta"]["commercialUsage"], "corporation");
        assert_eq!(v["meta"]["allowRedistribution"], true);
        assert_eq!(v["meta"]["version"], "1");
        assert_eq!(v["lookAt"]["rangeMapHorizontalInner"]["outputScale"], 12.0);
        assert_eq!(v["lookAt"]["rangeMapVerticalDown"]["outputScale"], 8.0);
        assert_eq!(v["lookAt"]["rangeMapVerticalUp"]["outputScale"], 9.0);
        assert!(v["expressions"]["preset"]["aa"].is_object());
    }

    #[test]
    fn vrm0_defaults() {
        let human: BTreeMap<String, usize> = [("head".to_string(), 2)].into_iter().collect();
        let expr = json!({"blend_groups": [{"name": "a"}]});
        let props = json!([]);
        let v = build_vrm0(&json!({}), "T", &human, &expr, &props, None, 2, None);
        assert_eq!(v["specVersion"], "0.0");
        assert_eq!(v["meta"]["allowedUserName"], "Everyone");
        assert_eq!(v["meta"]["commercialUssageName"], "Disallow");
        assert_eq!(v["meta"]["licenseName"], "Redistribution_Prohibited");
        assert_eq!(v["humanoid"]["humanBones"][0]["bone"], "head");
        assert_eq!(v["firstPerson"]["firstPersonBone"], 2);
        assert_eq!(v["firstPerson"]["lookAtTypeName"], "BlendShape");
        assert_eq!(
            v["firstPerson"]["meshAnnotations"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        assert_eq!(
            v["secondaryAnimation"],
            json!({"boneGroups": [], "colliderGroups": []})
        );
        assert_eq!(v["blendShapeMaster"]["blendShapeGroups"][0]["name"], "a");
        let other = json!({"allow_redistribution": true, "commercial_usage": "personalProfit"});
        let v = build_vrm0(
            &other,
            "T",
            &human,
            &expr,
            &props,
            None,
            0,
            Some(&json!({"x": 1})),
        );
        assert_eq!(v["meta"]["licenseName"], "Other");
        assert_eq!(v["meta"]["commercialUssageName"], "Allow");
        assert_eq!(v["secondaryAnimation"]["x"], 1);
    }
}
