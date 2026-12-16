//! 转换好的 VRM 再调整（Tune）：预设表情指定和强度、视线范围、SpringBone
//! 参数、标题、缩略图。移植自 `convert/vrm_edit.py`。
//!
//! 可重复套用：第一次调整时把原始的表情 / 物理 / meta 存进 glTF 根节点的
//! `extras.vrmconv_base`，以后每次都先还原再套用，不会越调越歪；edits 为空就是
//! 还原成转换时的样子。

use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::path::Path;

use serde_json::{json, Map, Value};
use vrmify_formats::vrmio;

use crate::morphbake;

/// VRM 1.0 调整面板的预设顺序（与 Python `PRESETS_1` 一致，18 项）。
pub const PRESETS_1: [&str; 18] = [
    "happy",
    "angry",
    "sad",
    "relaxed",
    "surprised",
    "neutral",
    "aa",
    "ih",
    "ou",
    "ee",
    "oh",
    "blink",
    "blinkLeft",
    "blinkRight",
    "lookUp",
    "lookDown",
    "lookLeft",
    "lookRight",
];

/// VRM 0.x 调整面板的预设顺序。
pub const PRESETS_0: [&str; 17] = [
    "joy",
    "angry",
    "sorrow",
    "fun",
    "neutral",
    "a",
    "i",
    "u",
    "e",
    "o",
    "blink",
    "blink_l",
    "blink_r",
    "lookup",
    "lookdown",
    "lookleft",
    "lookright",
];

pub const BASE_KEY: &str = "vrmconv_base";
/// 1.0 的关节参数默认值（与 Python `SPRING_DEFAULTS` 一致）。
pub const SPRING_DEFAULTS: [(&str, f64); 3] = [
    ("stiffness", 1.0),
    ("gravityPower", 0.0),
    ("dragForce", 0.5),
];

#[derive(Debug, thiserror::Error)]
pub enum EditError {
    #[error("{0}")]
    Message(String),
    #[error("VRM 读写失败：{0}")]
    VrmIo(#[from] vrmio::VrmIoError),
    #[error("文件读写失败：{0}")]
    Io(#[from] std::io::Error),
}

type Result<T> = std::result::Result<T, EditError>;

fn as_obj(v: &Value) -> Option<&Map<String, Value>> {
    v.as_object()
}

/// Python 真值语义。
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

fn uniq(name: &str, used: &BTreeSet<String>) -> String {
    if !used.contains(name) {
        return name.to_string();
    }
    let mut k = 2usize;
    loop {
        let cand = format!("{name}_{k}");
        if !used.contains(&cand) {
            return cand;
        }
        k += 1;
    }
}

/// Python `_num(v, default)`：能转成有限 float 且 |v| < 1e6，否则 default。
fn num(v: Option<&Value>, default: Option<f64>) -> Option<f64> {
    let x = match v {
        Some(Value::Number(n)) => n.as_f64(),
        Some(Value::String(s)) => s.trim().parse::<f64>().ok(),
        Some(Value::Bool(b)) => Some(if *b { 1.0 } else { 0.0 }),
        _ => None,
    };
    match x {
        Some(f) if f.is_finite() && f.abs() < 1e6 => Some(f),
        _ => default,
    }
}

// ------------------------------------------------------------- 基准 --
fn base(g: &mut Value, create: bool) -> Option<Value> {
    if let Some(b) = g.get("extras").and_then(|e| e.get(BASE_KEY)) {
        if !b.is_null() {
            return Some(b.clone());
        }
    }
    if !create {
        return None;
    }
    let ext = g.get("extensions")?.clone();
    let mut b: Value = if ext.get("VRMC_vrm").is_some() {
        let v = &ext["VRMC_vrm"];
        json!({
            "spec": "1.0",
            "expressions": v.get("expressions").cloned().unwrap_or(Value::Null),
            "meta": v.get("meta").cloned().unwrap_or(Value::Null),
            "springBone": ext.get("VRMC_springBone").cloned().unwrap_or(Value::Null),
        })
    } else {
        let v = &ext["VRM"];
        let groups = v
            .get("blendShapeMaster")
            .and_then(|m| m.get("blendShapeGroups"))
            .cloned()
            .unwrap_or_else(|| json!([]));
        json!({
            "spec": "0.x",
            "groups": groups,
            "meta": v.get("meta").cloned().unwrap_or(Value::Null),
        })
    };
    b["thumb"] = Value::Null;
    base_look(&mut b, &ext);
    base_secondary(&mut b, &ext);
    let obj = g.as_object_mut()?;
    let extras = obj.entry("extras").or_insert_with(|| json!({}));
    if !extras.is_object() {
        *extras = json!({});
    }
    extras[BASE_KEY] = b.clone();
    Some(b)
}

fn spec_is_1(b: &Value) -> bool {
    b.get("spec").and_then(Value::as_str) == Some("1.0")
}

const LOOK_1: [(&str, &[&str]); 3] = [
    ("h", &["rangeMapHorizontalInner", "rangeMapHorizontalOuter"]),
    ("down", &["rangeMapVerticalDown"]),
    ("up", &["rangeMapVerticalUp"]),
];
const LOOK_0: [(&str, &[&str]); 3] = [
    ("h", &["lookAtHorizontalInner", "lookAtHorizontalOuter"]),
    ("down", &["lookAtVerticalDown"]),
    ("up", &["lookAtVerticalUp"]),
];
const LOOK_0_KEYS: [&str; 4] = [
    "lookAtHorizontalInner",
    "lookAtHorizontalOuter",
    "lookAtVerticalDown",
    "lookAtVerticalUp",
];

fn base_look(b: &mut Value, ext: &Value) {
    if b.get("look").is_some() {
        return;
    }
    let is1 = spec_is_1(b);
    let vrm = if is1 {
        ext.get("VRMC_vrm")
    } else {
        ext.get("VRM")
    };
    let look = if is1 {
        vrm.and_then(|v| v.get("lookAt"))
            .cloned()
            .unwrap_or(Value::Null)
    } else {
        let mut m = Map::new();
        for k in LOOK_0_KEYS {
            let val = vrm
                .and_then(|v| v.get("firstPerson"))
                .and_then(|f| f.get(k))
                .cloned()
                .unwrap_or(Value::Null);
            m.insert(k.to_string(), val);
        }
        Value::Object(m)
    };
    b["look"] = look;
}

fn base_secondary(b: &mut Value, ext: &Value) {
    if !spec_is_1(b) && b.get("secondary").is_none() {
        let sa = ext
            .get("VRM")
            .and_then(|v| v.get("secondaryAnimation"))
            .cloned()
            .unwrap_or(Value::Null);
        b["secondary"] = sa;
    }
}

fn subtree(nodes: &[Value], roots: &[Value]) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    let mut seen: HashSet<i64> = HashSet::new();
    let mut stack: VecDeque<i64> = VecDeque::new();
    for r in roots {
        if let Some(n) = r.as_i64() {
            stack.push_back(n);
        }
    }
    while let Some(n) = stack.pop_front() {
        if n < 0 || n as usize >= nodes.len() || seen.contains(&n) {
            continue;
        }
        seen.insert(n);
        out.push(json!(n));
        if let Some(children) = nodes[n as usize].get("children").and_then(Value::as_array) {
            for c in children.iter().rev() {
                if let Some(ci) = c.as_i64() {
                    stack.push_front(ci);
                }
            }
        }
    }
    out
}

/// 基准里的视线最大转角 → `{"h","down","up"}`，没有视线设置时 None。
fn look_deg(b: &Value) -> Option<Value> {
    let is1 = spec_is_1(b);
    let look = b.get("look").and_then(as_obj);
    let table: &[(&str, &[&str])] = if is1 { &LOOK_1 } else { &LOOK_0 };
    let mut out = Map::new();
    for (k, names) in table {
        let m = look?.get(names[0])?;
        if !truthy(Some(m)) {
            return None;
        }
        let v = if is1 {
            m.get("outputScale").cloned().unwrap_or(Value::Null)
        } else {
            m.get("yRange").cloned().unwrap_or(Value::Null)
        };
        out.insert(k.to_string(), v);
    }
    Some(Value::Object(out))
}

// --------------------------------------------------- 表情来源 / 物理链 key --
fn sources_1(expressions: Option<&Value>) -> (Map<String, Value>, Map<String, Value>) {
    let mut pool: Map<String, Value> = Map::new();
    let mut assign: Map<String, Value> = Map::new();
    if let Some(exp) = expressions {
        if let Some(preset) = exp.get("preset").and_then(Value::as_object) {
            for (p, obj) in preset {
                let src = obj
                    .get("extras")
                    .and_then(|e| e.get("source"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string);
                let mut sid = src.unwrap_or_else(|| format!("@{p}"));
                if pool.contains_key(&sid) {
                    sid = format!("@{p}");
                }
                pool.insert(sid.clone(), obj.clone());
                assign.insert(p.clone(), Value::String(sid));
            }
        }
        if let Some(custom) = exp.get("custom").and_then(Value::as_object) {
            for (name, obj) in custom {
                let used: BTreeSet<String> = pool.keys().cloned().collect();
                let key = uniq(name, &used);
                pool.insert(key, obj.clone());
            }
        }
    }
    (pool, assign)
}

fn sources_0(groups: &[Value]) -> (Map<String, Value>, Map<String, Value>) {
    let mut pool: Map<String, Value> = Map::new();
    let mut assign: Map<String, Value> = Map::new();
    let presets0: HashSet<&str> = PRESETS_0.iter().copied().collect();
    for gr in groups {
        let used: BTreeSet<String> = pool.keys().cloned().collect();
        let nm = gr
            .get("name")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("expression");
        let sid = uniq(nm, &used);
        pool.insert(sid.clone(), gr.clone());
        let p = match gr.get("presetName") {
            Some(Value::String(s)) if !s.is_empty() => s.to_lowercase(),
            _ => "unknown".to_string(),
        };
        if presets0.contains(p.as_str()) && !assign.contains_key(&p) {
            assign.insert(p, Value::String(sid));
        }
    }
    (pool, assign)
}

fn chain_keys(springs: &[Value]) -> Vec<String> {
    let mut used: BTreeSet<String> = BTreeSet::new();
    let mut keys = Vec::with_capacity(springs.len());
    for (i, sp) in springs.iter().enumerate() {
        let nm = sp
            .get("name")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("spring{i}"));
        let k = uniq(&nm, &used);
        used.insert(k.clone());
        keys.push(k);
    }
    keys
}

fn group_keys(groups: &[Value]) -> Vec<String> {
    let mut used: BTreeSet<String> = BTreeSet::new();
    let mut keys = Vec::with_capacity(groups.len());
    for (i, g) in groups.iter().enumerate() {
        let nm = g
            .get("comment")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("spring{i}"));
        let k = uniq(&nm, &used);
        used.insert(k.clone());
        keys.push(k);
    }
    keys
}

fn label(sid: &str) -> &str {
    sid.strip_prefix('@').unwrap_or(sid)
}

// -------------------------------------------------------------- describe --
/// → 界面要的信息（按转换时的原始值，不含已套用的调整）。
pub fn describe(path: &Path) -> Result<Value> {
    let mut g = vrmio::read_glb_json(path)?;
    let ext = g.get("extensions").cloned().unwrap_or_else(|| json!({}));
    if ext.get("VRMC_vrm").is_none() && ext.get("VRM").is_none() {
        return Err(EditError::Message("不是 VRM 文件".to_string()));
    }
    let mut b =
        base(&mut g, true).ok_or_else(|| EditError::Message("不是 VRM 文件".to_string()))?;
    let is1 = spec_is_1(&b);
    let mut out = Map::new();
    out.insert("spec".into(), b.get("spec").cloned().unwrap_or(Value::Null));
    let mut springs: Vec<Value> = Vec::new();
    let (pool, assign): (Map<String, Value>, Map<String, Value>);
    if is1 {
        let (p, a) = sources_1(b.get("expressions"));
        pool = p;
        assign = a;
        out.insert(
            "presets".into(),
            Value::Array(PRESETS_1.iter().map(|s| json!(s)).collect()),
        );
        out.insert(
            "title".into(),
            b.get("meta")
                .and_then(|m| m.get("name"))
                .cloned()
                .unwrap_or_else(|| json!("")),
        );
        let sb = b.get("springBone").cloned().unwrap_or_else(|| json!({}));
        let arr = sb
            .get("springs")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        for (k, sp) in chain_keys(&arr).into_iter().zip(arr.iter()) {
            let mut joints: Vec<Value> = Vec::new();
            for j in sp
                .get("joints")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default()
            {
                let mut jm = Map::new();
                jm.insert("node".into(), j.get("node").cloned().unwrap_or(Value::Null));
                for (f, d) in SPRING_DEFAULTS {
                    jm.insert(f.into(), j.get(f).cloned().unwrap_or_else(|| json!(d)));
                }
                joints.push(Value::Object(jm));
            }
            let name = sp
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| k.clone());
            springs.push(json!({"key": k, "name": name, "joints": joints}));
        }
    } else {
        let groups_arr = b
            .get("groups")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let (p, a) = sources_0(&groups_arr);
        pool = p;
        assign = a;
        out.insert(
            "presets".into(),
            Value::Array(PRESETS_0.iter().map(|s| json!(s)).collect()),
        );
        out.insert(
            "title".into(),
            b.get("meta")
                .and_then(|m| m.get("title"))
                .cloned()
                .unwrap_or_else(|| json!("")),
        );
        let vrm = ext.get("VRM").cloned().unwrap_or_else(|| json!({}));
        base_secondary(&mut b, &ext);
        let groups = b
            .get("secondary")
            .and_then(|s| s.get("boneGroups"))
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let nodes = g
            .get("nodes")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        for (k, grp) in group_keys(&groups).into_iter().zip(groups.iter()) {
            let st = grp.get("stiffiness").and_then(Value::as_f64).unwrap_or(1.0);
            let gp = grp
                .get("gravityPower")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            let dr = grp.get("dragForce").and_then(Value::as_f64).unwrap_or(0.5);
            let roots = grp
                .get("bones")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let joints: Vec<Value> = subtree(&nodes, &roots)
                .into_iter()
                .map(|n| json!({"node": n, "stiffness": st, "gravityPower": gp, "dragForce": dr}))
                .collect();
            let name = grp
                .get("comment")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| k.clone());
            springs.push(json!({"key": k, "name": name, "joints": joints}));
        }
        let _ = vrm;
    }
    out.insert("springs".into(), Value::Array(springs));
    let expressions_list: Vec<Value> = pool
        .keys()
        .map(|sid| json!({"id": sid, "label": label(sid)}))
        .collect();
    out.insert("expressions".into(), Value::Array(expressions_list));
    out.insert("assign".into(), Value::Object(assign));
    // 兼容：补记基准里还没有的 look
    let mut b2 = b.clone();
    let ext_for_look = ext.clone();
    base_look(&mut b2, &ext_for_look);
    out.insert("look".into(), look_deg(&b2).unwrap_or(Value::Null));
    Ok(Value::Object(out))
}

// -------------------------------------------------------------- 应用表情 --
fn apply_expr_1(vrm: &mut Value, base_expr: Option<&Value>, edits: Option<&Value>) {
    let (pool, mut assign) = sources_1(base_expr);
    if let Some(ev) = edits.and_then(as_obj) {
        for (p, sid) in ev {
            if PRESETS_1.contains(&p.as_str()) {
                if !truthy(Some(sid)) {
                    assign.remove(p);
                } else if let Some(s) = sid.as_str() {
                    if pool.contains_key(s) {
                        assign.insert(p.clone(), Value::String(s.to_string()));
                    }
                }
            }
        }
    }
    let used: HashSet<String> = assign
        .values()
        .filter_map(|v| v.as_str().map(str::to_string))
        .collect();
    let mut preset = Map::new();
    for p in PRESETS_1 {
        if let Some(Value::String(sid)) = assign.get(p) {
            if let Some(obj0) = pool.get(sid) {
                let mut obj = obj0.clone();
                if sid.starts_with('@') {
                    if let Some(m) = obj.as_object_mut() {
                        m.remove("extras");
                    }
                } else {
                    let extras = obj
                        .as_object_mut()
                        .unwrap()
                        .entry("extras")
                        .or_insert_with(|| json!({}));
                    if let Some(m) = extras.as_object_mut() {
                        m.insert("source".into(), Value::String(sid.clone()));
                    }
                }
                preset.insert(p.to_string(), obj);
            }
        }
    }
    let mut custom = Map::new();
    let mut used_names: BTreeSet<String> = PRESETS_1
        .iter()
        .map(|s| s.to_string())
        .chain(custom.keys().cloned())
        .collect();
    for (sid, obj0) in &pool {
        if used.contains(sid) {
            continue;
        }
        let mut obj = obj0.clone();
        if let Some(m) = obj.as_object_mut() {
            m.remove("extras");
        }
        let base_name = if !sid.starts_with('@') {
            label(sid).to_string()
        } else {
            format!("orig_{}", &sid[1..])
        };
        let name = uniq(&base_name, &used_names);
        used_names.insert(name.clone());
        custom.insert(name, obj);
    }
    let mut expressions = Map::new();
    if !preset.is_empty() {
        expressions.insert("preset".into(), Value::Object(preset));
    }
    if !custom.is_empty() {
        expressions.insert("custom".into(), Value::Object(custom));
    }
    let obj = vrm.as_object_mut().unwrap();
    if expressions.is_empty() {
        obj.remove("expressions");
    } else {
        obj.insert("expressions".into(), Value::Object(expressions));
    }
}

fn apply_expr_0(vrm: &mut Value, base_groups: &[Value], edits: Option<&Value>) {
    let (pool, mut assign) = sources_0(base_groups);
    let presets0: HashSet<&str> = PRESETS_0.iter().copied().collect();
    if let Some(ev) = edits.and_then(as_obj) {
        for (p, sid) in ev {
            if presets0.contains(p.as_str()) {
                if !truthy(Some(sid)) {
                    assign.remove(p);
                } else if let Some(s) = sid.as_str() {
                    if pool.contains_key(s) {
                        assign.insert(p.clone(), Value::String(s.to_string()));
                    }
                }
            }
        }
    }
    let mut by_sid: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (p, sidv) in &assign {
        if let Some(sid) = sidv.as_str() {
            by_sid.entry(sid.to_string()).or_default().push(p.clone());
        }
    }
    let mut groups: Vec<Value> = Vec::new();
    for (sid, gr) in &pool {
        let ps: Vec<String> = by_sid
            .get(sid)
            .cloned()
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| vec!["unknown".to_string()]);
        for (k, p) in ps.iter().enumerate() {
            let mut ng = gr.clone();
            ng["presetName"] = Value::String(p.clone());
            if k > 0 {
                let base = ng
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .unwrap_or(sid);
                ng["name"] = Value::String(format!("{base}_{p}"));
            }
            groups.push(ng);
        }
    }
    let obj = vrm.as_object_mut().unwrap();
    let bsm = obj.entry("blendShapeMaster").or_insert_with(|| json!({}));
    if let Some(m) = bsm.as_object_mut() {
        m.insert("blendShapeGroups".into(), Value::Array(groups));
    }
}

fn apply_intensity(vrm: &mut Value, is1: bool, edits: Option<&Value>) {
    let Some(ev) = edits.and_then(as_obj) else {
        return;
    };
    for (p, fv) in ev {
        let f = num(Some(fv), Some(1.0)).unwrap_or(1.0);
        if f == 1.0 {
            continue;
        }
        let f = f.max(0.0);
        if is1 {
            let Some(obj) = vrm
                .get_mut("expressions")
                .and_then(|e| e.get_mut("preset"))
                .and_then(|e| e.get_mut(p))
            else {
                continue;
            };
            if let Some(binds) = obj
                .get_mut("morphTargetBinds")
                .and_then(Value::as_array_mut)
            {
                for bd in binds {
                    if let Some(w) = bd.get("weight").and_then(Value::as_f64) {
                        bd["weight"] = json!(crate::materials::round_digits((w * f).min(1.0), 4));
                    }
                }
            }
        } else {
            let Some(groups) = vrm
                .get_mut("blendShapeMaster")
                .and_then(|m| m.get_mut("blendShapeGroups"))
                .and_then(Value::as_array_mut)
            else {
                continue;
            };
            for gr in groups {
                if gr.get("presetName").and_then(Value::as_str) == Some(p.as_str()) {
                    if let Some(binds) = gr.get_mut("binds").and_then(Value::as_array_mut) {
                        for bd in binds {
                            if let Some(w) = bd.get("weight").and_then(Value::as_f64) {
                                bd["weight"] =
                                    json!(crate::materials::round_digits((w * f).min(100.0), 2));
                            }
                        }
                    }
                }
            }
        }
    }
}

// --------------------------------------------------------------- 视线 --
fn apply_look(vrm: &mut Value, b: &Value, edits: Option<&Value>, g: Option<&Value>) {
    let is1 = spec_is_1(b);
    if is1 {
        if let Some(look) = b.get("look") {
            if !look.is_null() {
                vrm["lookAt"] = look.clone();
            }
        }
    } else if let Some(look) = b.get("look").and_then(Value::as_object) {
        for (k, m) in look {
            if !m.is_null() {
                let fp = vrm
                    .as_object_mut()
                    .unwrap()
                    .entry("firstPerson")
                    .or_insert_with(|| json!({}));
                if let Some(o) = fp.as_object_mut() {
                    o.insert(k.clone(), m.clone());
                }
            }
        }
    }
    if !truthy(edits) || look_deg(b).is_none() {
        return;
    }
    let edits = edits.unwrap();
    let table = if is1 { &LOOK_1 } else { &LOOK_0 };
    for (k, names) in table {
        let deg0 = num(edits.get(*k), None);
        let Some(deg0) = deg0 else { continue };
        let deg = deg0.clamp(0.0, 90.0);
        if is1 {
            let Some(target) = vrm.get_mut("lookAt") else {
                continue;
            };
            for n in names.iter() {
                if let Some(m) = target.get_mut(*n).and_then(Value::as_object_mut) {
                    m.insert("outputScale".into(), json!(deg));
                }
            }
        } else {
            let Some(target) = vrm.get_mut("firstPerson") else {
                continue;
            };
            for n in names.iter() {
                if let Some(m) = target.get_mut(*n).and_then(Value::as_object_mut) {
                    m.insert("yRange".into(), json!(deg));
                }
            }
        }
    }
    if let Some(g) = g {
        gaze_weights(g, vrm, is1, edits);
    }
}

fn target_name(g: &Value, bind: &Value, is1: bool) -> Option<String> {
    let mesh = if is1 {
        let node = bind.get("node")?.as_u64()? as usize;
        g.get("nodes")?.get(node)?.get("mesh")?.as_u64()? as usize
    } else {
        bind.get("mesh")?.as_u64()? as usize
    };
    let names = g
        .get("meshes")?
        .get(mesh)?
        .get("extras")?
        .get("targetNames")?
        .as_array()?;
    let idx = bind.get("index")?.as_u64()? as usize;
    names.get(idx)?.as_str().map(str::to_string)
}

fn gaze_weights(g: &Value, vrm: &mut Value, is1: bool, edits: &Value) {
    let depth: HashSet<&str> = morphbake::GAZE_DEPTH.iter().map(|(_, n)| *n).collect();
    for (p, key) in morphbake::GAZE_KEY {
        let Some(deg) = num(edits.get(key), None) else {
            continue;
        };
        let axis = if key == "h" { "h" } else { "v" };
        let (wt, wd) = morphbake::gaze_weights(deg, axis);
        if is1 {
            let Some(obj) = vrm
                .get_mut("expressions")
                .and_then(|e| e.get_mut("preset"))
                .and_then(|e| e.get_mut(p))
            else {
                continue;
            };
            let src_ok = obj
                .get("extras")
                .and_then(|e| e.get("source"))
                .and_then(Value::as_str)
                == Some(p);
            if !src_ok {
                continue;
            }
            let Some(binds) = obj.get("morphTargetBinds").and_then(Value::as_array) else {
                continue;
            };
            let names: Option<Vec<String>> =
                binds.iter().map(|bd| target_name(g, bd, true)).collect();
            let Some(names) = names else { continue };
            let uniq_names: HashSet<&String> = names.iter().collect();
            if names.len() != 2
                || uniq_names.len() != 2
                || !names.iter().any(|n| depth.contains(n.as_str()))
            {
                continue;
            }
            let mut weights: Vec<f64> = Vec::new();
            for n in &names {
                weights.push(if depth.contains(n.as_str()) { wd } else { wt });
            }
            if let Some(binds_mut) = vrm
                .get_mut("expressions")
                .and_then(|e| e.get_mut("preset"))
                .and_then(|e| e.get_mut(p))
                .and_then(|o| o.get_mut("morphTargetBinds"))
                .and_then(Value::as_array_mut)
            {
                for (bd, w) in binds_mut.iter_mut().zip(weights) {
                    if let Some(bd) = bd.as_object_mut() {
                        bd.insert("weight".into(), json!(crate::materials::round_digits(w, 6)));
                    }
                }
            }
        } else {
            let Some(groups) = vrm
                .get_mut("blendShapeMaster")
                .and_then(|m| m.get_mut("blendShapeGroups"))
                .and_then(Value::as_array_mut)
            else {
                continue;
            };
            for gr in groups {
                let is_match = gr.get("name").and_then(Value::as_str) == Some(p)
                    && gr.get("presetName").and_then(Value::as_str)
                        == Some(p.to_lowercase().as_str());
                if !is_match {
                    continue;
                }
                let names: Option<Vec<String>> = gr
                    .get("binds")
                    .and_then(Value::as_array)
                    .map(|binds| binds.iter().map(|bd| target_name(g, bd, false)).collect())
                    .unwrap_or(Some(vec![]));
                let Some(names) = names else { continue };
                let uniq_names: HashSet<&String> = names.iter().collect();
                if names.is_empty()
                    || names.len() != 2
                    || uniq_names.len() != 2
                    || !names.iter().any(|n| depth.contains(n.as_str()))
                {
                    continue;
                }
                let weights: Vec<f64> = names
                    .iter()
                    .map(|n| {
                        if depth.contains(n.as_str()) {
                            wd * 100.0
                        } else {
                            wt * 100.0
                        }
                    })
                    .collect();
                if let Some(binds) = gr.get_mut("binds").and_then(Value::as_array_mut) {
                    for (bd, w) in binds.iter_mut().zip(weights) {
                        if let Some(o) = bd.as_object_mut() {
                            o.insert("weight".into(), json!(crate::materials::round_digits(w, 6)));
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------- 物理 --
fn apply_spring(g: &mut Value, base_sb: Option<&Value>, edits: Option<&Value>) {
    let Some(base_sb) = base_sb else { return };
    if base_sb.is_null() {
        return;
    }
    let mut sb = base_sb.clone();
    if truthy(edits) {
        let edits = edits.unwrap();
        let gs = num(edits.get("stiffness"), Some(1.0)).unwrap_or(1.0);
        let gd = num(edits.get("drag"), Some(1.0)).unwrap_or(1.0);
        let gg = num(edits.get("gravity"), Some(0.0)).unwrap_or(0.0);
        let chains = edits
            .get("chains")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        let springs = sb
            .get("springs")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let keys = chain_keys(&springs);
        let mut out_springs = Vec::new();
        for (k, mut sp) in keys.into_iter().zip(springs.into_iter()) {
            let c = chains.get(&k).and_then(Value::as_object);
            if c.map(|c| truthy(c.get("off"))).unwrap_or(false) {
                continue;
            }
            let cs = num(c.and_then(|c| c.get("stiffness")), Some(1.0)).unwrap_or(1.0);
            let cg = num(c.and_then(|c| c.get("gravity")), Some(0.0)).unwrap_or(0.0);
            if let Some(joints) = sp.get_mut("joints").and_then(Value::as_array_mut) {
                for j in joints {
                    let st = j.get("stiffness").and_then(Value::as_f64).unwrap_or(1.0);
                    let gp = j.get("gravityPower").and_then(Value::as_f64).unwrap_or(0.0);
                    let dr = j.get("dragForce").and_then(Value::as_f64).unwrap_or(0.5);
                    if let Some(o) = j.as_object_mut() {
                        o.insert(
                            "stiffness".into(),
                            json!(crate::materials::round_digits((st * gs * cs).max(0.0), 4)),
                        );
                        o.insert(
                            "gravityPower".into(),
                            json!(crate::materials::round_digits((gp + gg + cg).max(0.0), 4)),
                        );
                        o.insert(
                            "dragForce".into(),
                            json!(crate::materials::round_digits((dr * gd).clamp(0.0, 1.0), 4)),
                        );
                    }
                }
            }
            out_springs.push(sp);
        }
        sb["springs"] = Value::Array(out_springs);
    }
    let non_empty = sb
        .get("springs")
        .and_then(Value::as_array)
        .map(|a| !a.is_empty())
        .unwrap_or(false);
    {
        let obj = g.as_object_mut().unwrap();
        let used = obj.entry("extensionsUsed").or_insert_with(|| json!([]));
        if !used.is_array() {
            *used = json!([]);
        }
    }
    {
        let obj = g.as_object_mut().unwrap();
        let ext = obj.entry("extensions").or_insert_with(|| json!({}));
        if non_empty {
            ext["VRMC_springBone"] = sb;
        } else if let Some(o) = ext.as_object_mut() {
            o.remove("VRMC_springBone");
        }
    }
    if let Some(arr) = g.get_mut("extensionsUsed").and_then(Value::as_array_mut) {
        if non_empty {
            if !arr.iter().any(|v| v.as_str() == Some("VRMC_springBone")) {
                arr.push(json!("VRMC_springBone"));
            }
        } else {
            arr.retain(|v| v.as_str() != Some("VRMC_springBone"));
        }
    }
}

fn apply_secondary(vrm: &mut Value, base_sa: Option<&Value>, edits: Option<&Value>) {
    let Some(base_sa) = base_sa else { return };
    if base_sa.is_null() {
        return;
    }
    let mut sa = base_sa.clone();
    if truthy(edits) {
        let edits = edits.unwrap();
        let gs = num(edits.get("stiffness"), Some(1.0)).unwrap_or(1.0);
        let gd = num(edits.get("drag"), Some(1.0)).unwrap_or(1.0);
        let gg = num(edits.get("gravity"), Some(0.0)).unwrap_or(0.0);
        let chains = edits
            .get("chains")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        let groups = sa
            .get("boneGroups")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let mut out_groups = Vec::new();
        for (k, mut grp) in group_keys(&groups).into_iter().zip(groups.into_iter()) {
            let c = chains.get(&k).and_then(Value::as_object);
            if c.map(|c| truthy(c.get("off"))).unwrap_or(false) {
                continue;
            }
            let cs = num(c.and_then(|c| c.get("stiffness")), Some(1.0)).unwrap_or(1.0);
            let cg = num(c.and_then(|c| c.get("gravity")), Some(0.0)).unwrap_or(0.0);
            let st = grp.get("stiffiness").and_then(Value::as_f64).unwrap_or(1.0);
            let gp = grp
                .get("gravityPower")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            let dr = grp.get("dragForce").and_then(Value::as_f64).unwrap_or(0.5);
            if let Some(o) = grp.as_object_mut() {
                o.insert(
                    "stiffiness".into(),
                    json!(crate::materials::round_digits((st * gs * cs).max(0.0), 4)),
                );
                o.insert(
                    "gravityPower".into(),
                    json!(crate::materials::round_digits((gp + gg + cg).max(0.0), 4)),
                );
                o.insert(
                    "dragForce".into(),
                    json!(crate::materials::round_digits((dr * gd).clamp(0.0, 1.0), 4)),
                );
            }
            out_groups.push(grp);
        }
        sa["boneGroups"] = Value::Array(out_groups);
    }
    vrm["secondaryAnimation"] = sa;
}

// ------------------------------------------------------------- 缩略图 --
fn drop_thumb(g: &mut Value, mut bin_data: Vec<u8>, thumb: Option<&Value>) -> Vec<u8> {
    let Some(thumb) = thumb else { return bin_data };
    if thumb.is_null() {
        return bin_data;
    }
    let tex = thumb.get("texture").and_then(Value::as_u64);
    if let Some(t) = tex {
        let len = g
            .get("textures")
            .and_then(Value::as_array)
            .map(|a| a.len())
            .unwrap_or(0);
        if len > 0 && t as usize == len - 1 {
            let empty = {
                let arr = g.get_mut("textures").unwrap().as_array_mut().unwrap();
                arr.pop();
                arr.is_empty()
            };
            if empty {
                g.as_object_mut().unwrap().remove("textures");
            }
        }
    }
    let img = thumb.get("image").and_then(Value::as_u64);
    if let Some(i) = img {
        let len = g
            .get("images")
            .and_then(Value::as_array)
            .map(|a| a.len())
            .unwrap_or(0);
        if len > 0 && i as usize == len - 1 {
            let empty = {
                let arr = g.get_mut("images").unwrap().as_array_mut().unwrap();
                arr.pop();
                arr.is_empty()
            };
            if empty {
                g.as_object_mut().unwrap().remove("images");
            }
        }
    }
    let bv = thumb.get("bufferView").and_then(Value::as_u64);
    if let Some(b) = bv {
        let len = g
            .get("bufferViews")
            .and_then(Value::as_array)
            .map(|a| a.len())
            .unwrap_or(0);
        if len > 0 && b as usize == len - 1 {
            let v = g
                .get_mut("bufferViews")
                .unwrap()
                .as_array_mut()
                .unwrap()
                .pop()
                .unwrap();
            let off = v.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
            let blen = v.get("byteLength").and_then(Value::as_u64).unwrap_or(0) as usize;
            if off + blen >= bin_data.len().saturating_sub(3) {
                bin_data.truncate(off);
            }
        }
    }
    bin_data
}

fn add_thumb(g: &mut Value, mut bin_data: Vec<u8>, png: &[u8], is1: bool) -> (Vec<u8>, Value) {
    while bin_data.len() % 4 != 0 {
        bin_data.push(0);
    }
    let off = bin_data.len();
    bin_data.extend_from_slice(png);
    let bv_idx = {
        let bvs = g
            .as_object_mut()
            .unwrap()
            .entry("bufferViews")
            .or_insert_with(|| json!([]));
        let arr = bvs.as_array_mut().unwrap();
        arr.push(json!({"buffer": 0, "byteOffset": off, "byteLength": png.len()}));
        arr.len() - 1
    };
    let img_idx = {
        let imgs = g
            .as_object_mut()
            .unwrap()
            .entry("images")
            .or_insert_with(|| json!([]));
        let arr = imgs.as_array_mut().unwrap();
        let mime = if png.starts_with(&[0xFF, 0xD8, 0xFF]) {
            "image/jpeg"
        } else {
            "image/png"
        };
        arr.push(json!({"name": "thumbnail", "bufferView": bv_idx, "mimeType": mime}));
        arr.len() - 1
    };
    let mut thumb = json!({"bufferView": bv_idx, "image": img_idx, "texture": Value::Null});
    if !is1 {
        let need_sampler = !g
            .get("samplers")
            .and_then(Value::as_array)
            .map(|a| !a.is_empty())
            .unwrap_or(false);
        if need_sampler {
            g["samplers"] = json!([vrmio::default_sampler()]);
        }
        let tex_idx = {
            let texs = g
                .as_object_mut()
                .unwrap()
                .entry("textures")
                .or_insert_with(|| json!([]));
            let arr = texs.as_array_mut().unwrap();
            arr.push(json!({"sampler": 0, "source": img_idx}));
            arr.len() - 1
        };
        thumb["texture"] = json!(tex_idx);
    }
    (bin_data, thumb)
}

// ---------------------------------------------------------- 模型级筛选 --
/// 缩略图 / 按模型调整的键：VRM 文件名去掉扩展名。
pub fn model_key(path: &Path) -> String {
    path.file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// 取出某个模型（model_key）要套用的调整；有按模型存的用它的，否则沿用顶层。
pub fn for_model(edits: &Value, model: &str) -> Value {
    let empty = json!({});
    let edits = if truthy(Some(edits)) { edits } else { &empty };
    if !model.is_empty() {
        if let Some(m) = edits
            .get("models")
            .and_then(Value::as_object)
            .and_then(|models| models.get(model))
        {
            let mut out = if m.is_object() { m.clone() } else { json!({}) };
            for k in ["thumbnails", "thumbnail", "thumbnail_auto"] {
                if let Some(v) = edits.get(k) {
                    out[k] = v.clone();
                }
            }
            return out;
        }
    }
    if let Some(obj) = edits.as_object() {
        let mut out = obj.clone();
        out.remove("models");
        Value::Object(out)
    } else {
        json!({})
    }
}

/// 这个 VRM 的缩略图 PNG 路径：按模型设置的，否则旧版对所有模型的那张。
pub fn thumb_for(edits: &Value, path: &Path) -> Option<String> {
    let key = model_key(path);
    let t = edits.get("thumbnails").and_then(|t| t.get(&key));
    if let Some(p) = t.and_then(|x| x.get("path")).and_then(Value::as_str) {
        if !p.is_empty() {
            return Some(p.to_string());
        }
    }
    edits
        .get("thumbnail")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn any_truthy_path(v: Option<&Value>) -> bool {
    v.and_then(Value::as_object)
        .map(|m| {
            m.values()
                .any(|t| t.get("path").map(|p| truthy(Some(p))).unwrap_or(false))
        })
        .unwrap_or(false)
}

/// 是否没有任何调整（所有项都是中性值）。
pub fn is_empty(edits: &Value) -> bool {
    if !truthy(Some(edits)) {
        return true;
    }
    if let Some(models) = edits.get("models").and_then(Value::as_object) {
        if models.values().any(|m| !is_empty(m)) {
            return false;
        }
    }
    let sp = edits.get("spring").cloned().unwrap_or_else(|| json!({}));
    let neutral_spring = num(sp.get("stiffness"), Some(1.0)) == Some(1.0)
        && num(sp.get("drag"), Some(1.0)) == Some(1.0)
        && num(sp.get("gravity"), Some(0.0)) == Some(0.0)
        && !sp
            .get("chains")
            .and_then(Value::as_object)
            .map(|chains| {
                chains.values().any(|c| {
                    truthy(c.get("off"))
                        || num(c.get("stiffness"), Some(1.0)) != Some(1.0)
                        || num(c.get("gravity"), Some(0.0)) != Some(0.0)
                })
            })
            .unwrap_or(false);
    let neutral_intensity = edits
        .get("intensity")
        .and_then(Value::as_object)
        .map(|o| o.values().all(|v| num(Some(v), Some(1.0)) == Some(1.0)))
        .unwrap_or(true);
    !truthy(edits.get("title"))
        && !truthy(edits.get("expressions"))
        && neutral_spring
        && !truthy(edits.get("thumbnail"))
        && !truthy(edits.get("lookAt"))
        && !any_truthy_path(edits.get("thumbnails"))
        && neutral_intensity
}

// ---------------------------------------------------------------- apply --
fn write_atomic(g: &Value, bin_data: &[u8], path: &Path) -> Result<()> {
    let mut tmp_os = path.as_os_str().to_os_string();
    tmp_os.push(".tmp");
    let tmp = std::path::PathBuf::from(tmp_os);
    vrmio::write_glb(g, bin_data, &tmp)?;
    for k in 0..20 {
        match std::fs::rename(&tmp, path) {
            Ok(()) => return Ok(()),
            Err(e) => {
                if k == 19 {
                    return Err(EditError::Io(e));
                }
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
        }
    }
    Ok(())
}

/// 把 edits 套到 VRM 上（先还原成转换时的样子再套），写到 out_path（默认原地）。返回改了几项。
pub fn apply(path: &Path, edits: &Value, out_path: Option<&Path>) -> Result<usize> {
    let (mut g, mut bin_data) = vrmio::read_glb(path)?;
    let has_vrm = g
        .get("extensions")
        .map(|e| e.get("VRMC_vrm").is_some() || e.get("VRM").is_some())
        .unwrap_or(false);
    if !has_vrm {
        return Err(EditError::Message("不是 VRM 文件".to_string()));
    }
    let key = model_key(path);
    let edits = for_model(edits, &key);
    let empty = is_empty(&edits);
    let mut b = match base(&mut g, !empty) {
        Some(b) => b,
        None => {
            if let Some(out) = out_path {
                if out != path {
                    vrmio::write_glb(&g, bin_data.as_slice(), out)?;
                }
            }
            return Ok(0);
        }
    };
    let is1 = spec_is_1(&b);
    let ext_key = if is1 { "VRMC_vrm" } else { "VRM" };
    let mut vrm = g["extensions"][ext_key].clone();
    // ---- 还原缩略图与 meta
    bin_data = drop_thumb(&mut g, bin_data, b.get("thumb"));
    b["thumb"] = Value::Null;
    if let Some(meta) = b.get("meta") {
        vrm["meta"] = meta.clone();
    }
    let mut n = 0usize;

    // ---- 套用
    {
        let ext_for_look = g.get("extensions").cloned().unwrap_or_else(|| json!({}));
        base_look(&mut b, &ext_for_look);
    }
    if is1 {
        let base_expr = b.get("expressions").cloned();
        apply_expr_1(&mut vrm, base_expr.as_ref(), edits.get("expressions"));
        let base_sb = b.get("springBone").cloned();
        apply_spring(&mut g, base_sb.as_ref(), edits.get("spring"));
    } else {
        let groups: Vec<Value> = b
            .get("groups")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        apply_expr_0(&mut vrm, &groups, edits.get("expressions"));
        let ext = g.get("extensions").cloned().unwrap_or_else(|| json!({}));
        base_secondary(&mut b, &ext);
        let base_sa = b.get("secondary").cloned();
        apply_secondary(&mut vrm, base_sa.as_ref(), edits.get("spring"));
    }
    apply_intensity(&mut vrm, is1, edits.get("intensity"));
    apply_look(&mut vrm, &b, edits.get("lookAt"), Some(&g));
    n += usize::from(truthy(edits.get("expressions")))
        + usize::from(truthy(edits.get("spring")))
        + usize::from(truthy(edits.get("lookAt")));
    if let Some(inten) = edits.get("intensity").and_then(Value::as_object) {
        if inten.values().any(|v| num(Some(v), Some(1.0)) != Some(1.0)) {
            n += 1;
        }
    }
    if truthy(edits.get("title")) {
        let title = match edits.get("title") {
            Some(Value::String(s)) => s.clone(),
            Some(other) => other.to_string(),
            None => String::new(),
        };
        let meta_key = if is1 { "name" } else { "title" };
        if vrm.get("meta").map(|m| m.is_object()).unwrap_or(false) {
            vrm["meta"][meta_key] = Value::String(title);
            n += 1;
        }
    }
    if let Some(thumb) = thumb_for(&edits, path) {
        if Path::new(&thumb).is_file() {
            let png = std::fs::read(&thumb)?;
            let (new_bin, thumb_value) = add_thumb(&mut g, bin_data, &png, is1);
            bin_data = new_bin;
            b["thumb"] = thumb_value.clone();
            if is1 {
                vrm["meta"]["thumbnailImage"] = thumb_value["image"].clone();
            } else {
                vrm["meta"]["texture"] = thumb_value["texture"].clone();
            }
            n += 1;
        }
    }
    // 写回 vrm
    g["extensions"][ext_key] = vrm;

    if empty {
        if let Some(extras) = g.get_mut("extras").and_then(Value::as_object_mut) {
            extras.remove(BASE_KEY);
            if extras.is_empty() {
                g.as_object_mut().unwrap().remove("extras");
            }
        }
    } else {
        if !g.get("extras").map(|e| e.is_object()).unwrap_or(false) {
            g["extras"] = json!({});
        }
        g["extras"][BASE_KEY] = b;
    }
    if let Some(bufs) = g.get_mut("buffers").and_then(Value::as_array_mut) {
        if let Some(buf) = bufs.first_mut().and_then(Value::as_object_mut) {
            buf.insert("byteLength".into(), json!(bin_data.len()));
        }
    }
    let dest = out_path.unwrap_or(path);
    write_atomic(&g, &bin_data, dest)?;
    Ok(n)
}
