//! 合并后规则快照 [`RuleSet`] 的解析与访问。
//!
//! `RuleSet` 同时保留：
//!
//! * `data`：完整合并后的 `serde_json::Value`，可用 [`RuleSet::get_path`] 按
//!   `"physics.policies.hair.omega_max"` 这样的点分路径读取 Python 风格的原始值；
//! * Python `RuleSet` 的同名字段（如 `mmd_to_vrm`、`mat_overrides`、
//!   `phys_policies`、`phys_guards`、`phys_chain_overrides`），供后续
//!   `vrmconv` 各模块机械移植时直接消费。

use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::sync::OnceLock;

use serde_json::{Map, Value};

use crate::constants::*;
use crate::pattern::{Pattern, RegexError};
use crate::util::{py_float, py_int, py_str, py_truthy};
use crate::DEFAULT_RULES_JSON;

/// 规则编译/解析错误。
#[derive(Debug, Clone, thiserror::Error)]
pub enum RulesError {
    /// 正则编译失败。
    #[error("{0}")]
    Regex(#[from] RegexError),
    /// 规则段或字段类型不符合预期（Python 原版会抛出 AttributeError/TypeError 的情况）。
    #[error("{0}")]
    Shape(String),
}

/// 组合表情候选项：单个表情名，或要求同时存在的一组表情名。
///
/// Python 里候选为 `str` 或 `tuple[str, ...]`；这里用枚举提供类型安全访问。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ComboCandidate {
    /// 单个表情名。
    Name(String),
    /// 多个表情名（Python 里的 tuple）。
    Names(Vec<String>),
}

/// 一条 `bones.reparent` 编译结果（对应 Python 字典 `{match, exclude, to}`）。
#[derive(Clone, Debug)]
pub struct BoneReparent {
    /// 匹配骨名的正则（忽略大小写），Python 键名为 `"match"`。
    pub match_re: Pattern,
    /// 排除骨名的正则（忽略大小写），可为空。
    pub exclude: Option<Pattern>,
    /// 目标父骨名（已去首尾空白）。
    pub to: String,
}

impl BoneReparent {
    /// 单根骨骼名是否命中（match 命中且 exclude 未命中）。
    pub fn matches(&self, name: &str) -> bool {
        self.matches_names([name])
    }

    /// 一组骨骼名（通常是一根骨的 `name` 与 `name_en`）是否命中。
    ///
    /// 语义对应 Python：任意名字被 match 搜索到，且没有任何名字被 exclude 搜索到。
    pub fn matches_names<'a, I>(&self, names: I) -> bool
    where
        I: IntoIterator<Item = &'a str>,
    {
        let mut hit = false;
        let mut excluded = false;
        for name in names {
            if self.match_re.search(name) {
                hit = true;
            }
            if let Some(ex) = &self.exclude {
                if ex.search(name) {
                    excluded = true;
                }
            }
        }
        hit && !excluded
    }
}

/// 一条 `materials.overrides` 编译结果。
///
/// Python 里只包含“原规则中非空的键”；这里用 `Option` 表达存在性：
/// `None` 表示未指定，`Some(...)` 表示覆盖为该值（`outline_color` 为 RGB 浮点数组）。
#[derive(Clone, Debug)]
pub struct MatOverride {
    /// 匹配材质名的正则（忽略大小写），Python 键名 `"match"`。
    pub match_re: Pattern,
    /// 排除材质名的正则（忽略大小写）。
    pub exclude: Option<Pattern>,
    /// 是否强制双面。
    pub double_sided: Option<bool>,
    /// `alpha_mode`：`OPAQUE` / `MASK` / `BLEND`。
    pub alpha_mode: Option<String>,
    /// 是否启用描边。
    pub outline: Option<bool>,
    /// 描边宽度（毫米）。
    pub outline_width_mm: Option<f64>,
    /// 描边颜色 RGB（每个分量 0～1）。
    pub outline_color: Option<Vec<f64>>,
    /// 阴影偏移量覆写。
    pub shade_shift: Option<f64>,
    /// 阴影 toony 覆写。
    pub shade_toony: Option<f64>,
    /// 阴影缩放覆写。
    pub shade_scale: Option<f64>,
}

impl MatOverride {
    /// 单根材质名是否命中（match 命中且 exclude 未命中）。
    pub fn matches(&self, name: &str) -> bool {
        self.matches_names([name])
    }

    /// 一组材质名（通常是 `name` 与 `name_en`）是否命中。
    pub fn matches_names<'a, I>(&self, names: I) -> bool
    where
        I: IntoIterator<Item = &'a str>,
    {
        let mut hit = false;
        let mut excluded = false;
        for name in names {
            if self.match_re.search(name) {
                hit = true;
            }
            if let Some(ex) = &self.exclude {
                if ex.search(name) {
                    excluded = true;
                }
            }
        }
        hit && !excluded
    }
}

/// 一条 `physics.chain_overrides` 编译结果。
#[derive(Clone, Debug)]
pub struct ChainOverride {
    /// 匹配骨名的正则（忽略大小写），Python 键名 `"match"`。
    pub match_re: Pattern,
    /// 排除骨名的正则（忽略大小写）。
    pub exclude: Option<Pattern>,
    /// 是否启用该链。
    pub enabled: Option<bool>,
    /// 是否与碰撞体碰撞。
    pub collide: Option<bool>,
    /// 覆写的链类别（对应 `POLICY_KINDS` 之一）。
    pub kind: Option<String>,
    /// 保留的根骨段数。
    pub pin_roots: Option<i64>,
    /// 链中心骨名或 `"root"`。
    pub center: Option<String>,
    /// 排除的碰撞体角色桶集合（Python 为 frozenset）。
    pub exclude_collider_roles: Option<HashSet<String>>,
    /// 角频率/刚度覆写。
    pub omega: Option<f64>,
    /// 阻尼覆写。
    pub drag: Option<f64>,
    /// 重力覆写。
    pub gravity: Option<f64>,
    /// 命中半径上限覆写。
    pub hit_max: Option<f64>,
}

impl ChainOverride {
    /// 单根骨骼名是否命中（match 命中且 exclude 未命中）。
    pub fn matches(&self, name: &str) -> bool {
        self.matches_names([name])
    }

    /// 一组骨骼名（链内所有骨的 `name` 与 `name_en`）是否命中。
    pub fn matches_names<'a, I>(&self, names: I) -> bool
    where
        I: IntoIterator<Item = &'a str>,
    {
        let mut hit = false;
        let mut excluded = false;
        for name in names {
            if self.match_re.search(name) {
                hit = true;
            }
            if let Some(ex) = &self.exclude {
                if ex.search(name) {
                    excluded = true;
                }
            }
        }
        hit && !excluded
    }
}

/// 已合并、已编译的不可变规则快照（供转换管线各阶段只读消费）。
///
/// 字段名刻意与 Python `convert.rules.RuleSet` 一致；所有计数字段默认值也一致：
/// `prune_dead_alpha0` / `ignore_global_alpha_morph` 缺省为 `true`，
/// `outline_skip_transparent` 缺省为 `false`。
#[derive(Clone)]
pub struct RuleSet {
    /// 合并后的完整规则 JSON（含元信息与原始字段）。
    pub data: Value,
    /// 实际套用的自定义规则文件名（不含 default）。
    pub applied: Vec<String>,

    // ---- bones
    /// MMD 骨骼名 → VRM 人形骨名。
    pub mmd_to_vrm: BTreeMap<String, String>,
    /// 备选骨骼名 → VRM 人形骨名。
    pub alt_to_vrm: BTreeMap<String, String>,
    /// 英文骨名匹配前缀：`^(?:前缀…)(?=[a-z])`，无前缀时为永不匹配。
    pub en_prefix_re: Pattern,
    /// 英文骨骼名 → VRM 人形骨名。
    pub en_bones: BTreeMap<String, String>,
    /// 英文肢体名 → VRM 人形骨名。
    pub en_limbs: BTreeMap<String, String>,
    /// 英文手指名 → VRM 人形骨名。
    pub en_fingers: BTreeMap<String, String>,
    /// 编译后的骨改挂规则列表。
    pub bone_reparent: Vec<BoneReparent>,

    // ---- expressions
    /// VRM 1.0 表情预设名映射。
    pub preset_1_0: BTreeMap<String, String>,
    /// VRM 0.x 表情预设名映射。
    pub preset_0_x: BTreeMap<String, String>,
    /// 中文表情名 → VRM 预设名。
    pub preset_cn: BTreeMap<String, String>,
    /// 组合表情：预设 → [(面板编号, [(候选, 权重)])]。
    pub combos: BTreeMap<String, Vec<(u8, Vec<(ComboCandidate, f64)>)>>,
    /// 高光变色表情名正则。
    pub hl_off_re: Pattern,
    /// 高光材质名正则。
    pub hl_mat_re: Pattern,
    /// 高光标 `hi/hl` 的正则。
    pub hl_hi_re: Pattern,
    /// 眼睛关键词正则。
    pub hl_eye_re: Pattern,
    /// 排除（如头发）关键词正则。
    pub hl_not_re: Pattern,
    /// 严格按名字隐藏高光的材质名集合（小写、去空白）。
    pub hl_exact_mats: HashSet<String>,
    /// 吐舌表情名列表（保留原样、去空白后非空）。
    pub tongue: Vec<String>,

    // ---- materials
    /// 是否剪除 α=0 的死材质（缺省 `true`）。
    pub prune_dead_alpha0: bool,
    /// 是否忽略全局 alpha 表情（缺省 `true`）。
    pub ignore_global_alpha_morph: bool,
    /// 全局描边宽度（毫米）；`None` 表示不覆写。
    pub outline_width_mm: Option<f64>,
    /// 是否跳过透明材质的描边（缺省 `false`）。
    pub outline_skip_transparent: bool,
    /// 编译后的材质覆写列表。
    pub mat_overrides: Vec<MatOverride>,

    // ---- physics
    /// 物理类别分类正则（key 为 `bust` / `ribbon` 等）。
    pub phys_classify: BTreeMap<String, Pattern>,
    /// 各个物理类别的策略参数（原始 JSON 值，按类别名索引）。
    pub phys_policies: Value,
    /// 物理护栏参数（原始 JSON 值）。
    pub phys_guards: Value,
    /// 编译后的链覆写列表。
    pub phys_chain_overrides: Vec<ChainOverride>,
    /// 自动物理：摆动骨名正则。
    pub auto_swing_re: Pattern,
    /// 自动物理：永不摆动骨名正则。
    pub auto_never_re: Pattern,
    /// 自动物理：面部骨名正则。
    pub auto_face_re: Pattern,
    /// 自动物理：头发骨名正则。
    pub auto_hair_re: Pattern,
    /// 自动物理：裙摆骨名正则。
    pub auto_skirt_re: Pattern,
}

impl fmt::Debug for RuleSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RuleSet")
            .field("applied", &self.applied)
            .field("mmd_to_vrm", &self.mmd_to_vrm.len())
            .field("bone_reparent", &self.bone_reparent.len())
            .field("mat_overrides", &self.mat_overrides.len())
            .field("phys_chain_overrides", &self.phys_chain_overrides.len())
            .finish_non_exhaustive()
    }
}

impl RuleSet {
    /// 以默认空 `applied` 构造；规则无法编译时 panic（对应 Python 抛异常）。
    pub fn new(data: Value) -> Self {
        Self::try_new(data).unwrap_or_else(|e| panic!("规则合并或编译失败：{e}"))
    }

    /// 可失败的构造入口；对应 Python `RuleSet(data)` 可能抛出的异常。
    pub fn try_new(data: Value) -> Result<Self, RulesError> {
        Self::try_with_applied(data, std::iter::empty::<String>())
    }

    /// 带 `applied` 列表构造；无法编译时 panic。
    pub fn with_applied(data: Value, applied: impl IntoIterator<Item = String>) -> Self {
        Self::try_with_applied(data, applied).unwrap_or_else(|e| panic!("规则合并或编译失败：{e}"))
    }

    /// 带 `applied` 列表的可失败构造入口。
    pub fn try_with_applied(
        data: Value,
        applied: impl IntoIterator<Item = String>,
    ) -> Result<Self, RulesError> {
        let applied: Vec<String> = applied.into_iter().collect();
        let empty = Map::new();

        // ================= bones =================
        let b = section(&data, "bones")?.unwrap_or(&empty);
        let mmd_to_vrm = string_map(b.get("mmd_to_vrm"));
        let alt_to_vrm = string_map(b.get("alt_to_vrm"));
        let en_bones = string_map(b.get("en_bones"));
        let en_limbs = string_map(b.get("en_limbs"));
        let en_fingers = string_map(b.get("en_fingers"));

        let mut prefs: Vec<String> = Vec::new();
        if let Some(v) = b.get("en_prefixes") {
            if py_truthy(v) {
                match v {
                    Value::Array(items) => {
                        for item in items {
                            if let Some(s) = item.as_str() {
                                if !s.is_empty() {
                                    prefs.push(s.to_string());
                                }
                            }
                        }
                    }
                    Value::String(s) => {
                        // Python 对字符串会逐字符迭代；逐字符保留同样行为。
                        for ch in s.chars() {
                            prefs.push(ch.to_string());
                        }
                    }
                    _ => {}
                }
            }
        }
        let en_prefix_re = if prefs.is_empty() {
            Pattern::never()
        } else {
            Pattern::compile(&format!("^(?:{})(?=[a-z])", prefs.join("|")))?
        };

        let mut bone_reparent: Vec<BoneReparent> = Vec::new();
        if let Some(arr) = b.get("reparent").and_then(Value::as_array) {
            for it in arr {
                let Some(obj) = it.as_object() else {
                    continue;
                };
                let match_val = obj.get("match");
                let to_val = obj.get("to");
                let matched = match_val.map(py_truthy).unwrap_or(false);
                let has_to = to_val.map(py_truthy).unwrap_or(false);
                if !(matched && has_to) {
                    continue;
                }
                let match_src = match_val.and_then(Value::as_str).ok_or_else(|| {
                    RulesError::Shape("bones.reparent.match 应为字符串".to_string())
                })?;
                let match_re = Pattern::compile_ci(match_src)?;
                let exclude = match obj.get("exclude") {
                    Some(v) if py_truthy(v) => {
                        let src = v.as_str().ok_or_else(|| {
                            RulesError::Shape("bones.reparent.exclude 应为字符串".to_string())
                        })?;
                        Some(Pattern::compile_ci(src)?)
                    }
                    _ => None,
                };
                let to = py_str(to_val.expect("已确认 to 存在")).trim().to_string();
                bone_reparent.push(BoneReparent {
                    match_re,
                    exclude,
                    to,
                });
            }
        }

        // ================= expressions =================
        let e = section(&data, "expressions")?.unwrap_or(&empty);
        let preset_1_0 = string_map(e.get("preset_1_0"));
        let preset_0_x = string_map(e.get("preset_0_x"));
        let preset_cn = string_map(e.get("preset_cn"));
        let combos = normalize_combos(e.get("combos"))?;

        let ex = sub_section(e, "extras")?.unwrap_or(&empty);
        let hl_off_re = compile_ci_or_fallback(ex.get("hide_highlight_morph_re"))?;
        let hl_mat_re = compile_ci_or_fallback(ex.get("hide_highlight_mat_re"))?;
        let hl_hi_re = compile_ci_or_fallback(ex.get("hide_highlight_hi_re"))?;
        let hl_eye_re = compile_ci_or_fallback(ex.get("hide_highlight_eye_re"))?;
        let hl_not_re = compile_ci_or_fallback(ex.get("hide_highlight_not_re"))?;
        let hl_exact_mats: HashSet<String> = string_sequence(ex.get("hide_highlight_exact_mats"))
            .into_iter()
            .filter(|x| !x.trim().is_empty())
            .map(|x| x.trim().to_lowercase())
            .collect();
        let tongue: Vec<String> = string_sequence(ex.get("tongue"))
            .into_iter()
            .filter(|x| !x.trim().is_empty())
            .collect();

        // ================= materials =================
        let m = section(&data, "materials")?.unwrap_or(&empty);
        let prune_dead_alpha0 = m.get("prune_dead_alpha0").map(py_truthy).unwrap_or(true);
        let ignore_global_alpha_morph = m
            .get("ignore_global_alpha_morph")
            .map(py_truthy)
            .unwrap_or(true);
        let outline_width_mm = match m.get("outline_width_mm") {
            None => None,
            Some(v) if v.is_null() => None,
            Some(v) => Some(py_float(v).ok_or_else(|| {
                RulesError::Shape("materials.outline_width_mm 应为数值".to_string())
            })?),
        };
        let outline_skip_transparent = m
            .get("outline_skip_transparent")
            .map(py_truthy)
            .unwrap_or(false);

        let mut mat_overrides: Vec<MatOverride> = Vec::new();
        if let Some(arr) = m.get("overrides").and_then(Value::as_array) {
            for it in arr {
                let Some(obj) = it.as_object() else {
                    continue;
                };
                let Some(match_val) = obj.get("match") else {
                    continue;
                };
                if !py_truthy(match_val) {
                    continue;
                }
                let match_src = match_val.as_str().ok_or_else(|| {
                    RulesError::Shape("materials.overrides.match 应为字符串".to_string())
                })?;
                let match_re = Pattern::compile_ci(match_src)?;
                let exclude = match obj.get("exclude") {
                    Some(v) if py_truthy(v) => {
                        let src = v.as_str().ok_or_else(|| {
                            RulesError::Shape("materials.overrides.exclude 应为字符串".to_string())
                        })?;
                        Some(Pattern::compile_ci(src)?)
                    }
                    _ => None,
                };
                let mut ov = MatOverride {
                    match_re,
                    exclude,
                    double_sided: None,
                    alpha_mode: None,
                    outline: None,
                    outline_width_mm: None,
                    outline_color: None,
                    shade_shift: None,
                    shade_toony: None,
                    shade_scale: None,
                };
                for k in [
                    "double_sided",
                    "alpha_mode",
                    "outline",
                    "outline_width_mm",
                    "outline_color",
                    "shade_shift",
                    "shade_toony",
                    "shade_scale",
                ] {
                    let Some(v) = obj.get(k) else { continue };
                    if v.is_null() {
                        continue;
                    }
                    match k {
                        "double_sided" => ov.double_sided = Some(py_truthy(v)),
                        "outline" => ov.outline = Some(py_truthy(v)),
                        "alpha_mode" => ov.alpha_mode = Some(py_str(v)),
                        "outline_width_mm" => {
                            ov.outline_width_mm = Some(py_float(v).ok_or_else(|| {
                                RulesError::Shape(
                                    "materials.overrides.outline_width_mm 应为数值".to_string(),
                                )
                            })?)
                        }
                        "outline_color" => {
                            let arr = v.as_array().ok_or_else(|| {
                                RulesError::Shape(
                                    "materials.overrides.outline_color 应为列表".to_string(),
                                )
                            })?;
                            let mut rgb = Vec::with_capacity(arr.len());
                            for x in arr {
                                rgb.push(py_float(x).ok_or_else(|| {
                                    RulesError::Shape(
                                        "materials.overrides.outline_color 分量应为数值"
                                            .to_string(),
                                    )
                                })?);
                            }
                            ov.outline_color = Some(rgb);
                        }
                        "shade_shift" => {
                            ov.shade_shift = Some(py_float(v).ok_or_else(|| {
                                RulesError::Shape(
                                    "materials.overrides.shade_shift 应为数值".to_string(),
                                )
                            })?)
                        }
                        "shade_toony" => {
                            ov.shade_toony = Some(py_float(v).ok_or_else(|| {
                                RulesError::Shape(
                                    "materials.overrides.shade_toony 应为数值".to_string(),
                                )
                            })?)
                        }
                        "shade_scale" => {
                            ov.shade_scale = Some(py_float(v).ok_or_else(|| {
                                RulesError::Shape(
                                    "materials.overrides.shade_scale 应为数值".to_string(),
                                )
                            })?)
                        }
                        _ => {}
                    }
                }
                mat_overrides.push(ov);
            }
        }

        // ================= physics =================
        let p = section(&data, "physics")?.unwrap_or(&empty);

        let mut phys_classify: BTreeMap<String, Pattern> = BTreeMap::new();
        if let Some(v) = p.get("classify") {
            if py_truthy(v) {
                let Some(map) = v.as_object() else {
                    return Err(RulesError::Shape("physics.classify 应为对象".to_string()));
                };
                for (k, val) in map {
                    if py_truthy(val) {
                        let src = val.as_str().ok_or_else(|| {
                            RulesError::Shape("physics.classify 的值应为正则字符串".to_string())
                        })?;
                        phys_classify.insert(k.clone(), Pattern::compile_ci(src)?);
                    }
                }
            }
        }
        let phys_policies = match p.get("policies") {
            Some(v) if py_truthy(v) => v.clone(),
            _ => Value::Object(Map::new()),
        };
        let phys_guards = match p.get("guards") {
            Some(v) if py_truthy(v) => v.clone(),
            _ => Value::Object(Map::new()),
        };

        let mut phys_chain_overrides: Vec<ChainOverride> = Vec::new();
        if let Some(arr) = p.get("chain_overrides").and_then(Value::as_array) {
            for it in arr {
                let Some(obj) = it.as_object() else {
                    continue;
                };
                let Some(match_val) = obj.get("match") else {
                    continue;
                };
                if !py_truthy(match_val) {
                    continue;
                }
                let match_src = match_val.as_str().ok_or_else(|| {
                    RulesError::Shape("physics.chain_overrides.match 应为字符串".to_string())
                })?;
                let match_re = Pattern::compile_ci(match_src)?;
                let exclude = match obj.get("exclude") {
                    Some(v) if py_truthy(v) => {
                        let src = v.as_str().ok_or_else(|| {
                            RulesError::Shape(
                                "physics.chain_overrides.exclude 应为字符串".to_string(),
                            )
                        })?;
                        Some(Pattern::compile_ci(src)?)
                    }
                    _ => None,
                };
                let mut cov = ChainOverride {
                    match_re,
                    exclude,
                    enabled: None,
                    collide: None,
                    kind: None,
                    pin_roots: None,
                    center: None,
                    exclude_collider_roles: None,
                    omega: None,
                    drag: None,
                    gravity: None,
                    hit_max: None,
                };
                for k in ["enabled", "collide"] {
                    if let Some(v) = obj.get(k) {
                        if !v.is_null() {
                            let flag = py_truthy(v);
                            if k == "enabled" {
                                cov.enabled = Some(flag);
                            } else {
                                cov.collide = Some(flag);
                            }
                        }
                    }
                }
                if let Some(v) = obj.get("kind") {
                    if !v.is_null() {
                        cov.kind = Some(py_str(v));
                    }
                }
                if let Some(v) = obj.get("pin_roots") {
                    if !v.is_null() {
                        cov.pin_roots = Some(py_int(v).ok_or_else(|| {
                            RulesError::Shape(
                                "physics.chain_overrides.pin_roots 应为整数".to_string(),
                            )
                        })?);
                    }
                }
                if let Some(v) = obj.get("center") {
                    if !v.is_null() {
                        cov.center = Some(py_str(v).trim().to_string());
                    }
                }
                if let Some(v) = obj.get("exclude_collider_roles") {
                    if !v.is_null() {
                        let arr = v.as_array().ok_or_else(|| {
                            RulesError::Shape(
                                "physics.chain_overrides.exclude_collider_roles 应为列表"
                                    .to_string(),
                            )
                        })?;
                        cov.exclude_collider_roles =
                            Some(arr.iter().map(py_str).collect::<HashSet<String>>());
                    }
                }
                for nk in CHAIN_OV_NUM_KEYS {
                    if let Some(v) = obj.get(*nk) {
                        if !v.is_null() {
                            let f = py_float(v).ok_or_else(|| {
                                RulesError::Shape(format!("physics.chain_overrides.{nk} 应为数值"))
                            })?;
                            match *nk {
                                "omega" => cov.omega = Some(f),
                                "drag" => cov.drag = Some(f),
                                "gravity" => cov.gravity = Some(f),
                                "hit_max" => cov.hit_max = Some(f),
                                _ => {}
                            }
                        }
                    }
                }
                phys_chain_overrides.push(cov);
            }
        }

        let ap = sub_section(p, "autophys")?.unwrap_or(&empty);
        let auto_swing_re = compile_ci_or_fallback(ap.get("swing_re"))?;
        let auto_never_re = compile_ci_or_fallback(ap.get("never_re"))?;
        let auto_face_re = compile_ci_or_fallback(ap.get("face_re"))?;
        let auto_hair_re = compile_ci_or_fallback(ap.get("hair_re"))?;
        let auto_skirt_re = compile_ci_or_fallback(ap.get("skirt_re"))?;

        Ok(RuleSet {
            data,
            applied,
            mmd_to_vrm,
            alt_to_vrm,
            en_prefix_re,
            en_bones,
            en_limbs,
            en_fingers,
            bone_reparent,
            preset_1_0,
            preset_0_x,
            preset_cn,
            combos,
            hl_off_re,
            hl_mat_re,
            hl_hi_re,
            hl_eye_re,
            hl_not_re,
            hl_exact_mats,
            tongue,
            prune_dead_alpha0,
            ignore_global_alpha_morph,
            outline_width_mm,
            outline_skip_transparent,
            mat_overrides,
            phys_classify,
            phys_policies,
            phys_guards,
            phys_chain_overrides,
            auto_swing_re,
            auto_never_re,
            auto_face_re,
            auto_hair_re,
            auto_skirt_re,
        })
    }

    /// 按点分路径读取合并后的原始 JSON（Python 风格 `get` 路径访问）。
    ///
    /// 例：`rs.get_path("bones.mmd_to_vrm")`、
    /// `rs.get_path("physics.policies.hair.omega_max")`、
    /// `rs.get_path("materials.overrides.0.match")`。
    /// 数组下标用十进制数字段表示；空路径返回整个 `data`。
    pub fn get_path(&self, path: &str) -> Option<&Value> {
        if path.is_empty() {
            return Some(&self.data);
        }
        let mut cur = &self.data;
        for seg in path.split('.') {
            cur = match cur {
                Value::Object(map) => map.get(seg)?,
                Value::Array(arr) => {
                    let idx: usize = seg.parse().ok()?;
                    arr.get(idx)?
                }
                _ => return None,
            };
        }
        Some(cur)
    }

    /// [`RuleSet::get_path`] 的短别名。
    pub fn get(&self, path: &str) -> Option<&Value> {
        self.get_path(path)
    }

    /// 按路径读布尔值。
    pub fn get_bool(&self, path: &str) -> Option<bool> {
        self.get_path(path).and_then(Value::as_bool)
    }

    /// 按路径读数值（整数或浮点）。
    pub fn get_f64(&self, path: &str) -> Option<f64> {
        self.get_path(path).and_then(Value::as_f64)
    }

    /// 按路径读字符串。
    pub fn get_str(&self, path: &str) -> Option<&str> {
        self.get_path(path).and_then(Value::as_str)
    }

    /// 原始合并数据（与 `data` 字段相同）。
    pub fn raw(&self) -> &Value {
        &self.data
    }
}

/// 缓存的默认规则快照引用（零自定义规则时直接复用）。
pub fn default_ruleset_ref() -> &'static RuleSet {
    static DEFAULT_RS: OnceLock<RuleSet> = OnceLock::new();
    DEFAULT_RS.get_or_init(|| RuleSet::new(default_raw()))
}

/// 缓存的默认规则快照（克隆一份；内部正则共享 `Arc`，开销很小）。
pub fn default_ruleset() -> RuleSet {
    default_ruleset_ref().clone()
}

/// 内置 default.json 解析后的深拷贝。
pub fn default_raw() -> Value {
    static RAW: OnceLock<Value> = OnceLock::new();
    let value = RAW.get_or_init(|| {
        serde_json::from_str::<Value>(DEFAULT_RULES_JSON).expect("内置 default.json 应是合法 JSON")
    });
    value.clone()
}

/// 取一个段对象；缺失、`null` 或假值视为不存在；真值非对象报错。
fn section<'a>(data: &'a Value, key: &str) -> Result<Option<&'a Map<String, Value>>, RulesError> {
    match data.get(key) {
        None => Ok(None),
        Some(v) if !py_truthy(v) => Ok(None),
        Some(v) => match v.as_object() {
            Some(map) => Ok(Some(map)),
            None => Err(RulesError::Shape(format!("{key} 应为对象"))),
        },
    }
}

/// 取段内的子对象，语义同 [`section`]。
fn sub_section<'a>(
    parent: &'a Map<String, Value>,
    key: &str,
) -> Result<Option<&'a Map<String, Value>>, RulesError> {
    match parent.get(key) {
        None => Ok(None),
        Some(v) if !py_truthy(v) => Ok(None),
        Some(v) => match v.as_object() {
            Some(map) => Ok(Some(map)),
            None => Err(RulesError::Shape(format!("{key} 应为对象"))),
        },
    }
}

/// 把 JSON 对象里值为字符串的条目收成有序映射；`null`/非字符串值忽略
/// （校验阶段会拦截这些值，原始数据仍在 `RuleSet.data` 中）。
fn string_map(v: Option<&Value>) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    if let Some(map) = v.and_then(Value::as_object) {
        for (k, val) in map {
            if let Some(s) = val.as_str() {
                out.insert(k.clone(), s.to_string());
            }
        }
    }
    out
}

/// 模拟 Python 对 `for x in (value or ())` 的迭代：数组取元素，字符串逐字符，
/// 其他类型（含假值）视为空。用于 `hl_exact_mats` / `tongue` 这类字符串列表。
fn string_sequence(v: Option<&Value>) -> Vec<String> {
    match v {
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|x| x.as_str().map(str::to_string))
            .collect(),
        Some(Value::String(s)) => s.chars().map(|c| c.to_string()).collect(),
        _ => Vec::new(),
    }
}

/// 取忽略大小写正则；缺失/假值用永不匹配的 `(?!)`。
fn compile_ci_or_fallback(v: Option<&Value>) -> Result<Pattern, RulesError> {
    match v {
        Some(val) if py_truthy(val) => {
            let s = val
                .as_str()
                .ok_or_else(|| RulesError::Shape("正则值应为字符串".to_string()))?;
            Ok(Pattern::compile_ci(s)?)
        }
        _ => Ok(Pattern::never()),
    }
}

/// 把 JSON 具名面板字典规范化为 `{preset: [(panel_int, [(candidate, weight)])]}`。
fn normalize_combos(
    combos: Option<&Value>,
) -> Result<BTreeMap<String, Vec<(u8, Vec<(ComboCandidate, f64)>)>>, RulesError> {
    let mut out = BTreeMap::new();
    let Some(v) = combos else {
        return Ok(out);
    };
    if !py_truthy(v) {
        return Ok(out);
    }
    let Some(map) = v.as_object() else {
        return Err(RulesError::Shape("expressions.combos 应为字典".to_string()));
    };
    for (preset, parts) in map {
        if !COMBO_PRESETS.contains(&preset.as_str()) {
            continue;
        }
        let Some(parts_map) = parts.as_object() else {
            continue;
        };
        let mut seq: Vec<(u8, Vec<(ComboCandidate, f64)>)> = Vec::new();
        for pname in PANEL_ORDER {
            let Some(pv) = parts_map.get(*pname) else {
                continue;
            };
            if !py_truthy(pv) {
                continue;
            }
            let Some(items) = pv.as_array() else {
                continue;
            };
            let pn = panel_num(pname).expect("面板名来自内置面板顺序表");
            let mut cands: Vec<(ComboCandidate, f64)> = Vec::new();
            for item in items {
                let Some(pair) = item.as_array() else {
                    continue;
                };
                if pair.len() != 2 {
                    continue;
                }
                let cand = match &pair[0] {
                    Value::String(s) => ComboCandidate::Name(s.clone()),
                    Value::Array(names) => ComboCandidate::Names(
                        names
                            .iter()
                            .filter_map(|x| x.as_str().map(str::to_string))
                            .collect(),
                    ),
                    // Python 会把非字符串候选原样塞进 tuple；校验阶段已禁止。
                    _ => continue,
                };
                let weight = py_float(&pair[1]).ok_or_else(|| {
                    RulesError::Shape("expressions.combos 的权重应为数值".to_string())
                })?;
                cands.push((cand, weight));
            }
            if !cands.is_empty() {
                seq.push((pn, cands));
            }
        }
        if !seq.is_empty() {
            out.insert(preset.clone(), seq);
        }
    }
    Ok(out)
}
