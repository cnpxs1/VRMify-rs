//! PMX 刚体物理 → VRMC_springBone（VRM 1.0）。
//!
//! 1:1 移植自 `convert/vrmconv/springbone.py`。目标是「表现和原生 VRM 一致」，
//! 标定参数按 VRoid / VRM 官方示例模型在同一套动作下的实测表现校准。
//!
//! 管线分两层：
//!
//! 1. 纯计算（零场景树副作用，可独立单测）：
//!    [`link_flat_bones`] → [`discover_chains`] / [`ColliderBank`] / [`ClothNormals`] /
//!    [`plan_chain`]；
//! 2. 副作用收口：
//!    [`emit_springs`] 仅在确实有可输出链时统一改写节点父子关系、创建虚拟尾节点并汇总日志。
//!
//! Rust 端接口说明：
//!
//! * Python 的 `bone_node` / `node_pos` / `add_node` / `set_parent` 回调统一收拢为
//!   [`NodeTree`] 的读写；`build_springs` 在规划阶段只读 `&NodeTree`，最后统一应用父子关系
//!   和新增尾节点；
//! * Python 的 `xf` / `xf_dir` 是一对坐标变换闭包，这里用 [`SpringTransform`] 表示
//!   （`scale`、`mx`、`mz` 三个字段，分别对应 `pmx2vrm.py` 的缩放与 X/Z 手性符号）；
//! * `cloth=(vnrm, vweights, xf_dir)` 在 Rust 里是 `(vnrm: &[[f64; 3]],
//!   vweights: &VertexWeights)`，方向变换直接取同一份 [`SpringTransform::dir`]；
//! * JSON 结果使用 `serde_json::Value`，对象键按 Python 字典的插入顺序构造。

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use serde_json::{json, Map, Value};
use vrmify_formats::model::{Bone, Joint, Model, RigidBody, Tail};
use vrmify_rules::{default_ruleset, ChainOverride, Pattern, RuleSet};

use crate::logging::Logger;
use crate::mathutil::{m3mul, m3vec, I3};
use crate::skeleton::{NodeTree, VertexWeights};

/// 平铺的物理骨至少几根才按关节连链。
pub const FLAT_MIN: usize = 8;
const SKIRT_BRANCH_MIN_LEN: f64 = 0.012;
const REACH_MARGIN: f64 = 0.05;
const GRAVITY_ZERO_EPS: f64 = 0.005;
const NARROW_JOINT_MIN_DEG: f64 = 0.01;
const NARROW_JOINT_SPRING_EPS: f64 = 1e-4;
const SHRINK_LEG_MARGIN: f64 = 0.005;
const SHRINK_LEG_MIN_RADIUS: f64 = 0.02;
const SHRINK_LEG_MIN_RATIO: f64 = 0.4;
const HIT_CLEARANCE_RATIO: f64 = 0.9;
const HIT_MIN_RADIUS: f64 = 0.002;
const TORSO: [&str; 4] = ["hips", "spine", "chest", "upperChest"];
const HEAD: [&str; 5] = ["head", "neck", "jaw", "leftEye", "rightEye"];
const ARM_PARTS: [&str; 8] = [
    "Shoulder", "Arm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little",
];
const LEG_PARTS: [&str; 3] = ["Leg", "Foot", "Toes"];
const MASK_SPLIT_KINDS: [&str; 3] = ["skirt", "ribbon", "tail_cape"];
const KIND_ORDER: [&str; 7] = ["skirt", "ribbon", "tail_cape", "hair", "bust", "arm", "leg"];

fn kind_label(kind: &str) -> Option<&'static str> {
    match kind {
        "skirt" => Some("裙摆 %d"),
        "ribbon" => Some("飘带 %d"),
        "tail_cape" => Some("尾/披风 %d"),
        "hair" => Some("头发 %d"),
        "bust" => Some("胸 %d"),
        "arm" => Some("手臂 %d"),
        "leg" => Some("腿部 %d"),
        _ => None,
    }
}

/// 按个数格式化 `_KIND_LABEL[kind] % count`。
fn kind_label_text(kind: &str, count: usize) -> Option<String> {
    kind_label(kind).map(|fmt| fmt.replacen("%d", &count.to_string(), 1))
}

// --------------------------------------------------------------- 数值小工具 --

/// Python `round(x, ndigits)` 的 f64 语义。
///
/// Rust 的 `f64::round()` 是「四舍五入远离零」，而 Python 的 `round` 对二进制
/// 浮点值做十进制舍入（恰好半值时取偶）。Rust 的定点格式化同样按偶舍入，
/// 因此先格式化再做十进制往返，尽量逐位贴合 Python。
pub fn py_round(x: f64, ndigits: usize) -> f64 {
    if !x.is_finite() {
        return x;
    }
    let s = format!("{:.*}", ndigits, x);
    s.parse::<f64>().unwrap_or(x)
}

/// 对应 Python 的真值判断。
fn py_truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map(|x| x != 0.0).unwrap_or(true),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// 对应 Python 的 `float(v)`（常见 JSON 值）。
fn value_to_f64(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        Value::String(s) => s.trim().parse::<f64>().ok(),
        _ => None,
    }
}

/// 对应 Python 的 `int(v)`（常见 JSON 值）。
fn value_to_i64(v: &Value) -> Option<i64> {
    match v {
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Some(i)
            } else if let Some(u) = n.as_u64() {
                i64::try_from(u).ok()
            } else {
                n.as_f64().map(|f| f.trunc() as i64)
            }
        }
        Value::Bool(b) => Some(if *b { 1 } else { 0 }),
        Value::String(s) => s.trim().parse::<i64>().ok(),
        _ => None,
    }
}

fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn json_vec3(v: [f64; 3]) -> Value {
    Value::Array(vec![json!(v[0]), json!(v[1]), json!(v[2])])
}

// ------------------------------------------------------------------ NFKC --

/// 与 Python `unicodedata.normalize("NFKC", s)` 对应的兼容归一化。
///
/// Windows 上直接调用系统 `NormalizeString(NormalizationFormKC)`，与 Python
/// 的 Unicode 版本可能相差一两个新字符，但覆盖完整兼容分解与规范组合；
/// 非 Windows 平台退回本地实现（半角片假名、全角 ASCII 与日文浊音组合）。
pub fn nfkc(s: &str) -> String {
    #[cfg(windows)]
    {
        if let Some(out) = windows_nfkc(s) {
            return out;
        }
    }
    manual_nfkc(s)
}

#[cfg(windows)]
fn windows_nfkc(s: &str) -> Option<String> {
    use std::os::raw::c_int;
    #[link(name = "kernel32")]
    extern "system" {
        fn NormalizeString(
            normalization_form: c_int,
            src_string: *const u16,
            src_len: c_int,
            dst_string: *mut u16,
            dst_len: c_int,
        ) -> c_int;
    }
    if s.is_empty() {
        return Some(String::new());
    }
    const NORMALIZATION_FORM_KC: c_int = 5;
    let src: Vec<u16> = s.encode_utf16().collect();
    let src_len = c_int::try_from(src.len()).ok()?;
    let needed = unsafe {
        NormalizeString(
            NORMALIZATION_FORM_KC,
            src.as_ptr(),
            src_len,
            std::ptr::null_mut(),
            0,
        )
    };
    if needed <= 0 {
        return None;
    }
    let mut dst = vec![0u16; needed as usize];
    let got = unsafe {
        NormalizeString(
            NORMALIZATION_FORM_KC,
            src.as_ptr(),
            src_len,
            dst.as_mut_ptr(),
            needed,
        )
    };
    if got < 0 {
        return None;
    }
    dst.truncate(got as usize);
    Some(String::from_utf16_lossy(&dst))
}

/// 半角片假名 / 全角 ASCII 的 NFKC 兼容分解（非 Windows 回退路径）。
fn compat_map(c: char) -> Option<&'static str> {
    let cp = c as u32;
    match cp {
        0x3000 => Some(" "),
        0xFF61 => Some("\u{3002}"),
        0xFF62 => Some("\u{300c}"),
        0xFF63 => Some("\u{300d}"),
        0xFF64 => Some("\u{3001}"),
        0xFF65 => Some("\u{30fb}"),
        0xFF66 => Some("\u{30f2}"),
        0xFF67 => Some("\u{30a1}"),
        0xFF68 => Some("\u{30a3}"),
        0xFF69 => Some("\u{30a5}"),
        0xFF6A => Some("\u{30a7}"),
        0xFF6B => Some("\u{30a9}"),
        0xFF6C => Some("\u{30e3}"),
        0xFF6D => Some("\u{30e5}"),
        0xFF6E => Some("\u{30e7}"),
        0xFF6F => Some("\u{30c3}"),
        0xFF70 => Some("\u{30fc}"),
        0xFF71 => Some("\u{30a2}"),
        0xFF72 => Some("\u{30a4}"),
        0xFF73 => Some("\u{30a6}"),
        0xFF74 => Some("\u{30a8}"),
        0xFF75 => Some("\u{30aa}"),
        0xFF76 => Some("\u{30ab}"),
        0xFF77 => Some("\u{30ad}"),
        0xFF78 => Some("\u{30af}"),
        0xFF79 => Some("\u{30b1}"),
        0xFF7A => Some("\u{30b3}"),
        0xFF7B => Some("\u{30b5}"),
        0xFF7C => Some("\u{30b7}"),
        0xFF7D => Some("\u{30b9}"),
        0xFF7E => Some("\u{30bb}"),
        0xFF7F => Some("\u{30bd}"),
        0xFF80 => Some("\u{30bf}"),
        0xFF81 => Some("\u{30c1}"),
        0xFF82 => Some("\u{30c4}"),
        0xFF83 => Some("\u{30c6}"),
        0xFF84 => Some("\u{30c8}"),
        0xFF85 => Some("\u{30ca}"),
        0xFF86 => Some("\u{30cb}"),
        0xFF87 => Some("\u{30cc}"),
        0xFF88 => Some("\u{30cd}"),
        0xFF89 => Some("\u{30ce}"),
        0xFF8A => Some("\u{30cf}"),
        0xFF8B => Some("\u{30d2}"),
        0xFF8C => Some("\u{30d5}"),
        0xFF8D => Some("\u{30d8}"),
        0xFF8E => Some("\u{30db}"),
        0xFF8F => Some("\u{30de}"),
        0xFF90 => Some("\u{30df}"),
        0xFF91 => Some("\u{30e0}"),
        0xFF92 => Some("\u{30e1}"),
        0xFF93 => Some("\u{30e2}"),
        0xFF94 => Some("\u{30e4}"),
        0xFF95 => Some("\u{30e6}"),
        0xFF96 => Some("\u{30e8}"),
        0xFF97 => Some("\u{30e9}"),
        0xFF98 => Some("\u{30ea}"),
        0xFF99 => Some("\u{30eb}"),
        0xFF9A => Some("\u{30ec}"),
        0xFF9B => Some("\u{30ed}"),
        0xFF9C => Some("\u{30ef}"),
        0xFF9D => Some("\u{30f3}"),
        0xFF9E => Some("\u{3099}"),
        0xFF9F => Some("\u{309a}"),
        _ => None,
    }
}

/// 日文浊音 / 半浊音组合（非 Windows 回退路径的 NFC 部分）。
fn compose_kana(base: char, mark: char) -> Option<char> {
    let pair = (base, mark);
    Some(match pair {
        ('\u{3046}', '\u{3099}') => '\u{3094}',
        ('\u{304b}', '\u{3099}') => '\u{304c}',
        ('\u{304d}', '\u{3099}') => '\u{304e}',
        ('\u{304f}', '\u{3099}') => '\u{3050}',
        ('\u{3051}', '\u{3099}') => '\u{3052}',
        ('\u{3053}', '\u{3099}') => '\u{3054}',
        ('\u{3055}', '\u{3099}') => '\u{3056}',
        ('\u{3057}', '\u{3099}') => '\u{3058}',
        ('\u{3059}', '\u{3099}') => '\u{305a}',
        ('\u{305b}', '\u{3099}') => '\u{305c}',
        ('\u{305d}', '\u{3099}') => '\u{305e}',
        ('\u{305f}', '\u{3099}') => '\u{3060}',
        ('\u{3061}', '\u{3099}') => '\u{3062}',
        ('\u{3064}', '\u{3099}') => '\u{3065}',
        ('\u{3066}', '\u{3099}') => '\u{3067}',
        ('\u{3068}', '\u{3099}') => '\u{3069}',
        ('\u{306f}', '\u{3099}') => '\u{3070}',
        ('\u{306f}', '\u{309a}') => '\u{3071}',
        ('\u{3072}', '\u{3099}') => '\u{3073}',
        ('\u{3072}', '\u{309a}') => '\u{3074}',
        ('\u{3075}', '\u{3099}') => '\u{3076}',
        ('\u{3075}', '\u{309a}') => '\u{3077}',
        ('\u{3078}', '\u{3099}') => '\u{3079}',
        ('\u{3078}', '\u{309a}') => '\u{307a}',
        ('\u{307b}', '\u{3099}') => '\u{307c}',
        ('\u{307b}', '\u{309a}') => '\u{307d}',
        ('\u{30a6}', '\u{3099}') => '\u{30f4}',
        ('\u{30ab}', '\u{3099}') => '\u{30ac}',
        ('\u{30ad}', '\u{3099}') => '\u{30ae}',
        ('\u{30af}', '\u{3099}') => '\u{30b0}',
        ('\u{30b1}', '\u{3099}') => '\u{30b2}',
        ('\u{30b3}', '\u{3099}') => '\u{30b4}',
        ('\u{30b5}', '\u{3099}') => '\u{30b6}',
        ('\u{30b7}', '\u{3099}') => '\u{30b8}',
        ('\u{30b9}', '\u{3099}') => '\u{30ba}',
        ('\u{30bb}', '\u{3099}') => '\u{30bc}',
        ('\u{30bd}', '\u{3099}') => '\u{30be}',
        ('\u{30bf}', '\u{3099}') => '\u{30c0}',
        ('\u{30c1}', '\u{3099}') => '\u{30c2}',
        ('\u{30c4}', '\u{3099}') => '\u{30c5}',
        ('\u{30c6}', '\u{3099}') => '\u{30c7}',
        ('\u{30c8}', '\u{3099}') => '\u{30c9}',
        ('\u{30cf}', '\u{3099}') => '\u{30d0}',
        ('\u{30cf}', '\u{309a}') => '\u{30d1}',
        ('\u{30d2}', '\u{3099}') => '\u{30d3}',
        ('\u{30d2}', '\u{309a}') => '\u{30d4}',
        ('\u{30d5}', '\u{3099}') => '\u{30d6}',
        ('\u{30d5}', '\u{309a}') => '\u{30d7}',
        ('\u{30d8}', '\u{3099}') => '\u{30d9}',
        ('\u{30d8}', '\u{309a}') => '\u{30da}',
        ('\u{30db}', '\u{3099}') => '\u{30dc}',
        ('\u{30db}', '\u{309a}') => '\u{30dd}',
        ('\u{30ef}', '\u{3099}') => '\u{30f7}',
        ('\u{30f0}', '\u{3099}') => '\u{30f8}',
        ('\u{30f1}', '\u{3099}') => '\u{30f9}',
        ('\u{30f2}', '\u{3099}') => '\u{30fa}',
        _ => return None,
    })
}

fn manual_nfkc(s: &str) -> String {
    let expanded: Vec<char> = s
        .chars()
        .flat_map(|c| {
            let cp = c as u32;
            if (0xFF01..=0xFF5E).contains(&cp) {
                vec![char::from_u32(cp - 0xFEE0).unwrap_or(c)]
            } else if let Some(m) = compat_map(c) {
                m.chars().collect()
            } else {
                vec![c]
            }
        })
        .collect();
    let mut out: Vec<char> = Vec::with_capacity(expanded.len());
    for c in expanded {
        if let Some(&last) = out.last() {
            if let Some(composed) = compose_kana(last, c) {
                *out.last_mut().expect("已确认非空") = composed;
                continue;
            }
        }
        out.push(c);
    }
    out.into_iter().collect()
}

// --------------------------------------------------------------- 策略与配置 --

/// 单类物理链的标定参数。
///
/// 硬度按「每帧回正角度」换算：`stiffness = omega × 节长 × 60`，再夹在
/// `[stiff_min, stiff_max]` 内，并由 `omega_max` 限制短节受 `stiff_min` 拉高后的
/// 最大回正角速度。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpringPolicy {
    /// 每帧回正角速度（rad/帧）。
    pub omega: f64,
    /// 阻尼（dragForce）。
    pub drag: f64,
    /// 重力（gravityPower）。
    pub gravity: f64,
    /// 抽稀最小节长（m）：短于此值的中间骨刚性跟随上一关节。
    pub seg_min: f64,
    /// 关节碰撞半径下限（m）。
    pub hit_min: f64,
    /// 链总长下限（m）：过短只高频颤动，不做 SpringBone。
    pub min_len: f64,
    /// 关节碰撞半径上限（m）。
    pub hit_max: f64,
    /// 最小刚度。
    pub stiff_min: f64,
    /// 最大刚度。
    pub stiff_max: f64,
    /// 最大回正角速度；`None` 表示不限制。
    pub omega_max: Option<f64>,
    /// 是否参与碰撞体检测。
    pub collide: bool,
}

impl Default for SpringPolicy {
    fn default() -> Self {
        SpringPolicy {
            omega: 0.15,
            drag: 0.64,
            gravity: 0.0,
            seg_min: 0.12,
            hit_min: 0.01,
            min_len: 0.05,
            hit_max: 0.05,
            stiff_min: 0.8,
            stiff_max: 10.0,
            omega_max: None,
            collide: true,
        }
    }
}

impl SpringPolicy {
    /// 对应 Python `_policy_from_dict(p, base=None)`。
    pub fn from_value(p: &Value, base: Option<&SpringPolicy>) -> Self {
        let Some(obj) = p.as_object() else {
            return base.copied().unwrap_or_default();
        };
        let default = SpringPolicy::default();
        let pick = |key: &str, base_field: fn(&SpringPolicy) -> f64, fallback: f64| -> f64 {
            if let Some(v) = obj.get(key) {
                value_to_f64(v).unwrap_or(fallback)
            } else if let Some(b) = base {
                base_field(b)
            } else {
                fallback
            }
        };
        let omega_max = if let Some(v) = obj.get("omega_max") {
            if v.is_null() {
                None
            } else {
                value_to_f64(v)
            }
        } else if let Some(b) = base {
            b.omega_max
        } else {
            None
        };
        let collide = if let Some(v) = obj.get("collide") {
            py_truthy(v)
        } else if let Some(b) = base {
            b.collide
        } else {
            true
        };
        SpringPolicy {
            omega: pick("omega", |p| p.omega, default.omega),
            drag: pick("drag", |p| p.drag, default.drag),
            gravity: pick("gravity", |p| p.gravity, default.gravity),
            seg_min: pick("seg_min", |p| p.seg_min, default.seg_min),
            hit_min: pick("hit_min", |p| p.hit_min, default.hit_min),
            min_len: pick("min_len", |p| p.min_len, default.min_len),
            hit_max: pick("hit_max", |p| p.hit_max, default.hit_max),
            stiff_min: pick("stiff_min", |p| p.stiff_min, default.stiff_min),
            stiff_max: pick("stiff_max", |p| p.stiff_max, default.stiff_max),
            omega_max,
            collide,
        }
    }
}

/// 底层物理不变量护栏与碰撞行为开关（单一真值源来自内置默认规则）。
#[derive(Clone, Debug, PartialEq)]
pub struct SpringGuards {
    /// Guard 1：60fps 下最大自由振荡频率（Hz）；`None` 关闭。
    pub max_osc_hz: Option<f64>,
    /// Guard 2：单节碰撞半径 <= seg_len * hit_len_ratio。
    pub hit_len_ratio: Option<f64>,
    /// 短裙饰阈值（m）；`None` 关闭。
    pub short_skirt_len: Option<f64>,
    /// 短裙饰软化后的最大回正角速度上限。
    pub short_skirt_omega: f64,
    /// 短裙饰软化后的阻尼下限。
    pub short_skirt_drag: f64,
    /// 短裙饰软化后的 omega_max 上限；`None` 沿用策略值。
    pub short_skirt_omega_max: Option<f64>,
    /// 短裙饰软化后的碰撞半径 / 节长上限。
    pub short_skirt_hit_ratio: Option<f64>,
    /// Guard 3：单链理论静止重力下坠预算（m）；`None` 关闭。
    pub gravity_rest_budget: Option<f64>,
    /// 胸骨几何判定链长上限（m）。
    pub bust_max_len: f64,
    /// 胸骨几何判定原始物理骨数上限。
    pub bust_max_bones: i64,
    /// Guard 4：PMX 窄限位短饰品角度上限（度）；`None` 关闭。
    pub narrow_joint_deg: Option<f64>,
    /// 仅对 <= 此骨数的短半刚性饰品提高阻尼。
    pub narrow_joint_max_bones: i64,
    /// 窄限位短饰品阻尼下限。
    pub narrow_joint_drag: f64,
    /// Guard 5a：超长链有效节数门槛；`None` 关闭。
    pub long_chain_joints: Option<i64>,
    /// 超长链中下段阻尼下限。
    pub long_chain_drag: f64,
    /// 静止重叠时允许缩小的腿部碰撞体所属链类别。
    pub shrink_leg_col_kinds: Vec<String>,
    /// Guard 5c：按几何可达性保守裁剪跨区不可达碰撞体。
    pub prune_unreachable_colliders: bool,
    /// 头部链是否碰手臂。
    pub hair_arm_collide: bool,
    /// 贴腿裙摆 / 飘带静止重叠时缩小大腿碰撞体而非直接丢弃。
    pub shrink_leg_col: bool,
    /// 裙摆 × 腿部胶囊按裙片法线平移代理。
    pub leg_proxy: bool,
    /// 代理平移上限（倍腿半径）。
    pub leg_proxy_max: f64,
}

impl Default for SpringGuards {
    fn default() -> Self {
        SpringGuards {
            max_osc_hz: Some(8.0),
            hit_len_ratio: Some(0.72),
            short_skirt_len: Some(0.10),
            short_skirt_omega: 0.60,
            short_skirt_drag: 0.75,
            short_skirt_omega_max: Some(0.90),
            short_skirt_hit_ratio: Some(0.50),
            gravity_rest_budget: Some(0.015),
            bust_max_len: 0.18,
            bust_max_bones: 3,
            narrow_joint_deg: Some(10.0),
            narrow_joint_max_bones: 2,
            narrow_joint_drag: 0.80,
            long_chain_joints: Some(10),
            long_chain_drag: 0.72,
            shrink_leg_col_kinds: vec![
                "skirt".to_string(),
                "ribbon".to_string(),
                "tail_cape".to_string(),
            ],
            prune_unreachable_colliders: true,
            hair_arm_collide: true,
            shrink_leg_col: true,
            leg_proxy: true,
            leg_proxy_max: 1.0,
        }
    }
}

impl SpringGuards {
    /// 对应 Python `_guards_from_dict(raw_g, base=base)`。
    pub fn from_value(raw_g: Option<&Value>, base: &SpringGuards) -> Self {
        let empty = Map::new();
        let obj: &Map<String, Value> = raw_g
            .and_then(|v| if py_truthy(v) { v.as_object() } else { None })
            .unwrap_or(&empty);
        let opt_f = |key: &str, b: Option<f64>| -> Option<f64> {
            match obj.get(key) {
                Some(v) if v.is_null() => None,
                Some(v) => value_to_f64(v),
                None => b,
            }
        };
        let opt_i = |key: &str, b: Option<i64>| -> Option<i64> {
            match obj.get(key) {
                Some(v) if v.is_null() => None,
                Some(v) => value_to_i64(v),
                None => b,
            }
        };
        let req_f = |key: &str, b: f64| -> f64 { obj.get(key).and_then(value_to_f64).unwrap_or(b) };
        let req_i = |key: &str, b: i64| -> i64 { obj.get(key).and_then(value_to_i64).unwrap_or(b) };
        let req_bool = |key: &str, b: bool| -> bool { obj.get(key).map(py_truthy).unwrap_or(b) };
        let kinds = if let Some(v) = obj.get("shrink_leg_col_kinds") {
            if v.is_null() {
                Vec::new()
            } else {
                v.as_array()
                    .map(|a| {
                        a.iter()
                            .filter_map(|x| x.as_str().map(|s| s.to_string()))
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default()
            }
        } else {
            base.shrink_leg_col_kinds.clone()
        };
        SpringGuards {
            max_osc_hz: opt_f("max_osc_hz", base.max_osc_hz),
            hit_len_ratio: opt_f("hit_len_ratio", base.hit_len_ratio),
            short_skirt_len: opt_f("short_skirt_len", base.short_skirt_len),
            short_skirt_omega: req_f("short_skirt_omega", base.short_skirt_omega),
            short_skirt_drag: req_f("short_skirt_drag", base.short_skirt_drag),
            short_skirt_omega_max: opt_f("short_skirt_omega_max", base.short_skirt_omega_max),
            short_skirt_hit_ratio: opt_f("short_skirt_hit_ratio", base.short_skirt_hit_ratio),
            gravity_rest_budget: opt_f("gravity_rest_budget", base.gravity_rest_budget),
            bust_max_len: req_f("bust_max_len", base.bust_max_len),
            bust_max_bones: req_i("bust_max_bones", base.bust_max_bones),
            narrow_joint_deg: opt_f("narrow_joint_deg", base.narrow_joint_deg),
            narrow_joint_max_bones: req_i("narrow_joint_max_bones", base.narrow_joint_max_bones),
            narrow_joint_drag: req_f("narrow_joint_drag", base.narrow_joint_drag),
            long_chain_joints: opt_i("long_chain_joints", base.long_chain_joints),
            long_chain_drag: req_f("long_chain_drag", base.long_chain_drag),
            shrink_leg_col_kinds: kinds,
            prune_unreachable_colliders: req_bool(
                "prune_unreachable_colliders",
                base.prune_unreachable_colliders,
            ),
            hair_arm_collide: req_bool("hair_arm_collide", base.hair_arm_collide),
            shrink_leg_col: req_bool("shrink_leg_col", base.shrink_leg_col),
            leg_proxy: req_bool("leg_proxy", base.leg_proxy),
            leg_proxy_max: req_f("leg_proxy_max", base.leg_proxy_max),
        }
    }
}

/// 从内置默认规则读取七类策略。
fn default_policies() -> BTreeMap<String, SpringPolicy> {
    let rules = default_ruleset();
    let mut out: BTreeMap<String, SpringPolicy> = BTreeMap::new();
    if let Some(map) = rules.phys_policies.as_object() {
        for (kind, value) in map {
            out.insert(kind.clone(), SpringPolicy::from_value(value, None));
        }
    }
    out
}

/// 从内置默认规则读取分类正则。
fn default_classify() -> BTreeMap<String, Pattern> {
    default_ruleset().phys_classify.clone()
}

/// [`SpringConfig::from_rules`] 的可选参数（对应 Python 的关键字参数）。
#[derive(Clone, Debug)]
pub struct SpringConfigOptions {
    /// 是否转换裙摆类。
    pub include_lower: bool,
    /// 硬度整体倍率。
    pub stiffness_mul: f64,
    /// 显式全局重力覆盖；`None` 表示沿用规则值。
    pub gravity: Option<f64>,
    /// 显式裙摆重力覆盖；`None` 表示沿用规则值。
    pub gravity_lower: Option<f64>,
    /// 旧版扁平参数（`spring_opts` 字典）。
    pub spring_opts: Option<Map<String, Value>>,
}

impl Default for SpringConfigOptions {
    fn default() -> Self {
        SpringConfigOptions {
            include_lower: true,
            stiffness_mul: 1.0,
            gravity: None,
            gravity_lower: None,
            spring_opts: None,
        }
    }
}

/// SpringBone 构建配置：全局 / 关系开关 + 七类策略表 + 分类正则 + 五条护栏。
#[derive(Clone, Debug)]
pub struct SpringConfig {
    /// 是否转换裙摆类（skirt）。
    pub include_lower: bool,
    /// 硬度整体倍率（界面滑块 / CLI `--spring-stiffness`）。
    pub stiffness_mul: f64,
    /// 头部链是否碰手臂。
    pub hair_arm_collide: bool,
    /// 贴腿重叠时是否缩小大腿碰撞体。
    pub shrink_leg_col: bool,
    /// 是否使用腿部法线代理。
    pub leg_proxy: bool,
    /// 代理平移上限。
    pub leg_proxy_max: f64,
    /// 代理平移去重网格（m）。
    pub leg_proxy_grid: f64,
    /// 七类策略表。
    pub policies: BTreeMap<String, SpringPolicy>,
    /// 分类正则。
    pub classify: BTreeMap<String, Pattern>,
    /// 护栏。
    pub guards: SpringGuards,
    /// 链级规则覆写（编译后的正则 + 覆写字段）。
    pub chain_overrides: Vec<ChainOverride>,
}

impl Default for SpringConfig {
    fn default() -> Self {
        SpringConfig::from_rules(None, &SpringConfigOptions::default())
    }
}

impl SpringConfig {
    /// 从 `RuleSet` 构造配置；仅当调用方显式给出 `gravity` / `spring_opts` 时叠加覆盖规则值。
    ///
    /// 对应 Python `SpringConfig.from_rules(rules, *, include_lower, stiffness_mul,
    /// gravity, gravity_lower, spring_opts)`；可选关键字参数收进 [`SpringConfigOptions`]。
    pub fn from_rules(rules: Option<&RuleSet>, opts: &SpringConfigOptions) -> Self {
        let mut policies = default_policies();
        if let Some(rules) = rules {
            if let Some(raw_pols) = rules.phys_policies.as_object() {
                for (kind, p) in raw_pols {
                    if !p.is_object() {
                        continue;
                    }
                    let base = policies
                        .get(kind)
                        .copied()
                        .unwrap_or_else(|| policies.get("hair").copied().unwrap_or_default());
                    policies.insert(kind.clone(), SpringPolicy::from_value(p, Some(&base)));
                }
            }
        }
        if let Some(g) = opts.gravity {
            for k in ["hair", "arm", "leg", "ribbon", "tail_cape"] {
                if let Some(p) = policies.get(k).copied() {
                    policies.insert(k.to_string(), SpringPolicy { gravity: g, ..p });
                }
            }
        }
        if let Some(g) = opts.gravity_lower {
            if let Some(p) = policies.get("skirt").copied() {
                policies.insert("skirt".to_string(), SpringPolicy { gravity: g, ..p });
            }
        }
        let mut classify = default_classify();
        if let Some(rules) = rules {
            if !rules.phys_classify.is_empty() {
                for (k, v) in &rules.phys_classify {
                    classify.insert(k.clone(), v.clone());
                }
            }
        }
        let default_guards = SpringGuards::default();
        let raw_g = rules.map(|r| &r.phys_guards);
        let guards = SpringGuards::from_value(raw_g, &default_guards);
        let chain_overrides = rules
            .map(|r| r.phys_chain_overrides.clone())
            .unwrap_or_default();
        let cfg = SpringConfig {
            include_lower: opts.include_lower,
            stiffness_mul: opts.stiffness_mul,
            hair_arm_collide: guards.hair_arm_collide,
            shrink_leg_col: guards.shrink_leg_col,
            leg_proxy: guards.leg_proxy,
            leg_proxy_max: guards.leg_proxy_max,
            leg_proxy_grid: 0.005,
            policies,
            classify,
            guards,
            chain_overrides,
        };
        if let Some(so) = &opts.spring_opts {
            if !so.is_empty() {
                let mut kw = so.clone();
                if let Some(g) = opts.gravity {
                    kw.entry("gravity".to_string()).or_insert(json!(g));
                }
                if let Some(g) = opts.gravity_lower {
                    kw.entry("gravity_lower".to_string()).or_insert(json!(g));
                }
                return cfg.apply_legacy_opts(&kw);
            }
        }
        cfg
    }

    /// 兼容旧的扁平标量参数（统一走 from_rules + `_apply_legacy_opts`，单一构造路径）。
    ///
    /// `opts` 对应旧版除 `include_lower` / `stiffness_mul` 之外的关键字参数。
    pub fn from_legacy(include_lower: bool, stiffness_mul: f64, opts: &Map<String, Value>) -> Self {
        let options = SpringConfigOptions {
            include_lower,
            stiffness_mul,
            gravity: None,
            gravity_lower: None,
            spring_opts: Some(opts.clone()),
        };
        SpringConfig::from_rules(None, &options)
    }

    /// 把旧的扁平标量参数（spring_opts / from_legacy）叠在已有 SpringConfig 上，不丢弃规则层。
    pub fn apply_legacy_opts(&self, opts: &Map<String, Value>) -> SpringConfig {
        if opts.is_empty() {
            return self.clone();
        }
        let mut policies = self.policies.clone();
        let default_policies = default_policies();
        let def_hair = default_policies.get("hair").copied().unwrap_or_default();
        let mut hair = policies.get("hair").copied().unwrap_or_default();
        let mut skirt = policies.get("skirt").copied().unwrap_or_default();
        let mut arm = policies.get("arm").copied().unwrap_or_default();
        let mut leg = policies.get("leg").copied().unwrap_or_default();

        if let Some(x) = opts.get("omega").and_then(value_to_f64) {
            hair.omega = x;
        }
        if let Some(x) = opts.get("drag").and_then(value_to_f64) {
            hair.drag = x;
        }
        if let Some(x) = opts.get("gravity").and_then(value_to_f64) {
            hair.gravity = x;
        }
        if let Some(x) = opts.get("seg_min").and_then(value_to_f64) {
            hair.seg_min = x;
        }
        if let Some(x) = opts.get("min_chain_len").and_then(value_to_f64) {
            hair.min_len = x;
        }
        if let Some(x) = opts.get("stiff_min").and_then(value_to_f64) {
            hair.stiff_min = x;
        }
        if let Some(x) = opts.get("stiff_max").and_then(value_to_f64) {
            hair.stiff_max = x;
        }
        if let Some(v) = opts.get("omega_max") {
            hair.omega_max = if v.is_null() { None } else { value_to_f64(v) };
        }

        if let Some(x) = opts.get("omega_lower").and_then(value_to_f64) {
            skirt.omega = x;
        }
        if let Some(x) = opts.get("drag_lower").and_then(value_to_f64) {
            skirt.drag = x;
        }
        if let Some(x) = opts.get("gravity_lower").and_then(value_to_f64) {
            skirt.gravity = x;
        }
        if let Some(x) = opts.get("seg_min_lower").and_then(value_to_f64) {
            skirt.seg_min = x;
        }
        if let Some(x) = opts.get("hit_min_lower").and_then(value_to_f64) {
            skirt.hit_min = x;
        }
        if let Some(x) = opts.get("min_chain_len").and_then(value_to_f64) {
            skirt.min_len = x;
        }
        if let Some(x) = opts.get("stiff_min").and_then(value_to_f64) {
            if x != def_hair.stiff_min {
                skirt.stiff_min = x;
            }
        }
        if let Some(x) = opts.get("stiff_max").and_then(value_to_f64) {
            skirt.stiff_max = x;
        }
        if let Some(v) = opts.get("omega_max_lower") {
            skirt.omega_max = if v.is_null() { None } else { value_to_f64(v) };
        }

        if let Some(v) = opts.get("omega_limb") {
            arm.omega = if v.is_null() {
                hair.omega
            } else {
                value_to_f64(v).unwrap_or(hair.omega)
            };
        }
        if let Some(v) = opts.get("drag_limb") {
            arm.drag = if v.is_null() {
                hair.drag
            } else {
                value_to_f64(v).unwrap_or(hair.drag)
            };
        }
        if let Some(v) = opts.get("gravity_limb") {
            arm.gravity = if v.is_null() {
                hair.gravity
            } else {
                value_to_f64(v).unwrap_or(hair.gravity)
            };
        } else if opts.contains_key("gravity") {
            arm.gravity = hair.gravity;
        }
        if let Some(x) = opts.get("seg_min").and_then(value_to_f64) {
            if x != def_hair.seg_min {
                arm.seg_min = x;
            }
        }
        if opts.contains_key("min_chain_len") || opts.contains_key("limb_min_len") {
            let mc = opts
                .get("min_chain_len")
                .and_then(value_to_f64)
                .unwrap_or(hair.min_len);
            let lm = opts
                .get("limb_min_len")
                .and_then(value_to_f64)
                .unwrap_or(arm.min_len);
            arm.min_len = mc.max(lm);
        }
        if let Some(x) = opts.get("stiff_min").and_then(value_to_f64) {
            if x != def_hair.stiff_min {
                arm.stiff_min = x;
            }
        }
        if let Some(x) = opts.get("stiff_max").and_then(value_to_f64) {
            arm.stiff_max = x;
        }
        if let Some(v) = opts.get("omega_max") {
            arm.omega_max = if v.is_null() { None } else { value_to_f64(v) };
        }
        if let Some(v) = opts.get("limb_collide") {
            arm.collide = py_truthy(v);
        }

        if let Some(x) = opts.get("omega").and_then(value_to_f64) {
            if x != def_hair.omega {
                leg.omega = x;
            }
        }
        if let Some(x) = opts.get("drag").and_then(value_to_f64) {
            if x != def_hair.drag {
                leg.drag = x;
            }
        }
        if let Some(x) = opts.get("gravity").and_then(value_to_f64) {
            leg.gravity = x;
        }
        if let Some(x) = opts.get("seg_min").and_then(value_to_f64) {
            if x != def_hair.seg_min {
                leg.seg_min = x;
            }
        }
        if opts.contains_key("min_chain_len") || opts.contains_key("limb_min_len") {
            let mc = opts
                .get("min_chain_len")
                .and_then(value_to_f64)
                .unwrap_or(hair.min_len);
            if let Some(x) = opts.get("limb_min_len").and_then(value_to_f64) {
                leg.min_len = mc.max(x);
            } else {
                leg.min_len = mc.max(leg.min_len);
            }
        }
        if let Some(x) = opts.get("stiff_min").and_then(value_to_f64) {
            if x != def_hair.stiff_min {
                leg.stiff_min = x;
            }
        }
        if let Some(x) = opts.get("stiff_max").and_then(value_to_f64) {
            if x != def_hair.stiff_max {
                leg.stiff_max = x;
            }
        }
        if let Some(v) = opts.get("omega_max") {
            let ov = if v.is_null() { None } else { value_to_f64(v) };
            if ov != def_hair.omega_max {
                leg.omega_max = ov;
            }
        }

        policies.insert("hair".to_string(), hair);
        policies.insert("skirt".to_string(), skirt);
        policies.insert("arm".to_string(), arm);
        policies.insert("leg".to_string(), leg);

        let opt_bool =
            |key: &str, current: bool| -> bool { opts.get(key).map(py_truthy).unwrap_or(current) };
        let opt_float = |key: &str, current: f64| -> f64 {
            opts.get(key).and_then(value_to_f64).unwrap_or(current)
        };
        SpringConfig {
            include_lower: opt_bool("include_lower", self.include_lower),
            stiffness_mul: opt_float("stiffness_mul", self.stiffness_mul),
            hair_arm_collide: opt_bool("hair_arm_collide", self.hair_arm_collide),
            shrink_leg_col: opt_bool("shrink_leg_col", self.shrink_leg_col),
            leg_proxy: opt_bool("leg_proxy", self.leg_proxy),
            leg_proxy_max: opt_float("leg_proxy_max", self.leg_proxy_max),
            leg_proxy_grid: opt_float("leg_proxy_grid", self.leg_proxy_grid),
            policies,
            classify: self.classify.clone(),
            guards: self.guards.clone(),
            chain_overrides: self.chain_overrides.clone(),
        }
    }
}

/// PMX 坐标 → VRM 坐标的缩放与手性变换。
///
/// 对应 `pmx2vrm.py` 中的 `xf` / `xf_dir` 两个闭包：
/// `apply(p) = (p.x * mx * scale, p.y * scale, p.z * mz * scale)`，
/// `dir(p) = (p.x * mx, p.y, p.z * mz)`。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpringTransform {
    /// 缩放系数（MMD 单位 → 米）。
    pub scale: f64,
    /// X 轴手性符号（1.0 或 -1.0）。
    pub mx: f64,
    /// Z 轴手性符号（1.0 或 -1.0）。
    pub mz: f64,
}

impl SpringTransform {
    /// 按 `is1` 与缩放构造：1.0 取反 Z，0.x 取反 X。
    pub fn new(is1: bool, scale: f64) -> Self {
        let (mx, mz) = if is1 { (1.0, -1.0) } else { (-1.0, 1.0) };
        SpringTransform { scale, mx, mz }
    }

    /// 点变换（对应 `xf`）。
    pub fn apply(&self, p: [f64; 3]) -> [f64; 3] {
        [
            p[0] * self.mx * self.scale,
            p[1] * self.scale,
            p[2] * self.mz * self.scale,
        ]
    }

    /// 方向 / 法线变换（对应 `xf_dir`）。
    pub fn dir(&self, p: [f64; 3]) -> [f64; 3] {
        [p[0] * self.mx, p[1], p[2] * self.mz]
    }
}

/// 拆链后的原始物理骨链（尚未抽稀和挂载碰撞体）。
#[derive(Clone, Debug)]
pub struct Chain {
    /// 链上的原始物理骨（根 → 末）。
    pub bones: Vec<usize>,
    /// `hair` / `bust` / `skirt` / `ribbon` / `tail_cape` / `arm` / `leg`。
    pub kind: String,
    /// 最近的 humanoid 祖先骨位名，没有为空串。
    pub anchor: String,
    /// `(侧, "arm"|"leg")` 或 `None`。
    pub limb: Option<(String, String)>,
    /// 若链内包含平铺连链骨，记其平铺父骨号，否则 `None`。
    pub flat_group: Option<i32>,
    /// 命中的 `physics.chain_overrides` 合并结果。
    pub override_: ChainOverrideMatch,
}

/// `chain_overrides` 合并结果（对应 Python 每次匹配后合并出的字典）。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ChainOverrideMatch {
    /// 是否启用该链。
    pub enabled: Option<bool>,
    /// 是否碰撞。
    pub collide: Option<bool>,
    /// 覆写类别。
    pub kind: Option<String>,
    /// 保留根骨段数。
    pub pin_roots: Option<i64>,
    /// 链中心骨名或 `"root"`。
    pub center: Option<String>,
    /// 排除的碰撞体角色桶。
    pub exclude_collider_roles: Option<HashSet<String>>,
    /// 角频率覆写。
    pub omega: Option<f64>,
    /// 阻尼覆写。
    pub drag: Option<f64>,
    /// 重力覆写。
    pub gravity: Option<f64>,
    /// 碰撞半径上限覆写。
    pub hit_max: Option<f64>,
}

impl ChainOverrideMatch {
    /// 按 Python 的字典覆盖顺序把一条命中覆写叠上来。
    fn overlay(&mut self, ov: &ChainOverride) {
        if let Some(v) = ov.enabled {
            self.enabled = Some(v);
        }
        if let Some(v) = ov.collide {
            self.collide = Some(v);
        }
        if let Some(v) = &ov.kind {
            self.kind = Some(v.clone());
        }
        if let Some(v) = ov.pin_roots {
            self.pin_roots = Some(v);
        }
        if let Some(v) = &ov.center {
            self.center = Some(v.clone());
        }
        if let Some(v) = &ov.exclude_collider_roles {
            self.exclude_collider_roles = Some(v.clone());
        }
        if let Some(v) = ov.omega {
            self.omega = Some(v);
        }
        if let Some(v) = ov.drag {
            self.drag = Some(v);
        }
        if let Some(v) = ov.gravity {
            self.gravity = Some(v);
        }
        if let Some(v) = ov.hit_max {
            self.hit_max = Some(v);
        }
    }
}

/// 单条物理链的纯计算规划结果（不含任何场景树写操作）。
#[derive(Clone, Debug)]
pub struct ChainPlan {
    /// 链名（根骨名）。
    pub name: String,
    /// 链类别。
    pub kind: String,
    /// 本段末节骨号。
    pub last_bone: usize,
    /// 含尾关节；虚拟尾关节的 `node` 此时可能暂为 `None`。
    pub joints: Vec<JointParams>,
    /// 已有真实子骨节点号；需要新建虚拟尾节点时为 `None`。
    pub tail_node: Option<usize>,
    /// VRM 坐标下的尾端位置。
    pub tail_pos: [f64; 3],
    /// 需要新建虚拟尾节点时的节点名。
    pub virtual_tail_name: Option<String>,
    /// 指向 [`ColliderBank`] 的碰撞体索引。
    pub collider_ids: Vec<usize>,
    /// 所属平铺父骨组（没有为 `None`）。
    pub flat_group: Option<i32>,
    /// 掩码切链时紧随本段末节的下游首节点（保持父子连接）。
    pub next_node: Option<usize>,
    /// 单链自定义 center（节点号或 `"root"`，`None` 用全局默认）。
    pub center: Option<CenterSpec>,
}

/// 链级 center 目标（对应 Python 的 int 节点号或字符串 `"root"`）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CenterSpec {
    /// 根节点占位，调用方在写入最终 glTF 时替换为 root 节点号。
    Root,
    /// 明确指定的节点号。
    Node(usize),
}

/// 单节 SpringBone 关节参数（输出 JSON 的键顺序由 [`JointParams::to_value`] 保持）。
#[derive(Clone, Debug)]
pub struct JointParams {
    /// 碰撞半径。
    pub hit_radius: f64,
    /// 刚度。
    pub stiffness: f64,
    /// 重力强度。
    pub gravity_power: f64,
    /// 重力方向。
    pub gravity_dir: [f64; 3],
    /// 阻尼。
    pub drag_force: f64,
    /// 节点序号；虚拟尾节点创建前为 `None`。
    pub node: Option<usize>,
}

impl JointParams {
    /// 构造 JSON 对象，键顺序与 Python 版一致：
    /// `hitRadius`、`stiffness`、`gravityPower`、`gravityDir`、`dragForce`、`node`。
    pub fn to_value(&self) -> Value {
        let mut m = Map::new();
        m.insert("hitRadius".to_string(), json!(self.hit_radius));
        m.insert("stiffness".to_string(), json!(self.stiffness));
        m.insert("gravityPower".to_string(), json!(self.gravity_power));
        m.insert("gravityDir".to_string(), json_vec3(self.gravity_dir));
        m.insert("dragForce".to_string(), json!(self.drag_force));
        if let Some(n) = self.node {
            m.insert("node".to_string(), json!(n as u64));
        } else {
            m.insert("node".to_string(), Value::Null);
        }
        Value::Object(m)
    }
}

/// 单次 SpringBone 转换的日志统计。
#[derive(Clone, Debug, Default)]
pub struct SpringStats {
    /// 按设置跳过的下半身链数。
    pub skipped_lower: usize,
    /// 平铺改挂的骨数。
    pub linked: usize,
    /// 过短丢弃的链数。
    pub tiny: usize,
    /// MMD 物理骨数。
    pub joints_mmd: usize,
    /// VRM 关节数。
    pub joints_vrm: usize,
    /// 补充的虚拟尾节点数。
    pub virtual_tail: usize,
    /// 丢弃的静止重叠碰撞数。
    pub dropped: usize,
    /// 收缩的碰撞半径数。
    pub shrunk: usize,
    /// 代理平移处数。
    pub proxy: usize,
    /// 下半身链数。
    pub lower: usize,
    /// 各类型链数。
    pub by_kind: BTreeMap<String, usize>,
}

// --------------------------------------------------------------- 几何小工具 --

/// humanoid 骨位 → `(侧, "arm"/"leg")`；不是四肢返回 `None`。
pub fn limb_of(role: &str) -> Option<(String, String)> {
    for side in ["left", "right"] {
        if role.starts_with(side) {
            if ARM_PARTS.iter().any(|k| role.contains(k)) {
                return Some((side.to_string(), "arm".to_string()));
            }
            if LEG_PARTS.iter().any(|k| role.contains(k)) {
                return Some((side.to_string(), "leg".to_string()));
            }
        }
    }
    None
}

/// 碰撞体挂载骨位 → 6 区域桶名（head / torso / arm / hand / leg / foot），未知为空串。
pub fn collider_role_bucket(role: &str) -> String {
    if role.is_empty() {
        return String::new();
    }
    if HEAD.contains(&role) {
        return "head".to_string();
    }
    if TORSO.contains(&role) {
        return "torso".to_string();
    }
    if ["Hand", "Thumb", "Index", "Middle", "Ring", "Little"]
        .iter()
        .any(|k| role.contains(k))
    {
        return "hand".to_string();
    }
    if ["Shoulder", "Arm"].iter().any(|k| role.contains(k)) {
        return "arm".to_string();
    }
    if ["Foot", "Toes"].iter().any(|k| role.contains(k)) {
        return "foot".to_string();
    }
    if role.contains("Leg") {
        return "leg".to_string();
    }
    String::new()
}

/// 按顺序匹配 `physics.chain_overrides`（逐骨比对 name / name_en），返回合并后的覆写。
pub fn match_chain_overrides(
    chain_bones: &[usize],
    bones: Option<&[Bone]>,
    overrides: &[ChainOverride],
) -> ChainOverrideMatch {
    let mut merged = ChainOverrideMatch::default();
    let Some(bones) = bones else {
        return merged;
    };
    if overrides.is_empty() {
        return merged;
    }
    let mut names: Vec<&str> = Vec::new();
    for &b in chain_bones {
        if b < bones.len() {
            for s in [bones[b].name.as_str(), bones[b].name_en.as_str()] {
                if !s.is_empty() {
                    names.push(s);
                }
            }
        }
    }
    if names.is_empty() {
        return merged;
    }
    for ov in overrides {
        if !names.iter().any(|s| ov.match_re.search(s)) {
            continue;
        }
        if let Some(excl) = &ov.exclude {
            if names.iter().any(|s| excl.search(s)) {
                continue;
            }
        }
        merged.overlay(ov);
    }
    merged
}

/// 解析 `chain_overrides.center`；严格校验为链首祖先节点，不满足时记警告并忽略。
#[allow(clippy::too_many_arguments)]
pub fn resolve_chain_center(
    center_spec: Option<&str>,
    root_bone: usize,
    flat_group: Option<i32>,
    bones: &[Bone],
    parents: &[i32],
    link: &BTreeMap<usize, usize>,
    alias: &BTreeMap<usize, usize>,
    human_b: &BTreeMap<String, usize>,
    tree: &NodeTree,
    log: &mut Logger,
) -> Option<CenterSpec> {
    let spec = center_spec.filter(|s| !s.is_empty())?;
    if spec == "root" {
        return Some(CenterSpec::Root);
    }
    let nb = bones.len();
    let eff_parent = |b: usize| -> i32 {
        let mut p = parents[b];
        if let Some(fg) = flat_group {
            if p == fg && link.contains_key(&b) {
                p = link[&b] as i32;
            }
        }
        if p >= 0 {
            if let Some(a) = alias.get(&(p as usize)) {
                return *a as i32;
            }
        }
        p
    };
    let mut c_bone: Option<usize> = None;
    if spec == "parent" {
        let p = eff_parent(root_bone);
        if p >= 0 && (p as usize) < nb {
            c_bone = Some(p as usize);
        }
    } else if let Some(&b) = human_b.get(spec) {
        if b < nb {
            c_bone = Some(b);
        }
    } else {
        for (i, b) in bones.iter().enumerate() {
            if b.name == spec || b.name_en == spec {
                c_bone = Some(alias.get(&i).copied().unwrap_or(i));
                if !alias.contains_key(&i) {
                    break;
                }
            }
        }
    }
    let mut valid = false;
    if let Some(c) = c_bone {
        if c != root_bone && c < nb {
            let mut cur = eff_parent(root_bone);
            let mut seen: HashSet<usize> = HashSet::new();
            seen.insert(root_bone);
            while cur >= 0 && (cur as usize) < nb && !seen.contains(&(cur as usize)) {
                if cur as usize == c {
                    valid = true;
                    break;
                }
                seen.insert(cur as usize);
                cur = eff_parent(cur as usize);
            }
        }
    }
    let c_node = if valid {
        c_bone.and_then(|b| tree.bone_node(b))
    } else {
        None
    };
    if c_node.is_none() {
        let root_name = if bones[root_bone].name.is_empty() {
            format!("bone{}", root_bone)
        } else {
            bones[root_bone].name.clone()
        };
        log.log(
            format!(
                "SpringBone 规则：{} 的 center={} 不是链首祖先节点，已忽略",
                root_name, spec
            ),
            Some("warn"),
        );
        return None;
    }
    c_node.map(CenterSpec::Node)
}

/// PMX 刚体旋转（弧度，DirectX 的 Yaw-Pitch-Roll）→ 3x3 矩阵 Ry·Rx·Rz。
pub fn euler_yxz(r: [f64; 3]) -> [f64; 9] {
    let (cx, sx) = (r[0].cos(), r[0].sin());
    let (cy, sy) = (r[1].cos(), r[1].sin());
    let (cz, sz) = (r[2].cos(), r[2].sin());
    let rx = [1.0, 0.0, 0.0, 0.0, cx, -sx, 0.0, sx, cx];
    let ry = [cy, 0.0, sy, 0.0, 1.0, 0.0, -sy, 0.0, cy];
    let rz = [cz, -sz, 0.0, sz, cz, 0.0, 0.0, 0.0, 1.0];
    m3mul(&m3mul(&ry, &rx), &rz)
}

/// 刚体 → `(中心, 半径, 半长轴向量)`，都在 PMX 坐标（T-pose 之后）。
///
/// 球：半长轴为 0；胶囊：沿局部 Y，size = (半径, 圆柱长度)；
/// 盒：近似成沿最长轴的胶囊，半径取另外两轴半长的平均。
pub fn rigid_shape(
    rb: &RigidBody,
    glob: Option<&BTreeMap<usize, ([f64; 9], [f64; 3])>>,
) -> ([f64; 3], f64, [f64; 3]) {
    let rot = euler_yxz([rb.rot[0] as f64, rb.rot[1] as f64, rb.rot[2] as f64]);
    let sx = rb.size[0] as f64;
    let sy = rb.size[1] as f64;
    let sz = rb.size[2] as f64;
    let (r, mut half): (f64, [f64; 3]) = if rb.shape == 0 {
        (sx, [0.0, 0.0, 0.0])
    } else if rb.shape == 2 {
        let ax = [rot[1], rot[4], rot[7]];
        let half = [ax[0] * sy * 0.5, ax[1] * sy * 0.5, ax[2] * sy * 0.5];
        (sx, half)
    } else {
        let ext = [sx, sy, sz];
        let mut k = 0usize;
        let mut best = ext[0];
        for i in 1..3 {
            if ext[i] > best {
                best = ext[i];
                k = i;
            }
        }
        let others: Vec<f64> = (0..3).filter(|&i| i != k).map(|i| ext[i]).collect();
        let r = others.iter().sum::<f64>() / 2.0;
        let ax = [rot[k], rot[3 + k], rot[6 + k]];
        let hl = (ext[k] - r).max(0.0);
        (r, [ax[0] * hl, ax[1] * hl, ax[2] * hl])
    };
    let mut c = [rb.pos[0] as f64, rb.pos[1] as f64, rb.pos[2] as f64];
    if let Some(glob) = glob {
        if rb.bone >= 0 {
            if let Some((m, t)) = glob.get(&(rb.bone as usize)) {
                let q = m3vec(m, &c);
                c = [q[0] + t[0], q[1] + t[1], q[2] + t[2]];
                half = m3vec(m, &half);
            }
        }
    }
    (c, r, half)
}

/// 点 `pt` 到线段 `ab` 的最近点。
pub fn closest_on_segment(pt: [f64; 3], a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let l2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
    if l2 == 0.0 {
        return a;
    }
    let mut t = ((pt[0] - a[0]) * ab[0] + (pt[1] - a[1]) * ab[1] + (pt[2] - a[2]) * ab[2]) / l2;
    t = if t < 0.0 {
        0.0
    } else if t > 1.0 {
        1.0
    } else {
        t
    };
    [a[0] + ab[0] * t, a[1] + ab[1] * t, a[2] + ab[2] * t]
}

/// 取链根骨的中英文名并做 NFKC 归一化（统一全 / 半角片假名）。
pub fn chain_name_text(bones: &[Bone], chain_bones: &[usize]) -> String {
    if bones.is_empty() || chain_bones.is_empty() {
        return String::new();
    }
    let b0 = &bones[chain_bones[0]];
    nfkc(&format!("{} {}", b0.name, b0.name_en))
}

/// 7 类混合分类器：先 NFKC 归一化骨名，再按拓扑 + 语义 + 几何严格优先级归类。
#[allow(clippy::too_many_arguments)]
pub fn classify_chain(
    chain_bones: &[usize],
    anc: &str,
    limb: Option<&(String, String)>,
    bpos: &[[f64; 3]],
    hips_y: Option<f64>,
    is_flat: bool,
    bones: Option<&[Bone]>,
    chain_len_m: Option<f64>,
    classify: Option<&BTreeMap<String, Pattern>>,
    guards: Option<&SpringGuards>,
) -> &'static str {
    let default_cls;
    let cls_re: &BTreeMap<String, Pattern> = if let Some(c) = classify {
        c
    } else {
        default_cls = default_classify();
        &default_cls
    };
    let default_g;
    let g: &SpringGuards = if let Some(g) = guards {
        g
    } else {
        default_g = SpringGuards::default();
        &default_g
    };
    let txt = if let Some(bones) = bones {
        chain_name_text(bones, chain_bones)
    } else {
        String::new()
    };
    let hit = |key: &str| -> bool {
        !txt.is_empty() && cls_re.get(key).map(|pat| pat.search(&txt)).unwrap_or(false)
    };
    if HEAD.contains(&anc) {
        return "hair";
    }
    if ((limb.is_some() && limb.unwrap().1 == "leg") || anc == "hips")
        && hit("soft_tissue")
        && !hit("ribbon")
    {
        return "skip";
    }
    if let Some(l) = limb {
        return if l.1 == "arm" { "arm" } else { "leg" };
    }
    if TORSO.contains(&anc) && hit("sleeve") {
        return "arm";
    }
    if TORSO.contains(&anc) && hit("bust") && !hit("ribbon") {
        if chain_bones.len() as i64 <= g.bust_max_bones
            && chain_len_m.map_or(true, |l| l <= g.bust_max_len)
        {
            return "bust";
        }
    }
    if hit("tail_cape") {
        return "tail_cape";
    }
    if hit("ribbon") {
        return "ribbon";
    }
    if anc == "hips"
        || ((TORSO.contains(&anc) || (anc.is_empty() && is_flat))
            && hips_y.is_some()
            && chain_bones
                .iter()
                .map(|&b| bpos[b][1])
                .fold(f64::INFINITY, f64::min)
                < hips_y.unwrap())
    {
        return "skirt";
    }
    "hair"
}

/// 不依赖场景树节点估算单条链长度（米），供分类器几何门控使用。
#[allow(clippy::too_many_arguments)]
pub fn est_chain_len_m(
    chain_bones: &[usize],
    bones: &[Bone],
    bpos: &[[f64; 3]],
    parents: &[i32],
    children: &[Vec<usize>],
    dyn_rbs: &BTreeMap<usize, usize>,
    human_set: &HashSet<usize>,
    alias: &BTreeMap<usize, usize>,
    up: &[i32],
    link: &BTreeMap<usize, usize>,
    glob: Option<&BTreeMap<usize, ([f64; 9], [f64; 3])>>,
    scale: f64,
) -> f64 {
    let last = chain_bones[chain_bones.len() - 1];
    let real: Vec<usize> = children[last]
        .iter()
        .copied()
        .filter(|c| !dyn_rbs.contains_key(c) && !human_set.contains(c) && !alias.contains_key(c))
        .collect();
    let tpos_pmx = if !real.is_empty() {
        bpos[real[0]]
    } else {
        tail_pos(last, bones, bpos, parents, up, link, glob)
    };
    let mut raw = dist3(bpos[last], tpos_pmx);
    for pair in chain_bones.windows(2) {
        raw += dist3(bpos[pair[0]], bpos[pair[1]]);
    }
    raw * scale
}

/// 链尾没有可用子骨时，造一个 tail 的位置（PMX 坐标）。
pub fn tail_pos(
    b: usize,
    bones: &[Bone],
    bpos: &[[f64; 3]],
    parents: &[i32],
    up: &[i32],
    link: &BTreeMap<usize, usize>,
    glob: Option<&BTreeMap<usize, ([f64; 9], [f64; 3])>>,
) -> [f64; 3] {
    let nb = bones.len();
    let bb = &bones[b];
    let lin = glob.and_then(|g| g.get(&b)).map(|(m, _)| *m).unwrap_or(I3);
    let u = up.get(b).copied().unwrap_or(-1);
    let p = if u >= 0 { u } else { parents[b] };
    let usable = |q: [f64; 3]| -> bool {
        if !link.contains_key(&b) {
            return true;
        }
        if p < 0 {
            return false;
        }
        let pu = p as usize;
        let prev = [
            bpos[b][0] - bpos[pu][0],
            bpos[b][1] - bpos[pu][1],
            bpos[b][2] - bpos[pu][2],
        ];
        let v = [q[0] - bpos[b][0], q[1] - bpos[b][1], q[2] - bpos[b][2]];
        let lp = (prev[0] * prev[0] + prev[1] * prev[1] + prev[2] * prev[2]).sqrt();
        let lv = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        lv >= 0.25 * lp && (prev[0] * v[0] + prev[1] * v[1] + prev[2] * v[2]) >= 0.5 * lp * lv
    };
    if bb.tail_kind == 0 {
        if let Tail::Offset(off) = &bb.tail {
            let off = [off[0] as f64, off[1] as f64, off[2] as f64];
            if off[0] * off[0] + off[1] * off[1] + off[2] * off[2] > 1e-8 {
                let o = m3vec(&lin, &off);
                let q = [bpos[b][0] + o[0], bpos[b][1] + o[1], bpos[b][2] + o[2]];
                if usable(q) {
                    return q;
                }
            }
        }
    } else if let Tail::Bone(idx) = bb.tail {
        if idx >= 0 && (idx as usize) < nb && idx as usize != b {
            let q = bpos[idx as usize];
            let diff = [q[0] - bpos[b][0], q[1] - bpos[b][1], q[2] - bpos[b][2]];
            if diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2] > 1e-8 && usable(q) {
                return q;
            }
        }
    }
    if p >= 0 {
        let pu = p as usize;
        let d = [
            bpos[b][0] - bpos[pu][0],
            bpos[b][1] - bpos[pu][1],
            bpos[b][2] - bpos[pu][2],
        ];
        if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] > 1e-8 {
            return [
                bpos[b][0] + d[0] * 0.5,
                bpos[b][1] + d[1] * 0.5,
                bpos[b][2] + d[2] * 0.5,
            ];
        }
    }
    [bpos[b][0], bpos[b][1] - 0.5, bpos[b][2]]
}

/// 按连续相同的碰撞体掩码签名将链切分为半开区间 `[(lo, hi), ...]`。
pub fn collision_runs(signatures: &[Vec<usize>]) -> Vec<(usize, usize)> {
    if signatures.is_empty() {
        return Vec::new();
    }
    let mut starts = vec![0usize];
    for i in 1..signatures.len() {
        if signatures[i] != signatures[i - 1] {
            starts.push(i);
        }
    }
    let mut out = Vec::with_capacity(starts.len());
    for i in 0..starts.len() {
        let hi = if i + 1 < starts.len() {
            starts[i + 1]
        } else {
            signatures.len()
        };
        out.push((starts[i], hi));
    }
    out
}

/// 按 `seg_min` 抽稀链骨：离上一关节不到 `seg_min` 且碰撞掩码相同的中间骨刚性跟随上一关节。
///
/// 返回 `(保留的关节骨列表, 各节包含的原始骨切片列表)`。
pub fn decimate_chain(
    chain_bones: &[usize],
    pos: &HashMap<usize, [f64; 3]>,
    tpos: [f64; 3],
    seg_min: f64,
    mask_fn: Option<&dyn Fn(usize) -> Vec<usize>>,
) -> (Vec<usize>, Vec<Vec<usize>>) {
    let mut kept_idx = vec![0usize];
    let mut prev_sig = mask_fn.map(|f| f(chain_bones[0]));
    for i in 1..chain_bones.len() {
        let d = dist3(
            pos[&chain_bones[i]],
            pos[&chain_bones[kept_idx[kept_idx.len() - 1]]],
        );
        let sig = mask_fn.map(|f| f(chain_bones[i]));
        if d >= seg_min || (sig != prev_sig && d > 1e-5) {
            kept_idx.push(i);
            prev_sig = sig;
        }
    }
    if kept_idx.len() > 1
        && dist3(pos[&chain_bones[*kept_idx.last().unwrap()]], tpos) < seg_min * 0.5
    {
        let same_mask = match mask_fn {
            None => true,
            Some(f) => {
                f(chain_bones[*kept_idx.last().unwrap()])
                    == f(chain_bones[kept_idx[kept_idx.len() - 2]])
            }
        };
        if same_mask {
            kept_idx.pop();
        }
    }
    let kept: Vec<usize> = kept_idx.iter().map(|&i| chain_bones[i]).collect();
    let mut bounds = kept_idx.clone();
    bounds.push(chain_bones.len());
    let mut segs = Vec::with_capacity(kept.len());
    for i in 0..kept.len() {
        segs.push(chain_bones[bounds[i]..bounds[i + 1]].to_vec());
    }
    (kept, segs)
}

/// 解析 PMX Joint 的旋转限位与弹簧刚度：`bone → [(peer_bone, max_span_deg, spring_rot_mag)]`。
pub fn build_joint_limits(
    rbs: &[RigidBody],
    joints: &[Joint],
    alias: Option<&BTreeMap<usize, usize>>,
) -> HashMap<usize, Vec<(i32, f64, f64)>> {
    let mut out: HashMap<usize, Vec<(i32, f64, f64)>> = HashMap::new();
    let nrb = rbs.len();
    let empty_alias = BTreeMap::new();
    let al: &BTreeMap<usize, usize> = alias.unwrap_or(&empty_alias);
    for jt in joints {
        let ra = jt.rb_a;
        let rb_ = jt.rb_b;
        if !(ra >= 0 && (ra as usize) < nrb && rb_ >= 0 && (rb_ as usize) < nrb) {
            continue;
        }
        let raw_a = rbs[ra as usize].bone;
        let raw_b = rbs[rb_ as usize].bone;
        let ba = if raw_a >= 0 {
            al.get(&(raw_a as usize)).copied().unwrap_or(raw_a as usize) as i32
        } else {
            raw_a
        };
        let bb = if raw_b >= 0 {
            al.get(&(raw_b as usize)).copied().unwrap_or(raw_b as usize) as i32
        } else {
            raw_b
        };
        if ba < 0 || bb < 0 || ba == bb {
            continue;
        }
        let rmin = jt.rot_min;
        let rmax = jt.rot_max;
        let srot = jt.spring_rot;
        let span = (0..3)
            .map(|k| (rmax[k] as f64 - rmin[k] as f64).abs())
            .fold(0.0f64, f64::max);
        let span_deg = span.to_degrees();
        let srot_mag = (0..3)
            .map(|k| (srot[k] as f64).abs())
            .fold(0.0f64, f64::max);
        out.entry(bb as usize)
            .or_default()
            .push((ba, span_deg, srot_mag));
        out.entry(ba as usize)
            .or_default()
            .push((bb, span_deg, srot_mag));
    }
    out
}

/// Guard 4：判断是否为短且全纵向关节极窄限位（`0 < span <= narrow_joint_deg` 且无旋转弹簧）的半刚性饰品。
pub fn is_narrow_joint_chain(
    chain_bones: &[usize],
    parents: &[i32],
    up: &[i32],
    joint_limits: Option<&HashMap<usize, Vec<(i32, f64, f64)>>>,
    guards: &SpringGuards,
    alias: Option<&BTreeMap<usize, usize>>,
) -> bool {
    let Some(jl) = joint_limits else {
        return false;
    };
    if jl.is_empty()
        || guards.narrow_joint_deg.is_none()
        || chain_bones.len() as i64 > guards.narrow_joint_max_bones
    {
        return false;
    }
    let deg = guards.narrow_joint_deg.unwrap();
    let empty_alias = BTreeMap::new();
    let al: &BTreeMap<usize, usize> = alias.unwrap_or(&empty_alias);
    let mut spans: Vec<(f64, f64)> = Vec::new();
    for (i, &b) in chain_bones.iter().enumerate() {
        let pb = if i > 0 {
            up.get(b).copied().unwrap_or(-1)
        } else {
            parents.get(b).copied().unwrap_or(-1)
        };
        let pb_key: i32 = if pb >= 0 {
            al.get(&(pb as usize)).copied().unwrap_or(pb as usize) as i32
        } else {
            pb
        };
        let b_key: usize = al.get(&b).copied().unwrap_or(b);
        if let Some(items) = jl.get(&b_key) {
            for &(peer, sp_deg, sr_mag) in items {
                if peer == pb_key {
                    spans.push((sp_deg, sr_mag));
                }
            }
        }
    }
    if spans.is_empty() {
        return false;
    }
    spans
        .iter()
        .all(|&(sp, sr)| sp > NARROW_JOINT_MIN_DEG && sp <= deg && sr < NARROW_JOINT_SPRING_EPS)
}

/// Guard 3：按 three-vrm 静平衡解析静下坠预算反算单链安全重力上限。
pub fn cap_chain_gravity(
    pts: &[[f64; 3]],
    joints: &[JointParams],
    g_policy: f64,
    budget: Option<f64>,
) -> f64 {
    let Some(budget) = budget else {
        return g_policy;
    };
    if g_policy <= 0.0 {
        return g_policy;
    }
    let mut coeff = 0.0f64;
    let mut acc_ang = 0.0f64;
    for (i, jt) in joints.iter().enumerate() {
        let p0 = pts[i];
        let p1 = pts[i + 1];
        let l = dist3(p0, p1);
        if l < 1e-6 {
            continue;
        }
        let st = jt.stiffness.max(1e-4);
        let cos_down = -(p1[1] - p0[1]) / l;
        let sin_t = if cos_down < 0.0 {
            1.0
        } else {
            (1.0 - cos_down * cos_down).max(0.0).sqrt()
        };
        acc_ang += sin_t / st;
        coeff += l * acc_ang;
    }
    if coeff <= 1e-9 || g_policy * coeff <= budget {
        return g_policy;
    }
    let g_eff = budget / coeff;
    if g_eff < GRAVITY_ZERO_EPS {
        0.0
    } else {
        py_round(g_eff, 4)
    }
}

/// three-vrm 球面归一化小角递推在 60fps 下对应自由振荡频率上限 `max_osc_hz` 的
/// 最大允许角速度 `ω_cap(d)`。
pub fn max_omega_for_hz(drag: f64, max_osc_hz: f64) -> f64 {
    let c = (2.0 * std::f64::consts::PI * max_osc_hz / 60.0).cos();
    let denom = (1e-6f64).max(4.0 * c * c * (1e-4f64).max(1.0 - drag));
    let v = ((2.0 - drag) * (2.0 - drag)) / denom - 1.0;
    v.max(0.05)
}

/// 按类别策略与 Guard 1/2 计算单节 SpringBone 关节参数（不含 node）。
#[allow(clippy::too_many_arguments)]
pub fn segment_joint(
    seg_bones: &[usize],
    length: f64,
    policy: &SpringPolicy,
    stiffness_mul: f64,
    dyn_rbs: &BTreeMap<usize, usize>,
    rbs: &[RigidBody],
    scale: f64,
    guards: Option<&SpringGuards>,
    drag_override: Option<f64>,
    hit_ratio_override: Option<f64>,
) -> JointParams {
    let default_g = SpringGuards::default();
    let g = guards.unwrap_or(&default_g);
    let drag = drag_override.unwrap_or(policy.drag);
    let mut s = (policy.omega * length * 60.0).max(policy.stiff_min);
    if let Some(om_max) = policy.omega_max {
        s = s.min(om_max * length * 60.0);
    }
    s = s.min(policy.stiff_max) * stiffness_mul;
    // Guard 1：乘完 stiffness_mul 之后按 three-vrm 球面归一化方程的自由振荡频率上限封顶。
    if let Some(hz) = g.max_osc_hz {
        if length > 1e-6 {
            let om_cap = max_omega_for_hz(drag, hz);
            s = s.min(om_cap * length * 60.0);
        }
    }
    let stiff = py_round(s.max(0.0), 4);
    let mut rad = 0.0f64;
    for &b in seg_bones {
        let rb_idx = dyn_rbs[&b];
        let r = rigid_shape(&rbs[rb_idx], None).1;
        rad = rad.max(r);
    }
    rad *= scale;
    rad = policy.hit_max.min(policy.hit_min.max(rad));
    // Guard 2：单节碰撞球半径受单节长度上限约束，杜绝短节球比骨长引发表面弹跳共振。
    let ratio = hit_ratio_override.or(g.hit_len_ratio);
    if let Some(ratio) = ratio {
        if length > 1e-6 {
            rad = rad.min(HIT_MIN_RADIUS.max(length * ratio));
        }
    }
    JointParams {
        hit_radius: py_round(rad, 5),
        stiffness: stiff,
        gravity_power: policy.gravity,
        gravity_dir: [0.0, -1.0, 0.0],
        drag_force: py_round(drag, 4),
        node: None,
    }
}

// --------------------------------------------------------------- 碰撞体仓库 --

/// 单个 VRM 碰撞体及其元数据。
#[derive(Clone, Debug)]
pub struct Collider {
    /// 挂载节点号。
    pub node: usize,
    /// 1.0 形状 JSON（`sphere` 或 `capsule`）。
    pub shape: Value,
    /// PMX 碰撞组。
    pub group: u8,
    /// PMX 碰撞掩码。
    pub mask: u16,
    /// VRM 世界坐标：球心或胶囊起点。
    pub world_a: [f64; 3],
    /// 胶囊终点；球体为 `None`。
    pub world_b: Option<[f64; 3]>,
    /// VRM 单位半径。
    pub radius: f64,
    /// 所在骨的 humanoid 骨位名（没有为空串）。
    pub role: String,
    /// 所在骨或其最近 humanoid 祖先骨位名。
    pub anchor: String,
}

impl Collider {
    /// 是否是胶囊。
    pub fn is_capsule(&self) -> bool {
        self.world_b.is_some()
    }
}

/// 碰撞体分组（导出时组装为 JSON）。
#[derive(Clone, Debug)]
pub struct ColliderGroup {
    /// 组名。
    pub name: String,
    /// 组内碰撞体索引。
    pub colliders: Vec<usize>,
}

fn sphere_shape(offset: [f64; 3], radius: f64) -> Value {
    let mut inner = Map::new();
    inner.insert("offset".to_string(), json_vec3(offset));
    inner.insert("radius".to_string(), json!(radius));
    let mut outer = Map::new();
    outer.insert("sphere".to_string(), Value::Object(inner));
    Value::Object(outer)
}

fn capsule_shape(offset: [f64; 3], radius: f64, tail: [f64; 3]) -> Value {
    let mut inner = Map::new();
    inner.insert("offset".to_string(), json_vec3(offset));
    inner.insert("radius".to_string(), json!(radius));
    inner.insert("tail".to_string(), json_vec3(tail));
    let mut outer = Map::new();
    outer.insert("capsule".to_string(), Value::Object(inner));
    Value::Object(outer)
}

/// 复制一份形状并把所有子形状的 `radius` 改为 `rq`（保持键顺序）。
fn shape_with_radius(shape: &Value, rq: f64) -> Value {
    let mut out = shape.clone();
    if let Some(map) = out.as_object_mut() {
        for v in map.values_mut() {
            if let Some(inner) = v.as_object_mut() {
                inner.insert("radius".to_string(), json!(rq));
            }
        }
    }
    out
}

/// 复制一份形状并把 `offset` / `tail` 各分量加上 `tq`。
fn shape_moved(shape: &Value, tq: [f64; 3]) -> Value {
    let mut out = shape.clone();
    if let Some(map) = out.as_object_mut() {
        for v in map.values_mut() {
            if let Some(inner) = v.as_object_mut() {
                for field in ["offset", "tail"] {
                    if let Some(old) = inner.get(field).cloned() {
                        if let Some(arr) = old.as_array() {
                            let vals: Vec<f64> = arr.iter().filter_map(|x| x.as_f64()).collect();
                            if vals.len() >= 3 {
                                inner.insert(
                                    field.to_string(),
                                    json_vec3([vals[0] + tq[0], vals[1] + tq[1], vals[2] + tq[2]]),
                                );
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// 管理基础 PMX 碰撞体、平移 / 缩小衍生副本以及碰撞组去重压缩。
#[derive(Clone, Debug, Default)]
pub struct ColliderBank {
    /// 全部碰撞体（原始在前，衍生副本在后）。
    pub items: Vec<Collider>,
    /// 原始 PMX 碰撞体数量（`0..n_base` 始终保序留存）。
    pub n_base: usize,
    shrunk_cache: HashMap<(usize, u64), usize>,
    moved_cache: HashMap<(usize, [i64; 3]), usize>,
    group_cache: HashMap<Vec<usize>, usize>,
    /// 已生成的碰撞组。
    pub groups: Vec<ColliderGroup>,
}

impl ColliderBank {
    /// 从已有碰撞体列表构造。
    pub fn new(items: Vec<Collider>) -> Self {
        let n_base = items.len();
        ColliderBank {
            items,
            n_base,
            shrunk_cache: HashMap::new(),
            moved_cache: HashMap::new(),
            group_cache: HashMap::new(),
            groups: Vec::new(),
        }
    }

    /// 从 PMX 刚体构造基础碰撞体。
    #[allow(clippy::too_many_arguments)]
    pub fn from_rigid_bodies(
        rbs: &[RigidBody],
        nb: usize,
        alias: &BTreeMap<usize, usize>,
        glob: Option<&BTreeMap<usize, ([f64; 9], [f64; 3])>>,
        scale: f64,
        xf: &SpringTransform,
        tree: &NodeTree,
        vrm_of: &BTreeMap<usize, String>,
        parents: Option<&[i32]>,
    ) -> Self {
        let nearest_role = |mut b: i32| -> String {
            let mut seen: HashSet<usize> = HashSet::new();
            while b >= 0 && (b as usize) < nb && !seen.contains(&(b as usize)) {
                if let Some(role) = vrm_of.get(&(b as usize)) {
                    return role.clone();
                }
                let Some(par) = parents else {
                    break;
                };
                seen.insert(b as usize);
                b = par[b as usize];
            }
            String::new()
        };
        let mut items: Vec<Collider> = Vec::new();
        for rb in rbs {
            let mut b = rb.bone;
            if rb.mode != 0 || !(b >= 0 && (b as usize) < nb) {
                continue;
            }
            let bu = b as usize;
            b = alias.get(&bu).map(|&x| x as i32).unwrap_or(b);
            if b < 0 || b as usize >= nb {
                continue;
            }
            let bu = b as usize;
            let Some(node) = tree.bone_node(bu) else {
                continue;
            };
            let (c, r, half) = rigid_shape(rb, glob);
            let base = tree.node_pos(node);
            let rad = r * scale;
            let half_sq = half[0] * half[0] + half[1] * half[1] + half[2] * half[2];
            let (p0, p1, shape) = if half_sq < 1e-12 {
                let p0 = xf.apply(c);
                (
                    p0,
                    None,
                    sphere_shape([p0[0] - base[0], p0[1] - base[1], p0[2] - base[2]], rad),
                )
            } else {
                let p0 = xf.apply([c[0] - half[0], c[1] - half[1], c[2] - half[2]]);
                let p1 = xf.apply([c[0] + half[0], c[1] + half[1], c[2] + half[2]]);
                (
                    p0,
                    Some(p1),
                    capsule_shape(
                        [p0[0] - base[0], p0[1] - base[1], p0[2] - base[2]],
                        rad,
                        [p1[0] - base[0], p1[1] - base[1], p1[2] - base[2]],
                    ),
                )
            };
            let role = vrm_of.get(&bu).cloned().unwrap_or_default();
            let anchor = if role.is_empty() {
                nearest_role(b)
            } else {
                role.clone()
            };
            items.push(Collider {
                node,
                shape,
                group: rb.group,
                mask: rb.mask,
                world_a: p0,
                world_b: p1,
                radius: rad,
                role,
                anchor,
            });
        }
        Self::new(items)
    }

    /// 按 PMX 碰撞组 / 掩码，返回该动态刚体可碰撞的原始碰撞体索引（双方掩码都允许）。
    pub fn mask_ids_raw(&self, group: u8, mask: u16) -> Vec<usize> {
        self.items[..self.n_base]
            .iter()
            .enumerate()
            .filter(|(_, c)| {
                ((mask as u32 >> c.group as u32) & 1) != 0
                    && ((c.mask as u32 >> group as u32) & 1) != 0
            })
            .map(|(i, _)| i)
            .collect()
    }

    /// 按 PMX 刚体的 group / mask 取可碰撞的原始碰撞体。
    pub fn mask_ids(&self, rb: &RigidBody) -> Vec<usize> {
        self.mask_ids_raw(rb.group, rb.mask)
    }

    /// 点到碰撞体表面的距离（负数 = 在碰撞体内部）。
    pub fn clearance(&self, pt: [f64; 3], ci: usize) -> f64 {
        let c = &self.items[ci];
        let q = match c.world_b {
            None => c.world_a,
            Some(b) => closest_on_segment(pt, c.world_a, b),
        };
        dist3(pt, q) - c.radius
    }

    /// 碰撞体 `ci` 的缩小半径副本（同节点、同位置），相近半径共用一个。
    ///
    /// 半径向下取到 5 mm 的整数倍：向上取整会吃掉让开静止裙片的余量。
    pub fn shrunk(&mut self, ci: usize, r: f64) -> usize {
        let rq = (r * 200.0).floor() / 200.0;
        let key = (ci, rq.to_bits());
        if let Some(&idx) = self.shrunk_cache.get(&key) {
            return idx;
        }
        let src = self.items[ci].clone();
        let shape = shape_with_radius(&src.shape, rq);
        let idx = self.items.len();
        self.items.push(Collider {
            node: src.node,
            shape,
            group: src.group,
            mask: src.mask,
            world_a: src.world_a,
            world_b: src.world_b,
            radius: rq,
            role: src.role,
            anchor: src.anchor,
        });
        self.shrunk_cache.insert(key, idx);
        idx
    }

    /// 碰撞体 `ci` 平移 `t`（VRM 坐标）的副本，挂在同一节点上；平移量按 `grid` 取整共用。
    pub fn moved(&mut self, ci: usize, t: [f64; 3], grid: f64) -> usize {
        let mut q = [0i64; 3];
        let mut tq = [0.0f64; 3];
        for k in 0..3 {
            let qf = py_round(t[k] / grid, 0);
            q[k] = qf as i64;
            tq[k] = qf * grid;
        }
        let key = (ci, q);
        if let Some(&idx) = self.moved_cache.get(&key) {
            return idx;
        }
        let src = self.items[ci].clone();
        let shape = shape_moved(&src.shape, tq);
        let world_a = [
            src.world_a[0] + tq[0],
            src.world_a[1] + tq[1],
            src.world_a[2] + tq[2],
        ];
        let world_b = src
            .world_b
            .map(|b| [b[0] + tq[0], b[1] + tq[1], b[2] + tq[2]]);
        let idx = self.items.len();
        self.items.push(Collider {
            node: src.node,
            shape,
            group: src.group,
            mask: src.mask,
            world_a,
            world_b,
            radius: src.radius,
            role: src.role,
            anchor: src.anchor,
        });
        self.moved_cache.insert(key, idx);
        idx
    }

    /// 碰撞体集合 → colliderGroups 索引列表（相同集合共用一个组）。
    pub fn groups_for(&mut self, ids: &[usize]) -> Vec<usize> {
        if ids.is_empty() {
            return Vec::new();
        }
        let mut key = ids.to_vec();
        key.sort_unstable();
        if let Some(&idx) = self.group_cache.get(&key) {
            return vec![idx];
        }
        let idx = self.groups.len();
        self.groups.push(ColliderGroup {
            name: format!("pmx_collision_{}", idx),
            colliders: key.clone(),
        });
        self.group_cache.insert(key, idx);
        vec![idx]
    }

    /// 裁剪未被引用的衍生副本并重排 colliderGroups 序号；原始 PMX 碰撞体始终保序留存。
    pub fn export(&self) -> (Vec<Value>, Vec<Value>) {
        let mut used: HashSet<usize> = HashSet::new();
        for g in &self.groups {
            for &ci in &g.colliders {
                used.insert(ci);
            }
        }
        let keep: Vec<usize> = (0..self.items.len())
            .filter(|&ci| ci < self.n_base || used.contains(&ci))
            .collect();
        let remap: HashMap<usize, usize> =
            keep.iter().enumerate().map(|(k, &ci)| (ci, k)).collect();
        let colliders: Vec<Value> = keep
            .iter()
            .map(|&ci| {
                let mut m = Map::new();
                m.insert("node".to_string(), json!(self.items[ci].node as u64));
                m.insert("shape".to_string(), self.items[ci].shape.clone());
                Value::Object(m)
            })
            .collect();
        let groups: Vec<Value> = self
            .groups
            .iter()
            .map(|g| {
                let mut m = Map::new();
                m.insert("name".to_string(), json!(g.name));
                m.insert(
                    "colliders".to_string(),
                    Value::Array(
                        g.colliders
                            .iter()
                            .map(|ci| json!(remap[ci] as u64))
                            .collect(),
                    ),
                );
                Value::Object(m)
            })
            .collect();
        (colliders, groups)
    }
}

// ----------------------------------------------------------- 裙片法线与代理 --

/// 挂在裙摆链上的顶点法线主方向估计（单双面都行：n 和 -n 贡献相同）。
#[derive(Clone, Debug, Default)]
pub struct ClothNormals {
    cov: HashMap<usize, [f64; 6]>,
}

impl ClothNormals {
    /// 构造空的法线估计。
    pub fn new() -> Self {
        ClothNormals::default()
    }

    /// 从顶点法线 / 权重估计 `kind == "skirt"` 链上各骨的法线协方差。
    pub fn from_cloth(
        cloth: Option<(&[[f64; 3]], &VertexWeights)>,
        chains: &[Chain],
        xf: &SpringTransform,
    ) -> Self {
        let mut cov: HashMap<usize, [f64; 6]> = HashMap::new();
        let Some((vnrm, vweights)) = cloth else {
            return ClothNormals { cov };
        };
        let want: HashSet<usize> = chains
            .iter()
            .filter(|ch| ch.kind == "skirt")
            .flat_map(|ch| ch.bones.iter().copied())
            .collect();
        if want.is_empty() {
            return ClothNormals { cov };
        }
        for (n, wl) in vnrm.iter().zip(vweights.iter()) {
            for &(b, w) in wl {
                if want.contains(&b) && w > 0.3 {
                    let [x, y, z] = xf.dir(*n);
                    let c = cov.entry(b).or_insert([0.0; 6]);
                    let vals = [x * x, y * y, z * z, x * y, x * z, y * z];
                    for k in 0..6 {
                        c[k] += w * vals[k];
                    }
                }
            }
        }
        ClothNormals { cov }
    }

    /// 是否有任何裙片的法线样本。
    pub fn is_empty(&self) -> bool {
        self.cov.is_empty()
    }

    /// 链上裙片的水平法线（单位向量，方向未定）；顶点太少或裙片接近水平时 `None`。
    pub fn normal_for(&self, chain_bones: &[usize], guess: [f64; 3]) -> Option<[f64; 3]> {
        let mut c = [0.0f64; 6];
        for &b in chain_bones {
            if let Some(v) = self.cov.get(&b) {
                for k in 0..6 {
                    c[k] += v[k];
                }
            }
        }
        if c[0] + c[1] + c[2] < 1.0 {
            return None;
        }
        let m = [c[0], c[3], c[4], c[3], c[1], c[5], c[4], c[5], c[2]];
        let mut v = guess;
        for _ in 0..30 {
            v = m3vec(&m, &v);
            let s = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            let s = if s == 0.0 { 1.0 } else { s };
            v = [v[0] / s, v[1] / s, v[2] / s];
        }
        let h = v[0].hypot(v[2]);
        if h < 0.6 {
            return None;
        }
        Some([v[0] / h, 0.0, v[2] / h])
    }

    /// 裙摆链 × 腿部胶囊：把腿平移到「静止时从裙片法线方向正对这条链」的位置。
    ///
    /// 平移量不超过腿半径 × `max_ratio`，不然真正的腿会从让出来的那一侧穿过裙子。
    pub fn leg_proxy_shift(
        col: &Collider,
        pts: &[[f64; 3]],
        normal: [f64; 3],
        max_ratio: f64,
    ) -> Option<[f64; 3]> {
        let a = col.world_a;
        let b = col.world_b?;
        let r = col.radius;
        let mut best: Option<(f64, [f64; 3], [f64; 3])> = None;
        for &q in pts {
            let l_ = closest_on_segment(q, a, b);
            let d = dist3(q, l_);
            if best.is_none() || d < best.unwrap().0 {
                best = Some((d, q, l_));
            }
        }
        let (_, q, l_) = best?;
        let vh = [q[0] - l_[0], 0.0, q[2] - l_[2]];
        let m = vh[0].hypot(vh[2]);
        if m < 1e-6 {
            return None;
        }
        let n = if normal[0] * vh[0] + normal[2] * vh[2] >= 0.0 {
            normal
        } else {
            [-normal[0], -normal[1], -normal[2]]
        };
        let mut t = [vh[0] - n[0] * m, vh[1] - n[1] * m, vh[2] - n[2] * m];
        let tl = t[0].hypot(t[2]);
        let cap = r * max_ratio;
        if tl > cap {
            t = [t[0] * cap / tl, t[1] * cap / tl, t[2] * cap / tl];
        }
        if tl.min(cap) >= 0.005 {
            Some(t)
        } else {
            None
        }
    }
}

// --------------------------------------------------------------- 纯计算管线 --

/// 平铺物理骨按刚体关节推断链上一节（纯函数，不修改场景树）。
///
/// 有的模型（裙摆最常见）把物理骨直接挂在同一个父骨下，链的上下关系只在刚体间的关节里。
/// 只处理整组平铺的父骨（至少 [`FLAT_MIN`] 根且组内无任何物理子骨）。
pub fn link_flat_bones(
    dyn_rbs: &BTreeMap<usize, usize>,
    parents: &[i32],
    children: &[Vec<usize>],
    bpos: &[[f64; 3]],
    rbs: &[RigidBody],
    joints: &[Joint],
) -> BTreeMap<usize, usize> {
    let nb = parents.len();
    let mut groups: HashMap<i32, Vec<usize>> = HashMap::new();
    for &b in dyn_rbs.keys() {
        let p = parents[b];
        if p < 0 || !dyn_rbs.contains_key(&(p as usize)) {
            groups.entry(p).or_default().push(b);
        }
    }
    let mut flat: HashSet<i32> = HashSet::new();
    for (&p, bs) in &groups {
        if bs.len() >= FLAT_MIN
            && !bs
                .iter()
                .any(|b| children[*b].iter().any(|c| dyn_rbs.contains_key(c)))
        {
            flat.insert(p);
        }
    }
    if flat.is_empty() {
        return BTreeMap::new();
    }
    let mut best: HashMap<usize, ((f64, f64), usize)> = HashMap::new();
    for j in joints {
        let ra = j.rb_a;
        let rb_ = j.rb_b;
        if !(ra >= 0 && (ra as usize) < rbs.len() && rb_ >= 0 && (rb_ as usize) < rbs.len()) {
            continue;
        }
        let a = rbs[ra as usize].bone;
        let b = rbs[rb_ as usize].bone;
        for (lo, hi) in [(a, b), (b, a)] {
            if lo < 0 || hi < 0 {
                continue;
            }
            let (lo, hi) = (lo as usize, hi as usize);
            // 两根都在同一个平铺组里（裙边和垂在上面的飘带也常用关节连着，不是一条链）。
            if !dyn_rbs.contains_key(&lo)
                || !dyn_rbs.contains_key(&hi)
                || lo == hi
                || lo >= nb
                || hi >= nb
                || !flat.contains(&parents[lo])
                || parents[hi] != parents[lo]
            {
                continue;
            }
            let d = dist3(bpos[lo], bpos[hi]);
            if d < 1e-6 || bpos[hi][1] - bpos[lo][1] < 0.2 * d {
                continue;
            }
            let pp = parents[lo];
            let up_ = (bpos[hi][1] - bpos[lo][1]) / d;
            if up_ < 0.5 {
                let ok = pp >= 0
                    && (pp as usize) < nb
                    && bpos[pp as usize][1] > bpos[hi][1] + 0.1 * d
                    && dist3(bpos[lo], bpos[pp as usize]) - dist3(bpos[hi], bpos[pp as usize])
                        >= 0.25 * d;
                if !ok {
                    continue;
                }
            }
            let replace = match best.get(&lo) {
                None => true,
                Some(&((best_up, best_negd), _)) => {
                    up_ > best_up || (up_ == best_up && -d > best_negd)
                }
            };
            if replace {
                best.insert(lo, ((up_, -d), hi));
            }
        }
    }
    let mut link: HashMap<usize, usize> = best.iter().map(|(&k, &((_, _), v))| (k, v)).collect();
    let keys: Vec<usize> = {
        let mut k: Vec<usize> = link.keys().copied().collect();
        k.sort_unstable();
        k
    };
    for b in keys {
        let mut seen: HashSet<usize> = HashSet::new();
        seen.insert(b);
        let mut p: i32 = match link.get(&b) {
            Some(&v) => v as i32,
            None => continue,
        };
        while p >= 0 && !seen.contains(&(p as usize)) {
            seen.insert(p as usize);
            let pu = p as usize;
            if pu >= nb {
                break;
            }
            let pp = parents[pu];
            p = if pp >= 0 && dyn_rbs.contains_key(&(pp as usize)) {
                pp
            } else {
                link.get(&pu).map(|&v| v as i32).unwrap_or(-1)
            };
        }
        if p >= 0 {
            link.remove(&b);
        }
    }
    link.into_iter().collect()
}

fn dyn_depth(b: usize, dkids: &[Vec<usize>], memo: &mut HashMap<usize, usize>) -> usize {
    if let Some(&d) = memo.get(&b) {
        return d;
    }
    let mut mx = 0usize;
    if let Some(kids) = dkids.get(b) {
        for &c in kids {
            mx = mx.max(dyn_depth(c, dkids, memo));
        }
    }
    let d = 1 + mx;
    memo.insert(b, d);
    d
}

/// 按物理父子 / 关节连链拆出所有链并分类，返回 `(chains, skipped_lower, up)`。
#[allow(clippy::too_many_arguments)]
pub fn discover_chains(
    nb: usize,
    dyn_rbs: &BTreeMap<usize, usize>,
    parents: &[i32],
    link: &BTreeMap<usize, usize>,
    bpos: &[[f64; 3]],
    human_b: &BTreeMap<String, usize>,
    vrm_of: &BTreeMap<usize, String>,
    include_lower: bool,
    bones: Option<&[Bone]>,
    children: Option<&[Vec<usize>]>,
    glob: Option<&BTreeMap<usize, ([f64; 9], [f64; 3])>>,
    scale: f64,
    human_set: Option<&HashSet<usize>>,
    alias: Option<&BTreeMap<usize, usize>>,
    cfg: Option<&SpringConfig>,
) -> (Vec<Chain>, usize, Vec<i32>) {
    let mut up = vec![-1i32; nb];
    for b in 0..nb {
        let p = parents[b];
        up[b] = if p >= 0 && dyn_rbs.contains_key(&(p as usize)) {
            p
        } else {
            link.get(&b).map(|&x| x as i32).unwrap_or(-1)
        };
    }
    let mut dkids: Vec<Vec<usize>> = vec![Vec::new(); nb];
    for &c in dyn_rbs.keys() {
        let u = up[c];
        if u >= 0 && (u as usize) < nb {
            dkids[u as usize].push(c);
        }
    }
    let children_owned: Option<Vec<Vec<usize>>> = if children.is_none() && bones.is_some() {
        let mut ch = vec![Vec::new(); nb];
        for (i, &p) in parents.iter().enumerate() {
            if p >= 0 && (p as usize) < nb {
                ch[p as usize].push(i);
            }
        }
        Some(ch)
    } else {
        None
    };
    let children_ref: Option<&[Vec<usize>]> = children.or(children_owned.as_deref());
    let hset_owned: HashSet<usize>;
    let hset: &HashSet<usize> = if let Some(h) = human_set {
        h
    } else {
        hset_owned = human_b.values().copied().collect();
        &hset_owned
    };
    let empty_alias: BTreeMap<usize, usize> = BTreeMap::new();
    let alias_ref: &BTreeMap<usize, usize> = alias.unwrap_or(&empty_alias);
    let default_cfg;
    let c: &SpringConfig = if let Some(cfg) = cfg {
        cfg
    } else {
        default_cfg = SpringConfig {
            include_lower: true,
            stiffness_mul: 1.0,
            hair_arm_collide: SpringGuards::default().hair_arm_collide,
            shrink_leg_col: SpringGuards::default().shrink_leg_col,
            leg_proxy: SpringGuards::default().leg_proxy,
            leg_proxy_max: SpringGuards::default().leg_proxy_max,
            leg_proxy_grid: 0.005,
            policies: default_policies(),
            classify: default_classify(),
            guards: SpringGuards::default(),
            chain_overrides: Vec::new(),
        };
        &default_cfg
    };
    let anchor = |mut p: i32| -> String {
        let mut seen: HashSet<i32> = HashSet::new();
        while p >= 0 && !seen.contains(&p) {
            if let Some(role) = vrm_of.get(&(p as usize)) {
                return role.clone();
            }
            seen.insert(p);
            let idx = p as usize;
            if idx >= parents.len() {
                break;
            }
            p = parents[idx];
        }
        String::new()
    };
    let mut depth_memo: HashMap<usize, usize> = HashMap::new();
    let hips_y = human_b.get("hips").map(|&b| bpos[b][1]);
    let mut pending: VecDeque<usize> = (0..nb)
        .filter(|&b| dyn_rbs.contains_key(&b) && up[b] < 0)
        .collect();
    let mut chains: Vec<Chain> = Vec::new();
    let mut used: HashSet<usize> = HashSet::new();
    let mut skipped_lower = 0usize;
    while let Some(r) = pending.pop_front() {
        if used.contains(&r) {
            continue;
        }
        let mut chain_bones = vec![r];
        used.insert(r);
        let mut cur = r;
        loop {
            let mut keyed: Vec<(usize, usize, f64)> = dkids[cur]
                .iter()
                .copied()
                .filter(|c| !used.contains(c))
                .map(|c| {
                    let depth = dyn_depth(c, &dkids, &mut depth_memo);
                    (c, depth, dist3(bpos[cur], bpos[c]))
                })
                .collect();
            if keyed.is_empty() {
                break;
            }
            keyed.sort_by(|a, b| {
                b.1.cmp(&a.1)
                    .then_with(|| a.2.partial_cmp(&b.2).unwrap_or(Ordering::Equal))
            });
            let kids: Vec<usize> = keyed.iter().map(|x| x.0).collect();
            pending.extend(kids[1..].iter().copied());
            cur = kids[0];
            chain_bones.push(cur);
            used.insert(cur);
        }
        let anc = anchor(parents[r]);
        let limb = limb_of(&anc);
        let flat_group = if chain_bones.iter().any(|b| link.contains_key(b)) {
            Some(parents[r])
        } else {
            None
        };
        let ov = match_chain_overrides(&chain_bones, bones, &c.chain_overrides);
        if ov.enabled == Some(false) {
            continue;
        }
        let clen = if bones.is_some() {
            Some(est_chain_len_m(
                &chain_bones,
                bones.unwrap(),
                bpos,
                parents,
                children_ref.unwrap(),
                dyn_rbs,
                hset,
                alias_ref,
                &up,
                link,
                glob,
                scale,
            ))
        } else {
            None
        };
        let mut kind = classify_chain(
            &chain_bones,
            &anc,
            limb.as_ref(),
            bpos,
            hips_y,
            flat_group.is_some(),
            bones,
            clen,
            Some(&c.classify),
            Some(&c.guards),
        )
        .to_string();
        if let Some(k) = &ov.kind {
            kind = k.clone();
        } else if kind == "skip" {
            continue;
        }
        if !c.policies.contains_key(&kind) {
            kind = "hair".to_string();
        }
        if kind == "skirt" && !include_lower {
            skipped_lower += 1;
            continue;
        }
        chains.push(Chain {
            bones: chain_bones,
            kind,
            anchor: anc,
            limb,
            flat_group,
            override_: ov,
        });
    }
    (chains, skipped_lower, up)
}

/// 单条物理链的纯计算规划（抽稀、硬度、五条护栏、按碰撞掩码切链、碰撞筛选、腿部代理与半径收缩）。
///
/// 返回 `list[ChainPlan]`；这里只借用 `tree` 读取节点，不产生任何树副作用。
#[allow(clippy::too_many_arguments)]
pub fn plan_chain(
    chain: &Chain,
    cfg: &SpringConfig,
    bones: &[Bone],
    rbs: &[RigidBody],
    dyn_rbs: &BTreeMap<usize, usize>,
    parents: &[i32],
    children: &[Vec<usize>],
    human_set: &HashSet<usize>,
    alias: &BTreeMap<usize, usize>,
    bpos: &[[f64; 3]],
    glob: Option<&BTreeMap<usize, ([f64; 9], [f64; 3])>>,
    scale: f64,
    xf: &SpringTransform,
    tree: &NodeTree,
    up: &[i32],
    link: &BTreeMap<usize, usize>,
    bank: &mut ColliderBank,
    cloth_normals: &ClothNormals,
    hips_pos: [f64; 3],
    stats: &mut SpringStats,
    joint_limits: Option<&HashMap<usize, Vec<(i32, f64, f64)>>>,
    hips_y_vrm: Option<f64>,
    mut kept_base_by_bone: Option<&mut HashMap<usize, HashSet<usize>>>,
    human_b: &BTreeMap<String, usize>,
    log: &mut Logger,
) -> Vec<ChainPlan> {
    let guards = &cfg.guards;
    let mut policy = cfg.policies.get(&chain.kind).copied().unwrap_or_default();
    let ov = &chain.override_;
    let mut chain_bones: Vec<usize> = chain.bones.clone();
    let orig_root = chain_bones[0];
    let pin = ov.pin_roots.unwrap_or(0);
    if pin > 0 {
        if pin as usize >= chain_bones.len() {
            return Vec::new();
        }
        chain_bones = chain_bones[pin as usize..].to_vec();
    }
    if chain_bones.iter().any(|&b| tree.bone_node(b).is_none()) {
        return Vec::new();
    }
    let last = *chain_bones.last().unwrap();
    let real: Vec<usize> = children[last]
        .iter()
        .copied()
        .filter(|c| {
            !dyn_rbs.contains_key(c)
                && !human_set.contains(c)
                && !alias.contains_key(c)
                && tree.bone_node(*c).is_some()
        })
        .collect();
    let (tail_node, tpos, virtual_name) = if let Some(&c) = real.first() {
        let tn = tree.bone_node(c).unwrap();
        (Some(tn), tree.node_pos(tn), None)
    } else {
        let tpos = xf.apply(tail_pos(last, bones, bpos, parents, up, link, glob));
        let base_name = if bones[last].name.is_empty() {
            "bone"
        } else {
            bones[last].name.as_str()
        };
        (None, tpos, Some(format!("{}_tail", base_name)))
    };
    let mut pos: HashMap<usize, [f64; 3]> = HashMap::new();
    for &b in &chain_bones {
        pos.insert(b, xf.apply(bpos[b]));
    }
    let mut length = dist3(pos[&last], tpos);
    for pair in chain_bones.windows(2) {
        length += dist3(pos[&pair[0]], pos[&pair[1]]);
    }
    let min_len = if chain.kind == "skirt" && up.get(orig_root).copied().unwrap_or(-1) >= 0 {
        policy.min_len.min(SKIRT_BRANCH_MIN_LEN)
    } else {
        policy.min_len
    };
    if length < min_len {
        stats.tiny += 1;
        return Vec::new();
    }

    // 极短裙边 / 腰侧短裙饰降刚度、提阻尼、缩球，不套用大长裙高硬度。
    let mut hit_ratio_ov: Option<f64> = None;
    if chain.kind == "skirt" {
        if let Some(ss_len) = guards.short_skirt_len {
            if ss_len != 0.0 && length < ss_len {
                let mut ss_om_max = guards.short_skirt_omega_max;
                if let (Some(p), Some(s)) = (policy.omega_max, ss_om_max) {
                    ss_om_max = Some(p.min(s));
                } else if ss_om_max.is_none() {
                    ss_om_max = policy.omega_max;
                }
                policy.omega = policy.omega.min(guards.short_skirt_omega);
                policy.drag = policy.drag.max(guards.short_skirt_drag);
                policy.omega_max = ss_om_max;
                if let Some(r) = guards.short_skirt_hit_ratio {
                    hit_ratio_ov = Some(match guards.hit_len_ratio {
                        Some(h) => h.min(r),
                        None => r,
                    });
                }
            }
        }
    }

    // 逐链规则覆写（在短裙自动软化之后叠加，仍受 Guard 1/2/3 数学稳定性护栏保护）。
    if let Some(v) = ov.omega {
        if let Some(om_max) = policy.omega_max {
            if v > om_max {
                policy.omega_max = Some(v);
            }
        }
        policy.omega = v;
    }
    if let Some(v) = ov.hit_max {
        if v < policy.hit_min {
            policy.hit_min = v;
        }
        policy.hit_max = v;
    }
    if let Some(v) = ov.drag {
        policy.drag = v;
    }
    if let Some(v) = ov.gravity {
        policy.gravity = v;
    }
    if let Some(v) = ov.collide {
        policy.collide = v;
    }

    let excl_roles: Option<&HashSet<String>> = ov
        .exclude_collider_roles
        .as_ref()
        .filter(|roles| !roles.is_empty());
    let on_head = HEAD.contains(&chain.anchor.as_str());
    let is_lower_anchor =
        chain.anchor == "hips" || chain.limb.as_ref().map(|l| l.1 == "leg").unwrap_or(false);
    let split_by_mask = policy.collide && MASK_SPLIT_KINDS.contains(&chain.kind.as_str());
    let mask_by_bone: Option<HashMap<usize, Vec<usize>>> = if split_by_mask {
        let mut out: HashMap<usize, Vec<usize>> = HashMap::new();
        for &b in &chain_bones {
            let rb_idx = dyn_rbs[&b];
            let mut raw_ids = bank.mask_ids(&rbs[rb_idx]);
            if guards.prune_unreachable_colliders && is_lower_anchor {
                raw_ids.retain(|&ci| {
                    let col = &bank.items[ci];
                    let key = if col.anchor.is_empty() {
                        col.role.as_str()
                    } else {
                        col.anchor.as_str()
                    };
                    key != "head" && key != "neck"
                });
            }
            if let Some(ex) = excl_roles {
                raw_ids.retain(|&ci| {
                    let col = &bank.items[ci];
                    let key = if col.anchor.is_empty() {
                        col.role.as_str()
                    } else {
                        col.anchor.as_str()
                    };
                    !ex.contains(&collider_role_bucket(key))
                });
            }
            out.insert(b, raw_ids);
        }
        Some(out)
    } else {
        None
    };
    let (kept, segs) = if let Some(mb) = &mask_by_bone {
        let f = |b: usize| mb[&b].clone();
        decimate_chain(&chain_bones, &pos, tpos, policy.seg_min, Some(&f))
    } else {
        decimate_chain(&chain_bones, &pos, tpos, policy.seg_min, None)
    };
    stats.joints_mmd += chain_bones.len();
    stats.joints_vrm += kept.len();

    let narrow_drag =
        is_narrow_joint_chain(&chain_bones, parents, up, joint_limits, guards, Some(alias));
    let long_chain = guards
        .long_chain_joints
        .map(|n| kept.len() as i64 >= n)
        .unwrap_or(false);
    let half_idx = kept.len() / 2;
    let mut pts: Vec<[f64; 3]> = kept.iter().map(|b| pos[b]).collect();
    pts.push(tpos);
    let mut joints: Vec<JointParams> = Vec::with_capacity(kept.len());
    for (i, &b) in kept.iter().enumerate() {
        let mut drag_i = policy.drag;
        if ov.drag.is_none() {
            if narrow_drag {
                drag_i = drag_i.max(guards.narrow_joint_drag);
            }
            if long_chain && i >= half_idx {
                drag_i = drag_i.max(guards.long_chain_drag);
            }
        }
        let mut jt = segment_joint(
            &segs[i],
            dist3(pts[i], pts[i + 1]),
            &policy,
            cfg.stiffness_mul,
            dyn_rbs,
            rbs,
            scale,
            Some(guards),
            Some(drag_i),
            hit_ratio_ov,
        );
        jt.node = tree.bone_node(b);
        joints.push(jt);
    }

    // Guard 3：解析静下坠预算限幅单链重力。
    let g_eff = cap_chain_gravity(&pts, &joints, policy.gravity, guards.gravity_rest_budget);
    if g_eff != policy.gravity {
        for jt in &mut joints {
            jt.gravity_power = g_eff;
        }
    }
    let mut tail_joint = joints.last().cloned().expect("链至少有一个关节");
    tail_joint.node = tail_node;
    joints.push(tail_joint);

    let (signatures, runs) = if split_by_mask {
        let mb = mask_by_bone.as_ref().unwrap();
        let signatures: Vec<Vec<usize>> = kept.iter().map(|b| mb[b].clone()).collect();
        let runs = collision_runs(&signatures);
        (signatures, runs)
    } else {
        let root_sig: Vec<usize> = if policy.collide {
            let rb_idx = dyn_rbs[&chain_bones[0]];
            bank.mask_ids(&rbs[rb_idx])
        } else {
            Vec::new()
        };
        let signatures = vec![root_sig; kept.len()];
        let runs = if kept.is_empty() {
            Vec::new()
        } else {
            vec![(0, kept.len())]
        };
        (signatures, runs)
    };
    let mut bounds: Vec<usize> = vec![0];
    for seg in &segs {
        bounds.push(bounds[bounds.len() - 1] + seg.len());
    }
    let parent_dyn = if pin > 0 {
        -1
    } else {
        up.get(chain_bones[0]).copied().unwrap_or(-1)
    };
    let parent_kept: Option<HashSet<usize>> = match kept_base_by_bone.as_deref() {
        Some(kb) if parent_dyn >= 0 => kb.get(&(parent_dyn as usize)).cloned(),
        _ => None,
    };
    let chain_center = resolve_chain_center(
        ov.center.as_deref(),
        chain_bones[0],
        chain.flat_group,
        bones,
        parents,
        link,
        alias,
        human_b,
        tree,
        log,
    );
    let mut run_dropped_overlap: HashSet<usize> = HashSet::new();
    let whole_normal: Option<[f64; 3]> = if chain.kind == "skirt" && !cloth_normals.is_empty() {
        let mid = pts[pts.len() / 2];
        cloth_normals.normal_for(
            &chain_bones,
            [mid[0] - hips_pos[0] + 1e-3, 0.0, mid[2] - hips_pos[2]],
        )
    } else {
        None
    };
    let mut plans: Vec<ChainPlan> = Vec::new();
    for (run_i, &(lo, hi)) in runs.iter().enumerate() {
        let run_bones = &chain_bones[bounds[lo]..bounds[hi]];
        let run_pts = &pts[lo..hi + 1];
        let mut run_joints = joints[lo..hi + 1].to_vec();
        let mut run_len = 0.0;
        for k in 0..run_pts.len() - 1 {
            run_len += dist3(run_pts[k], run_pts[k + 1]);
        }
        let root_y = run_pts[0][1];
        let min_y_reach = root_y - run_len - REACH_MARGIN;
        let max_y_reach = root_y + run_len + REACH_MARGIN;
        let normal = whole_normal;
        let mut ids: Vec<usize> = Vec::new();
        let mut run_kept: HashSet<usize> = HashSet::new();
        let candidates: &[usize] = if policy.collide && !signatures.is_empty() {
            &signatures[lo]
        } else {
            &[]
        };
        for &base_ci in candidates {
            if run_i == 0 {
                if let Some(pk) = &parent_kept {
                    // 父动态链未避让该碰撞体（掩码未开或静止重叠已舍弃），分叉子链同步跳过。
                    if !pk.contains(&base_ci) {
                        continue;
                    }
                }
            }
            if run_i > 0 && run_dropped_overlap.contains(&base_ci) {
                // 同链上游段因静止重叠舍弃的碰撞体，下游掩码续段同步跳过。
                continue;
            }
            let mut ci = base_ci;
            let mut col = bank.items[ci].clone();
            let col_role = if col.anchor.is_empty() {
                col.role.clone()
            } else {
                col.anchor.clone()
            };
            if let Some(ex) = excl_roles {
                if ex.contains(&collider_role_bucket(&col_role)) {
                    continue;
                }
            }
            if let Some(limb) = &chain.limb {
                if limb_of(&col_role).as_ref() == Some(limb) {
                    continue;
                }
            }
            if on_head
                && !cfg.hair_arm_collide
                && limb_of(&col_role).map(|l| l.1 == "arm").unwrap_or(false)
            {
                continue;
            }
            // Guard 5c：保守几何跨区不可达裁剪。
            if guards.prune_unreachable_colliders && !col_role.is_empty() {
                if on_head && hips_y_vrm.is_some() && min_y_reach > hips_y_vrm.unwrap() {
                    if LEG_PARTS.iter().any(|k| col_role.contains(k)) {
                        continue;
                    }
                } else if is_lower_anchor && (col_role == "head" || col_role == "neck") {
                    let col_ymin = (match col.world_b {
                        Some(b) => col.world_a[1].min(b[1]),
                        None => col.world_a[1],
                    }) - col.radius;
                    if max_y_reach < col_ymin {
                        continue;
                    }
                }
            }
            let mut proxied = false;
            if let Some(normal) = normal {
                if (col_role.contains("UpperLeg") || col_role.contains("LowerLeg"))
                    && col.is_capsule()
                {
                    if let Some(t) = ClothNormals::leg_proxy_shift(
                        &col,
                        &run_pts[1..],
                        normal,
                        cfg.leg_proxy_max,
                    ) {
                        ci = bank.moved(ci, t, cfg.leg_proxy_grid);
                        col = bank.items[ci].clone();
                        proxied = true;
                    }
                }
            }
            // 只看各节尾端：SpringBone 在尾端位置按 hitRadius 检测，链根钉在父骨上不会被推。
            let mut minc = f64::INFINITY;
            for pt in &run_pts[1..] {
                minc = minc.min(bank.clearance(*pt, ci));
            }
            if minc > 0.0 {
                ids.push(ci);
                run_kept.insert(base_ci);
                if proxied {
                    stats.proxy += 1;
                }
                continue;
            }
            // Guard 5b：贴腿的短裙 / 垂胯飘带 / 尾披风静止重叠时，缩小大腿碰撞体而非直接舍弃。
            let r0 = col.radius;
            let r1 = r0 + minc - SHRINK_LEG_MARGIN;
            if cfg.shrink_leg_col
                && guards.shrink_leg_col_kinds.iter().any(|k| k == &chain.kind)
                && col_role.contains("UpperLeg")
                && r1 >= SHRINK_LEG_MIN_RADIUS.max(r0 * SHRINK_LEG_MIN_RATIO)
            {
                ids.push(bank.shrunk(ci, r1));
                run_kept.insert(base_ci);
                if proxied {
                    stats.proxy += 1;
                }
            } else {
                stats.dropped += 1;
                run_dropped_overlap.insert(base_ci);
            }
        }
        if let Some(kb) = kept_base_by_bone.as_deref_mut() {
            for &b in run_bones {
                kb.insert(b, run_kept.clone());
            }
        }
        // 只缩静止时确实贴着碰撞体的那几节（按最近碰撞体一次收缩，与碰撞体遍历顺序无关）。
        if !ids.is_empty() {
            for i in 0..run_joints.len() - 1 {
                let mut min_c = f64::INFINITY;
                for &ci in &ids {
                    min_c = min_c.min(bank.clearance(run_pts[i + 1], ci));
                }
                if min_c < run_joints[i].hit_radius {
                    run_joints[i].hit_radius =
                        py_round(HIT_MIN_RADIUS.max(min_c * HIT_CLEARANCE_RATIO), 5);
                    stats.shrunk += 1;
                }
            }
        }
        let last_joint_idx = run_joints.len() - 1;
        run_joints[last_joint_idx].hit_radius = run_joints[last_joint_idx - 1].hit_radius;
        if chain.kind == "skirt" {
            stats.lower += 1;
        }
        *stats.by_kind.entry(chain.kind.clone()).or_insert(0) += 1;

        let is_last_run = hi == kept.len();
        let run_last_bone;
        let run_tail_node;
        let run_virtual_name;
        let run_next_node;
        if is_last_run {
            run_last_bone = last;
            run_tail_node = tail_node;
            run_virtual_name = virtual_name.clone();
            run_next_node = None;
        } else {
            run_last_bone = kept[hi - 1];
            run_next_node = run_joints[last_joint_idx].node;
            run_joints[last_joint_idx].node = None;
            run_tail_node = None;
            let base = if bones[run_last_bone].name.is_empty() {
                "bone"
            } else {
                bones[run_last_bone].name.as_str()
            };
            run_virtual_name = Some(format!("{}_split_tail", base));
        }
        plans.push(ChainPlan {
            name: bones[run_bones[0]].name.clone(),
            kind: chain.kind.clone(),
            last_bone: run_last_bone,
            joints: run_joints,
            tail_node: run_tail_node,
            tail_pos: run_pts[run_pts.len() - 1],
            virtual_tail_name: run_virtual_name,
            collider_ids: ids,
            flat_group: chain.flat_group,
            next_node: run_next_node,
            center: chain_center.clone(),
        });
    }
    plans
}

/// 统计无法在 SpringBone 中表达的链间横向关节数（排除同骨双刚体）。
pub fn count_cross_joints(
    joints: &[Joint],
    rbs: &[RigidBody],
    dyn_rbs: &BTreeMap<usize, usize>,
    nb: usize,
    up: &[i32],
) -> usize {
    let mut cross = 0usize;
    for j in joints {
        let a = j.rb_a;
        let b = j.rb_b;
        if a >= 0 && (a as usize) < rbs.len() && b >= 0 && (b as usize) < rbs.len() {
            let ba = rbs[a as usize].bone;
            let bb = rbs[b as usize].bone;
            if ba != bb
                && ba >= 0
                && bb >= 0
                && dyn_rbs.contains_key(&(ba as usize))
                && dyn_rbs.contains_key(&(bb as usize))
                && (ba as usize) < nb
                && (bb as usize) < nb
                && up[bb as usize] != ba
                && up[ba as usize] != bb
            {
                cross += 1;
            }
        }
    }
    cross
}

fn center_to_value(center: &CenterSpec) -> Value {
    match center {
        CenterSpec::Root => json!("root"),
        CenterSpec::Node(n) => json!(*n as u64),
    }
}

/// 副作用收口：仅在确实有输出链时改挂父子关系、创建虚拟尾节点并组装 VRMC_springBone。
pub fn emit_springs(
    plans: &mut [ChainPlan],
    link: &BTreeMap<usize, usize>,
    parents: &[i32],
    tree: &mut NodeTree,
    set_parent: bool,
    bank: &mut ColliderBank,
    stats: &mut SpringStats,
) -> (Value, usize, usize) {
    let mut active_flat: HashSet<i32> = HashSet::new();
    for p in plans.iter() {
        if let Some(fg) = p.flat_group {
            active_flat.insert(fg);
        }
    }
    if set_parent && !active_flat.is_empty() {
        for (&b, &a) in link.iter() {
            if b >= parents.len() {
                continue;
            }
            if !active_flat.contains(&parents[b]) {
                continue;
            }
            let nb_node = tree.bone_node(b);
            let na_node = tree.bone_node(a);
            if let (Some(nb_node), Some(na_node)) = (nb_node, na_node) {
                tree.set_parent(nb_node, Some(na_node));
                stats.linked += 1;
            }
        }
    }
    let mut springs: Vec<Value> = Vec::new();
    for plan in plans.iter_mut() {
        if plan.tail_node.is_none() {
            let parent_node = tree.bone_node(plan.last_bone);
            let tnode = tree.add_node(
                plan.virtual_tail_name.as_deref().unwrap_or("tail"),
                parent_node,
                plan.tail_pos,
            );
            if let Some(last_joint) = plan.joints.last_mut() {
                last_joint.node = Some(tnode);
            }
            if plan.next_node.is_none() {
                stats.virtual_tail += 1;
            }
        }
        if set_parent {
            for i in 0..plan.joints.len().saturating_sub(1) {
                let a_node = plan.joints[i].node;
                let b_node = plan.joints[i + 1].node;
                if let (Some(a_node), Some(b_node)) = (a_node, b_node) {
                    tree.set_parent(b_node, Some(a_node));
                }
            }
            if let Some(next_node) = plan.next_node {
                if let Some(last_n) = tree.bone_node(plan.last_bone) {
                    tree.set_parent(next_node, Some(last_n));
                }
            }
        }
        let mut sp = Map::new();
        let name = if plan.name.is_empty() {
            format!("spring{}", springs.len())
        } else {
            plan.name.clone()
        };
        sp.insert("name".to_string(), json!(name));
        sp.insert(
            "joints".to_string(),
            Value::Array(plan.joints.iter().map(|j| j.to_value()).collect()),
        );
        if let Some(center) = &plan.center {
            sp.insert("center".to_string(), center_to_value(center));
        }
        let cg = bank.groups_for(&plan.collider_ids);
        if !cg.is_empty() {
            sp.insert(
                "colliderGroups".to_string(),
                Value::Array(cg.iter().map(|&x| json!(x as u64)).collect()),
            );
        }
        springs.push(Value::Object(sp));
    }
    let (colliders, collider_groups) = bank.export();
    let mut ext = Map::new();
    ext.insert("specVersion".to_string(), json!("1.0"));
    ext.insert("springs".to_string(), Value::Array(springs));
    if !colliders.is_empty() {
        ext.insert("colliders".to_string(), Value::Array(colliders.clone()));
    }
    if !collider_groups.is_empty() {
        ext.insert(
            "colliderGroups".to_string(),
            Value::Array(collider_groups.clone()),
        );
    }
    (Value::Object(ext), colliders.len(), collider_groups.len())
}

/// 汇总本次 SpringBone 转换的日志。
pub fn log_summary(
    log: &mut Logger,
    cfg: &SpringConfig,
    stats: &SpringStats,
    n_springs: usize,
    n_cols: usize,
    n_groups: usize,
    cross: usize,
) {
    if !log.enabled() {
        return;
    }
    let p_hair = cfg.policies.get("hair").copied().unwrap_or_default();
    let p_skirt = cfg.policies.get("skirt").copied().unwrap_or_default();
    let p_arm = cfg.policies.get("arm").copied().unwrap_or_default();
    let mut parts: Vec<String> = Vec::new();
    for k in KIND_ORDER {
        if let Some(&count) = stats.by_kind.get(k) {
            if count > 0 {
                if let Some(s) = kind_label_text(k, count) {
                    parts.push(s);
                }
            }
        }
    }
    log.log(
        format!(
            "SpringBone：{} 条链（{}）· 碰撞体 {} · 碰撞组 {}",
            n_springs,
            parts.join("、"),
            n_cols,
            n_groups
        ),
        None,
    );
    if stats.skipped_lower > 0 {
        log.log(
            format!(
                "SpringBone：按设置跳过 {} 条下半身物理链（裙摆等）",
                stats.skipped_lower
            ),
            None,
        );
    }
    if stats.linked > 0 {
        log.log(
            format!(
                "SpringBone：{} 根物理骨在骨骼层级上没有连成链（直接挂在同一个父骨下），已按刚体之间的关节连成链并改挂成父子",
                stats.linked
            ),
            None,
        );
    }
    if stats.tiny > 0 {
        log.log(
            format!(
                "SpringBone：{} 条短链（不足 {:.0} cm，四肢上不足 {:.0} cm）不转换，以免末端高频抖动",
                stats.tiny,
                p_hair.min_len * 100.0,
                p_arm.min_len * 100.0
            ),
            None,
        );
    }
    log.log(
        format!(
            "SpringBone：MMD 物理骨 {} 根 → SpringBone 关节 {} 个（头发等每节至少 {:.0} cm、裙摆至少 {:.0} cm，中间的骨骼刚性跟随）",
            stats.joints_mmd,
            stats.joints_vrm,
            p_hair.seg_min * 100.0,
            p_skirt.seg_min * 100.0
        ),
        None,
    );
    if stats.virtual_tail > 0 {
        log.log(
            format!(
                "SpringBone：{} 条链的末端没有子骨骼，已补充末端节点",
                stats.virtual_tail
            ),
            None,
        );
    }
    let mut fixes: Vec<String> = Vec::new();
    if stats.dropped > 0 {
        fixes.push(format!("取消 {} 处链与碰撞体的碰撞", stats.dropped));
    }
    if stats.shrunk > 0 {
        fixes.push(format!("缩小 {} 个节点的碰撞半径", stats.shrunk));
    }
    if !fixes.is_empty() {
        log.log(
            format!("SpringBone：静止姿势下与碰撞体重叠，已{}", fixes.join("、")),
            None,
        );
    }
    if cross > 0 {
        let suffix = if stats.proxy > 0 {
            format!(
                "；已按裙片朝向修正 {} 处裙摆与腿的碰撞方向，减少裙片被腿分开",
                stats.proxy
            )
        } else {
            String::new()
        };
        log.log(
            format!(
                "SpringBone：{} 个链间横向关节（裙摆等）无法表达，已舍弃{}",
                cross, suffix
            ),
            Some("warn"),
        );
    } else if stats.proxy > 0 {
        log.log(
            format!(
                "SpringBone：已按裙片朝向修正 {} 处裙摆与腿的碰撞方向",
                stats.proxy
            ),
            None,
        );
    }
}

/// PMX 刚体物理 → VRMC_springBone（VRM 1.0）。返回扩展 JSON 或 `None`。
///
/// 参数与 Python `build_springs(model, parents, alias, human_b, glob, bpos, scale, xf,
/// bone_node, node_pos, add_node, cfg=None, set_parent=None, cloth=None, log=None)` 对应：
///
/// * `tree` 统一替代 `bone_node` / `node_pos` / `add_node` / `set_parent` 四个回调；
/// * `set_parent == false` 对应 Python 传入 `set_parent=None`（此时也不做平铺连链与改挂，
///   但仍会像 Python 的 `add_node` 那样补虚拟尾节点）；
/// * `cloth` 为 `(顶点法线, 顶点权重)`，方向变换取 `xf.dir`；
/// * `log` 为空接收器即 Python 的 `log=None`。
#[allow(clippy::too_many_arguments)]
pub fn build_springs(
    model: &Model,
    parents: &[i32],
    alias: &BTreeMap<usize, usize>,
    human_b: &BTreeMap<String, usize>,
    glob: Option<&BTreeMap<usize, ([f64; 9], [f64; 3])>>,
    bpos: &[[f64; 3]],
    scale: f64,
    xf: &SpringTransform,
    cfg: &SpringConfig,
    tree: &mut NodeTree,
    set_parent: bool,
    cloth: Option<(&[[f64; 3]], &VertexWeights)>,
    log: &mut Logger,
) -> Option<Value> {
    let bones = &model.bones;
    let rbs = &model.rigid_bodies;
    let joints = &model.joints;
    let nb = bones.len();
    if rbs.is_empty() || nb == 0 {
        return None;
    }
    let human_set: HashSet<usize> = human_b.values().copied().collect();
    let mut vrm_of: BTreeMap<usize, String> = BTreeMap::new();
    for (role, &b) in human_b {
        vrm_of.insert(b, role.clone());
    }
    let mut dyn_rbs: BTreeMap<usize, usize> = BTreeMap::new();
    for (ri, rb) in rbs.iter().enumerate() {
        let b = rb.bone;
        if (rb.mode == 1 || rb.mode == 2)
            && b >= 0
            && (b as usize) < nb
            && !alias.contains_key(&(b as usize))
            && !human_set.contains(&(b as usize))
            && !dyn_rbs.contains_key(&(b as usize))
        {
            dyn_rbs.insert(b as usize, ri);
        }
    }
    if dyn_rbs.is_empty() {
        return None;
    }
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); nb];
    for (i, &p) in parents.iter().enumerate() {
        if p >= 0 && (p as usize) < nb {
            children[p as usize].push(i);
        }
    }
    let link = if set_parent {
        link_flat_bones(&dyn_rbs, parents, &children, bpos, rbs, joints)
    } else {
        BTreeMap::new()
    };
    let (chains, skipped_lower, up) = discover_chains(
        nb,
        &dyn_rbs,
        parents,
        &link,
        bpos,
        human_b,
        &vrm_of,
        cfg.include_lower,
        Some(bones),
        Some(&children),
        glob,
        scale,
        Some(&human_set),
        Some(alias),
        Some(cfg),
    );
    let mut bank = ColliderBank::from_rigid_bodies(
        rbs,
        nb,
        alias,
        glob,
        scale,
        xf,
        tree,
        &vrm_of,
        Some(parents),
    );
    let cloth_normals =
        ClothNormals::from_cloth(if cfg.leg_proxy { cloth } else { None }, &chains, xf);
    let hips_pos = if let Some(&hips_b) = human_b.get("hips") {
        xf.apply(bpos[hips_b])
    } else {
        [0.0, 0.0, 0.0]
    };
    let hips_y_vrm = human_b.get("hips").map(|_| hips_pos[1]);
    let joint_limits = build_joint_limits(rbs, joints, Some(alias));
    let mut stats = SpringStats {
        skipped_lower,
        ..SpringStats::default()
    };
    let mut kept_base_by_bone: HashMap<usize, HashSet<usize>> = HashMap::new();
    let mut plans: Vec<ChainPlan> = Vec::new();
    for chain in &chains {
        plans.extend(plan_chain(
            chain,
            cfg,
            bones,
            rbs,
            &dyn_rbs,
            parents,
            &children,
            &human_set,
            alias,
            bpos,
            glob,
            scale,
            xf,
            tree,
            &up,
            &link,
            &mut bank,
            &cloth_normals,
            hips_pos,
            &mut stats,
            Some(&joint_limits),
            hips_y_vrm,
            Some(&mut kept_base_by_bone),
            human_b,
            log,
        ));
    }
    if plans.is_empty() {
        if stats.skipped_lower > 0 {
            log.log(
                format!(
                    "SpringBone：按设置跳过 {} 条下半身物理链，没有可输出的链",
                    stats.skipped_lower
                ),
                None,
            );
        }
        return None;
    }
    let (ext, n_cols, n_groups) = emit_springs(
        &mut plans, &link, parents, tree, set_parent, &mut bank, &mut stats,
    );
    let cross = count_cross_joints(joints, rbs, &dyn_rbs, nb, &up);
    let n_springs = ext
        .get("springs")
        .and_then(|v| v.as_array())
        .map(|a| a.len())
        .unwrap_or(0);
    log_summary(log, cfg, &stats, n_springs, n_cols, n_groups, cross);
    Some(ext)
}

/// 旧版 `_build_springs` 的扁平关键字参数（默认值与 Python 包装器一致）。
#[derive(Clone, Debug)]
pub struct LegacySpringOptions {
    /// 是否转换下半身链。
    pub include_lower: bool,
    /// 硬度倍率。
    pub stiffness_mul: f64,
    /// 头发重力。
    pub gravity: f64,
    /// 裙摆重力。
    pub gravity_lower: f64,
    /// 头发抽稀最小节长。
    pub seg_min: f64,
    /// 裙摆抽稀最小节长。
    pub seg_min_lower: f64,
    /// 头发角速度。
    pub omega: f64,
    /// 裙摆角速度。
    pub omega_lower: f64,
    /// 头发阻尼。
    pub drag: f64,
    /// 裙摆阻尼。
    pub drag_lower: f64,
    /// 裙摆碰撞半径下限。
    pub hit_min_lower: f64,
    /// 头部链是否碰手臂。
    pub hair_arm_collide: bool,
    /// 最小刚度。
    pub stiff_min: f64,
    /// 四肢是否碰撞。
    pub limb_collide: bool,
    /// 四肢重力（`None` 跟随头发）。
    pub gravity_limb: Option<f64>,
    /// 最大回正角速度。
    pub omega_max: f64,
    /// 链长下限。
    pub min_chain_len: f64,
    /// 四肢阻尼。
    pub drag_limb: f64,
    /// 裙摆最大回正角速度。
    pub omega_max_lower: f64,
    /// 四肢链长下限。
    pub limb_min_len: f64,
    /// 最大刚度。
    pub stiff_max: f64,
    /// 是否缩小腿部碰撞体。
    pub shrink_leg_col: bool,
    /// 四肢角速度。
    pub omega_limb: f64,
    /// 是否使用腿部法线代理。
    pub leg_proxy: bool,
    /// 代理平移上限。
    pub leg_proxy_max: f64,
    /// 代理平移网格。
    pub leg_proxy_grid: f64,
}

impl Default for LegacySpringOptions {
    fn default() -> Self {
        LegacySpringOptions {
            include_lower: true,
            stiffness_mul: 1.0,
            gravity: 0.0,
            gravity_lower: 0.1,
            seg_min: 0.12,
            seg_min_lower: 0.05,
            omega: 0.15,
            omega_lower: 1.20,
            drag: 0.64,
            drag_lower: 0.68,
            hit_min_lower: 0.04,
            hair_arm_collide: true,
            stiff_min: 1.45,
            limb_collide: false,
            gravity_limb: None,
            omega_max: 1.10,
            min_chain_len: 0.05,
            drag_limb: 0.72,
            omega_max_lower: 1.35,
            limb_min_len: 0.055,
            stiff_max: 10.0,
            shrink_leg_col: true,
            omega_limb: 0.35,
            leg_proxy: true,
            leg_proxy_max: 1.0,
            leg_proxy_grid: 0.005,
        }
    }
}

impl LegacySpringOptions {
    /// 转为旧版 `spring_opts` 字典（字段名与 Python 包装器一致）。
    pub fn to_map(&self) -> Map<String, Value> {
        let mut m = Map::new();
        m.insert("gravity".to_string(), json!(self.gravity));
        m.insert("gravity_lower".to_string(), json!(self.gravity_lower));
        m.insert("seg_min".to_string(), json!(self.seg_min));
        m.insert("seg_min_lower".to_string(), json!(self.seg_min_lower));
        m.insert("omega".to_string(), json!(self.omega));
        m.insert("omega_lower".to_string(), json!(self.omega_lower));
        m.insert("drag".to_string(), json!(self.drag));
        m.insert("drag_lower".to_string(), json!(self.drag_lower));
        m.insert("hit_min_lower".to_string(), json!(self.hit_min_lower));
        m.insert("hair_arm_collide".to_string(), json!(self.hair_arm_collide));
        m.insert("stiff_min".to_string(), json!(self.stiff_min));
        m.insert("limb_collide".to_string(), json!(self.limb_collide));
        m.insert(
            "gravity_limb".to_string(),
            match self.gravity_limb {
                Some(v) => json!(v),
                None => Value::Null,
            },
        );
        m.insert("omega_max".to_string(), json!(self.omega_max));
        m.insert("min_chain_len".to_string(), json!(self.min_chain_len));
        m.insert("drag_limb".to_string(), json!(self.drag_limb));
        m.insert("omega_max_lower".to_string(), json!(self.omega_max_lower));
        m.insert("limb_min_len".to_string(), json!(self.limb_min_len));
        m.insert("stiff_max".to_string(), json!(self.stiff_max));
        m.insert("shrink_leg_col".to_string(), json!(self.shrink_leg_col));
        m.insert("omega_limb".to_string(), json!(self.omega_limb));
        m.insert("leg_proxy".to_string(), json!(self.leg_proxy));
        m.insert("leg_proxy_max".to_string(), json!(self.leg_proxy_max));
        m.insert("leg_proxy_grid".to_string(), json!(self.leg_proxy_grid));
        m
    }
}

/// 向后兼容包装：把旧的扁平关键字参数转成 [`SpringConfig`] 后调用 [`build_springs`]。
#[allow(clippy::too_many_arguments)]
pub fn build_springs_legacy(
    model: &Model,
    parents: &[i32],
    alias: &BTreeMap<usize, usize>,
    human_b: &BTreeMap<String, usize>,
    glob: Option<&BTreeMap<usize, ([f64; 9], [f64; 3])>>,
    bpos: &[[f64; 3]],
    scale: f64,
    xf: &SpringTransform,
    tree: &mut NodeTree,
    set_parent: bool,
    cloth: Option<(&[[f64; 3]], &VertexWeights)>,
    options: &LegacySpringOptions,
    log: &mut Logger,
) -> Option<Value> {
    let cfg = SpringConfig::from_legacy(
        options.include_lower,
        options.stiffness_mul,
        &options.to_map(),
    );
    build_springs(
        model, parents, alias, human_b, glob, bpos, scale, xf, &cfg, tree, set_parent, cloth, log,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skeleton::BoneState;
    use vrmify_formats::model::Model;
    use vrmify_rules::{default_raw, merge_data};

    fn bone_full(name: &str, parent: i32, pos: [f64; 3], tail_kind: u8, tail: Tail) -> Bone {
        Bone {
            name: name.to_string(),
            name_en: String::new(),
            pos: [pos[0] as f32, pos[1] as f32, pos[2] as f32],
            parent,
            layer: 0,
            flag: 0,
            tail_kind,
            tail,
            inherit_rot: None,
            inherit_mov: None,
            fixed_axis: None,
            local_axis: None,
            external: None,
            ik: None,
        }
    }

    fn bone(name: &str, parent: i32, pos: [f64; 3]) -> Bone {
        bone_full(name, parent, pos, 0, Tail::Offset([0.0, 0.0, 0.0]))
    }

    fn bone_tail(name: &str, parent: i32, pos: [f64; 3], tail: [f64; 3]) -> Bone {
        bone_full(
            name,
            parent,
            pos,
            0,
            Tail::Offset([tail[0] as f32, tail[1] as f32, tail[2] as f32]),
        )
    }

    fn rb_full(
        bone_idx: i32,
        pos: [f64; 3],
        mode: u8,
        shape: u8,
        size: [f64; 3],
        group: u8,
        mask: u16,
        rot: [f64; 3],
    ) -> RigidBody {
        RigidBody {
            name: format!("rb_{bone_idx}"),
            name_en: String::new(),
            bone: bone_idx,
            group,
            mask,
            shape,
            size: [size[0] as f32, size[1] as f32, size[2] as f32],
            pos: [pos[0] as f32, pos[1] as f32, pos[2] as f32],
            rot: [rot[0] as f32, rot[1] as f32, rot[2] as f32],
            mass: 1.0,
            move_damp: 0.5,
            rot_damp: 0.5,
            repulsion: 0.0,
            friction: 0.5,
            mode,
        }
    }

    fn sphere_rb(bone_idx: i32, pos: [f64; 3], mode: u8, radius: f64) -> RigidBody {
        rb_full(
            bone_idx,
            pos,
            mode,
            0,
            [radius, 0.0, 0.0],
            1,
            0xFFFF,
            [0.0, 0.0, 0.0],
        )
    }

    fn joint(ra: i32, rb: i32) -> Joint {
        Joint {
            name: format!("j_{ra}_{rb}"),
            name_en: String::new(),
            r#type: 0,
            rb_a: ra,
            rb_b: rb,
            pos: [0.0; 3],
            rot: [0.0; 3],
            move_min: [0.0; 3],
            move_max: [0.0; 3],
            rot_min: [0.0; 3],
            rot_max: [0.0; 3],
            spring_move: [0.0; 3],
            spring_rot: [0.0; 3],
        }
    }

    fn identity_xf() -> SpringTransform {
        SpringTransform {
            scale: 1.0,
            mx: 1.0,
            mz: 1.0,
        }
    }

    fn make_tree(
        bones: &[Bone],
        parents: &[i32],
        human_b: &BTreeMap<String, usize>,
        bpos: &[[f64; 3]],
        xf: &SpringTransform,
    ) -> NodeTree {
        let order: Vec<usize> = (0..bones.len()).collect();
        let bs = BoneState {
            parents: parents.to_vec(),
            alias: BTreeMap::new(),
            required: Vec::new(),
            human_b: human_b.clone(),
            order: order.clone(),
            remap: order,
            ik_follow: BTreeMap::new(),
            full_grant_follow: BTreeMap::new(),
        };
        NodeTree::new(bones, &bs, bpos, |p| xf.apply(p))
    }

    fn json_obj(v: Value) -> Map<String, Value> {
        v.as_object().cloned().unwrap_or_default()
    }

    #[test]
    fn 默认配置与旧版参数叠层() {
        let cfg = SpringConfig::default();
        assert_eq!(cfg.policies["hair"].omega, 0.15);
        assert_eq!(cfg.policies["hair"].drag, 0.64);
        assert_eq!(cfg.policies["hair"].stiff_min, 1.45);
        assert_eq!(cfg.policies["hair"].omega_max, Some(1.1));
        assert_eq!(cfg.policies["skirt"].omega, 1.2);
        assert_eq!(cfg.policies["leg"].drag, 0.96);
        assert_eq!(cfg.guards.max_osc_hz, Some(8.0));
        assert_eq!(cfg.guards.bust_max_bones, 3);
        assert_eq!(
            cfg.guards.shrink_leg_col_kinds,
            vec!["skirt", "ribbon", "tail_cape"]
        );
        assert!(cfg.include_lower);
        assert!(cfg.hair_arm_collide);
        assert!(cfg.shrink_leg_col);
        assert!(cfg.leg_proxy);
        assert_eq!(cfg.leg_proxy_grid, 0.005);
        assert!(cfg.policies.contains_key("tail_cape"));
        assert!(cfg.classify.contains_key("ribbon"));

        // 对应 tests/test_springbone.py::PolicyConfigTest。
        let opts = json_obj(json!({
            "omega": 0.2, "omega_lower": 1.5, "omega_limb": null,
            "drag": 0.5, "drag_limb": 0.8,
            "gravity": 0.05, "gravity_lower": 0.2, "gravity_limb": null,
            "min_chain_len": 0.15, "limb_min_len": 0.10,
            "limb_collide": true, "leg_proxy": false
        }));
        let c = SpringConfig::from_legacy(true, 1.0, &opts);
        assert_eq!(c.policies["hair"].omega, 0.2);
        assert_eq!(c.policies["skirt"].omega, 1.5);
        assert_eq!(c.policies["arm"].omega, 0.2);
        assert_eq!(c.policies["arm"].drag, 0.8);
        assert_eq!(c.policies["arm"].gravity, 0.05);
        assert_eq!(c.policies["arm"].min_len, 0.15);
        assert_eq!(c.policies["leg"].min_len, 0.15);
        assert!(c.policies["arm"].collide);
        assert!(!c.leg_proxy);

        // 对应 spring_opts 叠加在自定义 rules 之上、不丢其它规则字段。
        let rs = RuleSet::new(merge_data(
            &default_raw(),
            &json!({
                "physics": {
                    "policies": {"ribbon": {"drag": 0.77}},
                    "guards": {"max_osc_hz": 6.5, "hair_arm_collide": false}
                }
            }),
        ));
        let mut options = SpringConfigOptions::default();
        options.spring_opts = Some(json_obj(json!({"omega": 0.25})));
        let cfg_ov = SpringConfig::from_rules(Some(&rs), &options);
        assert_eq!(cfg_ov.policies["hair"].omega, 0.25);
        assert_eq!(cfg_ov.policies["ribbon"].drag, 0.77);
        assert_eq!(cfg_ov.guards.max_osc_hz, Some(6.5));
        assert!(!cfg_ov.hair_arm_collide);
        assert!(!cfg_ov.guards.hair_arm_collide);
    }

    #[test]
    fn nfkc_归一化半角片假名与全角字符() {
        assert_eq!(nfkc("左胸ﾘﾎﾞﾝ"), "左胸リボン");
        assert_eq!(nfkc("ＡＢＣ１２３"), "ABC123");
        assert_eq!(nfkc("ｶﾞｷﾞｸﾞｹﾞｺﾞ"), "ガギグゲゴ");
        assert_eq!(nfkc("  "), "  ");
    }

    struct FlatData {
        parents: Vec<i32>,
        children: Vec<Vec<usize>>,
        bpos: Vec<[f64; 3]>,
        rbs: Vec<RigidBody>,
        joints: Vec<Joint>,
        dyn_map: BTreeMap<usize, usize>,
        rbi: HashMap<(usize, usize), usize>,
    }

    #[allow(clippy::too_many_arguments)]
    fn flat_skirt_data(
        cols: usize,
        rows: usize,
        mixed: bool,
        root_y: f64,
        base_rad: f64,
        drad: f64,
        dy: f64,
        tilt: f64,
    ) -> FlatData {
        let mut bones = vec![
            bone("hips", -1, [0.0, 10.0, 0.0]),
            bone("skirt_root", 0, [0.0, root_y, 0.0]),
        ];
        let mut parents = vec![-1, 0];
        let mut bpos: Vec<[f64; 3]> = vec![[0.0, 10.0, 0.0], [0.0, root_y, 0.0]];
        let mut rbs: Vec<RigidBody> = Vec::new();
        let mut rbi: HashMap<(usize, usize), usize> = HashMap::new();
        for r in 0..rows {
            for c in 0..cols {
                let a = 2.0 * std::f64::consts::PI * c as f64 / cols as f64;
                let rad = base_rad + drad * r as f64;
                let y = 9.5 - dy * r as f64 + tilt * a.cos();
                let p = [rad * a.sin(), y, rad * a.cos()];
                let bi = bones.len();
                bones.push(bone(&format!("sk_{r}_{c}"), 1, p));
                bpos.push(p);
                parents.push(1);
                rbi.insert((r, c), rbs.len());
                rbs.push(sphere_rb(bi as i32, p, 1, 0.3));
            }
        }
        if mixed {
            let bi = rbs[rbi[&(1, 0)]].bone as usize;
            let pi = rbs[rbi[&(0, 0)]].bone;
            parents[bi] = pi;
        }
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); bones.len()];
        for (i, &p) in parents.iter().enumerate() {
            if p >= 0 {
                children[p as usize].push(i);
            }
        }
        let mut joints: Vec<Joint> = Vec::new();
        for r in 0..rows {
            for c in 0..cols {
                if r > 0 {
                    joints.push(joint(rbi[&(r - 1, c)] as i32, rbi[&(r, c)] as i32));
                }
                joints.push(joint(rbi[&(r, c)] as i32, rbi[&(r, (c + 1) % cols)] as i32));
            }
        }
        let dyn_map: BTreeMap<usize, usize> = rbs
            .iter()
            .enumerate()
            .map(|(ri, rb)| (rb.bone as usize, ri))
            .collect();
        FlatData {
            parents,
            children,
            bpos,
            rbs,
            joints,
            dyn_map,
            rbi,
        }
    }

    fn assert_vertical_links(d: &FlatData) {
        let link = link_flat_bones(
            &d.dyn_map,
            &d.parents,
            &d.children,
            &d.bpos,
            &d.rbs,
            &d.joints,
        );
        assert_eq!(link.len(), 16);
        for c in 0..8 {
            let b0 = d.rbs[d.rbi[&(0, c)]].bone as usize;
            let b1 = d.rbs[d.rbi[&(1, c)]].bone as usize;
            let b2 = d.rbs[d.rbi[&(2, c)]].bone as usize;
            assert!(!link.contains_key(&b0));
            assert_eq!(link.get(&b1), Some(&b0));
            assert_eq!(link.get(&b2), Some(&b1));
        }
    }

    #[test]
    fn 平铺裙骨按关节连链与混合父子链跳过() {
        let d = flat_skirt_data(8, 3, false, 9.8, 1.2, 0.4, 1.2, 0.0);
        let link = link_flat_bones(
            &d.dyn_map,
            &d.parents,
            &d.children,
            &d.bpos,
            &d.rbs,
            &d.joints,
        );
        assert_eq!(link.len(), 16);
        for c in 0..8 {
            let b0 = d.rbs[d.rbi[&(0, c)]].bone as usize;
            let b1 = d.rbs[d.rbi[&(1, c)]].bone as usize;
            let b2 = d.rbs[d.rbi[&(2, c)]].bone as usize;
            assert_eq!(link.get(&b0), None);
            assert_eq!(link.get(&b1), Some(&b0));
            assert_eq!(link.get(&b2), Some(&b1));
        }
        let mixed = flat_skirt_data(8, 3, true, 9.8, 1.2, 0.4, 1.2, 0.0);
        assert!(link_flat_bones(
            &mixed.dyn_map,
            &mixed.parents,
            &mixed.children,
            &mixed.bpos,
            &mixed.rbs,
            &mixed.joints
        )
        .is_empty());

        let low = flat_skirt_data(8, 3, false, 0.0, 1.2, 0.4, 1.2, 0.4);
        assert_vertical_links(&low);
        let wide = flat_skirt_data(8, 3, false, 9.5, 3.0, 0.0, 1.0, 0.2);
        assert_vertical_links(&wide);
    }

    #[test]
    fn 拆链分类与分叉选择() {
        let parents = vec![-1, 0, 1, 1, 0, 2, 5, 6, 5, 1, 9, 1, 11, 3, 4];
        let bpos: Vec<[f64; 3]> = vec![
            [0.0, 10.0, 0.0],
            [0.0, 12.0, 0.0],
            [0.0, 15.0, 0.0],
            [2.0, 14.0, 0.0],
            [1.0, 9.5, 0.0],
            [0.0, 15.0, 1.0],
            [0.0, 13.0, 1.0],
            [0.0, 11.0, 1.0],
            [0.0, 14.0, 1.5],
            [0.0, 12.0, 1.0],
            [0.0, 8.0, 1.0],
            [0.0, 12.0, -1.0],
            [0.0, 11.0, -1.0],
            [2.5, 13.0, 0.0],
            [1.2, 8.5, 0.0],
        ];
        let human_b: BTreeMap<String, usize> = [
            ("hips", 0usize),
            ("spine", 1),
            ("head", 2),
            ("leftUpperArm", 3),
            ("leftUpperLeg", 4),
        ]
        .iter()
        .map(|(k, v)| (k.to_string(), *v))
        .collect();
        let vrm_of: BTreeMap<usize, String> =
            human_b.iter().map(|(k, &v)| (v, k.clone())).collect();
        let dyn_map: BTreeMap<usize, usize> = (5..15).map(|b| (b, b)).collect();
        let (chains, skipped, _) = discover_chains(
            15,
            &dyn_map,
            &parents,
            &BTreeMap::new(),
            &bpos,
            &human_b,
            &vrm_of,
            true,
            None,
            None,
            None,
            1.0,
            None,
            None,
            None,
        );
        assert_eq!(skipped, 0);
        let by_root = |root: usize| chains.iter().find(|c| c.bones[0] == root);
        assert_eq!(by_root(5).unwrap().bones, vec![5, 6, 7]);
        assert_eq!(by_root(8).unwrap().bones, vec![8]);
        assert_eq!(by_root(5).unwrap().kind, "hair");
        assert_eq!(by_root(9).unwrap().kind, "skirt");
        assert_eq!(by_root(11).unwrap().kind, "hair");
        assert_eq!(by_root(13).unwrap().kind, "arm");
        assert_eq!(by_root(14).unwrap().kind, "leg");
        let (chains2, skipped2, _) = discover_chains(
            15,
            &dyn_map,
            &parents,
            &BTreeMap::new(),
            &bpos,
            &human_b,
            &vrm_of,
            false,
            None,
            None,
            None,
            1.0,
            None,
            None,
            None,
        );
        assert_eq!(skipped2, 1);
        assert!(!chains2.iter().any(|c| c.bones[0] == 9));
    }

    #[test]
    fn 七类分类_nfkc_优先级与几何门控() {
        let bones = vec![
            bone("hips", -1, [0.0, 10.0, 0.0]),
            bone("chest", 0, [0.0, 13.0, 0.0]),
            bone("head", 1, [0.0, 16.0, 0.0]),
            bone("leftUpperArm", 1, [2.0, 14.0, 0.0]),
            bone("leftLowerLeg", 0, [1.0, 5.0, 0.0]),
            bone_tail("Ctr_L_Pigtail_01", 2, [0.0, 16.0, -1.0], [0.0, -2.0, 0.0]),
            bone_tail("Head_bell_01", 2, [0.0, 16.0, 1.0], [0.0, -1.0, 0.0]),
            bone_tail("左袖子_0_6", 1, [1.0, 13.0, 0.0], [0.0, -3.0, 0.0]),
            bone_tail("HairBowD_0", 1, [0.0, 13.0, -1.0], [0.0, -1.0, 0.0]),
            bone_tail("左胸", 1, [0.5, 13.0, 0.5], [0.0, 0.0, 1.3]),
            bone_tail("左胸ﾘﾎﾞﾝ", 1, [0.5, 13.0, 0.6], [0.0, -1.0, 0.0]),
            bone_tail("左胸上2", 1, [-0.5, 13.0, 0.5], [0.0, -0.5, 0.0]),
            bone("chest_sub1", 11, [-0.5, 12.5, 0.5]),
            bone("chest_sub2", 12, [-0.5, 12.0, 0.5]),
            bone_tail("chest_sub3", 13, [-0.5, 11.5, 0.5], [0.0, -0.5, 0.0]),
            bone_tail("LeftDressBowA_0_1", 0, [0.0, 9.5, -1.0], [0.0, -3.0, 0.0]),
            bone_tail("pfd_0_1", 0, [0.0, 9.5, -1.2], [0.0, -4.0, 0.0]),
            bone_tail("Dress_0_0", 0, [0.0, 9.5, 1.0], [0.0, -4.0, 0.0]),
            bone_tail("左鞋带1", 4, [1.0, 3.0, 0.5], [0.0, -0.9, 0.0]),
            bone_tail("左ふくらはぎ", 4, [1.0, 4.0, -0.3], [0.0, -0.8, 0.0]),
        ];
        let parents: Vec<i32> = bones.iter().map(|b| b.parent).collect();
        let bpos: Vec<[f64; 3]> = bones
            .iter()
            .map(|b| [b.pos[0] as f64, b.pos[1] as f64, b.pos[2] as f64])
            .collect();
        let human_b: BTreeMap<String, usize> = [
            ("hips", 0usize),
            ("chest", 1),
            ("head", 2),
            ("leftUpperArm", 3),
            ("leftLowerLeg", 4),
        ]
        .iter()
        .map(|(k, v)| (k.to_string(), *v))
        .collect();
        let vrm_of: BTreeMap<usize, String> =
            human_b.iter().map(|(k, &v)| (v, k.clone())).collect();
        let dyn_map: BTreeMap<usize, usize> = (5..bones.len()).map(|b| (b, b)).collect();
        let cfg = SpringConfig::default();
        let (chains, skipped, _) = discover_chains(
            bones.len(),
            &dyn_map,
            &parents,
            &BTreeMap::new(),
            &bpos,
            &human_b,
            &vrm_of,
            true,
            Some(&bones),
            None,
            None,
            0.1,
            None,
            None,
            Some(&cfg),
        );
        assert_eq!(skipped, 0);
        let by: HashMap<usize, &str> = chains
            .iter()
            .map(|c| (c.bones[0], c.kind.as_str()))
            .collect();
        let expected = [
            (5usize, "hair"),
            (6, "hair"),
            (7, "arm"),
            (8, "ribbon"),
            (9, "bust"),
            (10, "ribbon"),
            (11, "hair"),
            (15, "ribbon"),
            (16, "tail_cape"),
            (17, "skirt"),
            (18, "leg"),
        ];
        for (idx, kind) in expected {
            assert_eq!(by.get(&idx).copied(), Some(kind), "root {idx}");
        }
        assert!(!by.contains_key(&19));
    }

    #[test]
    fn 抽稀与碰撞掩码切段() {
        assert_eq!(collision_runs(&[]), Vec::<(usize, usize)>::new());
        assert_eq!(collision_runs(&[vec![1], vec![1], vec![1]]), vec![(0, 3)]);
        assert_eq!(
            collision_runs(&[vec![], vec![1, 2], vec![1, 2], vec![2],]),
            vec![(0, 1), (1, 3), (3, 4)]
        );
        let chain = [10usize, 11, 12, 13];
        let pos: HashMap<usize, [f64; 3]> = [
            (10, [0.0, 0.0, 0.0]),
            (11, [0.0, -0.05, 0.0]),
            (12, [0.0, -0.14, 0.0]),
            (13, [0.0, -0.27, 0.0]),
        ]
        .into_iter()
        .collect();
        let (kept, segs) = decimate_chain(&chain, &pos, [0.0, -0.30, 0.0], 0.12, None);
        assert_eq!(kept, vec![10, 12]);
        assert_eq!(segs, vec![vec![10, 11], vec![12, 13]]);

        let chain = [0usize, 1, 2, 3];
        let pos: HashMap<usize, [f64; 3]> = [
            (0, [0.0, 0.0, 0.0]),
            (1, [0.0, -0.04, 0.0]),
            (2, [0.0, -0.08, 0.0]),
            (3, [0.0, -0.18, 0.0]),
        ]
        .into_iter()
        .collect();
        let masks: HashMap<usize, Vec<usize>> =
            [(0, vec![]), (1, vec![10]), (2, vec![10]), (3, vec![20])]
                .into_iter()
                .collect();
        let f = |b: usize| masks[&b].clone();
        let (kept, segs) = decimate_chain(&chain, &pos, [0.0, -0.20, 0.0], 0.12, Some(&f));
        assert_eq!(kept, vec![0, 1, 3]);
        assert_eq!(segs, vec![vec![0], vec![1, 2], vec![3]]);
    }

    fn joint_params(stiffness: f64) -> JointParams {
        JointParams {
            hit_radius: 0.0,
            stiffness,
            gravity_power: 0.0,
            gravity_dir: [0.0, -1.0, 0.0],
            drag_force: 0.0,
            node: None,
        }
    }

    #[test]
    fn 护栏_振荡频率上限_重力预算_碰撞半径比例() {
        let c8 = (2.0 * std::f64::consts::PI * 8.0 / 60.0).cos();
        let analytic = |d: f64| ((2.0 - d) * (2.0 - d)) / (4.0 * c8 * c8 * (1.0 - d)) - 1.0;
        assert!((max_omega_for_hz(0.80, 8.0) - analytic(0.80)).abs() < 1e-9);
        assert!(max_omega_for_hz(0.96, 8.0) > max_omega_for_hz(0.80, 8.0));
        assert!(max_omega_for_hz(0.80, 8.0) > max_omega_for_hz(0.64, 8.0));

        let pol = SpringConfig::default().policies["hair"].clone();
        let defaults = SpringGuards::default();
        let guards = SpringGuards {
            max_osc_hz: Some(8.0),
            hit_len_ratio: Some(0.72),
            ..defaults.clone()
        };
        let rbs = vec![sphere_rb(1, [0.0, 0.0, 0.0], 1, 0.05)];
        let dyn_map: BTreeMap<usize, usize> = [(1usize, 0usize)].into_iter().collect();
        let jt = segment_joint(
            &[1],
            0.04,
            &pol,
            5.0,
            &dyn_map,
            &rbs,
            1.0,
            Some(&guards),
            None,
            None,
        );
        let expected_stiff = analytic(pol.drag) * 0.04 * 60.0;
        assert!((jt.stiffness - py_round(expected_stiff, 4)).abs() < 1e-3);
        let guards_off = SpringGuards {
            max_osc_hz: None,
            hit_len_ratio: None,
            ..defaults
        };
        let jt_off = segment_joint(
            &[1],
            0.04,
            &pol,
            5.0,
            &dyn_map,
            &rbs,
            1.0,
            Some(&guards_off),
            None,
            None,
        );
        assert!(jt_off.stiffness > jt.stiffness);
        assert!((jt_off.hit_radius - 0.05).abs() < 1e-9);
        assert!((jt.hit_radius - py_round(0.04 * 0.72, 5)).abs() < 1e-9);

        let pts: Vec<[f64; 3]> = (0..11).map(|i| [0.08 * i as f64, 1.0, 0.0]).collect();
        let joints: Vec<JointParams> = (0..10).map(|_| joint_params(1.0)).collect();
        assert_eq!(cap_chain_gravity(&pts, &joints, 0.02, Some(0.015)), 0.0);
        let pts_v: Vec<[f64; 3]> = (0..4).map(|i| [0.0, 1.0 - 0.1 * i as f64, 0.0]).collect();
        let joints_v: Vec<JointParams> = (0..3).map(|_| joint_params(4.0)).collect();
        assert!((cap_chain_gravity(&pts_v, &joints_v, 0.10, Some(0.015)) - 0.10).abs() < 1e-5);
    }

    #[test]
    fn 碰撞体仓库的掩码_平移_缩小_导出去重() {
        let c0 = Collider {
            node: 1,
            shape: json!({"sphere": {"offset": [0.0, 0.0, 0.0], "radius": 0.1}}),
            group: 0,
            mask: 0b010,
            world_a: [0.0, 0.0, 0.0],
            world_b: None,
            radius: 0.1,
            role: "head".to_string(),
            anchor: String::new(),
        };
        let c1 = Collider {
            node: 2,
            shape: json!({"capsule": {"offset": [0.0, 0.0, 0.0], "tail": [0.0, 1.0, 0.0], "radius": 0.2}}),
            group: 1,
            mask: 0b111,
            world_a: [0.0, 0.0, 0.0],
            world_b: Some([0.0, 1.0, 0.0]),
            radius: 0.2,
            role: "leftUpperLeg".to_string(),
            anchor: String::new(),
        };
        let mut bank = ColliderBank::new(vec![c0, c1]);
        assert_eq!(bank.mask_ids_raw(1, 0b011), vec![0, 1]);
        assert_eq!(bank.mask_ids_raw(2, 0b011), vec![1]);
        let cl = bank.clearance([0.3, 0.5, 0.0], 1);
        assert!((cl - 0.1).abs() < 1e-6);

        let m1 = bank.moved(1, [0.011, 0.0, 0.0], 0.005);
        let m2 = bank.moved(1, [0.012, 0.0, 0.0], 0.005);
        assert_eq!(m1, m2);
        let s1 = bank.shrunk(m1, 0.123);
        let s2 = bank.shrunk(m1, 0.124);
        assert_eq!(s1, s2);
        assert!((bank.items[s1].radius - 0.12).abs() < 1e-6);
        assert_eq!(bank.groups_for(&[s1]), vec![0]);
        let (cols, grps) = bank.export();
        assert_eq!(cols.len(), 3);
        assert_eq!(cols[0]["node"], json!(1));
        assert_eq!(cols[1]["node"], json!(2));
        assert_eq!(
            Value::Array(grps),
            json!([{"name": "pmx_collision_0", "colliders": [2]}])
        );
    }

    #[test]
    fn 简单短裙链的端到端生成与短裙软化() {
        let bones = vec![
            bone("hips", -1, [0.0, 1.0, 0.0]),
            bone("Dress_05_1", 0, [0.1, 0.95, 0.0]),
            bone_tail("Dress_05_2", 1, [0.1, 0.899, 0.0], [0.0, -0.026, 0.0]),
        ];
        let parents = vec![-1, 0, 1];
        let bpos: Vec<[f64; 3]> = bones
            .iter()
            .map(|b| [b.pos[0] as f64, b.pos[1] as f64, b.pos[2] as f64])
            .collect();
        let rbs = vec![
            sphere_rb(1, bpos[1], 1, 0.045),
            sphere_rb(2, bpos[2], 1, 0.045),
        ];
        let mut model = Model::new("test");
        model.bones = bones.clone();
        model.rigid_bodies = rbs;
        let human_b: BTreeMap<String, usize> = [("hips".to_string(), 0usize)].into_iter().collect();
        let mut tree = make_tree(&bones, &parents, &human_b, &bpos, &identity_xf());
        let cfg = SpringConfig::default();
        let mut log = Logger::none();
        let ext = build_springs(
            &model,
            &parents,
            &BTreeMap::new(),
            &human_b,
            None,
            &bpos,
            1.0,
            &identity_xf(),
            &cfg,
            &mut tree,
            true,
            None,
            &mut log,
        )
        .expect("短裙链应生成扩展");
        let js = ext["springs"][0]["joints"].as_array().unwrap();
        assert_eq!(js.len() - 1, 2);
        assert!(js[0]["dragForce"].as_f64().unwrap() >= 0.75);
        assert!(js[1]["hitRadius"].as_f64().unwrap() <= py_round(0.026 * 0.50, 5) + 1e-5);
        // 与 Python oracle 对同一合成模型的完整 JSON 逐字一致（键顺序与数值格式也一致）。
        let expected = concat!(
            r#"{"specVersion":"1.0","springs":[{"name":"Dress_05_1","joints":["#,
            r#"{"hitRadius":0.0255,"stiffness":1.836,"gravityPower":0.1,"gravityDir":[0.0,-1.0,0.0],"dragForce":0.75,"node":1},"#,
            r#"{"hitRadius":0.013,"stiffness":1.404,"gravityPower":0.1,"gravityDir":[0.0,-1.0,0.0],"dragForce":0.75,"node":2},"#,
            r#"{"hitRadius":0.013,"stiffness":1.404,"gravityPower":0.1,"gravityDir":[0.0,-1.0,0.0],"dragForce":0.75,"node":3}"#,
            r#"]}]}"#
        );
        assert_eq!(serde_json::to_string(&ext).unwrap(), expected);

        let cfg_off = SpringConfig {
            guards: SpringGuards {
                short_skirt_len: None,
                ..SpringGuards::default()
            },
            ..SpringConfig::default()
        };
        let mut tree2 = make_tree(&bones, &parents, &human_b, &bpos, &identity_xf());
        let ext_off = build_springs(
            &model,
            &parents,
            &BTreeMap::new(),
            &human_b,
            None,
            &bpos,
            1.0,
            &identity_xf(),
            &cfg_off,
            &mut tree2,
            true,
            None,
            &mut log,
        )
        .expect("关闭短裙软化后仍应生成");
        let drag = ext_off["springs"][0]["joints"][0]["dragForce"]
            .as_f64()
            .unwrap();
        assert!((drag - 0.68).abs() < 1e-4, "drag={drag}");
    }

    #[test]
    fn 链末端虚拟尾节点与分叉裙边() {
        let bones = vec![
            bone("hips", -1, [0.0, 10.0, 0.0]),
            bone("sk1", 0, [1.0, 9.5, 0.0]),
            bone("sk2", 1, [1.0, 8.5, 0.0]),
            bone_tail("sk3_diag", 2, [1.6, 8.1, 0.0], [0.15, -0.2, 0.0]),
            bone_tail("sk3_straight", 2, [1.0, 8.2, 0.0], [0.0, -0.25, 0.0]),
            bone_tail("tiny_root", 0, [-1.0, 9.5, 0.0], [0.0, -0.25, 0.0]),
        ];
        let parents = vec![-1, 0, 1, 2, 2, 0];
        let bpos: Vec<[f64; 3]> = bones
            .iter()
            .map(|b| [b.pos[0] as f64, b.pos[1] as f64, b.pos[2] as f64])
            .collect();
        let mut rbs: Vec<RigidBody> = Vec::new();
        for (i, p) in bpos.iter().enumerate().skip(1) {
            rbs.push(sphere_rb(i as i32, *p, 1, 0.3));
        }
        let mut model = Model::new("test");
        model.bones = bones.clone();
        model.rigid_bodies = rbs;
        let human_b: BTreeMap<String, usize> = [("hips".to_string(), 0usize)].into_iter().collect();
        let xf = SpringTransform {
            scale: 0.1,
            mx: 1.0,
            mz: -1.0,
        };
        let mut tree = make_tree(&bones, &parents, &human_b, &bpos, &xf);
        let mut log = Logger::none();
        let ext = build_springs(
            &model,
            &parents,
            &BTreeMap::new(),
            &human_b,
            None,
            &bpos,
            0.1,
            &xf,
            &SpringConfig::default(),
            &mut tree,
            true,
            None,
            &mut log,
        )
        .expect("应生成裙链");
        let names: Vec<&str> = ext["springs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|sp| sp["name"].as_str().unwrap())
            .collect();
        assert!(names.contains(&"sk1"));
        assert!(names.contains(&"sk3_diag"));
        assert!(!names.contains(&"tiny_root"));
        assert!(!names.contains(&"sk3_straight"));
        let node_names: Vec<&str> = tree.names.iter().map(|s| s.as_str()).collect();
        assert!(node_names.contains(&"sk3_straight_tail"));
        // 分叉出的两个末端骨都在链上，节点数应增加两个虚拟尾节点。
        assert_eq!(tree.names.len(), bones.len() + 2);
    }

    fn spring_collider_nodes(ext: &Value, name: &str) -> Vec<u64> {
        let springs = ext["springs"].as_array().unwrap();
        let sp = springs
            .iter()
            .find(|s| s["name"].as_str() == Some(name))
            .unwrap_or_else(|| panic!("找不到 spring {name}"));
        let cgs = ext
            .get("colliderGroups")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let cols = ext
            .get("colliders")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let mut out: Vec<u64> = Vec::new();
        if let Some(gs) = sp.get("colliderGroups").and_then(Value::as_array) {
            for g in gs {
                let gi = g.as_u64().unwrap() as usize;
                for ci in cgs[gi]["colliders"].as_array().unwrap() {
                    let idx = ci.as_u64().unwrap() as usize;
                    out.push(cols[idx]["node"].as_u64().unwrap());
                }
            }
        }
        out
    }

    #[test]
    fn 贴腿碰撞半径收缩与碰撞体顺序无关() {
        let col_a = rb_full(
            0,
            [0.130, 0.8, 0.0],
            0,
            0,
            [0.100, 0.0, 0.0],
            0,
            0xFFFF,
            [0.0, 0.0, 0.0],
        );
        let col_b = rb_full(
            0,
            [-0.128, 0.8, 0.0],
            0,
            0,
            [0.100, 0.0, 0.0],
            0,
            0xFFFF,
            [0.0, 0.0, 0.0],
        );
        let run = |cols: Vec<RigidBody>| -> f64 {
            let bones = vec![
                bone("hips", -1, [0.0, 1.0, 0.0]),
                bone_tail("sk0", 0, [0.0, 1.0, 0.0], [0.0, -0.2, 0.0]),
            ];
            let parents = vec![-1, 0];
            let bpos = vec![[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
            let mut rbs = vec![sphere_rb(1, [0.0, 1.0, 0.0], 1, 0.045)];
            rbs.extend(cols);
            let mut model = Model::new("test");
            model.bones = bones.clone();
            model.rigid_bodies = rbs;
            let human_b: BTreeMap<String, usize> =
                [("hips".to_string(), 0usize)].into_iter().collect();
            let cfg = SpringConfig {
                leg_proxy: false,
                ..SpringConfig::default()
            };
            let mut tree = make_tree(&bones, &parents, &human_b, &bpos, &identity_xf());
            let ext = build_springs(
                &model,
                &parents,
                &BTreeMap::new(),
                &human_b,
                None,
                &bpos,
                1.0,
                &identity_xf(),
                &cfg,
                &mut tree,
                false,
                None,
                &mut Logger::none(),
            )
            .unwrap();
            ext["springs"][0]["joints"][0]["hitRadius"]
                .as_f64()
                .unwrap()
        };
        let r_ab = run(vec![col_a.clone(), col_b.clone()]);
        let r_ba = run(vec![col_b, col_a]);
        assert_eq!(r_ab, py_round(0.028 * 0.9, 5));
        assert_eq!(r_ab, r_ba);
    }

    #[test]
    fn 规则护栏_手臂裁剪_贴腿缩小_不可达裁剪_父链已保留() {
        let bones = vec![
            bone("hips", -1, [0.0, 1.0, 0.0]),
            bone("head", 0, [0.0, 1.6, 0.0]),
            bone("leftUpperLeg", 0, [0.1, 0.9, 0.0]),
            bone("leg_helper", 2, [0.1, 0.7, 0.0]),
            bone_tail("bang_short", 1, [0.0, 1.6, 0.12], [0.0, -0.08, 0.0]),
            bone("long_hair_0", 1, [0.0, 1.6, -0.15]),
            bone_tail("long_hair_1", 5, [0.0, 1.1, -0.15], [0.0, -0.45, 0.0]),
            bone_tail("LeftDressBow_0", 0, [0.1, 0.95, 0.10], [0.0, -0.20, 0.0]),
            bone("main_h0", 1, [-0.15, 1.6, -0.15]),
            bone("main_h1", 8, [-0.15, 1.4, -0.15]),
            bone("main_h2", 9, [-0.15, 1.2, -0.15]),
            bone_tail("main_h3", 10, [-0.15, 1.0, -0.15], [0.0, -0.15, 0.0]),
            bone_tail("branch_h", 9, [-0.15, 1.35, -0.22], [0.0, -0.10, 0.0]),
        ];
        let parents: Vec<i32> = bones.iter().map(|b| b.parent).collect();
        let bpos: Vec<[f64; 3]> = vec![
            [0.0, 1.0, 0.0],
            [0.0, 1.6, 0.0],
            [0.1, 0.9, 0.0],
            [0.1, 0.7, 0.0],
            [0.0, 1.6, 0.12],
            [0.0, 1.6, -0.15],
            [0.0, 1.1, -0.15],
            [0.1, 0.95, 0.10],
            [-0.15, 1.6, -0.15],
            [-0.15, 1.4, -0.15],
            [-0.15, 1.2, -0.15],
            [-0.15, 1.0, -0.15],
            [-0.15, 1.35, -0.22],
        ];
        let mut rbs = vec![
            rb_full(
                3,
                [0.1, 0.75, 0.0],
                0,
                2,
                [0.14, 0.4, 0.0],
                0,
                0xFFFF,
                [0.0, 0.0, 0.0],
            ),
            rb_full(
                1,
                [0.0, 1.6, 0.0],
                0,
                0,
                [0.08, 0.0, 0.0],
                0,
                0xFFFF,
                [0.0, 0.0, 0.0],
            ),
        ];
        for b in 4..=12usize {
            let mask = if b == 8 { 0xFFFE } else { 0xFFFF };
            rbs.push(rb_full(
                b as i32,
                bpos[b],
                1,
                0,
                [0.02, 0.0, 0.0],
                1,
                mask,
                [0.0, 0.0, 0.0],
            ));
        }
        let mut model = Model::new("test");
        model.bones = bones.clone();
        model.rigid_bodies = rbs;
        let human_b: BTreeMap<String, usize> = [
            ("hips", 0usize),
            ("head", 1),
            ("leftUpperLeg", 2),
        ]
        .iter()
        .map(|(k, v)| (k.to_string(), *v))
        .collect();
        let cfg = SpringConfig {
            leg_proxy: false,
            ..SpringConfig::default()
        };
        let mut tree = make_tree(&bones, &parents, &human_b, &bpos, &identity_xf());
        let ext = build_springs(
            &model,
            &parents,
            &BTreeMap::new(),
            &human_b,
            None,
            &bpos,
            1.0,
            &identity_xf(),
            &cfg,
            &mut tree,
            false,
            None,
            &mut Logger::none(),
        )
        .expect("护栏综合场景应生成扩展");
        let bang = spring_collider_nodes(&ext, "bang_short");
        assert!(!bang.contains(&3), "bang_short 不应碰腿: {bang:?}");
        assert!(bang.contains(&1), "bang_short 应保留头部碰撞: {bang:?}");
        assert!(spring_collider_nodes(&ext, "long_hair_0").contains(&3));
        assert!(spring_collider_nodes(&ext, "LeftDressBow_0").contains(&3));
        let cols = ext["colliders"].as_array().unwrap();
        assert!(cols.iter().any(|c| {
            c["node"] == json!(3)
                && c["shape"]["capsule"]["radius"]
                    .as_f64()
                    .map(|r| r < 0.14)
                    .unwrap_or(false)
        }));
        assert_eq!(spring_collider_nodes(&ext, "main_h0"), Vec::<u64>::new());
        assert_eq!(spring_collider_nodes(&ext, "branch_h"), Vec::<u64>::new());
        // 与 Python 同一合成场景的完整输出一致（含键顺序与数值）。
        let oracle = include_str!("../tests/springbone_guard5_oracle.json");
        let oracle: Value = serde_json::from_str(oracle).unwrap();
        // Python 与 serde_json 的指数写法略有差别（e-09 / e-9），重新用 serde_json 序列化后比较。
        assert_eq!(
            serde_json::to_string(&ext).unwrap(),
            serde_json::to_string(&oracle).unwrap()
        );
    }
}
