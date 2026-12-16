//! 骨骼：MMD 骨骼名 → VRM humanoid 骨位、付与骨合并、层级修正、A-pose → T-pose。
//!
//! 本模块 1:1 移植自 `convert/vrmconv/humanoid.py`。差异说明：
//!
//! * Python 端函数名的前导下划线在 Rust 端去掉，例如 `_map_humanoid` → [`map_humanoid`]；
//! * 骨骼、表情等直接使用 `vrmify_formats::model` 的强类型，不再有 dict 访问；
//! * 骨骼索引统一用 `usize`，父子关系表用 `i32`（`-1` 表示没有父骨骼）；
//! * `Model` 没有 compact 顶点表，因此本模块不涉及 `is_compact` 分支。
//!
//! 所有返回映射的算法都保持与 Python 相同的决定逻辑。`BTreeMap` 的键顺序与 Python
//! `dict` 的插入顺序不一定相同，但本模块里用到顺序的地方（骨索引升序、骨位深度）
//! 与 Python 一致或对结果无影响。

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::LazyLock;

use regex::Regex;
use vrmify_formats::model::{Bone, Tail};
use vrmify_rules::{default_ruleset_ref, Pattern, RuleSet};

use crate::logging::Logger;
use crate::mathutil::{align, axis_angle, m3_transpose, m3mul, m3vec, to_axis_angle, I3};

// --------------------------------------------------------- 骨骼名映射表 ----

/// 默认规则快照里的 MMD 骨名 → VRM 骨位映射（对应 Python 的 `MMD_TO_VRM`）。
pub static MMD_TO_VRM: LazyLock<BTreeMap<String, String>> =
    LazyLock::new(|| default_ruleset_ref().mmd_to_vrm.clone());

/// 默认规则快照里的备选英文名 → VRM 骨位映射（对应 Python 的 `ALT_TO_VRM`）。
pub static ALT_TO_VRM: LazyLock<BTreeMap<String, String>> =
    LazyLock::new(|| default_ruleset_ref().alt_to_vrm.clone());

/// 默认规则里的英文骨名映射（对应 Python 的 `_EN_BONES`）。
pub static EN_BONES: LazyLock<BTreeMap<String, String>> =
    LazyLock::new(|| default_ruleset_ref().en_bones.clone());
/// 默认规则里的英文肢体名映射（对应 Python 的 `_EN_LIMBS`）。
pub static EN_LIMBS: LazyLock<BTreeMap<String, String>> =
    LazyLock::new(|| default_ruleset_ref().en_limbs.clone());
/// 默认规则里的英文手指名映射（对应 Python 的 `_EN_FINGERS`）。
pub static EN_FINGERS: LazyLock<BTreeMap<String, String>> =
    LazyLock::new(|| default_ruleset_ref().en_fingers.clone());

/// 默认规则里的英文骨名前缀正则（对应 Python 的 `_EN_PREFIX`）。
pub fn en_prefix() -> &'static Pattern {
    &default_ruleset_ref().en_prefix_re
}

/// 手指的日文名 → VRM 手指名。
pub const FINGERS: &[(&str, &str)] = &[
    ("親指", "Thumb"),
    ("人指", "Index"),
    ("中指", "Middle"),
    ("薬指", "Ring"),
    ("小指", "Little"),
];

/// 手指节号字符 → 数字（全角与半角 0～3）。
pub const DIGITS: &[(char, u8)] = &[
    ('０', 0),
    ('0', 0),
    ('１', 1),
    ('1', 1),
    ('２', 2),
    ('2', 2),
    ('３', 3),
    ('3', 3),
];

/// 英文骨名里的左右标记（对应 Python `_EN_SIDE = re.compile(...)`）。
///
/// Rust 版用 `regex::Regex` 暴露，便于调用方拿到捕获组；语义与原 Python 正则一致。
pub static EN_SIDE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?:^|[^a-z])(l|r)(?:[^a-z]|$)|left|right").expect("内置 EN_SIDE 正则应当合法")
});

fn build_vrm_parent() -> BTreeMap<String, String> {
    let mut m: BTreeMap<String, String> = BTreeMap::new();
    let pairs: [(&str, &str); 24] = [
        ("spine", "hips"),
        ("chest", "spine"),
        ("upperChest", "chest"),
        ("neck", "upperChest"),
        ("head", "neck"),
        ("leftEye", "head"),
        ("rightEye", "head"),
        ("jaw", "head"),
        ("leftShoulder", "upperChest"),
        ("leftUpperArm", "leftShoulder"),
        ("leftLowerArm", "leftUpperArm"),
        ("leftHand", "leftLowerArm"),
        ("rightShoulder", "upperChest"),
        ("rightUpperArm", "rightShoulder"),
        ("rightLowerArm", "rightUpperArm"),
        ("rightHand", "rightLowerArm"),
        ("leftUpperLeg", "hips"),
        ("leftLowerLeg", "leftUpperLeg"),
        ("leftFoot", "leftLowerLeg"),
        ("leftToes", "leftFoot"),
        ("rightUpperLeg", "hips"),
        ("rightLowerLeg", "rightUpperLeg"),
        ("rightFoot", "rightLowerLeg"),
        ("rightToes", "rightFoot"),
    ];
    for (k, v) in pairs {
        m.insert(k.to_string(), v.to_string());
    }
    for s in ["left", "right"] {
        m.insert(format!("{s}ThumbMetacarpal"), format!("{s}Hand"));
        m.insert(format!("{s}ThumbProximal"), format!("{s}ThumbMetacarpal"));
        m.insert(format!("{s}ThumbIntermediate"), format!("{s}ThumbProximal"));
        m.insert(format!("{s}ThumbDistal"), format!("{s}ThumbIntermediate"));
        for f in ["Index", "Middle", "Ring", "Little"] {
            m.insert(format!("{s}{f}Proximal"), format!("{s}Hand"));
            m.insert(format!("{s}{f}Intermediate"), format!("{s}{f}Proximal"));
            m.insert(format!("{s}{f}Distal"), format!("{s}{f}Intermediate"));
        }
    }
    m
}

/// VRM humanoid 骨位的规范父骨位（对应 Python 的 `VRM_PARENT`）。
pub static VRM_PARENT: LazyLock<BTreeMap<String, String>> = LazyLock::new(build_vrm_parent);

/// VRM 1.0 必需的 humanoid 骨位。
pub const REQUIRED_1_0: &[&str] = &[
    "hips",
    "spine",
    "head",
    "leftUpperArm",
    "leftLowerArm",
    "leftHand",
    "rightUpperArm",
    "rightLowerArm",
    "rightHand",
    "leftUpperLeg",
    "leftLowerLeg",
    "leftFoot",
    "rightUpperLeg",
    "rightLowerLeg",
    "rightFoot",
];

/// VRM 0.x 必需的 humanoid 骨位（1.0 的必需项再加 chest、neck）。
pub const REQUIRED_0X: &[&str] = &[
    "hips",
    "spine",
    "head",
    "leftUpperArm",
    "leftLowerArm",
    "leftHand",
    "rightUpperArm",
    "rightLowerArm",
    "rightHand",
    "leftUpperLeg",
    "leftLowerLeg",
    "leftFoot",
    "rightUpperLeg",
    "rightLowerLeg",
    "rightFoot",
    "chest",
    "neck",
];

/// 自动补齐占位骨时的相对偏移（左、上、前），对应 Python 的 `_SYNTH`。
pub static SYNTH: LazyLock<BTreeMap<&'static str, [f64; 3]>> = LazyLock::new(|| {
    let mut m: BTreeMap<&'static str, [f64; 3]> = BTreeMap::new();
    let entries: [(&'static str, [f64; 3]); 17] = [
        ("spine", [0.0, 0.12, 0.0]),
        ("chest", [0.0, 0.12, 0.0]),
        ("upperChest", [0.0, 0.10, 0.0]),
        ("neck", [0.0, 0.10, 0.0]),
        ("head", [0.0, 0.12, 0.0]),
        ("leftShoulder", [0.05, 0.10, 0.0]),
        ("rightShoulder", [-0.05, 0.10, 0.0]),
        ("leftUpperArm", [0.12, 0.0, 0.0]),
        ("rightUpperArm", [-0.12, 0.0, 0.0]),
        ("leftLowerArm", [0.25, 0.0, 0.0]),
        ("rightLowerArm", [-0.25, 0.0, 0.0]),
        ("leftHand", [0.24, 0.0, 0.0]),
        ("rightHand", [-0.24, 0.0, 0.0]),
        ("leftUpperLeg", [0.09, -0.08, 0.0]),
        ("rightUpperLeg", [-0.09, -0.08, 0.0]),
        ("leftLowerLeg", [0.0, -0.40, 0.0]),
        ("rightLowerLeg", [0.0, -0.40, 0.0]),
    ];
    for (k, v) in entries {
        m.insert(k, v);
    }
    // Python 的 _SYNTH 里还有左右脚；这里单独补上，避免上面定长数组写错数量。
    m.insert("leftFoot", [0.0, -0.40, 0.06]);
    m.insert("rightFoot", [0.0, -0.40, 0.06]);
    m
});

/// 补占位 hips 时的默认高度。
pub const HIPS_Y: f64 = 0.90;

/// 手指节位后缀（从掌根到指尖）。
pub const DIGIT_SEGS: &[&str] = &["Metacarpal", "Proximal", "Intermediate", "Distal"];
/// 五根手指的 VRM 名称。
pub const HAND_FINGERS: &[&str] = &["Thumb", "Index", "Middle", "Ring", "Little"];

const ONE_DEG: f64 = std::f64::consts::PI / 180.0;

/// 手指骨位表：(侧, 手指) → {节号: 骨索引}。键为 `("left" | "right", "Thumb" | ...)`。
pub type FingerDigits = BTreeMap<(String, String), BTreeMap<u8, usize>>;

// ------------------------------------------------------------------ 工具 --

/// 骨骼坐标距离（f32 坐标提升到 f64 计算，对应 Python `math.dist`）。
pub fn dist3(a: [f32; 3], b: [f32; 3]) -> f64 {
    let dx = a[0] as f64 - b[0] as f64;
    let dy = a[1] as f64 - b[1] as f64;
    let dz = a[2] as f64 - b[2] as f64;
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// PMX 的 f32 三维向量提升为算法内部使用的 f64 向量。
pub fn to_f64(v: [f32; 3]) -> [f64; 3] {
    [v[0] as f64, v[1] as f64, v[2] as f64]
}

/// 骨名规范化：去首尾空白、去空格和下划线、转小写（对应 Python `_norm`）。
pub fn normalize_name(s: &str) -> String {
    s.trim().replace(' ', "").replace('_', "").to_lowercase()
}

/// 「左人指２」→ (`"left"`, `"Index"`, 2)；不是手指骨返回 `None`。
///
/// 对应 Python `_finger_key`。只认长度为 4 个字符、形如「左右 + 手指名 + 节号」的名字。
pub fn finger_key(name: &str) -> Option<(&'static str, &'static str, u8)> {
    let chars: Vec<char> = name.chars().collect();
    if chars.len() != 4 {
        return None;
    }
    let side = match chars[0] {
        '左' => "left",
        '右' => "right",
        _ => return None,
    };
    let finger_text: String = chars[1..3].iter().collect();
    let finger = FINGERS
        .iter()
        .find(|(jp, _)| *jp == finger_text.as_str())
        .map(|&(_, en)| en)?;
    let digit = DIGITS
        .iter()
        .find(|(ch, _)| *ch == chars[3])
        .map(|&(_, d)| d)?;
    Some((side, finger, digit))
}

/// `digits` 是该手指在模型里出现的节号集合 → {节号: 骨位后缀}。
///
/// 对应 Python `_finger_slots`。拇指按解剖位置对应（0=掌根，1=Proximal，2=Distal），
/// 其余四指只有 1=Proximal、2=Intermediate、3=Distal。
pub fn finger_slots(finger: &str, digits: &BTreeSet<u8>, is1: bool) -> BTreeMap<u8, &'static str> {
    let mut out: BTreeMap<u8, &'static str> = BTreeMap::new();
    if finger != "Thumb" {
        for (d, s) in [(1u8, "Proximal"), (2u8, "Intermediate"), (3u8, "Distal")] {
            if digits.contains(&d) {
                out.insert(d, s);
            }
        }
        return out;
    }
    let names = if is1 {
        ["Metacarpal", "Proximal", "Distal"]
    } else {
        ["Proximal", "Intermediate", "Distal"]
    };
    for d in 0u8..=2 {
        if digits.contains(&d) {
            out.insert(d, names[d as usize]);
        }
    }
    out
}

/// 英文骨名识别结果。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EnBone {
    /// 直接映射到 VRM 骨位。
    Slot(String),
    /// 映射到手指骨：侧、手指名、MMD 口径的节号（拇指 0～2，其余 1～3）。
    Finger {
        side: String,
        finger: String,
        segment: i32,
    },
}

/// 内部复用的编译后英文规则切片。
struct EnRules<'a> {
    prefix: &'a Pattern,
    bones: &'a BTreeMap<String, String>,
    limbs: &'a BTreeMap<String, String>,
    fingers: &'a BTreeMap<String, String>,
}

fn en_rules<'a>(rules: Option<&'a RuleSet>) -> EnRules<'a> {
    let rs: &'a RuleSet = rules.unwrap_or_else(|| default_ruleset_ref());
    EnRules {
        prefix: &rs.en_prefix_re,
        bones: &rs.en_bones,
        limbs: &rs.en_limbs,
        fingers: &rs.en_fingers,
    }
}

static EN_DIGIT_FINGER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(thumb|index|middle|ring|pinky|little)([0-9])$")
        .expect("内置英文数字手指正则应当合法")
});
static EN_NAMED_FINGER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(thumb|index|middle|ring|pinky|little)(metacarpal|proximal|intermediate|distal)$")
        .expect("内置英文节名手指正则应当合法")
});

/// 取 `_EN_SIDE` 搜索结果的左右标记（对应 Python 的 `group(1) or group(0)` 逻辑）。
fn en_side(s: &str) -> Option<&'static str> {
    let caps = EN_SIDE.captures(s)?;
    let group = caps.get(1).or_else(|| caps.get(0))?;
    let text = group
        .as_str()
        .trim_matches(|c| c == '_' || c == '.' || c == ' ');
    if text.starts_with('l') {
        Some("left")
    } else {
        Some("right")
    }
}

/// 等价于 Python `re.sub(r"(?:^|[_. ])[lr](?=[_. ]|$)", "_", base)`。
///
/// 标准 `regex` crate 不支持前瞻，这里按同样的最左非重叠匹配规则手写扫描。
fn sub_side_markers(base: &str) -> String {
    let chars: Vec<char> = base.chars().collect();
    let boundary = |c: char| c == '_' || c == '.' || c == ' ';
    let mut out = String::with_capacity(base.len());
    let mut i = 0usize;
    while i < chars.len() {
        let matched = if i == 0 {
            (chars[0] == 'l' || chars[0] == 'r') && (chars.len() == 1 || boundary(chars[1]))
        } else {
            boundary(chars[i])
                && i + 1 < chars.len()
                && (chars[i + 1] == 'l' || chars[i + 1] == 'r')
                && (i + 2 >= chars.len() || boundary(chars[i + 2]))
        };
        if matched {
            out.push('_');
            i += if i == 0 { 1 } else { 2 };
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

/// 去掉前导英文前缀。规则构造器总是生成 `^(?:前缀…)(?=[a-z])` 这样的锚定正则；
/// Python 的 `re.sub` 只会在字符串开头匹配一次，这里等价地只在开头删除。
fn strip_en_prefix(prefix: &Pattern, base: &str) -> String {
    match prefix.find(base) {
        Some(r) if r.start == 0 && r.end > 0 => base[r.end..].to_string(),
        _ => base.to_string(),
    }
}

fn en_bone_with(name: &str, thumb_metacarpal: bool, d: &EnRules<'_>) -> Option<EnBone> {
    let s = name
        .rsplit(':')
        .next()
        .unwrap_or("")
        .rsplit('|')
        .next()
        .unwrap_or("")
        .to_lowercase();
    let side_input = s.replace('.', "_").replace(' ', "_");
    let side = en_side(&side_input);
    let mut base = s.replace("left", "").replace("right", "");
    base = sub_side_markers(&base);
    base = base
        .chars()
        .filter(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
        .collect();
    base = strip_en_prefix(d.prefix, &base);
    if base.is_empty() {
        return None;
    }
    let Some(side) = side else {
        let v = d.bones.get(&base)?;
        if v.is_empty() {
            return None;
        }
        return Some(EnBone::Slot(v.clone()));
    };
    if base.starts_with("hand") && base.len() > 4 && !base[4..].chars().all(|c| c.is_ascii_digit())
    {
        base = base[4..].to_string();
    }
    if let Some(caps) = EN_DIGIT_FINGER_RE.captures(&base) {
        let fname = caps.get(1).map(|m| m.as_str()).unwrap_or("");
        let f = d.fingers.get(fname)?;
        let mut digit: i32 = caps
            .get(2)
            .and_then(|m| m.as_str().parse::<i32>().ok())
            .unwrap_or(-1);
        if f == "Thumb" {
            digit -= 1;
        }
        let ok = (0..=3).contains(&digit) && !(f != "Thumb" && digit == 0);
        return if ok {
            Some(EnBone::Finger {
                side: side.to_string(),
                finger: f.clone(),
                segment: digit,
            })
        } else {
            None
        };
    }
    if let Some(caps) = EN_NAMED_FINGER_RE.captures(&base) {
        let fname = caps.get(1).map(|m| m.as_str()).unwrap_or("");
        let seg = caps.get(2).map(|m| m.as_str()).unwrap_or("");
        let f = d.fingers.get(fname)?;
        let segment: Option<i32>;
        if f == "Thumb" {
            let segs: &[(&str, i32)] = if thumb_metacarpal {
                &[("metacarpal", 0), ("proximal", 1), ("distal", 2)]
            } else {
                &[("proximal", 0), ("intermediate", 1), ("distal", 2)]
            };
            segment = segs.iter().find(|(k, _)| *k == seg).map(|&(_, v)| v);
        } else {
            let segs: &[(&str, i32)] = &[("proximal", 1), ("intermediate", 2), ("distal", 3)];
            segment = segs.iter().find(|(k, _)| *k == seg).map(|&(_, v)| v);
        }
        return segment.map(|v| EnBone::Finger {
            side: side.to_string(),
            finger: f.clone(),
            segment: v,
        });
    }
    let v = d.limbs.get(&base)?;
    if v.is_empty() {
        return None;
    }
    Some(EnBone::Slot(format!("{side}{v}")))
}

/// 英文骨名 → VRM 骨位或手指骨（对应 Python `_en_bone`）。
///
/// `rules` 为 `None` 时使用默认规则快照。Python 的 `thumb_metacarpal` 参数在 Rust 端
/// 保留为 `thumb_metacarpal`。
pub fn en_bone(name: &str, thumb_metacarpal: bool, rules: Option<&RuleSet>) -> Option<EnBone> {
    let d = en_rules(rules);
    en_bone_with(name, thumb_metacarpal, &d)
}

// ------------------------------------------------------------------ 父骨表 --

/// PMX 父骨索引表，越界/指向自己的记成 -1（对应 Python `_clean_parents`）。
pub fn clean_parents(bones: &[Bone]) -> Vec<i32> {
    let n = bones.len() as i32;
    bones
        .iter()
        .enumerate()
        .map(|(i, b)| {
            let p = b.parent;
            if p >= 0 && p < n && p != i as i32 {
                p
            } else {
                -1
            }
        })
        .collect()
}

/// `a` 是否是 `b` 的祖先（含 `a == b`）。遇到环也会停。
pub fn is_ancestor(parents: &[i32], a: i32, b: i32) -> bool {
    let mut seen: HashSet<i32> = HashSet::new();
    let mut b = b;
    while b >= 0 && (b as usize) < parents.len() && !seen.contains(&b) {
        if b == a {
            return true;
        }
        seen.insert(b);
        b = parents[b as usize];
    }
    false
}

/// 把 `child` 挂到 `new_parent` 下；会成环就拒绝，返回是否成功（对应 Python `_reparent`）。
pub fn reparent(parents: &mut [i32], child: i32, new_parent: i32) -> bool {
    if child < 0 || child as usize >= parents.len() {
        return false;
    }
    if new_parent == child || is_ancestor(parents, child, new_parent) {
        return false;
    }
    parents[child as usize] = new_parent;
    true
}

fn resolve_alias(mut i: usize, alias: &BTreeMap<usize, usize>) -> usize {
    let mut seen: HashSet<usize> = HashSet::new();
    while let Some(&next) = alias.get(&i) {
        if !seen.insert(i) {
            break;
        }
        i = next;
    }
    i
}

/// 往上第一根 humanoid 骨（并入的骨按付与親算）；找不到返回 -1。
fn alias_anchor(
    mut i: i32,
    alias: &BTreeMap<usize, usize>,
    hset: &HashSet<usize>,
    parents: &[i32],
) -> i32 {
    let mut seen: HashSet<i32> = HashSet::new();
    while i >= 0 && (i as usize) < parents.len() && !seen.contains(&i) {
        i = resolve_alias(i as usize, alias) as i32;
        if hset.contains(&(i as usize)) {
            return i;
        }
        seen.insert(i);
        if (i as usize) >= parents.len() {
            break;
        }
        i = parents[i as usize];
    }
    -1
}

/// 「付与回転 100%」跟随付与親的骨 → 付与親，返回 {骨: 付与親}。
///
/// 对应 Python `_append_aliases`。`loose` 在 Python 里默认 0.5，Rust 端显式传入
/// （`prepare_bones` 使用 0.5）。
pub fn append_aliases(
    bones: &[Bone],
    parents: &[i32],
    eps: f64,
    loose: f64,
    rules: Option<&RuleSet>,
) -> BTreeMap<usize, usize> {
    let rs: &RuleSet = rules.unwrap_or_else(|| default_ruleset_ref());
    let mmd_map = &rs.mmd_to_vrm;
    let n = bones.len();
    let mut alias: BTreeMap<usize, usize> = BTreeMap::new();
    let mut near: BTreeMap<usize, (i32, f64)> = BTreeMap::new();
    let hm0 = map_humanoid(bones, true, &BTreeMap::new(), rules);
    // 保护已映射的躯干/四肢/头颈人形骨，避免同位 FK/IK 控制骨反吞人形骨；
    // 眼骨保留原有付与传递，由 map_humanoid 的 alias_human 接管。
    let protected: HashSet<usize> = hm0
        .iter()
        .filter(|(slot, _)| slot.as_str() != "leftEye" && slot.as_str() != "rightEye")
        .map(|(_, &idx)| idx)
        .collect();
    for (i, b) in bones.iter().enumerate() {
        if protected.contains(&i) {
            continue;
        }
        let Some((src, rate)) = b.inherit_rot else {
            continue;
        };
        if !(src >= 0 && (src as usize) < n) || src == i as i32 || (rate as f64 - 1.0).abs() > 1e-4
        {
            continue;
        }
        if let Some((m_src, _)) = b.inherit_mov {
            if m_src != src {
                continue;
            }
        }
        if is_ancestor(parents, i as i32, src) {
            continue;
        }
        let d = dist3(b.pos, bones[src as usize].pos);
        if d <= eps {
            alias.insert(i, src as usize);
        } else if mmd_map.get(&b.name).map_or(true, |v| v.is_empty()) {
            near.insert(i, (src, d));
        }
    }
    let hset: HashSet<usize> = if near.is_empty() {
        HashSet::new()
    } else {
        hm0.values().copied().collect()
    };
    let mut grew = true;
    while grew {
        grew = false;
        let items: Vec<(usize, i32, f64)> =
            near.iter().map(|(&i, &(src, d))| (i, src, d)).collect();
        for (i, src, d) in items {
            if alias.contains_key(&i) {
                continue;
            }
            let pi = parents[i];
            let ps = parents[src as usize];
            if pi < 0 || ps < 0 {
                continue;
            }
            if alias_anchor(pi, &alias, &hset, parents) != alias_anchor(ps, &alias, &hset, parents)
            {
                continue;
            }
            let d_ps_src = dist3(bones[ps as usize].pos, bones[src as usize].pos);
            let bl = bone_len(bones, parents, src as usize);
            if d <= loose * d_ps_src.max(bl) {
                alias.insert(i, src as usize);
                grew = true;
            }
        }
    }
    alias
        .keys()
        .map(|&i| (i, resolve_alias(i, &alias)))
        .collect()
}

/// 骨 `i` 到它尾端的长度：尾端指向的骨、尾端偏移，都没有就取到最远子骨的距离。
///
/// 对应 Python `_bone_len`。
pub fn bone_len(bones: &[Bone], parents: &[i32], i: usize) -> f64 {
    let b = &bones[i];
    match (&b.tail, b.tail_kind) {
        (Tail::Bone(t), _) => {
            let t = *t;
            if t >= 0 && (t as usize) < bones.len() && t as usize != i {
                return dist3(b.pos, bones[t as usize].pos);
            }
        }
        (Tail::Offset(t), 0) => {
            if t.iter().any(|&x| x != 0.0) {
                let (x, y, z) = (t[0] as f64, t[1] as f64, t[2] as f64);
                return (x * x + y * y + z * z).sqrt();
            }
        }
        _ => {}
    }
    let mut best = 0.0f64;
    for (c, &p) in parents.iter().enumerate() {
        if p == i as i32 {
            let d = dist3(b.pos, bones[c].pos);
            if d > best {
                best = d;
            }
        }
    }
    best
}

/// humanoid 的脚趾：有 足先EX 就用它，否则按是否挂权重决定保留/删除
/// （对应 Python `_pick_toes`，`human` 与 `weighted` 为骨索引）。
pub fn pick_toes(
    bones: &[Bone],
    human: &mut BTreeMap<String, usize>,
    alias: &BTreeMap<usize, usize>,
    weighted: &HashSet<usize>,
) {
    let mut names: BTreeMap<&str, usize> = BTreeMap::new();
    for (i, b) in bones.iter().enumerate() {
        if !alias.contains_key(&i) {
            names.insert(b.name.as_str(), i);
        }
    }
    for (side, jp) in [("left", "左"), ("right", "右")] {
        let slot = format!("{side}Toes");
        let cur = human.get(&slot).copied();
        if let Some(c) = cur {
            if bones[c].name != format!("{jp}つま先") {
                continue;
            }
        }
        let ex_name = format!("{jp}足先EX");
        if let Some(&ex) = names.get(ex_name.as_str()) {
            human.insert(slot, ex);
        } else if cur.is_some_and(|c| weighted.contains(&c)) {
            human.remove(&slot);
        }
    }
}

/// PMX 骨 → VRM humanoid 骨位，返回 {骨位: PMX 骨索引}（对应 Python `_map_humanoid`）。
pub fn map_humanoid(
    bones: &[Bone],
    is1: bool,
    alias: &BTreeMap<usize, usize>,
    rules: Option<&RuleSet>,
) -> BTreeMap<String, usize> {
    let rs: &RuleSet = rules.unwrap_or_else(|| default_ruleset_ref());
    let mmd_map = &rs.mmd_to_vrm;
    let alt_map = &rs.alt_to_vrm;
    let en_data = en_rules(rules);
    let mut human: BTreeMap<String, usize> = BTreeMap::new();
    let mut fingers: FingerDigits = BTreeMap::new();
    let mut alias_human: BTreeMap<String, usize> = BTreeMap::new();
    let mut alias_fingers: FingerDigits = BTreeMap::new();
    let mut alias_dst_slots: BTreeMap<usize, HashSet<String>> = BTreeMap::new();
    let mut alt: BTreeMap<String, usize> = BTreeMap::new();
    let mut en_slots: BTreeMap<String, usize> = BTreeMap::new();
    let mut en_fingers: FingerDigits = BTreeMap::new();
    // HumanIK 的 LeftLeg 是小腿（大腿叫 LeftUpLeg）；只有 Leg、没有 UpLeg / Thigh 时 Leg 才是大腿。
    let has_upleg = bones.iter().any(|b| {
        let n = b.name.to_lowercase();
        n.contains("upleg") || n.contains("upperleg") || n.contains("thigh")
    });
    let thumb_mc = bones.iter().any(|b| thumb_meta_re().is_match(&b.name));
    for (i, b) in bones.iter().enumerate() {
        if let Some(&dst) = alias.get(&i) {
            // 已并入付与親的骨不直接映射，但核心 MMD 槽位记下来传递给付与親。
            if let Some((side, finger, seg)) = finger_key(&b.name) {
                alias_fingers
                    .entry((side.to_string(), finger.to_string()))
                    .or_default()
                    .entry(seg)
                    .or_insert(dst);
                alias_dst_slots
                    .entry(dst)
                    .or_default()
                    .insert(format!("finger|{side}|{finger}|{seg}"));
            } else if let Some(v) = mmd_map.get(&b.name).filter(|v| !v.is_empty()) {
                alias_human.entry(v.clone()).or_insert(dst);
                alias_dst_slots
                    .entry(dst)
                    .or_default()
                    .insert(format!("slot|{v}"));
            }
            continue;
        }
        if let Some((side, finger, digit)) = finger_key(&b.name) {
            fingers
                .entry((side.to_string(), finger.to_string()))
                .or_default()
                .entry(digit)
                .or_insert(i);
            continue;
        }
        let mut v: Option<String> = mmd_map.get(&b.name).cloned().filter(|s| !s.is_empty());
        if let Some(slot) = v.clone() {
            human.entry(slot).or_insert(i);
        } else {
            v = alt_map
                .get(&normalize_name(&b.name_en))
                .cloned()
                .filter(|s| !s.is_empty());
            if let Some(slot) = v.clone() {
                alt.entry(slot).or_insert(i);
            }
        }
        if v.is_none() {
            match en_bone_with(&b.name, thumb_mc, &en_data) {
                Some(EnBone::Finger {
                    side,
                    finger,
                    segment,
                }) => {
                    en_fingers
                        .entry((side, finger))
                        .or_default()
                        .entry(segment as u8)
                        .or_insert(i);
                }
                Some(EnBone::Slot(mut slot)) => {
                    if !has_upleg
                        && slot.ends_with("LowerLeg")
                        && normalize_name(&b.name).contains("leg")
                        && !lower_calf_re().is_match(&b.name.to_lowercase())
                    {
                        slot = slot.replace("LowerLeg", "UpperLeg");
                    }
                    en_slots.entry(slot).or_insert(i);
                }
                None => {}
            }
        }
    }
    // 两种叫法的冲突（UE / Maya 常见）：
    //   L_Clavicle + L_Shoulder：Clavicle 是肩、Shoulder 其实是上臂
    //   Spine1～Spine4 而没有 Spine：第一节当 spine、最后一节当 upperChest、中间当 chest
    let mut pairs: Vec<(String, String, usize, usize)> = Vec::new();
    for side in ["left", "right"] {
        let shoulder_slot = format!("{side}Shoulder");
        let sh: Vec<usize> = bones
            .iter()
            .enumerate()
            .filter(|(i, b)| {
                !alias.contains_key(i)
                    && clavicle_shoulder_re().is_match(&b.name)
                    && matches!(
                        en_bone_with(&b.name, false, &en_data),
                        Some(EnBone::Slot(ref s)) if *s == shoulder_slot
                    )
            })
            .map(|(i, _)| i)
            .collect();
        let upper_slot = format!("{side}UpperArm");
        if sh.len() == 2 && !en_slots.contains_key(&upper_slot) {
            let par = bones[sh[1]].parent;
            let ab = if par == sh[0] as i32 {
                Some((sh[0], sh[1]))
            } else if bones[sh[0]].parent == sh[1] as i32 {
                Some((sh[1], sh[0]))
            } else {
                None
            };
            if let Some((a, b)) = ab {
                en_slots.insert(shoulder_slot.clone(), a);
                en_slots.insert(upper_slot.clone(), b);
                pairs.push((shoulder_slot, upper_slot, a, b));
            }
        }
    }
    if !en_slots.contains_key("spine") && !human.contains_key("spine") {
        let mut nums: Vec<(i128, usize)> = Vec::new();
        for (i, b) in bones.iter().enumerate() {
            let lower = b.name.to_lowercase();
            if let Some(caps) = spine_num_re().captures(&lower) {
                if let Some(num) = parse_digits(caps.get(1).map(|m| m.as_str()).unwrap_or("")) {
                    nums.push((num, i));
                }
            }
        }
        nums.sort_by_key(|&(num, i)| (num, i));
        if nums.len() >= 2 {
            let seq: Vec<usize> = nums.iter().map(|&(_, i)| i).collect();
            en_slots.insert("spine".to_string(), seq[0]);
            if seq.len() >= 3 {
                let chest = if seq.len() >= 4 {
                    seq[seq.len() / 2]
                } else {
                    seq[1]
                };
                en_slots.insert("chest".to_string(), chest);
                en_slots.insert("upperChest".to_string(), *seq.last().unwrap());
            } else {
                en_slots.insert("chest".to_string(), seq[1]);
                en_slots.remove("upperChest");
            }
        }
    }
    // 核心 MMD 骨被 100% 付与合并到代理骨时，把槽位传递给付与親。
    let mut taken: HashSet<usize> = human.values().copied().collect();
    for d in fingers.values() {
        taken.extend(d.values().copied());
    }
    for (v, &dst) in &alias_human {
        if !human.contains_key(v)
            && !taken.contains(&dst)
            && alias_dst_slots.get(&dst).map_or(0, HashSet::len) == 1
        {
            human.insert(v.clone(), dst);
            taken.insert(dst);
        }
    }
    for (k, d) in &alias_fingers {
        for (&seg, &dst) in d {
            if !fingers.get(k).is_some_and(|m| m.contains_key(&seg))
                && !taken.contains(&dst)
                && alias_dst_slots.get(&dst).map_or(0, HashSet::len) == 1
            {
                fingers.entry(k.clone()).or_default().insert(seg, dst);
                taken.insert(dst);
            }
        }
    }
    // 英文名只在 MMD 名没对上时补位。
    for (k, &i) in &alt {
        human.entry(k.clone()).or_insert(i);
    }
    for (k, d) in &en_fingers {
        if !fingers.contains_key(k) {
            fingers.insert(k.clone(), d.clone());
        }
    }
    for (k, &i) in &en_slots {
        human.entry(k.clone()).or_insert(i);
    }
    for (s_slot, u_slot, a, b) in &pairs {
        let s_cur = human.get(s_slot).copied();
        let u_cur = human.get(u_slot).copied();
        let hit_s = s_cur == Some(*a) || s_cur == Some(*b);
        let hit_u = match u_cur {
            None => true,
            Some(v) => v == *a || v == *b,
        };
        if hit_s || hit_u {
            human.insert(s_slot.clone(), *a);
            human.insert(u_slot.clone(), *b);
        }
    }
    // 没有叫「下半身 / Hips」的骨：取腿和脊椎的最近公共祖先当 hips。
    if !human.contains_key("hips")
        && human.contains_key("spine")
        && (human.contains_key("leftUpperLeg") || human.contains_key("rightUpperLeg"))
    {
        let leg = human
            .get("leftUpperLeg")
            .or_else(|| human.get("rightUpperLeg"))
            .copied();
        if let Some(leg) = leg {
            fn chain(i: i32, bones: &[Bone]) -> Vec<usize> {
                let mut out = Vec::new();
                let mut seen = HashSet::new();
                let mut cur = i;
                while cur >= 0 && (cur as usize) < bones.len() && !seen.contains(&(cur as usize)) {
                    out.push(cur as usize);
                    seen.insert(cur as usize);
                    cur = bones[cur as usize].parent;
                }
                out
            }
            let spine_idx = human["spine"];
            let spine_up: HashSet<usize> =
                chain(bones[spine_idx].parent, bones).into_iter().collect();
            for a in chain(bones[leg].parent, bones) {
                if spine_up.contains(&a)
                    && !alias.contains_key(&a)
                    && !human.values().any(|&v| v == a)
                {
                    human.insert("hips".to_string(), a);
                    break;
                }
            }
        }
    }
    // 上半身2 / 上半身3 的名字和层级反着的模型：按实际父子顺序交换 chest / upperChest。
    if human.contains_key("chest") && human.contains_key("upperChest") {
        let parents: Vec<i32> = bones.iter().map(|b| b.parent).collect();
        let upper = human["upperChest"];
        let chest = human["chest"];
        if is_ancestor(&parents, upper as i32, chest as i32) {
            human.insert("chest".to_string(), upper);
            human.insert("upperChest".to_string(), chest);
        }
    }
    let finger_keys: Vec<(String, String)> = fingers.keys().cloned().collect();
    for key in finger_keys {
        let (side, finger) = key.clone();
        let orig = fingers.get(&key).cloned().unwrap_or_default();
        let mut digits = orig.clone();
        if finger == "Thumb"
            && !digits.contains_key(&0)
            && digits.contains_key(&1)
            && thumb_at_root(bones, &human, &fingers, &side, digits[&1])
        {
            digits = digits
                .into_iter()
                .filter(|(d, _)| *d >= 1)
                .map(|(d, i)| (d - 1, i))
                .collect();
        }
        let digit_set: BTreeSet<u8> = digits.keys().copied().collect();
        for (d, slot) in finger_slots(&finger, &digit_set, is1) {
            if let Some(&idx) = digits.get(&d) {
                human.entry(format!("{side}{finger}{slot}")).or_insert(idx);
            }
        }
    }
    human
}

static THUMB_MC_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
fn thumb_meta_re() -> &'static Regex {
    THUMB_MC_RE.get_or_init(|| Regex::new(r"(?i)thumb.?metacarpal").expect("内置拇指正则合法"))
}
static CLAVICLE_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
fn clavicle_shoulder_re() -> &'static Regex {
    CLAVICLE_RE.get_or_init(|| Regex::new(r"(?i)clavicle|shoulder").expect("内置锁骨正则合法"))
}
static LOWER_CALF_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
fn lower_calf_re() -> &'static Regex {
    LOWER_CALF_RE.get_or_init(|| Regex::new(r"lower|calf|shin|knee").expect("内置小腿正则合法"))
}
static SPINE_NUM_RE: std::sync::OnceLock<Regex> = std::sync::OnceLock::new();
fn spine_num_re() -> &'static Regex {
    SPINE_NUM_RE.get_or_init(|| {
        Regex::new(r"\A(?:.*[_:. ])?spine_?0*(\d+)\z").expect("内置脊椎编号正则合法")
    })
}

fn parse_digits(s: &str) -> Option<i128> {
    if s.is_empty() {
        return None;
    }
    let mut n: i128 = 0;
    for ch in s.chars() {
        let d = ch.to_digit(10)? as i128;
        n = n.checked_mul(10)?.checked_add(d)?;
    }
    Some(n)
}

/// 只有 親指１、親指２ 的拇指：親指１ 是不是掌根那节（離手腕近）。
///
/// 对应 Python `_thumb_at_root`。
pub fn thumb_at_root(
    bones: &[Bone],
    human: &BTreeMap<String, usize>,
    fingers: &FingerDigits,
    side: &str,
    b: usize,
) -> bool {
    let hd = human.get(&format!("{side}Hand")).copied();
    let mid = fingers
        .get(&(side.to_string(), "Middle".to_string()))
        .and_then(|d| d.get(&1).copied());
    let (Some(hd), Some(mid)) = (hd, mid) else {
        return false;
    };
    let w = bones[hd].pos;
    let ref_d = dist3(w, bones[mid].pos);
    ref_d > 1e-6 && dist3(w, bones[b].pos) < 0.65 * ref_d
}

/// 沿 `VRM_PARENT` 往上找第一个在 `present` 里的骨位（跳过模型没有的可选骨位）。
pub fn vrm_anchor_by<F: Fn(&str) -> bool>(name: &str, present: F) -> Option<&'static str> {
    let mut p: Option<&'static str> = VRM_PARENT.get(name).map(String::as_str);
    while let Some(cur) = p {
        if present(cur) {
            return Some(cur);
        }
        p = VRM_PARENT.get(cur).map(String::as_str);
    }
    None
}

/// [`vrm_anchor_by`] 的集合版本（`present` 为骨位字符串集合）。
pub fn vrm_anchor(name: &str, present: &HashSet<String>) -> Option<&'static str> {
    vrm_anchor_by(name, |k| present.contains(k))
}

/// 骨位在 VRM 规范层级里的深度（hips 为 0）。
pub fn vrm_depth(name: &str) -> usize {
    let mut d = 0usize;
    let mut cur = name;
    while let Some(p) = VRM_PARENT.get(cur) {
        cur = p.as_str();
        d += 1;
    }
    d
}

/// 保证每个 humanoid 骨都在它规范父骨位的子树里，必要时改挂父骨。
///
/// 对应 Python `_fix_humanoid_hierarchy`。`human` 与 `parents` 会被原地修改。
pub fn fix_humanoid_hierarchy(
    human: &mut BTreeMap<String, usize>,
    parents: &mut [i32],
    bones: &[Bone],
    required: &HashSet<String>,
    log: &mut Logger,
) {
    let mut keys: Vec<String> = human.keys().cloned().collect();
    keys.sort_by_key(|h| vrm_depth(h));
    for h in keys {
        if !human.contains_key(&h) {
            continue;
        }
        let anc = vrm_anchor_by(&h, |k| human.contains_key(k));
        let Some(anc) = anc else {
            continue;
        };
        let anc = anc.to_string();
        let (Some(&a), Some(&c)) = (human.get(&anc), human.get(&h)) else {
            continue;
        };
        if a == c {
            human.remove(&h);
            log.log(
                format!("骨骼：{h} 与 {anc} 对应同一根骨骼，已忽略 {h}"),
                Some("warn"),
            );
            continue;
        }
        if is_ancestor(parents, a as i32, c as i32) {
            continue;
        }
        let old = parents[c];
        if reparent(parents, c as i32, a as i32) {
            let old_name = if old >= 0 && (old as usize) < bones.len() {
                bones[old as usize].name.clone()
            } else {
                "无".to_string()
            };
            log.log(
                format!(
                    "骨骼层级：{h}（{}）不在 {anc}（{}）之下，已移至其下（原父骨骼 {old_name}）",
                    bones[c].name, bones[a].name
                ),
                None,
            );
        } else if !required.contains(&h) {
            human.remove(&h);
            log.log(
                format!(
                    "骨骼层级：{h}（{}）无法修正，已从 humanoid 中移除",
                    bones[c].name
                ),
                Some("warn"),
            );
        } else {
            log.log(
                format!(
                    "骨骼层级：{h}（{}）无法修正，部分软件可能无法加载",
                    bones[c].name
                ),
                Some("warn"),
            );
        }
    }
}

/// 骨 `b` 这一节的末端位置（PMX 坐标）：PMX 的 tail（偏移或骨）→ 第一根子骨 → `None`。
///
/// `kids` 是父骨索引 → 子骨列表（可包含 `-1` 键；由 `_tpose_globals` 构建）。
pub fn seg_end(bones: &[Bone], kids: &BTreeMap<i32, Vec<usize>>, b: usize) -> Option<[f64; 3]> {
    let bb = &bones[b];
    let pos = to_f64(bb.pos);
    match (&bb.tail, bb.tail_kind) {
        (Tail::Offset(t), 0) => {
            let sum: f64 = t.iter().map(|&x| (x as f64) * (x as f64)).sum();
            if sum > 1e-10 {
                return Some([
                    pos[0] + t[0] as f64,
                    pos[1] + t[1] as f64,
                    pos[2] + t[2] as f64,
                ]);
            }
        }
        (Tail::Bone(t), _) => {
            let t = *t;
            if t >= 0 && (t as usize) < bones.len() && t as usize != b {
                let q = to_f64(bones[t as usize].pos);
                let s = (q[0] - pos[0]).powi(2) + (q[1] - pos[1]).powi(2) + (q[2] - pos[2]).powi(2);
                if s > 1e-10 {
                    return Some(q);
                }
            }
        }
        _ => {}
    }
    if let Some(children) = kids.get(&(b as i32)) {
        for &c in children {
            let q = to_f64(bones[c].pos);
            let s = (q[0] - pos[0]).powi(2) + (q[1] - pos[1]).powi(2) + (q[2] - pos[2]).powi(2);
            if s > 1e-10 {
                return Some(q);
            }
        }
    }
    None
}

/// 三维向量叉积。
pub fn cross(a: &[f64; 3], b: &[f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

struct Aim {
    end: [f64; 3],
    tgt: [f64; 3],
    palm: Option<(usize, usize)>,
    side: &'static str,
    kind: &'static str,
}

fn local_of(
    i: usize,
    depth: usize,
    local: &BTreeMap<usize, [f64; 9]>,
    memo: &mut BTreeMap<usize, Option<[f64; 9]>>,
    bones: &[Bone],
) -> Option<[f64; 9]> {
    if let Some(&cached) = memo.get(&i) {
        return cached;
    }
    let mut m = local.get(&i).copied();
    if let Some((src_i, rate)) = bones[i].inherit_rot {
        if depth < 16 && src_i >= 0 && (src_i as usize) < bones.len() && src_i as usize != i {
            if let Some(src) = local_of(src_i as usize, depth + 1, local, memo, bones) {
                let (ax, ang) = to_axis_angle(&src);
                let g = axis_angle(&ax, ang * rate as f64);
                m = Some(match m {
                    Some(mm) => m3mul(&mm, &g),
                    None => g,
                });
            }
        }
    }
    memo.insert(i, m);
    m
}

/// 算出把模型摆成 VRM T-pose 的逐骨全局变换。
///
/// 对应 Python `_tpose_globals`。返回 `{骨: (M, t)}`（`x' = M·x + t`）；没有需要转的
/// 返回 `None`。
pub fn tpose_globals(
    bones: &[Bone],
    parents: &[i32],
    order: &[usize],
    human: &BTreeMap<String, usize>,
    log: &mut Logger,
) -> Option<BTreeMap<usize, ([f64; 9], [f64; 3])>> {
    let pos: Vec<[f64; 3]> = bones.iter().map(|b| to_f64(b.pos)).collect();
    let mut kids: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
    for (i, &p) in parents.iter().enumerate() {
        kids.entry(p).or_default().push(i);
    }
    let mut local: BTreeMap<usize, [f64; 9]> = BTreeMap::new();
    let mut sides: BTreeMap<&'static str, f64> = BTreeMap::new();
    for side in ["left", "right"] {
        let ua = human.get(&format!("{side}UpperArm")).copied();
        let la = human.get(&format!("{side}LowerArm")).copied();
        let hd = human.get(&format!("{side}Hand")).copied();
        if let Some(hd) = hd {
            let refx = match ua {
                Some(u) => pos[u][0],
                None => 0.0,
            };
            sides.insert(side, if pos[hd][0] - refx >= 0.0 { 1.0 } else { -1.0 });
        }
        let (Some(ua), Some(la)) = (ua, la) else {
            continue;
        };
        let d1 = [
            pos[la][0] - pos[ua][0],
            pos[la][1] - pos[ua][1],
            pos[la][2] - pos[ua][2],
        ];
        let tgt = [if d1[0] >= 0.0 { 1.0 } else { -1.0 }, 0.0, 0.0];
        sides.insert(side, tgt[0]);
        let (r1_calc, a1_calc) = align(&d1, &tgt);
        let (r1, a1) = if a1_calc > ONE_DEG {
            local.insert(ua, r1_calc);
            (r1_calc, a1_calc)
        } else {
            (I3, 0.0)
        };
        let mut a2 = 0.0f64;
        if let Some(hd) = hd {
            let d2v = [
                pos[hd][0] - pos[la][0],
                pos[hd][1] - pos[la][1],
                pos[hd][2] - pos[la][2],
            ];
            let d2 = m3vec(&r1, &d2v);
            let (r2w, a2_calc) = align(&d2, &tgt);
            if a2_calc > ONE_DEG {
                // 局部旋转作用在父骨（上臂）旋转之前的空间里。
                local.insert(la, m3mul(&m3mul(&m3_transpose(&r1), &r2w), &r1));
                a2 = a2_calc;
            } else {
                a2 = 0.0;
            }
        }
        if a1 != 0.0 || a2 != 0.0 {
            log.log(
                format!(
                    "T-pose：{} 上臂 {:.1}° · 前臂 {:.1}°",
                    if side == "left" { "左" } else { "右" },
                    a1.to_degrees(),
                    a2.to_degrees()
                ),
                None,
            );
        }
    }
    // 手和手指：要转到的方向在下面按父骨在前的顺序边走边算。
    let mut aim: BTreeMap<usize, Aim> = BTreeMap::new();
    let sqrt_half = 0.5f64.sqrt();
    let sides_snapshot: Vec<(&'static str, f64)> = sides.iter().map(|(&s, &v)| (s, v)).collect();
    for (side, sx) in sides_snapshot {
        let hd = human[&format!("{side}Hand")];
        let mut chains: Vec<(&'static str, Vec<usize>)> = Vec::new();
        for f in HAND_FINGERS {
            let mut ch = Vec::new();
            for s_ in DIGIT_SEGS {
                if let Some(&idx) = human.get(&format!("{side}{f}{s_}")) {
                    ch.push(idx);
                }
            }
            chains.push((f, ch));
        }
        let chain_first = |name: &str| -> Option<usize> {
            chains
                .iter()
                .find(|(f, _)| *f == name)
                .and_then(|(_, c)| c.first().copied())
        };
        let mid = chain_first("Middle");
        let idx = chain_first("Index");
        let lit = chain_first("Little");
        if let Some(mid0) = mid {
            aim.insert(
                hd,
                Aim {
                    end: pos[mid0],
                    tgt: [sx, 0.0, 0.0],
                    palm: if let (Some(i0), Some(l0)) = (idx, lit) {
                        Some((i0, l0))
                    } else {
                        None
                    },
                    side,
                    kind: "hand",
                },
            );
        }
        let thumb = [sx * sqrt_half, 0.0, -sqrt_half];
        let chains_snapshot = chains.clone();
        for (f, ch) in &chains_snapshot {
            for (k, &b) in ch.iter().enumerate() {
                let mut end: Option<[f64; 3]> = if k + 1 < ch.len() {
                    Some(pos[ch[k + 1]])
                } else {
                    seg_end(bones, &kids, b)
                };
                if end.is_some() && k + 1 == ch.len() && k > 0 {
                    // 末节的方向只能靠 tail / 子骨猜：和上一节差得太远（> 60°）的不可信，
                    // 这一节就跟着上一节转。
                    let prev = [
                        pos[b][0] - pos[ch[k - 1]][0],
                        pos[b][1] - pos[ch[k - 1]][1],
                        pos[b][2] - pos[ch[k - 1]][2],
                    ];
                    let e = end.unwrap();
                    let dir = [e[0] - pos[b][0], e[1] - pos[b][1], e[2] - pos[b][2]];
                    if align(&prev, &dir).1 > 60f64.to_radians() {
                        end = None;
                    }
                }
                if let Some(e) = end {
                    aim.insert(
                        b,
                        Aim {
                            end: e,
                            tgt: if *f == "Thumb" { thumb } else { [sx, 0.0, 0.0] },
                            palm: None,
                            side,
                            kind: if *f == "Thumb" { "thumb" } else { "finger" },
                        },
                    );
                }
            }
        }
    }
    let mut memo: BTreeMap<usize, Option<[f64; 9]>> = BTreeMap::new();
    let mut worst: BTreeMap<(&'static str, &'static str), f64> = BTreeMap::new();
    let mut glob: BTreeMap<usize, ([f64; 9], [f64; 3])> = BTreeMap::new();
    for &i in order {
        let p = parents[i];
        let (pm, pt) = if p >= 0 && (p as usize) < bones.len() {
            glob.get(&(p as usize)).copied().unwrap_or((I3, [0.0; 3]))
        } else {
            (I3, [0.0; 3])
        };
        let mut lm = local_of(i, 0, &local, &mut memo, bones);
        if let Some(aim_i) = aim.get(&i) {
            let base = match lm {
                Some(m) => m3mul(&pm, &m),
                None => pm,
            };
            let fwd = [
                aim_i.end[0] - pos[i][0],
                aim_i.end[1] - pos[i][1],
                aim_i.end[2] - pos[i][2],
            ];
            let fwd_rot = m3vec(&base, &fwd);
            let (mut r, a) = align(&fwd_rot, &aim_i.tgt);
            let mut roll = 0.0f64;
            if let Some((p0, p1)) = aim_i.palm {
                // 掌面法线（掌心那一侧）：左手 前进方向 × (小指根 − 食指根)，右手反过来。
                let across = [
                    pos[p1][0] - pos[p0][0],
                    pos[p1][1] - pos[p0][1],
                    pos[p1][2] - pos[p0][2],
                ];
                let cr = cross(&fwd, &across);
                let rb = m3mul(&r, &base);
                let mut n = m3vec(&rb, &cr);
                n = [
                    n[0] * aim_i.tgt[0],
                    n[1] * aim_i.tgt[0],
                    n[2] * aim_i.tgt[0],
                ];
                let dot = n[0] * aim_i.tgt[0] + n[1] * aim_i.tgt[1] + n[2] * aim_i.tgt[2];
                n = [
                    n[0] - aim_i.tgt[0] * dot,
                    n[1] - aim_i.tgt[1] * dot,
                    n[2] - aim_i.tgt[2] * dot,
                ];
                if n[0] * n[0] + n[1] * n[1] + n[2] * n[2] > 1e-12 {
                    let (r2, roll_calc) = align(&n, &[0.0, -1.0, 0.0]);
                    roll = roll_calc;
                    if roll > ONE_DEG {
                        r = m3mul(&r2, &r);
                    } else {
                        roll = 0.0;
                    }
                }
            }
            if a > ONE_DEG || roll != 0.0 {
                let new_lm = m3mul(&m3_transpose(&pm), &m3mul(&r, &base));
                lm = Some(new_lm);
                local.insert(i, new_lm);
                memo.insert(i, Some(new_lm));
                let key = (aim_i.side, aim_i.kind);
                let old = worst.get(&key).copied().unwrap_or(0.0);
                worst.insert(key, old.max(a.to_degrees()));
                if roll != 0.0 {
                    worst.insert((aim_i.side, "palm"), roll.to_degrees());
                }
            }
        }
        let Some(lm_val) = lm else {
            glob.insert(i, (pm, pt));
            continue;
        };
        // 绕骨骼自身位置旋转：x → R(x − p) + p，再叠父骨变换。
        let rp = m3vec(&lm_val, &pos[i]);
        let lt = [pos[i][0] - rp[0], pos[i][1] - rp[1], pos[i][2] - rp[2]];
        let m = m3mul(&pm, &lm_val);
        let t = m3vec(&pm, &lt);
        glob.insert(i, (m, [t[0] + pt[0], t[1] + pt[1], t[2] + pt[2]]));
    }
    let sides_final: Vec<&'static str> = sides.keys().copied().collect();
    for side in sides_final {
        let w = [
            worst.get(&(side, "hand")).copied().unwrap_or(0.0),
            worst.get(&(side, "palm")).copied().unwrap_or(0.0),
            worst.get(&(side, "finger")).copied().unwrap_or(0.0),
            worst.get(&(side, "thumb")).copied().unwrap_or(0.0),
        ];
        if w.iter().any(|&x| x != 0.0) {
            log.log(
                format!(
                    "T-pose：{} 手 {:.1}° · 掌心 {:.1}° · 四指最多 {:.1}° · 拇指最多 {:.1}°",
                    if side == "left" { "左" } else { "右" },
                    w[0],
                    w[1],
                    w[2],
                    w[3]
                ),
                None,
            );
        }
    }
    if local.is_empty() {
        None
    } else {
        Some(glob)
    }
}

/// 把骨骼重排成「父在前」，返回 (新序号→原序号, 原序号→新序号)。
///
/// 对应 Python `_topo_bones`。`remap` 在 Rust 端是长度 n 的 `Vec<usize>`：
/// `remap[old] == new`。
pub fn topo_bones(parents: &[i32]) -> (Vec<usize>, Vec<usize>) {
    let n = parents.len();
    let mut depth = vec![0usize; n];
    for i in 0..n {
        let mut seen: HashSet<usize> = HashSet::new();
        let mut d = 0usize;
        let mut k = i;
        while d <= n + 5 {
            let p = parents[k];
            if p < 0 || p as usize >= n || p as usize == k || seen.contains(&(p as usize)) {
                break;
            }
            seen.insert(p as usize);
            d += 1;
            k = p as usize;
        }
        depth[i] = d;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| (depth[i], i));
    let mut remap = vec![0usize; n];
    for (new_i, &old_i) in order.iter().enumerate() {
        remap[old_i] = new_i;
    }
    (order, remap)
}
