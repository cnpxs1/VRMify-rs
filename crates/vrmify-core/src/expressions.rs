//! 表情：PMX 顶点 / 材质表情（含グループ展开）→ morph target + VRM 表情
//! （1.0 expressions / 0.x blendShapeGroups）。
//!
//! 逐函数移植自 `convert/vrmconv/expressions.py`。与 Python 的对应关系：
//!
//! * 输入是 [`FlatMorph`] 列表（[`crate::morphbake`] / [`_flatten_morphs`] 的结果），
//!   输出统一是 `serde_json::Value`：1.0 有 `target_names`、`preset`、`custom`、
//!   `blend_groups`（空数组），0.x 的 `preset` / `custom` 为空对象、`blend_groups` 有内容。
//!   绑定里的 `index` 先是全局 morph target 序号，`node` / `mesh` 先写 0，分好网格后由
//!   [`crate::mesh::remap_binds`] 改写。
//! * 输入 `prims` 是 `mesh::build_primitives` 的结果；本模块只往 `prims[i].tmap` 写
//!   target accessor（键是全局 target 序号，值是 accessor 序号）；其余目标由
//!   `mesh::build_meshes` 分组后按需补零。
//! * Python 传入的 `gb` 不单独出现：accessor 直接通过 `mats.gb`（[`MaterialBuilder`]
//!   借用的同一个 `GlbBuilder`）追加，避免 Rust 的可变借用冲突。
//! * `xf` 是 `Fn([f64; 3]) -> [f64; 3]`（与 `mesh::build_primitives` 的 `xf` 约定一致，
//!   纯线性缩放 / 翻轴）；表情偏移量按同一变换处理（含缩放，不只是方向）。
//! * `vmat` 是 `skeleton::apply_tpose` 返回的逐顶点混合旋转（`Option<Vec<Option<[f64; 9]>>>`），
//!   传 `None` 表示没有 T-pose 旋转。
//! * 名字里的 NFKC 归一化复用 [`crate::springbone::nfkc`]（与 Python
//!   `unicodedata.normalize("NFKC", ...)` 对应）。
//!
//! 顶层函数名与 Python 相同（含前导下划线），另为常用函数提供去掉下划线的别名。

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::LazyLock;

use regex::{Captures, Regex};
use serde_json::{json, Map, Value};
use vrmify_formats::model::{Model, Morph, MorphOffset, Vertex};
use vrmify_rules::{default_ruleset_ref, ComboCandidate, RuleSet};

use crate::flat::{FlatMorph, MaterialOp};
use crate::logging::Logger;
use crate::materials::{self, MaterialBuilder};
use crate::mesh::Prim;
use crate::morphbake::{self, BoneBaker, BoneOffset, Deltas};

/// 表情名里表示「英文部位名」的占位符（对应 Python `EN`）。
pub const EN: &str = "@en";

/// VRM 1.0 预设名集合（对应 Python `PRESETS_1`）。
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

/// VRM 0.x 预设名集合（对应 Python `PRESETS_0`）。
pub const PRESETS_0: [&str; 17] = [
    "neutral",
    "a",
    "i",
    "u",
    "e",
    "o",
    "blink",
    "joy",
    "angry",
    "sorrow",
    "fun",
    "lookup",
    "lookdown",
    "lookleft",
    "lookright",
    "blink_l",
    "blink_r",
];

/// 眼睛是闭着笑的预设（对应 Python `BLINK_BLEND`）：设 `overrideBlink: blend`，
/// 不然再眨眼会闭两遍；别的预设不设——游戏播难过、生气时照样眨眼。
pub const BLINK_BLEND: [&str; 2] = ["happy", "relaxed"];

// ---------------------------------------------------------------- 命名识别 --

static KEY_PREFIX_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(?:blendshape\d*|vrc)\.").expect("内置正则应当合法"));
static KEY_SIDE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[_.\- ]+([lr])$").expect("内置正则应当合法"));
static KEY_SEP_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[_.\- ]+").expect("内置正则应当合法"));
static CAMEL_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"([a-z])([A-Z])").expect("内置正则应当合法"));

/// 比较用的名字：全角半角统一（ｷﾘｯ = キリッ、２ = 2）、小写、去掉 blendShape. / vrc. 前缀和
/// 英文分隔符（_ . - 空格），结尾的 _L / _R 写成 left / right（eyeBlink_L = eyeBlinkLeft）。
/// ∧ ω ▲ 这类符号表情名不动。对应 Python `_key`。
pub fn _key(name: &str) -> String {
    let s = crate::springbone::nfkc(name).trim().to_lowercase();
    let s = KEY_PREFIX_RE.replace(&s, "").into_owned();
    let s = KEY_SIDE_RE
        .replace(&s, |caps: &Captures| {
            if &caps[1] == "l" {
                "left".to_string()
            } else {
                "right".to_string()
            }
        })
        .into_owned();
    KEY_SEP_RE.replace_all(&s, "").into_owned()
}

/// [`_key`] 的别名（去掉前导下划线的公开名）。
pub fn key(name: &str) -> String {
    _key(name)
}

/// 顶点偏移字典的总 L1 位移幅值（用于同名表情择优与单眼眨眼判定）。对应 Python `_delta_energy`。
pub fn _delta_energy(d: &Deltas) -> f64 {
    d.values()
        .map(|v| v[0].abs() as f64 + v[1].abs() as f64 + v[2].abs() as f64)
        .sum()
}

/// 模型里的表情名索引：按 [`_key`] 找；找不到时认变体后缀 A / B / 1 / 2 / 3（怒りA、にこりB、
/// 笑い2），不认 L / R 这类单边的。多个候选命中同一个规范键时，优先选面板匹配、偏移非空
/// 且幅值更大的项。对应 Python `Lookup`。
///
/// Python 的 `Lookup(names, deltas=None, panel=None, key_of=None)` 在这里拆成
/// [`Lookup::new`] / [`Lookup::with_key_fn`] 加 [`Lookup::with_deltas`] /
/// [`Lookup::with_panel`] 的链式调用（后两者会重建按规范键的择优索引）。
#[derive(Clone, Debug, Default)]
pub struct Lookup {
    /// 模型里的原始名字（保持调用方给的顺序；[`_en_part`] 按这个顺序择优）。
    pub names: Vec<String>,
    /// 名字 → 顶点偏移的 L1 幅值（只用于择优评分）。
    energies: HashMap<String, f64>,
    /// 名字 → PMX 面板号（缺省 / `None` 视为无面板）。
    panel: HashMap<String, Option<u8>>,
    /// 名字 → 自定义规范键（对应 Python `key_of` 的预计算结果）。
    custom_keys: HashMap<String, String>,
    /// 规范键 → 所有候选名字（保持 `names` 的顺序）。
    by_key_all: HashMap<String, Vec<String>>,
    /// 规范键 → 无面板偏好时的择优结果。
    pub by_key: HashMap<String, String>,
}

impl Lookup {
    /// 只按名字创建（规范键用 [`_key`]），没有偏移 / 面板信息。
    pub fn new<I, S>(names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self::with_key_fn(names, |n| _key(n))
    }

    /// 用自定义规范键函数创建（对应 Python `key_of` 参数）。
    pub fn with_key_fn<I, S, F>(names: I, key_of: F) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
        F: Fn(&str) -> String,
    {
        let names: Vec<String> = names.into_iter().map(Into::into).collect();
        let mut custom_keys: HashMap<String, String> = HashMap::new();
        for n in &names {
            custom_keys.insert(n.clone(), key_of(n));
        }
        let mut lk = Lookup {
            names,
            energies: HashMap::new(),
            panel: HashMap::new(),
            custom_keys,
            by_key_all: HashMap::new(),
            by_key: HashMap::new(),
        };
        lk.rebuild_index();
        lk
    }

    /// 设置「名字 → 顶点偏移」表（只取 L1 幅值用于评分），并重建索引。
    pub fn with_deltas(mut self, deltas: &BTreeMap<String, Deltas>) -> Self {
        self.energies = deltas
            .iter()
            .map(|(n, d)| (n.clone(), _delta_energy(d)))
            .collect();
        self.rebuild_index();
        self
    }

    /// 设置「名字 → PMX 面板号」，并重建索引。
    pub fn with_panel(mut self, panel: &HashMap<String, Option<u8>>) -> Self {
        self.panel = panel.clone();
        self.rebuild_index();
        self
    }

    /// 按当前的名字 / 偏移 / 面板重建规范键索引。
    fn rebuild_index(&mut self) {
        self.by_key_all.clear();
        self.by_key.clear();
        for n in &self.names {
            let k = self.custom_keys.get(n).cloned().unwrap_or_else(|| _key(n));
            self.by_key_all.entry(k).or_default().push(n.clone());
        }
        let keys: Vec<String> = self.by_key_all.keys().cloned().collect();
        for k in keys {
            let cands = self.by_key_all[&k].clone();
            let chosen = self.pick(&cands, None);
            self.by_key.insert(k, chosen);
        }
    }

    /// 给候选名字打分：`(面板是否匹配 / 可接受, 偏移是否非空, 幅值, -下标)`。
    fn score(&self, n: &str, idx: usize, want_panel: Option<u8>) -> (i32, i32, f64, i64) {
        let p_ok = match want_panel {
            Some(w) => {
                let p = self.panel.get(n).copied().flatten();
                if p == Some(w) {
                    2
                } else if matches!(p, None | Some(0) | Some(4)) {
                    1
                } else {
                    0
                }
            }
            None => 0,
        };
        let e = self.energies.get(n).copied().unwrap_or(0.0);
        (p_ok, if e > 0.0 { 1 } else { 0 }, e, -(idx as i64))
    }

    /// 从候选里选最优（Python `_pick`：`max(..., key=score)`，并列取最前面的）。
    fn pick(&self, cands: &[String], want_panel: Option<u8>) -> String {
        if cands.len() == 1 {
            return cands[0].clone();
        }
        let mut best = 0usize;
        let mut best_score = self.score(&cands[0], 0, want_panel);
        for (idx, n) in cands.iter().enumerate().skip(1) {
            let sc = self.score(n, idx, want_panel);
            let greater = if sc.0 != best_score.0 {
                sc.0 > best_score.0
            } else if sc.1 != best_score.1 {
                sc.1 > best_score.1
            } else if sc.2 != best_score.2 {
                sc.2 > best_score.2
            } else {
                sc.3 > best_score.3
            };
            if greater {
                best = idx;
                best_score = sc;
            }
        }
        cands[best].clone()
    }

    /// 按规范键查名字（不认单边 L / R 后缀；认 A / B / 1 / 2 / 3 变体后缀）。
    /// `want_panel` 是面板偏好（对应 Python `want_panel=None`）。
    pub fn get(&self, cand: &str, want_panel: Option<u8>) -> Option<String> {
        let k = _key(cand);
        if let Some(cands) = self.by_key_all.get(&k) {
            return Some(if want_panel.is_some() {
                self.pick(cands, want_panel)
            } else {
                self.by_key
                    .get(&k)
                    .cloned()
                    .unwrap_or_else(|| cands[0].clone())
            });
        }
        for suf in ["a", "b", "1", "2", "3"] {
            let ks = format!("{k}{suf}");
            if let Some(cands) = self.by_key_all.get(&ks) {
                return Some(if want_panel.is_some() {
                    self.pick(cands, want_panel)
                } else {
                    self.by_key
                        .get(&ks)
                        .cloned()
                        .unwrap_or_else(|| cands[0].clone())
                });
            }
        }
        None
    }

    /// 几个名字都有 → 实际名字的列表；缺一个、或有重复命中同一个名字就返回 `None`。
    /// 对应 Python `Lookup.all`。
    pub fn all<S: AsRef<str>>(&self, cands: &[S], want_panel: Option<u8>) -> Option<Vec<String>> {
        let mut got: Vec<String> = Vec::with_capacity(cands.len());
        for c in cands {
            got.push(self.get(c.as_ref(), want_panel)?);
        }
        let uniq: HashSet<&String> = got.iter().collect();
        if uniq.len() == got.len() {
            Some(got)
        } else {
            None
        }
    }
}

fn en_vowel(k: &str) -> Option<&'static str> {
    match k {
        "a" | "aa" => Some("aa"),
        "i" | "ih" => Some("ih"),
        "u" | "ou" => Some("ou"),
        "e" | "ee" => Some("ee"),
        "o" | "oh" => Some("oh"),
        _ => None,
    }
}

fn en_emo(k: &str) -> Option<&'static str> {
    match k {
        "joy" | "happy" | "smile" => Some("happy"),
        "angry" | "anger" => Some("angry"),
        "sorrow" | "sad" => Some("sad"),
        "fun" | "relaxed" => Some("relaxed"),
        "surprised" | "surprise" => Some("surprised"),
        "neutral" => Some("neutral"),
        _ => None,
    }
}

/// Python `_TO_0X.get(p, p)` 的查表部分；不在表里返回 `None`（调用方保留原名）。
fn to_0x(p: &str) -> Option<&'static str> {
    match p {
        "happy" => Some("joy"),
        "aa" => Some("a"),
        "ih" => Some("i"),
        "ou" => Some("u"),
        "ee" => Some("e"),
        "oh" => Some("o"),
        "sad" => Some("sorrow"),
        "relaxed" => Some("fun"),
        "blinkLeft" => Some("blink_l"),
        "blinkRight" => Some("blink_r"),
        "lookUp" => Some("lookup"),
        "lookDown" => Some("lookdown"),
        "lookLeft" => Some("lookleft"),
        "lookRight" => Some("lookright"),
        _ => None,
    }
}

fn capitalize(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        None => String::new(),
        Some(first) => first.to_uppercase().collect::<String>() + &chars.as_str().to_lowercase(),
    }
}

/// 英文表情名 → VRM 1.0 预设名（只认口头 / 情绪 / 眨眼等常见形态）。
/// 对应 Python `_preset_en(name, is1)`。
pub fn _preset_en(name: &str, is1: bool) -> Option<String> {
    static EN_PREFIX_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^blendshape\d*\.").expect("内置正则应当合法"));
    static EN_VOWEL_RE1: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^(?:.*[._])?(?:mth|mouth|v)[._]?(aa|ih|ou|ee|oh|a|i|u|e|o)$")
            .expect("内置正则应当合法")
    });
    static EN_VOWEL_RE2: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"^(aa|ih|ou|ee|oh|a|i|u|e|o)$").expect("内置正则应当合法"));
    static EN_MOUTH_OPEN_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"mouth_?open$").expect("内置正则应当合法"));
    static EN_LOOK_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"^(?:.*[._])?look_?(up|down|left|right)$").expect("内置正则应当合法")
    });
    static EN_BLINK_L_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(blink|eye_?close[d]?|eye_def_c)[._]?(l|left)$").expect("内置正则应当合法")
    });
    static EN_BLINK_R_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(blink|eye_?close[d]?|eye_def_c)[._]?(r|right)$").expect("内置正则应当合法")
    });
    static EN_BLINK_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?:^|[._])(blink|eye_?close[d]?|eye_def_c)$").expect("内置正则应当合法")
    });
    static EN_FEEL_RE: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?:^|[._])(?:all_|face_)?([a-z]+)$").expect("内置正则应当合法")
    });
    static EN_ALL_RE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?:^|_)(?:fcl_)?all_|^face_").expect("内置正则应当合法"));

    let mut s = name
        .trim()
        .to_lowercase()
        .replace('-', "_")
        .replace(' ', "_");
    s = EN_PREFIX_RE.replace(&s, "").into_owned();
    let mut p: Option<String> = None;
    if let Some(caps) = EN_VOWEL_RE1
        .captures(&s)
        .or_else(|| EN_VOWEL_RE2.captures(&s))
    {
        p = en_vowel(&caps[1]).map(|x| x.to_string());
    } else if EN_MOUTH_OPEN_RE.is_match(&s) {
        p = Some("aa".to_string());
    } else if let Some(caps) = EN_LOOK_RE.captures(&s) {
        let mut dir = caps[1].to_string();
        let mut chars = dir.chars();
        if let Some(first) = chars.next() {
            dir = first.to_ascii_uppercase().to_string() + chars.as_str();
        }
        p = Some(format!("look{dir}"));
    } else if EN_BLINK_L_RE.is_match(&s) {
        p = Some("blinkLeft".to_string());
    } else if EN_BLINK_R_RE.is_match(&s) {
        p = Some("blinkRight".to_string());
    } else if EN_BLINK_RE.is_match(&s) {
        p = Some("blink".to_string());
    } else if let Some(caps) = EN_FEEL_RE.captures(&s) {
        let word = &caps[1];
        if let Some(emo) = en_emo(word) {
            if s == word || EN_ALL_RE.is_match(&s) {
                p = Some(emo.to_string());
            }
        }
    }
    if let Some(pv) = &p {
        if !is1 {
            let q = to_0x(pv).unwrap_or(pv.as_str()).to_string();
            if PRESETS_0.contains(&q.as_str()) {
                return Some(q);
            }
            return None;
        }
    }
    p
}

/// [`_preset_en`] 的别名。
pub fn preset_en(name: &str, is1: bool) -> Option<String> {
    _preset_en(name, is1)
}

/// 由规则集构建「_key(表情名) → 预设」表（`is1` 为真取 1.0 表，否则 0.x 表）。
pub fn table_key(is1: bool, rules: Option<&RuleSet>) -> BTreeMap<String, String> {
    let r = rules.unwrap_or_else(|| default_ruleset_ref());
    let src = if is1 { &r.preset_1_0 } else { &r.preset_0_x };
    src.iter().map(|(n, p)| (_key(n), p.clone())).collect()
}

/// 由规则集构建中文名预设表「_key(中文表情名) → 预设」。
pub fn cn_key(rules: Option<&RuleSet>) -> BTreeMap<String, String> {
    let r = rules.unwrap_or_else(|| default_ruleset_ref());
    r.preset_cn
        .iter()
        .map(|(n, p)| (_key(n), p.clone()))
        .collect()
}

static TABLE_SUFFIX_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^(.+?)[ab123]$").expect("内置正则应当合法"));

/// MMD 日文名、中文名 → 预设（按 [`_key`] 比较，ｷﾘｯ / キリッ、あ２ / あ2 都认）。
/// `keys`：模型里所有表情名的 `_key`；给了的话也认变体后缀（啊2、まばたきA），前提是
/// 模型里没有不带后缀的那个。对应 Python `_table_preset`。
///
/// `table_key_` / `cn_key_` 是预计算好的规则表（Python 的 `table_key` / `cn_key` 关键字
/// 参数）；为 `None` 时按 `rules`（或内置默认规则）现算。`rules` 与预计算表都给时，
/// 变体后缀的「模型里有没有不带后缀的名字」仍由 `keys` 决定。
pub fn _table_preset(
    name: &str,
    is1: bool,
    keys: &HashSet<String>,
    table_key_: Option<&BTreeMap<String, String>>,
    cn_key_: Option<&BTreeMap<String, String>>,
    rules: Option<&RuleSet>,
) -> Option<String> {
    let owned_t;
    let tmap: &BTreeMap<String, String> = match table_key_ {
        Some(t) => t,
        None => {
            owned_t = table_key(is1, rules);
            &owned_t
        }
    };
    let owned_c;
    let cmap: &BTreeMap<String, String> = match cn_key_ {
        Some(c) => c,
        None => {
            owned_c = cn_key(rules);
            &owned_c
        }
    };
    let mut k = _key(name);
    if !tmap.contains_key(&k) && !cmap.contains_key(&k) {
        if let Some(caps) = TABLE_SUFFIX_RE.captures(&k) {
            let base = caps[1].to_string();
            if !keys.contains(&base) {
                k = base;
            }
        }
    }
    if let Some(p) = tmap.get(&k) {
        if !p.is_empty() {
            return Some(p.clone());
        }
    }
    if let Some(p) = cmap.get(&k) {
        if !p.is_empty() {
            if !is1 {
                let q = to_0x(&p).unwrap_or(p.as_str()).to_string();
                if PRESETS_0.contains(&q.as_str()) {
                    return Some(q);
                }
                return None;
            }
            return Some(p.clone());
        }
    }
    None
}

/// [`_table_preset`] 的便捷版本：按 `rules` 现算预设表，`keys` 为模型里所有表情名的
/// `_key`（没有时传空集合）。
pub fn table_preset(
    name: &str,
    is1: bool,
    keys: &HashSet<String>,
    rules: Option<&RuleSet>,
) -> Option<String> {
    let tk = table_key(is1, rules);
    let ck = cn_key(rules);
    _table_preset(name, is1, keys, Some(&tk), Some(&ck), rules)
}

// ---------------------------------------------------------------- 英文部位 --

fn en_part_word(w: &str) -> Option<u8> {
    match w {
        "brow" | "brw" | "eyebrow" | "eyebrows" => Some(1),
        "eye" | "eyes" => Some(2),
        "mouth" | "mth" | "lip" | "lips" => Some(3),
        _ => None,
    }
}

fn en_feel_words(preset: &str) -> &'static [&'static str] {
    match preset {
        "happy" => &["joy", "happy", "smile", "laugh"],
        "angry" => &["angry", "anger", "mad"],
        "sad" => &["sorrow", "sad", "trouble", "worried", "worry"],
        "relaxed" => &["fun", "relaxed", "relax", "gentle"],
        "surprised" => &["surprised", "surprise", "shock", "wide"],
        _ => &[],
    }
}

const EN_SIDE: [&str; 4] = ["l", "r", "left", "right"];

/// Fcl_BRW_Angry → `[fcl, brw, angry]`；Mouth_Smile1 → `[mouth, smile]`；
/// eyeSmileLeft → `[eye, smile, left]`。对应 Python `_en_words`。
pub fn _en_words(name: &str) -> Vec<String> {
    let s = crate::springbone::nfkc(name);
    let s = CAMEL_RE.replace_all(&s, "${1}_${2}").to_lowercase();
    let mut out: Vec<String> = Vec::new();
    for w in s.split(|c: char| !(c.is_ascii_lowercase() || c.is_ascii_digit())) {
        if w.is_empty() {
            continue;
        }
        let w = w.trim_end_matches(|c: char| c.is_ascii_digit());
        if !w.is_empty() {
            out.push(w.to_string());
        }
    }
    out
}

/// 英文部位名里找「这个部位 + 这种情绪」的表情：VRoid 的 Fcl_EYE_Joy、通用的 Mouth_Sad 等。
/// 单边的（带 L / R）不算；有几个时按情绪词的优先顺序、再按模型里的顺序。
/// 对应 Python `_en_part(lookup, preset, part)`。
pub fn _en_part(lookup: &Lookup, preset: &str, part: u8) -> Option<String> {
    let feels_words = en_feel_words(preset);
    let mut best: Option<((usize, usize), String)> = None;
    for (k, n) in lookup.names.iter().enumerate() {
        let ws = _en_words(n);
        if ws.is_empty()
            || ws.iter().any(|w| EN_SIDE.contains(&w.as_str()))
            || ws.iter().any(|w| w == "all")
        {
            continue;
        }
        let parts: HashSet<u8> = ws.iter().filter_map(|w| en_part_word(w)).collect();
        // feels 是情绪词在优先词表里的下标（不是 ws 里的下标）
        let feels: Vec<usize> = feels_words
            .iter()
            .enumerate()
            .filter_map(|(i, w)| ws.iter().any(|x| x == w).then_some(i))
            .collect();
        if parts.len() == 1 && parts.contains(&part) && !feels.is_empty() {
            let rank = (*feels.iter().min().expect("feels 非空"), k);
            if best.as_ref().map_or(true, |(b, _)| rank < *b) {
                best = Some((rank, n.clone()));
            }
        }
    }
    best.map(|(_, n)| n)
}

// ---------------------------------------------------------------- 组合配方 --

fn covers_generic<T: Copy + Into<f64>>(
    big: &BTreeMap<usize, [T; 3]>,
    small: &BTreeMap<usize, [T; 3]>,
) -> bool {
    let shared: Vec<usize> = small
        .keys()
        .filter(|v| big.contains_key(v))
        .copied()
        .collect();
    if small.is_empty() || (shared.len() as f64) < 0.8 * small.len() as f64 {
        return false;
    }
    let mut a = 0.0f64;
    let mut b = 0.0f64;
    for v in shared {
        let bv = big[&v];
        let sv = small[&v];
        a += bv[0].into().abs() + bv[1].into().abs() + bv[2].into().abs();
        b += sv[0].into().abs() + sv[1].into().abs() + sv[2].into().abs();
    }
    b > 0.0 && a >= 0.5 * b
}

/// `big` 的偏移已经包含了 `small`（八成以上顶点相同、幅度一半以上）：两个一起用就动两遍。
/// 对应 Python `_covers`。
pub fn _covers<T: Copy + Into<f64>>(
    big: &BTreeMap<usize, [T; 3]>,
    small: &BTreeMap<usize, [T; 3]>,
) -> bool {
    covers_generic(big, small)
}

fn merged_deltas(deltas: &BTreeMap<String, Deltas>, names: &[String]) -> BTreeMap<usize, [f64; 3]> {
    let mut out: BTreeMap<usize, [f64; 3]> = BTreeMap::new();
    for n in names {
        if let Some(d) = deltas.get(n) {
            for (&v, &dv) in d {
                let o = out.entry(v).or_insert([0.0; 3]);
                o[0] += dv[0] as f64;
                o[1] += dv[1] as f64;
                o[2] += dv[2] as f64;
            }
        }
    }
    out
}

/// 两组表情（各是名字列表）动的是不是同一批顶点（任一方向 [`_covers`]）。
/// 对应 Python `_covers_any`。
pub fn _covers_any(deltas: &BTreeMap<String, Deltas>, a: &[String], b: &[String]) -> bool {
    let da = merged_deltas(deltas, a);
    let db = merged_deltas(deltas, b);
    covers_generic(&da, &db) || covers_generic(&db, &da)
}

/// 情绪预设组合 → `{预设（1.0 名）: [(表情名, 权重, 部位 1 眉 / 2 目 / 3 口)]}`
/// （ARKit 左右一对时同一部位有两项）。对应 Python `combo_recipes`。
///
/// * `deltas`：表情名 → 顶点偏移（只算有顶点偏移的表情）；
/// * `panel`：表情名 → PMX 面板号（缺省 / `None` 视为无面板）；
/// * 每个部位按规则 `combos` 的候选顺序找（名字按 [`Lookup`] 规则匹配）；
/// * 和已选的部位动同一批顶点（[`_covers`]）的候选跳过、换下一个；
/// * 至少两个部位找到才组合。
pub fn combo_recipes(
    deltas: &BTreeMap<String, Deltas>,
    panel: &HashMap<String, Option<u8>>,
    lookup: Option<&Lookup>,
    rules: Option<&RuleSet>,
) -> BTreeMap<String, Vec<(String, f64, u8)>> {
    let rules = rules.unwrap_or_else(|| default_ruleset_ref());
    let default_lookup;
    let lookup: &Lookup = match lookup {
        Some(l) => l,
        None => {
            let names: Vec<String> = deltas.keys().cloned().collect();
            let lk = Lookup::new(names).with_deltas(deltas);
            default_lookup = lk;
            &default_lookup
        }
    };
    let mut out: BTreeMap<String, Vec<(String, f64, u8)>> = BTreeMap::new();
    for (p, parts) in &rules.combos {
        let mut got: Vec<(Vec<String>, f64, u8)> = Vec::new();
        for (pn, cands) in parts {
            let pn = *pn;
            for (c, w) in cands {
                let names: Option<Vec<String>> = match c {
                    ComboCandidate::Name(name) if name == EN => {
                        _en_part(lookup, p, pn).map(|n| vec![n])
                    }
                    ComboCandidate::Names(names) => lookup.all(names.as_slice(), Some(pn)),
                    ComboCandidate::Name(name) => match lookup.get(name, Some(pn)) {
                        Some(n) => {
                            let allowed = match panel.get(&n).copied().flatten() {
                                None => true,
                                Some(x) => x == pn || x == 0 || x == 4,
                            };
                            if allowed {
                                Some(vec![n])
                            } else {
                                None
                            }
                        }
                        None => None,
                    },
                };
                let Some(names) = names else {
                    continue;
                };
                if names.iter().any(|n| !deltas.contains_key(n)) {
                    continue;
                }
                let clash = got.iter().any(|(gnames, _, _)| {
                    names.iter().any(|n| gnames.contains(n)) || _covers_any(deltas, &names, gnames)
                });
                if !clash {
                    got.push((names, *w, pn));
                    break;
                }
            }
        }
        if got.len() >= 2 {
            let mut flat: Vec<(String, f64, u8)> = Vec::new();
            for (names, w, pn) in got {
                for n in names {
                    flat.push((n, w, pn));
                }
            }
            out.insert(p.clone(), flat);
        }
    }
    out
}

// ---------------------------------------------------------------- 单眼眨眼 --

static WINK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new("(?i)ウィンク|ｳｨﾝｸ|wink").expect("内置正则应当合法"));
static BLINK_SIDE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?i)(?:blink|eye_?close[d]?|eye_def_c)[._ ]?(?:l|r|left|right)$|[左右]眨眼|眨眼[左右]|(?:まばたき|瞬き)[._ ]?(?:l|r|左|右)$",
    )
    .expect("内置正则应当合法")
});

/// 在 a-z 与 A-Z 之间插入下划线（Python `re.sub(r"(?<=[a-z])(?=[A-Z])", "_", s)`）。
fn camel_to_snake(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    let mut prev: Option<char> = None;
    for c in s.chars() {
        if let Some(p) = prev {
            if p.is_ascii_lowercase() && c.is_ascii_uppercase() {
                out.push('_');
            }
        }
        out.push(c);
        prev = Some(c);
    }
    out
}

/// 单眼闭眼的表情 → 优先级（0 = 名字就是单眼闭眼：eyeBlinkLeft、blink_R、左眨眼；
/// 1 = ウィンク；2 = ウィンク２ 这类笑眼版）；不是单眼闭眼 → None。对应 Python `_wink_rank`。
pub fn _wink_rank(name: &str) -> Option<u8> {
    let camel = camel_to_snake(name);
    if BLINK_SIDE_RE.is_match(&camel) {
        return Some(0);
    }
    if WINK_RE.is_match(name) {
        return Some(if name.contains('2') || name.contains('２') {
            2
        } else {
            1
        });
    }
    None
}

/// [`_wink_rank`] 的别名。
pub fn wink_rank(name: &str) -> Option<u8> {
    _wink_rank(name)
}

/// → `{(L / R, 优先级): flat 下标}`，同一格取最前面的。
///
/// MMD 惯例「ウィンク」闭左眼、「ウィンク右」闭右眼、「ウィンク２」是同一只眼的笑眼版，
/// 但不少模型不守；所以看顶点：PMX 里角色的左边是 +X，按 L1 位移幅值加权，九成以上
/// 位移在一边才算。对应 Python `_wink_sides_idx`。
pub fn _wink_sides_idx(flat: &[FlatMorph], vertices: &[Vertex]) -> BTreeMap<(char, u8), usize> {
    let mut out: BTreeMap<(char, u8), usize> = BTreeMap::new();
    for (i, fm) in flat.iter().enumerate() {
        let Some(rank) = _wink_rank(&fm.name) else {
            continue;
        };
        if fm.deltas.is_empty() {
            continue;
        }
        let mut left = 0.0f64;
        let mut total = 0.0f64;
        for (&v, off) in &fm.deltas {
            let mag = off[0].abs() as f64 + off[1].abs() as f64 + off[2].abs() as f64;
            total += mag;
            if v < vertices.len() && vertices[v].pos[0] > 0.0 {
                left += mag;
            }
        }
        if total <= 1e-12 {
            continue;
        }
        let ratio = left / total;
        let side = if ratio >= 0.9 {
            'L'
        } else if ratio <= 0.1 {
            'R'
        } else {
            continue;
        };
        out.entry((side, rank)).or_insert(i);
    }
    out
}

/// → `{(L / R, 优先级): 表情名}`（兼容接口，内部按 flat 下标定位）。
/// 对应 Python `_wink_sides`。
pub fn _wink_sides(flat: &[FlatMorph], vertices: &[Vertex]) -> BTreeMap<(char, u8), String> {
    _wink_sides_idx(flat, vertices)
        .into_iter()
        .map(|(k, i)| (k, flat[i].name.clone()))
        .collect()
}

/// 单眼眨眼 → `{flat 下标: blinkLeft / blinkRight}`（0.x：blink_l / blink_r）；
/// 按 [`_wink_rank`] 的优先级。对应 Python `_wink_presets_by_index`。
pub fn _wink_presets_by_index(
    flat: &[FlatMorph],
    vertices: &[Vertex],
    is1: bool,
) -> BTreeMap<usize, String> {
    let sides = _wink_sides_idx(flat, vertices);
    let mut out: BTreeMap<usize, String> = BTreeMap::new();
    for side in ['L', 'R'] {
        let preset = match (side, is1) {
            ('L', true) => "blinkLeft",
            ('R', true) => "blinkRight",
            ('L', false) => "blink_l",
            _ => "blink_r",
        };
        let idx = [0u8, 1, 2]
            .iter()
            .find_map(|r| sides.get(&(side, *r)).copied());
        if let Some(i) = idx {
            out.insert(i, preset.to_string());
        }
    }
    out
}

/// 单眼眨眼 → `{表情名: blinkLeft / blinkRight}`（0.x：blink_l / blink_r）；
/// 按 [`_wink_rank`] 的优先级。对应 Python `wink_presets`。
pub fn wink_presets(
    flat: &[FlatMorph],
    vertices: &[Vertex],
    is1: bool,
) -> BTreeMap<String, String> {
    _wink_presets_by_index(flat, vertices, is1)
        .into_iter()
        .map(|(i, p)| (flat[i].name.clone(), p))
        .collect()
}

// ------------------------------------------------------------- 补充自定义 --

/// 初始 alpha < 0.01 且模型中没有任何材质表情能把它显示出来的材质序号集合。
/// 对应 Python `_dead_alpha0_raw`。
pub fn _dead_alpha0_raw(model: &Model) -> BTreeSet<usize> {
    let mats = &model.materials;
    let with_faces: Vec<usize> = mats
        .iter()
        .enumerate()
        .filter(|(_, m)| m.faces >= 3)
        .map(|(mi, _)| mi)
        .collect();
    let cands: BTreeSet<usize> = with_faces
        .iter()
        .copied()
        .filter(|&mi| materials::m_alpha(&mats[mi]) < 0.01)
        .collect();
    if cands.is_empty() {
        return BTreeSet::new();
    }
    let mut alive: BTreeSet<usize> = BTreeSet::new();
    for mo in &model.morphs {
        if mo.kind != 8 {
            continue;
        }
        let ops: Vec<MaterialOp> = mo
            .offsets
            .iter()
            .filter_map(|o| match o {
                MorphOffset::Material { index, op, values } => Some(MaterialOp {
                    mat: *index,
                    op: *op,
                    values: *values,
                    rate: 1.0,
                }),
                _ => None,
            })
            .collect();
        let pending: Vec<usize> = cands
            .iter()
            .copied()
            .filter(|m| !alive.contains(m))
            .collect();
        for mi in pending {
            if let Some(r) = materials::morph_material(&mats[mi], &ops, mi as i32) {
                if r.0[3] > 0.01 {
                    alive.insert(mi);
                }
            }
        }
    }
    let dead: BTreeSet<usize> = cands.difference(&alive).copied().collect();
    if dead.len() < with_faces.len() {
        dead
    } else {
        BTreeSet::new()
    }
}

/// 眼睛高光材质的序号：名字像高光（目光、ハイライト、eye hi、目hl …），或名字精确命中
/// `hide_highlight_exact_mats`（如 hi / hi+ / Eyes+），或名字里有单独的 hi/hl 且像眼睛；
/// 头发高光和死 alpha=0 隐藏材质除外。对应 Python `_highlight_materials`。
pub fn _highlight_materials(
    model: &Model,
    prune_dead_alpha0: Option<bool>,
    rules: Option<&RuleSet>,
) -> Vec<usize> {
    let def = default_ruleset_ref();
    let rules = rules.unwrap_or(def);
    let hl_mat = &rules.hl_mat_re;
    let hl_hi = &rules.hl_hi_re;
    let hl_eye = &rules.hl_eye_re;
    let hl_not = &rules.hl_not_re;
    let hl_exact = &rules.hl_exact_mats;
    let prune = prune_dead_alpha0.unwrap_or(rules.prune_dead_alpha0);
    let dead = if prune {
        _dead_alpha0_raw(model)
    } else {
        BTreeSet::new()
    };
    let tex = &model.textures;
    let mut out: Vec<usize> = Vec::new();
    for (mi, mat) in model.materials.iter().enumerate() {
        let name = mat.name.as_str();
        let t = mat.tex;
        let tname = if t >= 0 && (t as usize) < tex.len() {
            let replaced = tex[t as usize].replace('\\', "/");
            replaced.rsplit('/').next().unwrap_or("").to_string()
        } else {
            String::new()
        };
        if hl_not.is_match(name) || mat.faces < 3 || dead.contains(&mi) {
            continue;
        }
        if hl_exact.contains(&name.trim().to_lowercase())
            || hl_mat.is_match(name)
            || (hl_hi.is_match(name) && hl_eye.is_match(name))
            || (hl_eye.is_match(name) && hl_mat.is_match(&tname))
        {
            out.push(mi);
        }
    }
    out
}

/// 把这些材质的顶点各自收到所在那一块（相连的面）的中心：面积为 0，看不见了。
/// → PMX 顶点表情的 offsets（和别的材质共用的顶点不动）。
/// 对应 Python `_collapse_morph`。
pub fn _collapse_morph(model: &Model, mats: &[usize]) -> Vec<(usize, [f32; 3])> {
    let faces = &model.faces;
    // 顶点 → 用到它的材质（只记是不是全在 mats 里）
    let mut owner: HashMap<usize, bool> = HashMap::new();
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(model.materials.len());
    let mut cur = 0usize;
    for mat in &model.materials {
        let n = mat.faces.max(0) as usize;
        ranges.push((cur, cur + n));
        cur += n;
    }
    let want: HashSet<usize> = mats.iter().copied().collect();
    for (mi, &(a, b)) in ranges.iter().enumerate() {
        let inside = want.contains(&mi);
        let end = b.min(faces.len());
        if a <= end {
            for &vi in &faces[a..end] {
                let e = owner.entry(vi as usize).or_insert(true);
                *e = *e && inside;
            }
        }
    }
    let mut parent: BTreeMap<usize, usize> = BTreeMap::new();

    /// 并查集查找（带路径压缩）。
    fn find(parent: &mut BTreeMap<usize, usize>, x: usize) -> usize {
        parent.entry(x).or_insert(x);
        let mut root = x;
        while parent[&root] != root {
            root = parent[&root];
        }
        let mut cur = x;
        while parent[&cur] != cur {
            let next = parent[&cur];
            parent.insert(cur, root);
            cur = next;
        }
        root
    }

    for &mi in mats {
        let Some(&(a, b)) = ranges.get(mi) else {
            continue;
        };
        if b < a + 3 {
            continue;
        }
        let mut k = a;
        while k + 2 < b && k + 2 < faces.len() {
            let ra = find(&mut parent, faces[k] as usize);
            let rb = find(&mut parent, faces[k + 1] as usize);
            let rc = find(&mut parent, faces[k + 2] as usize);
            parent.insert(rb, ra);
            let rc2 = find(&mut parent, rc);
            parent.insert(rc2, ra);
            k += 3;
        }
    }
    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let keys: Vec<usize> = parent.keys().copied().collect();
    for vi in keys {
        if owner.get(&vi).copied().unwrap_or(false) {
            let root = find(&mut parent, vi);
            groups.entry(root).or_default().push(vi);
        }
    }
    let verts = &model.vertices;
    let mut offsets: Vec<(usize, [f32; 3])> = Vec::new();
    for vs in groups.values() {
        if vs.is_empty() {
            continue;
        }
        let n = vs.len() as f64;
        let mut c = [0.0f64; 3];
        for &v in vs {
            let p = &verts[v].pos;
            c[0] += p[0] as f64;
            c[1] += p[1] as f64;
            c[2] += p[2] as f64;
        }
        c[0] /= n;
        c[1] /= n;
        c[2] /= n;
        for &v in vs {
            let p = verts[v].pos;
            offsets.push((
                v,
                [
                    (c[0] - p[0] as f64) as f32,
                    (c[1] - p[1] as f64) as f32,
                    (c[2] - p[2] as f64) as f32,
                ],
            ));
        }
    }
    offsets
}

/// 补充两个自定义表情，加在 `model.morphs` 末尾（之后和别的表情一样转换）：
///
/// * `hideHighlight`：关掉眼睛高光。模型有对应的表情（「ハイライト消し」「eye hi off」…）
///   就用它（几个合成一组）；没有就按材质名找眼睛高光，生成一个把这些面收成一点的顶点表情；
/// * `tongue`：吐舌。模型里「舌出し」「ぺろっ」等表情的一组副本。
///
/// 模型已经有同名表情时不补。返回补上的名字。对应 Python `add_extras(model, log,
/// prune_dead_alpha0=None, rules=None)`。
pub fn add_extras(
    model: &mut Model,
    log: &mut Logger<'_>,
    prune_dead_alpha0: Option<bool>,
    rules: Option<&RuleSet>,
) -> Vec<String> {
    let def = default_ruleset_ref();
    let rules_ref = rules.unwrap_or(def);
    let names: HashSet<String> = model.morphs.iter().map(|mo| mo.name.clone()).collect();
    let mut added: Vec<String> = Vec::new();
    let has_hl = names.contains("hideHighlight");
    if !has_hl {
        let mut offs: Vec<usize> = Vec::new();
        let mut seen_hl: HashSet<(String, u8, String)> = HashSet::new();
        for (i, mo) in model.morphs.iter().enumerate() {
            if !rules_ref.hl_off_re.is_match(&mo.name) || mo.offsets.is_empty() {
                continue;
            }
            // 同名且效果完全一致的重复关高光表情去重；不同名或不同偏移的仍一并保留
            let sig = (_key(&mo.name), mo.kind, format!("{:?}", mo.offsets));
            if seen_hl.contains(&sig) {
                continue;
            }
            seen_hl.insert(sig);
            offs.push(i);
        }
        if !offs.is_empty() {
            let subs: Vec<String> = offs.iter().map(|&i| model.morphs[i].name.clone()).collect();
            model.morphs.push(Morph {
                name: "hideHighlight".to_string(),
                name_en: "hideHighlight".to_string(),
                panel: 4,
                kind: 0,
                offsets: offs
                    .iter()
                    .map(|&i| MorphOffset::Group {
                        index: i as i32,
                        value: 1.0,
                    })
                    .collect(),
            });
            added.push("hideHighlight".to_string());
            log.log(
                format!("表情：补充 hideHighlight（{}）", subs.join(" + ")),
                None,
            );
        } else {
            let mats = _highlight_materials(model, prune_dead_alpha0, rules);
            let offsets = if mats.is_empty() {
                Vec::new()
            } else {
                _collapse_morph(model, &mats)
            };
            if !offsets.is_empty() {
                let mat_names: Vec<String> = mats
                    .iter()
                    .map(|&mi| model.materials[mi].name.clone())
                    .collect();
                model.morphs.push(Morph {
                    name: "hideHighlight".to_string(),
                    name_en: "hideHighlight".to_string(),
                    panel: 4,
                    kind: 1,
                    offsets: offsets
                        .iter()
                        .map(|&(vi, off)| MorphOffset::Vertex {
                            index: vi as u32,
                            value: off,
                        })
                        .collect(),
                });
                added.push("hideHighlight".to_string());
                log.log(
                    format!(
                        "表情：补充 hideHighlight（隐藏材质 {}）",
                        mat_names.join("、")
                    ),
                    None,
                );
            } else if model.morphs.iter().any(|mo| mo.kind == 1 || mo.kind == 0) {
                log.log(
                    "表情：未找到眼睛高光材质或关闭高光的表情，未补充 hideHighlight",
                    None,
                );
            }
        }
    }
    let has_tongue = names.contains("tongue");
    if !has_tongue {
        let mut low: HashMap<String, usize> = HashMap::new();
        for (i, mo) in model.morphs.iter().enumerate() {
            low.entry(mo.name.trim().to_lowercase()).or_insert(i);
        }
        let src = rules_ref
            .tongue
            .iter()
            .find_map(|n| low.get(&n.to_lowercase()).copied());
        if let Some(src) = src {
            let src_name = model.morphs[src].name.clone();
            model.morphs.push(Morph {
                name: "tongue".to_string(),
                name_en: "tongue".to_string(),
                panel: 4,
                kind: 0,
                offsets: vec![MorphOffset::Group {
                    index: src as i32,
                    value: 1.0,
                }],
            });
            added.push("tongue".to_string());
            log.log(format!("表情：补充 tongue（{}）", src_name), None);
        }
    }
    added
}

// ---------------------------------------------------------------- 展开表情 --

type Uvs = BTreeMap<usize, [f32; 2]>;
type Res = (Deltas, Vec<MaterialOp>, Uvs);

fn empty_res() -> Res {
    (BTreeMap::new(), Vec::new(), BTreeMap::new())
}

fn bone_offsets_of(offsets: &[MorphOffset]) -> Vec<BoneOffset> {
    offsets
        .iter()
        .filter_map(|o| match o {
            MorphOffset::Bone {
                index,
                translation,
                rotation,
            } => Some((
                *index,
                [
                    translation[0] as f64,
                    translation[1] as f64,
                    translation[2] as f64,
                ],
                [
                    rotation[0] as f64,
                    rotation[1] as f64,
                    rotation[2] as f64,
                    rotation[3] as f64,
                ],
            )),
            _ => None,
        })
        .collect()
}

/// 递归展开一个表情（含组表情）：返回 `(顶点偏移, 材质操作, UV 偏移)`。
/// 对应 Python `_flatten_morphs` 里的内部闭包 `resolve(i, seen)`；结果写入 `cache`。
fn resolve_morph(
    i: usize,
    seen: &HashSet<usize>,
    morphs: &[Morph],
    baker: &mut Option<BoneBaker<'_>>,
    pose_skip: &HashSet<usize>,
    cache: &mut HashMap<usize, Res>,
) -> Res {
    if seen.contains(&i) {
        return empty_res();
    }
    if let Some(r) = cache.get(&i) {
        return r.clone();
    }
    let mut seen = seen.clone();
    seen.insert(i);
    let mo = &morphs[i];
    let res: Res = match mo.kind {
        1 => {
            let mut d: Deltas = BTreeMap::new();
            for off in &mo.offsets {
                if let MorphOffset::Vertex { index, value } = off {
                    let s = value[0].abs() + value[1].abs() + value[2].abs();
                    if s > 1e-9 {
                        d.insert(*index as usize, *value);
                    }
                }
            }
            (d, Vec::new(), BTreeMap::new())
        }
        2 => {
            let mut d: Deltas = BTreeMap::new();
            if !pose_skip.contains(&i) {
                if let Some(b) = baker.as_mut() {
                    let offs = bone_offsets_of(&mo.offsets);
                    d = b.deltas(&offs);
                }
            }
            (d, Vec::new(), BTreeMap::new())
        }
        3 => {
            let mut u: Uvs = BTreeMap::new();
            for off in &mo.offsets {
                if let MorphOffset::Uv { index, value } = off {
                    if value[0].abs() + value[1].abs() > 1e-9 {
                        u.insert(*index as usize, [value[0], value[1]]);
                    }
                }
            }
            (BTreeMap::new(), Vec::new(), u)
        }
        8 => {
            let mut ops: Vec<MaterialOp> = Vec::new();
            for off in &mo.offsets {
                if let MorphOffset::Material { index, op, values } = off {
                    ops.push(MaterialOp {
                        mat: *index,
                        op: *op,
                        values: *values,
                        rate: 1.0,
                    });
                }
            }
            (BTreeMap::new(), ops, BTreeMap::new())
        }
        0 => {
            let mut out_d: Deltas = BTreeMap::new();
            let mut mats_v: Vec<MaterialOp> = Vec::new();
            let mut uvs: Uvs = BTreeMap::new();
            for off in &mo.offsets {
                let MorphOffset::Group { index, value } = off else {
                    continue;
                };
                let rate = *value as f64;
                if *index < 0 {
                    continue;
                }
                let sub = *index as usize;
                if sub >= morphs.len() || rate.abs() < 1e-9 {
                    continue;
                }
                let (sd, sm, su) = resolve_morph(sub, &seen, morphs, baker, pose_skip, cache);
                for (vi, d) in sd {
                    let e = out_d.entry(vi).or_insert([0.0f32; 3]);
                    e[0] += d[0] * rate as f32;
                    e[1] += d[1] * rate as f32;
                    e[2] += d[2] * rate as f32;
                }
                for (vi, d) in su {
                    let e = uvs.entry(vi).or_insert([0.0f32; 2]);
                    e[0] += d[0] * rate as f32;
                    e[1] += d[1] * rate as f32;
                }
                for m in sm {
                    let mut m = m;
                    m.rate *= rate;
                    mats_v.push(m);
                }
            }
            (out_d, mats_v, uvs)
        }
        _ => empty_res(),
    };
    cache.insert(i, res.clone());
    res
}

/// 把顶点 / 骨骼 / UV / 材质表情（含グループ展开）整理成 [`FlatMorph`] 列表。
///
/// 对应 Python `_flatten_morphs(morphs, model=None, extra_bone=None, weights=None,
/// human_b=None, alias=None, out_panels=None, log=None)`：
///
/// * 材质表情（kind 8）原样展开为 [`MaterialOp`]（组表情的 `rate` 累乘）；
/// * 骨骼表情（kind 2）给了 `model` 时烘焙成顶点偏移（[`BoneBaker`]）；
///   仅驱动躯干 / 四肢大骨的绑定调姿骨骼表情（如 T-Pose / A-Pose / ElbowBlend）跳过不烘焙；
/// * UV 表情（kind 3）留给 [`build_expressions`] 换成贴图偏移；
/// * `extra_bone`：`[(名字, 骨骼表情 offsets)]`，追加的合成表情（视线），同样烘焙；
/// * `weights`：已经算好的不带付与别名的顶点权重（`mesh::vertex_weights(..., &空的别名表,
///   None)`），给了就不再算；
/// * `out_panels`：给了就按与返回值一一对应的顺序写入源 PMX 面板号（补的视线表情写 4）。
pub fn _flatten_morphs(
    morphs: &[Morph],
    model: Option<&Model>,
    extra_bone: Option<&[(String, Vec<BoneOffset>)]>,
    weights: Option<&crate::skeleton::VertexWeights>,
    human_b: Option<&BTreeMap<String, usize>>,
    alias: Option<&BTreeMap<usize, usize>>,
    mut out_panels: Option<&mut Vec<u8>>,
    mut log: Option<&mut Logger<'_>>,
) -> Vec<FlatMorph> {
    let mut baker: Option<BoneBaker<'_>> = model.map(|m| BoneBaker::new(m, weights));
    let empty_human: BTreeMap<String, usize> = BTreeMap::new();
    let empty_alias: BTreeMap<usize, usize> = BTreeMap::new();
    let human = human_b.unwrap_or(&empty_human);
    let alias_map = alias.unwrap_or(&empty_alias);
    let mut pose_skip: HashSet<usize> = HashSet::new();
    if !human.is_empty() {
        for (i, mo) in morphs.iter().enumerate() {
            if morphbake::is_pose_bone_morph(mo, human, Some(alias_map)) {
                pose_skip.insert(i);
            }
        }
    }
    let mut cache: HashMap<usize, Res> = HashMap::new();
    let mut out: Vec<FlatMorph> = Vec::new();
    for (i, mo) in morphs.iter().enumerate() {
        if !matches!(mo.kind, 0 | 1 | 2 | 3 | 8) {
            continue;
        }
        let (d, m, u) = resolve_morph(
            i,
            &HashSet::new(),
            morphs,
            &mut baker,
            &pose_skip,
            &mut cache,
        );
        if !d.is_empty() || !m.is_empty() || !u.is_empty() {
            out.push(FlatMorph::new(mo.name.clone(), d, m, u));
            if let Some(panels) = out_panels.as_deref_mut() {
                panels.push(mo.panel);
            }
        }
    }
    if let Some(extras) = extra_bone {
        for (name, offsets) in extras {
            let d = match baker.as_mut() {
                Some(b) => b.deltas(offsets),
                None => BTreeMap::new(),
            };
            if !d.is_empty() {
                out.push(FlatMorph::new(name.clone(), d, Vec::new(), BTreeMap::new()));
                if let Some(panels) = out_panels.as_deref_mut() {
                    panels.push(4);
                }
            }
        }
    }
    if let Some(lg) = log.as_deref_mut() {
        if !pose_skip.is_empty() {
            let mut idx: Vec<usize> = pose_skip.iter().copied().collect();
            idx.sort();
            let names: Vec<String> = idx
                .iter()
                .map(|&i| {
                    if morphs[i].name.is_empty() {
                        format!("morph{i}")
                    } else {
                        morphs[i].name.clone()
                    }
                })
                .collect();
            let shown = names.iter().take(6).cloned().collect::<Vec<_>>().join("、");
            let head = if names.len() > 6 {
                format!("{shown}…")
            } else {
                shown
            };
            lg.log(
                format!(
                    "表情：跳过 {} 个调姿骨骼表情（{}），避免污染身体网格",
                    names.len(),
                    head
                ),
                None,
            );
        }
    }
    out
}

/// `name` 已在 `used` 里时加 `_2`、`_3` … 直到不重名。对应 Python `uniq_name`。
pub fn uniq_name(name: &str, used: &HashSet<String>) -> String {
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

// ---------------------------------------------------------------- 汇总报告 --

const REPORT_ORDER: [&str; 13] = [
    "happy",
    "angry",
    "sad",
    "relaxed",
    "surprised",
    "blink",
    "blinkLeft",
    "blinkRight",
    "aa",
    "ih",
    "ou",
    "ee",
    "oh",
];

/// 一行汇总：每个预设用了哪些表情（权重不是 1 的标 ×w），缺哪些。眨眼、「あ」缺了是警告。
/// `sources0`：0.x 组合表情的组名 → 来源表情（「上+びっくり」；0.x 的 surprised 组名是
/// `Surprised`）。对应 Python `report(...)`。
pub fn report(
    expr_preset: &Map<String, Value>,
    blend_groups: &[Value],
    is1: bool,
    log: &mut Logger<'_>,
    sources0: Option<&HashMap<String, String>>,
) {
    let mut got: Vec<String> = Vec::new();
    let mut miss: Vec<&str> = Vec::new();
    for &p in &REPORT_ORDER {
        let src: Option<String>;
        let ws: Vec<f64>;
        if is1 {
            let obj = expr_preset.get(p);
            src = obj.map(|o| {
                o.get("extras")
                    .and_then(|e| e.get("source"))
                    .and_then(|s| s.as_str())
                    .unwrap_or(p)
                    .to_string()
            });
            ws = obj
                .and_then(|o| o.get("morphTargetBinds"))
                .and_then(|a| a.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|b| b.get("weight").and_then(|w| w.as_f64()))
                        .collect()
                })
                .unwrap_or_default();
        } else {
            let p0: Option<String> = if p == "surprised" {
                None
            } else {
                Some(to_0x(p).unwrap_or(p).to_string())
            };
            let gr = blend_groups.iter().find(|g| {
                let pn = g.get("presetName").and_then(|v| v.as_str());
                match &p0 {
                    Some(p0s) => pn == Some(p0s.as_str()),
                    None => g.get("name").and_then(|v| v.as_str()) == Some("Surprised"),
                }
            });
            src = gr.and_then(|g| {
                let gname = g.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let from_src = sources0
                    .and_then(|s| s.get(gname))
                    .filter(|s| !s.is_empty())
                    .cloned();
                Some(from_src.unwrap_or_else(|| gname.to_string()))
            });
            ws = gr
                .and_then(|g| g.get("binds"))
                .and_then(|v| v.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|b| b.get("weight").and_then(|w| w.as_f64()).map(|w| w / 100.0))
                        .collect()
                })
                .unwrap_or_default();
        }
        let Some(orig_src) = src else {
            miss.push(p);
            continue;
        };
        let mut src = orig_src;
        let names: Vec<String> = if ws.len() > 1 {
            let parts: Vec<&str> = src.split('+').collect();
            if parts.len() == ws.len() {
                parts.into_iter().map(|s| s.to_string()).collect()
            } else {
                vec![src.clone()]
            }
        } else {
            vec![src.clone()]
        };
        if names.len() == ws.len() {
            src = names
                .iter()
                .zip(ws.iter())
                .map(|(n, w)| {
                    if (w - 1.0).abs() < 1e-6 {
                        n.clone()
                    } else {
                        let r = materials::round_digits(*w, 3);
                        format!("{}×{}", n, format_g(r))
                    }
                })
                .collect::<Vec<_>>()
                .join(" + ");
        }
        got.push(format!("{p} ← {src}"));
    }
    let tail = if miss.is_empty() {
        String::new()
    } else {
        format!(" · 未找到：{}", miss.join("、"))
    };
    let body = if got.is_empty() {
        "无".to_string()
    } else {
        got.join("；")
    };
    let warn = miss.iter().any(|m| *m == "blink" || *m == "aa");
    log.log(
        format!("表情预设：{body}{tail}"),
        if warn { Some("warn") } else { None },
    );
}

/// 近似 Python `%g`（权重值一般只保留三位小数，普通十进制输出即可）。
fn format_g(v: f64) -> String {
    if v == 0.0 {
        return "0".to_string();
    }
    format!("{}", v)
}

// ------------------------------------------------------------- 构建表达式 --

static EMPTY_HIDDEN: LazyLock<HashSet<String>> = LazyLock::new(HashSet::new);

/// [`build_expressions`] 的可选参数（对应 Python 的关键字参数 `combo`、`hidden`、
/// `flat_panels`、`rules`）。
#[derive(Clone, Copy)]
pub struct BuildExpressionsOptions<'a> {
    /// 情绪预设组合眉 / 眼 / 嘴（规则 `combos`）；原来单个对应的表情回到自定义表情。
    /// 默认 `true`。
    pub combo: bool,
    /// 只做 morph target、不做表情的名字（视线表情的深度场，见 `morphbake::split_gaze`）。
    pub hidden: &'a HashSet<String>,
    /// 与 `flat` 一一对应的源 PMX 面板号列表（缺省时按表情名查 `model.morphs`）。
    pub flat_panels: Option<&'a [u8]>,
    /// 规则集；`None` 用内置默认规则。
    pub rules: Option<&'a RuleSet>,
}

impl Default for BuildExpressionsOptions<'_> {
    fn default() -> Self {
        BuildExpressionsOptions {
            combo: true,
            hidden: &EMPTY_HIDDEN,
            flat_panels: None,
            rules: None,
        }
    }
}

fn have_preset(
    p: &str,
    is1: bool,
    expr_preset: &Map<String, Value>,
    blend_groups: &[Value],
) -> bool {
    if is1 {
        expr_preset.contains_key(p)
    } else {
        let q = to_0x(p).unwrap_or(p);
        blend_groups
            .iter()
            .any(|g| g.get("presetName").and_then(|v| v.as_str()) == Some(q))
    }
}

/// 名字对应不上单个预设时的多绑定补充（ARKit 的眨眼 / 口型回退）。对应 Python
/// `build_expressions` 里的内部函数 `add_multi(p, binds, label)`。
fn add_multi(
    p: &str,
    binds: &[(String, f64)],
    label: &str,
    is1: bool,
    slot_of: &HashMap<String, usize>,
    expr_preset: &mut Map<String, Value>,
    blend_groups: &mut Vec<Value>,
) {
    if is1 {
        let targets: Vec<Value> = binds
            .iter()
            .map(|(n, w)| {
                json!({
                    "node": 0,
                    "index": slot_of.get(n).copied().unwrap_or(0),
                    "weight": w,
                })
            })
            .collect();
        expr_preset.insert(
            p.to_string(),
            json!({
                "morphTargetBinds": targets,
                "isBinary": false,
                "extras": {"source": label},
            }),
        );
    } else {
        let used: HashSet<String> = blend_groups
            .iter()
            .filter_map(|g| g.get("name").and_then(|v| v.as_str()).map(str::to_string))
            .collect();
        let name = uniq_name(label, &used);
        let targets: Vec<Value> = binds
            .iter()
            .map(|(n, w)| {
                json!({
                    "mesh": 0,
                    "index": slot_of.get(n).copied().unwrap_or(0),
                    "weight": materials::round_digits(w * 100.0, 2),
                })
            })
            .collect();
        blend_groups.push(json!({
            "name": name,
            "presetName": to_0x(p).unwrap_or(p),
            "binds": targets,
            "materialValues": [],
            "isBinary": false,
        }));
    }
}

/// 名字对应不上预设时用的退路（1.0 名）：ARKit 的眨眼、口型（粗略：张嘴 / 嘟嘴 / 噘圆 / 咧嘴）。
/// ARKit 的笑眼用 eyeBlink 半闭（eyeSquint 只抬下眼睑，很多模型几乎看不出来）。
/// 第一项必须有，后面的有就加上。对应 Python `FALLBACK`。
fn fallback_table() -> Vec<(&'static str, Vec<(Vec<&'static str>, f64)>)> {
    vec![
        ("blink", vec![(vec!["eyeBlinkLeft", "eyeBlinkRight"], 1.0)]),
        ("aa", vec![(vec!["jawOpen"], 1.0)]),
        ("ou", vec![(vec!["mouthPucker"], 1.0)]),
        (
            "oh",
            vec![(vec!["mouthFunnel"], 1.0), (vec!["jawOpen"], 0.3)],
        ),
        (
            "ee",
            vec![
                (vec!["mouthStretchLeft", "mouthStretchRight"], 0.4),
                (vec!["mouthSmileLeft", "mouthSmileRight"], 0.4),
                (vec!["jawOpen"], 0.25),
            ],
        ),
        (
            "ih",
            vec![
                (vec!["mouthStretchLeft", "mouthStretchRight"], 0.3),
                (vec!["mouthSmileLeft", "mouthSmileRight"], 0.3),
                (vec!["jawOpen"], 0.12),
            ],
        ),
    ]
}

/// 表情 → 各 primitive 的 morph target + VRM 表情。
///
/// 对应 Python `build_expressions(flat, prims, mats, mat_gidx, gb, xf, vmat, is1,
/// sparse_morphs, log, combo=True, hidden=(), flat_panels=None, rules=None)`。Rust 版的
/// 参数与调用约定：
///
/// * `flat`：[`_flatten_morphs`] 的结果（`split_gaze` 之后）；
/// * `prims`：[`crate::mesh::build_primitives`] 的结果，往 `prims[i].tmap` 里写
///   morph target accessor（键是全局 target 序号）；
/// * `mats`：[`MaterialBuilder`]；`model`、`materials` 和 `lit_shade` 从它读，
///   accessor 通过 `mats.gb`（同一个 [`vrmify_formats::vrmio::GlbBuilder`]）追加，
///   所以**不再单独接收 `gb`**；
/// * `mat_gidx`：PMX 材质号 → glTF 材质号（`mesh::build_primitives` 的第二个返回值）；
/// * `xf`：PMX 坐标 → glTF 坐标的变换闭包，签名 `Fn([f64; 3]) -> [f64; 3]`
///   （与 `mesh::build_primitives` 的 `xf` 同一约定）；
/// * `vmat`：T-pose 后每个顶点的混合旋转（`apply_tpose` 返回的
///   `Option<Vec<Option<[f64; 9]>>>`，这里传 `vmat.as_deref()`）；
/// * `is1` / `sparse_morphs`：1.0 还是 0.x / 稀疏还是密集 morph target；
/// * `log`：日志；
/// * `options`：[`BuildExpressionsOptions`]（`combo`、`hidden`、`flat_panels`、`rules`）。
///
/// 返回 JSON 对象：`target_names`、`preset` / `custom`（1.0）、`blend_groups`（0.x）。
/// 绑定里的 `index` 先是全局 morph target 序号、`node` / `mesh` 先写 0，分好网格后由
/// [`crate::mesh::remap_binds`] 改成各网格里的序号和网格节点。
///
/// 调用示例（pmx2vrm 的上层）：
///
/// ```ignore
/// let hidden: HashSet<String> = gaze_split.values().map(|v| v.1.clone()).collect();
/// let opts = expressions::BuildExpressionsOptions {
///     combo: combo_expr,
///     hidden: &hidden,
///     flat_panels: Some(&flat_panels),
///     rules: rs,
/// };
/// let expr = expressions::build_expressions(
///     &flat, &mut prims, &mut mats, &mat_gidx, xf,
///     vmat.as_deref(), is1, sparse_morphs, _log, opts,
/// );
/// ```
pub fn build_expressions<F: Fn([f64; 3]) -> [f64; 3]>(
    flat: &[FlatMorph],
    prims: &mut [Prim],
    mats: &mut MaterialBuilder<'_>,
    mat_gidx: &BTreeMap<usize, i32>,
    xf: F,
    vmat: Option<&[Option<[f64; 9]>]>,
    is1: bool,
    sparse_morphs: bool,
    log: &mut Logger<'_>,
    options: BuildExpressionsOptions<'_>,
) -> Value {
    let hidden = options.hidden;
    let flat_panels = options.flat_panels;
    let default_rules = default_ruleset_ref();
    let rules = options.rules.unwrap_or(default_rules);
    let tkey = table_key(is1, Some(rules));
    let ckey = cn_key(Some(rules));
    let model: &Model = mats.model;
    let materials = &model.materials;
    let mut target_names: Vec<String> = Vec::new();
    let mut target_set: HashSet<String> = HashSet::new();
    let mut expr_preset: Map<String, Value> = Map::new();
    let mut expr_custom: Map<String, Value> = Map::new();
    let mut blend_groups: Vec<Value> = Vec::new();
    let mut sources0: HashMap<String, String> = HashMap::new();
    let mut n_mat_expr = 0usize;
    let mut n_uv_expr = 0usize;
    let mut n_uv_bad = 0usize;
    let wink_by_idx = _wink_presets_by_index(flat, &model.vertices, is1);
    // 日文名 / 中文名占用的预设，英文名不抢
    let keys: HashSet<String> = flat.iter().map(|f| _key(&f.name)).collect();
    let mut jp_presets: HashSet<String> = HashSet::new();
    for fm in flat {
        if let Some(p) = _table_preset(&fm.name, is1, &keys, Some(&tkey), Some(&ckey), Some(rules))
        {
            jp_presets.insert(p);
        }
    }
    jp_presets.extend(wink_by_idx.values().cloned());
    let mut used_0x: HashSet<String> = HashSet::new();
    let mut mat_verts: Option<Vec<BTreeSet<usize>>> = None;
    // 预先给每条带顶点偏移的表情分配与 target_names 一致的唯一键，同名表情各自保留独立偏移与面板号，
    // 供组合预设择优（面板匹配 > 非空 > 位移幅值更大）；单表情预设同样优先同名里偏移幅值最大的条目
    let mut fallback_panel: HashMap<String, Option<u8>> = HashMap::new();
    for mo in &model.morphs {
        fallback_panel.insert(mo.name.clone(), Some(mo.panel));
    }
    let mut slot_of: HashMap<String, usize> = HashMap::new();
    let mut delta_of: BTreeMap<String, Deltas> = BTreeMap::new();
    let mut panel_of: HashMap<String, Option<u8>> = HashMap::new();
    let mut raw_of: HashMap<String, String> = HashMap::new();
    let mut entry_tkey: HashMap<usize, String> = HashMap::new();
    let mut best_by_name: HashMap<String, (f64, i64, usize)> = HashMap::new();
    let mut seen_tkey: HashSet<String> = HashSet::new();
    let mut lookup_names: Vec<String> = Vec::new();
    for (i, fm) in flat.iter().enumerate() {
        let mname = fm.name.as_str();
        let e = _delta_energy(&fm.deltas);
        let better = match best_by_name.get(mname) {
            None => true,
            Some(&(be, bi, _)) => match e.partial_cmp(&be) {
                Some(Ordering::Greater) => true,
                Some(Ordering::Equal) => -(i as i64) > bi,
                _ => false,
            },
        };
        if better {
            best_by_name.insert(mname.to_string(), (e, -(i as i64), i));
        }
        if !fm.deltas.is_empty() || hidden.contains(mname) {
            let tk = uniq_name(mname, &seen_tkey);
            seen_tkey.insert(tk.clone());
            entry_tkey.insert(i, tk.clone());
            if !fm.deltas.is_empty() {
                delta_of.insert(tk.clone(), fm.deltas.clone());
                lookup_names.push(tk.clone());
                let p = match flat_panels {
                    Some(fp) if i < fp.len() => Some(fp[i]),
                    _ => fallback_panel.get(mname).copied().flatten(),
                };
                panel_of.insert(tk.clone(), p);
                raw_of.insert(tk, mname.to_string());
            }
        }
    }
    let lookup = Lookup::with_key_fn(lookup_names, |n: &str| {
        _key(raw_of.get(n).map(|s| s.as_str()).unwrap_or(n))
    })
    .with_deltas(&delta_of)
    .with_panel(&panel_of);
    let recipes: BTreeMap<String, Vec<(String, f64, u8)>> = if options.combo {
        combo_recipes(&delta_of, &panel_of, Some(&lookup), Some(rules))
    } else {
        BTreeMap::new()
    };

    // 顶点 → primitive 倒排表：大多数顶点仅属于 1 个 primitive，定长数组直查；极少数跨材质共享顶点落入 v_extra
    let mut nv = model.vertices.len();
    for pr in prims.iter() {
        if let Some(&mx) = pr.local.keys().max() {
            let mx_vi = mx + 1;
            if mx_vi > nv {
                nv = mx_vi;
            }
        }
    }
    let mut v_prim: Vec<i32> = vec![-1; nv];
    let mut v_loc: Vec<usize> = vec![0; nv];
    let mut v_extra: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
    for (pi, pr) in prims.iter().enumerate() {
        for (&vi, &j) in &pr.local {
            if vi >= nv {
                continue;
            }
            if v_prim[vi] == -1 {
                v_prim[vi] = pi as i32;
                v_loc[vi] = j;
            } else {
                v_extra.entry(vi).or_default().push((pi, j));
            }
        }
    }
    let has_extra = !v_extra.is_empty();
    // 若 xf 是纯对角线性变换（主链路恒成立），提取三轴系数直接内联乘法，省去几十万次闭包调用
    let e0 = xf([0.0, 0.0, 0.0]);
    let ex = xf([1.0, 0.0, 0.0]);
    let ey = xf([0.0, 1.0, 0.0]);
    let ez = xf([0.0, 0.0, 1.0]);
    let diag_xf = e0 == [0.0, 0.0, 0.0]
        && ex[1] == 0.0
        && ex[2] == 0.0
        && ey[0] == 0.0
        && ey[2] == 0.0
        && ez[0] == 0.0
        && ez[1] == 0.0;
    let (sx, sy, sz) = (ex[0], ey[1], ez[2]);

    for (i, fm) in flat.iter().enumerate() {
        let mname = fm.name.as_str();
        let deltas = &fm.deltas;
        let ops = &fm.ops;
        let uvs = &fm.uvs;
        let mut slot: Option<usize> = None;
        if !deltas.is_empty() || hidden.contains(mname) {
            // ---- 一个 morph target → 序号（Python 的 add_target）----
            let slot_no = target_names.len();
            if !deltas.is_empty() {
                let mut hits: BTreeMap<usize, Vec<(usize, [f64; 3])>> = BTreeMap::new();
                for (&vi, d) in deltas.iter() {
                    if vi >= nv {
                        continue;
                    }
                    let pi = v_prim[vi];
                    if pi == -1 {
                        continue;
                    }
                    let mut dv = [d[0] as f64, d[1] as f64, d[2] as f64];
                    if let Some(vm) = vmat {
                        if vi < vm.len() {
                            if let Some(m) = &vm[vi] {
                                let (x, y, z) = (dv[0], dv[1], dv[2]);
                                dv = [
                                    m[0] * x + m[1] * y + m[2] * z,
                                    m[3] * x + m[4] * y + m[5] * z,
                                    m[6] * x + m[7] * y + m[8] * z,
                                ];
                            }
                        }
                    }
                    // 偏移量也要乘缩放（xf 是纯线性变换，正好适用于偏移）。
                    let td = if diag_xf {
                        [dv[0] * sx, dv[1] * sy, dv[2] * sz]
                    } else {
                        xf(dv)
                    };
                    hits.entry(pi as usize).or_default().push((v_loc[vi], td));
                    if has_extra {
                        if let Some(extras) = v_extra.get(&vi) {
                            for &(pi2, j2) in extras {
                                hits.entry(pi2).or_default().push((j2, td));
                            }
                        }
                    }
                }
                // 按 primitive 序号升序写 accessor（BTreeMap 的遍历顺序）
                for (pi, mut items) in hits {
                    let pr = &mut prims[pi];
                    if sparse_morphs {
                        // 稀疏存储：一个表情通常只动几百个顶点
                        items.sort_by_key(|x| x.0);
                        let mut idxs: Vec<u32> = Vec::with_capacity(items.len());
                        let mut vals: Vec<f32> = Vec::with_capacity(items.len() * 3);
                        for (j, td) in items {
                            idxs.push(j as u32);
                            vals.push(td[0] as f32);
                            vals.push(td[1] as f32);
                            vals.push(td[2] as f32);
                        }
                        let acc = mats.gb.add_sparse_accessor(pr.vcount, &idxs, &vals, "VEC3");
                        pr.tmap.insert(slot_no, acc);
                    } else {
                        let mut arr: Vec<f32> = vec![0.0; pr.vcount * 3];
                        for (j, td) in items {
                            arr[j * 3] = td[0] as f32;
                            arr[j * 3 + 1] = td[1] as f32;
                            arr[j * 3 + 2] = td[2] as f32;
                        }
                        let acc = mats.gb.add_accessor(
                            &arr,
                            vrmify_formats::vrmio::FLOAT,
                            "VEC3",
                            Some(34962u32),
                            true,
                            None,
                        );
                        pr.tmap.insert(slot_no, acc);
                    }
                }
            }
            // Unity 的 BlendShape 名在一个网格内必须唯一，重名时 UniVRM 导入直接抛错
            let tname = uniq_name(mname, &target_set);
            target_set.insert(tname.clone());
            target_names.push(tname);
            slot = Some(slot_no);
            if let Some(tk) = entry_tkey.get(&i) {
                slot_of.insert(tk.clone(), slot_no);
            }
        }
        if hidden.contains(mname) {
            continue;
        }

        // 材质表情 → 目标颜色（权重 1 时的漫反射 RGBA）
        let mut colors: Vec<(usize, [f64; 4], [f64; 3], bool)> = Vec::new();
        for (mi_, mat) in materials.iter().enumerate() {
            if !mat_gidx.contains_key(&mi_) {
                continue;
            }
            let Some((dif, amb)) = materials::morph_material(mat, ops, mi_ as i32) else {
                continue;
            };
            let base = materials::mmd_color(mat.diffuse, mat.ambient);
            let c = materials::mmd_color(
                [dif[0] as f32, dif[1] as f32, dif[2] as f32, dif[3] as f32],
                [amb[0] as f32, amb[1] as f32, amb[2] as f32],
            );
            if (0..4)
                .map(|k| (c[k] - base[k]).abs())
                .fold(0.0f64, f64::max)
                < 1e-6
            {
                continue;
            }
            let (lit_c, shade_c, _, _) = mats.lit_shade(mat, c);
            let rgb = (0..3)
                .map(|k| (c[k] - base[k]).abs())
                .fold(0.0f64, f64::max)
                > 1e-6;
            colors.push((mi_, lit_c, shade_c, rgb));
        }
        // UV 表情 → 贴图缩放 + 偏移（只用于出现在网格里的材质）
        let mut tex: Vec<(usize, [f64; 2], [f64; 2])> = Vec::new();
        if !uvs.is_empty() {
            if mat_verts.is_none() {
                mat_verts = Some(morphbake::material_vertices(model));
            }
            let (binds, bad) = morphbake::uv_binds(model, uvs, mat_verts.as_deref(), 2e-3);
            for b in binds {
                if mat_gidx.contains_key(&b.mat) {
                    tex.push((b.mat, b.scale, b.offset));
                }
            }
            n_uv_bad += bad;
            if !tex.is_empty() {
                n_uv_expr += 1;
            }
        }
        if slot.is_none() && colors.is_empty() && tex.is_empty() {
            continue;
        }
        if !colors.is_empty() {
            n_mat_expr += 1;
        }

        let mut preset: Option<String> = wink_by_idx.get(&i).cloned();
        if preset.is_none() && best_by_name.get(mname).map(|x| x.2) == Some(i) {
            preset = _table_preset(mname, is1, &keys, Some(&tkey), Some(&ckey), Some(rules));
            if preset.is_none() && !WINK_RE.is_match(mname) {
                preset = _preset_en(mname, is1);
                if let Some(p) = &preset {
                    if jp_presets.contains(p) {
                        preset = None;
                    }
                }
            }
        }
        if is1 {
            let mut obj = Map::new();
            if let Some(slot) = slot {
                obj.insert(
                    "morphTargetBinds".into(),
                    json!([{"node": 0, "index": slot, "weight": 1.0}]),
                );
            }
            let mut mcb: Vec<Value> = Vec::new();
            for (mi_, c, sc, rgb) in &colors {
                let gi = mat_gidx[mi_] as u64;
                mcb.push(json!({
                    "material": gi,
                    "type": "color",
                    "targetValue": materials::lin_rgb(&c[..]),
                }));
                if *rgb {
                    let mut v = materials::lin_rgb(&sc[..]);
                    v.push(1.0);
                    mcb.push(json!({
                        "material": gi,
                        "type": "shadeColor",
                        "targetValue": v,
                    }));
                }
            }
            if !mcb.is_empty() {
                obj.insert("materialColorBinds".into(), Value::Array(mcb));
            }
            if !tex.is_empty() {
                let ttb: Vec<Value> = tex
                    .iter()
                    .map(|(mi_, sc, off)| {
                        json!({
                            "material": mat_gidx[mi_] as u64,
                            "scale": [sc[0], sc[1]],
                            "offset": [off[0], off[1]],
                        })
                    })
                    .collect();
                obj.insert("textureTransformBinds".into(), Value::Array(ttb));
            }
            obj.insert("isBinary".into(), json!(false));
            let put_custom = |obj: Map<String, Value>, expr_custom: &mut Map<String, Value>| {
                let mut used: HashSet<String> = expr_custom.keys().cloned().collect();
                used.extend(PRESETS_1.iter().map(|s| s.to_string()));
                let nm = uniq_name(mname, &used);
                expr_custom.insert(nm, Value::Object(obj));
            };
            match preset {
                Some(p) if !expr_preset.contains_key(&p) => {
                    obj.insert("extras".into(), json!({"source": mname}));
                    expr_preset.insert(p, Value::Object(obj));
                }
                _ => put_custom(obj, &mut expr_custom),
            }
        } else {
            // 同一个预设只给第一个（「あ」「あ２」都是 a 时，第二个当自定义）
            if let Some(p) = preset.as_ref() {
                if used_0x.contains(p) {
                    preset = None;
                }
            }
            if let Some(p) = preset.as_ref() {
                used_0x.insert(p.clone());
            }
            let mut bg = Map::new();
            bg.insert("name".into(), json!(mname));
            bg.insert(
                "presetName".into(),
                json!(preset.as_deref().unwrap_or("unknown")),
            );
            bg.insert(
                "binds".into(),
                match slot {
                    Some(slot) => json!([{"mesh": 0, "index": slot, "weight": 100}]),
                    None => json!([]),
                },
            );
            let mut mv: Vec<Value> = Vec::new();
            for (mi_, c, sc, rgb) in &colors {
                let gi = mat_gidx[mi_] as usize;
                let gname = mats
                    .materials
                    .get(gi)
                    .and_then(|m| m.get("name"))
                    .cloned()
                    .unwrap_or(Value::Null);
                mv.push(json!({
                    "materialName": gname,
                    "propertyName": "_Color",
                    "targetValue": c,
                }));
                if *rgb {
                    mv.push(json!({
                        "materialName": gname,
                        "propertyName": "_ShadeColor",
                        "targetValue": [sc[0], sc[1], sc[2], 1.0],
                    }));
                }
            }
            for (mi_, s_, o_) in &tex {
                let gi = mat_gidx[mi_] as usize;
                let gname = mats
                    .materials
                    .get(gi)
                    .and_then(|m| m.get("name"))
                    .cloned()
                    .unwrap_or(Value::Null);
                // Unity 的 UV 原点在左下：v' = sv·v + ov 换成 ST 是 (sv, 1 - sv - ov)
                mv.push(json!({
                    "materialName": gname,
                    "propertyName": "_MainTex_ST",
                    "targetValue": [s_[0], s_[1], o_[0], 1.0 - s_[1] - o_[1]],
                }));
            }
            bg.insert("materialValues".into(), Value::Array(mv));
            bg.insert("isBinary".into(), json!(false));
            blend_groups.push(Value::Object(bg));
        }
    }
    if !target_names.is_empty() {
        log.log(
            format!(
                "表情：导出 {} 个 morph target（{}存储）",
                target_names.len(),
                if sparse_morphs { "稀疏" } else { "密集" }
            ),
            None,
        );
    }
    if n_mat_expr != 0 {
        log.log(
            format!("表情：{} 个包含材质变化（转为材质颜色绑定）", n_mat_expr),
            None,
        );
    }
    if n_uv_expr != 0 {
        log.log(format!("表情：{} 个 UV 表情转为贴图偏移", n_uv_expr), None);
    }
    if n_uv_bad != 0 {
        log.log(
            format!(
                "表情：{} 处 UV 表情不是整个材质统一平移 / 缩放，VRM 无法表示，已跳过",
                n_uv_bad
            ),
            Some("warn"),
        );
    }

    for (p, parts) in &recipes {
        let label = parts
            .iter()
            .map(|(n, _, _)| n.as_str())
            .collect::<Vec<_>>()
            .join("+");
        let binds: Vec<(String, f64)> = parts.iter().map(|(n, w, _)| (n.clone(), *w)).collect();
        if is1 {
            let old = expr_preset.remove(p);
            if let Some(mut old) = old {
                // 原来单个对应的表情回到自定义表情，界面里还能选
                let src = old
                    .as_object_mut()
                    .and_then(|o| o.remove("extras"))
                    .and_then(|e| e.get("source").and_then(|s| s.as_str()).map(str::to_string))
                    .unwrap_or_else(|| p.clone());
                let mut used: HashSet<String> = expr_custom.keys().cloned().collect();
                used.extend(PRESETS_1.iter().map(|s| s.to_string()));
                let nm = uniq_name(&src, &used);
                expr_custom.insert(nm, old);
            }
            let targets: Vec<Value> = binds
                .iter()
                .map(|(n, w)| {
                    json!({
                        "node": 0,
                        "index": slot_of.get(n).copied().unwrap_or(0),
                        "weight": w,
                    })
                })
                .collect();
            let mut obj = Map::new();
            obj.insert("morphTargetBinds".into(), Value::Array(targets));
            obj.insert("isBinary".into(), json!(false));
            obj.insert("extras".into(), json!({"source": label}));
            // 笑眼（已经闭着）时再眨眼会闭两遍（眼皮穿到脸颊里）。blend：情绪表情越强，眨眼越弱
            if BLINK_BLEND.contains(&p.as_str()) && parts.iter().any(|(_, _, pn)| *pn == 2) {
                obj.insert("overrideBlink".into(), json!("blend"));
            }
            expr_preset.insert(p.clone(), Value::Object(obj));
        } else {
            let p0: Option<&str> = match p.as_str() {
                "happy" => Some("joy"),
                "angry" => Some("angry"),
                "sad" => Some("sorrow"),
                "relaxed" => Some("fun"),
                _ => None,
            };
            if let Some(p0s) = p0 {
                for gr in blend_groups.iter_mut() {
                    if gr.get("presetName").and_then(|v| v.as_str()) == Some(p0s) {
                        if let Some(o) = gr.as_object_mut() {
                            o.insert("presetName".into(), json!("unknown"));
                        }
                    }
                }
            }
            let used: HashSet<String> = blend_groups
                .iter()
                .filter_map(|g| g.get("name").and_then(|v| v.as_str()).map(str::to_string))
                .collect();
            let base = if p0.is_some() {
                label.clone()
            } else {
                capitalize(p)
            };
            let name = uniq_name(&base, &used);
            sources0.insert(name.clone(), label.clone());
            let targets: Vec<Value> = binds
                .iter()
                .map(|(n, w)| {
                    json!({
                        "mesh": 0,
                        "index": slot_of.get(n).copied().unwrap_or(0),
                        "weight": materials::round_digits(w * 100.0, 2),
                    })
                })
                .collect();
            blend_groups.push(json!({
                "name": name,
                "presetName": p0.unwrap_or("unknown"),
                "binds": targets,
                "materialValues": [],
                "isBinary": false,
            }));
        }
    }

    // ---- 名字对应不上的预设：ARKit 的眨眼 / 口型（FALLBACK），眨眼再退一步用左右单眼合起来
    for (p, items) in fallback_table() {
        let first = lookup.all(items[0].0.as_slice(), None);
        if have_preset(p, is1, &expr_preset, &blend_groups) || first.is_none() {
            continue;
        }
        let mut binds: Vec<(String, f64)> = first
            .unwrap_or_default()
            .into_iter()
            .map(|n| (n, items[0].1))
            .collect();
        for (names, w) in &items[1..] {
            if let Some(got) = lookup.all(names.as_slice(), None) {
                binds.extend(got.into_iter().map(|n| (n, *w)));
            }
        }
        let label = binds
            .iter()
            .map(|(n, _)| n.as_str())
            .collect::<Vec<_>>()
            .join("+");
        add_multi(
            p,
            &binds,
            &label,
            is1,
            &slot_of,
            &mut expr_preset,
            &mut blend_groups,
        );
    }
    let by_side: HashMap<&str, usize> = wink_by_idx.iter().map(|(i, p)| (p.as_str(), *i)).collect();
    let lr_i: [Option<usize>; 2] = [
        by_side
            .get(if is1 { "blinkLeft" } else { "blink_l" })
            .copied(),
        by_side
            .get(if is1 { "blinkRight" } else { "blink_r" })
            .copied(),
    ];
    let lr_tk: [Option<String>; 2] = [
        lr_i[0].and_then(|idx| entry_tkey.get(&idx).cloned()),
        lr_i[1].and_then(|idx| entry_tkey.get(&idx).cloned()),
    ];
    if !have_preset("blink", is1, &expr_preset, &blend_groups) {
        if let (Some(tk0), Some(tk1)) = (&lr_tk[0], &lr_tk[1]) {
            if slot_of.contains_key(tk0) && slot_of.contains_key(tk1) {
                let label = format!(
                    "{}+{}",
                    raw_of.get(tk0).map(|s| s.as_str()).unwrap_or(tk0),
                    raw_of.get(tk1).map(|s| s.as_str()).unwrap_or(tk1)
                );
                let binds = vec![(tk0.clone(), 1.0), (tk1.clone(), 1.0)];
                add_multi(
                    "blink",
                    &binds,
                    &label,
                    is1,
                    &slot_of,
                    &mut expr_preset,
                    &mut blend_groups,
                );
            }
        }
    }
    report(&expr_preset, &blend_groups, is1, log, Some(&sources0));
    json!({
        "target_names": target_names,
        "preset": expr_preset,
        "custom": expr_custom,
        "blend_groups": blend_groups,
    })
}
