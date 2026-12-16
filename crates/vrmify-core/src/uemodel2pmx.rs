//! `uemodel2pmx` —— UEFormat（`.uemodel`）→ MMD 的 PMX 2.0，移植自
//! `convert/uemodel2pmx.py`。
//!
//! UEFormat 是 FortnitePorting / FModel / CUE4Parse 生态的公开交换格式
//! （规范见 <https://github.com/h4lfheart/UEFormat>），`.uemodel` 就是它的模型容器。
//!
//! ## 坐标
//!
//! 实测样本里 UE 数据是 `+X = 模型左侧、+Y = 前方、+Z = 上方、单位 cm`；
//! PMX 是 `+X = 左侧、+Y = 上方、脸朝 -Z`。两者同为左手系，只需要绕 Z 换轴：
//!
//! ```text
//! (x, y, z)_ue → (x, z, -y)_pmx     行列式 = +1，不改手性
//! ```
//!
//! 所以**不做镜面反射**。绕序方面，UE/D3D 的正面缠绕与 MMD 相反，实测几何法线
//! 与顶点法线多数反向，因此默认用 `pmxio::detect_winding` 在变换后的数据上自动
//! 投票决定是否反转三角形绕序（与 `pmx2vrm` 同一套口径）。
//!
//! ## 其他语义
//!
//! * WEIGHTS 是**稀疏表**（骨索引 + 顶点索引 + 权重的三元组，一个顶点最多见过 8 条），
//!   转 PMX 时按权重取前 4 条归一化后写成 BDEF1/2/4。
//! * 贴图不在 `.uemodel` 里：导出目录里通常同时有 `MI_<材质名>.json`（材质实例，
//!   里面 `Textures.MainTex` 指向基础色贴图）和导出好的 `T_*.png`，照它关联。
//! * 表情（MORPHTARGETS）是**顶点位移**，只换轴 + 缩放后直接转成 PMX 顶点表情。
//! * 缩放以 f64 中间计算，最终写入强类型 [`Model`]（字段为 f32），与 Python 版
//!   写 PMX 时的单精度落盘一致。
//!
//! ## 与 Python 版的差异
//!
//! * Python 的 dict 返回值改成强类型 [`Model`]、[`BuildMeta`]、[`BuildStats`]；
//!   入口参数从一串关键字参数改成 [`BuildOptions`]。
//! * Python 版的 `fbx_path` 可选 FBX 导出没有移植（Rust 侧尚无 `fbxout`）。
//! * 贴图索引 / 不透明贴图集合用 `BTreeMap` / `BTreeSet`，语义与 Python dict / set 相同。

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::logging::Logger;
use vrmify_formats::imgio;
use vrmify_formats::model::{
    Bone as PmxBone, Frame, Material as PmxMaterial, Model, Morph as PmxMorph, MorphOffset, Tail,
    Vertex,
};
use vrmify_formats::pmxio;
use vrmify_formats::uemodelio::{self, Material as UeMaterial, UEModel, LOD};

/// uemodel → PMX 转换错误。
#[derive(Debug, thiserror::Error)]
pub enum Uemodel2PmxError {
    /// 输入模型或参数不符合预期。
    #[error("{0}")]
    Format(String),
    /// 读取 `.uemodel` 失败。
    #[error(transparent)]
    Uemodel(#[from] uemodelio::UemodelError),
    /// 写 PMX 失败。
    #[error(transparent)]
    Pmx(#[from] pmxio::PmxError),
    /// 文件系统读写失败。
    #[error("读取失败：{0}")]
    Io(#[from] std::io::Error),
}

/// 缩放模式。
#[derive(Clone, Debug, PartialEq)]
pub enum ScaleMode {
    /// 固定的 UE cm → MMD 比例（`1 / 8`）；Python 的 `"fixed"` / `"auto"` / 空串 / None。
    Fixed,
    /// 每个文件归一到 20 MMD 单位高。
    Mmd,
    /// 显式倍率。
    Factor(f64),
}

impl Default for ScaleMode {
    fn default() -> Self {
        ScaleMode::Fixed
    }
}

impl ScaleMode {
    /// 解析 Python CLI 的 `--scale` 字符串：`fixed` / `auto` / 空串 / `mmd` / 数字。
    pub fn parse(s: &str) -> Result<Self, Uemodel2PmxError> {
        match s {
            "fixed" | "auto" | "" => Ok(ScaleMode::Fixed),
            "mmd" => Ok(ScaleMode::Mmd),
            other => other
                .trim()
                .parse::<f64>()
                .map(ScaleMode::Factor)
                .map_err(|_| Uemodel2PmxError::Format(format!("无效的缩放倍率：{other:?}"))),
        }
    }
}

impl std::str::FromStr for ScaleMode {
    type Err = Uemodel2PmxError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        ScaleMode::parse(s)
    }
}

/// 三角形绕序策略。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlipWinding {
    /// 用 `pmxio::detect_winding` 自动投票（Python 的 `"auto"` / None / 空串）。
    Auto,
    /// 保持原绕序（Python 的假值）。
    Keep,
    /// 反转绕序（Python 的真值）。
    Flip,
}

impl Default for FlipWinding {
    fn default() -> Self {
        FlipWinding::Auto
    }
}

/// `build_model` / `convert` 的全部选项（对应 Python 版的关键字参数）。
#[derive(Clone, Debug, PartialEq)]
pub struct BuildOptions {
    /// 缩放模式，默认 [`ScaleMode::Fixed`]。
    pub scale_mode: ScaleMode,
    /// LOD 下标；负数或越界时退回 0（与 Python 一致）。
    pub lod_index: i32,
    /// 模型标题；None 或空串时用 `.uemodel` 里的名字，再退回文件名。
    pub name: Option<String>,
    /// 是否开启 MMD 轮廓线。
    pub enable_edge: bool,
    /// 是否强制材质双面。
    pub force_double_sided: bool,
    /// 是否关联 / 拷贝贴图。
    pub textures: bool,
    /// 是否把第 2 套及以后的 UV 写进 PMX 追加 UV。
    pub keep_add_uv: bool,
    /// 拷贝贴图时是否去掉 alpha（UE 贴图的 alpha 多是数据遮罩）。
    pub remove_alpha: bool,
    /// 三角形绕序策略。
    pub flip_winding: FlipWinding,
    /// 是否按包围盒居中。
    pub center: bool,
    /// 可选的参考模型（整身 `.uemodel`）路径，用于部件对齐。
    pub align_to: Option<PathBuf>,
}

impl Default for BuildOptions {
    fn default() -> Self {
        BuildOptions {
            scale_mode: ScaleMode::Fixed,
            lod_index: 0,
            name: None,
            enable_edge: false,
            force_double_sided: false,
            textures: true,
            keep_add_uv: true,
            remove_alpha: true,
            flip_winding: FlipWinding::Auto,
            center: true,
            align_to: None,
        }
    }
}

/// 转换统计（对应 Python `meta["stats"]` / `convert()` 返回的 dict）。
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BuildStats {
    /// 写出的文件字节数；`build_model` 阶段为 0，`convert` 写盘后填入。
    pub bytes: usize,
    pub vertices: usize,
    pub tris: usize,
    pub bones: usize,
    pub materials: usize,
    pub morphs: usize,
    pub textures: usize,
    pub scale: f64,
    pub lod: usize,
    /// 输出 PMX 里的真实高度（源高度 × scale）。
    pub height: f64,
    /// 源模型高度（cm，居中/对齐前）。
    pub src_height: f64,
    /// 应用到源 cm 坐标上的对齐平移。
    pub align_off: [f64; 3],
    /// 是否做了对齐（`align_off` 非零）。
    pub aligned: bool,
}

/// `build_model` 的元数据（对应 Python 返回的 meta dict）。
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BuildMeta {
    /// PMX 贴图索引 → 源贴图绝对路径。
    pub tex_files: BTreeMap<i32, PathBuf>,
    /// 需要按不透明处理的贴图索引（`remove_alpha` 打开时就是全部关联上的贴图）。
    pub opaque_tex: BTreeSet<i32>,
    pub stats: BuildStats,
    pub title: String,
}

/// 对齐结果（对应 Python `find_align_offset` 的 `(offset, hits, total)` 三元组）。
#[derive(Clone, Debug, PartialEq)]
pub struct AlignResult {
    /// 可信时给出的刚性平移（源 cm）；不可信 / 未匹配时为 None。
    pub offset: Option<[f64; 3]>,
    /// 位置一致（落在同一分箱且通过残差复核）的骨骼数。
    pub hits: usize,
    /// 与参考模型同名 / 相近匹配上的骨骼总数（仅用于日志）。
    pub matched: usize,
    /// 部件骨骼总数。
    pub total: usize,
}

/// 材质实例 JSON 里本转换用到的信息（对应 Python `_read_mat_json` 的 dict）。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MaterialJson {
    /// 基础色贴图名（不含目录 / 扩展名）。
    pub tex: String,
    /// 四通道颜色 `R, G, B, A`；解析失败或缺失时为 None。
    pub color: Option<[f64; 4]>,
    /// 原样保留 `Parameters.BlendMode`（本转换不使用）。
    pub blend: Option<Value>,
    /// `Parameters.IsTranslucent` 的真值。
    pub translucent: bool,
}

/// 目录文件索引（大小写不敏感），与 Python `_FolderIndex` 对应。
#[derive(Clone, Debug, Default)]
pub struct FolderIndex {
    map: HashMap<String, String>,
}

impl FolderIndex {
    /// 扫描目录；读取失败时得到空索引（Python 同样吞掉 OSError）。
    pub fn new(folder: impl AsRef<Path>) -> Self {
        let mut map: HashMap<String, String> = HashMap::new();
        if let Ok(rd) = fs::read_dir(folder.as_ref()) {
            for ent in rd.flatten() {
                if let Some(name) = ent.file_name().to_str() {
                    // 对应 Python dict.setdefault：同一小写键只保留第一个真实文件名。
                    map.entry(name.to_lowercase())
                        .or_insert_with(|| name.to_string());
                }
            }
        }
        FolderIndex { map }
    }

    /// 按小写文件名查真实文件名。
    pub fn get(&self, name: &str) -> Option<&str> {
        self.map.get(&name.to_lowercase()).map(|s| s.as_str())
    }
}

/// 与 Python 真值判断一致的 `serde_json::Value` 真值。
fn py_truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map(|x| x != 0.0).unwrap_or(false),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// 近似 Python `float(v)`：数字、数字字符串、布尔值可转，其余 None。
fn py_float(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse::<f64>().ok(),
        Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        _ => None,
    }
}

/// 近似 Python `str(v)`（这里只会用于贴图路径这类字符串值）。
fn py_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => "None".to_string(),
        Value::Bool(b) => {
            if *b {
                "True".to_string()
            } else {
                "False".to_string()
            }
        }
        Value::Number(n) => n.to_string(),
        other => other.to_string(),
    }
}

// --------------------------------------------------------------- 贴图关联 --

/// 找出材质对应的 `MI_*.json`：先按材质名，再按材质资源路径的最后一段。
pub fn find_material_json(folder: &Path, idx: &FolderIndex, mat: &UeMaterial) -> Option<PathBuf> {
    let mut cands: Vec<String> = Vec::new();
    let nm = mat.name.trim();
    if !nm.is_empty() {
        cands.push(format!("{nm}.json"));
    }
    let tail = mat.path.split('/').next_back().unwrap_or("");
    if !tail.is_empty() {
        let tail = tail.split('.').next_back().unwrap_or("");
        if !tail.is_empty() {
            cands.push(format!("{tail}.json"));
        }
    }
    for c in cands {
        if let Some(real) = idx.get(&c) {
            let path = folder.join(real);
            if path.is_file() {
                return Some(path);
            }
        }
    }
    None
}

/// 读材质实例 JSON，取基础色贴图名 / 颜色 / 不透明度。
///
/// 与 Python 版一样是「读不到或解析失败就返回默认值」，不把错误抛给调用方。
pub fn read_material_json(path: &Path) -> MaterialJson {
    let mut out = MaterialJson::default();
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(_) => return out,
    };
    // Python 用 utf-8-sig：允许文件开头带 UTF-8 BOM。
    let bytes = bytes
        .strip_prefix(&[0xEF, 0xBB, 0xBF][..])
        .unwrap_or(&bytes);
    let text = match std::str::from_utf8(bytes) {
        Ok(t) => t,
        Err(_) => return out,
    };
    let d: Value = match serde_json::from_str(text) {
        Ok(v) => v,
        Err(_) => return out,
    };
    if !d.is_object() {
        return out;
    }
    let empty = Value::Object(serde_json::Map::new());
    let texs = d.get("Textures").filter(|v| py_truthy(v)).unwrap_or(&empty);
    for key in ["MainTex", "BaseColor", "T_BaseColor", "Diffuse"] {
        if let Some(v) = texs.get(key) {
            if py_truthy(v) {
                let s = py_str(v);
                let last = s.split('/').next_back().unwrap_or("");
                out.tex = last.split('.').next().unwrap_or("").to_string();
                break;
            }
        }
    }
    let pars = d
        .get("Parameters")
        .filter(|v| py_truthy(v))
        .unwrap_or(&empty);
    let cols = pars
        .get("Colors")
        .filter(|v| py_truthy(v))
        .unwrap_or(&empty);
    let tint = cols
        .get("BaseColorTint")
        .filter(|v| py_truthy(v))
        .or_else(|| cols.get("BaseColor").filter(|v| py_truthy(v)))
        .unwrap_or(&empty);
    if py_truthy(tint) {
        let one = Value::from(1.0);
        let mut vals = [0.0f64; 4];
        let mut ok = true;
        for (i, key) in ["R", "G", "B", "A"].iter().enumerate() {
            let v = tint.get(*key).unwrap_or(&one);
            match py_float(v) {
                Some(x) => vals[i] = x,
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            out.color = Some(vals);
        }
    }
    out.blend = pars.get("BlendMode").cloned();
    out.translucent = pars.get("IsTranslucent").map(py_truthy).unwrap_or(false);
    out
}

/// 在 uemodel 导出目录里找出某个材质的基础色贴图文件（路径）。
///
/// 路径是 `MI_<材质名>.json` → `Textures.MainTex` → 同目录的 `T_*.png`。
/// 找不到返回 None（调用方自行回退到纯色）。
pub fn find_material_texture(
    folder: &Path,
    mat: &UeMaterial,
    idx: Option<&FolderIndex>,
) -> Option<PathBuf> {
    let owned;
    let idx = match idx {
        Some(i) => i,
        None => {
            owned = FolderIndex::new(folder);
            &owned
        }
    };
    let jp = find_material_json(folder, idx, mat)?;
    let info = read_material_json(&jp);
    if info.tex.is_empty() {
        return None;
    }
    for ext in [
        ".png", ".PNG", ".tga", ".TGA", ".jpg", ".jpeg", ".bmp", ".dds", ".DDS",
    ] {
        if let Some(real) = idx.get(&format!("{}{}", info.tex, ext)) {
            return Some(folder.join(real));
        }
    }
    None
}

// ----------------------------------------------------------------- 表情面板 --

/// PMX 表情面板：1=眉 2=目 3=口 4=その他（只影响 MMD 里的分组，不影响变形）。
pub fn morph_panel(name: &str) -> u8 {
    let n = name.to_lowercase();
    if n.starts_with("b_") || n.contains("brow") || n.starts_with("mayu") {
        return 1;
    }
    if n.starts_with("e_") || n.contains("pupil") || n.contains("eye") || n.starts_with("hitomi") {
        return 2;
    }
    if n.starts_with("l_")
        || n.starts_with("r_")
        || n.starts_with("aa")
        || n.starts_with("mouth")
        || n.contains("lip")
        || n.contains("tooth")
        || n.contains("tongue")
        || n.starts_with("kuch")
    {
        return 3;
    }
    4
}

/// 生成不重复的名字（Python `_uniq`）：重复时依次追加 `_1`、`_2`……
pub fn unique_name(name: &str, used: &mut HashSet<String>) -> String {
    let base0 = name.trim();
    let base = if base0.is_empty() { "bone" } else { base0 };
    if !used.contains(base) {
        used.insert(base.to_string());
        return base.to_string();
    }
    let mut i = 1usize;
    loop {
        let nm = format!("{base}_{i}");
        if !used.contains(&nm) {
            used.insert(nm.clone());
            return nm;
        }
        i += 1;
    }
}

// ----------------------------------------------------------------- 骨骼命名 --

/// 去掉一层命名空间前缀（`xxx:yyy` / `xxx|yyy` / `xxx/yyy`）。
pub fn strip_ns(nm: &str) -> String {
    for sep in [":", "|", "/"] {
        if nm.contains(sep) {
            return nm.rsplit(sep).next().unwrap_or("").to_string();
        }
    }
    nm.to_string()
}

/// 去掉首尾的 ASCII 后缀（大小写不敏感），要求剩余部分非空。
fn strip_ascii_suffix(s: &str, suf: &str) -> Option<String> {
    if s.to_lowercase().ends_with(suf) && s.chars().count() > suf.len() {
        let n = s.len() - suf.len();
        Some(s[..n].to_string())
    } else {
        None
    }
}

/// 去掉首部的 ASCII 前缀（大小写不敏感），要求剩余部分非空。
fn strip_ascii_prefix(s: &str, pre: &str) -> Option<String> {
    if s.to_lowercase().starts_with(pre) && s.chars().count() > pre.len() {
        Some(s[pre.len()..].to_string())
    } else {
        None
    }
}

/// 把骨名切成有意义的 token（去掉纯数字序号与命名空间前缀）。
///
/// `clavicle_l_adjust` → `["clavicle", "l"]`；
/// `spine_01_adjust` → `["spine"]`；
/// `Bip001-L-Clavicle` → `["clavicle", "l"]`（序号与 `Bip` 一律丢掉）。
pub fn bone_tokens(nm: &str) -> Vec<String> {
    let mut s = strip_ns(nm);
    for suf in ["_adjust", "-adjust", ".adjust", "adjust", "_adj", "_ctrl"] {
        if let Some(t) = strip_ascii_suffix(&s, suf) {
            s = t;
            break;
        }
    }
    for pre in ["adjust_", "adj_", "ctrl_"] {
        if let Some(t) = strip_ascii_prefix(&s, pre) {
            s = t;
            break;
        }
    }
    let normalized = s.replace('-', "_").replace('.', "_").replace(' ', "_");
    let mut toks: Vec<String> = Vec::new();
    for part in normalized.split('_') {
        let part: String = part
            .to_lowercase()
            .chars()
            .filter(|c| c.is_alphanumeric())
            .collect();
        if part.is_empty() {
            continue;
        }
        // 去掉尾部的数字序号：`bip001` → `bip`、`spine1` → `spine`、`01` → 空。
        let core = part.trim_end_matches(|c: char| c.is_ascii_digit());
        if core.is_empty() {
            continue;
        }
        // `bip` 只是 Biped 包的壳，不带语义；`bn` / `bone` / `b` 同理。
        if matches!(core, "bip" | "bn" | "bone" | "b") {
            continue;
        }
        toks.push(core.to_string());
    }
    let is_side = |t: &str| matches!(t, "l" | "r" | "lf" | "rt" | "left" | "right");
    let side: Vec<String> = toks.iter().filter(|t| is_side(t)).cloned().collect();
    let mut body: Vec<String> = toks.iter().filter(|t| !is_side(t)).cloned().collect();
    if let Some(s0) = side.first() {
        let mapped = match s0.as_str() {
            "lf" | "left" => "l",
            "rt" | "right" => "r",
            other => other,
        };
        body.push(mapped.to_string());
    }
    body
}

/// 骨名归一化：去掉命名空间前缀与常见前后缀、只留字母数字，再小写。
///
/// 例：`clavicle_l_adjust` → `claviclel`；`adjust_clavicle_l` → `claviclel`；
/// `Bip001-L-Clavicle` → `bip001lclavicle`（**不同**，所以匹配要按
/// 「全名 → 去前后缀 → 归一化」三级依次放宽）。
pub fn norm_bone(nm: &str) -> String {
    let mut s = nm.trim().to_string();
    for suf in [
        "_adjust", "-adjust", ".adjust", "adjust", "_adj", "_ctrl", "_control", "_ref", "_target",
        "_offset", "_helper",
    ] {
        if let Some(t) = strip_ascii_suffix(&s, suf) {
            s = t;
            break;
        }
    }
    for pre in [
        "adjust_", "adjust-", "adj_", "ctrl_", "control_", "ref_", "target_", "offset_", "helper_",
    ] {
        if let Some(t) = strip_ascii_prefix(&s, pre) {
            s = t;
            break;
        }
    }
    s.to_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric())
        .collect()
}

/// 一个骨名可能对应的所有归一化别名（含去命名空间版本）。
///
/// Python 用 `set`；这里按确定性的插入顺序去重返回，查找结果等价。
pub fn bone_alias(nm: &str) -> Vec<String> {
    let mut al: Vec<String> = Vec::new();
    if nm.is_empty() {
        return al;
    }
    let add = |al: &mut Vec<String>, s: String| {
        if !s.is_empty() && !al.contains(&s) {
            al.push(s);
        }
    };
    for base in [nm.to_string(), strip_ns(nm)] {
        add(&mut al, norm_bone(&base));
        // UE/Maya 里常见的 `<N>_` 编号前缀：`1_head` → `head`。
        for sep in ["_", "-", "."] {
            let parts: Vec<&str> = base.split(sep).collect();
            if parts.len() > 1 && !parts[0].is_empty() && parts[0].chars().all(|c| c.is_numeric()) {
                add(&mut al, norm_bone(&parts[1..].join(sep)));
            }
        }
    }
    al.retain(|s| !s.is_empty());
    al
}

/// 第 0 个 LOD 顶点包围盒对角线长度（源 cm），用于「部件是否已落在参考内」。
pub fn bbox_diag(m: &UEModel) -> f64 {
    let Some(lod) = m.lods.first() else {
        return 0.0;
    };
    if lod.vertices.is_empty() {
        return 0.0;
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for v in &lod.vertices {
        for k in 0..3 {
            let x = v[k] as f64;
            if x < lo[k] {
                lo[k] = x;
            }
            if x > hi[k] {
                hi[k] = x;
            }
        }
    }
    let dx = hi[0] - lo[0];
    let dy = hi[1] - lo[1];
    let dz = hi[2] - lo[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// 求「部件 uemodel」挂到「参考 uemodel」上所需的刚性平移（源 cm）。
///
/// 匹配顺序逐级放宽：① 原样同名骨；② 去掉 `_adjust` 等前后缀；③ 归一化别名；
/// ④ token 序列。命中骨对的位移差按 0.02 cm 分箱投票，取票数最高的一档求平均；
/// 要求至少 3 票且最大残差 ≤ 0.05 cm，否则判定不可信、放弃对齐。另有方向守卫：
/// 参考骨架跨度明显小于部件时拒绝（参考与部件可能选反了）。
pub fn find_align_offset(part: &UEModel, reference: &UEModel, log: &mut Logger<'_>) -> AlignResult {
    let pn: Vec<&str> = part
        .skeleton
        .bones
        .iter()
        .map(|b| b.name.as_str())
        .collect();
    let rn: Vec<&str> = reference
        .skeleton
        .bones
        .iter()
        .map(|b| b.name.as_str())
        .collect();
    let pw = uemodelio::bone_world(part);
    let rw = uemodelio::bone_world(reference);

    // 参考模型：多级索引（全名 / 归一化别名 / token 序列）→ 骨世界坐标。
    // 歧义时取列表第一根：骨骼按父先子后排列，第一根就是层级最靠上的那根。
    let mut idx_exact: HashMap<String, [f64; 3]> = HashMap::new();
    let mut idx_alias: HashMap<String, [f64; 3]> = HashMap::new();
    let mut tok_first: HashMap<Vec<String>, [f64; 3]> = HashMap::new();
    for (i, nm) in rn.iter().enumerate() {
        if nm.is_empty() {
            continue;
        }
        idx_exact.entry(nm.to_lowercase()).or_insert(rw[i]);
        for a in bone_alias(nm) {
            idx_alias.entry(a).or_insert(rw[i]);
        }
        tok_first.entry(bone_tokens(nm)).or_insert(rw[i]);
    }

    // 逐骨求「部件骨 → 参考骨」的位移差，按 0.02cm 分箱投票。
    // keys 的顺序 = 分箱首次出现的顺序；Python `max` 在票数并列时取最先出现的那个。
    const BIN: f64 = 0.02;
    type BinKey = (i64, i64, i64);
    type Vote = ([f64; 3], [f64; 3], String);
    let mut votes: Vec<(BinKey, Vec<Vote>)> = Vec::new();
    let mut vote_idx: HashMap<BinKey, usize> = HashMap::new();
    let mut n_matched = 0usize;
    for (i, nm) in pn.iter().enumerate() {
        if nm.is_empty() {
            continue;
        }
        let mut target: Option<[f64; 3]> = idx_exact.get(&nm.to_lowercase()).copied();
        if target.is_none() {
            // ② 只去掉本侧后缀 / 前缀（`clavicle_l_adjust` → `clavicle_l`）。
            let low = nm.to_lowercase();
            let mut cands: Vec<String> = Vec::new();
            for suf in ["_adjust", "-adjust", ".adjust", "_adj", "_ctrl"] {
                if low.ends_with(suf) {
                    cands.push(nm[..nm.len() - suf.len()].to_string());
                }
            }
            for pre in ["adjust_", "adj_", "ctrl_"] {
                if low.starts_with(pre) {
                    cands.push(nm[pre.len()..].to_string());
                }
            }
            for c in cands {
                if let Some(t) = idx_exact.get(&c.to_lowercase()) {
                    target = Some(*t);
                    break;
                }
            }
        }
        if target.is_none() {
            // ③ 归一化兜底。
            for a in bone_alias(nm) {
                if let Some(t) = idx_alias.get(&a) {
                    target = Some(*t);
                    break;
                }
            }
        }
        if target.is_none() {
            // ④ token 序列（已丢掉数字序号与 bip/bn/bone 包壳）。
            target = tok_first.get(&bone_tokens(nm)).copied();
        }
        let Some(target) = target else {
            continue;
        };
        n_matched += 1;
        let d = [
            target[0] - pw[i][0],
            target[1] - pw[i][1],
            target[2] - pw[i][2],
        ];
        // Python 的 round 是「四舍六入五成双」；Rust 的 f64::round 是半数远离零，
        // 这里必须用 round_ties_even 才能得到相同的分箱键。
        let key: BinKey = (
            (d[0] / BIN).round_ties_even() as i64,
            (d[1] / BIN).round_ties_even() as i64,
            (d[2] / BIN).round_ties_even() as i64,
        );
        let idx = match vote_idx.get(&key) {
            Some(&k) => k,
            None => {
                let k = votes.len();
                votes.push((key, Vec::new()));
                vote_idx.insert(key, k);
                k
            }
        };
        votes[idx].1.push((pw[i], target, (*nm).to_string()));
    }

    if votes.is_empty() {
        log.log(
            format!(
                "对齐：部件的 {} 根骨骼中没有与参考模型同名或相近的骨骼，已跳过对齐",
                pn.len()
            ),
            Some("warn"),
        );
        return AlignResult {
            offset: None,
            hits: 0,
            matched: 0,
            total: pn.len(),
        };
    }
    // 票数最高的分箱；并列时取最先出现的。
    let mut best = 0usize;
    let mut best_len = 0usize;
    for (i, (_, lst)) in votes.iter().enumerate() {
        if lst.len() > best_len {
            best = i;
            best_len = lst.len();
        }
    }
    let lst = &votes[best].1;
    let n = lst.len() as f64;
    let mut avg = [0.0f64; 3];
    for t in lst {
        avg[0] += t.1[0] - t.0[0];
        avg[1] += t.1[1] - t.0[1];
        avg[2] += t.1[2] - t.0[2];
    }
    for v in avg.iter_mut() {
        *v /= n;
    }
    // 用平均位移复核：命中够多、且残差足够小才算可信。
    let mut spread = 9.0e9f64;
    let mut has_res = false;
    for t in lst {
        let r = ((t.1[0] - t.0[0] - avg[0]).abs()
            + (t.1[1] - t.0[1] - avg[1]).abs()
            + (t.1[2] - t.0[2] - avg[2]).abs()) as f64;
        if !has_res || r > spread {
            spread = r;
            has_res = true;
        }
    }
    if lst.len() < 3 || spread > 0.05 {
        log.log(
            format!(
                "对齐：位置一致的骨骼只有 {} 根（共匹配 {} 根 · 最大残差 {:.4} cm），结果不可靠，已跳过",
                lst.len(),
                n_matched,
                spread
            ),
            Some("warn"),
        );
        return AlignResult {
            offset: None,
            hits: lst.len(),
            matched: n_matched,
            total: pn.len(),
        };
    }

    // 方向守卫：参考模型必须是「整身（世界空间）」才有资格当参考。
    let p_spread = uemodelio::bone_spread(part);
    let r_spread = uemodelio::bone_spread(reference);
    if p_spread > 0.0 && r_spread < p_spread * 0.8 {
        log.log(
            format!(
                "对齐：参考模型的骨架跨度 {:.1} cm，小于本文件的 {:.1} cm，参考模型本身可能是部件（参考与部件可能选反了），已跳过对齐",
                r_spread, p_spread
            ),
            Some("warn"),
        );
        return AlignResult {
            offset: None,
            hits: lst.len(),
            matched: n_matched,
            total: pn.len(),
        };
    }

    log.log(
        format!(
            "对齐：匹配 {} 根骨骼，其中 {} 根位置一致（残差 ≤ {:.4} cm）",
            n_matched,
            lst.len(),
            spread
        ),
        None,
    );
    log.log(
        format!(
            "对齐：平移 ({:.4}, {:.4}, {:.4}) cm",
            avg[0], avg[1], avg[2]
        ),
        None,
    );
    AlignResult {
        offset: Some(avg),
        hits: lst.len(),
        matched: n_matched,
        total: pn.len(),
    }
}

// --------------------------------------------------------------------- 主体 --

/// `std::path::absolute` 的薄封装（Python `os.path.abspath`）。
fn abs_path(p: &Path) -> PathBuf {
    std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf())
}

/// 换轴：`(x, y, z)_ue → (x, z, -y)_pmx`（左手系→左手系，无镜面）。
fn xf3(p: [f64; 3]) -> [f64; 3] {
    [p[0], p[2], -p[1]]
}

fn v3_f64(v: [f32; 3]) -> [f64; 3] {
    [v[0] as f64, v[1] as f64, v[2] as f64]
}

fn y_range(pts: &[[f64; 3]]) -> (f64, f64) {
    if pts.is_empty() {
        return (0.0, 1.0);
    }
    let mut lo = pts[0][1];
    let mut hi = pts[0][1];
    for p in &pts[1..] {
        if p[1] < lo {
            lo = p[1];
        }
        if p[1] > hi {
            hi = p[1];
        }
    }
    (lo, hi)
}

fn axis_range(pts: &[[f64; 3]], k: usize) -> (f64, f64) {
    let mut lo = pts[0][k];
    let mut hi = pts[0][k];
    for p in &pts[1..] {
        if p[k] < lo {
            lo = p[k];
        }
        if p[k] > hi {
            hi = p[k];
        }
    }
    (lo, hi)
}

/// 构建过程中保留 f64 坐标的骨骼；最后统一转成 f32 的 PMX 骨骼。
struct BuildingBone {
    name: String,
    name_en: String,
    pos: [f64; 3],
    parent: i32,
    kids: Vec<usize>,
}

/// 贴图收集器：对应 Python `build_model` 里的 `use_texture` 闭包与相关状态。
struct TextureCollector {
    folder: PathBuf,
    tex_dir: Option<PathBuf>,
    idx: FolderIndex,
    remove_alpha: bool,
    textures: Vec<String>,
    tex_files: BTreeMap<i32, PathBuf>,
    opaque_tex: BTreeSet<i32>,
    tex_slot: HashMap<String, i32>,
    copied: usize,
}

impl TextureCollector {
    fn use_texture(&mut self, name: &str) -> i32 {
        if name.is_empty() {
            return -1;
        }
        if let Some(&i) = self.tex_slot.get(name) {
            return i;
        }
        let mut real: Option<String> = None;
        for ext in [
            ".png", ".PNG", ".tga", ".TGA", ".jpg", ".jpeg", ".bmp", ".dds",
        ] {
            if let Some(r) = self.idx.get(&format!("{name}{ext}")) {
                real = Some(r.to_string());
                break;
            }
        }
        let Some(real) = real else {
            self.tex_slot.insert(name.to_string(), -1);
            return -1;
        };
        let src = self.folder.join(&real);
        // MMD 只认 png/tga/bmp/jpg/dds；其它后缀统一按 png 拷过去。
        let ext = Path::new(&real)
            .extension()
            .map(|e| format!(".{}", e.to_string_lossy().to_lowercase()))
            .unwrap_or_default();
        let keep_ext = matches!(
            ext.as_str(),
            ".png" | ".tga" | ".bmp" | ".jpg" | ".jpeg" | ".dds"
        );
        let dst_name = format!("{}{}", name, if keep_ext { ext.as_str() } else { ".png" });
        if let Some(tex_dir) = self.tex_dir.clone() {
            if fs::create_dir_all(&tex_dir).is_err() {
                self.tex_slot.insert(name.to_string(), -1);
                return -1;
            }
            let dst = tex_dir.join(&dst_name);
            if imgio::copy_texture(&src, &dst, self.remove_alpha).is_err() {
                self.tex_slot.insert(name.to_string(), -1);
                return -1;
            }
            self.copied += 1;
        }
        self.textures.push(format!("textures/{dst_name}"));
        let idx = (self.textures.len() - 1) as i32;
        self.tex_files.insert(idx, src);
        if self.remove_alpha {
            self.opaque_tex.insert(idx);
        }
        self.tex_slot.insert(name.to_string(), idx);
        idx
    }
}

/// uemodel → 内存 PMX 模型与元数据（对应 Python `build_model`）。
///
/// `out_dir=None` 时不拷贝贴图、不写盘，返回源贴图路径表
/// （[`BuildMeta::tex_files`]）和需按不透明处理的贴图索引
/// （[`BuildMeta::opaque_tex`]），供转 VRM 直接内存消费；`out_dir` 非空时同时
/// 将贴图拷入 `out_dir/textures/`（供 [`convert`] 写 PMX 用）。
pub fn build_model(
    path: &Path,
    opts: &BuildOptions,
    log: &mut Logger<'_>,
    out_dir: Option<&Path>,
) -> Result<(Model, BuildMeta), Uemodel2PmxError> {
    let uem = uemodelio::read_uemodel(path)?;
    let base_name = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let display_name = if uem.name.is_empty() {
        base_name.clone()
    } else {
        uem.name.clone()
    };
    log.log(
        format!(
            "UEFormat v{} · {} · 骨骼 {} · LOD {}",
            uem.version,
            display_name,
            uem.skeleton.bones.len(),
            uem.lods.len()
        ),
        None,
    );
    if uem.lods.is_empty() {
        return Err(Uemodel2PmxError::Format(
            "此 .uemodel 中没有 LOD 数据".to_string(),
        ));
    }

    // 选 LOD：越界就退到第 0 个（LOD 号越大越粗）。
    let lod_index = if opts.lod_index < 0 || opts.lod_index as usize >= uem.lods.len() {
        0
    } else {
        opts.lod_index as usize
    };
    let lod: &LOD = &uem.lods[lod_index];
    log.log(
        format!(
            "使用 LOD[{}] {}：顶点 {} · 三角面 {} · 材质 {} · 表情 {} · UV {}",
            lod_index,
            lod.name,
            lod.vertices.len(),
            lod.indices.len() / 3,
            lod.materials.len(),
            lod.morphs.len(),
            lod.uvs.len()
        ),
        None,
    );
    if uem.lods.len() > 1 {
        log.log(
            format!(
                "提示：该文件有 {} 个 LOD，只导出第 {} 个",
                uem.lods.len(),
                lod_index
            ),
            Some("info"),
        );
    }

    // ---- 坐标变换：(x, y, z)_ue → (x, z, -y)_pmx（左手系→左手系，无镜面）
    let mut pts: Vec<[f64; 3]> = lod.vertices.iter().map(|v| xf3(v3_f64(*v))).collect();
    let (mut lo_y, mut hi_y) = y_range(&pts);
    let head = lo_y.abs().max(hi_y.abs()).max(1e-6);

    // ---- 缩放：UE 单位 = 1 cm，MMD 惯例 1 单位 = 8 cm；固定比例（不是按身高归一）。
    const UE_CM_PER_MMD: f64 = 8.0;
    let scale = match opts.scale_mode {
        ScaleMode::Fixed => 1.0 / UE_CM_PER_MMD,
        ScaleMode::Mmd => {
            let mut s = 20.0 / hi_y.max(1e-6);
            if hi_y <= 0.0 {
                s = 20.0 / head;
            }
            s
        }
        ScaleMode::Factor(f) => f,
    };
    let src_h = hi_y - lo_y;
    log.log(
        format!(
            "缩放：源高 {:.2} cm × {:.6} → {:.2}",
            src_h,
            scale,
            src_h * scale
        ),
        None,
    );

    // ---- 部件对齐：在「换轴 + 缩放」之前做，因为位移是源 cm，跟着顶点一起缩放。
    let mut align_off = [0.0f64; 3];
    let mut align_ref_pts: Vec<[f64; 3]> = Vec::new();
    if let Some(align_to) = opts.align_to.as_ref().filter(|p| !p.as_os_str().is_empty()) {
        match uemodelio::read_uemodel(align_to) {
            Ok(reference) => {
                let ar = find_align_offset(&uem, &reference, log);
                if let Some(off) = ar.offset {
                    align_off = off;
                    // 居中基准也要取自参考模型（否则各自居中 = 又错位）。
                    if let Some(l0) = reference.lods.first() {
                        align_ref_pts = l0.vertices.iter().map(|v| xf3(v3_f64(*v))).collect();
                    }
                    log.log(
                        format!(
                            "对齐：已按 {} 对齐（源坐标整体平移）",
                            align_to
                                .file_name()
                                .map(|s| s.to_string_lossy().into_owned())
                                .unwrap_or_default()
                        ),
                        Some("ok"),
                    );
                } else {
                    log.log(
                        format!(
                            "对齐失败（匹配 {} / {}），按模型自身原点导出",
                            ar.hits, ar.total
                        ),
                        Some("warn"),
                    );
                }
            }
            Err(e) => {
                log.log(format!("对齐失败：{e}（按模型自身原点导出）"), Some("warn"));
            }
        }
    }

    if align_off != [0.0, 0.0, 0.0] {
        let aoff = xf3(align_off);
        pts = pts
            .iter()
            .map(|p| [p[0] + aoff[0], p[1] + aoff[1], p[2] + aoff[2]])
            .collect();
        let (nlo, nhi) = y_range(&pts);
        lo_y = nlo;
        hi_y = nhi;
        log.log(
            format!(
                "对齐后：源高 {:.2} cm → {:.2} cm（缩放不变）",
                src_h,
                hi_y - lo_y
            ),
            None,
        );
    }

    // ---- 居中：x/z 取包围盒中心、y 脚底归零。部件对齐时改用参考模型的基准。
    let off = if opts.center && !pts.is_empty() {
        if !align_ref_pts.is_empty() {
            let (amin, amax) = axis_range(&align_ref_pts, 0);
            let (bmin, _bmax) = axis_range(&align_ref_pts, 1);
            let (cmin, cmax) = axis_range(&align_ref_pts, 2);
            let off = [
                -(amin + amax) * 0.5 * scale,
                -bmin * scale,
                -(cmin + cmax) * 0.5 * scale,
            ];
            log.log(
                format!(
                    "居中：按参考模型包围盒（偏移 ({:.3}, {:.3}, {:.3})）",
                    off[0], off[1], off[2]
                ),
                Some("info"),
            );
            off
        } else {
            let (xmin, xmax) = axis_range(&pts, 0);
            let (zmin, zmax) = axis_range(&pts, 2);
            let off = [
                -(xmin + xmax) * 0.5 * scale,
                -lo_y * scale,
                -(zmin + zmax) * 0.5 * scale,
            ];
            log.log(
                format!("居中：偏移 ({:.3}, {:.3}, {:.3})", off[0], off[1], off[2]),
                Some("info"),
            );
            off
        }
    } else {
        [0.0, 0.0, 0.0]
    };

    // 源坐标 → PMX 坐标（对齐 + 换轴 + 缩放 + 居中），顶点和骨骼共用。
    let sp = |p: [f64; 3]| -> [f64; 3] {
        let q = if align_off != [0.0, 0.0, 0.0] {
            [
                p[0] + align_off[0],
                p[1] + align_off[1],
                p[2] + align_off[2],
            ]
        } else {
            p
        };
        let t = xf3(q);
        [
            t[0] * scale + off[0],
            t[1] * scale + off[1],
            t[2] * scale + off[2],
        ]
    };

    let src_bones = &uem.skeleton.bones;
    let n_src = src_bones.len();
    let bone_pos: Vec<[f64; 3]> = uemodelio::bone_world(&uem).into_iter().map(sp).collect();

    // ---- 骨骼顺序：DFS，保证父在子前面（PMXEditor 的骨顺表依赖这个）
    let mut kids: Vec<Vec<usize>> = vec![Vec::new(); n_src];
    let mut roots: Vec<usize> = Vec::new();
    for (i, b) in src_bones.iter().enumerate() {
        let p = b.parent;
        if p >= 0 && (p as usize) < n_src && p as usize != i {
            kids[p as usize].push(i);
        } else {
            roots.push(i);
        }
    }
    let mut order: Vec<usize> = Vec::new();
    let mut seen = vec![false; n_src];
    let mut stack: Vec<usize> = roots.iter().rev().copied().collect();
    while let Some(i) = stack.pop() {
        if seen[i] {
            continue;
        }
        seen[i] = true;
        order.push(i);
        for &k in kids[i].iter().rev() {
            stack.push(k);
        }
    }
    for (i, s) in seen.iter_mut().enumerate() {
        if !*s {
            // 环里漏掉的补到最后。
            *s = true;
            order.push(i);
        }
    }
    let mut slot = vec![usize::MAX; n_src];
    for (k, &bi) in order.iter().enumerate() {
        slot[bi] = k;
    }

    let mut used: HashSet<String> = HashSet::new();
    let mut build_bones: Vec<BuildingBone> = Vec::with_capacity(order.len());
    for &src in &order {
        let b = &src_bones[src];
        let p = if b.parent >= 0 && (b.parent as usize) < n_src {
            b.parent
        } else {
            -1
        };
        let parent = if p >= 0 { slot[p as usize] as i32 } else { -1 };
        let name = unique_name(&b.name, &mut used);
        let name_en = if b.name.is_empty() {
            "bone".to_string()
        } else {
            b.name.clone()
        };
        build_bones.push(BuildingBone {
            name,
            name_en,
            pos: bone_pos[src],
            parent,
            kids: Vec::new(),
        });
    }
    for &src in &order {
        let b = &src_bones[src];
        let p = if b.parent >= 0 && (b.parent as usize) < n_src {
            b.parent
        } else {
            -1
        };
        if p >= 0 {
            let sp_i = slot[p as usize];
            let ss = slot[src];
            if sp_i != ss {
                build_bones[sp_i].kids.push(ss);
            }
        }
    }
    let n_bones_out = build_bones.len();
    let mut pmx_bones: Vec<PmxBone> = Vec::with_capacity(n_bones_out);
    for idx in 0..n_bones_out {
        let bk = &build_bones[idx];
        let mut flag: u16 = 0x0002 | 0x0004 | 0x0008 | 0x0010;
        let tail_kind: u8;
        let tail: Tail;
        if let Some(&k0) = bk.kids.first() {
            // 尾 = 骨骼（取第一个子骨骼）。
            flag |= 0x0001;
            tail_kind = 1;
            tail = Tail::Bone(k0 as i32);
        } else {
            tail_kind = 0;
            let p = bk.parent;
            if p >= 0 && (p as usize) < n_bones_out {
                let pp = &build_bones[p as usize];
                let d = [
                    bk.pos[0] - pp.pos[0],
                    bk.pos[1] - pp.pos[1],
                    bk.pos[2] - pp.pos[2],
                ];
                let ln = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                let u = if ln > 1e-9 {
                    [d[0] / ln, d[1] / ln, d[2] / ln]
                } else {
                    [0.0, 1.0, 0.0]
                };
                tail = Tail::Offset([u[0] as f32, u[1] as f32, u[2] as f32]);
            } else {
                tail = Tail::Offset([0.0, 1.0, 0.0]);
            }
        }
        pmx_bones.push(PmxBone {
            name: bk.name.clone(),
            name_en: bk.name_en.clone(),
            pos: [bk.pos[0] as f32, bk.pos[1] as f32, bk.pos[2] as f32],
            parent: bk.parent,
            layer: 0,
            flag,
            tail_kind,
            tail,
            inherit_rot: None,
            inherit_mov: None,
            fixed_axis: None,
            local_axis: None,
            external: None,
            ik: None,
        });
    }
    log.log(
        format!("骨骼：{} 根（原始 {} 根）", pmx_bones.len(), n_src),
        None,
    );

    // ---- 绕序自动判定（必须用变换后的数据投票；缩放/平移不影响手性判定）
    let nrm_t: Vec<[f64; 3]> = lod.normals.iter().map(|n| xf3(v3_f64(*n))).collect();
    let need_flip = match opts.flip_winding {
        FlipWinding::Auto => {
            let (nf, ag, dis) =
                pmxio::detect_winding(&pts, &nrm_t, &lod.indices, 4000, [1.0, 1.0, 1.0], 1.0);
            log.log(
                format!(
                    "绕序自动判定：与法线同向 {} 面 / 反向 {} 面 → {}",
                    ag,
                    dis,
                    if nf { "需要反转" } else { "保持不变" }
                ),
                None,
            );
            nf
        }
        FlipWinding::Keep => false,
        FlipWinding::Flip => true,
    };

    // ---- 顶点
    let nv = lod.vertices.len();
    let mut per_vertex: Vec<Vec<(i32, f64)>> = vec![Vec::new(); nv];
    for w in &lod.weights {
        if w.vertex >= 0 && (w.vertex as usize) < nv {
            per_vertex[w.vertex as usize].push((w.bone, w.weight as f64));
        }
    }

    let uv0: &[[f32; 2]] = lod.uvs.first().map(|s| s.uvs.as_slice()).unwrap_or(&[]);
    let extra: Vec<&[[f32; 2]]> = if opts.keep_add_uv {
        lod.uvs.iter().skip(1).map(|s| s.uvs.as_slice()).collect()
    } else {
        Vec::new()
    };
    let mut pmx_verts: Vec<Vertex> = Vec::with_capacity(nv);
    let mut n_weights_dropped = 0usize;
    for (i, v) in lod.vertices.iter().enumerate() {
        let p = sp(v3_f64(*v));
        let nv_raw = lod.normals.get(i).copied().unwrap_or([0.0, 0.0, 1.0]);
        let n_raw = xf3(v3_f64(nv_raw));
        let mut ln = (n_raw[0] * n_raw[0] + n_raw[1] * n_raw[1] + n_raw[2] * n_raw[2]).sqrt();
        if ln == 0.0 {
            ln = 1.0;
        }
        let normal = [
            (n_raw[0] / ln) as f32,
            (n_raw[1] / ln) as f32,
            (n_raw[2] / ln) as f32,
        ];
        let uv = uv0.get(i).copied().unwrap_or([0.0, 0.0]);
        let mut wl: Vec<(i32, f64)> = per_vertex[i]
            .iter()
            .filter(|(_, w)| *w > 1e-6)
            .copied()
            .collect();
        if wl.len() > 4 {
            n_weights_dropped += wl.len() - 4;
            wl.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            wl.truncate(4);
        }
        wl.retain(|(b, _)| *b >= 0 && (*b as usize) < pmx_bones.len());
        if wl.is_empty() {
            wl.push((0, 1.0));
        }
        let s: f64 = wl.iter().map(|(_, w)| *w).sum();
        let tot = if s != 0.0 { s } else { 1.0 };
        let wl: Vec<(i32, f64)> = wl.into_iter().map(|(b, w)| (b, w / tot)).collect();
        let (wtype, wbones, wweights): (u8, Vec<i32>, Vec<f32>) = match wl.len() {
            1 => (0, vec![wl[0].0], Vec::new()),
            2 => (1, vec![wl[0].0, wl[1].0], vec![wl[0].1 as f32]),
            _ => {
                let mut wb = Vec::with_capacity(4);
                let mut ww = Vec::with_capacity(4);
                for k in 0..4 {
                    if k < wl.len() {
                        wb.push(wl[k].0);
                        ww.push(wl[k].1 as f32);
                    } else {
                        wb.push(wl[0].0);
                        ww.push(0.0);
                    }
                }
                (2, wb, ww)
            }
        };
        let mut add = Vec::with_capacity(extra.len());
        for st in &extra {
            let e = st.get(i).copied().unwrap_or([0.0, 0.0]);
            add.push([e[0], e[1], 0.0, 0.0]);
        }
        pmx_verts.push(Vertex {
            pos: [p[0] as f32, p[1] as f32, p[2] as f32],
            normal,
            uv,
            add_uv: add,
            wtype,
            wbones,
            wweights,
            sdef: None,
            edge: 1.0,
        });
    }

    // ---- 面
    let mut pmx_faces: Vec<u32> = Vec::new();
    let idx = &lod.indices;
    let nv_tot = nv;
    let mut t = 0usize;
    while t + 2 < idx.len() {
        let (mut a, b, mut c) = (idx[t], idx[t + 1], idx[t + 2]);
        if a as usize >= nv_tot || b as usize >= nv_tot || c as usize >= nv_tot {
            t += 3;
            continue;
        }
        if need_flip {
            std::mem::swap(&mut a, &mut c);
        }
        pmx_faces.extend_from_slice(&[a, b, c]);
        t += 3;
    }

    // ---- 材质 + 贴图
    let abs_model_path = abs_path(path);
    let folder = abs_model_path
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));
    let tex_dir = out_dir.map(|d| d.join("textures"));
    let idx_dir = FolderIndex::new(&folder);
    let mut tex = TextureCollector {
        folder: folder.clone(),
        tex_dir,
        idx: idx_dir,
        remove_alpha: opts.remove_alpha,
        textures: Vec::new(),
        tex_files: BTreeMap::new(),
        opaque_tex: BTreeSet::new(),
        tex_slot: HashMap::new(),
        copied: 0,
    };
    let mut pmx_materials: Vec<PmxMaterial> = Vec::new();
    let mut expect: i32 = 0;
    let mut noncontig = 0usize;
    let mut n_linked = 0usize;
    for mt in &lod.materials {
        let n_face = mt.num_faces.max(0);
        if mt.first_index.div_euclid(3) != expect {
            noncontig += 1;
        }
        expect = mt.first_index.div_euclid(3) + n_face;
        let mut ti: i32 = -1;
        let mut diff = [1.0f64; 4];
        if opts.textures {
            if let Some(jp) = find_material_json(&tex.folder, &tex.idx, mt) {
                let info = read_material_json(&jp);
                ti = tex.use_texture(&info.tex);
                if ti >= 0 {
                    n_linked += 1;
                }
                if let Some(c) = info.color {
                    diff = c;
                }
            }
        }
        let mut flag: u8 = 0x0E | if opts.enable_edge { 0x10 } else { 0 };
        if opts.force_double_sided {
            flag |= 0x01;
        }
        let nm = if mt.name.is_empty() {
            format!("mat{}", pmx_materials.len())
        } else {
            mt.name.clone()
        };
        pmx_materials.push(PmxMaterial {
            name: nm.clone(),
            name_en: nm,
            diffuse: [
                diff[0] as f32,
                diff[1] as f32,
                diff[2] as f32,
                diff[3] as f32,
            ],
            specular: [0.0; 3],
            shininess: 0.0,
            ambient: [0.5, 0.5, 0.5],
            flag,
            edge_color: [0.0, 0.0, 0.0, 1.0],
            edge_size: if opts.enable_edge { 1.0 } else { 0.0 },
            tex: ti,
            sph: -1,
            sph_mode: 0,
            // toon：**不使用**。PMX 里 flag=0 是本模型纹理表索引，-1 = なし。
            toon_flag: 0,
            toon: -1,
            memo: String::new(),
            faces: n_face,
        });
    }
    let tri_count = (pmx_faces.len() / 3) as i32;
    if pmx_materials.is_empty() {
        pmx_materials.push(PmxMaterial {
            name: "material_0".to_string(),
            name_en: "material_0".to_string(),
            diffuse: [1.0, 1.0, 1.0, 1.0],
            specular: [0.0; 3],
            shininess: 0.0,
            ambient: [0.5, 0.5, 0.5],
            flag: 0x0E | if opts.enable_edge { 0x10 } else { 0 },
            edge_color: [0.0, 0.0, 0.0, 1.0],
            edge_size: if opts.enable_edge { 1.0 } else { 0.0 },
            tex: -1,
            sph: -1,
            sph_mode: 0,
            toon_flag: 0,
            toon: -1,
            memo: String::new(),
            faces: tri_count,
        });
    } else {
        let cover: i32 = pmx_materials.iter().map(|m| m.faces).sum();
        if cover != tri_count {
            pmx_materials[0].faces += tri_count - cover;
        }
    }
    // PMX 材质的「面数」字段其实是**索引数**（每个三角面占 3 个）。
    for m in pmx_materials.iter_mut() {
        m.faces = m.faces.saturating_mul(3);
    }
    let noncontig_note = if noncontig > 0 {
        format!("（注意：{noncontig} 个材质的面区间不连续）")
    } else {
        String::new()
    };
    if tex.tex_dir.is_some() {
        log.log(
            format!(
                "材质：{} 个 · 关联到贴图 {} 个 · 拷贝贴图 {} 张{}",
                pmx_materials.len(),
                n_linked,
                tex.copied,
                noncontig_note
            ),
            None,
        );
    } else {
        log.log(
            format!(
                "材质：{} 个 · 关联到贴图 {} 个{}",
                pmx_materials.len(),
                n_linked,
                noncontig_note
            ),
            None,
        );
    }

    // ---- 表情（MORPHTARGETS → PMX 顶点表情）
    // 是位移增量，不是绝对坐标：只换轴 + 缩放，不能套带居中平移的 sp()。
    let sdir = |d: [f32; 3]| -> [f64; 3] {
        let t = xf3(v3_f64(d));
        [t[0] * scale, t[1] * scale, t[2] * scale]
    };
    let mut used_mo: HashSet<String> = HashSet::new();
    let mut pmx_morphs: Vec<PmxMorph> = Vec::new();
    for mop in &lod.morphs {
        let mut offs: Vec<MorphOffset> = Vec::new();
        for d in &mop.deltas {
            if d.vertex < 0 || d.vertex as usize >= pmx_verts.len() {
                continue;
            }
            if (d.pos[0] as f64).abs() + (d.pos[1] as f64).abs() + (d.pos[2] as f64).abs() < 1e-9 {
                continue;
            }
            let dp = sdir(d.pos);
            if dp[0].abs() + dp[1].abs() + dp[2].abs() < 1e-9 {
                continue;
            }
            offs.push(MorphOffset::Vertex {
                index: d.vertex as u32,
                value: [dp[0] as f32, dp[1] as f32, dp[2] as f32],
            });
        }
        if offs.is_empty() {
            continue;
        }
        let nm = unique_name(&mop.name, &mut used_mo);
        let name_en = if mop.name.is_empty() {
            nm.clone()
        } else {
            mop.name.clone()
        };
        pmx_morphs.push(PmxMorph {
            name: nm,
            name_en,
            panel: morph_panel(&mop.name),
            kind: 1,
            offsets: offs,
        });
    }
    log.log(format!("表情：{} 个（顶点表情）", pmx_morphs.len()), None);

    // ---- 表示枠 / 模型信息
    let mut frames: Vec<Frame> = Vec::new();
    if !pmx_bones.is_empty() {
        frames.push(Frame {
            name: "Root".to_string(),
            name_en: "Root".to_string(),
            special: 0,
            items: (0..pmx_bones.len()).map(|i| (0u8, i as i32)).collect(),
        });
    }
    if !pmx_morphs.is_empty() {
        frames.push(Frame {
            name: "表情".to_string(),
            name_en: "Exp".to_string(),
            special: 1,
            items: (0..pmx_morphs.len()).map(|i| (1u8, i as i32)).collect(),
        });
    }

    let stem = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let title = opts
        .name
        .as_deref()
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .or_else(|| {
            if uem.name.is_empty() {
                None
            } else {
                Some(uem.name.clone())
            }
        })
        .unwrap_or(stem);
    let comment = [
        format!("由 UEFormat(.uemodel) 转换：{base_name}"),
        format!(
            "UEFormat v{} · LOD[{}] {}",
            uem.version, lod_index, lod.name
        ),
        "骨骼/表情沿用原名称；英文骨名无法直接套用 MMD 日文标准动作数据".to_string(),
        "converted by uemodel2pmx.py".to_string(),
    ]
    .join("\r\n");

    let mut model = Model::new(&title);
    model.name = title.clone();
    model.name_en = title.clone();
    model.comment = comment.clone();
    model.comment_en = comment;
    model.vertices = pmx_verts;
    model.faces = pmx_faces;
    model.textures = std::mem::take(&mut tex.textures);
    model.materials = pmx_materials;
    model.bones = pmx_bones;
    model.morphs = pmx_morphs;
    model.frames = frames;
    model.add_uv = extra.len() as u8;

    if !opts.enable_edge {
        // 对应 Python 的 pmxio.strip_edges(model, force_double_sided=False)。
        for v in &mut model.vertices {
            v.edge = 0.0;
        }
        for m in &mut model.materials {
            m.flag &= !0x10;
            m.edge_size = 0.0;
            m.edge_color[3] = 0.0;
        }
    }
    if n_weights_dropped > 0 {
        log.log(
            format!(
                "提示：{} 条第 5 及以后的骨骼权重被丢弃（PMX 最多 4 根）",
                n_weights_dropped
            ),
            Some("info"),
        );
    }

    let stats = BuildStats {
        bytes: 0,
        vertices: model.vertices.len(),
        tris: model.faces.len() / 3,
        bones: model.bones.len(),
        materials: model.materials.len(),
        morphs: model.morphs.len(),
        textures: model.textures.len(),
        scale,
        lod: lod_index,
        height: (hi_y - lo_y) * scale,
        src_height: src_h,
        align_off,
        aligned: align_off != [0.0, 0.0, 0.0],
    };
    let meta = BuildMeta {
        tex_files: tex.tex_files,
        opaque_tex: tex.opaque_tex,
        stats,
        title,
    };
    Ok((model, meta))
}

/// uemodel → PMX 文件（对应 Python `convert`），返回统计（[`BuildStats::bytes`] 已填）。
///
/// 输出目录会自动创建，贴图拷到输出目录下的 `textures/`。Python 版的
/// `fbx_path` 可选 FBX 导出未移植。
pub fn convert(
    path: &Path,
    out_path: &Path,
    opts: &BuildOptions,
    log: &mut Logger<'_>,
) -> Result<BuildStats, Uemodel2PmxError> {
    let abs_out = abs_path(out_path);
    let out_dir = abs_out
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));
    fs::create_dir_all(&out_dir)?;
    let (model, meta) = build_model(path, opts, log, Some(&out_dir))?;
    let size = pmxio::write_pmx(&model, out_path)?;
    let mut st = meta.stats;
    st.bytes = size;
    let base = out_path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    log.log(
        format!(
            "已写出 {}（{:.2} MB）· 顶点 {} · 三角面 {} · 骨骼 {} · 材质 {} · 表情 {}",
            base,
            size as f64 / 1048576.0,
            st.vertices,
            st.tris,
            st.bones,
            st.materials,
            st.morphs
        ),
        Some("ok"),
    );
    Ok(st)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn morph_panel_matches_python_rules() {
        assert_eq!(morph_panel("BrowDown"), 1);
        assert_eq!(morph_panel("b_blink"), 1);
        assert_eq!(morph_panel("mayu_upper"), 1);
        assert_eq!(morph_panel("eyeBlinkLeft"), 2);
        assert_eq!(morph_panel("e_smile"), 2);
        assert_eq!(morph_panel("hitomi_big"), 2);
        assert_eq!(morph_panel("mouth_a"), 3);
        assert_eq!(morph_panel("L_smile"), 3);
        assert_eq!(morph_panel("aa"), 3);
        assert_eq!(morph_panel("tooth_upper"), 3);
        assert_eq!(morph_panel("other"), 4);
        assert_eq!(morph_panel(""), 4);
    }

    #[test]
    fn unique_name_appends_numeric_suffix() {
        let mut used = HashSet::new();
        assert_eq!(unique_name("head", &mut used), "head");
        assert_eq!(unique_name("head", &mut used), "head_1");
        assert_eq!(unique_name("head", &mut used), "head_2");
        assert_eq!(unique_name("  ", &mut used), "bone");
        assert_eq!(unique_name("", &mut used), "bone_1");
    }

    #[test]
    fn bone_tokens_and_alias_match_documented_examples() {
        assert_eq!(bone_tokens("clavicle_l_adjust"), vec!["clavicle", "l"]);
        assert_eq!(bone_tokens("spine_01_adjust"), vec!["spine"]);
        assert_eq!(bone_tokens("Bip001-L-Clavicle"), vec!["clavicle", "l"]);
        assert_eq!(bone_tokens("neck_01_adjust"), vec!["neck"]);
        assert_eq!(bone_tokens("head_adjust"), vec!["head"]);
        assert_eq!(bone_tokens("l_clavicle"), vec!["clavicle", "l"]);
        assert_eq!(norm_bone("clavicle_l_adjust"), "claviclel");
        assert_eq!(norm_bone("adjust_clavicle_l"), "claviclel");
        // 全名归一化保留 Bip 编号，与全名/去前后缀级区分开。
        assert_eq!(norm_bone("Bip001-L-Clavicle"), "bip001lclavicle");
        assert_eq!(strip_ns("ns:sub:Bone"), "Bone");
        assert_eq!(strip_ns("ns|Bone"), "Bone");
        assert_eq!(strip_ns("ns/Bone"), "Bone");
        let al = bone_alias("1_head");
        assert!(al.contains(&"head".to_string()));
        assert!(al.contains(&norm_bone("1_head")));
        let al2 = bone_alias("ns:clavicle_l_adjust");
        assert!(al2.contains(&"claviclel".to_string()));
    }

    #[test]
    fn scale_mode_parse_matches_python_cli_choices() {
        assert_eq!(ScaleMode::parse("fixed").unwrap(), ScaleMode::Fixed);
        assert_eq!(ScaleMode::parse("auto").unwrap(), ScaleMode::Fixed);
        assert_eq!(ScaleMode::parse("").unwrap(), ScaleMode::Fixed);
        assert_eq!(ScaleMode::parse("mmd").unwrap(), ScaleMode::Mmd);
        assert_eq!(ScaleMode::parse("0.25").unwrap(), ScaleMode::Factor(0.25));
        assert!(ScaleMode::parse("abc").is_err());
    }

    #[test]
    fn material_json_and_texture_lookup() {
        let dir = std::env::temp_dir().join(format!(
            "vrmify_ue_mat_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let json = r#"{"Textures":{"MainTex":"/Game/Tex/T_Head.T_Head"},"Parameters":{"Colors":{"BaseColorTint":{"R":0.8,"G":"0.5","B":1}},"BlendMode":"Translucent","IsTranslucent":true}}"#;
        fs::write(dir.join("MI_Head.json"), format!("\u{feff}{json}")).unwrap();
        fs::write(dir.join("T_Head.png"), b"not-a-real-png").unwrap();
        let mat = UeMaterial {
            name: "MI_Head".to_string(),
            path: "/Game/Mats/MI_Head".to_string(),
            first_index: 0,
            num_faces: 0,
        };
        let idx = FolderIndex::new(&dir);
        let jp = find_material_json(&dir, &idx, &mat).unwrap();
        assert_eq!(jp.file_name().unwrap(), "MI_Head.json");
        let info = read_material_json(&jp);
        assert_eq!(info.tex, "T_Head");
        assert_eq!(info.color, Some([0.8, 0.5, 1.0, 1.0]));
        assert_eq!(info.blend, Some(Value::String("Translucent".to_string())));
        assert!(info.translucent);
        let tex = find_material_texture(&dir, &mat, Some(&idx)).unwrap();
        assert_eq!(tex.file_name().unwrap(), "T_Head.png");
        // 大小写不敏感：小写 json / 大写 PNG 也能找到。
        let mat_lower = UeMaterial {
            name: "mi_head".to_string(),
            path: String::new(),
            first_index: 0,
            num_faces: 0,
        };
        assert!(find_material_json(&dir, &idx, &mat_lower).is_some());
        // 读坏 JSON 返回默认值。
        fs::write(dir.join("bad.json"), b"{not json").unwrap();
        assert_eq!(
            read_material_json(&dir.join("bad.json")),
            MaterialJson::default()
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
