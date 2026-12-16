//! `psk2pmx` —— PSK / PSKX（Unreal ActorX）→ MMD PMX 2.0，移植自
//! `convert/psk2pmx.py`。
//!
//! ## 坐标
//!
//! 实测 PSK 是「`+X` 左手、`-Y` 正面、`+Z` 上方」的右手系；PMX 是「`+X` 左手、
//! `-Z` 正面、`+Y` 上方」的左手系。因此换轴只是把 Y / Z 对调：
//!
//! ```text
//! (x, y, z)_psk → (x, z, y)_pmx     行列式 = -1，是一次反射
//! ```
//!
//! 反射会翻转几何绕序，所以 `flip_winding = auto` 时若无法线数据，默认按反转
//! 处理；有法线时用 `pmxio::detect_winding` 在变换后的数据上投票决定。
//!
//! ## 其他语义
//!
//! * 一个 wedge 对应一个 PMX 顶点（UV / 材质分流都在 wedge 上）。
//! * 权重按 **point** 索引，转换时按 wedge 的 `point_index` 去查，最多取权重最大的
//!   4 根骨骼归一化后写成 BDEF1 / BDEF2 / BDEF4。
//! * 表情（MRPHINFO / MRPHDATA）的位移按 point 索引，摊到该点对应的所有 wedge 上。
//! * Bip001 这套 3dsMax Biped 命名默认转成 MMD 标准日文骨名，英文原名保留在
//!   `name_en`；再按腿骨链补标准的足 IK / つま先 IK。
//! * 材质按材质名在源目录（含 Textures 子目录）里找贴图；贴图一律不用 toon。
//! * `out_dir = None` 时不拷贝贴图、不写盘，只在 [`BuildMeta`] 里返回源贴图路径表
//!   `tex_files` 与需按不透明处理的贴图索引 `opaque_tex`。
//!
//! ## 与 Python 版的差异
//!
//! * Python 的 dict 返回值改成强类型 [`Model`]、[`BuildMeta`]、[`BuildStats`]；
//!   入口参数从一串关键字参数改成 [`BuildOptions`]。
//! * Python 版的 `fbx_path` 可选 FBX 导出没有移植（Rust 侧尚无 `fbxout`），
//!   `convert()` 只在写出 PMX 后提示同目录同名 `.psk` 锚点冲突。
//! * 浮点中间计算用 f64，写入强类型 [`Model`] 时转 f32，与 Python 写 PMX 的
//!   单精度落盘一致。
//! * 贴图索引 / 不透明贴图集合用 `BTreeMap` / `BTreeSet`，语义与 Python dict / set 相同。

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use regex::Regex;

use crate::logging::Logger;
use vrmify_formats::imgio;
use vrmify_formats::model::{
    Bone as PmxBone, Frame, Ik, IkLink, Material as PmxMaterial, Model, Morph as PmxMorph,
    MorphOffset, Tail, Vertex,
};
use vrmify_formats::pmxio;
use vrmify_formats::pskio::{self, Psk};

/// psk → PMX 转换错误。
#[derive(Debug, thiserror::Error)]
pub enum Psk2PmxError {
    /// 输入模型或参数不符合预期。
    #[error("{0}")]
    Format(String),
    /// 写 PMX 失败。
    #[error(transparent)]
    Pmx(#[from] pmxio::PmxError),
    /// 文件系统读写失败。
    #[error("读取失败：{0}")]
    Io(#[from] std::io::Error),
}

/// 缩放模式（对应 Python `scale_mode`）。
#[derive(Clone, Debug, PartialEq)]
pub enum ScaleMode {
    /// 把包围盒顶端归一到 20 MMD 单位高；Python 的 `"mmd"` / `"auto"` / `None`。
    Mmd,
    /// 保持源尺寸；Python 的 `"raw"` / `"none"` / `1` / `1.0`。
    Raw,
    /// 显式倍率（Python 里传数字）。
    Factor(f64),
}

impl Default for ScaleMode {
    fn default() -> Self {
        ScaleMode::Mmd
    }
}

impl ScaleMode {
    /// 解析 Python CLI 的 `--scale` 字符串：`mmd` / `auto` / `raw` / `none` / 数字。
    pub fn parse(s: &str) -> Result<Self, Psk2PmxError> {
        match s {
            "mmd" | "auto" => Ok(ScaleMode::Mmd),
            "raw" | "none" => Ok(ScaleMode::Raw),
            other => other
                .trim()
                .parse::<f64>()
                .map(ScaleMode::Factor)
                .map_err(|_| Psk2PmxError::Format(format!("无效的缩放倍率：{other:?}"))),
        }
    }
}

impl std::str::FromStr for ScaleMode {
    type Err = Psk2PmxError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        ScaleMode::parse(s)
    }
}

/// 三角形绕序策略（对应 Python `flip_winding`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlipWinding {
    /// 有法线时用 `pmxio::detect_winding` 自动投票；没有法线时按反射默认反转
    /// （Python 的 `"auto"` / `None` / `""`）。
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
    /// 缩放模式，默认 [`ScaleMode::Mmd`]。
    pub scale_mode: ScaleMode,
    /// 模型标题；None 或空串时用文件名（去扩展名）。
    pub name: Option<String>,
    /// 是否开启 MMD 轮廓线。
    pub enable_edge: bool,
    /// 是否强制材质双面。
    pub force_double_sided: bool,
    /// 是否关联 / 拷贝贴图。
    pub textures: bool,
    /// 是否把附加 UV（最多 4 套）写进 PMX 追加 UV。
    pub keep_add_uv: bool,
    /// 拷贝贴图时是否去掉 alpha（UE 贴图的 alpha 多是数据遮罩）。
    pub remove_alpha: bool,
    /// 三角形绕序策略。
    pub flip_winding: FlipWinding,
    /// 是否按包围盒居中（x/z 取中心、y 脚底归零）。
    pub center: bool,
    /// 是否把 Bip001 骨名转成 MMD 标准日文名。
    pub jp_bones: bool,
    /// 是否按腿骨链补标准的足 IK / つま先 IK 骨。
    pub make_ik: bool,
    /// 是否导出顶点表情。
    pub export_morphs: bool,
}

impl Default for BuildOptions {
    fn default() -> Self {
        BuildOptions {
            scale_mode: ScaleMode::Mmd,
            name: None,
            enable_edge: false,
            force_double_sided: false,
            textures: true,
            keep_add_uv: true,
            remove_alpha: true,
            flip_winding: FlipWinding::Auto,
            center: true,
            jp_bones: true,
            make_ik: true,
            export_morphs: true,
        }
    }
}

/// 转换统计（对应 Python `meta["stats"]` / `convert()` 返回的 dict）。
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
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
}

/// `build_model` 的元数据（对应 Python 返回的 meta dict）。
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct BuildMeta {
    /// PMX 贴图索引 → 源贴图路径。
    pub tex_files: BTreeMap<i32, PathBuf>,
    /// 需要按不透明处理的贴图索引（`remove_alpha` 打开时就是全部关联上的贴图）。
    pub opaque_tex: BTreeSet<i32>,
    pub stats: BuildStats,
    pub title: String,
}

// ------------------------------------------------------------------ 骨名映射 --

/// Bip001（3dsMax Biped）→ MMD 标准骨名。映射不到的保留原名。
const BONE_JP: &[(&str, &str)] = &[
    ("Root", "全ての親"),
    ("Bip001", "グルーブ"),
    ("Bip001Pelvis", "センター"),
    ("Bip001Spine", "上半身"),
    ("Bip001Spine1", "上半身1"),
    ("Bip001Spine2", "上半身2"),
    ("Bip001Neck", "首"),
    ("Bip001Head", "頭"),
    ("Bip001LClavicle", "左肩"),
    ("Bip001RClavicle", "右肩"),
    ("Bip001LUpperArm", "左腕"),
    ("Bip001RUpperArm", "右腕"),
    ("Bip001LForearm", "左ひじ"),
    ("Bip001RForearm", "右ひじ"),
    ("Bip001LHand", "左手首"),
    ("Bip001RHand", "右手首"),
    ("Bip001LThigh", "左足"),
    ("Bip001RThigh", "右足"),
    ("Bip001LCalf", "左ひざ"),
    ("Bip001RCalf", "右ひざ"),
    ("Bip001LFoot", "左足首"),
    ("Bip001RFoot", "右足首"),
    ("Bip001LToe0", "左つま先"),
    ("Bip001RToe0", "右つま先"),
];

/// 手指名：拇指从 ０ 起，其余手指从 １ 起（MMD 标准骨名的惯例）。
const FINGER_JP: [&str; 5] = ["親指", "人指", "中指", "薬指", "小指"];
const FW: [&str; 6] = ["０", "１", "２", "３", "４", "５"];

static FINGER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^Bip001([LR])Finger(\d)(\d?)$").unwrap());

fn side_jp(side: &str) -> Option<&'static str> {
    match side {
        "L" => Some("左"),
        "R" => Some("右"),
        _ => None,
    }
}

/// 单根 PSK 骨骼名 → MMD 日文名；没有对应条目就返回 None（保留原名）。
pub fn bone_jp(name: &str) -> Option<String> {
    if let Some((_, jp)) = BONE_JP.iter().find(|(k, _)| *k == name) {
        return Some((*jp).to_string());
    }
    let cap = FINGER_RE.captures(name)?;
    let side = cap.get(1).unwrap().as_str();
    let finger: usize = cap.get(2).unwrap().as_str().parse().ok()?;
    let seg = cap.get(3).map(|m| m.as_str()).unwrap_or("");
    if finger >= FINGER_JP.len() {
        return None;
    }
    let base = if finger == 0 { 0 } else { 1 };
    let seg_num: usize = if seg.is_empty() { 0 } else { seg.parse().ok()? };
    let idx = base + seg_num;
    if idx < FW.len() {
        let s = side_jp(side)?;
        return Some(format!("{}{}{}", s, FINGER_JP[finger], FW[idx]));
    }
    None
}

/// PMX 表情面板：1=眉 2=目 3=口 4=その他（只影响 MMD 里的分组）。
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

/// 生成在当前集合里唯一的名称（与 Python `_uniq` 一致：先 trim，空名用 `bone`）。
pub fn unique_name(name: &str, used: &mut HashSet<String>) -> String {
    let trimmed = name.trim();
    let base = if trimmed.is_empty() { "bone" } else { trimmed };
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

// ------------------------------------------------------------------ 小工具 --

const TEX_EXT: [&str; 6] = [".png", ".bmp", ".tga", ".jpg", ".jpeg", ".dds"];

/// 与 Python `os.path.splitext` 等价的文件名拆分（返回 `(stem, ext)`，ext 带前导点）。
fn split_ext(name: &str) -> (&str, &str) {
    let Some(dot) = name.rfind('.') else {
        return (name, "");
    };
    if dot == 0 {
        return (name, "");
    }
    if name[..dot].chars().all(|c| c == '.') {
        return (name, "");
    }
    (&name[..dot], &name[dot..])
}

fn is_tex_ext(ext_lower: &str) -> bool {
    TEX_EXT.iter().any(|e| *e == ext_lower)
}

/// `std::path::absolute` 的薄封装（Python `os.path.abspath`）。
fn abs_path(p: &Path) -> PathBuf {
    std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf())
}

/// `[f32; 3]` → `[f64; 3]`（Python 的 float 是 f64）。
fn v3_to_f64(v: [f32; 3]) -> [f64; 3] {
    [v[0] as f64, v[1] as f64, v[2] as f64]
}

/// PSK 换轴：`(x, y, z)_psk → (x, z, y)_pmx`（一次反射）。
fn xf(p: [f64; 3]) -> [f64; 3] {
    [p[0], p[2], p[1]]
}

/// 按材质名在同目录（含 Textures 子目录）找贴图文件，返回路径或 None。
///
/// 候选名依次是：材质名本身、去掉 `MI_` / `M_` 前缀、上述每个名字再加
/// `_D` / `_Diffuse` / `_BaseColor` / `_Albedo` / `_d` / `_C` 后缀。
/// 大小写不敏感地比较文件名（不含扩展名）。
pub fn find_texture(folder: &Path, mat_name: &str) -> Option<PathBuf> {
    let mut cands: Vec<String> = vec![mat_name.to_string()];
    if let Some(rest) = mat_name.strip_prefix("MI_") {
        cands.push(rest.to_string());
    }
    if let Some(rest) = mat_name.strip_prefix("M_") {
        cands.push(rest.to_string());
    }
    let initial = cands.clone();
    for base in &initial {
        for suf in ["_D", "_Diffuse", "_BaseColor", "_Albedo", "_d", "_C"] {
            cands.push(format!("{base}{suf}"));
        }
    }

    let mut dirs: Vec<PathBuf> = vec![folder.to_path_buf()];
    for sub in ["Textures", "textures", "Texture"] {
        let d = folder.join(sub);
        if d.is_dir() {
            dirs.push(d);
        }
    }
    if let Some(parent) = folder.parent() {
        for sub in ["Textures", "textures"] {
            let d = parent.join(sub);
            if d.is_dir() {
                dirs.push(d);
            }
        }
    }

    // 按目录顺序收集文件；同一目录内同名（忽略大小写）只保留第一个。
    let mut entries: Vec<(PathBuf, String, String)> = Vec::new();
    let mut seen: HashSet<(PathBuf, String)> = HashSet::new();
    for d in &dirs {
        let Ok(rd) = fs::read_dir(d) else { continue };
        for ent in rd.flatten() {
            let fname = ent.file_name();
            let Some(f) = fname.to_str() else { continue };
            let (st, ext) = split_ext(f);
            if !is_tex_ext(&ext.to_lowercase()) {
                continue;
            }
            let stem_lower = st.to_lowercase();
            let key = (d.clone(), stem_lower.clone());
            if seen.insert(key) {
                entries.push((d.clone(), stem_lower, f.to_string()));
            }
        }
    }

    for base in &cands {
        if base.is_empty() {
            continue;
        }
        let want = base.to_lowercase();
        for (d, st, f) in &entries {
            if *st == want {
                return Some(d.join(f));
            }
        }
    }
    None
}

/// 去掉 PMX 的黑色轮廓线（对应 Python `pmxio.strip_edges(..., force_double_sided=False)`）。
fn strip_edges(model: &mut Model) {
    for v in &mut model.vertices {
        v.edge = 0.0;
    }
    for m in &mut model.materials {
        m.flag &= !0x10;
        m.edge_size = 0.0;
        m.edge_color[3] = 0.0;
    }
}

/// 骨骼映射完成后、写 PMX 前的中间结构（还需要 `_kids` 来算尾位置）。
struct BuildingBone {
    name: String,
    name_en: String,
    pos: [f64; 3],
    parent: i32,
    kids: Vec<usize>,
}

fn find_bone(bones: &[PmxBone], name: &str) -> i32 {
    for (i, b) in bones.iter().enumerate() {
        if b.name == name {
            return i as i32;
        }
    }
    -1
}

/// 提示 `.psk` / `.pskx` 同名冲突（PmxEditor 的「アンカーデータ」误读）。
fn warn_anchor_collision(out_path: &Path, log: &mut Logger<'_>) {
    let abs_out = abs_path(out_path);
    let d = abs_out
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));
    let base = abs_out
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let stem = split_ext(&base).0;
    let clash: Vec<String> = ["psk", "pskx"]
        .iter()
        .filter_map(|ext| {
            let f = format!("{stem}.{ext}");
            if d.join(&f).is_file() {
                Some(f)
            } else {
                None
            }
        })
        .collect();
    if clash.is_empty() {
        return;
    }
    log.log(
        format!(
            "提示：同一目录下有同名的 {}。PmxEditor 打开此 PMX 时会尝试将其作为\
「アンカーデータ」（锚点 / 权重数据）加载，并提示\
「アンカーデータの読み込みに失敗しました。」，点击确定即可，不影响模型。\
如需避免，可移动或重命名 PMX，或在 PmxEditor 中关闭\
[ファイル]→[アンカーデータの自動読み込み／保存]。",
            clash.join(" / ")
        ),
        Some("warn"),
    );
}

// --------------------------------------------------------------------- 主体 --

/// PSK / PSKX → 内存 PMX 模型与元数据（对应 Python `build_model`）。
///
/// `out_dir = None` 时不拷贝贴图、不写盘，返回源贴图路径表（[`BuildMeta::tex_files`]）
/// 与需按不透明处理的贴图索引（[`BuildMeta::opaque_tex`]）；`out_dir` 非空时把贴图
/// 拷入 `out_dir/textures/`。
pub fn build_model(
    path: &Path,
    opts: &BuildOptions,
    log: &mut Logger<'_>,
    out_dir: Option<&Path>,
) -> Result<(Model, BuildMeta), Psk2PmxError> {
    let m: Psk = pskio::read_psk(path)?;
    let kind = if m.face32 { "PSKX" } else { "PSK" };
    let base_name = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    log.log(
        format!(
            "读取 {}：顶点 {} · 楔 {} · 三角面 {} · 材质 {} · 骨骼 {} · 权重 {}",
            kind,
            m.points.len(),
            m.wedges.len(),
            m.faces.len(),
            m.materials.len(),
            m.bones.len(),
            m.weights.len()
        ),
        None,
    );
    if m.points.is_empty() || m.wedges.is_empty() {
        return Err(Psk2PmxError::Format(
            "此文件中没有网格数据（PNTS / VTXW 为空）".to_string(),
        ));
    }
    if m.faces.is_empty() {
        return Err(Psk2PmxError::Format(
            "此文件中没有面数据（FACE 块为空）".to_string(),
        ));
    }
    log.log(
        format!(
            "表情 {} 个 · 附加 UV {} 套 · {}",
            m.morphs.len(),
            m.extra_uvs.len(),
            if m.normals.is_empty() {
                "不含法线（将自动计算）"
            } else {
                "含法线"
            }
        ),
        None,
    );

    // ---- 顶点：一个 wedge 对应一个 PMX 顶点（UV / 材质分流都在 wedge 上）
    let n_wedge = m.wedges.len();
    let n_point = m.points.len();
    let mut raw_pos: Vec<[f64; 3]> = Vec::with_capacity(n_wedge);
    let mut bad_wedge = 0usize;
    for w in &m.wedges {
        let mut pi = w.point_index as usize;
        if pi >= n_point {
            pi = 0;
            bad_wedge += 1;
        }
        raw_pos.push(v3_to_f64(m.points[pi]));
    }
    if bad_wedge > 0 {
        log.log(
            format!("网格：{bad_wedge} 个楔的点索引越界，已改用第 0 个点"),
            Some("warn"),
        );
    }

    let pts: Vec<[f64; 3]> = raw_pos.iter().map(|p| xf(*p)).collect();
    let (lo_y, hi_y) = if pts.is_empty() {
        (0.0, 1.0)
    } else {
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
    };

    let scale = match opts.scale_mode {
        ScaleMode::Mmd => {
            let mut s = 20.0 / hi_y.max(1e-6);
            if hi_y <= 0.0 {
                s = 20.0 / lo_y.abs().max(1e-6);
            }
            log.log(
                format!(
                    "缩放：源高 {:.2} 单位 × {:.6} → {:.2}（MMD 标准身高 20）",
                    hi_y,
                    s,
                    hi_y * s
                ),
                None,
            );
            s
        }
        ScaleMode::Raw => {
            log.log(
                format!("缩放：保持源尺寸（scale=1.0），源高 {:.2} 单位", hi_y),
                None,
            );
            1.0
        }
        ScaleMode::Factor(f) => {
            log.log(
                format!("缩放：源高 {:.2} 单位 × {:.6} → {:.2}", hi_y, f, hi_y * f),
                None,
            );
            f
        }
    };

    let off = if opts.center && !pts.is_empty() {
        let minx = pts.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min);
        let maxx = pts.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max);
        let minz = pts.iter().map(|p| p[2]).fold(f64::INFINITY, f64::min);
        let maxz = pts.iter().map(|p| p[2]).fold(f64::NEG_INFINITY, f64::max);
        let o = [
            -(minx + maxx) * 0.5 * scale,
            -lo_y * scale,
            -(minz + maxz) * 0.5 * scale,
        ];
        log.log(
            format!("居中：偏移 ({:.3}, {:.3}, {:.3})", o[0], o[1], o[2]),
            Some("info"),
        );
        o
    } else {
        [0.0, 0.0, 0.0]
    };

    let sp = |p: [f64; 3]| -> [f64; 3] {
        let t = xf(p);
        [
            t[0] * scale + off[0],
            t[1] * scale + off[1],
            t[2] * scale + off[2],
        ]
    };
    // 源位移 → PMX 位移（只换轴 + 缩放，不带平移）。
    let sdir = |d: [f64; 3]| -> [f64; 3] {
        let t = xf(d);
        [t[0] * scale, t[1] * scale, t[2] * scale]
    };

    // ---- 骨骼世界坐标
    let (_wrot, wpos) = pskio::bone_world(&m);
    let bone_pos: Vec<[f64; 3]> = wpos.iter().map(|p| sp([p[0], p[1], p[2]])).collect();
    let n_src = m.bones.len();

    // ---- 骨骼顺序：DFS，保证父在子前面
    let mut kids: Vec<Vec<usize>> = vec![Vec::new(); n_src];
    let mut roots: Vec<usize> = Vec::new();
    for (i, b) in m.bones.iter().enumerate() {
        let p = b.parent_index;
        if p >= 0 && (p as usize) < n_src && p as usize != i {
            kids[p as usize].push(i);
        } else {
            roots.push(i);
        }
    }
    let mut order: Vec<usize> = Vec::with_capacity(n_src);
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
            *s = true;
            order.push(i);
        }
    }

    // 源骨骼下标 → PMX 骨骼下标；所有源骨骼都会出现在 order 里。
    let mut slot: Vec<usize> = vec![usize::MAX; n_src];
    for (k, &bi) in order.iter().enumerate() {
        slot[bi] = k;
    }

    let mut used: HashSet<String> = HashSet::new();
    let mut n_renamed = 0usize;
    let mut building: Vec<BuildingBone> = Vec::with_capacity(n_src);
    for &src in &order {
        let b = &m.bones[src];
        let jp = if opts.jp_bones {
            bone_jp(&b.name)
        } else {
            None
        };
        let main_name = match &jp {
            Some(j) => j.clone(),
            None => b.name.clone(),
        };
        if jp.is_some() {
            n_renamed += 1;
        }
        let p = b.parent_index;
        let parent = if p >= 0 && (p as usize) < n_src {
            slot[p as usize] as i32
        } else {
            -1
        };
        building.push(BuildingBone {
            name: unique_name(&main_name, &mut used),
            name_en: if b.name.is_empty() {
                "bone".to_string()
            } else {
                b.name.clone()
            },
            pos: bone_pos[src],
            parent,
            kids: Vec::new(),
        });
    }
    for &src in &order {
        let b = &m.bones[src];
        let p = b.parent_index;
        if p >= 0 && (p as usize) < n_src {
            let parent_slot = slot[p as usize];
            let child_slot = slot[src];
            if parent_slot != child_slot {
                building[parent_slot].kids.push(child_slot);
            }
        }
    }

    let mut pmx_bones: Vec<PmxBone> = Vec::with_capacity(building.len());
    for bk in &building {
        let mut flag: u16 = 0x0002 | 0x0004 | 0x0008 | 0x0010; // 可旋转/可移动/可显示/可操作
        let (tail_kind, tail) = if !bk.kids.is_empty() {
            flag |= 0x0001; // 尾 = 骨骼（取第一个子骨骼）
            (1u8, Tail::Bone(bk.kids[0] as i32))
        } else if bk.parent >= 0 && (bk.parent as usize) < building.len() {
            let pp = &building[bk.parent as usize];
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
            (0u8, Tail::Offset([u[0] as f32, u[1] as f32, u[2] as f32]))
        } else {
            (0u8, Tail::Offset([0.0, 1.0, 0.0]))
        };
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
    let bones_suffix = if opts.jp_bones {
        format!("（其中 {n_renamed} 根改为 MMD 标准日文名，原英文名保留在英文名中）")
    } else {
        String::new()
    };
    log.log(
        format!("骨骼：{} 根{}", pmx_bones.len(), bones_suffix),
        None,
    );

    // ---- 足 IK（MMD 摆姿势几乎必用；源骨架没有，这里补标准的一套）
    let mut ik_made = 0usize;
    if opts.make_ik {
        let ground_y = if raw_pos.is_empty() {
            0.0
        } else {
            raw_pos
                .iter()
                .map(|p| sp(*p)[1])
                .fold(f64::INFINITY, f64::min)
        };
        let center_i = find_bone(&pmx_bones, "センター");
        for (side, s) in [("左", "L"), ("右", "R")] {
            let i_ankle = find_bone(&pmx_bones, &format!("{side}足首"));
            let i_knee = find_bone(&pmx_bones, &format!("{side}ひざ"));
            let i_leg = find_bone(&pmx_bones, &format!("{side}足"));
            let i_toe = find_bone(&pmx_bones, &format!("{side}つま先"));
            if i_ankle < 0 || i_knee < 0 || i_leg < 0 {
                continue;
            }
            let ankle = pmx_bones[i_ankle as usize].pos;
            let i_legik = pmx_bones.len() as i32;
            pmx_bones.push(PmxBone {
                name: unique_name(&format!("{side}足ＩＫ"), &mut used),
                name_en: format!("LegIK_{s}"),
                pos: [ankle[0], ground_y as f32, ankle[2]],
                parent: if center_i >= 0 { center_i } else { 0 },
                layer: 0,
                flag: 0x0002 | 0x0004 | 0x0008 | 0x0010 | 0x0020,
                tail_kind: 0,
                tail: Tail::Offset([0.0, 1.0, 0.0]),
                inherit_rot: None,
                inherit_mov: None,
                fixed_axis: None,
                local_axis: None,
                external: None,
                ik: Some(Ik {
                    target: i_ankle,
                    iterations: 40,
                    limit_angle: 1.0,
                    links: vec![
                        IkLink {
                            bone: i_knee,
                            min: None,
                            max: None,
                        },
                        IkLink {
                            bone: i_leg,
                            min: None,
                            max: None,
                        },
                    ],
                }),
            });
            ik_made += 1;
            if i_toe >= 0 {
                let toe = pmx_bones[i_toe as usize].pos;
                pmx_bones.push(PmxBone {
                    name: unique_name(&format!("{side}つま先ＩＫ"), &mut used),
                    name_en: format!("ToeIK_{s}"),
                    pos: [toe[0], ground_y as f32, toe[2]],
                    parent: i_legik,
                    layer: 0,
                    flag: 0x0002 | 0x0004 | 0x0008 | 0x0010 | 0x0020,
                    tail_kind: 0,
                    tail: Tail::Offset([0.0, 1.0, 0.0]),
                    inherit_rot: None,
                    inherit_mov: None,
                    fixed_axis: None,
                    local_axis: None,
                    external: None,
                    ik: Some(Ik {
                        target: i_toe,
                        iterations: 3,
                        limit_angle: 1.0,
                        links: vec![IkLink {
                            bone: i_ankle,
                            min: None,
                            max: None,
                        }],
                    }),
                });
                ik_made += 1;
            }
        }
        if ik_made > 0 {
            log.log(
                format!("足 IK：已补充 {ik_made} 根（足ＩＫ / つま先ＩＫ，父骨骼 センター）"),
                Some("info"),
            );
        } else {
            log.log(
                "足 IK：源骨架中没有完整的腿部骨链，未补充 IK 骨",
                Some("info"),
            );
        }
    }

    // ---- 面：按材质排序，保证 PMX 材质吃连续的面段
    let nmats = m.materials.len().max(1);
    let mut tri: Vec<(usize, usize, usize, usize)> = Vec::new();
    for f in &m.faces {
        let i0 = f.indices[0] as usize;
        let i1 = f.indices[1] as usize;
        let i2 = f.indices[2] as usize;
        if i0 >= n_wedge || i1 >= n_wedge || i2 >= n_wedge {
            continue;
        }
        let mut mi = f.material_index as usize;
        if mi >= nmats {
            mi = 0;
        }
        tri.push((mi, i0, i1, i2));
    }
    tri.sort_by_key(|t| t.0);

    // ---- 绕序自动判定（用变换后的数据投票；缩放/平移不影响手性）
    let pos_t: Vec<[f64; 3]> = raw_pos.iter().map(|p| sp(*p)).collect();
    let mut nrm_t: Vec<[f64; 3]> = Vec::new();
    if !m.normals.is_empty() && m.normals.len() == n_point {
        nrm_t.reserve(n_wedge);
        for w in &m.wedges {
            let pi = w.point_index as usize;
            let n = if pi < m.normals.len() {
                v3_to_f64(m.normals[pi])
            } else {
                [0.0, 0.0, 1.0]
            };
            let t = xf(n);
            let mut ln = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
            if ln == 0.0 {
                ln = 1.0;
            }
            nrm_t.push([t[0] / ln, t[1] / ln, t[2] / ln]);
        }
    }
    let mut face_idx: Vec<u32> = Vec::with_capacity(tri.len() * 3);
    for &(_, a, b, c) in &tri {
        face_idx.extend([a as u32, b as u32, c as u32]);
    }
    let need_flip = match opts.flip_winding {
        FlipWinding::Auto => {
            if !nrm_t.is_empty() {
                let (nf, ag, dis) =
                    pmxio::detect_winding(&pos_t, &nrm_t, &face_idx, 4000, [1.0, 1.0, 1.0], 1.0);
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
            } else {
                log.log(
                    "绕序：缺少法线数据，按坐标轴反射统一反转（保持正面朝外）",
                    Some("info"),
                );
                true
            }
        }
        FlipWinding::Keep => false,
        FlipWinding::Flip => true,
    };

    let mut pmx_faces: Vec<u32> = Vec::with_capacity(tri.len() * 3);
    for &(_, a, b, c) in &tri {
        if need_flip {
            pmx_faces.extend([c as u32, b as u32, a as u32]);
        } else {
            pmx_faces.extend([a as u32, b as u32, c as u32]);
        }
    }

    // ---- 权重：RAWWEIGHTS 是按「点」索引的，楔要按 point_index 去查
    let mut per_point: Vec<Vec<(i32, f64)>> = vec![Vec::new(); n_point];
    for &(w, pi, bi) in &m.weights {
        if pi >= 0 && (pi as usize) < n_point {
            per_point[pi as usize].push((bi, w as f64));
        }
    }

    let mut n_dropped = 0usize;
    let mut no_weight = 0usize;
    let mut pmx_verts: Vec<Vertex> = Vec::with_capacity(n_wedge);
    let n_add = if opts.keep_add_uv {
        m.extra_uvs.len().min(4)
    } else {
        0
    };
    for (wi, w) in m.wedges.iter().enumerate() {
        let pi = w.point_index as usize;
        let p = if pi < n_point {
            sp(v3_to_f64(m.points[pi]))
        } else {
            sp([0.0, 0.0, 0.0])
        };
        let n = if !nrm_t.is_empty() {
            nrm_t[wi]
        } else {
            [0.0, 0.0, 1.0]
        };
        let mut wl: Vec<(i32, f64)> = if pi < n_point {
            per_point[pi]
                .iter()
                .filter(|(_, wt)| *wt > 1e-6)
                .copied()
                .collect()
        } else {
            Vec::new()
        };
        if wl.len() > 4 {
            n_dropped += wl.len() - 4;
            wl.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            wl.truncate(4);
        }
        wl.retain(|(b, _)| *b >= 0 && (*b as usize) < n_src);
        if wl.is_empty() {
            no_weight += 1;
            wl.push((0, 1.0));
        }
        let tot: f64 = wl.iter().map(|(_, wt)| *wt).sum();
        let tot = if tot == 0.0 { 1.0 } else { tot };
        let wl: Vec<(i32, f64)> = wl
            .into_iter()
            .map(|(b, wt)| (slot[b as usize] as i32, wt / tot))
            .collect();
        let (wtype, wbones, wweights): (u8, Vec<i32>, Vec<f32>) = if wl.len() == 1 {
            (0, vec![wl[0].0], Vec::new())
        } else if wl.len() == 2 {
            (1, vec![wl[0].0, wl[1].0], vec![wl[0].1 as f32])
        } else {
            let mut wb: Vec<i32> = Vec::with_capacity(4);
            let mut ww: Vec<f32> = Vec::with_capacity(4);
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
        };
        let mut add: Vec<[f32; 4]> = Vec::with_capacity(n_add);
        for k in 0..n_add {
            let st = &m.extra_uvs[k];
            let uv = if wi < st.len() { st[wi] } else { (0.0, 0.0) };
            add.push([uv.0, uv.1, 0.0, 0.0]);
        }
        pmx_verts.push(Vertex {
            pos: [p[0] as f32, p[1] as f32, p[2] as f32],
            normal: [n[0] as f32, n[1] as f32, n[2] as f32],
            uv: [w.u, w.v],
            add_uv: add,
            wtype,
            wbones,
            wweights,
            sdef: None,
            edge: 1.0,
        });
    }
    if no_weight > 0 {
        log.log(
            format!("权重：{no_weight} 个顶点没有权重，已绑定到第 0 根骨骼"),
            Some("warn"),
        );
    }
    if n_dropped > 0 {
        log.log(
            format!("权重：已丢弃 {n_dropped} 条第 5 根及以后的骨骼权重（PMX 每个顶点最多 4 根）"),
            Some("info"),
        );
    }

    // ---- 材质 + 贴图
    let folder = abs_path(path)
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_default();
    let tex_dir: Option<PathBuf> = out_dir.map(|d| d.join("textures"));
    let mut pmx_textures: Vec<String> = Vec::new();
    let mut tex_files: BTreeMap<i32, PathBuf> = BTreeMap::new();
    let mut opaque_tex: BTreeSet<i32> = BTreeSet::new();
    let mut tex_slot: HashMap<String, i32> = HashMap::new();
    let mut n_linked = 0usize;

    let mut use_texture = |mat_name: &str| -> i32 {
        if let Some(&v) = tex_slot.get(mat_name) {
            return v;
        }
        let mut real = find_texture(&folder, mat_name);
        if real.is_none() {
            if let Some(od) = out_dir {
                real = find_texture(od, mat_name);
            }
        }
        let Some(real) = real else {
            tex_slot.insert(mat_name.to_string(), -1);
            return -1;
        };
        let fname = real
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let ext = split_ext(&fname).1.to_lowercase();
        if !is_tex_ext(&ext) {
            tex_slot.insert(mat_name.to_string(), -1);
            return -1;
        }
        if let Some(td) = tex_dir.as_ref() {
            let dst = td.join(&fname);
            let ok = fs::create_dir_all(td).is_ok()
                && imgio::copy_texture(&real, &dst, opts.remove_alpha).is_ok();
            if !ok {
                tex_slot.insert(mat_name.to_string(), -1);
                return -1;
            }
        }
        pmx_textures.push(format!("textures/{fname}"));
        let idx = (pmx_textures.len() - 1) as i32;
        tex_files.insert(idx, real);
        if opts.remove_alpha {
            opaque_tex.insert(idx);
        }
        tex_slot.insert(mat_name.to_string(), idx);
        idx
    };

    let mut counts: Vec<usize> = vec![0; nmats];
    for &(mi, _, _, _) in &tri {
        counts[mi] += 1;
    }

    let mut pmx_materials: Vec<PmxMaterial> = Vec::new();
    for k in 0..nmats {
        let mname = match m.materials.get(k) {
            Some(mt) if !mt.name.is_empty() => mt.name.clone(),
            _ => format!("mat{k}"),
        };
        let ti = if opts.textures {
            use_texture(&mname)
        } else {
            -1
        };
        if ti >= 0 {
            n_linked += 1;
        }
        let mut flag: u8 = 0x0E | if opts.enable_edge { 0x10 } else { 0 };
        if opts.force_double_sided {
            flag |= 0x01;
        }
        pmx_materials.push(PmxMaterial {
            name: mname.clone(),
            name_en: mname,
            diffuse: [1.0, 1.0, 1.0, 1.0],
            specular: [0.0, 0.0, 0.0],
            shininess: 0.0,
            ambient: [0.5, 0.5, 0.5],
            flag,
            edge_color: [0.0, 0.0, 0.0, 1.0],
            edge_size: if opts.enable_edge { 1.0 } else { 0.0 },
            tex: ti,
            sph: -1,
            sph_mode: 0,
            // toon：不使用。唯一正确的写法是 flag=0 / index=-1。
            toon_flag: 0,
            toon: -1,
            memo: String::new(),
            faces: counts[k] as i32,
        });
    }
    drop(use_texture);
    // 空材质（源里声明了但一个面都没用上）会让 PMX 出现 0 面材质段，去掉更干净。
    pmx_materials.retain(|x| x.faces > 0);
    if pmx_materials.is_empty() {
        pmx_materials.push(PmxMaterial {
            name: "material_0".to_string(),
            name_en: "material_0".to_string(),
            diffuse: [1.0, 1.0, 1.0, 1.0],
            specular: [0.0, 0.0, 0.0],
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
            faces: (pmx_faces.len() / 3) as i32,
        });
    }
    // PMX 材质的「面数」字段其实是索引数（每个三角面占 3 个）。
    for x in &mut pmx_materials {
        x.faces *= 3;
    }
    log.log(
        format!(
            "材质：{} 个 · 关联到贴图 {} 个{}",
            pmx_materials.len(),
            n_linked,
            if n_linked > 0 {
                ""
            } else {
                "（源目录中没有同名贴图，导出为无贴图模型）"
            }
        ),
        None,
    );

    // ---- 表情：MRPH 的位移按「点」索引，要摊到该点对应的所有楔上
    let mut point_to_wedges: Vec<Vec<usize>> = vec![Vec::new(); n_point];
    for (wi, w) in m.wedges.iter().enumerate() {
        let pi = w.point_index as usize;
        if pi < n_point {
            point_to_wedges[pi].push(wi);
        }
    }

    let mut used_mo: HashSet<String> = HashSet::new();
    let mut pmx_morphs: Vec<PmxMorph> = Vec::new();
    if opts.export_morphs {
        for mo in &m.morphs {
            let mut offs: Vec<MorphOffset> = Vec::new();
            for &(pi, d) in &mo.offsets {
                let dp = sdir(v3_to_f64(d));
                if dp[0].abs() + dp[1].abs() + dp[2].abs() < 1e-9 {
                    continue;
                }
                if pi < 0 || (pi as usize) >= n_point {
                    continue;
                }
                for &wi in &point_to_wedges[pi as usize] {
                    if wi < pmx_verts.len() {
                        offs.push(MorphOffset::Vertex {
                            index: wi as u32,
                            value: [dp[0] as f32, dp[1] as f32, dp[2] as f32],
                        });
                    }
                }
            }
            if offs.is_empty() {
                continue;
            }
            let nm = unique_name(&mo.name, &mut used_mo);
            let name_en = if mo.name.is_empty() {
                nm.clone()
            } else {
                mo.name.clone()
            };
            pmx_morphs.push(PmxMorph {
                name: nm,
                name_en,
                panel: morph_panel(&mo.name),
                kind: 1,
                offsets: offs,
            });
        }
        log.log(format!("表情：{} 个（顶点表情）", pmx_morphs.len()), None);
    }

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
    let title = match opts.name.as_deref() {
        Some(s) if !s.is_empty() => s.to_string(),
        _ => stem.clone(),
    };
    let comment = [
        format!("由 {kind} 转换：{base_name}"),
        format!(
            "骨骼 {} 根 · 材质 {} 个 · 表情 {} 个",
            pmx_bones.len(),
            pmx_materials.len(),
            pmx_morphs.len()
        ),
        "converted by psk2pmx.py".to_string(),
    ]
    .join("\r\n");

    let mut model = Model::new(&title);
    model.name = title.clone();
    model.name_en = stem;
    model.comment = comment.clone();
    model.comment_en = comment;
    model.vertices = pmx_verts;
    model.faces = pmx_faces;
    model.textures = pmx_textures;
    model.materials = pmx_materials;
    model.bones = pmx_bones;
    model.morphs = pmx_morphs;
    model.frames = frames;
    model.add_uv = n_add as u8;
    if !opts.enable_edge {
        strip_edges(&mut model);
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
    };
    let meta = BuildMeta {
        tex_files,
        opaque_tex,
        stats,
        title,
    };
    Ok((model, meta))
}

/// PSK / PSKX → PMX 文件（对应 Python `convert`），返回统计（[`BuildStats::bytes`] 已填）。
///
/// 输出目录会自动创建，贴图拷到输出目录下的 `textures/`。Python 版的
/// `fbx_path` 可选 FBX 导出未移植。
pub fn convert(
    path: &Path,
    out_path: &Path,
    opts: &BuildOptions,
    log: &mut Logger<'_>,
) -> Result<BuildStats, Psk2PmxError> {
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
    warn_anchor_collision(out_path, log);
    Ok(st)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bone_mapping_matches_python_table() {
        assert_eq!(bone_jp("Root").as_deref(), Some("全ての親"));
        assert_eq!(bone_jp("Bip001").as_deref(), Some("グルーブ"));
        assert_eq!(bone_jp("Bip001LHand").as_deref(), Some("左手首"));
        assert_eq!(bone_jp("Bip001RToe0").as_deref(), Some("右つま先"));
        assert_eq!(bone_jp("Hair_Back_01"), None);
        // 手指：拇指从 ０ 起，其余从 １ 起。
        assert_eq!(bone_jp("Bip001LFinger0").as_deref(), Some("左親指０"));
        assert_eq!(bone_jp("Bip001LFinger01").as_deref(), Some("左親指１"));
        assert_eq!(bone_jp("Bip001RFinger11").as_deref(), Some("右人指２"));
        assert_eq!(bone_jp("Bip001LFinger40").as_deref(), Some("左小指１"));
        assert_eq!(bone_jp("Bip001LFinger50"), None);
        assert_eq!(bone_jp("Bip001LFinger6"), None);
    }

    #[test]
    fn morph_panel_matches_python_rules() {
        assert_eq!(morph_panel("BrowDown"), 1);
        assert_eq!(morph_panel("b_blink"), 1);
        assert_eq!(morph_panel("mayu_upper"), 1);
        assert_eq!(morph_panel("eyeBlinkLeft"), 2);
        assert_eq!(morph_panel("e_smile"), 2);
        assert_eq!(morph_panel("hitomi"), 2);
        assert_eq!(morph_panel("mouth_a"), 3);
        assert_eq!(morph_panel("aa"), 3);
        assert_eq!(morph_panel("l_smile"), 3);
        assert_eq!(morph_panel("tongue"), 3);
        assert_eq!(morph_panel("other"), 4);
    }

    #[test]
    fn unique_name_behaviour() {
        let mut used = HashSet::new();
        assert_eq!(unique_name(" 頭 ", &mut used), "頭");
        assert_eq!(unique_name("頭", &mut used), "頭_1");
        assert_eq!(unique_name("頭", &mut used), "頭_2");
        assert_eq!(unique_name("   ", &mut used), "bone");
        assert_eq!(unique_name("", &mut used), "bone_1");
    }

    #[test]
    fn split_ext_matches_python_cases() {
        assert_eq!(split_ext("M_Body.png"), ("M_Body", ".png"));
        assert_eq!(split_ext(".bashrc"), (".bashrc", ""));
        assert_eq!(split_ext("a.tar.gz"), ("a.tar", ".gz"));
        assert_eq!(split_ext("foo."), ("foo", "."));
        assert_eq!(split_ext("noext"), ("noext", ""));
    }
}
