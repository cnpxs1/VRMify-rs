//! `xps2pmx` —— XPS / XNALara → MMD PMX 2.0，移植自 `convert/xps2pmx.py`。
//!
//! ## 坐标
//!
//! 实测 XPS 是「`+X` 左手、`+Z` 正面、`+Y` 上方」的右手系；PMX 是「`+X` 左手、
//! `-Z` 正面、`+Y` 上方」的左手系。两边只差一个 Z 的符号：
//!
//! ```text
//! (x, y, z)_xps → (x, y, -z)_pmx     行列式 = -1，是一次反射
//! ```
//!
//! 反射会翻转几何绕序，所以 `auto` 时无法线 / 法线不足就用平均法线投票或一律反转，
//! 与 Python 版一致。
//!
//! ## 其他语义
//!
//! * XPS 的骨名是英文描述式（`spine lower` / `arm left elbow` / `leg right knee`），
//!   按规则转成 MMD 标准日文名，英文原名写进 PMX 的 `name_en`。
//! * 以 `unused ` 开头的占位骨默认保留在骨架里（权重可能引用它们），但放进独立的
//!   「unused」表示枠；`hide_unused = false` 时和主干骨一起进 Root 枠。
//! * 每个网格对应一个 PMX 材质；第 0 张贴图是漫反射（`mesh.diffuse()`），按 XPS 里
//!   记的文件名在源目录（同目录 + Textures 子目录，大小写不敏感）找文件并拷贝。
//! * XPS 的 alpha 就是头发 / 睫毛的透明度，所以**不去 alpha**，贴图原样拷贝；
//!   `opaque_tex` 恒为空。
//! * `out_dir = None` 时不拷贝贴图、不写盘，只返回源贴图路径表。
//!
//! ## 与 Python 版的差异
//!
//! * Python 的 dict 返回值改成强类型 [`Model`]、[`BuildMeta`]、[`BuildStats`]；
//!   入口参数从一串关键字参数改成 [`BuildOptions`]。
//! * Python 版的 `fbx_path` 可选 FBX 导出没有移植（Rust 侧尚无 `fbxout`）。
//! * 浮点中间计算用 f64，写入强类型 [`Model`] 时转 f32，与 Python 写 PMX 的
//!   单精度落盘一致。

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use regex::Regex;

use crate::logging::Logger;
use vrmify_formats::model::{
    Bone as PmxBone, Frame, Ik, IkLink, Material as PmxMaterial, Model, Tail, Vertex,
};
use vrmify_formats::pmxio;
use vrmify_formats::xpsio::{self, Xps};

/// xps → PMX 转换错误。
#[derive(Debug, thiserror::Error)]
pub enum Xps2PmxError {
    /// 输入模型或参数不符合预期。
    #[error("{0}")]
    Format(String),
    /// 读取 `.xps` 失败。
    #[error(transparent)]
    Xps(#[from] xpsio::XpsError),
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
    /// 按包围盒高度归一到 20 MMD 单位；Python 的 `"mmd"` / `"auto"` / `None`。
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
    pub fn parse(s: &str) -> Result<Self, Xps2PmxError> {
        match s {
            "mmd" | "auto" => Ok(ScaleMode::Mmd),
            "raw" | "none" => Ok(ScaleMode::Raw),
            other => other
                .trim()
                .parse::<f64>()
                .map(ScaleMode::Factor)
                .map_err(|_| Xps2PmxError::Format(format!("无效的缩放倍率：{other:?}"))),
        }
    }
}

impl std::str::FromStr for ScaleMode {
    type Err = Xps2PmxError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        ScaleMode::parse(s)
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
    /// 是否按包围盒居中（x/z 取中心、y 脚底归零）。
    pub center: bool,
    /// 是否把英文描述式骨名转成 MMD 标准日文名。
    pub jp_bones: bool,
    /// 是否按腿骨链补标准的足 IK / つま先 IK 骨。
    pub make_ik: bool,
    /// unused 占位骨是否单独放进 unused 表示枠（默认 true）。
    pub hide_unused: bool,
    /// 是否默认给所有材质开两面描画（默认 true；`force_double_sided` 也可单独开）。
    pub all_double_sided: bool,
}

impl Default for BuildOptions {
    fn default() -> Self {
        BuildOptions {
            scale_mode: ScaleMode::Mmd,
            name: None,
            enable_edge: false,
            force_double_sided: false,
            textures: true,
            center: true,
            jp_bones: true,
            make_ik: true,
            hide_unused: true,
            all_double_sided: true,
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
    /// 需要按不透明处理的贴图索引；XPS 不去 alpha，恒为空。
    pub opaque_tex: BTreeSet<i32>,
    pub stats: BuildStats,
    pub title: String,
}

// ------------------------------------------------------------------ 骨名映射 --

/// XPS 的左右词 → MMD 的左右前缀。
const SIDE_JP: &[(&str, &str)] = &[
    ("left", "左"),
    ("right", "右"),
    ("l", "左"),
    ("r", "右"),
    ("lt", "左"),
    ("rt", "右"),
];

/// 主干（整名精确匹配，小写、空格归一化后比对）。
const EXACT: &[(&str, &str)] = &[
    ("root ground", "全ての親"),
    ("root", "全ての親"),
    ("root hips", "センター"),
    ("root pelvis", "センター"),
    ("hips", "センター"),
    ("pelvis", "センター"),
    ("spine lower", "上半身"),
    ("spine", "上半身"),
    ("spine middle", "上半身2"),
    ("chest", "上半身2"),
    ("head neck lower", "首"),
    ("neck", "首"),
    ("head neck upper", "頭"),
    ("head", "頭"),
];

/// 部位关键词 → MMD 骨名（不带左右）。
///
/// 顺序与 Python 的 dict 插入顺序一致：后面的「按后缀匹配」依赖这个顺序。
const PART: &[(&str, &str)] = &[
    ("shoulder", "肩"),
    ("clavicle", "肩"),
    ("upperarm", "腕"),
    ("upper arm", "腕"),
    ("arm", "腕"),
    ("forearm", "ひじ"),
    ("elbow", "ひじ"),
    ("wrist", "手首"),
    ("hand", "手首"),
    ("thigh", "足"),
    ("upper leg", "足"),
    ("upperleg", "足"),
    ("knee", "ひざ"),
    ("shin", "ひざ"),
    ("calf", "ひざ"),
    ("ankle", "足首"),
    ("foot", "足首"),
    ("toes", "つま先"),
    ("toe", "つま先"),
];

/// 手指：XPS 的 finger 1..5，其中 1 是拇指；段号 a/b/c → 0/1/2。
fn finger_jp(finger: u32) -> Option<&'static str> {
    match finger {
        1 => Some("親指"),
        2 => Some("人指"),
        3 => Some("中指"),
        4 => Some("薬指"),
        5 => Some("小指"),
        _ => None,
    }
}

const FW: [&str; 6] = ["０", "１", "２", "３", "４", "５"];

static FINGER_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"^(?:arm|hand)?\s*([lr]|left|right)[\s_-]*(?:finger|thumb|index|middle|ring|pinky|little)[\s_-]*(\d)([a-d]?)$",
    )
    .unwrap()
});
static NUM_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^(.+?)\s*(\d+)$").unwrap());
/// `_clean_name`：去掉 XPS 网格名末尾的着色器参数 `_0.25_0_0`。
static CLEAN_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\d+_(.+?)(?:_\d+(?:\.\d+)?)+$").unwrap());

fn side_jp(tok: &str) -> Option<&'static str> {
    SIDE_JP.iter().find(|(k, _)| *k == tok).map(|(_, v)| *v)
}

fn part_jp(body: &str) -> Option<&'static str> {
    PART.iter().find(|(k, _)| *k == body).map(|(_, v)| *v)
}

/// 骨名归一化：小写、下划线/连字符/点→空格、压缩空格。
fn norm_bone_name(name: &str) -> String {
    let lower = name.trim().to_lowercase();
    let replaced: String = lower
        .chars()
        .map(|c| match c {
            '_' | '-' | '.' => ' ',
            other => other,
        })
        .collect();
    replaced.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// XPS 骨名 → MMD 日文名；没有对应条目返回 None（调用方保留原名）。
pub fn bone_jp(name: &str) -> Option<String> {
    let n = norm_bone_name(name);
    if n.is_empty() {
        return None;
    }
    if let Some((_, jp)) = EXACT.iter().find(|(k, _)| *k == n) {
        return Some((*jp).to_string());
    }
    if n.starts_with("unused") {
        return None; // 占位骨不映射
    }

    // 手指：arm left finger 2b / l finger 3a ...
    if let Some(cap) = FINGER_RE.captures(&n) {
        let side = cap.get(1).unwrap().as_str();
        let finger: u32 = cap.get(2).unwrap().as_str().parse().unwrap_or(0);
        let seg = cap.get(3).map(|m| m.as_str()).unwrap_or("");
        if let (Some(jp), Some(side_jp)) = (finger_jp(finger), side_jp(side)) {
            let base: i32 = if finger == 1 { 0 } else { 1 };
            let seg_off: i32 = if seg.is_empty() {
                0
            } else {
                seg.as_bytes()[0] as i32 - b'a' as i32
            };
            let idx = base + seg_off;
            if idx >= 0 && (idx as usize) < FW.len() {
                return Some(format!("{}{}{}", side_jp, jp, FW[idx as usize]));
            }
        }
        return None;
    }

    // 眼珠：head eyeball left / left eye ...
    if n.contains("eyeball") || n.ends_with(" eye") || n == "eye" {
        let mut side: Option<&'static str> = None;
        for tok in n.split(' ') {
            if let Some(s) = side_jp(tok) {
                side = Some(s);
            }
        }
        if let Some(s) = side {
            return Some(format!("{s}目"));
        }
        return None;
    }

    // 四肢：arm left elbow / leg right knee / left upper arm ...
    let mut side: Option<&'static str> = None;
    for tok in n.split(' ') {
        if let Some(s) = side_jp(tok) {
            side = Some(s);
            break;
        }
    }
    let side = side?;
    let body = n
        .split(' ')
        .filter(|t| side_jp(t).is_none())
        .collect::<Vec<_>>()
        .join(" ");
    let body = body.replace("arm ", "").replace("leg ", "");
    let body = body.trim().to_string();
    if let Some(jp) = part_jp(&body) {
        return Some(format!("{side}{jp}"));
    }
    // 带序号的部位：XPS 的 `arm left shoulder 1 / 2` 里 1 是锁骨、2 是大臂
    if let Some(cap) = NUM_RE.captures(&body) {
        let stem = cap.get(1).unwrap().as_str();
        let num = cap.get(2).unwrap().as_str();
        if stem == "shoulder" {
            return Some(format!("{side}{}", if num == "1" { "肩" } else { "腕" }));
        }
        if let Some(jp) = part_jp(stem) {
            return Some(format!("{side}{jp}"));
        }
    }
    for (key, jp) in PART {
        if body.ends_with(key) {
            return Some(format!("{side}{jp}"));
        }
    }
    None
}

// ------------------------------------------------------------------ 小工具 --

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

/// 网格名（如 `24_Material25_0.25_0_0`）→ 给 MMD 看的材质名。
///
/// XPS 的网格名常常是「渲染参数 + 材质名 + 一堆数值」拼起来的，末段那些
/// `_0.25_0_0` 是着色器参数；去不干净就原样保留。
pub fn clean_name(name: &str) -> String {
    let s = name.trim();
    if s.is_empty() {
        return String::new();
    }
    if let Some(cap) = CLEAN_RE.captures(s) {
        if let Some(g) = cap.get(1) {
            if !g.as_str().is_empty() {
                return g.as_str().to_string();
            }
        }
    }
    s.to_string()
}

const TEX_EXT: [&str; 7] = [".png", ".bmp", ".tga", ".jpg", ".jpeg", ".dds", ".hdr"];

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

/// XPS 换轴：`(x, y, z)_xps → (x, y, -z)_pmx`（一次反射）。
fn xf(p: [f64; 3]) -> [f64; 3] {
    [p[0], p[1], -p[2]]
}

/// 按 XPS 里记的贴图名找文件（同目录 + Textures 子目录，大小写不敏感）。
///
/// 先按原名精确找，再退一步按小写名 + 换扩展名找。
pub fn find_texture(folder: &Path, filename: &str) -> Option<PathBuf> {
    let raw = filename.trim().replace('\\', "/");
    if raw.is_empty() {
        return None;
    }
    let base = raw.rsplit('/').next().unwrap_or("").to_string();
    if base.is_empty() {
        return None;
    }
    let mut dirs: Vec<PathBuf> = vec![folder.to_path_buf()];
    for sub in ["Textures", "textures", "Texture", "tex"] {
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

    // 先按原名精确找
    for d in &dirs {
        let p = d.join(&base);
        if p.is_file() {
            return Some(p);
        }
    }
    // 再退一步：同目录（含子目录）里按小写名 + 换扩展名找
    let stem = split_ext(&base).0.to_lowercase();
    for d in &dirs {
        let Ok(rd) = fs::read_dir(d) else { continue };
        for ent in rd.flatten() {
            let fname = ent.file_name();
            let Some(f) = fname.to_str() else { continue };
            let (st, ext) = split_ext(f);
            if is_tex_ext(&ext.to_lowercase()) && st.to_lowercase() == stem {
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

/// 骨骼映射完成后、写 PMX 前的中间结构（还需要 `kids` 来算尾位置）。
struct BuildingBone {
    name: String,
    name_en: String,
    pos: [f64; 3],
    parent: i32,
    kids: Vec<usize>,
    unused: bool,
}

fn find_bone(bones: &[PmxBone], name: &str) -> i32 {
    for (i, b) in bones.iter().enumerate() {
        if b.name == name {
            return i as i32;
        }
    }
    -1
}

/// 取文件名（把反斜杠也视为分隔符，等价 Python `os.path.basename(s.replace("\\", "/"))`）。
fn basename_any(s: &str) -> String {
    let replaced = s.replace('\\', "/");
    replaced.rsplit('/').next().unwrap_or("").to_string()
}

// --------------------------------------------------------------------- 主体 --

/// XPS / XNALara → 内存 PMX 模型与元数据（对应 Python `build_model`）。
///
/// `out_dir = None` 时不拷贝贴图、不写盘，返回源贴图路径表（[`BuildMeta::tex_files`]）；
/// `out_dir` 非空时把贴图原样拷入 `out_dir/textures/`。
pub fn build_model(
    path: &Path,
    opts: &BuildOptions,
    log: &mut Logger<'_>,
    out_dir: Option<&Path>,
) -> Result<(Model, BuildMeta), Xps2PmxError> {
    let m: Xps = {
        let mut sink = |msg: &str, tag: Option<&str>| log.log(msg, tag);
        xpsio::read_xps_with_log(path, Some(&mut sink as &mut xpsio::XpsLogFn<'_>))?
    };
    let kind = if m.is_generic2 { "XPS" } else { "XNALara" };
    if m.meshes.is_empty() {
        return Err(Xps2PmxError::Format("此文件中没有网格数据".to_string()));
    }
    let base_name = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    log.log(
        format!(
            "读取 {}：骨骼 {} 根 · 网格 {} 个 · 顶点 {} · 三角面 {}",
            kind,
            m.bones.len(),
            m.meshes.len(),
            m.n_vertices(),
            m.n_triangles()
        ),
        None,
    );

    // ---- 所有网格的顶点拼在一起（PMX 只有一张顶点表）
    let mut raw_pos: Vec<[f64; 3]> = Vec::new();
    let mut raw_nrm: Vec<Option<[f64; 3]>> = Vec::new();
    let mut raw_uv: Vec<(f64, f64)> = Vec::new();
    let mut raw_w: Vec<Vec<(i32, f64)>> = Vec::new();
    let mut mesh_vert_start: Vec<usize> = Vec::new();
    let n_bones_src = m.bones.len();
    for mesh in &m.meshes {
        mesh_vert_start.push(raw_pos.len());
        let nv = mesh.positions.len();
        for vi in 0..nv {
            raw_pos.push(v3_to_f64(mesh.positions[vi]));
            let n = mesh.normals.get(vi).copied().unwrap_or([0.0, 0.0, 0.0]);
            raw_nrm.push(if n[0] != 0.0 || n[1] != 0.0 || n[2] != 0.0 {
                Some(v3_to_f64(n))
            } else {
                None
            });
            raw_uv.push(match mesh.uvs.get(vi) {
                Some(uv) => (uv.0 as f64, uv.1 as f64),
                None => (0.0, 0.0),
            });
            let idxs = mesh
                .bone_indices
                .get(vi)
                .map(|v| v.as_slice())
                .unwrap_or(&[]);
            let wts = mesh
                .bone_weights
                .get(vi)
                .map(|v| v.as_slice())
                .unwrap_or(&[]);
            let mut w: Vec<(i32, f64)> = Vec::new();
            for (&b, &wt) in idxs.iter().zip(wts.iter()) {
                let wt = wt as f64;
                if (b as usize) < n_bones_src && wt > 1e-6 {
                    w.push((b as i32, wt));
                }
            }
            raw_w.push(w);
        }
    }

    let n_vert = raw_pos.len();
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
    let height = (hi_y - lo_y).max(1e-6);

    let scale = match opts.scale_mode {
        ScaleMode::Mmd => {
            let s = 20.0 / height;
            log.log(
                format!(
                    "缩放：源高 {:.3} 单位 × {:.6} → {:.2}（MMD 标准身高 20）",
                    height,
                    s,
                    height * s
                ),
                None,
            );
            s
        }
        ScaleMode::Raw => {
            log.log(
                format!("缩放：保持源尺寸（scale=1.0），源高 {:.3} 单位", height),
                None,
            );
            1.0
        }
        ScaleMode::Factor(f) => {
            log.log(
                format!(
                    "缩放：源高 {:.3} 单位 × {:.6} → {:.2}",
                    height,
                    f,
                    height * f
                ),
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
    // 法线：只换轴（反射会把法线也翻一次，所以 Z 同样取反）。
    let sn = |n: [f64; 3]| -> [f64; 3] {
        let t = xf(n);
        let mut ln = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
        if ln == 0.0 {
            ln = 1.0;
        }
        [t[0] / ln, t[1] / ln, t[2] / ln]
    };

    // ---- 骨骼：世界坐标就是 XPS 里存的位置（不需要累乘父级）
    let bone_pos: Vec<[f64; 3]> = m.bones.iter().map(|b| sp(v3_to_f64(b.position))).collect();
    let n_src = m.bones.len();

    // ---- 骨骼顺序：DFS，保证父在子前面（PMX 要求父索引 < 子索引）
    let mut kids: Vec<Vec<usize>> = vec![Vec::new(); n_src];
    let mut roots: Vec<usize> = Vec::new();
    for (i, b) in m.bones.iter().enumerate() {
        let p = b.parent_index as usize;
        if p < n_src && p != i {
            kids[p].push(i);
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

    let mut slot: Vec<usize> = vec![usize::MAX; n_src];
    for (k, &bi) in order.iter().enumerate() {
        slot[bi] = k;
    }

    let mut used: HashSet<String> = HashSet::new();
    let mut n_renamed = 0usize;
    let mut n_unused = 0usize;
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
            None => {
                if b.name.is_empty() {
                    "bone".to_string()
                } else {
                    b.name.clone()
                }
            }
        };
        if jp.is_some() {
            n_renamed += 1;
        }
        let p = b.parent_index as usize;
        let parent = if p < n_src { slot[p] as i32 } else { -1 };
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
            unused: b.name.to_lowercase().starts_with("unused"),
        });
    }
    for &src in &order {
        let b = &m.bones[src];
        let p = b.parent_index as usize;
        if p < n_src {
            let parent_slot = slot[p];
            let child_slot = slot[src];
            if parent_slot != child_slot {
                building[parent_slot].kids.push(child_slot);
            }
        }
    }

    let mut pmx_bones: Vec<PmxBone> = Vec::with_capacity(building.len());
    let mut is_unused: Vec<bool> = Vec::with_capacity(building.len());
    for bk in &building {
        let mut flag: u16 = 0x0002 | 0x0004 | 0x0008 | 0x0010; // 可旋转/可移动/可显示/可操作
        if bk.unused {
            n_unused += 1;
        }
        is_unused.push(bk.unused);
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
    let renamed_suffix = if opts.jp_bones {
        format!("（其中 {n_renamed} 根改为 MMD 标准日文名，原英文名保留在英文名中）")
    } else {
        String::new()
    };
    let unused_suffix = if n_unused > 0 {
        format!("；{n_unused} 根 unused 占位骨单独放进 unused 表示枠")
    } else {
        String::new()
    };
    log.log(
        format!(
            "骨骼：{} 根{}{}",
            pmx_bones.len(),
            renamed_suffix,
            unused_suffix
        ),
        None,
    );

    // ---- 足 IK（MMD 摆姿势几乎必用；源骨架没有，这里补标准的一套）
    let mut ik_made = 0usize;
    if opts.make_ik {
        let ground_y = if pts.is_empty() {
            0.0
        } else {
            pts.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min)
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
            is_unused.push(false);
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
                is_unused.push(false);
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

    // ---- 面：按网格（= 材质）排序，保证 PMX 材质吃连续的面段
    let nmats = m.meshes.len();
    let mut tri: Vec<(usize, usize, usize, usize)> = Vec::new();
    for (mi, mesh) in m.meshes.iter().enumerate() {
        let base = mesh_vert_start[mi];
        for t in &mesh.triangles {
            tri.push((
                mi,
                base + t[0] as usize,
                base + t[1] as usize,
                base + t[2] as usize,
            ));
        }
    }
    tri.sort_by_key(|t| t.0);

    // ---- 绕序自动判定（用变换后的数据投票）
    let pos_t: Vec<[f64; 3]> = raw_pos.iter().map(|p| sp(*p)).collect();
    let mut nrm_t: Vec<Option<[f64; 3]>> = Vec::with_capacity(n_vert);
    let mut n_has = 0usize;
    for n in &raw_nrm {
        match n {
            None => nrm_t.push(None),
            Some(n) => {
                nrm_t.push(Some(sn(*n)));
                n_has += 1;
            }
        }
    }
    let mut face_idx: Vec<u32> = Vec::with_capacity(tri.len() * 3);
    for &(_, a, b, c) in &tri {
        face_idx.extend([a as u32, b as u32, c as u32]);
    }
    let need_flip;
    if n_has >= 1usize.max(n_vert / 2) {
        // 少数顶点缺法线时用「有效法线的平均值」补上，别让投票函数拿到 None
        let nrm_vote: Vec<[f64; 3]>;
        if n_has < n_vert {
            let mut ax = 0.0f64;
            let mut ay = 0.0f64;
            let mut az = 0.0f64;
            for n in &nrm_t {
                if let Some(n) = n {
                    ax += n[0];
                    ay += n[1];
                    az += n[2];
                }
            }
            let mut ln = (ax * ax + ay * ay + az * az).sqrt();
            if ln == 0.0 {
                ln = 1.0;
            }
            let fill = [ax / ln, ay / ln, az / ln];
            nrm_vote = nrm_t.iter().map(|n| n.unwrap_or(fill)).collect();
            log.log(
                format!(
                    "绕序：{} 个顶点没有法线，判定时使用平均法线",
                    n_vert - n_has
                ),
                Some("info"),
            );
        } else {
            nrm_vote = nrm_t.iter().map(|n| n.unwrap()).collect();
        }
        let (nf, ag, dis) =
            pmxio::detect_winding(&pos_t, &nrm_vote, &face_idx, 4000, [1.0, 1.0, 1.0], 1.0);
        log.log(
            format!(
                "绕序自动判定：与法线同向 {} 面 / 反向 {} 面 → {}",
                ag,
                dis,
                if nf { "需要反转" } else { "保持不变" }
            ),
            None,
        );
        need_flip = nf;
    } else {
        // Z 取反是一次反射，几何绕序必然翻面；没有法线时一律反转
        need_flip = true;
        log.log(
            "绕序：法线数据不完整，按坐标轴反射统一反转（保持正面朝外）",
            Some("info"),
        );
    }

    let mut pmx_faces: Vec<u32> = Vec::with_capacity(tri.len() * 3);
    for &(_, a, b, c) in &tri {
        if need_flip {
            pmx_faces.extend([c as u32, b as u32, a as u32]);
        } else {
            pmx_faces.extend([a as u32, b as u32, c as u32]);
        }
    }

    // ---- 权重：XPS 的权重是按顶点索引的，直接摊到 PMX 顶点上
    let mut n_dropped = 0usize;
    let mut no_weight = 0usize;
    let mut pmx_verts: Vec<Vertex> = Vec::with_capacity(n_vert);
    for vi in 0..n_vert {
        let p = sp(raw_pos[vi]);
        let n = nrm_t[vi].unwrap_or([0.0, 0.0, 1.0]);
        let mut wl: Vec<(i32, f64)> = raw_w[vi]
            .iter()
            .filter(|(_, wt)| *wt > 1e-6)
            .copied()
            .collect();
        if wl.len() > 4 {
            n_dropped += wl.len() - 4;
            wl.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            wl.truncate(4);
        }
        if wl.is_empty() {
            no_weight += 1;
            wl.push((0, 1.0));
        }
        let tot: f64 = wl.iter().map(|(_, wt)| *wt).sum();
        let tot = if tot == 0.0 { 1.0 } else { tot };
        let wl: Vec<(i32, f64)> = wl
            .into_iter()
            .map(|(b, wt)| {
                let slot_idx = if b >= 0 && (b as usize) < slot.len() {
                    slot[b as usize] as i32
                } else {
                    0
                };
                (slot_idx, wt / tot)
            })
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
        let (u, v) = raw_uv[vi];
        pmx_verts.push(Vertex {
            pos: [p[0] as f32, p[1] as f32, p[2] as f32],
            normal: [n[0] as f32, n[1] as f32, n[2] as f32],
            uv: [u as f32, v as f32],
            add_uv: Vec::new(),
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
    let mut tex_slot: HashMap<String, i32> = HashMap::new();
    let mut n_linked = 0usize;
    let mut n_missing: Vec<String> = Vec::new();

    let mut use_texture = |filename: &str| -> i32 {
        let key = basename_any(filename).to_lowercase();
        if let Some(&v) = tex_slot.get(&key) {
            return v;
        }
        let real = if filename.is_empty() {
            None
        } else {
            find_texture(&folder, filename)
        };
        let Some(real) = real else {
            tex_slot.insert(key, -1);
            return -1;
        };
        let fname = real
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let ext = split_ext(&fname).1.to_lowercase();
        if !is_tex_ext(&ext) {
            tex_slot.insert(key, -1);
            return -1;
        }
        let dst_name = fname;
        if let Some(td) = tex_dir.as_ref() {
            let dst = td.join(&dst_name);
            let ok =
                fs::create_dir_all(td).is_ok() && (dst.is_file() || fs::copy(&real, &dst).is_ok());
            if !ok {
                tex_slot.insert(key, -1);
                return -1;
            }
        }
        let rel = format!("textures/{dst_name}");
        if !pmx_textures.contains(&rel) {
            pmx_textures.push(rel.clone());
        }
        let idx = pmx_textures.iter().position(|x| *x == rel).unwrap_or(0) as i32;
        tex_files.insert(idx, real);
        tex_slot.insert(key, idx);
        idx
    };

    let mut counts: Vec<usize> = vec![0; nmats.max(1)];
    for &(mi, _, _, _) in &tri {
        counts[mi] += 1;
    }

    let mut pmx_materials: Vec<PmxMaterial> = Vec::new();
    for (mi, mesh) in m.meshes.iter().enumerate() {
        let mname = {
            let c = clean_name(&mesh.name);
            if c.is_empty() {
                format!("mat{mi}")
            } else {
                c
            }
        };
        let diff = mesh.diffuse().to_string();
        let ti = if opts.textures {
            use_texture(&diff)
        } else {
            -1
        };
        if ti >= 0 {
            n_linked += 1;
        } else if opts.textures && !diff.is_empty() {
            n_missing.push(basename_any(&diff));
        }
        let mut flag: u8 = 0x0E | if opts.enable_edge { 0x10 } else { 0 };
        if opts.force_double_sided || opts.all_double_sided {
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
            faces: counts[mi] as i32,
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
    if !n_missing.is_empty() {
        log.log(
            format!(
                "贴图：源目录中未找到 {}",
                n_missing[..n_missing.len().min(8)].join(" / ")
            ),
            Some("warn"),
        );
    }

    // ---- 表示枠：主干骨进 Root，unused 占位骨单独一枠，表情一枠
    let mut main_items: Vec<i32> = Vec::new();
    let mut unused_items: Vec<i32> = Vec::new();
    for (i, &unused) in is_unused.iter().enumerate() {
        if opts.hide_unused && unused {
            unused_items.push(i as i32);
        } else {
            main_items.push(i as i32);
        }
    }
    let mut frames: Vec<Frame> = Vec::new();
    if !main_items.is_empty() {
        frames.push(Frame {
            name: "Root".to_string(),
            name_en: "Root".to_string(),
            special: 0,
            items: main_items.into_iter().map(|i| (0u8, i)).collect(),
        });
    }
    if !unused_items.is_empty() {
        frames.push(Frame {
            name: "unused".to_string(),
            name_en: "unused".to_string(),
            special: 0,
            items: unused_items.into_iter().map(|i| (0u8, i)).collect(),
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
            "骨骼 {} 根 · 材质 {} 个 · 顶点 {} · 三角面 {}",
            pmx_bones.len(),
            pmx_materials.len(),
            pmx_verts.len(),
            pmx_faces.len() / 3
        ),
        "converted by xps2pmx.py".to_string(),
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
    model.morphs = Vec::new();
    model.frames = frames;
    model.add_uv = 0;
    if !opts.enable_edge {
        strip_edges(&mut model);
    }

    let stats = BuildStats {
        bytes: 0,
        vertices: model.vertices.len(),
        tris: model.faces.len() / 3,
        bones: model.bones.len(),
        materials: model.materials.len(),
        morphs: 0,
        textures: model.textures.len(),
        scale,
    };
    let meta = BuildMeta {
        tex_files,
        opaque_tex: BTreeSet::new(),
        stats,
        title,
    };
    Ok((model, meta))
}

/// XPS / XNALara → PMX 文件（对应 Python `convert`），返回统计（[`BuildStats::bytes`] 已填）。
///
/// 输出目录会自动创建，贴图原样拷到输出目录下的 `textures/`。Python 版的
/// `fbx_path` 可选 FBX 导出未移植。
pub fn convert(
    path: &Path,
    out_path: &Path,
    opts: &BuildOptions,
    log: &mut Logger<'_>,
) -> Result<BuildStats, Xps2PmxError> {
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
            "已写出 {}（{:.2} MB）· 顶点 {} · 三角面 {} · 骨骼 {} · 材质 {}",
            base,
            size as f64 / 1048576.0,
            st.vertices,
            st.tris,
            st.bones,
            st.materials
        ),
        Some("ok"),
    );
    Ok(st)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bone_mapping_matches_python_rules() {
        assert_eq!(bone_jp("root ground").as_deref(), Some("全ての親"));
        assert_eq!(bone_jp("root hips").as_deref(), Some("センター"));
        assert_eq!(bone_jp("spine lower").as_deref(), Some("上半身"));
        assert_eq!(bone_jp("spine middle").as_deref(), Some("上半身2"));
        assert_eq!(bone_jp("head neck lower").as_deref(), Some("首"));
        assert_eq!(bone_jp("head neck upper").as_deref(), Some("頭"));
        assert_eq!(bone_jp("arm left shoulder").as_deref(), Some("左肩"));
        assert_eq!(bone_jp("arm left upper arm").as_deref(), Some("左腕"));
        assert_eq!(bone_jp("arm left elbow").as_deref(), Some("左ひじ"));
        assert_eq!(bone_jp("arm right wrist").as_deref(), Some("右手首"));
        assert_eq!(bone_jp("leg left thigh").as_deref(), Some("左足"));
        assert_eq!(bone_jp("leg left knee").as_deref(), Some("左ひざ"));
        assert_eq!(bone_jp("leg right ankle").as_deref(), Some("右足首"));
        assert_eq!(bone_jp("leg left toes").as_deref(), Some("左つま先"));
        assert_eq!(bone_jp("head eyeball left").as_deref(), Some("左目"));
        assert_eq!(bone_jp("tail").as_deref(), None);
        // 手指
        assert_eq!(bone_jp("arm left finger 1a").as_deref(), Some("左親指０"));
        assert_eq!(bone_jp("arm left finger 2b").as_deref(), Some("左人指２"));
        assert_eq!(bone_jp("l finger 5c").as_deref(), Some("左小指３"));
        // unused 占位骨不映射
        assert_eq!(bone_jp("unused helper"), None);
    }

    #[test]
    fn clean_name_matches_python_cases() {
        assert_eq!(clean_name("24_Material25_0.25_0_0"), "Material25");
        assert_eq!(clean_name("body"), "body");
        assert_eq!(clean_name("  head  "), "head");
        assert_eq!(clean_name(""), "");
        assert_eq!(clean_name("12_A_b_3_4"), "A_b");
    }

    #[test]
    fn unique_name_behaviour() {
        let mut used = HashSet::new();
        assert_eq!(unique_name("頭", &mut used), "頭");
        assert_eq!(unique_name("頭", &mut used), "頭_1");
        assert_eq!(unique_name("   ", &mut used), "bone");
    }
}
