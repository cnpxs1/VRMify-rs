//! `fbx2pmx` —— FBX（ASCII / 二进制 7.x）→ MMD 的 PMX 2.0，移植自
//! `convert/fbx2pmx.py`。
//!
//! 不需要 Autodesk FBX SDK / Blender / mmd_tools。映射关系：
//! * `Geometry` → PMX 顶点 + 三角面；
//! * `Model(Mesh)` 的材质连接 → PMX 材质（每个网格按材质分绘制段）；
//! * `Deformer/Skin + Cluster` → PMX 骨骼权重（BDEF1/2/4）；
//! * `Model(LimbNode)` 层级 → PMX 骨骼；
//! * `LayerElementUV` / `LayerElementNormal` → PMX UV / 顶点法线；
//! * `Geometry → BlendShape → BlendShapeChannel → Shape` → PMX 顶点表情；
//!   同名表情跨网格合并；
//! * 顶点表情之外的 BlendShape 装不下；刚体 / 关节不生成；
//! * 贴图引用从 Texture / Video 节点提取，按需拷贝到 `out_dir/textures/`，
//!   可按 `alpha` 规则判定并去掉遮罩型 alpha；Unity 的 `.mat` / `.meta` 反向
//!   查找底色贴图（见 [`vrmify_formats::unityasset`]）。
//!
//! 数值口径与 Python 版一致：矩阵、变换、缩放等中间量全部用 `f64`，最终写入
//! 强类型 [`vrmify_formats::model::Model`]（字段为 `f32`）。
//!
//! 与 Python 版的差异：
//! * Python 的 dict 返回值改为强类型 [`Model`] / [`BuildMeta`] /
//!   [`BuildStats`]，关键字参数改为 [`BuildOptions`]；
//! * `threads` 参数保留在 [`BuildOptions`] 中但实际按顺序处理贴图（结果相同，
//!   只是没有并行解码）；
//! * 未移植 CLI `main()`。

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use vrmify_formats::fbx_reader::{self, FbxNode, FbxProp};
use vrmify_formats::imgio::{self, AlphaInfo, LoadedAlpha, PngAlpha, StripAlphaResult};
use vrmify_formats::model::{
    Bone as PmxBone, Frame, Material as PmxMaterial, Model as PmxModel, Morph as PmxMorph,
    MorphOffset, Tail, Vertex, V4,
};
use vrmify_formats::pmxio;
use vrmify_formats::unityasset;

use crate::logging::Logger;

/// FBX → PMX 转换错误。
#[derive(Debug, thiserror::Error)]
pub enum Fbx2PmxError {
    /// 读取 / 解析 FBX 失败。
    #[error(transparent)]
    Fbx(#[from] fbx_reader::FbxError),
    /// 输入内容不符合预期。
    #[error("{0}")]
    Format(String),
    /// 写 PMX 失败。
    #[error(transparent)]
    Pmx(#[from] pmxio::PmxError),
    /// 文件系统读写失败。
    #[error("读取失败：{0}")]
    Io(#[from] std::io::Error),
}

// ------------------------------------------------------------ alpha 模式 --

/// 贴图 alpha 处理模式。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AlphaMode {
    /// 原样保留 alpha。
    Keep,
    /// 逐张贴图判定（默认）。
    Auto,
    /// 一律去掉 alpha。
    Strip,
}

impl Default for AlphaMode {
    fn default() -> Self {
        AlphaMode::Auto
    }
}

impl AlphaMode {
    /// 小写名称（与 Python 字符串常量一致）。
    pub fn as_str(self) -> &'static str {
        match self {
            AlphaMode::Keep => "keep",
            AlphaMode::Auto => "auto",
            AlphaMode::Strip => "strip",
        }
    }

    /// 解析 `keep` / `auto` / `strip`（大小写不敏感，对应 `alpha_mode_of` 的字符串分支）。
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "keep" => Some(AlphaMode::Keep),
            "auto" => Some(AlphaMode::Auto),
            "strip" => Some(AlphaMode::Strip),
            _ => None,
        }
    }
}

impl std::fmt::Display for AlphaMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// 把界面 / 配置里拿到的值归一成三个 alpha 模式之一。
///
/// `legacy_remove_alpha` 供旧配置的布尔键 `remove_alpha` 兜底：`Some(true)` →
/// `auto`，`Some(false)` → `keep`；两边都没给时返回 `auto`（新默认）。
pub fn alpha_mode_of(value: Option<AlphaMode>, legacy_remove_alpha: Option<bool>) -> AlphaMode {
    if let Some(v) = value {
        return v;
    }
    match legacy_remove_alpha {
        Some(true) => AlphaMode::Auto,
        Some(false) => AlphaMode::Keep,
        None => AlphaMode::Auto,
    }
}

/// 去 alpha 副本的后缀。
pub const ALPHA_NOALPHA_SUFFIX: &str = "_noalpha";
/// alpha 低于它算「全透明」。
pub const ALPHA_TRANSPARENT_BELOW: u8 = 8;
/// alpha 大于等于它算「实心」。
pub const ALPHA_OPAQUE_ABOVE: u8 = 250;
/// 「几乎全是全透明」的下限。
pub const ALPHA_MOSTLY_EMPTY: f64 = 0.75;
/// 「几乎没有实心像素」的上限。
pub const ALPHA_ALMOST_NO_SOLID: f64 = 0.05;
/// 每张贴图最多采样多少个 UV。
pub const ALPHA_MAX_SAMPLES: usize = 4000;
/// 没有 UV 时更保守：要求「几乎全空」才敢去。
pub const ALPHA_NOUV_EMPTY: f64 = 0.9;
/// 没有 UV 时的实心上限。
pub const ALPHA_NOUV_SOLID: f64 = 0.01;

// --------------------------------------------------------------- 缩放模式 --

/// 缩放模式。
#[derive(Clone, Debug, PartialEq)]
pub enum ScaleMode {
    /// 自动归一到约 20 MMD 单位高（Python 的 `"mmd"` / `"auto"` / `""` / `None`）。
    Mmd,
    /// 显式倍率。
    Factor(f64),
}

impl Default for ScaleMode {
    fn default() -> Self {
        ScaleMode::Mmd
    }
}

impl ScaleMode {
    /// 解析 CLI / 配置里的缩放字符串：`mmd` / `auto` / 空串 → 自动，`raw` → 1.0，
    /// 其他按数字解析。
    pub fn parse(s: &str) -> Result<Self, Fbx2PmxError> {
        match s.trim() {
            "mmd" | "auto" | "" => Ok(ScaleMode::Mmd),
            "raw" => Ok(ScaleMode::Factor(1.0)),
            other => other
                .parse::<f64>()
                .map(ScaleMode::Factor)
                .map_err(|_| Fbx2PmxError::Format(format!("无效的缩放倍率：{other:?}"))),
        }
    }
}

// ------------------------------------------------------------------ 选项 --

/// `build_model` / `convert` 的全部选项（对应 Python 版的关键字参数）。
#[derive(Clone, Debug, PartialEq)]
pub struct BuildOptions {
    /// 缩放模式，默认 [`ScaleMode::Mmd`]。
    pub scale_mode: ScaleMode,
    /// 是否 Z 取反（默认 true）。
    pub flip_z: bool,
    /// 模型名；None / 空串时用 FBX 文件名。
    pub name: Option<String>,
    /// 是否居中 / 脚底贴地（默认 true）。
    pub center: bool,
    /// 是否导出 BlendShape → PMX 表情（默认 true）。
    pub morphs: bool,
    /// 表情数量上限（None 表示不限）。
    pub max_morphs: Option<usize>,
    /// 旧配置的 `remove_alpha` 布尔键；建议用 `alpha_mode`。
    pub remove_alpha: Option<bool>,
    /// 贴图 alpha 模式；None 时看 `remove_alpha`，再退回 Auto。
    pub alpha_mode: Option<AlphaMode>,
    /// 是否按脚尖骨 / 脸部网格自动判定额外 180° 转向（默认 true）。
    pub auto_facing: bool,
    /// 手动强制额外转 180°（自动判定失败时也用它）。
    pub face_180: bool,
    /// 是否跳过完全没材质的网格（默认 true）。
    pub skip_untextured: bool,
    /// 贴图判定线程数（保留参数；当前实现顺序处理，结果相同）。
    pub threads: usize,
    /// 是否输出日志（false 时忽略传入的 Logger）。
    pub verbose: bool,
}

impl Default for BuildOptions {
    fn default() -> Self {
        BuildOptions {
            scale_mode: ScaleMode::Mmd,
            flip_z: true,
            name: None,
            center: true,
            morphs: true,
            max_morphs: None,
            remove_alpha: None,
            alpha_mode: None,
            auto_facing: true,
            face_180: false,
            skip_untextured: true,
            threads: 4,
            verbose: true,
        }
    }
}

// ------------------------------------------------------------------ 统计 --

/// 贴图处理统计（对应 Python `meta["stats"]["alpha"]` 的 dict）。
#[derive(Clone, Debug, PartialEq)]
pub struct TextureStats {
    /// 本次的 alpha 模式。
    pub mode: AlphaMode,
    /// 成功复制（或内存直通登记）的文件数。
    pub copied: usize,
    /// 实际参与判定的贴图数。
    pub weighed: usize,
    /// 去掉 alpha 的贴图数。
    pub stripped: usize,
    /// 判定保留 alpha 的贴图数。
    pub kept: usize,
    /// 本身不透明的贴图数。
    pub opaque: usize,
    /// 去 alpha 失败的数量。
    pub failed: usize,
    /// 逐张判定记录 `(源文件名, 判定, 说明)`。
    pub decisions: Vec<(String, Option<AlphaMode>, Option<String>)>,
    /// 没找到的引用贴图数。
    pub missing: usize,
    /// 源文件名 → PMX 里引用的文件名（去掉 alpha 时是 `_noalpha` 副本名）。
    pub out_names: HashMap<String, String>,
    /// 归一化绝对路径键 → PNG alpha 统计（PNG 才有）。
    pub png_alpha: HashMap<String, PngAlpha>,
    /// 源文件名 → 找到的源图绝对路径。
    pub tex_files: HashMap<String, PathBuf>,
    /// 被判定应按不透明处理的源文件名集合。
    pub opaque_bns: HashSet<String>,
}

impl Default for TextureStats {
    fn default() -> Self {
        TextureStats {
            mode: AlphaMode::Auto,
            copied: 0,
            weighed: 0,
            stripped: 0,
            kept: 0,
            opaque: 0,
            failed: 0,
            decisions: Vec::new(),
            missing: 0,
            out_names: HashMap::new(),
            png_alpha: HashMap::new(),
            tex_files: HashMap::new(),
            opaque_bns: HashSet::new(),
        }
    }
}

/// 转换统计（对应 Python `meta["stats"]` / `convert()` 返回的 dict）。
#[derive(Clone, Debug, PartialEq)]
pub struct BuildStats {
    /// 顶点数。
    pub verts: usize,
    /// 三角面数。
    pub tris: usize,
    /// 骨骼数。
    pub bones: usize,
    /// 材质（绘制段）数。
    pub materials: usize,
    /// 写出的 PMX 字节数；`build_model` 阶段为 0，`convert` 写盘后填入。
    pub bytes: usize,
    /// 表情数。
    pub morphs: usize,
    /// 实际使用的缩放倍率。
    pub scale: f64,
    /// 顶点索引宽度（字节）。
    pub vi_size: u8,
    /// 是否额外转了 180°。
    pub face_turn: bool,
    /// 朝向判定 / 设置的说明。
    pub facing_reason: String,
    /// 本次的 alpha 模式。
    pub alpha_mode: AlphaMode,
    /// 贴图处理统计。
    pub alpha: TextureStats,
    /// 最终写进 PMX 的贴图文件名列表。
    pub textures: Vec<String>,
    /// 跳过的无材质网格 `(网格名, 三角面数)`。
    pub skipped_untextured: Vec<(String, usize)>,
}

impl Default for BuildStats {
    fn default() -> Self {
        BuildStats {
            verts: 0,
            tris: 0,
            bones: 0,
            materials: 0,
            bytes: 0,
            morphs: 0,
            scale: 0.0,
            vi_size: 0,
            face_turn: false,
            facing_reason: String::new(),
            alpha_mode: AlphaMode::Auto,
            alpha: TextureStats::default(),
            textures: Vec::new(),
            skipped_untextured: Vec::new(),
        }
    }
}

/// `build_model` 的元数据（对应 Python 返回的 meta dict）。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BuildMeta {
    /// PMX 贴图索引 → 源贴图绝对路径。
    pub tex_files: BTreeMap<i32, PathBuf>,
    /// 应按不透明处理的 PMX 贴图索引。
    pub opaque_tex: BTreeSet<i32>,
    /// PNG alpha 统计（归一化绝对路径键）。
    pub png_alpha: HashMap<String, PngAlpha>,
    /// 转换统计。
    pub stats: BuildStats,
}

// ------------------------------------------------------------------ 数学 --

/// 4x4 矩阵（行主序 16 个 `f64`）。
pub type Mat4 = [f64; 16];

/// 单位矩阵。
pub fn m_ident() -> Mat4 {
    [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ]
}

/// 矩阵乘法 `a * b`（行主序）。
pub fn m_mul(a: &Mat4, b: &Mat4) -> Mat4 {
    let mut o = [0.0f64; 16];
    for i in 0..4 {
        let ai = i * 4;
        for j in 0..4 {
            o[ai + j] = a[ai] * b[j]
                + a[ai + 1] * b[4 + j]
                + a[ai + 2] * b[8 + j]
                + a[ai + 3] * b[12 + j];
        }
    }
    o
}

/// 变换点（含平移）。
pub fn m_point(m: &Mat4, p: [f64; 3]) -> [f64; 3] {
    let [x, y, z] = p;
    [
        m[0] * x + m[1] * y + m[2] * z + m[3],
        m[4] * x + m[5] * y + m[6] * z + m[7],
        m[8] * x + m[9] * y + m[10] * z + m[11],
    ]
}

/// 变换方向（不含平移）。
pub fn m_dir(m: &Mat4, p: [f64; 3]) -> [f64; 3] {
    let [x, y, z] = p;
    [
        m[0] * x + m[1] * y + m[2] * z,
        m[4] * x + m[5] * y + m[6] * z,
        m[8] * x + m[9] * y + m[10] * z,
    ]
}

/// 取矩阵平移分量。
pub fn m_translation(m: &Mat4) -> [f64; 3] {
    [m[3], m[7], m[11]]
}

fn rot_order(order: i32) -> (char, char, char) {
    match order {
        1 => ('y', 'z', 'x'),
        2 => ('x', 'z', 'y'),
        3 => ('z', 'x', 'y'),
        4 => ('y', 'x', 'z'),
        5 => ('x', 'y', 'z'),
        _ => ('z', 'y', 'x'), // 0 XYZ 与 6 SphericXYZ 都按 zyx
    }
}

/// 平移 + 旋转（度）+ 缩放，按 FBX 的 RotationOrder 约定合成。
pub fn m_trs(t: [f64; 3], rot_deg: [f64; 3], s: [f64; 3], order: i32) -> Mat4 {
    let rx = rot_deg[0].to_radians();
    let ry = rot_deg[1].to_radians();
    let rz = rot_deg[2].to_radians();
    let (cx, sx) = (rx.cos(), rx.sin());
    let (cy, sy) = (ry.cos(), ry.sin());
    let (cz, sz) = (rz.cos(), rz.sin());
    let mx: Mat4 = [
        1.0, 0.0, 0.0, 0.0, 0.0, cx, -sx, 0.0, 0.0, sx, cx, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let my: Mat4 = [
        cy, 0.0, sy, 0.0, 0.0, 1.0, 0.0, 0.0, -sy, 0.0, cy, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let mz: Mat4 = [
        cz, -sz, 0.0, 0.0, sz, cz, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let (a, b, c) = rot_order(order);
    let pick = |ch: char| -> Mat4 {
        match ch {
            'x' => mx,
            'y' => my,
            _ => mz,
        }
    };
    let mut r = m_mul(&pick(a), &m_mul(&pick(b), &pick(c)));
    for i in 0..3 {
        for j in 0..3 {
            r[i * 4 + j] *= s[j];
        }
    }
    r[3] = t[0];
    r[7] = t[1];
    r[11] = t[2];
    r
}

/// 欧拉角（度）→ 纯旋转矩阵。默认 order=0 即 XYZ 顺序（Rz·Ry·Rx）。
pub fn m_rot(rot_deg: [f64; 3], order: i32) -> Mat4 {
    m_trs([0.0, 0.0, 0.0], rot_deg, [1.0, 1.0, 1.0], order)
}

/// 纯旋转矩阵的逆（3×3 转置）。注意与 Python 一样固定用默认 XYZ 顺序。
pub fn m_rot_inv(rot_deg: [f64; 3]) -> Mat4 {
    let r = m_rot(rot_deg, 0);
    let mut o = r;
    for i in 0..3 {
        for j in 0..3 {
            o[j * 4 + i] = r[i * 4 + j];
        }
    }
    o
}

/// 平移矩阵。
pub fn m_translate(v: [f64; 3]) -> Mat4 {
    let mut m = m_ident();
    m[3] = v[0];
    m[7] = v[1];
    m[11] = v[2];
    m
}

/// 缩放矩阵。
pub fn m_scale(s: [f64; 3]) -> Mat4 {
    let mut m = m_ident();
    m[0] = s[0];
    m[5] = s[1];
    m[10] = s[2];
    m
}

/// 解析 "a,b,c,...,p"（或带方括号）的 16 数矩阵字符串。
pub fn parse_matrix_str(s: &str) -> Mat4 {
    let t = s.trim().trim_matches(|c| c == '[' || c == ']');
    let mut vals = Vec::new();
    for x in t.split(',') {
        match x.parse::<f64>() {
            Ok(v) => vals.push(v),
            Err(_) => return m_ident(),
        }
    }
    if vals.len() == 16 {
        let mut out = [0.0f64; 16];
        for (i, v) in vals.into_iter().enumerate() {
            out[i] = v;
        }
        out
    } else {
        m_ident()
    }
}

// ---------------------------------------------------------- 保序映射工具 --

/// 保持插入顺序的映射（对应 Python dict 的遍历顺序）。
#[derive(Clone, Debug)]
pub struct OrderedMap<K, V> {
    order: Vec<K>,
    map: HashMap<K, V>,
}

impl<K, V> Default for OrderedMap<K, V> {
    fn default() -> Self {
        OrderedMap {
            order: Vec::new(),
            map: HashMap::new(),
        }
    }
}

impl<K: Eq + std::hash::Hash + Clone, V> OrderedMap<K, V> {
    /// 空映射。
    pub fn new() -> Self {
        Self::default()
    }

    /// 插入 / 覆盖；已存在的键不改变原位置（与 Python dict 一致）。
    pub fn insert(&mut self, k: K, v: V) -> Option<V> {
        if let Some(slot) = self.map.get_mut(&k) {
            return Some(std::mem::replace(slot, v));
        }
        self.order.push(k.clone());
        self.map.insert(k, v)
    }

    /// 取引用。
    pub fn get(&self, k: &K) -> Option<&V> {
        self.map.get(k)
    }

    /// 取可变引用。
    pub fn get_mut(&mut self, k: &K) -> Option<&mut V> {
        self.map.get_mut(k)
    }

    /// 是否包含键。
    pub fn contains_key(&self, k: &K) -> bool {
        self.map.contains_key(k)
    }

    /// 按插入顺序遍历键值。
    pub fn iter(&self) -> impl Iterator<Item = (&K, &V)> + '_ {
        self.order
            .iter()
            .map(move |k| (k, self.map.get(k).expect("保序映射的键必在表中")))
    }

    /// 按插入顺序遍历值。
    pub fn values(&self) -> impl Iterator<Item = &V> + '_ {
        self.order
            .iter()
            .map(move |k| self.map.get(k).expect("保序映射的键必在表中"))
    }

    /// 按插入顺序的键。
    pub fn keys(&self) -> impl Iterator<Item = &K> + '_ {
        self.order.iter()
    }

    /// 元素个数。
    pub fn len(&self) -> usize {
        self.order.len()
    }

    /// 是否为空。
    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }
}

// --------------------------------------------------------------- FBX Scene --

/// 一个 FBX Model 节点（网格、骨骼、根节点……）。
#[derive(Clone, Debug)]
pub struct Model {
    /// FBX id。
    pub id: i64,
    /// 清洗过的名字（NUL 之后截断）。
    pub name: String,
    /// 类名（`Mesh` / `LimbNode` / …）。
    pub cls: String,
    /// 局部矩阵。
    pub local: Mat4,
    /// 世界矩阵。
    pub world: Mat4,
    /// 父 Model 的 id。
    pub parent: Option<i64>,
    /// 子 Model 的 id（保持连接顺序）。
    pub children: Vec<i64>,
}

impl Model {
    /// 新建节点（单位矩阵、无父子）。
    pub fn new(id: i64, name: String, cls: String) -> Self {
        Model {
            id,
            name,
            cls,
            local: m_ident(),
            world: m_ident(),
            parent: None,
            children: Vec::new(),
        }
    }
}

/// 一个 Texture 节点的信息。
#[derive(Clone, Debug)]
pub struct TextureInfo {
    /// 文件名（basename）。
    pub name: String,
    /// 清洗后的原始相对路径（反斜杠换成 `/`；可能为空）。
    pub rel: Option<String>,
}

/// 一个 BlendShape → 顶点表情描述。
#[derive(Clone, Debug)]
pub struct MorphInfo {
    /// 表情名。
    pub name: String,
    /// 所属 Geometry id。
    pub geo_id: i64,
    /// 受影响的控制点下标。
    pub indexes: Vec<i64>,
    /// 与控制点一一对应的位移 / 绝对坐标（3 个 float 一组）。
    pub deltas: Vec<f64>,
}

/// 读到内存里的 FBX 场景与链接关系（对应 Python `Scene`）。
#[derive(Clone, Debug)]
pub struct Scene {
    /// FBX 文件路径。
    pub path: PathBuf,
    /// FBX 版本。
    pub ver: u32,
    /// `Objects` 下的全部节点（保持文件顺序）。
    pub objects: Vec<FbxNode>,
    /// id → `objects` 下标（只收 props[0] 为整数的节点）。
    pub byid: HashMap<i64, usize>,
    /// child_id → [parent_id…]（保持首次出现顺序，供表情收集使用）。
    pub parents: OrderedMap<i64, Vec<i64>>,
    /// 按文件顺序的 `(child, parent)` 连接。
    pub conn_list: Vec<(i64, i64)>,
    /// OP 连接的属性名。
    pub conn_prop: HashMap<(i64, i64), String>,
    /// 所有 Model（按 Objects 顺序）。
    pub models: OrderedMap<i64, Model>,
    /// Geometry id → Model id。
    pub geometry_model: OrderedMap<i64, i64>,
    /// Model id → 第一个材质 id（旧逻辑）。
    pub model_material: HashMap<i64, i64>,
    /// Model id → [材质 id…]（连接顺序）。
    pub model_materials: HashMap<i64, Vec<i64>>,
    /// Geometry id → [材质 id…]。
    pub geometry_materials: HashMap<i64, Vec<i64>>,
    /// Geometry id → Skin Deformer id。
    pub geometry_skin: HashMap<i64, i64>,
    /// Cluster id → Skin id（按连接顺序，权重累加顺序需要）。
    pub cluster_skin: OrderedMap<i64, i64>,
    /// Cluster id → 骨骼 Model id。
    pub cluster_bone: HashMap<i64, i64>,
    /// Material id → [Texture id…]。
    pub texture_materials: HashMap<i64, Vec<i64>>,
    /// Texture id → Video id。
    pub texture_video: HashMap<i64, i64>,
    /// (Material id, Texture id) → 属性名。
    pub texture_slot: HashMap<(i64, i64), String>,
    /// Texture id → 信息。
    pub textures: HashMap<i64, TextureInfo>,
    /// 收集到的 BlendShape 描述（按遍历顺序）。
    pub morphs: Vec<MorphInfo>,
}

/// 读取节点的 Properties70 → {属性名: props[4..]}（对应 `_props70`）。
pub fn props70(node: &FbxNode) -> HashMap<String, Vec<FbxProp>> {
    let mut out = HashMap::new();
    if let Some(p70) = node.get("Properties70") {
        for pr in &p70.children {
            if pr.props.len() >= 5 {
                if let Some(name) = pr.props[0].as_str() {
                    out.insert(name.to_string(), pr.props[4..].to_vec());
                }
            }
        }
    }
    out
}

fn v3_of(d: &HashMap<String, Vec<FbxProp>>, key: &str) -> Option<[f64; 3]> {
    let v = d.get(key)?;
    if v.is_empty() {
        return None;
    }
    let x = v.first()?.as_f64()?;
    let y = v.get(1)?.as_f64()?;
    let z = v.get(2)?.as_f64()?;
    Some([x, y, z])
}

fn v3_or(d: &HashMap<String, Vec<FbxProp>>, key: &str, default: [f64; 3]) -> [f64; 3] {
    v3_of(d, key).unwrap_or(default)
}

fn prop_display(p: &FbxProp) -> String {
    match p {
        FbxProp::Int(v) => v.to_string(),
        FbxProp::Float(v) => v.to_string(),
        FbxProp::Str(s) => s.clone(),
        other => format!("{other:?}"),
    }
}

fn class_of(n: &FbxNode) -> &str {
    n.props.get(2).and_then(|p| p.as_str()).unwrap_or("")
}

fn clean_name(s: &str) -> String {
    s.split('\0').next().unwrap_or("").to_string()
}

/// 剥掉 FBX 的 `Class::name` 命名空间前缀。
pub fn ns_strip(s: &str) -> String {
    s.rsplit("::").next().unwrap_or(s).to_string()
}

fn node_str_prop<'a>(node: &'a FbxNode, idx: usize) -> &'a str {
    node.props.get(idx).and_then(|p| p.as_str()).unwrap_or("")
}

fn basename_slash(s: &str) -> &str {
    s.rsplit('/').next().unwrap_or(s)
}

impl Scene {
    /// 读取并解析 FBX，建立 Model 树、链接表、贴图与表情描述。
    pub fn new(path: impl AsRef<Path>) -> Result<Scene, Fbx2PmxError> {
        let path = path.as_ref().to_path_buf();
        let (ver, mut top) = fbx_reader::load(&path)?;
        let objs_idx = top
            .iter()
            .position(|n| n.name == "Objects")
            .ok_or_else(|| Fbx2PmxError::Format("FBX 缺少 Objects 节点".to_string()))?;
        let objects = std::mem::take(&mut top[objs_idx].children);
        let conn_children: Vec<FbxNode> = top
            .iter()
            .find(|n| n.name == "Connections")
            .map(|n| n.children.clone())
            .unwrap_or_default();

        let mut byid: HashMap<i64, usize> = HashMap::new();
        for (i, c) in objects.iter().enumerate() {
            if let Some(id) = c.props.first().and_then(|p| p.as_i64()) {
                byid.insert(id, i);
            }
        }
        let mut parents: OrderedMap<i64, Vec<i64>> = OrderedMap::new();
        let mut conn_list: Vec<(i64, i64)> = Vec::new();
        let mut conn_prop: HashMap<(i64, i64), String> = HashMap::new();
        for c in &conn_children {
            if c.props.len() < 3 {
                continue;
            }
            let (Some(child), Some(parent)) = (
                c.props[1].as_i64(),
                c.props[2].as_i64(),
            ) else {
                continue;
            };
            if let Some(v) = parents.get_mut(&child) {
                v.push(parent);
            } else {
                parents.insert(child, vec![parent]);
            }
            conn_list.push((child, parent));
            if c.props.len() >= 4 && c.props[0].as_str() == Some("OP") {
                conn_prop.insert((child, parent), prop_display(&c.props[3]));
            }
        }

        let mut scene = Scene {
            path,
            ver,
            objects,
            byid,
            parents,
            conn_list,
            conn_prop,
            models: OrderedMap::new(),
            geometry_model: OrderedMap::new(),
            model_material: HashMap::new(),
            model_materials: HashMap::new(),
            geometry_materials: HashMap::new(),
            geometry_skin: HashMap::new(),
            cluster_skin: OrderedMap::new(),
            cluster_bone: HashMap::new(),
            texture_materials: HashMap::new(),
            texture_video: HashMap::new(),
            texture_slot: HashMap::new(),
            textures: HashMap::new(),
            morphs: Vec::new(),
        };
        scene.build_models();
        scene.resolve_links();
        scene.build_textures();
        scene.build_morphs();
        Ok(scene)
    }

    /// 按 id 取 `Objects` 下的节点。
    pub fn node_by_id(&self, id: i64) -> Option<&FbxNode> {
        self.byid.get(&id).and_then(|i| self.objects.get(*i))
    }

    /// 节点局部矩阵（对应 `_local_matrix`）。
    ///
    /// 按 FBX SDK 的 EvaluateLocalTransform 合成：
    /// `T · Roff · Rp · Rpre · R · Rpost⁻¹ · Rp⁻¹ · Soff · Sp · S · Sp⁻¹`。
    pub fn local_matrix(node: &FbxNode) -> Mat4 {
        let d = props70(node);
        let t = v3_or(&d, "Lcl Translation", [0.0; 3]);
        let r = v3_or(&d, "Lcl Rotation", [0.0; 3]);
        let s = v3_or(&d, "Lcl Scaling", [1.0; 3]);
        let rp = v3_of(&d, "RotationPivot");
        let pre = v3_of(&d, "PreRotation");
        let post = v3_of(&d, "PostRotation");
        let roff = v3_of(&d, "RotationOffset");
        let sp = v3_of(&d, "ScalingPivot");
        let soff = v3_of(&d, "ScalingOffset");
        let order = d
            .get("RotationOrder")
            .and_then(|v| v.first())
            .and_then(|p| p.as_f64())
            .map(|x| x as i32)
            .unwrap_or(0);
        let neg = |v: [f64; 3]| -> [f64; 3] { [-v[0], -v[1], -v[2]] };
        let mut m = m_translate(t);
        if let Some(v) = roff {
            m = m_mul(&m, &m_translate(v));
        }
        if let Some(v) = rp {
            m = m_mul(&m, &m_translate(v));
        }
        if let Some(v) = pre {
            m = m_mul(&m, &m_rot(v, 0));
        }
        m = m_mul(&m, &m_rot(r, order));
        if let Some(v) = post {
            m = m_mul(&m, &m_rot_inv(v));
        }
        if let Some(v) = rp {
            m = m_mul(&m, &m_translate(neg(v)));
        }
        if let Some(v) = soff {
            m = m_mul(&m, &m_translate(v));
        }
        if let Some(v) = sp {
            m = m_mul(&m, &m_translate(v));
        }
        m = m_mul(&m, &m_scale(s));
        if let Some(v) = sp {
            m = m_mul(&m, &m_translate(neg(v)));
        }
        m
    }

    fn build_models(&mut self) {
        let mut models: OrderedMap<i64, Model> = OrderedMap::new();
        for c in &self.objects {
            if c.name != "Model" {
                continue;
            }
            let Some(nid) = c.props.first().and_then(|p| p.as_i64()) else {
                continue;
            };
            let name = clean_name(node_str_prop(c, 1));
            let cls = class_of(c).to_string();
            let mut m = Model::new(nid, name, cls);
            m.local = Scene::local_matrix(c);
            models.insert(nid, m);
        }
        let ids: Vec<i64> = models.keys().cloned().collect();
        let mut assignments: Vec<(i64, i64)> = Vec::new();
        for nid in &ids {
            if let Some(plist) = self.parents.get(nid) {
                for pid in plist {
                    let is_free = models
                        .get(nid)
                        .map(|m| m.parent.is_none())
                        .unwrap_or(false);
                    if models.contains_key(pid) && is_free {
                        assignments.push((*nid, *pid));
                        break;
                    }
                }
            }
        }
        for (nid, pid) in assignments {
            if let Some(m) = models.get_mut(&nid) {
                m.parent = Some(pid);
            }
            if let Some(p) = models.get_mut(&pid) {
                p.children.push(nid);
            }
        }
        let roots: Vec<i64> = ids
            .iter()
            .filter(|id| {
                models
                    .get(id)
                    .map(|m| m.parent.is_none())
                    .unwrap_or(false)
            })
            .cloned()
            .collect();
        for rid in roots {
            calc_world_in(&mut models, rid, &m_ident());
        }
        self.models = models;
    }

    fn resolve_links(&mut self) {
        let mut geometry_model: OrderedMap<i64, i64> = OrderedMap::new();
        let mut model_material: HashMap<i64, i64> = HashMap::new();
        let mut model_materials: HashMap<i64, Vec<i64>> = HashMap::new();
        let mut geometry_materials: HashMap<i64, Vec<i64>> = HashMap::new();
        let mut geometry_skin: HashMap<i64, i64> = HashMap::new();
        let mut cluster_skin: OrderedMap<i64, i64> = OrderedMap::new();
        let mut cluster_bone: HashMap<i64, i64> = HashMap::new();
        let mut texture_materials: HashMap<i64, Vec<i64>> = HashMap::new();
        let mut texture_video: HashMap<i64, i64> = HashMap::new();
        let mut texture_slot: HashMap<(i64, i64), String> = HashMap::new();

        for &(child, pid) in &self.conn_list {
            let (Some(cn), Some(pn)) = (self.node_by_id(child), self.node_by_id(pid)) else {
                continue;
            };
            let cname = cn.name.as_str();
            let pname = pn.name.as_str();
            if cname == "Geometry" && pname == "Model" {
                geometry_model.insert(child, pid);
            } else if cname == "Material" && pname == "Model" {
                model_material.insert(pid, child);
                model_materials.entry(pid).or_default().push(child);
            } else if cname == "Material" && pname == "Geometry" {
                geometry_materials.entry(pid).or_default().push(child);
            } else if cname == "Deformer" && pname == "Geometry" {
                if class_of(cn) == "Skin" {
                    geometry_skin.insert(pid, child);
                }
            } else if cname == "Deformer" && pname == "Deformer" {
                if class_of(cn) == "Cluster" {
                    cluster_skin.insert(child, pid);
                }
            } else if cname == "Deformer" && pname == "Model" {
                if class_of(cn) == "Cluster" {
                    cluster_bone.insert(child, pid);
                }
            } else if cname == "Model" && pname == "Deformer" {
                if class_of(pn) == "Cluster" {
                    cluster_bone.insert(pid, child);
                }
            } else if cname == "Texture" && pname == "Material" {
                texture_materials.entry(pid).or_default().push(child);
                texture_slot.insert(
                    (pid, child),
                    self.conn_prop
                        .get(&(child, pid))
                        .cloned()
                        .unwrap_or_default(),
                );
            } else if cname == "Material" && pname == "Texture" {
                if let Some(mid) = cn.props.first().and_then(|p| p.as_i64()) {
                    texture_materials.entry(mid).or_default().push(pid);
                }
            } else if cname == "Texture" && pname == "Video" {
                texture_video.insert(child, pid);
            } else if cname == "Video" && pname == "Texture" {
                texture_video.insert(pid, child);
            }
        }
        self.geometry_model = geometry_model;
        self.model_material = model_material;
        self.model_materials = model_materials;
        self.geometry_materials = geometry_materials;
        self.geometry_skin = geometry_skin;
        self.cluster_skin = cluster_skin;
        self.cluster_bone = cluster_bone;
        self.texture_materials = texture_materials;
        self.texture_video = texture_video;
        self.texture_slot = texture_slot;
    }

    /// Model 节点的几何变换（只作用于几何体，不传给子节点）。
    pub fn geom_matrix(&self, node: Option<&FbxNode>) -> Mat4 {
        let Some(node) = node else {
            return m_ident();
        };
        let d = props70(node);
        let t = v3_or(&d, "GeometricTranslation", [0.0; 3]);
        let r = v3_or(&d, "GeometricRotation", [0.0; 3]);
        let s = v3_or(&d, "GeometricScaling", [1.0; 3]);
        m_trs(t, r, s, 0)
    }

    fn build_textures(&mut self) {
        fn file_of(node: &FbxNode) -> Option<String> {
            let d = props70(node);
            for key in ["RelativeFilename", "FileName", "Filename"] {
                if let Some(v) = d.get(key) {
                    if let Some(first) = v.first() {
                        if let Some(s) = first.as_str() {
                            return Some(s.to_string());
                        }
                    }
                }
            }
            for key in ["RelativeFilename", "FileName", "Filename"] {
                for ch in node.find(key) {
                    if let Some(s) = ch.props.first().and_then(|p| p.as_str()) {
                        if !s.trim_matches('\0').is_empty() {
                            return Some(s.to_string());
                        }
                    }
                }
            }
            None
        }

        let mut textures: HashMap<i64, TextureInfo> = HashMap::new();
        for c in &self.objects {
            if c.name != "Texture" {
                continue;
            }
            let Some(tid) = c.props.first().and_then(|p| p.as_i64()) else {
                continue;
            };
            let mut rel = file_of(c);
            if rel.is_none() {
                if let Some(vid) = self.texture_video.get(&tid).copied() {
                    if let Some(vn) = self.node_by_id(vid) {
                        rel = file_of(vn);
                    }
                }
            }
            let cleaned: Option<String> = rel.map(|r| {
                r.split('\0')
                    .next()
                    .unwrap_or("")
                    .replace('\\', "/")
            });
            let name_raw = match &cleaned {
                Some(r) if !r.is_empty() => basename_slash(r).to_string(),
                _ => clean_name(node_str_prop(c, 1)),
            };
            let name = clean_name(&name_raw);
            textures.insert(
                tid,
                TextureInfo {
                    name,
                    rel: cleaned,
                },
            );
        }
        self.textures = textures;
    }

    fn build_morphs(&mut self) {
        let mut morphs: Vec<MorphInfo> = Vec::new();
        let mut bs_geo: OrderedMap<i64, i64> = OrderedMap::new();
        let mut channels: HashMap<i64, Vec<i64>> = HashMap::new();
        let mut chan_shape: HashMap<i64, i64> = HashMap::new();

        for (child, plist) in self.parents.iter() {
            let child = *child;
            let Some(cn) = self.node_by_id(child) else {
                continue;
            };
            let cls = if matches!(cn.name.as_str(), "Deformer" | "Geometry") && cn.props.len() > 2 {
                class_of(cn)
            } else {
                ""
            };
            if cn.name == "Deformer" && cls == "BlendShape" {
                for pid in plist {
                    if self.geometry_model.contains_key(pid) {
                        bs_geo.insert(child, *pid);
                    }
                }
            } else if cn.name == "Deformer" && cls == "BlendShapeChannel" {
                for pid in plist {
                    if let Some(pn) = self.node_by_id(*pid) {
                        if pn.props.len() > 2 && class_of(pn) == "BlendShape" {
                            channels.entry(*pid).or_default().push(child);
                        }
                    }
                }
            } else if cn.name == "Geometry" && cls == "Shape" {
                for pid in plist {
                    if let Some(pn) = self.node_by_id(*pid) {
                        if pn.props.len() > 2 && class_of(pn) == "BlendShapeChannel" {
                            chan_shape.insert(*pid, child);
                        }
                    }
                }
            }
        }

        for (bsid, gid) in bs_geo.iter() {
            let Some(chids) = channels.get(bsid) else {
                continue;
            };
            for chid in chids {
                let Some(shid) = chan_shape.get(chid).copied() else {
                    continue;
                };
                let Some(sh) = self.node_by_id(shid) else {
                    continue;
                };
                let (Some(idxn), Some(vn)) = (sh.get("Indexes"), sh.get("Vertices")) else {
                    continue;
                };
                let Some(indexes) = idxn.props.first().and_then(|p| p.to_i64_vec()) else {
                    continue;
                };
                let Some(deltas) = vn.props.first().and_then(|p| p.to_f64_vec()) else {
                    continue;
                };
                if indexes.is_empty() || deltas.len() < 3 * indexes.len() {
                    continue;
                }
                let mut name = ns_strip(&clean_name(node_str_prop(sh, 1)));
                if name.is_empty() {
                    if let Some(chn) = self.node_by_id(*chid) {
                        name = ns_strip(&clean_name(node_str_prop(chn, 1)));
                    }
                }
                morphs.push(MorphInfo {
                    name,
                    geo_id: *gid,
                    indexes,
                    deltas,
                });
            }
        }
        self.morphs = morphs;
    }
}

fn calc_world_in(models: &mut OrderedMap<i64, Model>, id: i64, parent_world: &Mat4) {
    let (world, children) = {
        let Some(m) = models.get_mut(&id) else {
            return;
        };
        let w = m_mul(parent_world, &m.local);
        m.world = w;
        (w, m.children.clone())
    };
    for c in children {
        calc_world_in(models, c, &world);
    }
}

// ---------------------------------------------------------------- 控制点等 --

/// FBX PolygonVertexIndex 的一项 → 控制点下标（末位是负数，用按位取反还原）。
pub fn cp_index(pvi: &[i64], i: usize) -> i64 {
    let v = pvi[i];
    if v < 0 {
        !v
    } else {
        v
    }
}

fn table2(table: &[f64], id: i64) -> [f64; 2] {
    let n = table.len() / 2;
    if n == 0 {
        return [0.0, 0.0];
    }
    let mut i = id % n as i64;
    if i < 0 {
        i += n as i64;
    }
    let base = (i as usize) * 2;
    [
        table.get(base).copied().unwrap_or(0.0),
        table.get(base + 1).copied().unwrap_or(0.0),
    ]
}

fn table3(table: &[f64], id: i64) -> [f64; 3] {
    let n = table.len() / 3;
    if n == 0 {
        return [0.0, 0.0, 0.0];
    }
    let mut i = id % n as i64;
    if i < 0 {
        i += n as i64;
    }
    let base = (i as usize) * 3;
    [
        table.get(base).copied().unwrap_or(0.0),
        table.get(base + 1).copied().unwrap_or(0.0),
        table.get(base + 2).copied().unwrap_or(0.0),
    ]
}

fn mapping_strings(node: &FbxNode) -> (String, String) {
    let get = |name: &str| -> String {
        node.get(name)
            .and_then(|n| n.props.first())
            .and_then(|p| p.as_str())
            .unwrap_or("")
            .to_string()
    };
    (get("MappingInformationType"), get("ReferenceInformationType"))
}

/// 每个多边形角点的 UV（按 PolygonVertexIndex 位置索引）。
pub fn sample_uv(node: Option<&FbxNode>, pvi: Option<&[i64]>) -> Option<Vec<[f64; 2]>> {
    let node = node?;
    let pvi = pvi?;
    let uv = node.get("UV")?;
    let table = uv.props.first()?.to_f64_vec()?;
    let idn = node.get("UVIndex");
    let (mir_s, rir_s) = mapping_strings(node);
    let n = pvi.len();
    if mir_s == "ByPolygonVertex" && rir_s == "IndexToDirect" && idn.is_some() {
        let ids = idn?.props.first()?.to_i64_vec()?;
        return Some(ids.iter().map(|&i| table2(&table, i)).collect());
    }
    if mir_s == "ByPolygonVertex" && (rir_s == "Direct" || idn.is_none()) {
        return Some((0..n).map(|i| table2(&table, i as i64)).collect());
    }
    if let Some(idn) = idn {
        if rir_s == "IndexToDirect" {
            let ids = idn.props.first()?.to_i64_vec()?;
            return Some(
                (0..n)
                    .map(|i| {
                        let cp = cp_index(pvi, i);
                        let idx = ids.get(cp as usize).copied().unwrap_or(0);
                        table2(&table, idx)
                    })
                    .collect(),
            );
        }
    }
    Some(
        (0..n)
            .map(|i| table2(&table, cp_index(pvi, i)))
            .collect(),
    )
}

/// 每个多边形角点的法线（按 PolygonVertexIndex 位置索引）。
pub fn sample_normals(node: Option<&FbxNode>, pvi: Option<&[i64]>) -> Option<Vec<[f64; 3]>> {
    let node = node?;
    let pvi = pvi?;
    let nrm = node.get("Normals")?;
    let table = nrm.props.first()?.to_f64_vec()?;
    let idn = node.get("NormalsIndex");
    let (mir_s, rir_s) = mapping_strings(node);
    let n = pvi.len();
    if mir_s == "ByPolygonVertex" && idn.is_some() {
        let ids = idn?.props.first()?.to_i64_vec()?;
        return Some(ids.iter().map(|&i| table3(&table, i)).collect());
    }
    if mir_s == "ByPolygonVertex" && rir_s == "Direct" {
        return Some((0..n).map(|i| table3(&table, i as i64)).collect());
    }
    if let Some(idn) = idn {
        if rir_s == "IndexToDirect" {
            let ids = idn.props.first()?.to_i64_vec()?;
            return Some(
                (0..n)
                    .map(|i| {
                        let cp = cp_index(pvi, i);
                        let idx = ids.get(cp as usize).copied().unwrap_or(0);
                        table3(&table, idx)
                    })
                    .collect(),
            );
        }
    }
    Some(
        (0..n)
            .map(|i| table3(&table, cp_index(pvi, i)))
            .collect(),
    )
}

/// FBX 多边形列表 → 三角形列表；每项是 ((控制点, 角点位置) ×3)。
pub fn triangulate(pvi: &[i64]) -> Vec<[(i64, usize); 3]> {
    let mut tris: Vec<[(i64, usize); 3]> = Vec::new();
    let mut cur: Vec<(i64, usize)> = Vec::new();
    for (pos, &v) in pvi.iter().enumerate() {
        let idx = if v < 0 { !v } else { v };
        cur.push((idx, pos));
        if v < 0 {
            let end = cur.len().saturating_sub(1);
            for i in 1..end {
                tris.push([cur[0], cur[i], cur[i + 1]]);
            }
            cur.clear();
        }
    }
    tris
}

/// 每个多边形在 pvi 数组里的起始下标。
pub fn polygon_starts(pvi: &[i64]) -> Vec<usize> {
    let mut starts = Vec::new();
    let mut start = 0usize;
    for (i, &v) in pvi.iter().enumerate() {
        if v < 0 {
            starts.push(start);
            start = i + 1;
        }
    }
    starts
}

fn mesh_materials(g: &FbxNode, model: &Model, scene: &Scene) -> Vec<Option<i64>> {
    let mut mats: Vec<Option<i64>> = scene
        .model_materials
        .get(&model.id)
        .cloned()
        .map(|v| v.into_iter().map(Some).collect())
        .unwrap_or_default();
    if mats.is_empty() {
        if let Some(gid) = g.props.first().and_then(|p| p.as_i64()) {
            if let Some(v) = scene.geometry_materials.get(&gid) {
                mats = v.iter().map(|m| Some(*m)).collect();
            }
        }
    }
    if mats.is_empty() {
        if let Some(m) = scene.model_material.get(&model.id) {
            mats.push(Some(*m));
        }
    }
    if mats.is_empty() {
        mats.push(None);
    }
    mats
}

fn poly_material_index(g: &FbxNode, pvi: &[i64], nmats: usize) -> Option<Vec<usize>> {
    let le = g.get("LayerElementMaterial")?;
    let midx = le.get("Materials")?;
    let ids = midx.props.first()?.to_i64_vec()?;
    let (mir_s, _rir_s) = mapping_strings(le);
    let mut poly_lens: Vec<usize> = Vec::new();
    let mut cur = 0usize;
    for &v in pvi {
        cur += 1;
        if v < 0 {
            poly_lens.push(cur);
            cur = 0;
        }
    }
    let mut tri_mat: Vec<i64> = Vec::new();
    if mir_s == "ByPolygon" {
        for (pi, &pl) in poly_lens.iter().enumerate() {
            let m = ids.get(pi).copied().unwrap_or(0);
            for _ in 0..pl.saturating_sub(2) {
                tri_mat.push(m);
            }
        }
    } else if mir_s == "ByPolygonVertex" {
        let mut corner = 0usize;
        for &pl in &poly_lens {
            let m = ids.get(corner).copied().unwrap_or(0);
            for _ in 0..pl.saturating_sub(2) {
                tri_mat.push(m);
            }
            corner += pl;
        }
    } else {
        return None;
    }
    let nmats = nmats.max(1) as i64;
    Some(
        tri_mat
            .into_iter()
            .map(|m| m.max(0).min(nmats - 1) as usize)
            .collect(),
    )
}

/// 在 root 下按文件名递归搜索（有文件数上限；对应 `_find_file`）。
pub fn find_file(root: &Path, basename: &str, limit: usize) -> Option<PathBuf> {
    let mut count = 0usize;
    let mut stack: Vec<PathBuf> = vec![root.to_path_buf()];
    while let Some(d) = stack.pop() {
        let rd = match fs::read_dir(&d) {
            Ok(r) => r,
            Err(_) => continue,
        };
        let mut dirs: Vec<PathBuf> = Vec::new();
        for ent in rd.flatten() {
            count += 1;
            if count > limit {
                return None;
            }
            let name = ent.file_name();
            let path = d.join(&name);
            if path.is_dir() {
                dirs.push(path);
            } else if name.to_string_lossy() == basename {
                return Some(path);
            }
        }
        stack.extend(dirs);
    }
    None
}

// ------------------------------------------------------------------ alpha --

/// 整张图有没有非 255 的 alpha。
pub fn has_any_transparency(alpha: Option<&[u8]>) -> bool {
    match alpha {
        Some(a) => a.iter().any(|&v| v != 255),
        None => false,
    }
}

/// 对应 Python 的 `_load_alpha` 别名：读取贴图 alpha 与 PNG 统计。
///
/// Python 版把它作为模块级变量以便测试 mock；Rust 版直接委托给
/// [`vrmify_formats::imgio::load_alpha`]，这里再保留一个同名入口。
pub fn load_alpha(src: impl AsRef<Path>) -> LoadedAlpha {
    imgio::load_alpha(src)
}

/// 对应 Python 的 `_strip_alpha` 别名：写出不含 alpha 的副本。
pub fn strip_alpha(src: impl AsRef<Path>, dst: impl AsRef<Path>) -> StripAlphaResult {
    imgio::strip_alpha(src, dst)
}

/// 整图 alpha 统计（4x4 网格降采样）→ (全透占比, 实心占比)。
pub fn alpha_stats_whole(w: u32, h: u32, alpha: &[u8]) -> Option<(f64, f64)> {
    let w = w as usize;
    let h = h as usize;
    let ws = (w / 64).max(1);
    let hs = (h / 64).max(1);
    let mut n = 0usize;
    let mut t = 0usize;
    let mut o = 0usize;
    let mut row = 0usize;
    let mut y = 0usize;
    while y < h {
        let base = y * w;
        let x0 = if ws > 1 { (row * 7) % ws } else { 0 };
        let mut x = x0;
        while x < w {
            if let Some(&a) = alpha.get(base + x) {
                n += 1;
                if a < ALPHA_TRANSPARENT_BELOW {
                    t += 1;
                } else if a >= ALPHA_OPAQUE_ABOVE {
                    o += 1;
                }
            }
            x += ws;
        }
        row += 1;
        y += hs;
    }
    if n == 0 {
        None
    } else {
        Some((t as f64 / n as f64, o as f64 / n as f64))
    }
}

/// 按材质实际用到的 UV 角点定点采样 → (全透占比, 实心占比, 采样数)。
pub fn alpha_stats_uv(
    w: u32,
    h: u32,
    alpha: &[u8],
    uvs: &[[f64; 2]],
) -> Option<(f64, f64, usize)> {
    if uvs.is_empty() {
        return None;
    }
    let step = (uvs.len() / ALPHA_MAX_SAMPLES).max(1);
    let mut t = 0usize;
    let mut o = 0usize;
    let mut n = 0usize;
    let mut i = 0usize;
    while i < uvs.len() {
        let u = uvs[i][0];
        let v = uvs[i][1];
        let x = if w > 0 {
            let mut xi = (u * w as f64).floor() as i64 % w as i64;
            if xi < 0 {
                xi += w as i64;
            }
            xi as usize
        } else {
            0
        };
        let y = if h > 0 {
            let mut yi = (v * h as f64).floor() as i64 % h as i64;
            if yi < 0 {
                yi += h as i64;
            }
            yi as usize
        } else {
            0
        };
        if let Some(&a) = alpha.get(y * w as usize + x) {
            n += 1;
            if a < ALPHA_TRANSPARENT_BELOW {
                t += 1;
            } else if a >= ALPHA_OPAQUE_ABOVE {
                o += 1;
            }
        }
        i += step;
    }
    if n == 0 {
        None
    } else {
        Some((t as f64 / n as f64, o as f64 / n as f64, n))
    }
}

/// 判定一张贴图的 alpha 是不是「真透明」→ (verdict, detail)。
pub fn decide_alpha(
    src: &Path,
    uvs: Option<&[[f64; 2]]>,
    got: Option<&AlphaInfo>,
) -> (AlphaMode, String) {
    let loaded = if got.is_none() {
        Some(imgio::load_alpha(src))
    } else {
        None
    };
    let info: &AlphaInfo = match got {
        Some(g) => g,
        None => match loaded.as_ref().and_then(|l| l.got.as_ref()) {
            Some(g) => g,
            None => return (AlphaMode::Keep, "cannot sample alpha".to_string()),
        },
    };
    let (w, h) = (info.width, info.height);
    let alpha = info.alpha.as_deref();
    if !has_any_transparency(alpha) {
        return (AlphaMode::Keep, "no transparency at all".to_string());
    }
    let alpha = alpha.unwrap();
    let whole = alpha_stats_whole(w, h, alpha);
    let used = match uvs {
        Some(u) if !u.is_empty() => alpha_stats_uv(w, h, alpha, u),
        _ => None,
    };
    if used.is_none() || whole.is_none() {
        let Some(whole) = whole else {
            return (AlphaMode::Keep, "cannot sample alpha".to_string());
        };
        let verdict = if whole.0 >= ALPHA_NOUV_EMPTY && whole.1 <= ALPHA_NOUV_SOLID {
            AlphaMode::Strip
        } else {
            AlphaMode::Keep
        };
        let detail = format!(
            "whole image transparent={:.1}% opaque={:.1}%",
            whole.0 * 100.0,
            whole.1 * 100.0
        );
        return (verdict, detail);
    }
    let used = used.unwrap();
    let detail = format!(
        "uv samples={} transparent={:.1}% opaque={:.1}% | whole transparent={:.1}% opaque={:.1}%",
        used.2,
        used.0 * 100.0,
        used.1 * 100.0,
        whole.unwrap().0 * 100.0,
        whole.unwrap().1 * 100.0
    );
    let used_junk = used.0 >= ALPHA_MOSTLY_EMPTY && used.1 <= ALPHA_ALMOST_NO_SOLID;
    let whole = whole.unwrap();
    let whole_junk = whole.0 >= ALPHA_MOSTLY_EMPTY && whole.1 <= ALPHA_ALMOST_NO_SOLID;
    let verdict = if used_junk && whole_junk {
        AlphaMode::Strip
    } else {
        AlphaMode::Keep
    };
    (verdict, detail)
}

fn split_ext(name: &str) -> (&str, &str) {
    match name.rfind('.') {
        Some(i) if i > 0 => (&name[..i], &name[i..]),
        _ => (name, ""),
    }
}

fn opaque_copy_name(basename: &str) -> String {
    let (stem, ext) = split_ext(basename);
    format!("{}{}{}", stem, ALPHA_NOALPHA_SUFFIX, ext)
}

fn abs_path(p: &Path) -> PathBuf {
    std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf())
}

fn normcase_abs(p: &Path) -> String {
    let abs = abs_path(p);
    let s = abs.to_string_lossy();
    if cfg!(windows) {
        s.replace('/', "\\").to_lowercase()
    } else {
        s.into_owned()
    }
}

/// 在文件系统里定位、判定 alpha、按需拷贝贴图（对应 `_copy_textures`）。
///
/// `out_dir = None` 时走纯内存直通（不拷贝、不写 `_noalpha` 副本），在 stats 中
/// 返回 `tex_files`（源文件名 → 源绝对路径）、`opaque_bns`、`png_alpha`。
/// `out_dir` 非空时拷贝到 `out_dir/textures/`，去 alpha 副本改名为
/// `<名>_noalpha.<ext>`。
#[allow(clippy::too_many_arguments)]
pub fn copy_textures(
    tex_list: &[String],
    fbx_path: &Path,
    out_dir: Option<&Path>,
    verbose: bool,
    alpha_mode: AlphaMode,
    alpha_uvs: &HashMap<String, Vec<[f64; 2]>>,
    known: &HashMap<String, PathBuf>,
    mut fallback: Option<&mut dyn FnMut(&str) -> Option<PathBuf>>,
    threads: usize,
    log: &mut Logger<'_>,
) -> (HashMap<String, String>, TextureStats) {
    let _ = threads;
    let mut stats = TextureStats {
        mode: alpha_mode,
        ..Default::default()
    };
    if tex_list.is_empty() {
        return (stats.out_names.clone(), stats);
    }
    let fbx_abs = abs_path(fbx_path);
    let fbx_dir = fbx_abs
        .parent()
        .unwrap_or_else(|| Path::new(""))
        .to_path_buf();
    let parent = fbx_dir
        .parent()
        .unwrap_or_else(|| Path::new(""))
        .to_path_buf();
    let search_dirs: Vec<PathBuf> = vec![
        fbx_dir.clone(),
        fbx_dir.join("textures"),
        fbx_dir.join("tex"),
        parent.clone(),
    ];
    let tex_set: HashSet<&str> = tex_list.iter().map(|s| s.as_str()).collect();
    let mut found: HashMap<String, PathBuf> = HashMap::new();
    let mut found_order: Vec<String> = Vec::new();

    for (bn, p) in known.iter() {
        if tex_set.contains(bn.as_str()) && p.is_file() {
            if !found.contains_key(bn) {
                found_order.push(bn.clone());
            }
            found.insert(bn.clone(), p.clone());
        }
    }
    for bn in tex_list {
        if found.contains_key(bn) {
            continue;
        }
        for d in &search_dirs {
            if d.as_os_str().is_empty() {
                continue;
            }
            let p = d.join(bn);
            if p.is_file() {
                if !found.contains_key(bn) {
                    found_order.push(bn.clone());
                }
                found.insert(bn.clone(), p);
                break;
            }
        }
        if found.contains_key(bn) {
            continue;
        }
        for d in [&fbx_dir, &parent] {
            if d.as_os_str().is_empty() || found.contains_key(bn) {
                continue;
            }
            if let Some(hit) = find_file(d, bn, 60000) {
                found_order.push(bn.clone());
                found.insert(bn.clone(), hit);
                break;
            }
        }
    }
    for bn in tex_list {
        if found.contains_key(bn) {
            continue;
        }
        let (stem, _) = split_ext(bn);
        for ext in [".png", ".tga", ".jpg", ".jpeg", ".bmp", ".dds"] {
            let alt = format!("{}{}", stem, ext);
            if alt.to_lowercase() == bn.to_lowercase() {
                continue;
            }
            for d in &search_dirs {
                if d.as_os_str().is_empty() {
                    continue;
                }
                let p = d.join(&alt);
                if p.is_file() {
                    found_order.push(bn.clone());
                    found.insert(bn.clone(), p);
                    break;
                }
            }
            if !found.contains_key(bn) {
                for d in [&fbx_dir, &parent] {
                    if d.as_os_str().is_empty() {
                        continue;
                    }
                    if let Some(hit) = find_file(d, &alt, 60000) {
                        found_order.push(bn.clone());
                        found.insert(bn.clone(), hit);
                        break;
                    }
                }
            }
            if found.contains_key(bn) {
                break;
            }
        }
        if !found.contains_key(bn) {
            if let Some(fb) = fallback.as_deref_mut() {
                if let Some(p) = fb(bn) {
                    if p.is_file() {
                        found_order.push(bn.clone());
                        found.insert(bn.clone(), p);
                    }
                }
            }
        }
    }
    stats.missing = tex_list.len().saturating_sub(found.len());

    if !found.is_empty() {
        let tdir: Option<PathBuf> = out_dir.map(|d| d.join("textures"));
        if let Some(td) = &tdir {
            let _ = fs::create_dir_all(td);
        }
        let items: Vec<(String, PathBuf)> = found_order
            .iter()
            .filter_map(|bn| found.get(bn).map(|p| (bn.clone(), p.clone())))
            .collect();
        let weighed: Vec<Option<(bool, Option<AlphaMode>, Option<String>, PngAlpha)>> =
            if alpha_mode == AlphaMode::Keep {
                vec![None; items.len()]
            } else {
                items
                    .iter()
                    .map(|(bn, src)| {
                        let loaded = imgio::load_alpha(src);
                        let png = loaded.png.clone();
                        let Some(info) = loaded.got.as_ref() else {
                            return Some((false, None, None, png));
                        };
                        if !has_any_transparency(info.alpha.as_deref()) {
                            return Some((false, None, None, png));
                        }
                        if alpha_mode == AlphaMode::Strip {
                            return Some((
                                true,
                                Some(AlphaMode::Strip),
                                Some("StripAll".to_string()),
                                png,
                            ));
                        }
                        let (verdict, detail) = decide_alpha(
                            src,
                            alpha_uvs.get(bn).map(|v| v.as_slice()),
                            Some(info),
                        );
                        Some((true, Some(verdict), Some(detail), png))
                    })
                    .collect()
            };

        for ((bn, src), w) in items.iter().zip(weighed.into_iter()) {
            let real = src
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            stats.tex_files.insert(bn.clone(), src.clone());
            let mut refname = real.clone();
            let mut out_bn = real.clone();
            let mut wrote_copy = false;
            let mut png = PngAlpha::NotComputed;
            let mut strip_this = false;
            if let Some((has_a, verdict, detail, png_val)) = w {
                png = png_val;
                if !has_a {
                    stats.opaque += 1;
                } else if alpha_mode != AlphaMode::Strip {
                    stats.weighed += 1;
                }
                if has_a {
                    stats.decisions.push((bn.clone(), verdict, detail));
                    if verdict != Some(AlphaMode::Strip) {
                        stats.kept += 1;
                    } else {
                        strip_this = true;
                        stats.opaque_bns.insert(bn.clone());
                        if tdir.is_none() {
                            stats.stripped += 1;
                        } else {
                            out_bn = opaque_copy_name(&real);
                            let dst = tdir.as_ref().unwrap().join(&out_bn);
                            match imgio::strip_alpha(src, &dst) {
                                StripAlphaResult::Stripped => {
                                    stats.stripped += 1;
                                    refname = out_bn.clone();
                                    wrote_copy = true;
                                }
                                StripAlphaResult::Failed => {
                                    stats.failed += 1;
                                    out_bn = real.clone();
                                }
                                StripAlphaResult::NoAlpha => {
                                    out_bn = real.clone();
                                }
                            }
                        }
                    }
                }
            }
            if tdir.is_none() {
                stats.out_names.insert(bn.clone(), refname);
                if !strip_this && png != PngAlpha::NotComputed {
                    stats.png_alpha.insert(normcase_abs(src), png);
                }
                continue;
            }
            let td = tdir.as_ref().unwrap();
            let dst = td.join(&out_bn);
            if wrote_copy {
                stats.copied += 1;
                stats.out_names.insert(bn.clone(), refname);
                continue;
            }
            let same = abs_path(src) == abs_path(&dst);
            let copy_res: Result<(), std::io::Error> = if same {
                Ok(())
            } else {
                fs::copy(src, &dst).map(|_| ())
            };
            if copy_res.is_err() {
                continue;
            }
            stats.copied += 1;
            stats.out_names.insert(bn.clone(), refname);
            if png != PngAlpha::NotComputed {
                stats.png_alpha.insert(normcase_abs(&dst), png);
            }
        }
    }

    if verbose && !tex_list.is_empty() {
        if stats.copied > 0 {
            log.log(
                format!(
                    "贴图：已复制 {} / {} 个文件到 textures 文件夹",
                    stats.copied,
                    tex_list.len()
                ),
                None,
            );
        }
        match alpha_mode {
            AlphaMode::Keep => {}
            AlphaMode::Strip => {
                log.log(
                    format!("贴图：已去除 {} 张贴图的透明通道", stats.stripped),
                    None,
                );
            }
            AlphaMode::Auto => {
                log.log(
                    format!(
                        "贴图透明通道：去除 {} 张，保留 {} 张，{} 张本身不透明",
                        stats.stripped, stats.kept, stats.opaque
                    ),
                    None,
                );
                if stats.failed > 0 {
                    log.log(
                        format!(
                            "贴图：{} 张去除透明通道失败，已使用原图",
                            stats.failed
                        ),
                        None,
                    );
                }
            }
        }
        if stats.missing > 0 {
            log.log(
                format!(
                    "贴图：{} 个引用的文件未找到（可稍后放入 textures 文件夹）",
                    stats.missing
                ),
                None,
            );
        }
    }
    (stats.out_names.clone(), stats)
}

fn mesh_has_no_material(
    g: &FbxNode,
    model: &Model,
    scene: &Scene,
    mats: Option<&[Option<i64>]>,
) -> bool {
    let owned;
    let mats: &[Option<i64>] = match mats {
        Some(m) => m,
        None => {
            owned = mesh_materials(g, model, scene);
            &owned
        }
    };
    if mats.is_empty() {
        return true;
    }
    mats.iter().all(|m| m.is_none())
}

// --------------------------------------------------------------- 替换网格 --

/// 一个网格的统计信息（供 [`alternate_groups`] 找互为替换的网格）。
#[derive(Clone, Debug)]
pub struct MeshRecord {
    /// 模型名。
    pub name: String,
    /// 顶点数。
    pub nv: usize,
    /// 三角面数。
    pub nt: usize,
    /// 包围盒最小点。
    pub lo: [f64; 3],
    /// 包围盒最大点。
    pub hi: [f64; 3],
    /// 属于该网格的绘制段下标。
    pub segs: Vec<usize>,
}

/// 找「互为替换」的网格（顶点数、三角面数相同，包围盒几乎重合）。
///
/// 返回 `[(主网格下标, [替换网格下标…])]`；主网格优先选名字里带
/// normal / nomal / default / base / neutral 的，否则第一个。
pub fn alternate_groups(records: &[MeshRecord]) -> Vec<(usize, Vec<usize>)> {
    let mut groups: Vec<(usize, Vec<usize>)> = Vec::new();
    let mut used: HashSet<usize> = HashSet::new();
    for i in 0..records.len() {
        let a = &records[i];
        if used.contains(&i) || a.nv < 20 {
            continue;
        }
        let mut grp = vec![i];
        for j in (i + 1)..records.len() {
            let b = &records[j];
            if used.contains(&j) || (b.nv, b.nt) != (a.nv, a.nt) {
                continue;
            }
            let mut ext = 1e-6f64;
            for k in 0..3 {
                ext = ext.max(a.hi[k] - a.lo[k]);
            }
            let ok = (0..3).all(|k| {
                (a.lo[k] - b.lo[k]).abs() <= 0.05 * ext
                    && (a.hi[k] - b.hi[k]).abs() <= 0.05 * ext
            });
            if ok {
                grp.push(j);
            }
        }
        if grp.len() < 2 {
            continue;
        }
        for k in &grp {
            used.insert(*k);
        }
        let prim = grp
            .iter()
            .copied()
            .find(|&k| {
                let nm = records[k].name.to_lowercase();
                ["normal", "nomal", "default", "base", "neutral"]
                    .iter()
                    .any(|w| nm.contains(w))
            })
            .unwrap_or(grp[0]);
        let alts: Vec<usize> = grp.iter().copied().filter(|&k| k != prim).collect();
        groups.push((prim, alts));
    }
    groups
}

const NOT_DIFFUSE: [&str; 17] = [
    "normal", "_nrm", "_nor", "_norm", "bump", "_spec", "specular", "_rough", "_metal", "_ao",
    "occlusion", "emiss", "_env", "env2", "matcap", "_mask", "_ramp",
];

const DIFFUSE_SLOTS: [&str; 6] = [
    "diffusecolor",
    "diffuse",
    "basecolor",
    "maps|base_color_map",
    "maya|diffusetexture",
    "3dsmax|parameters|base_color_map",
];

const NON_DIFFUSE_SLOT_PREFIXES: [&str; 6] = [
    "normal",
    "bump",
    "specular",
    "reflection",
    "emissive",
    "transparent",
];

/// 一个材质挂了好几张贴图时选哪张当底色（对应 `_pick_diffuse`）。
pub fn pick_diffuse(scene: &Scene, mat_id: i64, tids: &[i64]) -> Option<String> {
    let texs: Vec<(i64, &TextureInfo)> = tids
        .iter()
        .filter_map(|tid| scene.textures.get(tid).map(|t| (*tid, t)))
        .collect();
    if texs.is_empty() {
        return None;
    }
    for (tid, t) in &texs {
        let slot = scene
            .texture_slot
            .get(&(mat_id, *tid))
            .map(|s| s.to_lowercase())
            .unwrap_or_default();
        if DIFFUSE_SLOTS.contains(&slot.as_str()) {
            return Some(t.name.clone());
        }
    }
    for (_, t) in &texs {
        let n = t.name.to_lowercase();
        if ["diffuse", "albedo", "basecolor", "base_color"]
            .iter()
            .any(|k| n.contains(k))
        {
            return Some(t.name.clone());
        }
    }
    for (tid, t) in &texs {
        let n = t.name.to_lowercase();
        let slot = scene
            .texture_slot
            .get(&(mat_id, *tid))
            .map(|s| s.to_lowercase())
            .unwrap_or_default();
        if !NOT_DIFFUSE.iter().any(|k| n.contains(k))
            && !NON_DIFFUSE_SLOT_PREFIXES
                .iter()
                .any(|p| slot.starts_with(p))
        {
            return Some(t.name.clone());
        }
    }
    Some(texs[0].1.name.clone())
}

// ------------------------------------------------------------------ 朝向 --

/// 脚尖骨的名字特征（刻意排除 ToeTwist / ToeNub 这类不是尖端的骨）。
pub fn looks_like_toe(name: &str) -> bool {
    if name.is_empty() {
        return false;
    }
    let low = name.to_lowercase();
    if ["toetip", "toe_nub", "toeend", "toetwist"]
        .iter()
        .any(|t| low.contains(t))
    {
        return false;
    }
    low.contains("toe")
        || name.contains("つま先")
        || name.contains("爪先")
        || low.contains("ball")
}

/// 「一定长在正面」的网格名特征：脸 / 眼 / 瞳 / 眉 / 睫 / 嘴 / 鼻。
pub fn looks_like_face(name: &str) -> bool {
    if name.is_empty() {
        return false;
    }
    let low = name.to_lowercase();
    if [
        "face", "eye", "pupil", "iris", "brow", "lash", "mouth", "nose", "lip",
    ]
    .iter()
    .any(|t| low.contains(t))
    {
        return true;
    }
    ["顔", "脸", "臉", "眼", "瞳", "眉", "睫", "口", "鼻"]
        .iter()
        .any(|t| name.contains(t))
}

fn detect_forward_by_toe(scene: &Scene, bones: &[Model]) -> (Option<bool>, String) {
    let mut sx = 0.0f64;
    let mut sz = 0.0f64;
    let mut n = 0usize;
    let mut hit: Vec<String> = Vec::new();
    for m in bones {
        if !looks_like_toe(&m.name) {
            continue;
        }
        let Some(pid) = m.parent else {
            continue;
        };
        let Some(p) = scene.models.get(&pid) else {
            continue;
        };
        if p.cls != "LimbNode" {
            continue;
        }
        let tp = m_translation(&m.world);
        let pp = m_translation(&p.world);
        let dx = tp[0] - pp[0];
        let dz = tp[2] - pp[2];
        if dx.abs() + dz.abs() < 1e-9 {
            continue;
        }
        sx += dx;
        sz += dz;
        n += 1;
        if hit.len() < 4 {
            hit.push(m.name.clone());
        }
    }
    if n == 0 {
        return (None, "未找到脚尖骨骼".to_string());
    }
    let mx = sx / n as f64;
    let mz = sz / n as f64;
    let names = hit.join("、");
    if mx.abs() > mz.abs() {
        return (
            None,
            format!("脚尖骨骼（{}）朝向 X 轴，旋转 180° 无法修正", names),
        );
    }
    let need = mz < 0.0;
    (
        Some(need),
        format!(
            "按脚尖骨骼（{}）判定正面朝 {}",
            names,
            if need { "-Z" } else { "+Z" }
        ),
    )
}

fn detect_forward_by_face_meshes(scene: &Scene) -> (Option<bool>, String) {
    let mut face_z = 0.0f64;
    let mut face_n = 0usize;
    let mut all_z = 0.0f64;
    let mut all_n = 0usize;
    let mut left: Option<f64> = None;
    let mut right: Option<f64> = None;
    for (gid, mid) in scene.geometry_model.iter() {
        if all_n > 40000 {
            continue;
        }
        let Some(g) = scene.node_by_id(*gid) else {
            continue;
        };
        let Some(model) = scene.models.get(mid) else {
            continue;
        };
        let is_face = looks_like_face(&model.name);
        let Some(verts) = g.get("Vertices") else {
            continue;
        };
        let w = m_mul(&model.world, &scene.geom_matrix(scene.node_by_id(*mid)));
        let v = match verts.props.first().and_then(|p| p.to_f64_vec()) {
            Some(v) => v,
            None => continue,
        };
        let nverts = v.len() / 3;
        let step = (nverts / 200).max(1);
        let mut i = 0usize;
        while i < nverts {
            let p = m_point(&w, [v[i * 3], v[i * 3 + 1], v[i * 3 + 2]]);
            all_z += p[2];
            all_n += 1;
            left = Some(match left {
                Some(l) => l.min(p[0]),
                None => p[0],
            });
            right = Some(match right {
                Some(r) => r.max(p[0]),
                None => p[0],
            });
            if is_face {
                face_z += p[2];
                face_n += 1;
            }
            i += step;
        }
    }
    if face_n < 8 || all_n < 8 {
        return (None, "脸部网格过少".to_string());
    }
    let dz = face_z / face_n as f64 - all_z / all_n as f64;
    let width = match (left, right) {
        (Some(l), Some(r)) => r - l,
        _ => 0.0,
    };
    if width > 0.0 && dz.abs() < width * 0.02 {
        return (None, "脸部网格前后偏移不明显".to_string());
    }
    let need = dz < 0.0;
    (
        Some(need),
        format!(
            "按脸部网格的位置判定正面朝 {}",
            if need { "-Z" } else { "+Z" }
        ),
    )
}

/// 要不要额外转 180°（等价于 C# 的 Rot180Y）→ (bool|None, 依据说明)。
///
/// 脚尖骨骼判据优先，脸部网格兜底；都判不出返回 None。
pub fn detect_forward_turn(scene: &Scene, bones: Option<&[Model]>) -> (Option<bool>, String) {
    let owned;
    let bones: &[Model] = match bones {
        Some(b) => b,
        None => {
            owned = scene
                .models
                .values()
                .filter(|m| m.cls == "LimbNode")
                .cloned()
                .collect::<Vec<_>>();
            &owned
        }
    };
    let (need, why) = detect_forward_by_toe(scene, bones);
    if need.is_some() {
        return (need, why);
    }
    let (need2, why2) = detect_forward_by_face_meshes(scene);
    (need2, format!("{}；{}", why, why2))
}

// ------------------------------------------------------------- 旋转 / 量化 --

fn xfd(d: [f64; 3], turn: bool, flip_z: bool) -> [f64; 3] {
    let [mut x, y, mut z] = d;
    if turn {
        x = -x;
        if !flip_z {
            z = -z;
        }
    } else if flip_z {
        z = -z;
    }
    [x, y, z]
}

fn xf(p: [f64; 3], turn: bool, flip_z: bool, scale: f64) -> [f64; 3] {
    let d = xfd(p, turn, flip_z);
    [d[0] * scale, d[1] * scale, d[2] * scale]
}

fn round_half_even(v: f64) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    let f = v.floor();
    let d = v - f;
    if d > 0.5 {
        f + 1.0
    } else if d < 0.5 {
        f
    } else if (f as i64) % 2 == 0 {
        f
    } else {
        f + 1.0
    }
}

/// Python `round(x, digits)` 的量化近似（用于顶点去重键）。
fn quantize(x: f64, digits: i32) -> i64 {
    let m = 10f64.powi(digits);
    round_half_even(x * m) as i64
}

fn index_size(count: usize, signed: bool) -> u8 {
    if signed {
        if count <= 127 {
            1
        } else if count <= 32767 {
            2
        } else {
            4
        }
    } else if count <= 255 {
        1
    } else if count <= 65535 {
        2
    } else {
        4
    }
}

fn bone_depth(scene: &Scene, m: &Model) -> (usize, String) {
    let mut d = 0usize;
    let mut p = m.parent;
    while let Some(pid) = p {
        d += 1;
        p = scene.models.get(&pid).and_then(|x| x.parent);
    }
    (d, m.name.clone())
}

fn unity_tex(
    cache: &mut Option<HashMap<String, PathBuf>>,
    dir: &Path,
    mat_name: &str,
) -> Option<PathBuf> {
    if cache.is_none() {
        *cache = Some(unityasset::material_textures(dir));
    }
    cache
        .as_ref()
        .and_then(|m| m.get(mat_name).cloned())
}

// ------------------------------------------------------------------ 主体 --

struct MeshData {
    gid: i64,
    model: Model,
    verts: Vec<f64>,
    tris: Vec<[(i64, usize); 3]>,
    uv: Option<Vec<[f64; 2]>>,
    nrm: Option<Vec<[f64; 3]>>,
    nverts: usize,
    mats: Vec<Option<i64>>,
    poly_mat: Option<Vec<usize>>,
    geom: Mat4,
}

struct PVertex {
    pos: [f64; 3],
    normal: [f64; 3],
    uv: [f64; 2],
    weights: Vec<(i64, f64)>,
}

struct Segment {
    mat_entry: usize,
    start: usize,
    cnt: usize,
    mesh_name: String,
}

/// FBX Scene → 内存 PMX 模型与元数据（对应 Python `build_model`）。
///
/// `out_dir = None` 时走纯内存直通（不拷贝贴图、不写 PMX 文件），供转 VRM
/// 直接消费；`out_dir` 非空时同时把贴图拷入 `out_dir/textures/`。
pub fn build_model(
    scene: &Scene,
    opts: &BuildOptions,
    log: &mut Logger<'_>,
    out_dir: Option<&Path>,
) -> Result<(PmxModel, BuildMeta), Fbx2PmxError> {
    let alpha_mode = alpha_mode_of(opts.alpha_mode, opts.remove_alpha);

    // ---- 收集网格（按名字排序，顺序稳定）
    let mut geo_ids: Vec<i64> = Vec::new();
    for n in &scene.objects {
        if n.name == "Geometry" {
            if let Some(id) = n.props.first().and_then(|p| p.as_i64()) {
                if scene.geometry_model.contains_key(&id) {
                    geo_ids.push(id);
                }
            }
        }
    }
    geo_ids.sort_by(|a, b| {
        let an = scene
            .node_by_id(*a)
            .and_then(|n| n.props.get(1))
            .and_then(|p| p.as_str())
            .unwrap_or("");
        let bn = scene
            .node_by_id(*b)
            .and_then(|n| n.props.get(1))
            .and_then(|p| p.as_str())
            .unwrap_or("");
        an.cmp(bn)
    });

    // ---- 骨骼顺序 = LimbNode 的 Model 顺序（父在前），按 (深度, 名字) 排序
    let mut bone_with_key: Vec<(usize, String, Model)> = scene
        .models
        .values()
        .filter(|m| m.cls == "LimbNode")
        .map(|m| {
            let (d, nm) = bone_depth(scene, m);
            (d, nm, m.clone())
        })
        .collect();
    bone_with_key.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut bones: Vec<Model> = bone_with_key.into_iter().map(|(_, _, m)| m).collect();
    if bones.is_empty() {
        bones.push(Model::new(0, "Root".to_string(), "LimbNode".to_string()));
    }
    let bone_index: HashMap<i64, usize> = bones
        .iter()
        .enumerate()
        .map(|(i, m)| (m.id, i))
        .collect();

    // ---- 朝向
    let (turn, facing_reason) = if opts.auto_facing {
        let (t, why) = detect_forward_turn(scene, Some(&bones));
        match t {
            Some(v) => (v, why),
            None => {
                let v = opts.face_180;
                (
                    v,
                    format!(
                        "{}，无法自动判定，按设置{}",
                        why,
                        if v { "旋转 180°" } else { "不旋转" }
                    ),
                )
            }
        }
    } else {
        let v = opts.face_180;
        (
            v,
            format!(
                "未启用自动判定，按设置{}",
                if v { "旋转 180°" } else { "不旋转" }
            ),
        )
    };
    if opts.verbose {
        log.log(
            format!(
                "朝向：{}{}",
                facing_reason,
                if turn { "，旋转 180°" } else { "" }
            ),
            None,
        );
    }

    // ---- 每个网格的数据
    let mut mesh_data: Vec<MeshData> = Vec::new();
    let mut skipped_untextured: Vec<(String, usize)> = Vec::new();
    for gid in &geo_ids {
        let g = scene
            .node_by_id(*gid)
            .ok_or_else(|| Fbx2PmxError::Format(format!("找不到几何体节点 {gid}")))?;
        let mid = *scene
            .geometry_model
            .get(gid)
            .ok_or_else(|| Fbx2PmxError::Format(format!("几何体 {gid} 没有 Model 连接")))?;
        let model = scene
            .models
            .get(&mid)
            .ok_or_else(|| Fbx2PmxError::Format(format!("找不到 Model {mid}")))?
            .clone();
        let verts = g
            .get("Vertices")
            .and_then(|n| n.props.first())
            .and_then(|p| p.to_f64_vec())
            .ok_or_else(|| Fbx2PmxError::Format(format!("几何体 {gid} 缺少 Vertices")))?;
        let pvi = g
            .get("PolygonVertexIndex")
            .and_then(|n| n.props.first())
            .and_then(|p| p.to_i64_vec())
            .ok_or_else(|| {
                Fbx2PmxError::Format(format!("几何体 {gid} 缺少 PolygonVertexIndex"))
            })?;
        let nverts = verts.len() / 3;
        let tris = triangulate(&pvi);
        let mats = mesh_materials(g, &model, scene);
        if opts.skip_untextured && mesh_has_no_material(g, &model, scene, Some(&mats)) {
            skipped_untextured.push((model.name.clone(), tris.len()));
            if opts.verbose {
                log.log(
                    format!(
                        "跳过无材质的网格 {}（{} 个三角面，通常是特效面片）",
                        model.name,
                        tris.len()
                    ),
                    None,
                );
            }
            continue;
        }
        let uv = sample_uv(g.get("LayerElementUV"), Some(&pvi));
        let nrm = sample_normals(g.get("LayerElementNormal"), Some(&pvi));
        let poly_mat = poly_material_index(g, &pvi, mats.len());
        let geom = scene.geom_matrix(scene.node_by_id(mid));
        mesh_data.push(MeshData {
            gid: *gid,
            model,
            verts,
            tris,
            uv,
            nrm,
            nverts,
            mats,
            poly_mat,
            geom,
        });
    }

    // ---- 缩放：MMD 惯例让角色约 20 单位高
    let scale = match opts.scale_mode {
        ScaleMode::Mmd => {
            let mut first = true;
            let mut ymax = 0.0f64;
            let mut ymin = 0.0f64;
            for md in &mesh_data {
                let w = &md.model.world;
                for i in 0..md.nverts {
                    let y = m_point(
                        w,
                        [
                            md.verts[i * 3],
                            md.verts[i * 3 + 1],
                            md.verts[i * 3 + 2],
                        ],
                    )[1];
                    if first {
                        ymax = y;
                        ymin = y;
                        first = false;
                    } else {
                        if y > ymax {
                            ymax = y;
                        }
                        if y < ymin {
                            ymin = y;
                        }
                    }
                }
            }
            let height = ymax - ymin;
            if height > 1e-6 {
                20.0 / height
            } else {
                1.0
            }
        }
        ScaleMode::Factor(s) => s,
    };

    // ---- 构建顶点 / 三角面 / 绘制段
    let mut pmx_verts: Vec<PVertex> = Vec::new();
    let mut pmx_tris: Vec<[usize; 3]> = Vec::new();
    let mut segments: Vec<Segment> = Vec::new();
    let mut geo_cp_to_pmx: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    let mut geo_w: HashMap<i64, Mat4> = HashMap::new();
    let mut uv_by_mat: HashMap<Option<i64>, Vec<[f64; 2]>> = HashMap::new();

    let mut weights_of_geo: HashMap<i64, HashMap<i64, Vec<(i64, f64)>>> = HashMap::new();
    for gid in &geo_ids {
        let mut acc: HashMap<i64, Vec<(i64, f64)>> = HashMap::new();
        if let Some(&skin) = scene.geometry_skin.get(gid) {
            for (cid, sid) in scene.cluster_skin.iter() {
                if *sid != skin {
                    continue;
                }
                let Some(&bind) = scene.cluster_bone.get(cid) else {
                    continue;
                };
                if !bone_index.contains_key(&bind) {
                    continue;
                }
                let Some(cl) = scene.node_by_id(*cid) else {
                    continue;
                };
                let (Some(idn), Some(wn)) = (cl.get("Indexes"), cl.get("Weights")) else {
                    continue;
                };
                let (Some(ids), Some(ws)) = (
                    idn.props.first().and_then(|p| p.to_i64_vec()),
                    wn.props.first().and_then(|p| p.to_f64_vec()),
                ) else {
                    continue;
                };
                for (vi, wt) in ids.iter().zip(ws.iter()) {
                    if *wt <= 0.0 {
                        continue;
                    }
                    acc.entry(*vi).or_default().push((bind, *wt));
                }
            }
        }
        weights_of_geo.insert(*gid, acc);
    }

    let mut vbase = 0usize;
    let mut mesh_records: Vec<MeshRecord> = Vec::new();
    let mut mat_entries: Vec<Option<i64>> = Vec::new();
    for md in &mesh_data {
        let gid = md.gid;
        let model = &md.model;
        let w = m_mul(&model.world, &md.geom);
        geo_w.insert(gid, w);
        let v = &md.verts;
        let uv = md.uv.as_deref();
        let nrm = md.nrm.as_deref();
        let acc = weights_of_geo.get(&gid);
        let rigid_bone: Option<i64> = if acc.map(|a| a.is_empty()).unwrap_or(true) {
            let mut p = model.parent;
            let mut rb = None;
            while let Some(pid) = p {
                if bone_index.contains_key(&pid) {
                    rb = Some(pid);
                    break;
                }
                p = scene.models.get(&pid).and_then(|pm| pm.parent);
            }
            rb
        } else {
            None
        };
        let mats = &md.mats;
        let poly_mat = md.poly_mat.as_deref();
        type DedupKey = (i64, i64, i64, Option<(i64, i64, i64)>);
        let mut key_map: HashMap<DedupKey, usize> = HashMap::new();
        let mut mesh_tris: Vec<(usize, [usize; 3])> = Vec::new();
        for (ti, tri) in md.tris.iter().enumerate() {
            let mat_idx = poly_mat
                .and_then(|pm| pm.get(ti).copied())
                .unwrap_or(0);
            let mut out: [usize; 3] = [0; 3];
            for (ci, &(cp, corner)) in tri.iter().enumerate() {
                let nval: Option<[f64; 3]> = nrm.and_then(|n| n.get(corner).copied());
                let uval: [f64; 2] = uv
                    .and_then(|u| u.get(corner).copied())
                    .unwrap_or([0.0, 0.0]);
                let mat_key = mats.get(mat_idx).copied().flatten();
                let uv_list = uv_by_mat.entry(mat_key).or_default();
                if uv_list.len() < 20000 {
                    uv_list.push([uval[0], 1.0 - uval[1]]);
                }
                let nkey = nval.map(|n| {
                    (
                        quantize(n[0], 4),
                        quantize(n[1], 4),
                        quantize(n[2], 4),
                    )
                });
                let key: DedupKey = (
                    cp,
                    quantize(uval[0], 5),
                    quantize(uval[1], 5),
                    nkey,
                );
                let j = if let Some(&j) = key_map.get(&key) {
                    j
                } else {
                    let cpi = cp as usize;
                    let base = [
                        *v.get(cpi * 3).unwrap_or(&0.0),
                        *v.get(cpi * 3 + 1).unwrap_or(&0.0),
                        *v.get(cpi * 3 + 2).unwrap_or(&0.0),
                    ];
                    let ppos = xf(m_point(&w, base), turn, opts.flip_z, scale);
                    let nd = if let Some(nval) = nval {
                        let d = m_dir(&w, nval);
                        let ln = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                        let ln = if ln == 0.0 { 1.0 } else { ln };
                        let dd = [d[0] / ln, d[1] / ln, d[2] / ln];
                        xfd(dd, turn, opts.flip_z)
                    } else {
                        [0.0, 1.0, 0.0]
                    };
                    let mut wl: Vec<(i64, f64)> = acc
                        .and_then(|a| a.get(&cp))
                        .cloned()
                        .unwrap_or_default();
                    wl.sort_by(|a, b| {
                        b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal)
                    });
                    wl.truncate(4);
                    if wl.is_empty() {
                        let b = rigid_bone.unwrap_or_else(|| bones[0].id);
                        wl.push((b, 1.0));
                    }
                    let tot: f64 = wl.iter().map(|x| x.1).sum();
                    let tot = if tot == 0.0 { 1.0 } else { tot };
                    for x in &mut wl {
                        x.1 /= tot;
                    }
                    let j = pmx_verts.len();
                    key_map.insert(key, j);
                    pmx_verts.push(PVertex {
                        pos: ppos,
                        normal: nd,
                        uv: [uval[0], 1.0 - uval[1]],
                        weights: wl,
                    });
                    geo_cp_to_pmx.entry((gid, cp)).or_default().push(j);
                    j
                };
                out[ci] = j;
            }
            mesh_tris.push((mat_idx, out));
        }
        let tri_before = pmx_tris.len();
        for (mi, mat_id) in mats.iter().enumerate() {
            let grp: Vec<[usize; 3]> = mesh_tris
                .iter()
                .filter(|(m, _)| *m == mi)
                .map(|(_, t)| *t)
                .collect();
            if grp.is_empty() {
                continue;
            }
            let mi_idx = mat_entries.len();
            mat_entries.push(*mat_id);
            let start = pmx_tris.len();
            pmx_tris.extend(grp.iter().copied());
            segments.push(Segment {
                mat_entry: mi_idx,
                start,
                cnt: grp.len(),
                mesh_name: model.name.clone(),
            });
        }
        if pmx_verts.len() > vbase {
            let ps = &pmx_verts[vbase..];
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            for pv in ps {
                for k in 0..3 {
                    lo[k] = lo[k].min(pv.pos[k]);
                    hi[k] = hi[k].max(pv.pos[k]);
                }
            }
            mesh_records.push(MeshRecord {
                name: model.name.clone(),
                nv: pmx_verts.len() - vbase,
                nt: pmx_tris.len() - tri_before,
                lo,
                hi,
                segs: segments
                    .iter()
                    .filter(|sg| sg.start >= tri_before)
                    .map(|sg| sg.mat_entry)
                    .collect(),
            });
        }
        vbase = pmx_verts.len();
    }

    // ---- 互为替换的网格
    let alt_groups = alternate_groups(&mesh_records);
    let hidden_segs: HashSet<usize> = alt_groups
        .iter()
        .flat_map(|(_, alts)| {
            alts.iter().flat_map(|&ai| {
                mesh_records
                    .get(ai)
                    .map(|r| r.segs.clone())
                    .unwrap_or_default()
            })
        })
        .collect();
    if !alt_groups.is_empty() && opts.verbose {
        for (pi, alts) in &alt_groups {
            let prim_name = mesh_records
                .get(*pi)
                .map(|r| r.name.clone())
                .unwrap_or_default();
            let alt_names: Vec<String> = alts
                .iter()
                .filter_map(|&ai| mesh_records.get(ai).map(|r| r.name.clone()))
                .collect();
            log.log(
                format!(
                    "替换网格：显示 {}，{} 默认隐藏并做成切换表情",
                    prim_name,
                    alt_names.join("、")
                ),
                None,
            );
        }
    }

    // ---- 绕序检查
    let mut pmx_faces: Vec<u32> = pmx_tris
        .iter()
        .flat_map(|t| t.iter().map(|&i| i as u32))
        .collect();
    let positions: Vec<[f64; 3]> = pmx_verts.iter().map(|pv| pv.pos).collect();
    let normals: Vec<[f64; 3]> = pmx_verts.iter().map(|pv| pv.normal).collect();
    let (flipped, _agree, _disagree) = pmxio::detect_winding(
        &positions,
        &normals,
        &pmx_faces,
        8000,
        [1.0, 1.0, 1.0],
        1.0,
    );
    if flipped {
        let mut t = 0usize;
        while t + 2 < pmx_faces.len() {
            pmx_faces.swap(t + 1, t + 2);
            t += 3;
        }
    }
    if opts.verbose {
        log.log(
            format!(
                "绕序：{}",
                if flipped {
                    "与顶点法线相反，已反转"
                } else {
                    "与顶点法线一致"
                }
            ),
            None,
        );
    }

    // ---- 贴图
    let mut tex_list: Vec<String> = Vec::new();
    let mut tex_name_to_idx: HashMap<String, usize> = HashMap::new();
    let mut tex_index_of_mat: OrderedMap<i64, i32> = OrderedMap::new();
    let mut tex_paths: HashMap<String, PathBuf> = HashMap::new();
    let mut tex_fallback: HashMap<String, String> = HashMap::new();
    let mut unity_map: Option<HashMap<String, PathBuf>> = None;
    let scene_dir = abs_path(&scene.path)
        .parent()
        .unwrap_or_else(|| Path::new(""))
        .to_path_buf();

    for si in 0..segments.len() {
        let Some(mat_node_id) = mat_entries.get(si).copied().flatten() else {
            continue;
        };
        let tids = scene
            .texture_materials
            .get(&mat_node_id)
            .cloned()
            .unwrap_or_default();
        let mut basename = pick_diffuse(scene, mat_node_id, &tids);
        let mnode = scene.node_by_id(mat_node_id);
        let mat_name = match mnode {
            Some(mn) => {
                let raw = mn.props.get(1).and_then(|p| p.as_str()).unwrap_or("");
                ns_strip(&clean_name(raw))
            }
            None => String::new(),
        };
        let needs_unity = match &basename {
            Some(b) => !unityasset::has_image_ext(b),
            None => true,
        };
        if needs_unity {
            let up = if !mat_name.is_empty() {
                unity_tex(&mut unity_map, &scene_dir, &mat_name)
            } else {
                None
            };
            if let Some(up) = up {
                let bn = up
                    .file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default();
                if !bn.is_empty() {
                    basename = Some(bn.clone());
                    tex_paths.insert(bn, up);
                }
            }
        } else if !mat_name.is_empty() {
            if let Some(b) = &basename {
                tex_fallback
                    .entry(b.clone())
                    .or_insert_with(|| mat_name.clone());
            }
        }
        if let Some(b) = basename {
            if !b.is_empty() {
                if !tex_name_to_idx.contains_key(&b) {
                    let idx = tex_list.len();
                    tex_name_to_idx.insert(b.clone(), idx);
                    tex_list.push(b.clone());
                }
                let idx = tex_name_to_idx[&b];
                tex_index_of_mat.insert(mat_node_id, idx as i32);
            }
        }
    }

    let mut alpha_uvs: HashMap<String, Vec<[f64; 2]>> = HashMap::new();
    for (mat_node_id, tix) in tex_index_of_mat.iter() {
        let tix = *tix;
        if tix >= 0 && (tix as usize) < tex_list.len() {
            let bn = tex_list[tix as usize].clone();
            if let Some(lst) = uv_by_mat.get(&Some(*mat_node_id)) {
                alpha_uvs.entry(bn).or_default().extend(lst.iter().copied());
            }
        }
    }

    let mut fallback_closure = |bn: &str| -> Option<PathBuf> {
        let mat_name = tex_fallback.get(bn)?;
        unity_tex(&mut unity_map, &scene_dir, mat_name)
    };
    let fallback_dyn: &mut dyn FnMut(&str) -> Option<PathBuf> = &mut fallback_closure;
    let (tex_out_names, tex_stats) = copy_textures(
        tex_list.as_slice(),
        &scene.path,
        out_dir,
        opts.verbose,
        alpha_mode,
        &alpha_uvs,
        &tex_paths,
        Some(fallback_dyn),
        opts.threads,
        log,
    );

    let tex_files: BTreeMap<i32, PathBuf> = tex_list
        .iter()
        .enumerate()
        .filter_map(|(i, bn)| {
            tex_stats
                .tex_files
                .get(bn)
                .map(|p| (i as i32, p.clone()))
        })
        .collect();
    let opaque_tex: BTreeSet<i32> = tex_list
        .iter()
        .enumerate()
        .filter(|(_, bn)| tex_stats.opaque_bns.contains(*bn))
        .map(|(i, _)| i as i32)
        .collect();
    let tex_list: Vec<String> = tex_list
        .iter()
        .map(|bn| tex_out_names.get(bn).cloned().unwrap_or_else(|| bn.clone()))
        .collect();

    let nv = pmx_verts.len();
    let nt = pmx_tris.len();

    // ---- 骨骼位置（与顶点同一套 PMX 空间）
    let mut bpos: HashMap<i64, [f64; 3]> = HashMap::new();
    for m in &bones {
        let node = scene.node_by_id(m.id);
        let gm = if node.is_some() {
            scene.geom_matrix(node)
        } else {
            m_ident()
        };
        let bw = m_mul(&m.world, &gm);
        bpos.insert(
            m.id,
            xf(m_translation(&bw), turn, opts.flip_z, scale),
        );
    }

    // ---- 居中 / 落地
    if opts.center && nv > 0 {
        let mut minx = f64::INFINITY;
        let mut maxx = f64::NEG_INFINITY;
        let mut miny = f64::INFINITY;
        let mut minz = f64::INFINITY;
        let mut maxz = f64::NEG_INFINITY;
        for pv in &pmx_verts {
            let p = pv.pos;
            minx = minx.min(p[0]);
            maxx = maxx.max(p[0]);
            miny = miny.min(p[1]);
            minz = minz.min(p[2]);
            maxz = maxz.max(p[2]);
        }
        let off = [
            -(minx + maxx) / 2.0,
            -miny,
            -(minz + maxz) / 2.0,
        ];
        for pv in &mut pmx_verts {
            pv.pos[0] += off[0];
            pv.pos[1] += off[1];
            pv.pos[2] += off[2];
        }
        for p in bpos.values_mut() {
            p[0] += off[0];
            p[1] += off[1];
            p[2] += off[2];
        }
        if opts.verbose {
            log.log(
                format!(
                    "居中：偏移 ({:.2}, {:.2}, {:.2})",
                    off[0], off[1], off[2]
                ),
                None,
            );
        }
    }

    let mut model_name = opts.name.clone().unwrap_or_default();
    if model_name.is_empty() {
        let base = scene
            .path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        model_name = split_ext(&base).0.to_string();
    }
    let model_name = model_name.trim().to_string();
    let model_name = if model_name.is_empty() {
        "Model".to_string()
    } else {
        model_name
    };

    // ---- 顶点
    let mut pmx_vert_dicts: Vec<Vertex> = Vec::with_capacity(nv);
    for pv in &pmx_verts {
        let n = pv.weights.len();
        let (wtype, wbones, wweights): (u8, Vec<i32>, Vec<f32>) = if n <= 1 {
            let b = pv.weights.first().map(|x| x.0).unwrap_or(0);
            (
                0,
                vec![*bone_index.get(&b).unwrap_or(&0) as i32],
                Vec::new(),
            )
        } else if n == 2 {
            (
                1,
                vec![
                    *bone_index.get(&pv.weights[0].0).unwrap_or(&0) as i32,
                    *bone_index.get(&pv.weights[1].0).unwrap_or(&0) as i32,
                ],
                vec![pv.weights[0].1 as f32],
            )
        } else {
            let mut wl4 = pv.weights.clone();
            while wl4.len() < 4 {
                let last = *wl4.last().unwrap();
                wl4.push((last.0, 0.0));
            }
            let wb = wl4
                .iter()
                .map(|(b, _)| *bone_index.get(b).unwrap_or(&0) as i32)
                .collect();
            let ww = wl4.iter().map(|(_, w)| *w as f32).collect();
            (2, wb, ww)
        };
        pmx_vert_dicts.push(Vertex {
            pos: [pv.pos[0] as f32, pv.pos[1] as f32, pv.pos[2] as f32],
            normal: [
                pv.normal[0] as f32,
                pv.normal[1] as f32,
                pv.normal[2] as f32,
            ],
            uv: [pv.uv[0] as f32, pv.uv[1] as f32],
            add_uv: Vec::new(),
            wtype,
            wbones,
            wweights,
            sdef: None,
            edge: 0.0,
        });
    }

    // ---- 材质
    let mut pmx_materials: Vec<PmxMaterial> = Vec::with_capacity(segments.len());
    for (si, seg) in segments.iter().enumerate() {
        let mat_node_id = mat_entries.get(si).copied().flatten();
        let mat = mat_node_id.and_then(|id| scene.node_by_id(id));
        let mlabel = if let Some(m) = mat {
            clean_name(node_str_prop(m, 1))
        } else if !seg.mesh_name.is_empty() {
            seg.mesh_name.clone()
        } else {
            format!("Material{}", si)
        };
        let mut diffuse = [1.0f64, 1.0, 1.0, 1.0];
        if let Some(m) = mat {
            if let Some(dc) = m.get("DiffuseColor") {
                if dc.props.len() >= 3 {
                    diffuse = [
                        dc.props[0].as_f64().unwrap_or(0.0),
                        dc.props[1].as_f64().unwrap_or(0.0),
                        dc.props[2].as_f64().unwrap_or(0.0),
                        1.0,
                    ];
                }
            }
        }
        if hidden_segs.contains(&si) {
            diffuse[3] = 0.0;
        }
        let tex_idx: i32 = mat_node_id
            .and_then(|id| tex_index_of_mat.get(&id).copied())
            .unwrap_or(-1);
        let d: V4 = [
            diffuse[0] as f32,
            diffuse[1] as f32,
            diffuse[2] as f32,
            diffuse[3] as f32,
        ];
        pmx_materials.push(PmxMaterial {
            name: mlabel.clone(),
            name_en: mlabel,
            diffuse: d,
            specular: [0.0, 0.0, 0.0],
            shininess: 25.0,
            ambient: [0.5, 0.5, 0.5],
            flag: 0x01 | 0x02,
            edge_color: [0.0, 0.0, 0.0, 0.0],
            edge_size: 0.0,
            tex: tex_idx,
            sph: -1,
            sph_mode: 0,
            toon_flag: 0,
            toon: -1,
            memo: String::new(),
            faces: (seg.cnt * 3) as i32,
        });
    }

    // ---- 骨骼
    let mut pmx_bones: Vec<PmxBone> = Vec::with_capacity(bones.len());
    for m in &bones {
        let mut par = m.parent;
        while let Some(pid) = par {
            if bone_index.contains_key(&pid) {
                break;
            }
            par = scene.models.get(&pid).and_then(|p| p.parent);
        }
        let child_bone: Option<i64> = m
            .children
            .iter()
            .copied()
            .find(|cid| bone_index.contains_key(cid));
        let mut bflag: u16 = 0x0002 | 0x0004 | 0x0008 | 0x0010;
        if child_bone.is_some() {
            bflag |= 0x0001;
        }
        let parent_idx = par
            .and_then(|pid| bone_index.get(&pid).copied())
            .map(|i| i as i32)
            .unwrap_or(-1);
        let (tail_kind, tail) = match child_bone {
            Some(cid) => (
                1u8,
                Tail::Bone(bone_index.get(&cid).copied().unwrap_or(0) as i32),
            ),
            None => (0u8, Tail::Offset([0.0, 0.5, 0.0])),
        };
        let pos = *bpos.get(&m.id).unwrap_or(&[0.0, 0.0, 0.0]);
        pmx_bones.push(PmxBone {
            name: m.name.clone(),
            name_en: m.name.clone(),
            pos: [pos[0] as f32, pos[1] as f32, pos[2] as f32],
            parent: parent_idx,
            layer: 0,
            flag: bflag,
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

    // ---- 表情：FBX BlendShape → PMX 顶点表情
    let mut morph_list: Vec<PmxMorph> = Vec::new();
    if opts.morphs && !scene.morphs.is_empty() {
        let mut merged: HashMap<String, usize> = HashMap::new();
        for m in &scene.morphs {
            let gid = m.geo_id;
            let Some(w) = geo_w.get(&gid) else {
                continue;
            };
            let indexes = &m.indexes;
            let deltas = &m.deltas;
            let base: Option<Vec<f64>> = scene
                .node_by_id(gid)
                .and_then(|n| n.get("Vertices"))
                .and_then(|n| n.props.first())
                .and_then(|p| p.to_f64_vec());
            let mut is_relative = true;
            if let Some(base) = &base {
                if !indexes.is_empty() {
                    let mut rel_sum = 0.0f64;
                    let mut abs_sum = 0.0f64;
                    for k in 0..indexes.len().min(64) {
                        let cp = indexes[k] as usize;
                        let dx = *deltas.get(k * 3).unwrap_or(&0.0);
                        let dy = *deltas.get(k * 3 + 1).unwrap_or(&0.0);
                        let dz = *deltas.get(k * 3 + 2).unwrap_or(&0.0);
                        rel_sum += dx.abs() + dy.abs() + dz.abs();
                        let bx = *base.get(cp * 3).unwrap_or(&0.0);
                        let by = *base.get(cp * 3 + 1).unwrap_or(&0.0);
                        let bz = *base.get(cp * 3 + 2).unwrap_or(&0.0);
                        abs_sum += (dx - bx).abs() + (dy - by).abs() + (dz - bz).abs();
                    }
                    is_relative = rel_sum <= abs_sum;
                }
            }
            let mut offsets: Vec<(u32, [f64; 3])> = Vec::new();
            for k in 0..indexes.len() {
                let cp = indexes[k];
                let mut dx = *deltas.get(k * 3).unwrap_or(&0.0);
                let mut dy = *deltas.get(k * 3 + 1).unwrap_or(&0.0);
                let mut dz = *deltas.get(k * 3 + 2).unwrap_or(&0.0);
                if !is_relative {
                    if let Some(base) = &base {
                        let cpi = cp as usize;
                        dx -= *base.get(cpi * 3).unwrap_or(&0.0);
                        dy -= *base.get(cpi * 3 + 1).unwrap_or(&0.0);
                        dz -= *base.get(cpi * 3 + 2).unwrap_or(&0.0);
                    }
                }
                let off = xf(m_dir(w, [dx, dy, dz]), turn, opts.flip_z, scale);
                if let Some(vids) = geo_cp_to_pmx.get(&(gid, cp)) {
                    for &vidx in vids {
                        offsets.push((vidx as u32, off));
                    }
                }
            }
            if offsets.is_empty() {
                continue;
            }
            let nm = m.name.clone();
            let low = nm.to_lowercase();
            let panel: u8 = if low.starts_with("eyebrow") || low.contains("brow") {
                1
            } else if low.starts_with("eye") || low.contains("eyeshape") {
                2
            } else if low.starts_with("mouth") {
                3
            } else {
                4
            };
            if let Some(&idx) = merged.get(&nm) {
                if let Some(existing) = morph_list.get_mut(idx) {
                    existing.offsets.extend(offsets.into_iter().map(|(index, value)| {
                        MorphOffset::Vertex {
                            index,
                            value: [value[0] as f32, value[1] as f32, value[2] as f32],
                        }
                    }));
                }
                continue;
            }
            let offs: Vec<MorphOffset> = offsets
                .into_iter()
                .map(|(index, value)| MorphOffset::Vertex {
                    index,
                    value: [value[0] as f32, value[1] as f32, value[2] as f32],
                })
                .collect();
            merged.insert(nm.clone(), morph_list.len());
            morph_list.push(PmxMorph {
                name: nm.clone(),
                name_en: nm,
                panel,
                kind: 1,
                offsets: offs,
            });
        }
        if let Some(max) = opts.max_morphs {
            if morph_list.len() > max {
                if opts.verbose {
                    log.log(
                        format!(
                            "表情：共 {} 个，按上限只导出前 {} 个",
                            morph_list.len(),
                            max
                        ),
                        None,
                    );
                }
                morph_list.truncate(max);
            }
        }
        if opts.verbose {
            log.log(
                format!(
                    "表情：由 {} 个 BlendShape 生成 {} 个顶点表情",
                    scene.morphs.len(),
                    morph_list.len()
                ),
                None,
            );
        }
    }
    if opts.morphs && !alt_groups.is_empty() {
        let mut show = [0.0f32; 28];
        show[3] = 1.0;
        let mut hide = [1.0f32; 28];
        hide[3] = 0.0;
        let mut used_names: HashSet<String> =
            morph_list.iter().map(|mo| mo.name.clone()).collect();
        for (pi, alts) in &alt_groups {
            for &ai in alts {
                let a = &mesh_records[ai];
                let prim = &mesh_records[*pi];
                let mut nm = a.name.clone();
                while used_names.contains(&nm) {
                    nm.push('_');
                }
                used_names.insert(nm.clone());
                let mut offs: Vec<MorphOffset> = Vec::new();
                for s in &a.segs {
                    offs.push(MorphOffset::Material {
                        index: *s as i32,
                        op: 1,
                        values: show,
                    });
                }
                for s in &prim.segs {
                    offs.push(MorphOffset::Material {
                        index: *s as i32,
                        op: 0,
                        values: hide,
                    });
                }
                morph_list.push(PmxMorph {
                    name: nm.clone(),
                    name_en: nm,
                    panel: 4,
                    kind: 8,
                    offsets: offs,
                });
            }
        }
    }

    let mut model = PmxModel::new(&model_name);
    model.comment = "Converted from FBX by fbx2pmx.py".to_string();
    model.comment_en = "Converted from FBX by fbx2pmx.py".to_string();
    model.vertices = pmx_vert_dicts;
    model.faces = pmx_faces;
    model.textures = tex_list
        .iter()
        .map(|bn| format!("textures\\{}", bn))
        .collect();
    model.materials = pmx_materials;
    model.bones = pmx_bones;
    model.morphs = morph_list;
    model.frames = vec![Frame {
        name: "Root".to_string(),
        name_en: "Root".to_string(),
        special: 1,
        items: bones
            .iter()
            .map(|m| (0u8, *bone_index.get(&m.id).unwrap_or(&0) as i32))
            .collect(),
    }];

    let stats = BuildStats {
        verts: nv,
        tris: nt,
        bones: bones.len(),
        materials: segments.len(),
        bytes: 0,
        morphs: model.morphs.len(),
        scale,
        vi_size: index_size(nv + 1, false),
        face_turn: turn,
        facing_reason,
        alpha_mode,
        alpha: tex_stats.clone(),
        textures: tex_list,
        skipped_untextured,
    };
    let meta = BuildMeta {
        tex_files,
        opaque_tex,
        png_alpha: tex_stats.png_alpha.clone(),
        stats,
    };
    Ok((model, meta))
}

/// FBX Scene → PMX 文件（对应 Python `convert`），返回统计。
///
/// 输出目录会自动创建，贴图拷到输出目录下的 `textures/`。
pub fn convert(
    scene: &Scene,
    out_path: &Path,
    opts: &BuildOptions,
    log: &mut Logger<'_>,
) -> Result<BuildStats, Fbx2PmxError> {
    let abs_out = abs_path(out_path);
    let odir = abs_out
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));
    fs::create_dir_all(&odir).map_err(|e| {
        Fbx2PmxError::Format(format!("无法创建输出目录 {}：{}", odir.display(), e))
    })?;
    let mut o = opts.clone();
    let mut name_for_build = o.name.clone().unwrap_or_default();
    if name_for_build.is_empty() {
        name_for_build = out_path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
    }
    o.name = Some(name_for_build);
    let (model, meta) = build_model(scene, &o, log, Some(&odir))?;
    let mut st = meta.stats;
    st.bytes = pmxio::write_pmx(&model, out_path)?;
    Ok(st)
}

/// 读取 FBX 文件并转成 PMX 的便捷入口。
pub fn convert_file(
    fbx_path: &Path,
    out_path: &Path,
    opts: &BuildOptions,
    log: &mut Logger<'_>,
) -> Result<BuildStats, Fbx2PmxError> {
    let scene = Scene::new(fbx_path)?;
    convert(&scene, out_path, opts, log)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotation_order_and_pivot_match_python_test() {
        let r = [30.0f64, 40.0, 50.0];
        let m_x = m_trs([0.0; 3], [r[0], 0.0, 0.0], [1.0; 3], 0);
        let m_y = m_trs([0.0; 3], [0.0, r[1], 0.0], [1.0; 3], 0);
        let m_z = m_trs([0.0; 3], [0.0, 0.0, r[2]], [1.0; 3], 0);
        let want_xyz = m_mul(&m_z, &m_mul(&m_y, &m_x));
        let want_zxy = m_mul(&m_y, &m_mul(&m_x, &m_z));
        for (got, want) in [
            (m_rot(r, 0), want_xyz),
            (m_rot(r, 4), want_zxy),
        ] {
            for (a, b) in got.iter().zip(want.iter()) {
                assert!((a - b).abs() < 1e-9, "{a} vs {b}");
            }
        }
    }

    #[test]
    fn alternate_groups_match_python_test() {
        let rec = |name: &str, nv: usize, lo: [f64; 3], hi: [f64; 3]| MeshRecord {
            name: name.to_string(),
            nv,
            nt: nv * 2,
            lo,
            hi,
            segs: vec![name.len()],
        };
        let recs = vec![
            rec("Body", 500, [0.0; 3], [1.0; 3]),
            rec("Finger_Pa", 100, [0.0; 3], [1.0; 3]),
            rec("Finger_Nomal", 100, [0.0; 3], [1.0; 3]),
            rec("Finger_Gu", 100, [0.0; 3], [1.0; 3]),
            rec("Head_01_Normal", 300, [0.0, 2.0, 0.0], [1.0, 3.0, 1.0]),
            rec("Head_02_MouthOpen", 300, [0.0, 2.0, 0.0], [1.0, 3.0, 1.0]),
            rec("Glove_L", 100, [5.0, 0.0, 0.0], [6.0, 1.0, 1.0]),
        ];
        let groups = alternate_groups(&recs);
        let got: HashMap<String, Vec<String>> = groups
            .iter()
            .map(|(p, alts)| {
                let mut names: Vec<String> = alts
                    .iter()
                    .map(|&a| recs[a].name.clone())
                    .collect();
                names.sort();
                (recs[*p].name.clone(), names)
            })
            .collect();
        assert_eq!(
            got.get("Finger_Nomal").unwrap(),
            &vec!["Finger_Gu".to_string(), "Finger_Pa".to_string()]
        );
        assert_eq!(
            got.get("Head_01_Normal").unwrap(),
            &vec!["Head_02_MouthOpen".to_string()]
        );
        assert_eq!(groups.len(), 2);
    }

    #[test]
    fn alpha_mode_of_defaults_to_auto() {
        assert_eq!(alpha_mode_of(None, None), AlphaMode::Auto);
        assert_eq!(alpha_mode_of(None, Some(true)), AlphaMode::Auto);
        assert_eq!(alpha_mode_of(None, Some(false)), AlphaMode::Keep);
        assert_eq!(alpha_mode_of(Some(AlphaMode::Strip), Some(false)), AlphaMode::Strip);
        assert_eq!(AlphaMode::parse("KEEP"), Some(AlphaMode::Keep));
    }

    #[test]
    fn alpha_stats_whole_and_uv() {
        // 8x8 全透明图；_alpha_stats_whole 应当全透。
        let alpha = vec![0u8; 64];
        let (t, o) = alpha_stats_whole(8, 8, &alpha).unwrap();
        assert_eq!((t, o), (1.0, 0.0));
        let (t, o, n) = alpha_stats_uv(8, 8, &alpha, &[[0.0, 0.0]]).unwrap();
        assert_eq!((t, o, n), (1.0, 0.0, 1));
    }

    #[test]
    fn decide_alpha_strips_mask_like_alpha_and_keeps_real_transparency() {
        let src = Path::new("不存在的占位贴图.png");
        // 全透明：UV 区域与整图都几乎全空 → 判为遮罩型 alpha，应去除。
        let empty = AlphaInfo {
            width: 8,
            height: 8,
            alpha: Some(vec![0u8; 64]),
        };
        let (v, d) = decide_alpha(src, Some(&[[0.25, 0.25]]), Some(&empty));
        assert_eq!(v, AlphaMode::Strip, "{d}");
        // 没有 UV 时更保守，但整图全空仍应去除。
        let (v, _) = decide_alpha(src, None, Some(&empty));
        assert_eq!(v, AlphaMode::Strip);
        // 一半实心一半透明：是真透明，保留。
        let mut alpha = vec![0u8; 64];
        for y in 4..8 {
            for x in 0..8 {
                alpha[y * 8 + x] = 255;
            }
        }
        let half = AlphaInfo {
            width: 8,
            height: 8,
            alpha: Some(alpha),
        };
        // 取底部的 UV（实心区域）→ 判定保留。
        let (v, d) = decide_alpha(src, Some(&[[0.25, 0.75]]), Some(&half));
        assert_eq!(v, AlphaMode::Keep, "{d}");
        // 没有 alpha 通道 → 不透明，保留。
        let opaque = AlphaInfo {
            width: 8,
            height: 8,
            alpha: None,
        };
        let (v, d) = decide_alpha(src, None, Some(&opaque));
        assert_eq!(v, AlphaMode::Keep);
        assert_eq!(d, "no transparency at all");
    }

    #[test]
    fn toe_and_face_name_heuristics() {
        assert!(looks_like_toe("Bip001 L Toe0"));
        assert!(!looks_like_toe("ToeTwist"));
        assert!(looks_like_toe("右つま先"));
        assert!(looks_like_face("Face_01"));
        assert!(looks_like_face("顔"));
        assert!(!looks_like_face("Body"));
    }
}
