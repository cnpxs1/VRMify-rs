//! 材质：PMX 材质 → glTF 材质 + MToon（1.0 的 `VRMC_materials_mtoon` / 0.x 的 materialProperties）。
//!
//! 本文件是 Python `convert/vrmconv/materials.py` 的 Rust 移植。颜色按 MMD 的显示公式算，
//! 阴影色和明暗交界按 PMX 的 toon 渐变换算，VRM 1.0 的颜色因子写线性值；透明模式看
//! 漫反射 alpha、贴图的 alpha 分布（只算材质的 UV 用到的部分）和材质表情。
//!
//! ## 与 Python 的差异
//!
//! * Rust 的 [`Model`] 没有 Python 的 compact 顶点快表，几何判断（[`one_sided_layers`]、
//!   [`double_walled_blend`]、[`winding_sign`]）统一走普通顶点字段，数值语义不变。
//! * `used_alpha` 的 UV 栅格化用 Rust 实现：顶点坐标先向下取整，再按整数扫描线填充
//!   （与 Pillow `ImageDraw.polygon` 的整数扫描线规则一致；极少数边界像素的取舍可能
//!   和 Pillow 的定点实现差 1 列，对透明统计影响极小）。
//! * `prefetch` 按 `threads` 并行预读；默认路径（无已知 alpha、无透明剥离、无瘦身）的
//!   贴图结果还有带上限的进程内缓存，改姿势/物理等参数重转时可复用。
//! * `TextureOptimizer` 没有 Pillow 的「复用已打开图片」入口，`_load` 里的瘦身在需要时
//!   会重新解码一次贴图（结果一致，只多一点 CPU）。

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use serde_json::{json, Map, Value};
use vrmify_formats::imgio::{self, AlphaStats, TextureOptimizer};
use vrmify_formats::model::{Material, Model, Tail, Vertex};
use vrmify_formats::vrmio::{self, GlbBuilder, TextureFinder};
use vrmify_rules::{MatOverride, Pattern, RuleSet};

use crate::flat::{FlatMorph, MaterialOp};
use crate::logging::Logger;

/// 统计 UV 覆盖区域透明度时，贴图 alpha 缩到的最长边（像素）。
pub const ALPHA_GRID: u32 = 1024;

/// toon 贴图解码时允许的最大像素数（与 Python 的 `max_pixels=4 << 20` 一致）。
pub const TOON_MAX_PIXELS: usize = 4 << 20;

// ---------------------------------------------------------------------------
// 正则（与 Python 原版逐字一致；用 rules crate 的 Python 兼容 Pattern，
// 因为皮肤材质正则带前后瞻，标准 regex crate 不支持）。
// ---------------------------------------------------------------------------

fn skin_mat_re() -> &'static Pattern {
    static RE: OnceLock<Pattern> = OnceLock::new();
    RE.get_or_init(|| {
        Pattern::compile_ci(r"(?<![a-z])skin(?![a-z])|皮肤|皮膚|肌").expect("皮肤材质正则应可编译")
    })
}

fn skin_trans_excl_re() -> &'static Pattern {
    static RE: OnceLock<Pattern> = OnceLock::new();
    RE.get_or_init(|| {
        Pattern::compile_ci(r"transparent|shadow|透|影").expect("皮肤排除正则应可编译")
    })
}

fn eye_envmap_re() -> &'static Pattern {
    static RE: OnceLock<Pattern> = OnceLock::new();
    RE.get_or_init(|| {
        Pattern::compile_ci(r"env(?:ironment)?[_ -]?map|matcap|sphere")
            .expect("眼部环境贴图正则应可编译")
    })
}

fn eye_name_re() -> &'static Pattern {
    static RE: OnceLock<Pattern> = OnceLock::new();
    RE.get_or_init(|| Pattern::compile_ci(r"eye|瞳|眼").expect("眼部名称正则应可编译"))
}

fn inner_mouth_re() -> &'static Pattern {
    static RE: OnceLock<Pattern> = OnceLock::new();
    RE.get_or_init(|| {
        Pattern::compile_ci(r"口内|口腔|口中|口[^ ]*(?:裏|背面)|inner.?mouth|mouth.?inside")
            .expect("口腔正则应可编译")
    })
}

fn inner_mouth_exact_re() -> &'static Pattern {
    static RE: OnceLock<Pattern> = OnceLock::new();
    RE.get_or_init(|| {
        Pattern::compile_ci(r"^(?:口|mouth|teeth|tongue|歯|牙|舌)$").expect("口腔精确正则应可编译")
    })
}

/// 识别口腔内层 / 牙齿 / 舌头材质，防止自动新增描边将黑壳胀出嘴唇。
pub fn is_inner_mouth(mat: &Material) -> bool {
    let n1 = mat.name.trim();
    let n2 = mat.name_en.trim();
    if inner_mouth_re().search(&format!("{} {}", n1, n2)) {
        return true;
    }
    [n1, n2]
        .into_iter()
        .filter(|s| !s.is_empty())
        .any(|s| inner_mouth_exact_re().search(s))
}

// ---------------------------------------------------------------------------
// 数值 / 颜色工具
// ---------------------------------------------------------------------------

/// 等价于 Python `round(x, digits)`：对二进制浮点的精确值四舍六入五成双。
///
/// Rust 的格式化同样对精确值做最近舍入（平局取偶），因此先按小数位格式化再解析回来，
/// 能和 Python 的 `round(..., 5)` / `round(..., 4)` 保持一致。
pub fn round_digits(x: f64, digits: usize) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{:.*}", digits, x).parse::<f64>().unwrap_or(x)
}

/// 正数的四舍六入五成双（对应 Python `round(x)`，只用于缩放后的图片尺寸）。
fn round_half_even(x: f64) -> f64 {
    let f = x.floor();
    let d = x - f;
    if d < 0.5 {
        f
    } else if d > 0.5 {
        f + 1.0
    } else if (f as u64) % 2 == 0 {
        f
    } else {
        f + 1.0
    }
}

/// sRGB（gamma）分量 → 线性分量。
///
/// MMD 在 gamma 空间里算颜色（材质色、toon 贴图都是 sRGB 值，直接相乘）；glTF 的
/// baseColorFactor 和 VRM 1.0 MToon 的各个颜色因子规定是线性值。以前把 gamma 值原样
/// 写进去，阴影色在游戏环境光下基本看不见；gamma 空间的乘法 `a·b` 对应线性的
/// `lin(a)·lin(b)`，所以换算后效果和 MMD 一致。VRM 0.x 的 materialProperties 本来
/// 就是 gamma 值，不用转。
pub fn lin(c: f64) -> f64 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// 颜色列表的 RGB 分量转线性（保留 5 位小数），其余分量（alpha）原样保留。
pub fn lin_rgb(rgb: &[f64]) -> Vec<f64> {
    rgb.iter()
        .enumerate()
        .map(|(i, &v)| if i < 3 { round_digits(lin(v), 5) } else { v })
        .collect()
}

/// MMD 实际显示的材质颜色（RGBA）。
///
/// MMD 默认着色器：颜色 = saturate(漫反射 × 光源色 + 环境色)，光源色默认
/// 154/255 ≈ 0.6；alpha 取漫反射 alpha。
pub fn mmd_color(diffuse: [f32; 4], ambient: [f32; 3]) -> [f64; 4] {
    let mut out = [0.0f64; 4];
    for k in 0..3 {
        out[k] = (diffuse[k] as f64 * 0.6 + ambient[k] as f64).clamp(0.0, 1.0);
    }
    out[3] = diffuse[3] as f64;
    out
}

/// 材质漫反射的 alpha；没有有效漫反射时按 1.0。
pub fn m_alpha(mat: &Material) -> f64 {
    mat.diffuse[3] as f64
}

// ---------------------------------------------------------------------------
// 共享 toon 与 toon 渐变
// ---------------------------------------------------------------------------

// MMD 共享 toon（toon01～toon06.bmp）的渐变：上半白、v=0.5 处硬切到下半的颜色。
// 取自 three.js MMDLoader 内嵌的 DEFAULT_TOON_TEXTURES；它的 toon07～10 是全白占位，
// 不可信，这几张当作「不知道」走默认阴影。
const SHARED_TOON: [(i32, ([u8; 3], [u8; 3])); 6] = [
    (0, ([255, 255, 255], [205, 205, 205])),
    (1, ([255, 255, 255], [245, 225, 225])),
    (2, ([255, 255, 255], [154, 154, 154])),
    (3, ([255, 255, 255], [248, 239, 235])),
    (4, ([255, 255, 255], [254, 232, 223])),
    (5, ([255, 237, 97], [195, 172, 3])),
];

/// 共享 toon 的 `(亮色, 暗色)`（0～1），未知编号返回 `None`。
fn shared_toon(t: i32) -> Option<([f64; 3], [f64; 3])> {
    let (top, bot) = SHARED_TOON.iter().find(|(k, _)| *k == t)?.1;
    let conv = |c: [u8; 3]| {
        [
            c[0] as f64 / 255.0,
            c[1] as f64 / 255.0,
            c[2] as f64 / 255.0,
        ]
    };
    Some((conv(top), conv(bot)))
}

/// toon 贴图 → 从上（v=0，正对光）到下（v=1，背光 / 自阴影）的平均颜色（0～1）。
///
/// `rows` 是自上而下的 RGBA 行；`w` / `h` 为图片尺寸。横向只取 5 列
/// `{0, w/4, w/2, 3w/4, w-1}` 求平均。
pub fn toon_column(rows: &[Vec<[u8; 4]>], w: usize, h: usize) -> Vec<[f64; 3]> {
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let mut xs: BTreeSet<usize> = BTreeSet::new();
    for x in [0, w / 4, w / 2, (3 * w) / 4, w - 1] {
        xs.insert(x);
    }
    let xs: Vec<usize> = xs.into_iter().collect();
    let denom = 255.0 * xs.len() as f64;
    let mut out = Vec::with_capacity(h);
    for y in 0..h {
        let mut r = 0u32;
        let mut g = 0u32;
        let mut b = 0u32;
        if let Some(row) = rows.get(y) {
            for &x in &xs {
                if let Some(p) = row.get(x) {
                    r += p[0] as u32;
                    g += p[1] as u32;
                    b += p[2] as u32;
                }
            }
        }
        out.push([r as f64 / denom, g as f64 / denom, b as f64 / denom]);
    }
    out
}

/// 贴图字节 → `(宽, 高, toon 垂直采样列)`；空数据、解码失败或超过 `max_pixels` 返回 `None`。
pub fn toon_column_info(data: &[u8], max_pixels: usize) -> Option<(u32, u32, Vec<[f64; 3]>)> {
    if data.is_empty() {
        return None;
    }
    let (w, h, rows) = vrmio::decode_rgba(data, max_pixels)?;
    if w == 0 || h == 0 || (w as u64) * (h as u64) > max_pixels as u64 {
        return None;
    }
    let col = toon_column(&rows, w as usize, h as usize);
    Some((w, h, col))
}

/// 贴图字节 → toon 垂直采样列（与 [`toon_column`] 数值一致）。
pub fn toon_column_bytes(data: &[u8], max_pixels: usize) -> Option<Vec<[f64; 3]>> {
    toon_column_info(data, max_pixels).map(|(_, _, col)| col)
}

/// MMD toon 渐变 → MToon 1.0 的亮部色、阴影色、`shadingShift` 与 `shadingToony`。
///
/// MMD：颜色 ×= toon(v)，v = 0.5 − 0.5·N·L；自阴影（投影）里取最下端 toon(1)。
/// MToon 1.0：`shading = linearstep(−1+toony, 1−toony, N·L + shift) × 投影`，
/// 颜色 = lerp(阴影色, 亮部色, shading)。所以亮部色 = toon 最上端，阴影色 = 最下端；
/// 明暗交界在亮度降到一半的 v_mid 处：shift = 2·v_mid − 1；过渡宽度 Δv（亮度
/// 10%→90%）对应 N·L 的 2·Δv → toony = 1 − Δv。渐变几乎没有明暗差（纯白 toon）
/// 时阴影色 = 亮部色：MMD 里这种材质本来就没有阴影。
pub fn toon_shading(col: &[[f64; 3]]) -> Option<ToonShading> {
    if col.is_empty() {
        return None;
    }
    let lum: Vec<f64> = col
        .iter()
        .map(|c| 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2])
        .collect();
    let top = lum[0];
    let bot = lum[lum.len() - 1];
    if top - bot < 0.02 {
        return Some(ToonShading {
            lit: col[0],
            dark: col[0],
            shift: 0.0,
            toony: 0.9,
        });
    }
    let n = col.len();
    let first_below = |level: f64| -> f64 {
        for (i, &v) in lum.iter().enumerate() {
            if v <= level {
                return i as f64 / (n - 1).max(1) as f64;
            }
        }
        1.0
    };
    let v_mid = first_below(top - 0.5 * (top - bot));
    let dv = first_below(top - 0.9 * (top - bot)) - first_below(top - 0.1 * (top - bot));
    let shift = (2.0 * v_mid - 1.0).clamp(-1.0, 1.0);
    let toony = (1.0 - dv).clamp(0.0, 1.0);
    Some(ToonShading {
        lit: col[0],
        dark: col[col.len() - 1],
        shift,
        toony,
    })
}

/// MToon 的 toon 换算结果（对应 Python `_toon_shading` 的四元组
/// `(亮部色, 阴影色, shadingShift, shadingToony)`）。
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct ToonShading {
    /// 亮部颜色（toon 最上端，0～1）。
    pub lit: [f64; 3],
    /// 阴影颜色（toon 最下端，0～1）。
    pub dark: [f64; 3],
    /// MToon 1.0 的 `shadingShiftFactor`。
    pub shift: f64,
    /// MToon 1.0 的 `shadingToonyFactor`。
    pub toony: f64,
}

// ---------------------------------------------------------------------------
// alpha 网格与 UV 覆盖统计
// ---------------------------------------------------------------------------

/// 缩小后的单通道 alpha 图（对应 Python `_alpha_grid_channel` 返回的 Pillow 灰度图）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AlphaGrid {
    /// 宽度（像素）。
    pub width: u32,
    /// 高度（像素）。
    pub height: u32,
    /// 按行自上而下的 alpha 值，长度 `width * height`。
    pub data: Vec<u8>,
}

/// Pillow 最近邻缩放的逐轴取样下标。
///
/// Pillow 用浮点累加 `pos = 0.5 * scale; pos += scale` 后取整，而不是
/// `floor((i + 0.5) * scale)`——两者在恰好落在整数边界的行会差 1，所以这里照抄
/// 累加方式，保证 alpha 网格与 Python oracle 一致。
fn nearest_axis(src_len: usize, dst_len: usize) -> Vec<usize> {
    if src_len == 0 || dst_len == 0 {
        return Vec::new();
    }
    let scale = src_len as f64 / dst_len as f64;
    let mut pos = scale * 0.5;
    let mut out = Vec::with_capacity(dst_len);
    let last = src_len as i64 - 1;
    for _ in 0..dst_len {
        let idx = (pos.floor() as i64).clamp(0, last);
        out.push(idx as usize);
        pos += scale;
    }
    out
}

/// 已提取的 alpha 单通道图 → 缩小到 [`ALPHA_GRID`] 以内（最近邻，不造出假的中间值）。
pub fn alpha_grid_channel(a: &AlphaGrid) -> AlphaGrid {
    let w = a.width as usize;
    let h = a.height as usize;
    let max_side = w.max(h) as f64;
    let k = ALPHA_GRID as f64 / max_side;
    if k >= 1.0 {
        return a.clone();
    }
    let nw = (round_half_even(w as f64 * k) as i64).max(1) as usize;
    let nh = (round_half_even(h as f64 * k) as i64).max(1) as usize;
    let xs = nearest_axis(w, nw);
    let ys = nearest_axis(h, nh);
    let mut data = Vec::with_capacity(nw * nh);
    for &sy in &ys {
        for &sx in &xs {
            data.push(a.data[sy * w + sx]);
        }
    }
    AlphaGrid {
        width: nw as u32,
        height: nh as u32,
        data,
    }
}

/// 贴图字节 → 缩小的 alpha 通道图。
///
/// 没有 alpha 通道、解不开或整张图完全不透明时返回 `None`。Python 对「有 alpha
/// 通道但全不透明」的 RGBA 图会返回全 255 的网格；这种网格在调用方永远不会被
/// 用到（只有确定存在透明像素时才会取网格），所以这里直接归为 `None`。
pub fn alpha_grid(data: &[u8]) -> Option<AlphaGrid> {
    if data.is_empty() {
        return None;
    }
    let (w, h, flat) = vrmio::decode_rgba_flat(data, usize::MAX)?;
    alpha_grid_flat(w, h, &flat)
}

/// 从已解码的 flat RGBA 构造 alpha 网格；`load` 已拿到像素时直接复用，避免再解码一次。
fn alpha_grid_flat(w: u32, h: u32, flat: &[u8]) -> Option<AlphaGrid> {
    if w == 0 || h == 0 {
        return None;
    }
    let mut alpha = Vec::with_capacity((w as usize) * (h as usize));
    let mut has_transparent = false;
    for p in flat.chunks_exact(4) {
        if p[3] != 255 {
            has_transparent = true;
        }
        alpha.push(p[3]);
    }
    if !has_transparent || alpha.len() != (w as usize) * (h as usize) {
        return None;
    }
    Some(alpha_grid_channel(&AlphaGrid {
        width: w,
        height: h,
        data: alpha,
    }))
}

/// 是否含有明显的透明像素（与 Python `MaterialBuilder._see_through` 相同）。
pub fn see_through(st: Option<AlphaStats>) -> bool {
    match st {
        Some((n, trans, _)) => n > 0 && trans as f64 >= n as f64 * 0.001,
        None => false,
    }
}

/// 与 Pillow `ImageDraw.polygon` 相同的整数扫描线填充：先把顶点坐标向下取整，再在
/// 包含端点的扫描线上求与边的交点；同一交点的重复项去重，落单的补回自身；左右边界
/// 用「四舍五入（.5 向下）」映射到像素列，填充闭区间。
///
/// 只用于 `used_alpha` 的 alpha 统计蒙版；结果写进 `mask`（`w * h` 的布尔图）。
fn fill_polygon(mask: &mut [bool], w: usize, h: usize, pts: [[f64; 2]; 3]) {
    if w == 0 || h == 0 {
        return;
    }
    let ip: Vec<(i64, i64)> = pts
        .iter()
        .map(|p| (p[0].floor() as i64, p[1].floor() as i64))
        .collect();
    let ymin = ip.iter().map(|p| p.1).min().unwrap().max(0);
    let ymax = ip.iter().map(|p| p.1).max().unwrap();
    if ymax < 0 {
        return;
    }
    let ymax = ymax.min(h as i64 - 1);
    if ymin > ymax {
        return;
    }
    for y in ymin..=ymax {
        let yf = y as f64;
        let mut xs: Vec<f64> = Vec::new();
        for i in 0..3 {
            let (x0, y0) = ip[i];
            let (x1, y1) = ip[(i + 1) % 3];
            if y0 == y1 {
                continue;
            }
            let (lo, hi) = if y0 < y1 { (y0, y1) } else { (y1, y0) };
            if yf >= lo as f64 && yf <= hi as f64 {
                let x = x0 as f64 + (yf - y0 as f64) * (x1 - x0) as f64 / (y1 - y0) as f64;
                xs.push(x);
            }
        }
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mut uniq: Vec<f64> = Vec::with_capacity(xs.len());
        for x in xs {
            if uniq.last().map_or(true, |last| (x - *last).abs() > 1e-9) {
                uniq.push(x);
            }
        }
        if uniq.len() % 2 == 1 {
            uniq.push(*uniq.last().unwrap());
        }
        for pair in uniq.chunks(2) {
            let xl = ((pair[0] - 0.5).ceil()) as i64;
            let xr = ((pair[1] - 0.5).ceil()) as i64;
            let lo = xl.max(0);
            let hi = xr.min(w as i64 - 1);
            if lo <= hi {
                for x in lo..=hi {
                    mask[(y as usize) * w + x as usize] = true;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 几何判断
// ---------------------------------------------------------------------------

fn pos64(v: &[f32; 3]) -> [f64; 3] {
    [v[0] as f64, v[1] as f64, v[2] as f64]
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

type Cell = (i64, i64, i64);

fn cell_of(p: [f64; 3], cell: f64) -> Cell {
    (
        (p[0] / cell).floor() as i64,
        (p[1] / cell).floor() as i64,
        (p[2] / cell).floor() as i64,
    )
}

/// PMX 里设计成单面、背后紧贴着一层反向表面的材质 → 材质序号 → (朝里的比例, 法线相反的比例)。
///
/// 两类：描边外壳（把脸 / 身体复制一份往外推、翻面、涂黑）和内侧面（裙子、袖子里面另做
/// 一层翻过来的面）。「所有材质双面」不能套到它们上：外壳会整片盖住脸和身体，内侧面会
/// 和外层重叠闪烁。名字靠不住，按几何判断：
///
/// * 朝里：面的朝向（PMX 绕序的叉积）指向它所属骨骼那一段（主要权重的骨，骨头 → 骨尾）；
/// * 反向：离它最近的别的材质顶点（模型高度的 3% 以内），顶点法线和这个面相反。
///
/// 两项都过阈值的才算。参数与 Python 默认值相同（`samples=300`、`inward_min=0.7`、
/// `opposite_min=0.5`）。
pub fn one_sided_layers(model: &Model) -> BTreeMap<usize, (f64, f64)> {
    one_sided_layers_with(model, 300, 0.7, 0.5)
}

/// [`one_sided_layers`] 的可调参数版本（对应 Python 的关键字参数）。
pub fn one_sided_layers_with(
    model: &Model,
    samples: usize,
    inward_min: f64,
    opposite_min: f64,
) -> BTreeMap<usize, (f64, f64)> {
    let vertices = &model.vertices;
    let faces = &model.faces;
    let bones = &model.bones;
    let mats = &model.materials;
    if vertices.is_empty()
        || bones.is_empty()
        || !mats.iter().any(|m| m.faces >= 3 && (m.flag & 0x01) == 0)
    {
        return BTreeMap::new();
    }
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    for v in vertices {
        let y = v.pos[1] as f64;
        if y < ymin {
            ymin = y;
        }
        if y > ymax {
            ymax = y;
        }
    }
    let mut h = ymax - ymin;
    if h == 0.0 {
        h = 1.0;
    }
    let r = 0.03 * h;
    let eps = 0.0003 * h;
    let mut tails: Vec<[f64; 3]> = Vec::with_capacity(bones.len());
    for b in bones {
        let base = pos64(&b.pos);
        let tail = match (&b.tail, b.tail_kind) {
            (Tail::Bone(t), 1) if *t >= 0 && (*t as usize) < bones.len() => {
                pos64(&bones[*t as usize].pos)
            }
            (Tail::Offset(off), 0) => [
                base[0] + off[0] as f64,
                base[1] + off[1] as f64,
                base[2] + off[2] as f64,
            ],
            _ => base,
        };
        tails.push(tail);
    }
    let mut mat_of = vec![0usize; vertices.len()];
    let mut k = 0usize;
    for (mi, m) in mats.iter().enumerate() {
        let fc = if m.faces > 0 { m.faces as usize } else { 0 };
        let end = k.saturating_add(fc).min(faces.len());
        if k < end {
            for &fi in &faces[k..end] {
                if let Some(slot) = mat_of.get_mut(fi as usize) {
                    *slot = mi;
                }
            }
        }
        k = k.saturating_add(fc);
    }
    let cell = r / 4.0;
    let mut grid: Option<HashMap<Cell, Vec<usize>>> = None;

    let nearest_other = |p: [f64; 3], mi: usize, grid: &HashMap<Cell, Vec<usize>>| -> i32 {
        let (cx, cy, cz) = cell_of(p, cell);
        let mut best: i32 = -1;
        let mut bd = r;
        for ring in 0..5i64 {
            if best >= 0 && bd <= (ring - 1) as f64 * cell {
                break;
            }
            for dx in -ring..=ring {
                for dy in -ring..=ring {
                    for dz in -ring..=ring {
                        if dx.abs().max(dy.abs()).max(dz.abs()) != ring {
                            continue;
                        }
                        if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                            for &vi in bucket {
                                if mat_of.get(vi).copied() == Some(mi) {
                                    continue;
                                }
                                let q = pos64(&vertices[vi].pos);
                                let dd = ((p[0] - q[0]).powi(2)
                                    + (p[1] - q[1]).powi(2)
                                    + (p[2] - q[2]).powi(2))
                                .sqrt();
                                if eps < dd && dd < bd {
                                    best = vi as i32;
                                    bd = dd;
                                }
                            }
                        }
                    }
                }
            }
        }
        best
    };

    let bone_of = |vi: usize| -> i32 {
        let v = &vertices[vi];
        let wb = &v.wbones;
        if wb.is_empty() {
            return -1;
        }
        let n = if v.wweights.is_empty() {
            1
        } else {
            v.wweights.len().min(wb.len())
        };
        let mut best_w = if v.wweights.is_empty() {
            1.0f64
        } else {
            v.wweights[0] as f64
        };
        let mut best_b = wb[0];
        for j in 1..n {
            let w = if v.wweights.is_empty() {
                1.0f64
            } else {
                v.wweights[j] as f64
            };
            if w > best_w || (w == best_w && wb[j] > best_b) {
                best_w = w;
                best_b = wb[j];
            }
        }
        if best_b >= 0 && (best_b as usize) < bones.len() {
            best_b
        } else {
            -1
        }
    };

    let mut out: BTreeMap<usize, (f64, f64)> = BTreeMap::new();
    let mut k = 0usize;
    for (mi, m) in mats.iter().enumerate() {
        let fc = if m.faces > 0 { m.faces as usize } else { 0 };
        let n = fc / 3;
        let start = k;
        k = k.saturating_add(fc);
        if n < 1 || (m.flag & 0x01) != 0 {
            continue;
        }
        let step = (n / samples.max(1)).max(1);
        let mut tot = 0usize;
        let mut inward: Vec<([f64; 3], [f64; 3], f64)> = Vec::new();
        let mut t = start;
        while t < start + n * 3 {
            if t + 2 >= faces.len() {
                break;
            }
            let f0 = faces[t] as usize;
            let f1 = faces[t + 1] as usize;
            let f2 = faces[t + 2] as usize;
            if f0 >= vertices.len() || f1 >= vertices.len() || f2 >= vertices.len() {
                t += 3 * step;
                continue;
            }
            let a = pos64(&vertices[f0].pos);
            let b = pos64(&vertices[f1].pos);
            let c = pos64(&vertices[f2].pos);
            let u = sub3(b, a);
            let w = sub3(c, a);
            let fnv = cross3(u, w);
            let ln = norm3(fnv);
            let bi = bone_of(f0);
            if ln < 1e-12 || bi < 0 {
                t += 3 * step;
                continue;
            }
            let p = [
                (a[0] + b[0] + c[0]) / 3.0,
                (a[1] + b[1] + c[1]) / 3.0,
                (a[2] + b[2] + c[2]) / 3.0,
            ];
            let s0 = pos64(&bones[bi as usize].pos);
            let s1 = tails[bi as usize];
            let ab = sub3(s1, s0);
            let ll = dot3(ab, ab);
            let f = if ll < 1e-12 {
                0.0
            } else {
                (dot3(sub3(p, s0), ab) / ll).clamp(0.0, 1.0)
            };
            let d = [
                p[0] - s0[0] - ab[0] * f,
                p[1] - s0[1] - ab[1] * f,
                p[2] - s0[2] - ab[2] * f,
            ];
            if norm3(d) < eps {
                t += 3 * step;
                continue;
            }
            tot += 1;
            if dot3(fnv, d) < 0.0 {
                inward.push((p, fnv, ln));
            }
            t += 3 * step;
        }
        if tot < 20 || (inward.len() as f64) < inward_min * tot as f64 {
            continue;
        }
        if grid.is_none() {
            let mut g: HashMap<Cell, Vec<usize>> = HashMap::new();
            for (vi, v) in vertices.iter().enumerate() {
                let ck = cell_of(pos64(&v.pos), cell);
                g.entry(ck).or_default().push(vi);
            }
            grid = Some(g);
        }
        let g = grid.as_ref().unwrap();
        let mut opposite = 0usize;
        for &(p, fnv, ln) in &inward {
            let q = nearest_other(p, mi, g);
            if q >= 0 {
                let nq = pos64(&vertices[q as usize].normal);
                let lq = if norm3(nq) == 0.0 { 1.0 } else { norm3(nq) };
                if dot3(fnv, nq) / (ln * lq) < -0.5 {
                    opposite += 1;
                }
            }
            if (opposite as f64) >= opposite_min * tot as f64 {
                break;
            }
        }
        if (opposite as f64) >= opposite_min * tot as f64 {
            out.insert(
                mi,
                (
                    inward.len() as f64 / tot as f64,
                    opposite as f64 / tot as f64,
                ),
            );
        }
    }
    out
}

/// PMX 三角面叉积与顶点法线的一致符号（+1 = 标准 PMX 左手系朝外；-1 = 全局反向绕序）。
pub fn winding_sign(vertices: &[Vertex], faces: &[u32], samples: usize) -> f64 {
    let nf = faces.len() / 3;
    if nf < 1 {
        return 1.0;
    }
    let step = (nf / samples.max(1)).max(1);
    let mut ag = 0usize;
    let mut dis = 0usize;
    let mut ti = 0usize;
    while ti < nf {
        let t = ti * 3;
        if t + 2 < faces.len() {
            let ia = faces[t] as usize;
            let ib = faces[t + 1] as usize;
            let ic = faces[t + 2] as usize;
            if ia < vertices.len() && ib < vertices.len() && ic < vertices.len() {
                let a = pos64(&vertices[ia].pos);
                let b = pos64(&vertices[ib].pos);
                let c = pos64(&vertices[ic].pos);
                let u = sub3(b, a);
                let w = sub3(c, a);
                let fnv = cross3(u, w);
                if dot3(fnv, fnv) >= 1e-12 {
                    let vn = [
                        vertices[ia].normal[0] as f64
                            + vertices[ib].normal[0] as f64
                            + vertices[ic].normal[0] as f64,
                        vertices[ia].normal[1] as f64
                            + vertices[ib].normal[1] as f64
                            + vertices[ic].normal[1] as f64,
                        vertices[ia].normal[2] as f64
                            + vertices[ib].normal[2] as f64
                            + vertices[ic].normal[2] as f64,
                    ];
                    if dot3(fnv, vn) >= 0.0 {
                        ag += 1;
                    } else {
                        dis += 1;
                    }
                }
            }
        }
        ti += step;
    }
    if dis > ag {
        -1.0
    } else {
        1.0
    }
}

/// 自带内外双层表面的半透明（BLEND）材质 → 材质序号 → 背面反向配对比例。
///
/// 有厚度的半透明布料（如内外双层水手服、或复制翻面的双层壳）本身已同时包含外表面与
/// 内表面：在 VRM（BLEND、ZWrite=Off）下再开启 doubleSided，紧贴在外层背后的内层背面
/// 也会被画出来，按三角形顺序反盖到外层之上并产生灰白叠加斑块。关闭双面后正反两面仍
/// 各自完整，排序穿帮消失。单层薄纱 / 蕾丝 / 透明丝带以及紧贴不透明皮肤的丝袜背面没有
/// 配对的反向 BLEND 层，不受影响。
///
/// `targets` 是待检查的材质序号；`pool` 为候选池（`None` 时就用 `targets`）。搜索半径
/// 上限取 `min(0.8% 身高, 1.0 cm / scale)`，已知换算比例时防止超长鱼尾 / 翅膀拉大搜索
/// 半径。与 Python 默认值一致：`samples=300`、`ratio_min=0.5`。
pub fn double_walled_blend(
    model: &Model,
    targets: &[usize],
    pool: Option<&BTreeSet<usize>>,
    scale: Option<f64>,
) -> BTreeMap<usize, f64> {
    double_walled_blend_with(model, targets, pool, 300, 0.5, scale)
}

/// [`double_walled_blend`] 的可调参数版本（对应 Python 的关键字参数）。
pub fn double_walled_blend_with(
    model: &Model,
    targets: &[usize],
    pool: Option<&BTreeSet<usize>>,
    samples: usize,
    ratio_min: f64,
    scale: Option<f64>,
) -> BTreeMap<usize, f64> {
    let vertices = &model.vertices;
    let faces = &model.faces;
    let mats = &model.materials;
    let targets: Vec<usize> = targets
        .iter()
        .copied()
        .filter(|&mi| mi < mats.len() && mats[mi].faces >= 3)
        .collect();
    if vertices.is_empty() || targets.is_empty() {
        return BTreeMap::new();
    }
    let mut pool_set: BTreeSet<usize> = BTreeSet::new();
    if let Some(p) = pool {
        pool_set.extend(p.iter().copied());
    }
    pool_set.extend(targets.iter().copied());
    let ymin = vertices
        .iter()
        .map(|v| v.pos[1] as f64)
        .fold(f64::INFINITY, f64::min);
    let ymax = vertices
        .iter()
        .map(|v| v.pos[1] as f64)
        .fold(f64::NEG_INFINITY, f64::max);
    let mut h = ymax - ymin;
    if h == 0.0 {
        h = 1.0;
    }
    // 布料双层厚度上限：取 0.8% 身高与 1.0 cm（已知换算比例时）的较小值。
    let (r, eps) = match scale {
        Some(s) if s > 0.0 => ((0.008 * h).min(0.01 / s), (0.0005 * h).min(0.0008 / s)),
        _ => (0.008 * h, 0.0005 * h),
    };
    let r2 = r * r;
    let cell = r;
    let w_sign = winding_sign(vertices, faces, 200);
    let nf = faces.len();

    let mut face_start: Vec<usize> = Vec::with_capacity(mats.len());
    let mut k = 0usize;
    for m in mats {
        face_start.push(k);
        let fc = if m.faces > 0 { m.faces as usize } else { 0 };
        k = k.saturating_add(fc);
    }

    #[derive(Clone, Copy)]
    struct SampledFace {
        p: [f64; 3],
        n: [f64; 3],
        f: [usize; 3],
        cell: Cell,
    }
    #[derive(Clone, Copy)]
    enum GridSource {
        Face([usize; 3]),
        Vertex(usize),
    }
    #[derive(Clone, Copy)]
    struct GridItem {
        p: [f64; 3],
        n: [f64; 3],
        src: GridSource,
    }

    let mut sampled_by_mat: Vec<(usize, Vec<SampledFace>)> = Vec::new();
    let mut need_cells: std::collections::HashSet<Cell> = std::collections::HashSet::new();
    let mut min_cx = i64::MAX;
    let mut min_cy = i64::MAX;
    let mut min_cz = i64::MAX;
    let mut max_cx = i64::MIN;
    let mut max_cy = i64::MIN;
    let mut max_cz = i64::MIN;
    for &mi in &targets {
        let n = (if mats[mi].faces > 0 {
            mats[mi].faces as usize
        } else {
            0
        }) / 3;
        let start = face_start[mi];
        let step = (n / samples.max(1)).max(1);
        let end_raw = start.saturating_add(n * 3).min(nf);
        if end_raw < 2 {
            continue;
        }
        let mut s_faces: Vec<SampledFace> = Vec::new();
        let mut t = start;
        while t + 2 < end_raw {
            let ia = faces[t] as usize;
            let ib = faces[t + 1] as usize;
            let ic = faces[t + 2] as usize;
            if ia >= vertices.len() || ib >= vertices.len() || ic >= vertices.len() {
                t += 3 * step;
                continue;
            }
            let a = pos64(&vertices[ia].pos);
            let b = pos64(&vertices[ib].pos);
            let c = pos64(&vertices[ic].pos);
            let fnv = cross3(sub3(b, a), sub3(c, a));
            let ln = norm3(fnv);
            if ln < 1e-12 {
                t += 3 * step;
                continue;
            }
            let s = w_sign / ln;
            let p = [
                (a[0] + b[0] + c[0]) / 3.0,
                (a[1] + b[1] + c[1]) / 3.0,
                (a[2] + b[2] + c[2]) / 3.0,
            ];
            let ck = cell_of(p, cell);
            s_faces.push(SampledFace {
                p,
                n: [fnv[0] * s, fnv[1] * s, fnv[2] * s],
                f: [ia, ib, ic],
                cell: ck,
            });
            t += 3 * step;
        }
        if s_faces.len() < 20 {
            continue;
        }
        for sf in &s_faces {
            let (cx, cy, cz) = sf.cell;
            min_cx = min_cx.min(cx);
            max_cx = max_cx.max(cx);
            min_cy = min_cy.min(cy);
            max_cy = max_cy.max(cy);
            min_cz = min_cz.min(cz);
            max_cz = max_cz.max(cz);
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        need_cells.insert((cx + dx, cy + dy, cz + dz));
                    }
                }
            }
        }
        sampled_by_mat.push((mi, s_faces));
    }
    if sampled_by_mat.is_empty() {
        return BTreeMap::new();
    }

    let bx0 = (min_cx - 1) as f64 * cell - 1e-6;
    let bx1 = (max_cx + 2) as f64 * cell + 1e-6;
    let by0 = (min_cy - 1) as f64 * cell - 1e-6;
    let by1 = (max_cy + 2) as f64 * cell + 1e-6;
    let bz0 = (min_cz - 1) as f64 * cell - 1e-6;
    let bz1 = (max_cz + 2) as f64 * cell + 1e-6;

    // 同时索引候选池（所有 BLEND 材质）中落在 need_cells 内的三角面心与顶点：
    // 拓扑一致的双层壳靠面心，错位重拓扑的双层壳靠顶点兜底。
    let mut grid: HashMap<Cell, Vec<GridItem>> = HashMap::new();
    let mut pool_verts: BTreeSet<usize> = BTreeSet::new();
    for &mi in &pool_set {
        if mi >= mats.len() {
            continue;
        }
        let start = face_start[mi];
        let fc = if mats[mi].faces > 0 {
            mats[mi].faces as usize
        } else {
            0
        };
        let end_raw = start.saturating_add(fc).min(nf);
        if end_raw <= start + 2 {
            continue;
        }
        let tri_count = (end_raw - start) / 3;
        for &fi in &faces[start..start + tri_count * 3] {
            pool_verts.insert(fi as usize);
        }
        let mut t = start;
        while t + 2 < end_raw {
            let ia = faces[t] as usize;
            let ib = faces[t + 1] as usize;
            let ic = faces[t + 2] as usize;
            if ia < vertices.len() && ib < vertices.len() && ic < vertices.len() {
                let a = pos64(&vertices[ia].pos);
                let b = pos64(&vertices[ib].pos);
                let c = pos64(&vertices[ic].pos);
                let p = [
                    (a[0] + b[0] + c[0]) / 3.0,
                    (a[1] + b[1] + c[1]) / 3.0,
                    (a[2] + b[2] + c[2]) / 3.0,
                ];
                if p[0] >= bx0
                    && p[0] <= bx1
                    && p[1] >= by0
                    && p[1] <= by1
                    && p[2] >= bz0
                    && p[2] <= bz1
                {
                    let ck = cell_of(p, cell);
                    if need_cells.contains(&ck) {
                        let fnv = cross3(sub3(b, a), sub3(c, a));
                        let ln = norm3(fnv);
                        if ln >= 1e-12 {
                            let s = w_sign / ln;
                            grid.entry(ck).or_default().push(GridItem {
                                p,
                                n: [fnv[0] * s, fnv[1] * s, fnv[2] * s],
                                src: GridSource::Face([ia, ib, ic]),
                            });
                        }
                    }
                }
            }
            t += 3;
        }
    }
    for &vi in &pool_verts {
        let Some(vobj) = vertices.get(vi) else {
            continue;
        };
        let vp = pos64(&vobj.pos);
        if vp[0] < bx0 || vp[0] > bx1 || vp[1] < by0 || vp[1] > by1 || vp[2] < bz0 || vp[2] > bz1 {
            continue;
        }
        let ck = cell_of(vp, cell);
        if !need_cells.contains(&ck) {
            continue;
        }
        let vn = pos64(&vobj.normal);
        let lv = norm3(vn);
        if lv < 1e-12 {
            continue;
        }
        grid.entry(ck).or_default().push(GridItem {
            p: vp,
            n: [vn[0] / lv, vn[1] / lv, vn[2] / lv],
            src: GridSource::Vertex(vi),
        });
    }

    let mut out = BTreeMap::new();
    for (mi, s_faces) in &sampled_by_mat {
        let tot = s_faces.len();
        let mut paired = 0usize;
        for f in s_faces {
            let mut hit = false;
            'search: for dx in -1..=1i64 {
                for dy in -1..=1i64 {
                    for dz in -1..=1i64 {
                        let Some(bucket) = grid.get(&(f.cell.0 + dx, f.cell.1 + dy, f.cell.2 + dz))
                        else {
                            continue;
                        };
                        for item in bucket {
                            if dot3(f.n, item.n) >= -0.7 {
                                continue;
                            }
                            match item.src {
                                GridSource::Face(q) => {
                                    if q.contains(&f.f[0])
                                        || q.contains(&f.f[1])
                                        || q.contains(&f.f[2])
                                    {
                                        continue;
                                    }
                                }
                                GridSource::Vertex(q) => {
                                    if q == f.f[0] || q == f.f[1] || q == f.f[2] {
                                        continue;
                                    }
                                }
                            }
                            let dp = sub3(f.p, item.p);
                            if dot3(dp, dp) > r2 {
                                continue;
                            }
                            // q 必须位于当前面的背面方向（-nrm 方向 → (p - q)·nrm >= 0）。
                            let depth = dot3(dp, f.n);
                            if depth >= -eps && depth <= r {
                                hit = true;
                                break 'search;
                            }
                        }
                    }
                }
            }
            if hit {
                paired += 1;
            }
        }
        if paired as f64 >= ratio_min * tot as f64 {
            out.insert(*mi, paired as f64 / tot as f64);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 材质表情 / 死材质裁剪
// ---------------------------------------------------------------------------

/// 把材质表情作用到材质 `mi_` 上，返回权重为 1 时的 `(漫反射 RGBA, 环境色 RGB)`。
///
/// PMX 材质表情：运算 0 = 乘算（基础 × 值），1 = 加算（基础 + 值）；28 个值里
/// `[0:4]` 是漫反射 RGBA、`[8:11]` 是环境色。グループ里的比率按「基础 → 目标」
/// 线性插值。没有作用到这个材质返回 `None`。表达式阶段也复用此函数。
pub fn morph_material(mat: &Material, ops: &[MaterialOp], mi: i32) -> Option<([f64; 4], [f64; 3])> {
    let mut dif = [
        mat.diffuse[0] as f64,
        mat.diffuse[1] as f64,
        mat.diffuse[2] as f64,
        mat.diffuse[3] as f64,
    ];
    let mut amb = [
        mat.ambient[0] as f64,
        mat.ambient[1] as f64,
        mat.ambient[2] as f64,
    ];
    let mut hit = false;
    for op in ops {
        if op.mat != mi && op.mat != -1 {
            continue;
        }
        hit = true;
        for k in 0..4 {
            let v = op.values[k] as f64;
            let cur = dif[k];
            let tgt = if op.op == 0 { cur * v } else { cur + v };
            dif[k] = (cur + (tgt - cur) * op.rate).clamp(0.0, 1.0);
        }
        for k in 0..3 {
            let v = op.values[8 + k] as f64;
            let cur = amb[k];
            let tgt = if op.op == 0 { cur * v } else { cur + v };
            amb[k] = (cur + (tgt - cur) * op.rate).clamp(0.0, 1.0);
        }
    }
    if hit {
        Some((dif, amb))
    } else {
        None
    }
}

/// 初始 alpha < 0.01 且没有任何材质表情能把它显示出来的材质序号集合。
///
/// 至少保留一个有面的非死材质，避免极端测试模型被全部裁空。`flat` 为空时只看初始
/// alpha（不认材质表情）。
pub fn dead_alpha0_materials(model: &Model, flat: &[FlatMorph]) -> BTreeSet<usize> {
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
        .filter(|&mi| m_alpha(&mats[mi]) < 0.01)
        .collect();
    if cands.is_empty() {
        return BTreeSet::new();
    }
    let mut alive: BTreeSet<usize> = BTreeSet::new();
    for f in flat {
        if f.ops.is_empty() {
            continue;
        }
        for &mi in cands.iter() {
            if alive.contains(&mi) {
                continue;
            }
            if let Some(r) = morph_material(&mats[mi], &f.ops, mi as i32) {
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

// ---------------------------------------------------------------------------
// MaterialBuilder
// ---------------------------------------------------------------------------

/// 计算 `known_alpha` 键：`normcase(abspath(path))`。
///
/// Python 版用 `os.path.normcase(os.path.abspath(c))` 当字典键；为了能直接对接调用方
/// 已经算好的 `known_alpha`，这里用同样的规则（Windows 上把 `/` 换成 `\` 并转小写）。
pub fn alpha_key(path: &Path) -> String {
    let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let s = abs.to_string_lossy().into_owned();
    #[cfg(windows)]
    {
        s.replace('/', "\\").to_lowercase()
    }
    #[cfg(not(windows))]
    {
        s
    }
}

/// [`MaterialBuilder::new`] 的可选参数集合。
///
/// 对应 Python `MaterialBuilder.__init__` 里 `outline` 之后的所有关键字参数：
/// `rules` 给出默认的描边 / 死材质裁剪 / 全局 alpha 表情开关，逐项 `Option` 字段可以
/// 覆盖规则里的值（`None` 表示沿用规则或默认值 `true`）。
pub struct MaterialBuilderOptions<'a> {
    /// 是否为「自动描边」模式（按 PMX 的描边标志 / 宽度生成 MToon outline）。
    pub outline: bool,
    /// 强制所有材质双面（描边外壳 / 内侧面仍保持单面）。
    pub force_double_sided: bool,
    /// 模型缩放比例（PMX 单位 → 米）；用于双层半透明布料的搜索半径上限。
    pub scale: Option<f64>,
    /// 是否忽略作用全体材质（`mat == -1`）的全局 alpha 表情；`None` 时取 `rules` 或 `true`。
    pub ignore_global_alpha_morph: Option<bool>,
    /// 是否剪除初始 alpha=0 且没有表情能显示的隐藏材质；`None` 时取 `rules` 或 `true`。
    pub prune_dead_alpha0: Option<bool>,
    /// 规则集（材质覆写、描边宽度、透明描边跳过、材质开关）。
    pub rules: Option<&'a RuleSet>,
    /// 调用方已经统计过的贴图透明度：`normcase 绝对路径 → png_alpha_stats 结果`（`None` 表示算过但无 alpha）。
    pub known_alpha: HashMap<String, Option<AlphaStats>>,
    /// 非 PMX 内存直通路径直传的源贴图路径表：PMX 贴图序号 → 磁盘路径。
    pub tex_files: HashMap<i32, PathBuf>,
    /// 应按不透明处理的贴图序号集合。
    pub opaque_tex: BTreeSet<i32>,
    /// 贴图瘦身器（`textures.Optimizer` / formats 的 `TextureOptimizer`）；`None` 表示原样嵌入。
    pub tex_opt: Option<&'a mut TextureOptimizer>,
}

impl Default for MaterialBuilderOptions<'_> {
    fn default() -> Self {
        MaterialBuilderOptions {
            outline: false,
            force_double_sided: false,
            scale: None,
            ignore_global_alpha_morph: None,
            prune_dead_alpha0: None,
            rules: None,
            known_alpha: HashMap::new(),
            tex_files: HashMap::new(),
            opaque_tex: BTreeSet::new(),
            tex_opt: None,
        }
    }
}

/// `toon_cache` 的键：共享 toon 编号或自定义 toon 贴图序号。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ToonKey {
    /// 共享 toon（`toon_flag != 0`，值一般是 0～9 的编号）。
    Shared(i32),
    /// 自定义 toon 贴图（PMX 贴图序号）。
    Texture(i32),
}

#[derive(Clone)]
struct LoadedTexture {
    data: Vec<u8>,
    mime: String,
    alpha: Option<AlphaStats>,
    slim: Option<(Vec<u8>, String)>,
    grid: Option<AlphaGrid>,
}

/// 跨转换复用的贴图结果缓存键：路径 + 文件大小 + 修改时间（纳秒）。
#[derive(Clone, PartialEq, Eq, Hash)]
struct TextureCacheKey {
    path: String,
    len: u64,
    modified_ns: u128,
}

struct TextureCache {
    entries: HashMap<TextureCacheKey, (Arc<LoadedTexture>, usize)>,
    order: Vec<TextureCacheKey>,
    total: usize,
}

/// 贴图缓存总字节上限（只缓存数据本身和 alpha 网格，不含临时解码缓冲）。
const TEXTURE_CACHE_LIMIT: usize = 64 * 1024 * 1024;

impl TextureCache {
    fn new() -> Self {
        TextureCache {
            entries: HashMap::new(),
            order: Vec::new(),
            total: 0,
        }
    }

    fn get(&mut self, key: &TextureCacheKey) -> Option<Arc<LoadedTexture>> {
        let hit = self.entries.get(key).map(|(v, _)| Arc::clone(v));
        if hit.is_some() {
            self.order.retain(|k| k != key);
            self.order.push(key.clone());
        }
        hit
    }

    fn put(&mut self, key: TextureCacheKey, value: Arc<LoadedTexture>) {
        let size = value.data.len()
            + value.slim.as_ref().map_or(0, |(d, _)| d.len())
            + value.grid.as_ref().map_or(0, |g| g.data.len());
        if size > TEXTURE_CACHE_LIMIT || self.entries.contains_key(&key) {
            return;
        }
        self.entries.insert(key.clone(), (Arc::clone(&value), size));
        self.order.push(key);
        self.total += size;
        while self.total > TEXTURE_CACHE_LIMIT {
            let Some(old) = self.order.first().cloned() else {
                break;
            };
            self.order.remove(0);
            if let Some((_, s)) = self.entries.remove(&old) {
                self.total = self.total.saturating_sub(s);
            }
        }
    }
}

static TEXTURE_CACHE: OnceLock<Mutex<TextureCache>> = OnceLock::new();

fn texture_cache() -> &'static Mutex<TextureCache> {
    TEXTURE_CACHE.get_or_init(|| Mutex::new(TextureCache::new()))
}

#[derive(Clone, Default)]
struct OverrideValues {
    double_sided: Option<bool>,
    alpha_mode: Option<String>,
    outline: Option<bool>,
    outline_width_mm: Option<f64>,
    outline_color: Option<Vec<f64>>,
    shade_shift: Option<f64>,
    shade_toony: Option<f64>,
    shade_scale: Option<f64>,
}

/// 逐个 PMX 材质生成 glTF 材质，贴图写进 `gb`（`vrmio.GLBBuilder`）。
///
/// `flat` 是表情展开结果（见 [`crate::flat::FlatMorph`]）——会把材质隐藏掉的材质表情
/// 决定该材质用 MASK。结果在 [`MaterialBuilder::materials`]（glTF materials）和
/// [`MaterialBuilder::props_0x`]（0.x 的 materialProperties）。
///
/// 典型调用顺序（与 `pmx2vrm.py` 一致）：
///
/// 1. `let mut mb = MaterialBuilder::new(&model, base_dir, &mut gb, is1, &flat, opts);`
/// 2. `mb.prefetch(4);`（并行预读贴图，可省略）
/// 3. 网格阶段为每个实际使用的 PMX 材质调用 `mb.make(mi, &model.materials[mi])`，返回
///    glTF 材质序号；
/// 4. `mb.finalize();`（关闭双层半透明材质的双面）
/// 5. 把 `mb.materials` 写进 glTF，把 `mb.props_0x` 交给 VRM 0.x 扩展；
/// 6. `mb.log_summary(&mut logger);`
///
/// 注意：`gb` 以 `&mut` 形式借给 builder，构造后到 builder 释放前不要再用 `gb`；
/// 释放后再用同一个 `gb` 写 accessor / 图片。贴图是在 `resolve_tex` 时写进 `gb` 的。
pub struct MaterialBuilder<'a> {
    /// 被转换的 PMX 模型。
    pub model: &'a Model,
    /// 模型所在目录（贴图查找基准）。
    pub base_dir: PathBuf,
    /// 模型缩放比例。
    pub scale: Option<f64>,
    /// 贴图瘦身器。
    pub tex_opt: Option<&'a mut TextureOptimizer>,
    /// 已统计的贴图透明度（键见 [`alpha_key`]）。
    pub known_alpha: HashMap<String, Option<AlphaStats>>,
    /// 直传的源贴图路径表。
    pub tex_files: HashMap<i32, PathBuf>,
    /// 按不透明处理的贴图序号。
    pub opaque_tex: BTreeSet<i32>,
    pre: HashMap<i32, Option<Arc<LoadedTexture>>>,
    toon_pre: HashMap<i32, Option<ToonShading>>,
    /// 贴图文件名查找器。
    pub finder: TextureFinder,
    /// 日志汇报：不在记录位置但按文件名找到的贴图。
    pub tex_moved: BTreeSet<String>,
    /// 日志汇报：找不到的贴图。
    pub tex_missing: BTreeSet<String>,
    /// 日志汇报：读取失败的贴图。
    pub tex_bad: BTreeSet<String>,
    /// glTF 材质输出。
    pub gb: &'a mut GlbBuilder,
    /// 是否写出 VRM 1.0 的 MToon 扩展（否则写 0.x materialProperties）。
    pub is1: bool,
    /// 是否自动生成描边。
    pub outline: bool,
    /// 规则里的全局描边宽度（毫米）。
    pub outline_width_mm: Option<f64>,
    /// 规则里「透明材质跳过描边」开关。
    pub outline_skip_transparent: bool,
    /// 编译后的材质覆写列表。
    pub mat_overrides: Vec<MatOverride>,
    double_overridden: BTreeSet<usize>,
    /// 是否强制双面。
    pub force_double_sided: bool,
    /// 被剪掉的死隐藏材质。
    pub dead_mats: BTreeSet<usize>,
    /// 「所有材质双面」时仍保持单面的描边外壳 / 内侧面：材质序号 → (朝里比例, 反向比例)。
    pub keep_one_sided: BTreeMap<usize, (f64, f64)>,
    /// PMX 材质序号 → glTF 材质序号（仅 BLEND 材质）。
    pub blend_mats: BTreeMap<usize, i32>,
    /// 自带内外双层表面的半透明材质：材质序号 → 配对比例。
    pub double_walled: BTreeMap<usize, f64>,
    /// 生成的 glTF materials。
    pub materials: Vec<Value>,
    /// 生成的 VRM 0.x materialProperties（`is1 == false` 时）。
    pub props_0x: Vec<Value>,
    /// PMX 贴图序号 → glTF texture 序号缓存（-1 表示没有 / 读不了）。
    pub img_cache: HashMap<i32, i32>,
    /// PMX 贴图序号 → `png_alpha_stats` 结果（`Some(None)` 表示算过但无 alpha）。
    pub tex_alpha: HashMap<i32, Option<AlphaStats>>,
    /// PMX 贴图序号 → 缩小的 alpha 网格（只记录整张图里有透明像素的贴图）。
    pub tex_grid: HashMap<i32, AlphaGrid>,
    /// 按 UV 覆盖区域统计后不再算透明的材质数。
    pub alpha_by_uv: usize,
    /// toon 换算结果缓存。
    pub toon_cache: HashMap<ToonKey, Option<ToonShading>>,
    /// BLEND 材质的绘制排序（最多 9）。
    pub blend_rank: i32,
    /// 被忽略的乘算球面贴图（`.sph`）材质数。
    pub sph_skipped: u32,
    /// PMX 材质序号 → 材质表情能把 alpha 压到多低。
    pub morph_min_alpha: HashMap<usize, f64>,
    /// PMX 材质序号 → 材质表情能把 alpha 抬到多高。
    pub morph_max_alpha: HashMap<usize, f64>,
    /// PMX 材质序号 → 它的第一个面在 `model.faces` 里的位置。
    pub face_start: Vec<usize>,
}

impl<'a> MaterialBuilder<'a> {
    /// 创建材质构建器。
    ///
    /// * `model` / `base_dir` / `gb` / `is1` / `flat` 与 Python 同名参数一致；
    /// * `options` 收拢剩余关键字参数，默认值等价于 Python
    ///   `outline=False, force_double_sided=False, tex_opt=None, known_alpha=None,
    ///   tex_files=None, opaque_tex=None, scale=None, ignore_global_alpha_morph=None,
    ///   prune_dead_alpha0=None, rules=None`。
    pub fn new(
        model: &'a Model,
        base_dir: impl Into<PathBuf>,
        gb: &'a mut GlbBuilder,
        is1: bool,
        flat: &[FlatMorph],
        options: MaterialBuilderOptions<'a>,
    ) -> Self {
        let MaterialBuilderOptions {
            outline,
            force_double_sided,
            scale,
            ignore_global_alpha_morph,
            prune_dead_alpha0,
            rules,
            known_alpha,
            tex_files,
            opaque_tex,
            tex_opt,
        } = options;
        let ignore_global = ignore_global_alpha_morph
            .unwrap_or_else(|| rules.map_or(true, |r| r.ignore_global_alpha_morph));
        let prune_dead =
            prune_dead_alpha0.unwrap_or_else(|| rules.map_or(true, |r| r.prune_dead_alpha0));
        let base_dir = base_dir.into();
        let finder = TextureFinder::new(base_dir.clone());
        let dead_mats = if prune_dead {
            dead_alpha0_materials(model, flat)
        } else {
            BTreeSet::new()
        };
        let keep_one_sided = if force_double_sided {
            one_sided_layers(model)
                .into_iter()
                .filter(|(k, _)| !dead_mats.contains(k))
                .collect()
        } else {
            BTreeMap::new()
        };
        let mut morph_min_alpha: HashMap<usize, f64> = HashMap::new();
        let mut morph_max_alpha: HashMap<usize, f64> = HashMap::new();
        for f in flat {
            let ops = &f.ops;
            if ops.is_empty() {
                continue;
            }
            let ops_min: Vec<MaterialOp> = if ignore_global {
                ops.iter().filter(|o| o.mat != -1).cloned().collect()
            } else {
                Vec::new()
            };
            let use_ops_min = ignore_global && !ops_min.is_empty();
            for (mi_, mat) in model.materials.iter().enumerate() {
                let r = morph_material(mat, ops, mi_ as i32);
                if let Some(ref r) = r {
                    let v = r.0[3];
                    let e = morph_max_alpha.entry(mi_).or_insert(0.0);
                    if v > *e {
                        *e = v;
                    }
                    if !ignore_global {
                        let e = morph_min_alpha.entry(mi_).or_insert(1.0);
                        if v < *e {
                            *e = v;
                        }
                    }
                }
                if use_ops_min {
                    if let Some(r_min) = morph_material(mat, &ops_min, mi_ as i32) {
                        let v = r_min.0[3];
                        let e = morph_min_alpha.entry(mi_).or_insert(1.0);
                        if v < *e {
                            *e = v;
                        }
                    }
                }
            }
        }
        let mut face_start = Vec::with_capacity(model.materials.len());
        let mut k = 0usize;
        for mat in &model.materials {
            face_start.push(k);
            let fc = if mat.faces > 0 { mat.faces as usize } else { 0 };
            k = k.saturating_add(fc);
        }
        let mat_overrides = rules.map(|r| r.mat_overrides.clone()).unwrap_or_default();
        let outline_width_mm = rules.and_then(|r| r.outline_width_mm);
        let outline_skip_transparent = rules.map_or(false, |r| r.outline_skip_transparent);
        MaterialBuilder {
            model,
            base_dir,
            scale,
            tex_opt,
            known_alpha,
            tex_files,
            opaque_tex,
            pre: HashMap::new(),
            toon_pre: HashMap::new(),
            finder,
            tex_moved: BTreeSet::new(),
            tex_missing: BTreeSet::new(),
            tex_bad: BTreeSet::new(),
            gb,
            is1,
            outline,
            outline_width_mm,
            outline_skip_transparent,
            mat_overrides,
            double_overridden: BTreeSet::new(),
            force_double_sided,
            dead_mats,
            keep_one_sided,
            blend_mats: BTreeMap::new(),
            double_walled: BTreeMap::new(),
            materials: Vec::new(),
            props_0x: Vec::new(),
            img_cache: HashMap::new(),
            tex_alpha: HashMap::new(),
            tex_grid: HashMap::new(),
            alpha_by_uv: 0,
            toon_cache: HashMap::new(),
            blend_rank: 0,
            sph_skipped: 0,
            morph_min_alpha,
            morph_max_alpha,
            face_start,
        }
    }

    /// PMX 贴图序号 → `(磁盘上的文件路径, "exact" | "moved" | None)`。优先用调用方直传的 `tex_files`。
    fn find_info(&self, idx: i32) -> (Option<PathBuf>, Option<&'static str>) {
        if let Some(p) = self.tex_files.get(&idx) {
            if !p.as_os_str().is_empty() {
                return (Some(p.clone()), Some("exact"));
            }
        }
        if idx < 0 || idx as usize >= self.model.textures.len() {
            return (None, None);
        }
        self.finder.find(&self.model.textures[idx as usize])
    }

    /// PMX 贴图序号 → 磁盘上的文件路径（找不到为 `None`）。
    fn find(&self, idx: i32) -> Option<PathBuf> {
        self.find_info(idx).0
    }

    /// 贴图槽是否有非空路径（或调用方直传路径）；PMX 的空字符串占位槽视同无贴图。
    fn has_tex_path(&self, idx: i32) -> bool {
        if idx < 0 || idx as usize >= self.model.textures.len() {
            return false;
        }
        self.tex_files.contains_key(&idx) || !self.model.textures[idx as usize].trim().is_empty()
    }

    /// PMX 贴图序号 → `(原图数据, mime, 透明统计, 瘦身后的 (数据, mime), 缩小的 alpha)`；
    /// 读不了为 `None`。不改动 `self` 的状态，因此可以在多线程里并发调用。
    fn load(&self, idx: i32) -> Option<Arc<LoadedTexture>> {
        let prof = std::env::var_os("VRMIFY_PROFILE").is_some();
        let t_all = std::time::Instant::now();
        let c = self.find(idx)?;
        let key = alpha_key(&c);
        let has_known = self.known_alpha.contains_key(&key);
        let need_opt = self.tex_opt.as_ref().map_or(false, |o| o.active());
        // 默认路径（无已知 alpha、无透明剥离、无瘦身）的完整结果可跨转换复用。
        let cache_enabled = std::env::var_os("VRMIFY_NO_TEX_CACHE").is_none();
        let cache_key =
            if cache_enabled && !has_known && !need_opt && !self.opaque_tex.contains(&idx) {
                std::fs::metadata(&c).ok().and_then(|m| {
                    let modified = m.modified().ok()?;
                    let nanos = modified
                        .duration_since(std::time::UNIX_EPOCH)
                        .ok()?
                        .as_nanos();
                    Some(TextureCacheKey {
                        path: key.clone(),
                        len: m.len(),
                        modified_ns: nanos,
                    })
                })
            } else {
                None
            };
        if let Some(ck) = &cache_key {
            if let Some(hit) = texture_cache().lock().unwrap().get(ck) {
                if prof {
                    eprintln!(
                        "PROFILE_TEX\t{}\t{}\tcache=hit\ttotal={:.1}",
                        idx,
                        c.file_name()
                            .map(|s| s.to_string_lossy().into_owned())
                            .unwrap_or_default(),
                        t_all.elapsed().as_secs_f64() * 1000.0
                    );
                }
                return Some(hit);
            }
        }
        let (data_opt, mime_opt) = vrmio::load_texture(&c);
        let t_read = t_all.elapsed().as_secs_f64() * 1000.0;
        let data = match data_opt {
            Some(d) if !d.is_empty() => d,
            _ => return None,
        };
        let mut mime = mime_opt.unwrap_or("image/png").to_string();
        let mut data = data;
        if self.opaque_tex.contains(&idx) {
            let (d, m) = imgio::strip_alpha_bytes(&data, &mime);
            data = d;
            mime = m;
            let slim = self
                .tex_opt
                .as_ref()
                .filter(|o| o.active())
                .map(|o| o.process(&data, &mime));
            return Some(Arc::new(LoadedTexture {
                data,
                mime,
                alpha: None,
                slim,
                grid: None,
            }));
        }
        let mut alpha: Option<AlphaStats> = if has_known {
            self.known_alpha.get(&key).copied().flatten()
        } else {
            None
        };
        let is_png = data.len() >= 8 && data[..8] == imgio::PNG_MAGIC;
        let mut need_alpha = !has_known && is_png;
        let transparent = |a: Option<AlphaStats>| -> bool {
            match a {
                Some((n, trans, _)) => n > 0 && trans as f64 >= n as f64 * 0.001,
                None => false,
            }
        };
        let known_trans = has_known && transparent(alpha);
        let mut grid: Option<AlphaGrid> = None;
        let mut slim: Option<(Vec<u8>, String)> = None;
        let mut t_alpha = 0.0f64;
        let mut t_grid = 0.0f64;
        // 透明 PNG 只解码一次：alpha 统计与 alpha 网格复用同一份 flat RGBA 像素。
        let mut decoded_rgba: Option<(u32, u32, Vec<u8>)> = None;
        if need_alpha {
            let ta = std::time::Instant::now();
            // PNG IHDR 的颜色类型在偏移 25：4=灰度+alpha，6=RGBA（必定有 alpha 通道）。
            // 其它颜色类型（RGB、无 alpha 的调色板等）仍走原函数，保持与 Python 一致。
            let color_type = data.get(25).copied().unwrap_or(0);
            if matches!(color_type, 4 | 6) {
                if let Some((w, h, flat)) = vrmio::decode_rgba_flat(&data, usize::MAX) {
                    let mut n = 0u64;
                    let mut trans = 0u64;
                    let mut mid = 0u64;
                    for px in flat.chunks_exact(4) {
                        n += 1;
                        let a = px[3];
                        if a < 250 {
                            trans += 1;
                            if a > 10 && a < 245 {
                                mid += 1;
                            }
                        }
                    }
                    alpha = Some((n, trans, mid));
                    decoded_rgba = Some((w, h, flat));
                } else {
                    alpha = vrmio::png_alpha_stats(&data);
                }
            } else {
                alpha = vrmio::png_alpha_stats(&data);
            }
            t_alpha = ta.elapsed().as_secs_f64() * 1000.0;
            need_alpha = false;
        }
        let _ = need_alpha;
        if transparent(alpha) {
            let tg = std::time::Instant::now();
            grid = match &decoded_rgba {
                Some((w, h, flat)) => alpha_grid_flat(*w, *h, flat),
                None => alpha_grid(&data),
            };
            t_grid = tg.elapsed().as_secs_f64() * 1000.0;
        } else if known_trans {
            let tg = std::time::Instant::now();
            grid = alpha_grid(&data);
            t_grid = tg.elapsed().as_secs_f64() * 1000.0;
        }
        drop(decoded_rgba);
        if need_opt {
            if let Some(o) = self.tex_opt.as_ref() {
                slim = Some(o.process(&data, &mime));
            }
        }
        if prof {
            eprintln!(
                "PROFILE_TEX\t{}\t{}\tread={:.1}\talpha={:.1}\tgrid={:.1}\ttotal={:.1}",
                idx,
                c.file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                t_read,
                t_alpha,
                t_grid,
                t_all.elapsed().as_secs_f64() * 1000.0
            );
        }
        let out = Arc::new(LoadedTexture {
            data,
            mime,
            alpha,
            slim,
            grid,
        });
        if let Some(ck) = cache_key {
            texture_cache().lock().unwrap().put(ck, Arc::clone(&out));
        }
        Some(out)
    }

    /// PMX 自定义 toon 贴图序号 → `_toon_shading` 结果（无副作用，可并发预取）。
    fn load_toon(&self, idx: i32) -> Option<ToonShading> {
        let prof = std::env::var_os("VRMIFY_PROFILE").is_some();
        let t0 = std::time::Instant::now();
        let path = self.find(idx)?;
        let bytes = std::fs::read(&path).ok()?;
        let info = toon_column_info(&bytes, TOON_MAX_PIXELS)?;
        let (w, h, col) = info;
        let r = toon_shading(&col)?;
        // 部分 MME 模型把眼部反射图（envmap/matcap/sphere）误放进 toon 槽：正方形贴图四周
        // 为黑边、中央有高光，按 toon 取上下两端会乘出全黑眼睛，回退为无 toon。
        let name = path
            .file_name()
            .map(|s| s.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        let lit_max = r.lit.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let dark_max = r.dark.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        if w == h
            && eye_envmap_re().search(&name)
            && eye_name_re().search(&name)
            && lit_max < 0.01
            && dark_max < 0.01
            && col
                .iter()
                .any(|rgb| rgb.iter().cloned().fold(f64::NEG_INFINITY, f64::max) > 0.1)
        {
            return None;
        }
        if prof {
            eprintln!(
                "PROFILE_TEX\ttoon\t{}\t{}\ttotal={:.1}",
                idx,
                path.file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        Some(r)
    }

    /// 材质要用的贴图（含自定义 toon）先一起读好，结果留给 `resolve_tex` / `toon_params`。
    ///
    /// Python 版用线程池并行；这里用 `std::thread::scope` + 共享原子下标动态取任务，
    /// 由最多 `threads` 个线程并行读取（`load` 不修改 self，可以安全共享）。预读结果写回
    /// `self.pre`，贴图写进 GLB 的顺序仍由后面 `resolve_tex` 的调用顺序决定，与延迟读取一致。
    pub fn prefetch(&mut self, threads: usize) {
        let mut want: Vec<i32> = Vec::new();
        let mut want_toon: Vec<i32> = Vec::new();
        for (mi_, mat) in self.model.materials.iter().enumerate() {
            if mat.faces < 3 || self.dead_mats.contains(&mi_) {
                continue;
            }
            let sph = if mat.sph_mode == 2 { mat.sph } else { -1 };
            for idx in [mat.tex, sph] {
                if self.has_tex_path(idx) && !want.contains(&idx) {
                    want.push(idx);
                }
            }
            if mat.toon_flag == 0 && self.has_tex_path(mat.toon) && !want_toon.contains(&mat.toon) {
                want_toon.push(mat.toon);
            }
        }
        let nthreads = threads.max(1).min(want.len().max(1));
        if nthreads <= 1 || want.len() < 2 {
            for idx in want {
                let got = self.load(idx);
                self.pre.insert(idx, got);
            }
        } else {
            let this: &Self = self;
            // 动态取任务（共享下标），避免静态分块时最大贴图和一堆小图落进同一块而失衡。
            let next = std::sync::atomic::AtomicUsize::new(0);
            let results: std::sync::Mutex<Vec<(i32, Option<Arc<LoadedTexture>>)>> =
                std::sync::Mutex::new(Vec::with_capacity(want.len()));
            std::thread::scope(|scope| {
                for _ in 0..nthreads {
                    scope.spawn(|| loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= want.len() {
                            break;
                        }
                        let idx = want[i];
                        let got = this.load(idx);
                        results.lock().unwrap().push((idx, got));
                    });
                }
            });
            let results = results.into_inner().unwrap();
            for (idx, got) in results {
                self.pre.insert(idx, got);
            }
        }
        for idx in want_toon {
            let got = self.load_toon(idx);
            self.toon_pre.insert(idx, got);
        }
    }

    /// PMX 贴图序号 → glTF texture 序号（-1 = 没有 / 读不了）。
    pub fn resolve_tex(&mut self, idx: i32) -> i32 {
        if !self.has_tex_path(idx) {
            return -1;
        }
        if let Some(&ti) = self.img_cache.get(&idx) {
            return ti;
        }
        let got = if let Some(v) = self.pre.remove(&idx) {
            v
        } else {
            self.load(idx)
        };
        let rel = self
            .model
            .textures
            .get(idx as usize)
            .cloned()
            .unwrap_or_default();
        let (path, how) = self.find_info(idx);
        if path.is_none() {
            self.tex_missing.insert(rel.clone());
        } else if got.is_none() {
            self.tex_bad.insert(rel.clone());
        } else if how == Some("moved") {
            self.tex_moved.insert(rel.clone());
        }
        let Some(lt) = got else {
            self.img_cache.insert(idx, -1);
            return -1;
        };
        self.tex_alpha.insert(idx, lt.alpha);
        if let Some(g) = &lt.grid {
            self.tex_grid.insert(idx, g.clone());
        }
        // 没有瘦身结果（优化器未激活）时直接用原图，不再复制一份字节。
        let optimized = match self.tex_opt.as_deref_mut() {
            Some(opt) if lt.slim.is_some() => Some(opt.account(&lt.data, lt.slim.clone().unwrap())),
            _ => None,
        };
        let image = match optimized {
            Some((data, mime)) => self.gb.add_image(data.as_slice(), &mime),
            None => self.gb.add_image(lt.data.as_slice(), &lt.mime),
        };
        let ti = self.gb.add_texture(image) as i32;
        self.img_cache.insert(idx, ti);
        ti
    }

    /// 材质的 toon 渐变 → `(亮部色, 阴影色, shift, toony)`；没有 toon、共享 toon07～10、
    /// 贴图找不到或解不了时返回 `None`（走默认阴影）。
    pub fn toon_params(&mut self, mat: &Material) -> Option<ToonShading> {
        let key = if mat.toon_flag != 0 {
            ToonKey::Shared(mat.toon)
        } else if self.has_tex_path(mat.toon) {
            ToonKey::Texture(mat.toon)
        } else {
            return None;
        };
        if let Some(cached) = self.toon_cache.get(&key) {
            return *cached;
        }
        let r = match key {
            ToonKey::Shared(t) => shared_toon(t).and_then(|(lit, dark)| {
                let mut col: Vec<[f64; 3]> = Vec::with_capacity(32);
                col.extend(std::iter::repeat(lit).take(16));
                col.extend(std::iter::repeat(dark).take(16));
                toon_shading(&col)
            }),
            ToonKey::Texture(idx) => {
                if let Some(v) = self.toon_pre.remove(&idx) {
                    v
                } else {
                    self.load_toon(idx)
                }
            }
        };
        self.toon_cache.insert(key, r);
        r
    }

    /// MMD 显示色（[`mmd_color`]）→ MToon 的 `(亮部 RGBA, 阴影 RGB, shift, toony)`。
    pub fn lit_shade(&mut self, mat: &Material, color: [f64; 4]) -> ([f64; 4], [f64; 3], f64, f64) {
        let Some(tp) = self.toon_params(mat) else {
            // 没有可用的 toon：实际几乎都是眼睛、高光、眉睫、嘴、表情贴片。按二次元的
            // 惯例（原生 VRoid 的眼睛、眉毛阴影色都是白）不画阴影，不然一进投影眼睛就发黑。
            return (color, [color[0], color[1], color[2]], 0.0, 0.9);
        };
        let lit = [
            color[0] * tp.lit[0],
            color[1] * tp.lit[1],
            color[2] * tp.lit[2],
            color[3],
        ];
        let dark = [
            color[0] * tp.dark[0],
            color[1] * tp.dark[1],
            color[2] * tp.dark[2],
        ];
        (lit, dark, tp.shift, tp.toony)
    }

    /// 材质贴图的透明统计（同 `png_alpha_stats`），只算这个材质的 UV 覆盖到的部分。
    ///
    /// 整张图没有透明像素（没有网格 / 没有 UV 统计）时直接返回整图统计。三角面按 UV 画到
    /// 缩小的 alpha 图上，只统计盖住的像素；UV 全落在完全透明的地方时退回整图统计。
    pub fn used_alpha(&self, mi_: usize, mat: &Material) -> Option<AlphaStats> {
        let whole = self.tex_alpha.get(&mat.tex).copied().flatten();
        let Some(grid) = self.tex_grid.get(&mat.tex) else {
            return whole;
        };
        if mat.faces < 3 {
            return whole;
        }
        let w = grid.width as usize;
        let h = grid.height as usize;
        if w == 0 || h == 0 || grid.data.len() != w * h {
            return whole;
        }
        let s = self.face_start.get(mi_).copied().unwrap_or(0);
        let faces = &self.model.faces;
        let verts = &self.model.vertices;
        let count = if mat.faces > 0 { mat.faces as usize } else { 0 };
        let mut mask = vec![false; w * h];
        let mut t = s;
        while t + 2 < s.saturating_add(count) && t + 2 < faces.len() {
            let a = faces[t] as usize;
            let b = faces[t + 1] as usize;
            let c = faces[t + 2] as usize;
            if a < verts.len() && b < verts.len() && c < verts.len() {
                let u0 = verts[a].uv[0] as f64;
                let v0 = verts[a].uv[1] as f64;
                let u1 = verts[b].uv[0] as f64;
                let v1 = verts[b].uv[1] as f64;
                let u2 = verts[c].uv[0] as f64;
                let v2 = verts[c].uv[1] as f64;
                // 平铺（repeat）：整个三角形移到最小角所在的那一格。
                let ou = u0.min(u1).min(u2).floor();
                let ov = v0.min(v1).min(v2).floor();
                let pts = [
                    [(u0 - ou) * w as f64, (v0 - ov) * h as f64],
                    [(u1 - ou) * w as f64, (v1 - ov) * h as f64],
                    [(u2 - ou) * w as f64, (v2 - ov) * h as f64],
                ];
                fill_polygon(&mut mask, w, h, pts);
            }
            t += 3;
        }
        let mut hist = [0u64; 256];
        for (i, &on) in mask.iter().enumerate() {
            if on {
                hist[grid.data[i] as usize] += 1;
            }
        }
        let total: u64 = hist.iter().sum();
        let trans: u64 = hist[..250].iter().sum();
        let mid: u64 = hist[11..245].iter().sum();
        let st = (total, trans, mid);
        // UV 全落在完全透明的地方：靠 UV 表情挪过去才显示的贴片（表情符号）、靠材质表情
        // 显示的部件，初始 UV 说明不了什么，按整张图统计。
        if total - trans + mid > 0 {
            Some(st)
        } else {
            whole
        }
    }

    /// `OPAQUE` / `MASK` / `BLEND`。
    ///
    /// 贴图自带透明通道（头发高光层、瞳孔、镂空裙摆）时按 alpha 分布判断：
    /// * 半透明像素占可见像素的比例低（只有抗锯齿边缘）→ MASK（裁剪，不需要排序）；
    /// * 比例高（柔和的叠加层、薄纱）→ BLEND；
    /// * 材质表情会把它隐藏（alpha → 0）的不透明材质用 MASK，才能真的隐藏。
    pub fn alpha_mode(&mut self, mi_: usize, mat: &Material) -> &'static str {
        let da = mat.diffuse[3] as f64;
        let morph_reveal =
            da <= 0.001 && self.morph_max_alpha.get(&mi_).copied().unwrap_or(0.0) > 0.5;
        if da >= 0.98 && da < 0.999 {
            let skin_name = format!("{} {}", mat.name, mat.name_en);
            let morph_alpha = self.morph_min_alpha.get(&mi_).copied().unwrap_or(1.0);
            if (morph_alpha <= 0.001 || morph_alpha >= da - 1e-6)
                && skin_mat_re().search(&skin_name)
                && !skin_trans_excl_re().search(&skin_name)
            {
                let st = self.used_alpha(mi_, mat);
                let whole = self.tex_alpha.get(&mat.tex).copied().flatten();
                if see_through(whole) && !see_through(st) {
                    self.alpha_by_uv += 1;
                }
                // 近不透明皮肤（如 0.99）常仅用于 MMD 绘制排序；在 VRM 走 BLEND 会关
                // 深度写引发穿帮。贴图已加载且无透明像素、且无半透明过渡材质表情时转
                // OPAQUE（有隐藏表情则 MASK）。
                if self.tex_alpha.contains_key(&mat.tex) {
                    let opaque = match st {
                        None => true,
                        Some(s) => s.0 > 0 && s.1 == 0,
                    };
                    if opaque {
                        return if morph_alpha <= 0.001 {
                            "MASK"
                        } else {
                            "OPAQUE"
                        };
                    }
                }
            }
            return "BLEND";
        }
        if da < 0.999 && !morph_reveal {
            return "BLEND";
        }
        let st = self.used_alpha(mi_, mat);
        let whole = self.tex_alpha.get(&mat.tex).copied().flatten();
        if see_through(whole) && !see_through(st) {
            self.alpha_by_uv += 1;
        }
        if morph_reveal {
            // 默认隐藏、靠材质表情显示的部件：用 MASK，显示出来时就是普通的不透明材质。
            if let Some(s) = st {
                if see_through(Some(s)) && s.2 as f64 >= ((s.0 - s.1 + s.2) as f64) * 0.3 {
                    return "BLEND";
                }
            }
            return "MASK";
        }
        if let Some(s) = st {
            if see_through(Some(s)) {
                let n = s.0 as f64;
                let trans = s.1 as f64;
                let mid = s.2 as f64;
                let visible = n - trans + mid;
                if visible <= 0.0 || mid >= visible * 0.3 {
                    return "BLEND";
                }
                return "MASK";
            }
        }
        if self.morph_min_alpha.get(&mi_).copied().unwrap_or(1.0) < 0.5 {
            return "MASK";
        }
        "OPAQUE"
    }

    /// 按顺序匹配 `materials.overrides`，合并命中的逐材质覆写字段。
    fn match_override(&self, mat: &Material) -> OverrideValues {
        let mut merged = OverrideValues::default();
        if self.mat_overrides.is_empty() {
            return merged;
        }
        let names = [mat.name.as_str(), mat.name_en.as_str()];
        for ov in &self.mat_overrides {
            if !ov.matches_names(names.iter().copied()) {
                continue;
            }
            if let Some(v) = ov.double_sided {
                merged.double_sided = Some(v);
            }
            if let Some(v) = &ov.alpha_mode {
                merged.alpha_mode = Some(v.clone());
            }
            if let Some(v) = ov.outline {
                merged.outline = Some(v);
            }
            if let Some(v) = ov.outline_width_mm {
                merged.outline_width_mm = Some(v);
            }
            if let Some(v) = &ov.outline_color {
                merged.outline_color = Some(v.clone());
            }
            if let Some(v) = ov.shade_shift {
                merged.shade_shift = Some(v);
            }
            if let Some(v) = ov.shade_toony {
                merged.shade_toony = Some(v);
            }
            if let Some(v) = ov.shade_scale {
                merged.shade_scale = Some(v);
            }
        }
        merged
    }

    /// 生成一个 glTF 材质，返回它在 [`MaterialBuilder::materials`] 里的序号。
    ///
    /// 对应 Python `MaterialBuilder.make(mi, mat)`；`mi` 是 PMX 材质序号（`usize`），
    /// `mat` 一般就是 `&self.model.materials[mi]`。网格阶段每个实际有面的材质调用一次。
    pub fn make(&mut self, mi_: usize, mat: &Material) -> i32 {
        let ov = self.match_override(mat);
        let ti = self.resolve_tex(mat.tex);
        // 亮部 / 阴影色和明暗交界按 PMX 的 toon 渐变换算。
        let color = mmd_color(mat.diffuse, mat.ambient);
        let (mut diff, mut shade, mut shift, mut toony) = self.lit_shade(mat, color);
        if let Some(s) = ov.shade_scale {
            for k in 0..3 {
                shade[k] = (diff[k] * s).clamp(0.0, 1.0);
            }
        }
        if let Some(v) = ov.shade_shift {
            shift = v;
        }
        if let Some(v) = ov.shade_toony {
            toony = v;
        }
        let mode: String = match &ov.alpha_mode {
            Some(m) => m.clone(),
            None => self.alpha_mode(mi_, mat).to_string(),
        };
        if mode == "OPAQUE" {
            diff[3] = 1.0;
        }
        let double = if let Some(d) = ov.double_sided {
            self.double_overridden.insert(mi_);
            d
        } else {
            (mat.flag & 0x01) != 0
                || (self.force_double_sided && !self.keep_one_sided.contains_key(&mi_))
        };
        // 加算球面贴图（sph_mode 2）≈ MToon 的 matcap（同样是加算）；乘算（1）没有对应项。
        let mut si = -1i32;
        if mat.sph_mode == 2 {
            si = self.resolve_tex(mat.sph);
        } else if mat.sph_mode == 1 && self.has_tex_path(mat.sph) {
            self.sph_skipped += 1;
        }
        let mut rq = 0i32;
        if mode == "BLEND" {
            // 半透明按 PMX 材质顺序排绘制顺序。
            rq = self.blend_rank.min(9);
            self.blend_rank += 1;
        }
        let authored_edge = (mat.flag & 0x10) != 0;
        let mut edge_mm = if let Some(v) = ov.outline_width_mm {
            v
        } else if let Some(v) = self.outline_width_mm {
            v
        } else {
            mat.edge_size as f64
        };
        let edge = if let Some(o) = ov.outline {
            if o {
                if edge_mm <= 0.0
                    && ov.outline_width_mm.is_none()
                    && self.outline_width_mm.is_none()
                {
                    edge_mm = 1.0;
                }
                edge_mm > 0.0
            } else {
                false
            }
        } else {
            self.outline
                && authored_edge
                && edge_mm > 0.0
                && !self.keep_one_sided.contains_key(&mi_)
                && !(self.outline_skip_transparent && mode != "OPAQUE")
                && !(is_inner_mouth(mat) && !authored_edge)
        };
        let edge_color: Vec<f64> = match &ov.outline_color {
            Some(v) => v.clone(),
            None => mat.edge_color[..3].iter().map(|&x| x as f64).collect(),
        };
        // 材质名在模型内唯一：有的程序按材质名找材质，PMX 允许重名。
        let base_name = if mat.name.is_empty() {
            format!("mat{}", mi_)
        } else {
            mat.name.clone()
        };
        let used: std::collections::HashSet<&str> = self
            .materials
            .iter()
            .filter_map(|m| m.get("name").and_then(Value::as_str))
            .collect();
        let mut name = base_name.clone();
        let mut suffix = 2;
        while used.contains(name.as_str()) {
            name = format!("{}_{}", base_name, suffix);
            suffix += 1;
        }

        let mut pbr = Map::new();
        pbr.insert("baseColorFactor".into(), json!(lin_rgb(&diff)));
        pbr.insert("metallicFactor".into(), json!(0.0));
        pbr.insert("roughnessFactor".into(), json!(0.9));
        if ti >= 0 {
            let mut bt = Map::new();
            bt.insert("index".into(), json!(ti));
            pbr.insert("baseColorTexture".into(), Value::Object(bt));
        }
        let mut gmat = Map::new();
        gmat.insert("name".into(), Value::String(name.clone()));
        gmat.insert("pbrMetallicRoughness".into(), Value::Object(pbr));
        gmat.insert("doubleSided".into(), Value::Bool(double));
        gmat.insert("emissiveFactor".into(), json!([0.0, 0.0, 0.0]));
        gmat.insert("alphaMode".into(), Value::String(mode.clone()));
        if mode == "MASK" {
            gmat.insert("alphaCutoff".into(), json!(0.5));
        }

        if self.is1 {
            let mut mt = Map::new();
            mt.insert("specVersion".into(), json!("1.0"));
            mt.insert("transparentWithZWrite".into(), Value::Bool(false));
            mt.insert("renderQueueOffsetNumber".into(), json!(rq));
            mt.insert("shadeColorFactor".into(), json!(lin_rgb(&shade)));
            mt.insert("shadingShiftFactor".into(), json!(round_digits(shift, 4)));
            mt.insert("shadingToonyFactor".into(), json!(round_digits(toony, 4)));
            mt.insert("giEqualizationFactor".into(), json!(0.9));
            mt.insert(
                "matcapFactor".into(),
                if si >= 0 {
                    json!([1.0, 1.0, 1.0])
                } else {
                    json!([0.0, 0.0, 0.0])
                },
            );
            mt.insert("parametricRimColorFactor".into(), json!([0.0, 0.0, 0.0]));
            mt.insert("parametricRimFresnelPowerFactor".into(), json!(5.0));
            mt.insert("parametricRimLiftFactor".into(), json!(0.0));
            mt.insert("rimLightingMixFactor".into(), json!(1.0));
            mt.insert(
                "outlineWidthMode".into(),
                json!(if edge { "worldCoordinates" } else { "none" }),
            );
            mt.insert(
                "outlineWidthFactor".into(),
                json!(if edge { edge_mm * 0.001 } else { 0.0 }),
            );
            mt.insert("outlineColorFactor".into(), json!(lin_rgb(&edge_color)));
            mt.insert("outlineLightingMixFactor".into(), json!(1.0));
            if ti >= 0 {
                let mut o = Map::new();
                o.insert("index".into(), json!(ti));
                mt.insert("shadeMultiplyTexture".into(), Value::Object(o));
            }
            if si >= 0 {
                let mut o = Map::new();
                o.insert("index".into(), json!(si));
                mt.insert("matcapTexture".into(), Value::Object(o));
            }
            let mut ext = Map::new();
            ext.insert("VRMC_materials_mtoon".into(), Value::Object(mt));
            gmat.insert("extensions".into(), Value::Object(ext));
        } else {
            let blend = mode == "BLEND";
            let mask = mode == "MASK";
            let mut tex_props = Map::new();
            if ti >= 0 {
                tex_props.insert("_MainTex".into(), json!(ti));
                // 以前没写 _ShadeTexture，暗部只剩一块纯色。
                tex_props.insert("_ShadeTexture".into(), json!(ti));
            }
            if si >= 0 {
                tex_props.insert("_SphereAdd".into(), json!(si));
            }
            let mut fp = Map::new();
            fp.insert("_Cutoff".into(), json!(0.5));
            fp.insert("_BumpScale".into(), json!(1.0));
            fp.insert("_ReceiveShadowRate".into(), json!(1.0));
            // 0.x：smoothstep(shift, shift + 1 − toony, N·L)，换算成同样的交界和宽度。
            fp.insert(
                "_ShadeShift".into(),
                json!(round_digits((-shift - (1.0 - toony)).clamp(-1.0, 1.0), 4)),
            );
            fp.insert(
                "_ShadeToony".into(),
                json!(round_digits((2.0 * toony - 1.0).max(0.0), 4)),
            );
            fp.insert("_LightColorAttenuation".into(), json!(0.0));
            fp.insert("_IndirectLightIntensity".into(), json!(0.1));
            fp.insert("_RimLightingMix".into(), json!(0.0));
            fp.insert("_RimFresnelPower".into(), json!(1.0));
            fp.insert("_RimLift".into(), json!(0.0));
            // 0.x 世界坐标模式的线宽单位是厘米。
            fp.insert(
                "_OutlineWidth".into(),
                json!(if edge { edge_mm * 0.1 } else { 0.0 }),
            );
            fp.insert("_OutlineScaledMaxDistance".into(), json!(1.0));
            fp.insert("_OutlineLightingMix".into(), json!(1.0));
            fp.insert("_UvAnimScrollX".into(), json!(0.0));
            fp.insert("_UvAnimScrollY".into(), json!(0.0));
            fp.insert("_UvAnimRotation".into(), json!(0.0));
            fp.insert("_MToonVersion".into(), json!(38.0));
            fp.insert("_DebugMode".into(), json!(0.0));
            fp.insert(
                "_BlendMode".into(),
                json!(if blend {
                    2.0
                } else if mask {
                    1.0
                } else {
                    0.0
                }),
            );
            fp.insert(
                "_OutlineWidthMode".into(),
                json!(if edge { 1.0 } else { 0.0 }),
            );
            fp.insert("_OutlineColorMode".into(), json!(0.0));
            // Unity CullMode：0 Off / 1 Front / 2 Back。单面剔除的是背面（2）。
            fp.insert("_CullMode".into(), json!(if double { 0.0 } else { 2.0 }));
            fp.insert("_OutlineCullMode".into(), json!(1.0));
            // 半透明：SrcAlpha / OneMinusSrcAlpha、不写深度。
            fp.insert("_SrcBlend".into(), json!(if blend { 5.0 } else { 1.0 }));
            fp.insert("_DstBlend".into(), json!(if blend { 10.0 } else { 0.0 }));
            fp.insert("_ZWrite".into(), json!(if blend { 0.0 } else { 1.0 }));
            fp.insert("_AlphaToMask".into(), json!(0.0));
            let mut vp = Map::new();
            vp.insert("_Color".into(), json!([diff[0], diff[1], diff[2], diff[3]]));
            vp.insert(
                "_ShadeColor".into(),
                json!([shade[0], shade[1], shade[2], 1.0]),
            );
            vp.insert("_EmissionColor".into(), json!([0.0, 0.0, 0.0, 1.0]));
            let mut oc: Vec<f64> = edge_color.iter().take(3).cloned().collect();
            oc.push(1.0);
            vp.insert("_OutlineColor".into(), json!(oc));
            vp.insert("_RimColor".into(), json!([0.0, 0.0, 0.0, 1.0]));
            let mut km = Map::new();
            km.insert("_NORMALMAP".into(), Value::Bool(false));
            km.insert("_ALPHATEST_ON".into(), Value::Bool(mask));
            km.insert("_ALPHABLEND_ON".into(), Value::Bool(blend));
            km.insert("_ALPHAPREMULTIPLY_ON".into(), Value::Bool(false));
            km.insert("MTOON_OUTLINE_WIDTH_WORLD".into(), Value::Bool(edge));
            km.insert("MTOON_OUTLINE_COLOR_FIXED".into(), Value::Bool(edge));
            let mut tm = Map::new();
            tm.insert(
                "RenderType".into(),
                json!(if blend {
                    "Transparent"
                } else if mask {
                    "TransparentCutout"
                } else {
                    "Opaque"
                }),
            );
            let mut props = Map::new();
            props.insert("name".into(), Value::String(name));
            props.insert("shader".into(), json!("VRM/MToon"));
            props.insert(
                "renderQueue".into(),
                json!(if blend {
                    3000 + rq
                } else if mask {
                    2450
                } else {
                    2000
                }),
            );
            props.insert("floatProperties".into(), Value::Object(fp));
            props.insert("vectorProperties".into(), Value::Object(vp));
            props.insert("textureProperties".into(), Value::Object(tex_props));
            props.insert("keywordMap".into(), Value::Object(km));
            props.insert("tagMap".into(), Value::Object(tm));
            self.props_0x.push(Value::Object(props));
        }
        self.materials.push(Value::Object(gmat));
        let gi = self.materials.len() as i32 - 1;
        if mode == "BLEND" {
            self.blend_mats.insert(mi_, gi);
        }
        gi
    }

    /// 所有材质建完后收尾：检测自带内外双层表面的双面 BLEND 材质并关闭双面，
    /// 避免内层盖住外层；释放预读缓存与 alpha 网格。
    pub fn finalize(&mut self) {
        let targets: Vec<usize> = self
            .blend_mats
            .iter()
            .filter(|(mi, gi)| {
                self.materials[**gi as usize]
                    .get("doubleSided")
                    .and_then(Value::as_bool)
                    == Some(true)
                    && !self.double_overridden.contains(mi)
            })
            .map(|(mi, _)| *mi)
            .collect();
        if !targets.is_empty() {
            let pool: BTreeSet<usize> = self.blend_mats.keys().copied().collect();
            let dw = double_walled_blend(self.model, &targets, Some(&pool), self.scale);
            self.double_walled = dw;
            let keys: Vec<usize> = self.double_walled.keys().copied().collect();
            for mi in keys {
                let gi = self.blend_mats[&mi] as usize;
                self.materials[gi]["doubleSided"] = Value::Bool(false);
                if !self.is1 && gi < self.props_0x.len() {
                    self.props_0x[gi]["floatProperties"]["_CullMode"] = json!(2.0);
                }
            }
        }
        self.pre.clear();
        self.toon_pre.clear();
        self.tex_grid.clear();
    }

    /// 输出材质相关的汇总日志（与 Python 版的中文文案逐字一致）。
    pub fn log_summary(&mut self, log: &mut Logger) {
        let modes: Vec<&str> = self
            .materials
            .iter()
            .map(|m| m.get("alphaMode").and_then(Value::as_str).unwrap_or(""))
            .collect();
        let n_opaque = modes.iter().filter(|&&m| m == "OPAQUE").count();
        let n_mask = modes.iter().filter(|&&m| m == "MASK").count();
        let n_blend = modes.iter().filter(|&&m| m == "BLEND").count();
        log.log(
            format!(
                "材质透明模式：不透明 {} · 裁剪（MASK）{} · 半透明（BLEND）{}",
                n_opaque, n_mask, n_blend
            ),
            None,
        );
        if self.alpha_by_uv != 0 {
            log.log(
                format!(
                    "材质：{} 个材质的贴图有透明部分，但模型只用到不透明的区域，按不透明处理",
                    self.alpha_by_uv
                ),
                None,
            );
        }
        let nmc = if self.is1 {
            self.materials
                .iter()
                .filter(|m| {
                    m.get("extensions")
                        .and_then(|e| e.get("VRMC_materials_mtoon"))
                        .and_then(|mt| mt.get("matcapTexture"))
                        .is_some()
                })
                .count()
        } else {
            self.props_0x
                .iter()
                .filter(|p| {
                    p.get("textureProperties")
                        .and_then(|t| t.get("_SphereAdd"))
                        .is_some()
                })
                .count()
        };
        if nmc != 0 {
            log.log(
                format!("材质：{} 个加算球面贴图转为 MToon 的 matcap", nmc),
                None,
            );
        }
        if let Some(opt) = self.tex_opt.as_ref() {
            let active = opt.active();
            let max_size = opt.max_size;
            let jpeg = opt.jpeg;
            if !active && (max_size > 0 || jpeg) {
                // formats 的 TextureOptimizer 用「是否启用选项」判断 active，没有 Pillow
                // 缺失这一状态；保留该分支以对齐 Python 文案。
                log.log(
                    "贴图：未安装 Pillow，缩小贴图和 JPEG 存储未生效",
                    Some("warn"),
                );
            } else if let Some(s) = opt.summary() {
                log.log(s, None);
            }
        }
        if self.sph_skipped != 0 {
            log.log(
                format!(
                    "材质：{} 个材质的乘算球面贴图（.sph）在 MToon 中没有对应项，已忽略",
                    self.sph_skipped
                ),
                Some("warn"),
            );
        }
        if !self.keep_one_sided.is_empty() {
            let names: Vec<String> = self
                .keep_one_sided
                .keys()
                .filter_map(|&i| self.model.materials.get(i))
                .map(|m| m.name.clone())
                .collect();
            log.log(
                format!(
                    "材质：{} 个材质是描边外壳或内侧面（{}），「所有材质双面」时仍保持单面，否则会盖住模型或重叠闪烁",
                    names.len(),
                    join_names(&names)
                ),
                None,
            );
        }
        if !self.double_walled.is_empty() {
            let names: Vec<String> = self
                .double_walled
                .keys()
                .filter_map(|&i| self.model.materials.get(i))
                .map(|m| m.name.clone())
                .collect();
            log.log(
                format!(
                    "材质：{} 个半透明材质自带内外双层表面（{}），已关闭双面渲染，避免内层盖住外层",
                    names.len(),
                    join_names(&names)
                ),
                None,
            );
        }
        if !self.dead_mats.is_empty() {
            let names: Vec<String> = self
                .dead_mats
                .iter()
                .filter_map(|&i| self.model.materials.get(i).map(|m| (i, m)))
                .map(|(i, m)| {
                    if m.name.is_empty() {
                        format!("mat{}", i)
                    } else {
                        m.name.clone()
                    }
                })
                .collect();
            log.log(
                format!(
                    "材质：跳过 {} 个不可见的隐藏材质（{}）（初始透明且无表情控制）",
                    names.len(),
                    join_names(&names)
                ),
                None,
            );
        }
        let base_names = |rels: &BTreeSet<String>| -> String {
            let mut names: Vec<String> = rels
                .iter()
                .map(|r| {
                    let s = r.replace('\\', "/");
                    s.rsplit('/').next().unwrap_or(&s).to_string()
                })
                .collect();
            names.sort();
            join_names(&names)
        };
        if !self.tex_moved.is_empty() {
            log.log(
                format!(
                    "贴图：{} 张不在模型记录的位置，已按文件名在模型文件夹里找到（{}）",
                    self.tex_moved.len(),
                    base_names(&self.tex_moved)
                ),
                None,
            );
        }
        if !self.tex_missing.is_empty() {
            log.log(
                format!(
                    "贴图：{} 张找不到（{}），用到它们的材质只有底色。贴图要和模型放在一起：请加入整个文件夹或压缩包",
                    self.tex_missing.len(),
                    base_names(&self.tex_missing)
                ),
                Some("warn"),
            );
        }
        if !self.tex_bad.is_empty() {
            log.log(
                format!(
                    "贴图：{} 张读取失败（{}），用到它们的材质只有底色",
                    self.tex_bad.len(),
                    base_names(&self.tex_bad)
                ),
                Some("warn"),
            );
        }
    }
}

fn join_names(names: &[String]) -> String {
    let mut s = names.iter().take(6).cloned().collect::<Vec<_>>().join("、");
    if names.len() > 6 {
        s.push('…');
    }
    s
}
