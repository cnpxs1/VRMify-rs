//! 把网格 + 骨骼 + 蒙皮写成 **ASCII FBX 7.4**（纯标准库）。
//!
//! 移植自 `formats/fbxout.py`。坐标系与工程里的 FBX 读取路径互为逆操作：
//! `fbx = (x, y, -z)_pmx`（即读取侧的 Z 取反，默认 `mirror_z = true`）；
//! PMX 左手系、FBX 右手系，所以三角形默认反转绕序。GlobalSettings 如实声明
//! UpAxis=Y / FrontAxis=Z / CoordAxis=X。
//!
//! 蒙皮约定：每个 Cluster 的 `TransformLink` 是绑定姿势下骨骼的世界矩阵 W，
//! `Transform` 是 W⁻¹；矩阵按行主序写 16 个数，平移落在最后一行。
//! 顶点表情写成 BlendShape / BlendShapeChannel / Shape，Shape 的 Vertices 是
//! 相对基础控制点的增量（只写真正动过的控制点）。骨骼 / UV / 材质表情不写。
//!
//! 与 Python 版的差异：
//! * 时间戳用 UTC（没有引入本地时区库），Python 用 localtime；
//! * 日志改用回调 [`FbxoutLog`]，`None` 时打印到标准输出；
//! * Python 材质 dict 里的 `_tex_file` 字段在这里改由
//!   [`ExportOptions::tex_files`] 传入（Material 强类型没有这个字段）。

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::model::{Bone, Material, Model, Morph, MorphOffset, Vertex};
use crate::pmxio;

/// FBX 写出的日志回调（与 `xpsio::XpsLogFn` 同样的 `(消息, 标签)` 形式）。
pub type FbxoutLog<'a> = dyn FnMut(&str, Option<&str>) + 'a;

/// FBX 写出错误。
#[derive(Debug, thiserror::Error)]
pub enum FbxOutError {
    /// 写文件失败。
    #[error("写 FBX 失败：{0}")]
    Io(#[from] std::io::Error),
    /// 读 PMX 失败。
    #[error(transparent)]
    Pmx(#[from] pmxio::PmxError),
}

/// `export_model` 的选项（对应 Python 的关键字参数）。
#[derive(Clone, Debug, PartialEq)]
pub struct ExportOptions {
    /// 是否取反 Z（默认 true，与工程 FBX 读取路径互逆）。
    pub mirror_z: bool,
    /// 是否反转三角形绕序（默认 true）。
    pub reverse_winding: bool,
    /// 贴图所在目录：用于按 `texNN` 文件名查找要引用的贴图。
    pub tex_dir: Option<PathBuf>,
    /// 文件头里的 Creator / 生成者。
    pub creator: String,
    /// 若给出且非空，覆盖 `model_name`。
    pub name: Option<String>,
    /// 网格节点名（默认 `"model"`）。
    pub model_name: String,
    /// 是否翻转 UV 的 V 轴（默认 true；FBX 原点在左下，PMX 在左上）。
    pub flip_v: bool,
    /// 可选的 `材质下标 → 贴图文件名`（对应 Python 的 `materials[i]["_tex_file"]`）。
    /// `export_pmx` 会按 PMX 的贴图表自动填入。
    pub tex_files: HashMap<usize, String>,
}

impl Default for ExportOptions {
    fn default() -> Self {
        ExportOptions {
            mirror_z: true,
            reverse_winding: true,
            tex_dir: None,
            creator: "ueformat2pmx".to_string(),
            name: None,
            model_name: "model".to_string(),
            flip_v: true,
            tex_files: HashMap::new(),
        }
    }
}

/// `export_model` 的统计结果（对应 Python 返回的 dict）。
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ExportStats {
    /// 写出的 UTF-8 字节数。
    pub bytes: usize,
    pub vertices: usize,
    pub tris: usize,
    pub bones: usize,
    pub materials: usize,
    pub clusters: usize,
    pub textures: usize,
    pub shapes: usize,
    pub morphs: usize,
}

/// 把浮点数写成 FBX 文本：整数直接写整数，否则用 C 的 `%.6g` 格式。
pub fn format_f32_value(v: f64) -> String {
    if v.is_finite() && v.fract() == 0.0 && v.abs() < 1e15 {
        return format!("{}", v as i64);
    }
    format_general(v, 6)
}

/// C 风格 `%.{sig}g` 格式化（6 位有效数字时与 Python `"%.6g"` 一致）。
pub fn format_general(x: f64, sig: usize) -> String {
    if x.is_nan() {
        return "nan".to_string();
    }
    if x.is_infinite() {
        return if x.is_sign_negative() {
            "-inf".to_string()
        } else {
            "inf".to_string()
        };
    }
    if x == 0.0 {
        return if x.is_sign_negative() {
            "-0".to_string()
        } else {
            "0".to_string()
        };
    }
    let sig = sig.max(1);
    let neg = x.is_sign_negative();
    let a = x.abs();
    // 先按 sig 位有效数字格式化成科学计数法，再按舍入后的指数决定固定 / 科学。
    let sci = format!("{:.*e}", sig - 1, a);
    let (mant, exp_s) = sci.split_once('e').unwrap_or((sci.as_str(), "0"));
    let exp: i32 = exp_s.parse().unwrap_or(0);
    let body = if exp < -4 || exp >= sig as i32 {
        let m = trim_fraction(mant);
        format!("{}e{:+03}", m, exp)
    } else {
        let decimals = (sig as i32 - 1 - exp).max(0) as usize;
        let fixed = format!("{:.*}", decimals, a);
        trim_fraction(&fixed)
    };
    if neg {
        format!("-{body}")
    } else {
        body
    }
}

fn trim_fraction(s: &str) -> String {
    if !s.contains('.') {
        return s.to_string();
    }
    let t = s.trim_end_matches('0');
    let t = t.strip_suffix('.').unwrap_or(t);
    t.to_string()
}

fn escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

/// 名字清洗（对应 `_san`）：非可打印 ASCII 换成下划线，空名用 unnamed，最多 120 字符。
fn san(s: &str) -> String {
    let mut out = String::new();
    for ch in s.chars() {
        let o = ch as u32;
        if o > 32 && o < 127 {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    let t = out.trim();
    let t = if t.is_empty() { "unnamed" } else { t };
    t.chars().take(120).collect()
}

fn name_with(prefix: &str, s: &str) -> String {
    format!("{}::{}", prefix, san(s))
}

/// 表情名清洗（对应 `_clip`）：去首尾空白与控制字符，最多 120 字符；保留非 ASCII。
fn clip(s: &str, n: usize) -> String {
    s.trim()
        .chars()
        .filter(|c| *c as u32 >= 32)
        .take(n)
        .collect()
}

struct Ids {
    n: i64,
    step: i64,
}

impl Ids {
    fn new() -> Self {
        Ids {
            n: 1_000_000,
            step: 100_000,
        }
    }
    fn block(&mut self) -> i64 {
        let base = self.n;
        self.n += self.step;
        base
    }
}

/// PMX 顶点 → [(骨骼下标, 权重)]（对应 `_weights_of`）。
pub fn weights_of(vertex: &Vertex) -> Vec<(i32, f64)> {
    let wt = vertex.wtype;
    let bs: &[i32] = &vertex.wbones;
    let ws: &[f32] = &vertex.wweights;
    let mut out: Vec<(i32, f64)> = Vec::new();
    if wt == 0 || bs.is_empty() {
        return vec![(bs.first().copied().unwrap_or(0), 1.0)];
    }
    if wt == 1 || wt == 3 {
        let w1 = ws.first().copied().unwrap_or(1.0) as f64;
        out.push((bs[0], w1));
        out.push((bs.get(1).copied().unwrap_or(bs[0]), 1.0 - w1));
    } else {
        for k in 0..bs.len().min(4) {
            let w = ws.get(k).copied().unwrap_or(0.0) as f64;
            if w > 1e-6 {
                out.push((bs[k], w));
            }
        }
    }
    out.retain(|(_, w)| *w > 1e-6);
    if out.is_empty() {
        vec![(0, 1.0)]
    } else {
        out
    }
}

fn arr_line(indent: &str, vals: impl IntoIterator<Item = String>) -> String {
    let mut s = String::from(indent);
    s.push_str("a: ");
    let mut first = true;
    for v in vals {
        if !first {
            s.push(',');
        }
        first = false;
        s.push_str(&v);
    }
    s
}

fn emit(log: &mut Option<&mut FbxoutLog<'_>>, msg: &str) {
    match log {
        Some(f) => f(msg, None),
        None => println!("{msg}"),
    }
}

fn utc_components() -> (i64, u32, u32, u32, u32, u32) {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs() as i64;
    let days = secs.div_euclid(86_400);
    let sod = secs.rem_euclid(86_400) as u32;
    let (y, m, d) = civil_from_days(days);
    let hour = sod / 3600;
    let minute = (sod % 3600) / 60;
    let second = sod % 60;
    (y, m, d, hour, minute, second)
}

/// 由 Unix 天数换算公历年月日（Howard Hinnant 算法）。
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    let y = y + if m <= 2 { 1 } else { 0 };
    (y, m as u32, d as u32)
}

fn default_material() -> Material {
    Material {
        name: "material_0".to_string(),
        name_en: String::new(),
        diffuse: [1.0, 1.0, 1.0, 1.0],
        specular: [0.0, 0.0, 0.0],
        shininess: 0.0,
        ambient: [0.0, 0.0, 0.0],
        flag: 0,
        edge_color: [0.0, 0.0, 0.0, 0.0],
        edge_size: 0.0,
        tex: -1,
        sph: -1,
        sph_mode: 0,
        toon_flag: 0,
        toon: -1,
        memo: String::new(),
        faces: 0,
    }
}

/// 写出 ASCII FBX（对应 Python `export_model`）。
///
/// 参数与 Python 版一一对应：`verts` / `faces` / `materials` / `bones` /
/// `morphs` 是 PMX 模型的各字段，`opts` 汇总其余关键字参数。
#[allow(clippy::too_many_arguments)]
pub fn export_model(
    path: &Path,
    verts: &[Vertex],
    faces: &[u32],
    materials: &[Material],
    bones: &[Bone],
    morphs: &[Morph],
    opts: &ExportOptions,
    mut log: Option<&mut FbxoutLog<'_>>,
) -> Result<ExportStats, FbxOutError> {
    let sx = 1.0f64;
    let sz = if opts.mirror_z { -1.0f64 } else { 1.0f64 };
    let mut model_name = opts.model_name.clone();
    if let Some(n) = &opts.name {
        if !n.is_empty() {
            model_name = n.clone();
        }
    }
    let model_name = san(&model_name);
    let xf = |p: [f64; 3]| -> [f64; 3] { [p[0] * sx, p[1], p[2] * sz] };

    let nv = verts.len();
    let ntris = faces.len() / 3;
    let mut out: Vec<String> = Vec::new();

    // ------------------------------------------------- 表情预处理（→ Shape）
    struct ShapeData {
        name: String,
        pairs: BTreeMap<usize, [f64; 3]>,
    }
    let mut morph_shapes: Vec<ShapeData> = Vec::new();
    for mo in morphs {
        if mo.kind != 1 {
            continue;
        }
        let mut pairs: BTreeMap<usize, [f64; 3]> = BTreeMap::new();
        for off in &mo.offsets {
            if let MorphOffset::Vertex { index, value } = off {
                let vi = *index as usize;
                if vi < nv {
                    pairs.insert(
                        vi,
                        [value[0] as f64, value[1] as f64, value[2] as f64],
                    );
                }
            }
        }
        if !pairs.is_empty() {
            morph_shapes.push(ShapeData {
                name: mo.name.clone(),
                pairs,
            });
        }
    }
    let n_shape = morph_shapes.len();
    let n_attr = bones.len() + 1;

    let mut per_bone: BTreeMap<i32, Vec<(usize, f64)>> = BTreeMap::new();
    for (vi, v) in verts.iter().enumerate() {
        for (b, wt) in weights_of(v) {
            if b >= 0 && (b as usize) < bones.len() {
                per_bone.entry(b).or_default().push((vi, wt));
            }
        }
    }
    let n_cluster = per_bone.len();
    let n_def = 1 + n_cluster + if n_shape > 0 { 1 + n_shape } else { 0 };

    let hdr_axis = if opts.mirror_z { "Z" } else { "-Z" };
    let mut msg = format!(
        "FBX：{} 顶点 · {} 三角面 · {} 骨骼 · {} 材质（ASCII 7.4，Y-up，前方 {}）{}",
        nv,
        ntris,
        bones.len(),
        materials.len(),
        hdr_axis,
        if n_shape > 0 {
            format!("· {} 个顶点表情写入 BlendShape", n_shape)
        } else {
            String::new()
        }
    );
    emit(&mut log, &msg);
    msg.clear();

    let mut ids = Ids::new();
    let gid = ids.block();
    let mid = ids.block();
    let bone_id0 = ids.block();
    let mat_id0 = ids.block();
    let tex_id0 = ids.block();
    let def_id0 = ids.block();
    let na_id0 = ids.block();
    let morph_id0 = ids.block();
    let bone_model: Vec<i64> = (0..bones.len().max(1))
        .map(|i| bone_id0 + i as i64)
        .collect();

    // ------------------------------------------------------------ 头 + 设置
    out.push("; FBX 7.4.0 project file".to_string());
    out.push(format!("; 由 {} 生成（纯 Rust，ASCII FBX）", opts.creator));
    out.push("; ----------------------------------------------------".to_string());
    out.push(String::new());
    let (year, month, day, hour, minute, second) = utc_components();
    out.push("FBXHeaderExtension:  {".to_string());
    out.push("\tFBXHeaderVersion: 1003".to_string());
    out.push("\tFBXVersion: 7400".to_string());
    out.push("\tCreationTimeStamp:  {".to_string());
    out.push("\t\tVersion: 1000".to_string());
    out.push(format!("\t\tYear: {}", year));
    out.push(format!("\t\tMonth: {}", month));
    out.push(format!("\t\tDay: {}", day));
    out.push(format!("\t\tHour: {}", hour));
    out.push(format!("\t\tMinute: {}", minute));
    out.push(format!("\t\tSecond: {}", second));
    out.push("\t\tMillisecond: 0".to_string());
    out.push("\t}".to_string());
    out.push(format!("\tCreator: \"{}\"", opts.creator));
    out.push("}".to_string());
    out.push(String::new());
    out.push("GlobalSettings:  {".to_string());
    out.push("\tVersion: 1000".to_string());
    out.push("\tProperties70:  {".to_string());
    out.push("\t\tP: \"UpAxis\", \"int\", \"Integer\", \"\",1".to_string());
    out.push("\t\tP: \"UpAxisSign\", \"int\", \"Integer\", \"\",1".to_string());
    out.push("\t\tP: \"FrontAxis\", \"int\", \"Integer\", \"\",2".to_string());
    out.push(format!(
        "\t\tP: \"FrontAxisSign\", \"int\", \"Integer\", \"\",{}",
        if opts.mirror_z { 1 } else { -1 }
    ));
    out.push("\t\tP: \"CoordAxis\", \"int\", \"Integer\", \"\",0".to_string());
    out.push("\t\tP: \"CoordAxisSign\", \"int\", \"Integer\", \"\",1".to_string());
    out.push("\t\tP: \"OriginalUpAxis\", \"int\", \"Integer\", \"\",1".to_string());
    out.push("\t\tP: \"OriginalUpAxisSign\", \"int\", \"Integer\", \"\",1".to_string());
    out.push("\t\tP: \"UnitScaleFactor\", \"double\", \"Number\", \"\",1".to_string());
    out.push("\t\tP: \"OriginalUnitScaleFactor\", \"double\", \"Number\", \"\",1".to_string());
    out.push("\t}".to_string());
    out.push("}".to_string());
    out.push(String::new());

    // ------------------------------------------------------------ Definitions
    let n_tex = materials.iter().filter(|m| m.tex >= 0).count();
    out.push("Definitions:  {".to_string());
    out.push("\tVersion: 100".to_string());
    out.push(format!(
        "\tCount: {}",
        6 + if n_tex > 0 { 2 } else { 0 }
    ));
    out.push("\tObjectType: \"GlobalSettings\" {".to_string());
    out.push("\t\tCount: 1".to_string());
    out.push("\t}".to_string());
    out.push("\tObjectType: \"Model\" {".to_string());
    out.push(format!("\t\tCount: {}", 1 + bones.len()));
    out.push("\t}".to_string());
    out.push("\tObjectType: \"Geometry\" {".to_string());
    out.push(format!("\t\tCount: {}", 1 + n_shape));
    out.push("\t}".to_string());
    out.push("\tObjectType: \"NodeAttribute\" {".to_string());
    out.push(format!("\t\tCount: {}", n_attr));
    out.push("\t}".to_string());
    if n_tex > 0 {
        out.push("\tObjectType: \"Video\" {".to_string());
        out.push(format!("\t\tCount: {}", n_tex));
        out.push("\t}".to_string());
        out.push("\tObjectType: \"Texture\" {".to_string());
        out.push(format!("\t\tCount: {}", n_tex));
        out.push("\t}".to_string());
    }
    out.push("\tObjectType: \"Material\" {".to_string());
    out.push(format!("\t\tCount: {}", materials.len().max(1)));
    out.push("\t}".to_string());
    out.push("\tObjectType: \"Deformer\" {".to_string());
    out.push(format!("\t\tCount: {}", n_def));
    out.push("\t}".to_string());
    out.push("}".to_string());
    out.push(String::new());

    // ---------------------------------------------------------------- Objects
    out.push("Objects:  {".to_string());
    out.push(format!(
        "\tGeometry: {}, \"{}\", \"Mesh\" {{",
        gid,
        name_with("Geometry", "mesh")
    ));
    out.push(format!("\t\tVertices: *{}  {{", nv * 3));
    out.push(arr_line(
        "\t\t\t",
        verts.iter().flat_map(|v| {
            let p = xf([v.pos[0] as f64, v.pos[1] as f64, v.pos[2] as f64]);
            [format_f32_value(p[0]), format_f32_value(p[1]), format_f32_value(p[2])]
        }),
    ));
    out.push("\t\t} ".to_string());

    let mut tris: Vec<(i64, i64, i64)> = Vec::with_capacity(ntris);
    for t in 0..ntris {
        let a = faces[t * 3] as i64;
        let b = faces[t * 3 + 1] as i64;
        let c = faces[t * 3 + 2] as i64;
        let (a, b, c) = if opts.reverse_winding { (c, b, a) } else { (a, b, c) };
        tris.push((a, b, c));
    }
    out.push(format!("\t\tPolygonVertexIndex: *{}  {{", ntris * 3));
    out.push(arr_line(
        "\t\t\t",
        tris.iter()
            .map(|&(a, b, c)| format!("{},{},{}", a, b, -(c + 1))),
    ));
    out.push("\t\t} ".to_string());
    out.push("\t\tGeometryVersion: 124".to_string());

    // 法线：ByPolygonVertex
    out.push("\t\tLayerElementNormal: 0 {".to_string());
    out.push("\t\t\tVersion: 101".to_string());
    out.push("\t\t\tName: \"\"".to_string());
    out.push("\t\t\tMappingInformationType: \"ByPolygonVertex\"".to_string());
    out.push("\t\t\tReferenceInformationType: \"Direct\"".to_string());
    out.push(format!("\t\t\tNormals: *{}  {{", ntris * 9));
    let mut buf: Vec<String> = Vec::new();
    for &(a, b, c) in &tris {
        for vi in [a, b, c] {
            let n = if (vi as usize) < nv {
                verts[vi as usize].normal
            } else {
                [0.0f32, 1.0, 0.0]
            };
            buf.push(format!(
                "{},{},{}",
                format_f32_value(n[0] as f64 * sx),
                format_f32_value(n[1] as f64),
                format_f32_value(n[2] as f64 * sz)
            ));
        }
    }
    out.push(arr_line("\t\t\t\t", buf));
    out.push("\t\t\t} ".to_string());
    out.push("\t\t}".to_string());

    // UV：ByPolygonVertex + IndexToDirect
    out.push("\t\tLayerElementUV: 0 {".to_string());
    out.push("\t\t\tVersion: 101".to_string());
    out.push("\t\t\tName: \"UVChannel_1\"".to_string());
    out.push("\t\t\tMappingInformationType: \"ByPolygonVertex\"".to_string());
    out.push("\t\t\tReferenceInformationType: \"IndexToDirect\"".to_string());
    out.push(format!("\t\t\tUV: *{}  {{", nv * 2));
    let mut buf: Vec<String> = Vec::new();
    for v in verts {
        let u = v.uv;
        let vv = if opts.flip_v {
            1.0 - u[1] as f64
        } else {
            u[1] as f64
        };
        buf.push(format!(
            "{},{}",
            format_f32_value(u[0] as f64),
            format_f32_value(vv)
        ));
    }
    out.push(arr_line("\t\t\t\t", buf));
    out.push("\t\t\t} ".to_string());
    out.push(format!("\t\t\tUVIndex: *{}  {{", ntris * 3));
    out.push(arr_line(
        "\t\t\t\t",
        tris.iter().map(|&(a, b, c)| format!("{},{},{}", a, b, c)),
    ));
    out.push("\t\t\t} ".to_string());
    out.push("\t\t}".to_string());

    // 逐面材质
    if !materials.is_empty() {
        out.push("\t\tLayerElementMaterial: 0 {".to_string());
        out.push("\t\t\tVersion: 101".to_string());
        out.push("\t\t\tName: \"\"".to_string());
        out.push("\t\t\tMappingInformationType: \"ByPolygon\"".to_string());
        out.push("\t\t\tReferenceInformationType: \"IndexToDirect\"".to_string());
        out.push(format!("\t\t\tMaterials: *{}  {{", ntris));
        let mut per_mat: Vec<usize> = Vec::new();
        for (mi, mt) in materials.iter().enumerate() {
            let cnt = (mt.faces.max(0) as usize) / 3;
            per_mat.extend(std::iter::repeat(mi).take(cnt));
        }
        if per_mat.len() < ntris {
            per_mat.resize(ntris, 0);
        }
        per_mat.truncate(ntris);
        out.push(arr_line(
            "\t\t\t\t",
            per_mat.iter().map(|x| x.to_string()),
        ));
        out.push("\t\t\t} ".to_string());
        out.push("\t\t}".to_string());
    }

    out.push("\t\tLayer: 0 {".to_string());
    out.push("\t\t\tVersion: 100".to_string());
    out.push("\t\t\tLayerElement:  {".to_string());
    out.push("\t\t\t\tType: \"LayerElementNormal\"".to_string());
    out.push("\t\t\t\tTypedIndex: 0".to_string());
    out.push("\t\t\t}".to_string());
    out.push("\t\t\tLayerElement:  {".to_string());
    out.push("\t\t\t\tType: \"LayerElementUV\"".to_string());
    out.push("\t\t\t\tTypedIndex: 0".to_string());
    out.push("\t\t\t}".to_string());
    if !materials.is_empty() {
        out.push("\t\t\tLayerElement:  {".to_string());
        out.push("\t\t\t\tType: \"LayerElementMaterial\"".to_string());
        out.push("\t\t\t\tTypedIndex: 0".to_string());
        out.push("\t\t\t}".to_string());
    }
    out.push("\t\t}".to_string());
    out.push("\t}".to_string());

    // 骨骼：Model(LimbNode)
    let bpos: Vec<[f64; 3]> = bones
        .iter()
        .map(|b| {
            xf([
                b.pos[0] as f64,
                b.pos[1] as f64,
                b.pos[2] as f64,
            ])
        })
        .collect();
    for (bi, b) in bones.iter().enumerate() {
        let p = b.parent;
        let d = if p >= 0 && (p as usize) < bones.len() {
            let pp = bpos[p as usize];
            [
                bpos[bi][0] - pp[0],
                bpos[bi][1] - pp[1],
                bpos[bi][2] - pp[2],
            ]
        } else {
            bpos[bi]
        };
        out.push(format!(
            "\tModel: {}, \"{}\", \"LimbNode\" {{",
            bone_model[bi],
            san(&b.name)
        ));
        out.push("\t\tVersion: 232".to_string());
        out.push("\t\tProperties70:  {".to_string());
        out.push("\t\t\tP: \"InheritType\", \"enum\", \"\", \"\",1".to_string());
        out.push("\t\t\tP: \"DefaultAttributeIndex\", \"int\", \"Integer\", \"\",0".to_string());
        out.push(format!(
            "\t\t\tP: \"Lcl Translation\", \"Lcl Translation\", \"\", \"A\",{},{},{}",
            format_f32_value(d[0]),
            format_f32_value(d[1]),
            format_f32_value(d[2])
        ));
        out.push("\t\t\tP: \"Lcl Rotation\", \"Lcl Rotation\", \"\", \"A\",0,0,0".to_string());
        out.push("\t\t\tP: \"Lcl Scaling\", \"Lcl Scaling\", \"\", \"A\",1,1,1".to_string());
        out.push("\t\t}".to_string());
        out.push("\t\tShading: T".to_string());
        out.push("\t\tCulling: \"CullingOff\"".to_string());
        out.push("\t}".to_string());
    }

    // 网格节点
    out.push(format!(
        "\tModel: {}, \"{}\", \"Mesh\" {{",
        mid,
        san(&model_name)
    ));
    out.push("\t\tVersion: 232".to_string());
    out.push("\t\tProperties70:  {".to_string());
    out.push("\t\t\tP: \"InheritType\", \"enum\", \"\", \"\",1".to_string());
    out.push("\t\t\tP: \"DefaultAttributeIndex\", \"int\", \"Integer\", \"\",0".to_string());
    out.push("\t\t}".to_string());
    out.push("\t\tShading: T".to_string());
    out.push("\t\tCulling: \"CullingOff\"".to_string());
    out.push("\t}".to_string());

    // 节点属性
    for bi in 0..bones.len() {
        out.push(format!(
            "\tNodeAttribute: {}, \"NodeAttribute::\", \"LimbNode\" {{",
            na_id0 + bi as i64
        ));
        out.push("\t\tTypeFlags: \"Skeleton\"".to_string());
        out.push("\t}".to_string());
    }
    out.push(format!(
        "\tNodeAttribute: {}, \"NodeAttribute::\", \"Mesh\" {{",
        na_id0 + bones.len() as i64
    ));
    out.push("\t\tTypeFlags: \"Mesh\"".to_string());
    out.push("\t\tGeometryVersion: 124".to_string());
    out.push("\t}".to_string());

    // 材质（+ 贴图 Video/Texture）
    let default_mat = default_material();
    let mut mat_ids: Vec<i64> = Vec::new();
    let mut tex_ids: Vec<(usize, i32)> = Vec::new();
    let mat_len = materials.len().max(1);
    for mi in 0..mat_len {
        let mt = materials.get(mi).unwrap_or(&default_mat);
        let myid = mat_id0 + mi as i64;
        mat_ids.push(myid);
        let diff = mt.diffuse;
        let alpha = diff[3] as f64;
        out.push(format!(
            "\tMaterial: {}, \"{}\", \"\" {{",
            myid,
            name_with("Material", &mt.name)
        ));
        out.push("\t\tVersion: 102".to_string());
        out.push("\t\tShadingModel: \"phong\"".to_string());
        out.push("\t\tMultiLayer: 0".to_string());
        out.push("\t\tProperties70:  {".to_string());
        out.push(format!(
            "\t\t\tP: \"DiffuseColor\", \"Color\", \"\", \"A\",{},{},{}",
            format_f32_value(diff[0] as f64),
            format_f32_value(diff[1] as f64),
            format_f32_value(diff[2] as f64)
        ));
        out.push("\t\t\tP: \"DiffuseFactor\", \"Number\", \"\", \"A\",1".to_string());
        out.push(format!(
            "\t\t\tP: \"TransparencyFactor\", \"Number\", \"\", \"A\",{}",
            format_f32_value(1.0 - alpha.max(0.0).min(1.0))
        ));
        out.push("\t\t\tP: \"SpecularColor\", \"Color\", \"\", \"A\",0,0,0".to_string());
        out.push("\t\t\tP: \"SpecularFactor\", \"Number\", \"\", \"A\",0".to_string());
        out.push("\t\t\tP: \"ShininessExponent\", \"Number\", \"\", \"A\",0".to_string());
        out.push("\t\t\tP: \"EmissiveColor\", \"Color\", \"\", \"A\",0,0,0".to_string());
        out.push("\t\t\tP: \"AmbientColor\", \"Color\", \"\", \"A\",0.5,0.5,0.5".to_string());
        out.push("\t\t}".to_string());
        out.push("\t}".to_string());
        if mt.tex >= 0 {
            tex_ids.push((mi, mt.tex));
        }
    }

    // 贴图（引用文本文件名，不内嵌二进制）
    let mut tex_files: HashMap<usize, String> = HashMap::new();
    if !tex_ids.is_empty() {
        if let Some(tex_dir) = &opts.tex_dir {
            let mut folder_idx: HashMap<String, String> = HashMap::new();
            let mut folder_names: Vec<String> = Vec::new();
            if let Ok(rd) = fs::read_dir(tex_dir) {
                for ent in rd.flatten() {
                    let fnm = ent.file_name().to_string_lossy().into_owned();
                    let low = fnm.to_lowercase();
                    if !folder_idx.contains_key(&low) {
                        folder_idx.insert(low, fnm.clone());
                        folder_names.push(fnm);
                    }
                }
            }
            for &(mi, ti) in &tex_ids {
                let vid = tex_id0 + mi as i64 * 2;
                let tid = vid + 1;
                let mut fname = opts
                    .tex_files
                    .get(&mi)
                    .filter(|s| !s.is_empty())
                    .cloned();
                if fname.is_none() {
                    let needle = format!("tex{:02}", ti);
                    fname = folder_names
                        .iter()
                        .find(|n| {
                            let low = n.to_lowercase();
                            low.ends_with(".png") && low.contains(&needle)
                        })
                        .cloned();
                }
                let Some(fname) = fname else { continue };
                let rel = format!("textures/{}", fname);
                tex_files.insert(mi, rel.clone());
                let rel_esc = escape(&rel);
                out.push(format!("\tVideo: {}, \"Video::tex{}\", \"Clip\" {{", vid, mi));
                out.push("\t\tType: \"Clip\"".to_string());
                out.push("\t\tProperties70:  {".to_string());
                out.push(format!(
                    "\t\t\tP: \"Path\", \"KString\", \"XRefUrl\", \"\", \"{}\"",
                    rel_esc
                ));
                out.push("\t\t}".to_string());
                out.push("\t\tUseMipMap: 0".to_string());
                out.push(format!("\t\tFilename: \"{}\"", rel_esc));
                out.push(format!("\t\tRelativeFilename: \"{}\"", rel_esc));
                out.push("\t}".to_string());
                out.push(format!("\tTexture: {}, \"Texture::tex{}\", \"\" {{", tid, mi));
                out.push("\t\tType: \"TextureVideoClip\"".to_string());
                out.push("\t\tVersion: 202".to_string());
                out.push(format!("\t\tTextureName: \"Texture::tex{}\"", mi));
                out.push(format!("\t\tMedia: \"Video::tex{}\"", mi));
                out.push(format!("\t\tFileName: \"{}\"", rel_esc));
                out.push(format!("\t\tRelativeFilename: \"{}\"", rel_esc));
                out.push("\t\tModelUVTranslation: 0,0".to_string());
                out.push("\t\tModelUVScaling: 1,1".to_string());
                out.push("\t\tTexture_Alpha_Source: \"None\"".to_string());
                out.push("\t\tCropping: 0,0,0,0".to_string());
                out.push("\t}".to_string());
            }
        }
    }

    // 蒙皮：Skin + 每个骨骼一个 Cluster
    let skin_id = def_id0;
    out.push(format!(
        "\tDeformer: {}, \"Deformer::Skin\", \"Skin\" {{",
        skin_id
    ));
    out.push("\t\tVersion: 101".to_string());
    out.push("\t\tLink_DeformAcuracy: 50".to_string());
    out.push("\t}".to_string());

    for (&bi, pairs) in &per_bone {
        let mut pairs_sorted = pairs.clone();
        pairs_sorted.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
        });
        let cx = bpos[bi as usize];
        out.push(format!(
            "\tDeformer: {}, \"SubDeformer::{}\", \"Cluster\" {{",
            skin_id + 1 + bi as i64,
            san(&bones[bi as usize].name)
        ));
        out.push("\t\tVersion: 100".to_string());
        out.push("\t\tUserData: \"\", \"\"".to_string());
        out.push(format!("\t\tIndexes: *{}  {{", pairs_sorted.len()));
        out.push(arr_line(
            "\t\t\t",
            pairs_sorted.iter().map(|(vi, _)| vi.to_string()),
        ));
        out.push("\t\t} ".to_string());
        out.push(format!("\t\tWeights: *{}  {{", pairs_sorted.len()));
        out.push(arr_line(
            "\t\t\t",
            pairs_sorted.iter().map(|(_, w)| format_f32_value(*w)),
        ));
        out.push("\t\t} ".to_string());
        out.push("\t\tTransform: *16  {".to_string());
        out.push(format!(
            "\t\t\ta: {}",
            [
                "1".to_string(),
                "0".to_string(),
                "0".to_string(),
                "0".to_string(),
                "0".to_string(),
                "1".to_string(),
                "0".to_string(),
                "0".to_string(),
                "0".to_string(),
                "0".to_string(),
                "1".to_string(),
                "0".to_string(),
                format_f32_value(-cx[0]),
                format_f32_value(-cx[1]),
                format_f32_value(-cx[2]),
                "1".to_string(),
            ]
            .join(",")
        ));
        out.push("\t\t} ".to_string());
        out.push("\t\tTransformLink: *16  {".to_string());
        out.push(format!(
            "\t\t\ta: {}",
            [
                "1".to_string(),
                "0".to_string(),
                "0".to_string(),
                "0".to_string(),
                "0".to_string(),
                "1".to_string(),
                "0".to_string(),
                "0".to_string(),
                "0".to_string(),
                "0".to_string(),
                "1".to_string(),
                "0".to_string(),
                format_f32_value(cx[0]),
                format_f32_value(cx[1]),
                format_f32_value(cx[2]),
                "1".to_string(),
            ]
            .join(",")
        ));
        out.push("\t\t} ".to_string());
        out.push("\t}".to_string());
    }

    // 表情：BlendShape → BlendShapeChannel → Shape（增量）
    let shape_ids: Vec<(i64, i64)> = (0..n_shape)
        .map(|k| {
            let cid = morph_id0 + 1 + k as i64 * 2;
            (cid, cid + 1)
        })
        .collect();
    if n_shape > 0 {
        out.push(format!(
            "\tDeformer: {}, \"BlendShape\", \"BlendShape\" {{",
            morph_id0
        ));
        out.push("\t\tVersion: 101".to_string());
        out.push("\t}".to_string());
    }
    for (k, sd) in morph_shapes.iter().enumerate() {
        let (cid, sid) = shape_ids[k];
        let clipped = clip(&sd.name, 120);
        let mut nm = escape(&clipped);
        if nm.is_empty() {
            nm = format!("morph_{}", k);
        }
        out.push(format!(
            "\tDeformer: {}, \"{}\", \"BlendShapeChannel\" {{",
            cid, nm
        ));
        out.push("\t\tVersion: 100".to_string());
        out.push("\t\tDeformPercent: 0".to_string());
        out.push("\t\tFullWeights: *1  {".to_string());
        out.push("\t\t\ta: 100".to_string());
        out.push("\t\t} ".to_string());
        out.push("\t}".to_string());
        out.push(format!("\tGeometry: {}, \"{}\", \"Shape\" {{", sid, nm));
        out.push("\t\tVersion: 100".to_string());
        out.push(format!("\t\tIndexes: *{}  {{", sd.pairs.len()));
        out.push(arr_line(
            "\t\t\t",
            sd.pairs.keys().map(|vi| vi.to_string()),
        ));
        out.push("\t\t} ".to_string());
        out.push(format!("\t\tVertices: *{}  {{", sd.pairs.len() * 3));
        let mut buf: Vec<String> = Vec::new();
        for p in sd.pairs.values() {
            let d = xf(*p);
            buf.push(format!(
                "{},{},{}",
                format_f32_value(d[0]),
                format_f32_value(d[1]),
                format_f32_value(d[2])
            ));
        }
        out.push(arr_line("\t\t\t", buf));
        out.push("\t\t} ".to_string());
        out.push("\t}".to_string());
    }
    out.push("}".to_string());
    out.push(String::new());

    // ------------------------------------------------------------ Connections
    out.push("Connections:  {".to_string());
    out.push(format!("\tC: \"OO\",{},0", mid));
    out.push(format!("\tC: \"OO\",{},{}", gid, mid));
    out.push(format!("\tC: \"OO\",{},{}", skin_id, gid));
    out.push(format!(
        "\tC: \"OO\",{},{}",
        na_id0 + bones.len() as i64,
        mid
    ));
    for bi in 0..bones.len() {
        out.push(format!(
            "\tC: \"OO\",{},{}",
            na_id0 + bi as i64,
            bone_model[bi]
        ));
    }
    if n_shape > 0 {
        out.push(format!("\tC: \"OO\",{},{}", morph_id0, gid));
        for &(cid, sid) in &shape_ids {
            out.push(format!("\tC: \"OO\",{},{}", cid, morph_id0));
            out.push(format!("\tC: \"OO\",{},{}", sid, cid));
        }
    }
    for bi in 0..bones.len() {
        let p = bones[bi].parent;
        if p >= 0 && (p as usize) < bones.len() {
            out.push(format!(
                "\tC: \"OO\",{},{}",
                bone_model[bi], bone_model[p as usize]
            ));
        } else {
            out.push(format!("\tC: \"OO\",{},0", bone_model[bi]));
        }
        if per_bone.contains_key(&(bi as i32)) {
            out.push(format!(
                "\tC: \"OO\",{},{}",
                skin_id + 1 + bi as i64,
                skin_id
            ));
            out.push(format!(
                "\tC: \"OO\",{},{}",
                bone_model[bi],
                skin_id + 1 + bi as i64
            ));
        }
    }
    for (mi, &myid) in mat_ids.iter().enumerate() {
        out.push(format!("\tC: \"OO\",{},{}", myid, mid));
        if tex_files.contains_key(&mi) {
            let tid = tex_id0 + mi as i64 * 2 + 1;
            out.push(format!("\tC: \"OP\",{},{}, \"DiffuseColor\"", tid, myid));
        }
    }
    out.push("}".to_string());
    out.push(String::new());
    out.push("Takes:  {".to_string());
    out.push("\tCurrent: \"\"".to_string());
    out.push("}".to_string());
    out.push(String::new());

    let data = out.join("\n");
    let mut tmp_os = path.as_os_str().to_os_string();
    tmp_os.push(".tmp");
    let tmp = PathBuf::from(tmp_os);
    fs::write(&tmp, data.as_bytes())?;
    fs::rename(&tmp, path)?;

    let st = ExportStats {
        bytes: data.len(),
        vertices: nv,
        tris: ntris,
        bones: bones.len(),
        materials: materials.len(),
        clusters: n_cluster,
        textures: tex_files.len(),
        shapes: n_shape,
        morphs: morphs.len(),
    };
    emit(
        &mut log,
        &format!(
            "FBX：{} 个 Cluster · {} 个表情 Shape · 引用贴图 {} 张 · {:.2} MB",
            n_cluster,
            n_shape,
            tex_files.len(),
            st.bytes as f64 / 1_048_576.0
        ),
    );
    Ok(st)
}

/// 从完整 [`Model`] 写出 ASCII FBX 的便捷入口。
pub fn export_model_from_model(
    path: &Path,
    model: &Model,
    opts: &ExportOptions,
    log: Option<&mut FbxoutLog<'_>>,
) -> Result<ExportStats, FbxOutError> {
    export_model(
        path,
        &model.vertices,
        &model.faces,
        &model.materials,
        &model.bones,
        &model.morphs,
        opts,
        log,
    )
}

/// 直接读 PMX 再写 FBX（对应 Python `export_pmx`）。
///
/// `mirror_z` 与 Python 的默认一致传 `true` 时 Z 取反（与工程 FBX 读取路径互逆）。
pub fn export_pmx(
    pmx_path: &Path,
    fbx_path: &Path,
    mirror_z: bool,
    log: Option<&mut FbxoutLog<'_>>,
) -> Result<ExportStats, FbxOutError> {
    let model = pmxio::read_pmx(pmx_path)?;
    let abs_pmx = std::path::absolute(pmx_path).unwrap_or_else(|_| pmx_path.to_path_buf());
    let tex_dir = abs_pmx
        .parent()
        .unwrap_or_else(|| Path::new(""))
        .join("textures");
    let mut tex_files: HashMap<usize, String> = HashMap::new();
    for (i, mt) in model.materials.iter().enumerate() {
        let ti = mt.tex;
        if ti >= 0 && (ti as usize) < model.textures.len() {
            let p = &model.textures[ti as usize];
            let base = p.rsplit(['/', '\\']).next().unwrap_or(p).to_string();
            tex_files.insert(i, base);
        }
    }
    let mut model_name = model.name.trim().to_string();
    if model_name.is_empty() {
        model_name = pmx_path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
    }
    let mut opts = ExportOptions::default();
    opts.mirror_z = mirror_z;
    opts.reverse_winding = true;
    opts.tex_dir = Some(tex_dir);
    opts.creator = "fbxout.py".to_string();
    opts.model_name = model_name;
    opts.tex_files = tex_files;
    opts.flip_v = true;
    opts.name = None;
    export_model_from_model(fbx_path, &model, &opts, log)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn general_format_matches_python_percent_g() {
        assert_eq!(format_general(0.000099999999, 6), "0.0001");
        assert_eq!(format_general(0.0001, 6), "0.0001");
        assert_eq!(format_general(123456.0, 6), "123456");
        assert_eq!(format_general(1234567.0, 6), "1.23457e+06");
        assert_eq!(format_general(1e-5, 6), "1e-05");
        assert_eq!(format_general(0.000123456789, 6), "0.000123457");
        assert_eq!(format_f32_value(1.0), "1");
        assert_eq!(format_f32_value(0.0), "0");
        assert_eq!(format_f32_value(-0.0), "0");
    }

    #[test]
    fn weights_of_handles_bdef_types() {
        let mut v = Vertex {
            pos: [0.0; 3],
            normal: [0.0; 3],
            uv: [0.0; 2],
            add_uv: vec![],
            wtype: 1,
            wbones: vec![3, 5],
            wweights: vec![0.25],
            sdef: None,
            edge: 0.0,
        };
        assert_eq!(weights_of(&v), vec![(3, 0.25), (5, 0.75)]);
        v.wtype = 2;
        v.wbones = vec![1, 2, 3, 4];
        v.wweights = vec![0.0, 0.5, 0.0, 0.5];
        assert_eq!(weights_of(&v), vec![(2, 0.5), (4, 0.5)]);
        v.wtype = 0;
        v.wbones.clear();
        assert_eq!(weights_of(&v), vec![(0, 1.0)]);
    }

    #[test]
    fn export_empty_model_roundtrips_via_reader() {
        let tmp = std::env::temp_dir().join(format!("vrmify_rs_fbxout_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let m = Model::new("TestModel");
        let fbx = tmp.join("t.fbx");
        let st = export_model_from_model(&fbx, &m, &ExportOptions::default(), None);
        // 默认会打印日志到 stdout；这里只关心能写出并可被读取。
        assert!(st.is_ok());
        let (ver, top) = crate::fbx_reader::load(&fbx).unwrap();
        assert_eq!(ver, 7400);
        let objs = top.iter().find(|n| n.name == "Objects").unwrap();
        assert!(objs.children.iter().any(|n| n.name == "Geometry"));
        assert!(objs.children.iter().any(|n| n.name == "Model"));
        let _ = fs::remove_dir_all(&tmp);
    }
}
