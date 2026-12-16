//! XPS / XNALara 模型读取器。
//!
//! 纯 Rust 实现，不需要 Blender / XPS 本体。移植自 `formats/xpsio.py`。
//! 字段布局以 GLLara 的公开文档 `Documentation/XNALara Model File Format.md`
//! 为准，并由本项目实测样本（轩辕剑柒 chu hong，XPS 11.8 导出）逐字段复核过。
//!
//! # 两种变体
//!
//! 1. **Generic Item 2**（XPS 自己的格式，现在最常遇到）：第一个 `uint32` 是魔数
//!    323232（`0x0004EEA0`），据此识别。头部之后是：
//!
//!    ```text
//!    uint32   magic = 323232
//!    uint16   majorVersion
//!    uint16   minorVersion
//!    string   toolAuthor
//!    uint32   countOfUnknownInts
//!    string   unknownString1 / unknownString2 / unknownString3
//!    uint32   unknownInts[countOfUnknownInts]
//!    uint32   numBones
//!    Bone     bones[numBones]
//!    uint32   numMeshes
//!    Mesh     meshes[numMeshes]
//!    ```
//!
//!    之后还有一段与转换无关的尾部数据，原样收在 [`Xps::tail`]。
//!
//! 2. **旧版 XNALara 二进制**（没有魔数，直接就是 `numBones`）：结构与上面相同，
//!    只是没有 header 那一段；顶点里**多一套切线**。
//!
//! 要判断是哪种，只看文件头 4 字节是不是 323232 即可（文档明确这么写）。
//!
//! # 骨骼
//!
//! ```text
//! string   name
//! uint16   parentIndex          // 65535(0xFFFF) = 没有父级
//! float    defaultPositionX     // **世界坐标**，不是相对父级的位移
//! float    defaultPositionY
//! float    defaultPositionZ
//! ```
//!
//! # 网格
//!
//! ```text
//! string   name
//! uint32   numUVLayers
//! uint32   numTextures
//! Texture  textures[numTextures]      // { string filename; uint32 uvLayer; }
//! uint32   numVertices
//! Vertex   vertices[numVertices]
//! uint32   numTriangles               // ⚠ 是**三角面数**，不是索引数
//! uint32   indices[numTriangles * 3]  // 索引数组长度是三角面数的 3 倍
//! ```
//!
//! # 顶点（随版本 / UV 层数 / 是否有骨骼而变）
//!
//! 通用项：`float vertex[3]`、`float normal[3]`、`uint8 color[4]`、
//! `float texCoord[2][numUVLayers]`。
//!
//! 只有旧版 XNALara（非 Generic Item 2）**且** `majorVersion < 2` 时才有：
//! `float tangent[4][numUVLayers]`（本读取器跳过，转换用不上）。
//!
//! 有骨骼时：
//!
//! * Generic Item 2 且 `majorVersion >= 3`：每顶点先有 `uint16 boneCountForVertex`
//!   （每顶点独立，通常 4，也可能更高），再读对应根数的 `uint16 boneIndex[]` 与
//!   `float boneWeight[]`；
//! * 其余情况：固定 4 根。
//!
//! # 轴向实测
//!
//! `head eyeball left` 在 +X、`head eyeball right` 在 -X → **+X = 左**；
//! `head nose tip` 与 `leg left toes` 的 Z 都**大于**各自的父级 → **+Z = 正面**；
//! `root ground` 在 y=0、头顶 y≈1.71（米）→ **+Y = 上**。也就是「左手 +X、正面 +Z、
//! 上 +Y」的**右手系**。MMD/PMX 是「左手 +X、正面 -Z、上 +Y」，所以只要**把 Z
//! 取反**即可对齐（详见 `convert/xps2pmx.py` 里 `xf()` 的说明）。

use std::path::Path;

/// Generic Item 2 的魔数：`0x0004EEA0 == 323232`。
pub const XPS_MAGIC: u32 = 323_232;

/// 每个顶点从文件里读入的最大权重根数（PMX 上限只有 4，读进来后由转换器再裁）。
pub const MAX_BONES_PER_VERTEX: usize = 64;

/// 读取 XPS 时的日志回调：`(消息, 可选标签)`，与 Python 的 `log(msg, tag=None)` 同义。
pub type XpsLogFn<'a> = dyn FnMut(&str, Option<&str>) + 'a;

/// XPS 读取错误。
#[derive(Debug, thiserror::Error)]
pub enum XpsError {
    /// 文件内容不合法 / 提前结束。
    #[error("{0}")]
    Format(String),
    /// 文件读取失败。
    #[error("读取失败：{0}")]
    Io(#[from] std::io::Error),
}

/// 一根 XPS 骨骼。`position` 是**世界坐标**（不是相对父级的位移）。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct XpsBone {
    pub name: String,
    /// 65535（`0xFFFF`）= 没有父级。
    pub parent_index: u16,
    /// 世界坐标 `(x, y, z)`。
    pub position: [f32; 3],
}

/// 一个 XPS 网格（转换后对应一个 PMX 材质段）。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct XpsMesh {
    pub name: String,
    pub uv_layers: u32,
    /// 贴图表：`(文件名, UV 层号)`。第 0 个是漫反射贴图。
    pub textures: Vec<(String, u32)>,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub colors: Vec<[u8; 4]>,
    /// 第 0 套 UV（MMD 只吃第 0 套）。
    pub uvs: Vec<(f32, f32)>,
    /// 每个顶点的骨骼下标列表。
    pub bone_indices: Vec<Vec<u16>>,
    /// 每个顶点的骨骼权重列表（与 `bone_indices` 一一对应）。
    pub bone_weights: Vec<Vec<f32>>,
    /// 每个顶点的权重根数。
    pub bone_counts: Vec<u32>,
    /// 三角面（索引数组长度是三角面数的 3 倍，这里已按 3 个一组切好）。
    pub triangles: Vec<[u32; 3]>,
}

impl XpsMesh {
    /// 顶点数。
    pub fn n_vertices(&self) -> usize {
        self.positions.len()
    }

    /// 三角面数。
    pub fn n_triangles(&self) -> usize {
        self.triangles.len()
    }

    /// 基础色贴图文件名：XPS 约定 `textures[0]` 就是 diffuse。
    ///
    /// 实测样本里 4 张一组时顺序是 `_d / _l / _n / _s`（漫反射 / 光照图 /
    /// 法线 / 高光），只有 1 张时就是 `_d`，所以取第 0 个总是对的。
    pub fn diffuse(&self) -> &str {
        self.textures.first().map(|(f, _)| f.as_str()).unwrap_or("")
    }
}

/// 一份解析后的 XPS / XNALara 数据。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Xps {
    pub magic: u32,
    pub version_major: u16,
    pub version_minor: u16,
    pub author: String,
    /// 头部里那三条字符串（作者名 / 机器名 / 路径）。
    pub paths: Vec<String>,
    /// `true` = XPS 的 Generic Item 2。
    pub is_generic2: bool,
    pub bones: Vec<XpsBone>,
    pub meshes: Vec<XpsMesh>,
    /// 网格之后的剩余字节（与转换无关）。
    pub tail: Vec<u8>,
}

impl Xps {
    /// 所有网格的顶点总数。
    pub fn n_vertices(&self) -> usize {
        self.meshes.iter().map(|m| m.positions.len()).sum()
    }

    /// 所有网格的三角面总数。
    pub fn n_triangles(&self) -> usize {
        self.meshes.iter().map(|m| m.triangles.len()).sum()
    }
}

// ------------------------------------------------------------------ 读取 ---

/// 把整份文件读进内存后按偏移取数（比逐字段 `read` 快得多）。
///
/// 出错语义与 Python `_R` 一致：越界抛错，字符串失败回退 latin-1。
struct Reader<'a> {
    d: &'a [u8],
    o: usize,
}

impl<'a> Reader<'a> {
    fn new(d: &'a [u8]) -> Self {
        Reader { d, o: 0 }
    }

    fn need(&self, k: usize) -> Result<(), XpsError> {
        let left = self.d.len().saturating_sub(self.o);
        if k > left {
            return Err(XpsError::Format(format!(
                "文件在偏移 {} 处提前结束（还需 {} 字节，仅剩 {}）",
                self.o, k, left
            )));
        }
        Ok(())
    }

    fn u8(&mut self) -> Result<u8, XpsError> {
        self.need(1)?;
        let v = self.d[self.o];
        self.o += 1;
        Ok(v)
    }

    fn u16(&mut self) -> Result<u16, XpsError> {
        self.need(2)?;
        let v = u16::from_le_bytes([self.d[self.o], self.d[self.o + 1]]);
        self.o += 2;
        Ok(v)
    }

    fn u32(&mut self) -> Result<u32, XpsError> {
        self.need(4)?;
        let v = u32::from_le_bytes([
            self.d[self.o],
            self.d[self.o + 1],
            self.d[self.o + 2],
            self.d[self.o + 3],
        ]);
        self.o += 4;
        Ok(v)
    }

    fn f32(&mut self) -> Result<f32, XpsError> {
        self.need(4)?;
        let v = f32::from_le_bytes([
            self.d[self.o],
            self.d[self.o + 1],
            self.d[self.o + 2],
            self.d[self.o + 3],
        ]);
        self.o += 4;
        Ok(v)
    }

    /// 读 `k` 个 f32。
    fn vecf(&mut self, k: usize) -> Result<Vec<f32>, XpsError> {
        self.need(4 * k)?;
        let mut out = Vec::with_capacity(k);
        for _ in 0..k {
            out.push(self.f32()?);
        }
        Ok(out)
    }

    fn vec3(&mut self) -> Result<[f32; 3], XpsError> {
        Ok([self.f32()?, self.f32()?, self.f32()?])
    }

    fn raw(&mut self, k: usize) -> Result<&'a [u8], XpsError> {
        self.need(k)?;
        let v = &self.d[self.o..self.o + k];
        self.o += k;
        Ok(v)
    }

    /// 跳过 `k` 字节（与 Python 直接加偏移一致，越界留给后续 `need` 兜底）。
    fn skip(&mut self, k: usize) {
        self.o = self.o.saturating_add(k);
    }

    /// XPS 的字符串：长度用「每字节 7 位、低位在前」的变长编码，再接原文。
    ///
    /// 文档原话：`Only the bottom seven bits of a byte are considered. If the
    /// top bit is set, the next byte is length too.` 实测 `'XNAaraL'` 是单字节
    /// 长度 7；152 字节的长路径是 `0x98 0x01` → `0x18 | (1<<7) = 152`，确认无误。
    /// 字符串不带结束符。
    fn string(&mut self) -> Result<String, XpsError> {
        let mut ln: u64 = 0;
        let mut shift: u32 = 0;
        loop {
            let b = self.u8()?;
            ln |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                break;
            }
            shift += 7;
            if shift > 28 {
                return Err(XpsError::Format(format!(
                    "字符串长度编码异常（偏移 {}）",
                    self.o.saturating_sub(1)
                )));
            }
        }
        if ln == 0 {
            return Ok(String::new());
        }
        let ln = usize::try_from(ln).unwrap_or(usize::MAX);
        let raw = self.raw(ln)?;
        match std::str::from_utf8(raw) {
            Ok(s) => Ok(s.to_string()),
            Err(_) => Ok(raw.iter().map(|&b| b as char).collect()),
        }
    }
}

fn read_bones(r: &mut Reader<'_>) -> Result<Vec<XpsBone>, XpsError> {
    let n = r.u32()?;
    if n > 100_000 {
        return Err(XpsError::Format(format!(
            "骨骼数异常（{}），文件可能不是 XPS 或已损坏",
            n
        )));
    }
    let mut bones = Vec::new();
    for _ in 0..n {
        let name = r.string()?;
        let parent = r.u16()?;
        let pos = r.vec3()?;
        bones.push(XpsBone {
            name,
            parent_index: parent,
            position: pos,
        });
    }
    Ok(bones)
}

/// 读一个顶点后的原始值。
struct RawVertex {
    pos: [f32; 3],
    nrm: [f32; 3],
    col: [u8; 4],
    uv0: (f32, f32),
    idxs: Vec<u16>,
    wts: Vec<f32>,
}

fn read_vertex(
    r: &mut Reader<'_>,
    nuv: usize,
    has_bones: bool,
    has_tangent: bool,
    variable_bone_count: bool,
) -> Result<RawVertex, XpsError> {
    let pos = r.vec3()?;
    let nrm = r.vec3()?;
    let c = r.raw(4)?;
    let col = [c[0], c[1], c[2], c[3]];
    let uvs = if nuv > 0 {
        r.vecf(2 * nuv)?
    } else {
        Vec::new()
    };
    if has_tangent {
        // 旧版才有切线，MMD 用不上，跳过。
        r.skip(16 * nuv);
    }
    let mut idxs: Vec<u16> = Vec::new();
    let mut wts: Vec<f32> = Vec::new();
    if has_bones {
        let bc = if variable_bone_count {
            let bc = r.u16()?;
            if bc as usize > MAX_BONES_PER_VERTEX {
                return Err(XpsError::Format(format!("顶点权重根数异常（{}）", bc)));
            }
            bc as usize
        } else {
            4
        };
        if bc > 0 {
            r.need(2 * bc + 4 * bc)?;
            idxs.reserve(bc);
            wts.reserve(bc);
            for _ in 0..bc {
                idxs.push(r.u16()?);
            }
            for _ in 0..bc {
                wts.push(r.f32()?);
            }
        }
    }
    let uv0 = if nuv > 0 {
        (uvs[0], uvs[1])
    } else {
        (0.0, 0.0)
    };
    Ok(RawVertex {
        pos,
        nrm,
        col,
        uv0,
        idxs,
        wts,
    })
}

fn read_meshes(
    r: &mut Reader<'_>,
    has_bones: bool,
    has_tangent: bool,
    variable_bone_count: bool,
    mut log: Option<&mut XpsLogFn<'_>>,
) -> Result<Vec<XpsMesh>, XpsError> {
    let n_mesh = r.u32()?;
    if n_mesh > 100_000 {
        return Err(XpsError::Format(format!("网格数异常（{}）", n_mesh)));
    }
    let mut meshes = Vec::new();
    for mi in 0..n_mesh as usize {
        let name = r.string()?;
        let nuv = r.u32()?;
        let ntex = r.u32()?;
        if nuv > 8 || ntex > 64 {
            return Err(XpsError::Format(format!(
                "网格 {} 的 UV 层数/贴图数异常（{} / {}）",
                mi, nuv, ntex
            )));
        }
        let mut mesh = XpsMesh {
            name,
            uv_layers: nuv,
            ..Default::default()
        };
        for _ in 0..ntex {
            let fnm = r.string()?;
            let ul = r.u32()?;
            mesh.textures.push((fnm, ul));
        }
        let nv = r.u32()?;
        if nv > 40_000_000 {
            return Err(XpsError::Format(format!(
                "网格 {} 的顶点数异常（{}）",
                mi, nv
            )));
        }
        // 不按 nv 一次性预分配：损坏文件可以声明一个巨大数目，逐个 push 更安全。
        for _ in 0..nv {
            let v = read_vertex(r, nuv as usize, has_bones, has_tangent, variable_bone_count)?;
            mesh.positions.push(v.pos);
            mesh.normals.push(v.nrm);
            mesh.colors.push(v.col);
            mesh.uvs.push(v.uv0);
            mesh.bone_counts.push(v.idxs.len() as u32);
            mesh.bone_indices.push(v.idxs);
            mesh.bone_weights.push(v.wts);
        }
        let ntri = r.u32()?;
        if ntri > 40_000_000 {
            return Err(XpsError::Format(format!(
                "网格 {} 的三角面数异常（{}）",
                mi, ntri
            )));
        }
        r.need(12 * ntri as usize)?;
        let mut flat: Vec<u32> = Vec::with_capacity(3 * ntri as usize);
        for _ in 0..3 * ntri {
            flat.push(r.u32()?);
        }
        if nv > 0 {
            let mut bad = 0usize;
            let mut tris: Vec<[u32; 3]> = Vec::with_capacity(ntri as usize);
            for k in (0..flat.len()).step_by(3) {
                let (a, b, c) = (flat[k], flat[k + 1], flat[k + 2]);
                if a >= nv || b >= nv || c >= nv {
                    bad += 1;
                    continue;
                }
                tris.push([a, b, c]);
            }
            mesh.triangles = tris;
            if bad > 0 {
                if let Some(cb) = log.as_deref_mut() {
                    cb(
                        &format!("网格 {} 有 {} 个三角面索引越界，已跳过", mi, bad),
                        Some("warn"),
                    );
                }
            }
        }
        meshes.push(mesh);
    }
    Ok(meshes)
}

/// 读取 .xps（XPS Generic Item 2 或旧版 XNALara 二进制）→ [`Xps`]。
pub fn read_xps(path: impl AsRef<Path>) -> Result<Xps, XpsError> {
    read_xps_with_log(path, None)
}

/// 带日志回调地读取 .xps 文件。
///
/// 回调签名与 Python 的 `log(msg, tag=None)` 一致；不需要日志时用 [`read_xps`]。
pub fn read_xps_with_log(
    path: impl AsRef<Path>,
    log: Option<&mut XpsLogFn<'_>>,
) -> Result<Xps, XpsError> {
    let data = std::fs::read(path)?;
    read_xps_bytes_with_log(&data, log)
}

/// 从内存字节读取 .xps。
pub fn read_xps_bytes(data: &[u8]) -> Result<Xps, XpsError> {
    read_xps_bytes_with_log(data, None)
}

/// 带日志回调地从内存字节读取 .xps。
pub fn read_xps_bytes_with_log(
    data: &[u8],
    mut log: Option<&mut XpsLogFn<'_>>,
) -> Result<Xps, XpsError> {
    if data.len() < 8 {
        return Err(XpsError::Format("文件太小，不是 XPS 模型".to_string()));
    }
    let mut r = Reader::new(data);
    let mut m = Xps {
        magic: r.u32()?,
        ..Default::default()
    };
    m.is_generic2 = m.magic == XPS_MAGIC;

    if m.is_generic2 {
        m.version_major = r.u16()?;
        m.version_minor = r.u16()?;
        m.author = r.string()?;
        let n_unk = r.u32()?;
        if n_unk > 1_000_000 {
            return Err(XpsError::Format(format!(
                "XPS 头部异常（countOfUnknownInts={}）",
                n_unk
            )));
        }
        m.paths = vec![r.string()?, r.string()?, r.string()?];
        // 一段与模型无关的整数设置，直接跳过。
        r.skip(4 * n_unk as usize);
    } else {
        // 旧版 XNALara：没有 header，第一个 uint32 就是骨骼数。
        // 把已经读掉的 4 字节退回去，后面按同一套结构读。
        r.o = 0;
        m.version_major = 1;
        if let Some(cb) = log.as_deref_mut() {
            cb(
                "XPS 格式：旧版 XNALara 二进制格式（无 Generic Item 2 头）",
                Some("info"),
            );
        }
    }

    // 切线：只有旧版 XNALara 且 majorVersion < 2 才有。
    let has_tangent = !m.is_generic2 && m.version_major < 2;
    // 变长权重根数：Generic Item 2 且 majorVersion >= 3。
    let variable_bone_count = m.is_generic2 && m.version_major >= 3;
    let has_bones = true;

    if let Some(cb) = log.as_deref_mut() {
        if m.is_generic2 {
            cb(
                &format!(
                    "XPS 格式：Generic Item 2 · 版本 {}.{} · 作者 {}",
                    m.version_major,
                    m.version_minor,
                    if m.author.is_empty() { "?" } else { &m.author }
                ),
                Some("info"),
            );
        }
        if has_tangent {
            cb("XPS 格式：旧版格式含切线数据（转换时忽略）", Some("info"));
        }
    }

    m.bones = read_bones(&mut r)?;
    if m.bones.is_empty() {
        return Err(XpsError::Format("文件中没有骨骼数据".to_string()));
    }
    m.meshes = read_meshes(&mut r, has_bones, has_tangent, variable_bone_count, log)?;
    m.tail = if r.o < data.len() {
        data[r.o..].to_vec()
    } else {
        Vec::new()
    };
    if m.meshes.is_empty() {
        return Err(XpsError::Format("文件中没有网格数据".to_string()));
    }
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 写出 XPS 变长字符串（低 7 位在前，高位置 1 表示还有下一字节）。
    fn xps_str(s: &str) -> Vec<u8> {
        let raw = s.as_bytes();
        let mut n = raw.len();
        let mut out = Vec::new();
        loop {
            let b = (n & 0x7f) as u8;
            n >>= 7;
            if n != 0 {
                out.push(b | 0x80);
            } else {
                out.push(b);
                break;
            }
        }
        out.extend_from_slice(raw);
        out
    }

    fn push_u32(out: &mut Vec<u8>, v: u32) {
        out.extend_from_slice(&v.to_le_bytes());
    }

    fn push_u16(out: &mut Vec<u8>, v: u16) {
        out.extend_from_slice(&v.to_le_bytes());
    }

    fn push_f32(out: &mut Vec<u8>, v: f32) {
        out.extend_from_slice(&v.to_le_bytes());
    }

    /// 合成最小 XPS：2 根骨骼（第 2 根是 `unused`）、1 个网格、1 个三角形、1 张 1 层 UV 贴图。
    ///
    /// `legacy=true` 时写成旧版（无头、带切线、固定 4 根权重）。
    fn synth_xps(legacy: bool, with_texture: bool, tail: &[u8]) -> Vec<u8> {
        let mut buf = Vec::new();
        if !legacy {
            push_u32(&mut buf, XPS_MAGIC);
            push_u16(&mut buf, 3);
            push_u16(&mut buf, 15);
            buf.extend(xps_str("XNAaraL"));
            push_u32(&mut buf, 1);
            buf.extend(xps_str("tester"));
            buf.extend(xps_str("host"));
            buf.extend(xps_str("synth.xps"));
            push_u32(&mut buf, 0xDEAD_BEEF);
        }
        // 骨骼：根，以及一根 unused 占位骨
        push_u32(&mut buf, 2);
        buf.extend(xps_str("root ground"));
        push_u16(&mut buf, 0xFFFF);
        for v in [0.0f32, 0.0, 0.0] {
            push_f32(&mut buf, v);
        }
        buf.extend(xps_str("unused helper"));
        push_u16(&mut buf, 0);
        for v in [0.5f32, 0.0, 0.25] {
            push_f32(&mut buf, v);
        }

        push_u32(&mut buf, 2); // 两个网格（主网格 + 末尾的小网格）
        buf.extend(xps_str("24_Material25_0.25_0_0"));
        push_u32(&mut buf, 1); // UV 层数
        push_u32(&mut buf, if with_texture { 1 } else { 0 });
        if with_texture {
            buf.extend(xps_str("tex\\body_d.png"));
            push_u32(&mut buf, 0);
        }
        push_u32(&mut buf, 3); // 顶点数
        let verts = [
            ([0.0f32, 0.0, 0.0], [0.0f32, 0.0, 1.0], [0.0f32, 0.0]),
            ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0]),
            ([0.0, 2.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0]),
        ];
        for (i, (p, n, uv)) in verts.iter().enumerate() {
            for v in p {
                push_f32(&mut buf, *v);
            }
            for v in n {
                push_f32(&mut buf, *v);
            }
            buf.extend_from_slice(&[10, 20, 30, 40]);
            for v in uv {
                push_f32(&mut buf, *v);
            }
            if legacy {
                // 切线：4 个 float / 每层 UV
                for v in [1.0f32, 0.0, 0.0, 1.0] {
                    push_f32(&mut buf, v);
                }
            }
            if !legacy {
                push_u16(&mut buf, 4); // 变长权重根数
            }
            for k in 0..4u16 {
                push_u16(&mut buf, if k == 0 { (i % 2) as u16 } else { 0 });
            }
            for k in 0..4u16 {
                push_f32(&mut buf, if k == 0 { 1.0 } else { 0.0 });
            }
        }
        push_u32(&mut buf, 1); // 三角面数
        for i in [0u32, 1, 2] {
            push_u32(&mut buf, i);
        }
        // 第二个小网格：包含一个越界三角面（应被丢弃）
        buf.extend(xps_str("extra"));
        push_u32(&mut buf, 0); // 0 层 UV → uv 恒为 (0,0)
        push_u32(&mut buf, 0);
        push_u32(&mut buf, 2); // 顶点数
        for p in [[0.0f32, 2.0, 0.0], [0.0, 3.0, 0.0]] {
            for v in p {
                push_f32(&mut buf, v);
            }
            for v in [0.0f32, 1.0, 0.0] {
                push_f32(&mut buf, v);
            }
            buf.extend_from_slice(&[1, 2, 3, 4]);
            // 第二个网格 nuv = 0：旧版读取器按 16 * nuv 跳过切线，这里没有切线数据。
            if !legacy {
                push_u16(&mut buf, 0); // 权重根数 0
            } else {
                for _ in 0..4 {
                    push_u16(&mut buf, 0);
                }
                for _ in 0..4 {
                    push_f32(&mut buf, 0.0);
                }
            }
        }
        push_u32(&mut buf, 2); // 两个三角面：一个合法，一个越界
        for i in [0u32, 1, 0, 0, 5, 1] {
            push_u32(&mut buf, i);
        }
        buf.extend_from_slice(tail);
        buf
    }

    #[test]
    fn generic2_parse_with_tail() {
        let data = synth_xps(false, true, b"TAIL123");
        let m = read_xps_bytes(&data).unwrap();
        assert!(m.is_generic2);
        assert_eq!(m.magic, XPS_MAGIC);
        assert_eq!((m.version_major, m.version_minor), (3, 15));
        assert_eq!(m.author, "XNAaraL");
        assert_eq!(m.paths, vec!["tester", "host", "synth.xps"]);
        assert_eq!(m.bones.len(), 2);
        assert_eq!(m.bones[0].name, "root ground");
        assert_eq!(m.bones[0].parent_index, 0xFFFF);
        assert_eq!(m.bones[0].position, [0.0, 0.0, 0.0]);
        assert_eq!(m.bones[1].name, "unused helper");
        assert_eq!(m.bones[1].parent_index, 0);
        assert_eq!(m.bones[1].position, [0.5, 0.0, 0.25]);
        assert_eq!(m.meshes.len(), 2);

        let mesh = &m.meshes[0];
        assert_eq!(mesh.name, "24_Material25_0.25_0_0");
        assert_eq!(mesh.uv_layers, 1);
        assert_eq!(mesh.textures.len(), 1);
        assert_eq!(mesh.textures[0].0, "tex\\body_d.png");
        assert_eq!(mesh.textures[0].1, 0);
        assert_eq!(mesh.diffuse(), "tex\\body_d.png");
        assert_eq!(mesh.n_vertices(), 3);
        assert_eq!(mesh.n_triangles(), 1);
        assert_eq!(mesh.positions[1], [1.0, 0.0, 0.0]);
        assert_eq!(mesh.normals[0], [0.0, 0.0, 1.0]);
        assert_eq!(mesh.colors[2], [10, 20, 30, 40]);
        assert_eq!(mesh.uvs[1], (1.0, 0.0));
        assert_eq!(mesh.bone_indices[0], vec![0, 0, 0, 0]);
        assert_eq!(mesh.bone_weights[0], vec![1.0, 0.0, 0.0, 0.0]);
        assert_eq!(mesh.bone_counts, vec![4, 4, 4]);
        assert_eq!(mesh.triangles, vec![[0, 1, 2]]);

        // 第二个网格：nuv=0 时 uv 全部是 (0,0)；越界三角面被跳过
        let extra = &m.meshes[1];
        assert_eq!(extra.uv_layers, 0);
        assert_eq!(extra.uvs, vec![(0.0, 0.0), (0.0, 0.0)]);
        assert!(extra.textures.is_empty());
        assert_eq!(extra.diffuse(), "");
        assert_eq!(
            extra.bone_indices,
            vec![Vec::<u16>::new(), Vec::<u16>::new()]
        );
        assert_eq!(extra.bone_weights.len(), 2);
        assert_eq!(extra.bone_counts, vec![0, 0]);
        assert_eq!(extra.triangles, vec![[0, 1, 0]]);

        assert_eq!(m.n_vertices(), 5);
        assert_eq!(m.n_triangles(), 2);
        assert_eq!(m.tail, b"TAIL123");
    }

    #[test]
    fn legacy_parse_with_tangents() {
        let data = synth_xps(true, false, b"");
        let m = read_xps_bytes(&data).unwrap();
        assert!(!m.is_generic2);
        assert_eq!(m.magic, 2); // 旧版第一个 uint32 就是骨骼数
        assert_eq!(m.version_major, 1);
        assert!(m.author.is_empty());
        assert_eq!(m.bones.len(), 2);
        assert_eq!(m.meshes.len(), 2);
        assert_eq!(m.meshes[0].positions.len(), 3);
        assert_eq!(m.meshes[0].bone_indices[0], vec![0, 0, 0, 0]);
        assert_eq!(m.meshes[0].triangles, vec![[0, 1, 2]]);
        assert_eq!(m.meshes[1].triangles, vec![[0, 1, 0]]);
        assert!(m.tail.is_empty());
    }

    #[test]
    fn corrupt_inputs_are_errors() {
        assert!(matches!(read_xps_bytes(b"123"), Err(XpsError::Format(_))));
        // magic 正确但文件在这里结束
        let mut d = Vec::new();
        push_u32(&mut d, XPS_MAGIC);
        push_u16(&mut d, 3);
        push_u16(&mut d, 15);
        d.extend(xps_str("XNAaraL"));
        push_u32(&mut d, 0);
        d.extend(xps_str("a"));
        d.extend(xps_str("b"));
        d.extend(xps_str("c"));
        assert!(matches!(read_xps_bytes(&d), Err(XpsError::Format(_))));

        // 没有骨骼
        let mut d = Vec::new();
        push_u32(&mut d, XPS_MAGIC);
        push_u16(&mut d, 3);
        push_u16(&mut d, 15);
        d.extend(xps_str("XNAaraL"));
        push_u32(&mut d, 0);
        d.extend(xps_str("a"));
        d.extend(xps_str("b"));
        d.extend(xps_str("c"));
        push_u32(&mut d, 0);
        let err = read_xps_bytes(&d).unwrap_err();
        assert!(err.to_string().contains("没有骨骼"));

        // 有骨骼但没有网格
        let mut d = Vec::new();
        push_u32(&mut d, XPS_MAGIC);
        push_u16(&mut d, 3);
        push_u16(&mut d, 15);
        d.extend(xps_str("XNAaraL"));
        push_u32(&mut d, 0);
        d.extend(xps_str("a"));
        d.extend(xps_str("b"));
        d.extend(xps_str("c"));
        push_u32(&mut d, 1);
        d.extend(xps_str("root"));
        push_u16(&mut d, 0xFFFF);
        for _ in 0..3 {
            push_f32(&mut d, 0.0);
        }
        push_u32(&mut d, 0);
        let err = read_xps_bytes(&d).unwrap_err();
        assert!(err.to_string().contains("没有网格"));
    }

    #[test]
    fn string_varint_multi_byte_and_latin1_fallback() {
        // 152 字节长字符串：0x98 0x01 + 152 字节内容
        let long = "a".repeat(152);
        let mut encoded = xps_str(&long);
        assert_eq!(&encoded[..2], &[0x98, 0x01]);
        encoded.extend(xps_str("ok"));
        let mut r = Reader::new(&encoded);
        assert_eq!(r.string().unwrap(), long);
        assert_eq!(r.string().unwrap(), "ok");
        assert!(r.string().is_err()); // 越界也是错误（Python 的 _R.u8 同样会 IndexError）
                                      // 无效 UTF-8：整条按 latin-1 解码
        let mut bad = xps_str("xx");
        bad.clear();
        bad.push(2);
        bad.extend_from_slice(&[0xE9, 0xFF]);
        let mut r = Reader::new(&bad);
        assert_eq!(r.string().unwrap(), "\u{e9}\u{ff}");
    }

    #[test]
    fn log_callback_receives_format_info_and_bad_triangle_warning() {
        let data = synth_xps(false, false, b"");
        let mut logs: Vec<(String, Option<String>)> = Vec::new();
        let mut cb = |msg: &str, tag: Option<&str>| {
            logs.push((msg.to_string(), tag.map(|t| t.to_string())));
        };
        let m = read_xps_bytes_with_log(&data, Some(&mut cb)).unwrap();
        drop(cb);
        assert_eq!(m.meshes.len(), 2);
        assert!(logs
            .iter()
            .any(|(m, t)| m.contains("Generic Item 2") && t.as_deref() == Some("info")));
        assert!(logs
            .iter()
            .any(|(m, t)| m.contains("1 个三角面索引越界") && t.as_deref() == Some("warn")));
    }
}
