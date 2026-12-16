//! UEFormat（`.uemodel`）读取库 —— 移植自 `formats/uemodelio.py`。
//!
//! `.uemodel` 是 **UEFormat**：FortnitePorting / FModel / CUE4Parse 用来在
//! 「UE 资源」和「Blender / UE 插件」之间交换模型的公开中间格式
//! （规范见 <https://github.com/h4lfheart/UEFormat>，docs/generic.md + docs/uemodel.md）。
//! 这个格式经历过一次结构性改版（`V_ATTR_RESTRUCTURE = 10`），所以实际存在两套
//! 字节布局：
//!
//! * `v <= 9`（legacy）
//!   头部是 `"UEFORMAT" + FString Identifier + u8 FileVersion + FString ObjectName
//!   + bool bIsCompressed`；
//!   主体从当前位置一口气读到 EOF，每个分块是
//!   `FString Name + i32 ArraySize + i32 ByteSize + ByteSize 字节负载`。
//!   `ArraySize` 是负载内数组的元素个数，写在分块头部；负载里不再重复数组长度。
//!
//! * `v >= 10`（AttributeFormatRestructure）
//!   头部在 ObjectName 之后多一个 `FString ObjectPath`；
//!   主体是 `FDataAttributeSet = i32 Count + Count × (FString Name + i32 ByteSize + 负载)`，
//!   数组长度写在负载内部的 TArray 前缀里（`i32 Count + 元素`）。
//!
//! 读取端按版本自动分派；压缩体支持 ZSTD 与 GZIP（含 GZIPSTREAM）。坐标与单位
//! 与源实现一致（UE 左手系、Z 轴向上、单位 cm），本模块只负责读，不做任何换算。
//!
//! 自检口径与 Python 版相同：`parse_uemodel` 结束时读取器必须正好消费完所有字节
//! （压缩体则检查解压后的字节流），否则报「解析失步」。分块负载按声明的
//! ByteSize 切片后独立读取，任何一段读偏都不会污染后面的分块。
//!
//! ## 与 Python 版的少量差异
//!
//! * Python 的 `dict` 在这里换成强类型结构体；`LOD.stats()` / `UEModel.stats()`
//!   的 dict 换成 [`LodStats`] / [`ModelStats`]。
//! * Python 的 `verbose=True` 打印路径拆成 [`format_uemodel`] / [`print_uemodel`]。
//! * 读取越界在 Python 里通常会以 `struct.error` / `IndexError` / 末尾失步的形式
//!   暴露；这里统一成 [`UemodelError::Format`]，只要是损坏输入都会返回错误。
//! * 骨骼的 `scale` 字段在 v9 及以下没有编码；Python 赋成空元组 `()`，这里保留
//!   默认值 `[1.0, 1.0, 1.0]`（消费方不使用该字段）。

use std::fmt::Write as _;
use std::fs;
use std::io::Read as _;
use std::path::Path;

use serde::{Deserialize, Serialize};

/// 文件魔数。
pub const MAGIC: &[u8; 8] = b"UEFORMAT";
/// 模型文件的 Identifier。
pub const IDENT_MODEL: &str = "UEMODEL";

/// 当前支持的最高版本（AttributeFormatRestructure）。
pub const VERSION_LATEST: u8 = 10;
/// 从该版本起 NORMALS 里带 binormalSign。
pub const V_SERIALIZE_BINORMAL: u8 = 1;
/// 从该版本起 VERTEXCOLORS 支持多套。
pub const V_MULTI_VCOLOR: u8 = 2;
/// 从该版本起 LOD 变成 name + 独立大小。
pub const V_LOD_RESTRUCTURE: u8 = 4;
/// 从该版本起有虚拟骨。
pub const V_VIRTUAL_BONES: u8 = 5;
/// 从该版本起材质带资源路径。
pub const V_MATERIAL_PATH: u8 = 6;
/// 从该版本起带资产元数据。
pub const V_ASSET_METADATA: u8 = 7;
/// 从该版本起 BONES 带 scale。
pub const V_PRESERVE_TRANSFORM: u8 = 8;
/// 布局大改的版本号（见模块文档）。
pub const V_ATTR_RESTRUCTURE: u8 = 10;

/// 解析 `.uemodel` 时可能出现的错误。
#[derive(Debug, thiserror::Error)]
pub enum UemodelError {
    /// 内容不符合 UEFormat / 模型布局。
    #[error("{0}")]
    Format(String),
    /// 文件系统读写错误。
    #[error("读取失败：{0}")]
    Io(#[from] std::io::Error),
}

type Result<T> = std::result::Result<T, UemodelError>;

fn format_err<T>(msg: impl Into<String>) -> Result<T> {
    Err(UemodelError::Format(msg.into()))
}

/// 老版本写出来的 0 号版本其实等于 1（BinormalSign 已经在了）。
pub fn repair_version(v: u8) -> u8 {
    if v == 0 {
        V_SERIALIZE_BINORMAL
    } else {
        v
    }
}

/// 一根骨骼（局部变换）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Bone {
    pub name: String,
    /// 父骨骼下标；负数/越界表示根。
    pub parent: i32,
    pub pos: [f32; 3],
    /// 四元数 `(x, y, z, w)`。
    pub rot: [f32; 4],
    pub scale: [f32; 3],
}

impl Default for Bone {
    fn default() -> Self {
        Bone {
            name: String::new(),
            parent: -1,
            pos: [0.0; 3],
            rot: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0; 3],
        }
    }
}

/// 插槽（挂在某根骨骼上的命名位置）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Socket {
    pub name: String,
    /// 骨骼名（不是下标）。
    pub bone: String,
    pub pos: [f32; 3],
    pub rot: [f32; 4],
    pub scale: [f32; 3],
}

impl Default for Socket {
    fn default() -> Self {
        Socket {
            name: String::new(),
            bone: String::new(),
            pos: [0.0; 3],
            rot: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0; 3],
        }
    }
}

/// 骨架分块。
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Skeleton {
    pub path: String,
    pub bones: Vec<Bone>,
    pub sockets: Vec<Socket>,
    /// `(source, target, virtual)` 三元组。
    pub virtual_bones: Vec<(String, String, String)>,
}

/// 一套顶点色，`data` 中每个元素是 `[r, g, b, a]`（0~255）。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VertexColor {
    pub name: String,
    pub data: Vec<[u8; 4]>,
}

impl Default for VertexColor {
    fn default() -> Self {
        VertexColor {
            name: "COL0".to_string(),
            data: Vec::new(),
        }
    }
}

/// 材质分段（`first_index` 是顶点索引缓冲里的起点）。
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Material {
    pub name: String,
    pub path: String,
    /// 索引入缓冲（顶点索引）里的起点。
    pub first_index: i32,
    /// 三角面数。
    pub num_faces: i32,
}

impl Material {
    /// 该材质在顶点索引缓冲里的起始三角面号。
    pub fn first_face(&self) -> i32 {
        self.first_index.div_euclid(3)
    }
}

/// 一条稀疏骨骼权重。
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Weight {
    pub bone: i32,
    pub vertex: i32,
    pub weight: f32,
}

/// 一个表情顶点的位移（不是绝对坐标）。
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct MorphDelta {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub vertex: i32,
}

/// 一个表情（morph target）。
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Morph {
    pub name: String,
    pub deltas: Vec<MorphDelta>,
}

/// 一套 UV 通道。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UVSet {
    pub name: String,
    pub uvs: Vec<[f32; 2]>,
}

impl Default for UVSet {
    fn default() -> Self {
        UVSet {
            name: "UV0".to_string(),
            uvs: Vec::new(),
        }
    }
}

/// 碰撞体：顶点与三角形索引。
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Collision {
    pub name: String,
    pub vertices: Vec<[f32; 3]>,
    pub indices: Vec<u32>,
}

/// 一个 LOD 的全部网格数据。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LOD {
    pub name: String,
    pub vertices: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    /// 每顶点 binormal sign（FNormal 的第一个 float）。
    pub binormals: Vec<f32>,
    pub tangents: Vec<[f32; 3]>,
    pub uvs: Vec<UVSet>,
    /// 三角面顶点索引（每 3 个一面）。
    pub indices: Vec<u32>,
    pub colors: Vec<VertexColor>,
    pub materials: Vec<Material>,
    /// 稀疏权重：一个顶点可能有多条。
    pub weights: Vec<Weight>,
    pub morphs: Vec<Morph>,
}

impl Default for LOD {
    fn default() -> Self {
        LOD {
            name: "LOD0".to_string(),
            vertices: Vec::new(),
            normals: Vec::new(),
            binormals: Vec::new(),
            tangents: Vec::new(),
            uvs: Vec::new(),
            indices: Vec::new(),
            colors: Vec::new(),
            materials: Vec::new(),
            weights: Vec::new(),
            morphs: Vec::new(),
        }
    }
}

/// 一个 LOD 的统计摘要（对应 Python `LOD.stats()`）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LodStats {
    pub verts: usize,
    pub tris: usize,
    pub mats: usize,
    pub weights: usize,
    pub morphs: usize,
    pub uvsets: usize,
}

impl LOD {
    /// 与 Python `LOD.stats()` 同口径的统计。
    pub fn stats(&self) -> LodStats {
        LodStats {
            verts: self.vertices.len(),
            tris: self.indices.len() / 3,
            mats: self.materials.len(),
            weights: self.weights.len(),
            morphs: self.morphs.len(),
            uvsets: self.uvs.len(),
        }
    }
}

/// 一个 `.uemodel` 文件解析后的内容。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UEModel {
    pub identifier: String,
    pub version: u8,
    pub name: String,
    pub path: String,
    pub compressed: bool,
    pub lods: Vec<LOD>,
    pub skeleton: Skeleton,
    pub collisions: Vec<Collision>,
}

impl Default for UEModel {
    fn default() -> Self {
        UEModel {
            identifier: IDENT_MODEL.to_string(),
            version: VERSION_LATEST,
            name: String::new(),
            path: String::new(),
            compressed: false,
            lods: Vec::new(),
            skeleton: Skeleton::default(),
            collisions: Vec::new(),
        }
    }
}

/// 模型级统计摘要（对应 Python `UEModel.stats()`）。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelStats {
    pub version: u8,
    pub lods: usize,
    pub bones: usize,
    pub sockets: usize,
    pub collisions: usize,
    pub skinned: bool,
}

impl UEModel {
    /// 与 Python `UEModel.stats()` 同口径的统计。
    pub fn stats(&self) -> ModelStats {
        ModelStats {
            version: self.version,
            lods: self.lods.len(),
            bones: self.skeleton.bones.len(),
            sockets: self.skeleton.sockets.len(),
            collisions: self.collisions.len(),
            skinned: self
                .lods
                .first()
                .map(|lod| !lod.weights.is_empty())
                .unwrap_or(false),
        }
    }
}

// --------------------------------------------------------------------- 读取 --

/// 带游标的小端读取器。
struct Reader<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Reader<'a> {
    fn new(b: &'a [u8]) -> Self {
        Reader { b, p: 0 }
    }

    fn eof(&self) -> bool {
        self.p >= self.b.len()
    }

    fn left(&self) -> usize {
        self.b.len().saturating_sub(self.p)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.left() {
            return format_err(format!(
                "读取越界：偏移 {} 处需要 {} 字节，只剩 {} 字节",
                self.p,
                n,
                self.left()
            ));
        }
        let out = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(out)
    }

    fn arr<const N: usize>(&mut self) -> Result<[u8; N]> {
        let s = self.take(N)?;
        let mut out = [0u8; N];
        out.copy_from_slice(s);
        Ok(out)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.arr::<1>()?[0])
    }

    fn bool(&mut self) -> Result<bool> {
        Ok(self.u8()? != 0)
    }

    fn i16(&mut self) -> Result<i16> {
        Ok(i16::from_le_bytes(self.arr::<2>()?))
    }

    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.arr::<2>()?))
    }

    fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.arr::<4>()?))
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.arr::<4>()?))
    }

    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.arr::<4>()?))
    }

    fn vec2(&mut self) -> Result<[f32; 2]> {
        Ok([self.f32()?, self.f32()?])
    }

    fn vec3(&mut self) -> Result<[f32; 3]> {
        Ok([self.f32()?, self.f32()?, self.f32()?])
    }

    fn vec4(&mut self) -> Result<[f32; 4]> {
        Ok([self.f32()?, self.f32()?, self.f32()?, self.f32()?])
    }

    /// 读 `n` 个 u32；负的 `n` 按 0 处理。
    fn u32s(&mut self, n: i32) -> Result<Vec<u32>> {
        let n = n.max(0) as usize;
        let mut out = Vec::new();
        for _ in 0..n {
            out.push(self.u32()?);
        }
        Ok(out)
    }

    /// 读一个 UEFormat FString：i32 字节数 + UTF-8 字节；长度 <= 0 视为空串。
    /// 与 Python 的 `raw.rstrip(b"\x00").decode("utf-8", "replace")` 一致。
    fn fstr(&mut self) -> Result<String> {
        let n = self.i32()?;
        if n <= 0 {
            return Ok(String::new());
        }
        let raw = self.take(n as usize)?;
        let end = raw
            .iter()
            .rposition(|&c| c != 0)
            .map(|i| i + 1)
            .unwrap_or(0);
        Ok(String::from_utf8_lossy(&raw[..end]).into_owned())
    }
}

/// 一个已切好负载的分块。
struct Chunk<'a> {
    name: String,
    array_size: Option<i32>,
    payload: Reader<'a>,
}

/// 按版本迭代「分块」。
///
/// 负载按声明字节数切出来单独给一个 reader，与官方 `iter_chunks` 的
/// 「读完 seek 到下一个块」等价。
fn chunks<'a>(r: &mut Reader<'a>, version: u8) -> Result<Vec<Chunk<'a>>> {
    let mut out = Vec::new();
    if version >= V_ATTR_RESTRUCTURE {
        let count = r.i32()?;
        for _ in 0..count.max(0) {
            let name = r.fstr()?;
            let size = r.i32()?;
            let payload = Reader::new(r.take(size.max(0) as usize)?);
            out.push(Chunk {
                name,
                array_size: None,
                payload,
            });
        }
    } else {
        while !r.eof() {
            let name = r.fstr()?;
            let arr = r.i32()?;
            let size = r.i32()?;
            let payload = Reader::new(r.take(size.max(0) as usize)?);
            out.push(Chunk {
                name,
                array_size: Some(arr),
                payload,
            });
        }
    }
    Ok(out)
}

/// 取数组元素个数：v10 在负载里，v9 在分块头。
fn arr_len(payload: &mut Reader<'_>, version: u8, array_size: Option<i32>) -> Result<i32> {
    if version >= V_ATTR_RESTRUCTURE {
        payload.i32()
    } else {
        Ok(array_size.unwrap_or(0))
    }
}

fn read_lod<'a>(r: &mut Reader<'a>, version: u8) -> Result<LOD> {
    let mut lod = LOD::default();
    lod.name = r.fstr()?;
    let mut sub: Option<Reader<'a>> = None;
    if version < V_ATTR_RESTRUCTURE {
        let size = r.i32()?;
        sub = Some(Reader::new(r.take(size.max(0) as usize)?));
    }
    let body: &mut Reader<'a> = match sub.as_mut() {
        Some(s) => s,
        None => r,
    };
    for mut c in chunks(body, version)? {
        let pl = &mut c.payload;
        match c.name.as_str() {
            "VERTICES" => {
                let n = arr_len(pl, version, c.array_size)?.max(0);
                for _ in 0..n {
                    lod.vertices.push(pl.vec3()?);
                }
            }
            "NORMALS" => {
                let n = arr_len(pl, version, c.array_size)?.max(0);
                if version >= V_SERIALIZE_BINORMAL {
                    for _ in 0..n {
                        let sign = pl.f32()?;
                        lod.binormals.push(sign);
                        lod.normals.push(pl.vec3()?);
                    }
                } else {
                    for _ in 0..n {
                        lod.normals.push(pl.vec3()?);
                    }
                }
            }
            "TANGENTS" => {
                let n = arr_len(pl, version, c.array_size)?.max(0);
                for _ in 0..n {
                    lod.tangents.push(pl.vec3()?);
                }
            }
            "TEXCOORDS" => {
                let n = arr_len(pl, version, c.array_size)?.max(0);
                for _ in 0..n {
                    // v10 起每个 UV 通道带名字，v9 没有。
                    let uname = if version >= V_ATTR_RESTRUCTURE {
                        pl.fstr()?
                    } else {
                        String::new()
                    };
                    let count = pl.i32()?.max(0);
                    let mut uvs = Vec::new();
                    for _ in 0..count {
                        uvs.push(pl.vec2()?);
                    }
                    let name = if uname.is_empty() {
                        format!("UV{}", lod.uvs.len())
                    } else {
                        uname
                    };
                    lod.uvs.push(UVSet { name, uvs });
                }
            }
            "INDICES" => {
                let n = arr_len(pl, version, c.array_size)?;
                lod.indices = pl.u32s(n)?;
            }
            "VERTEXCOLORS" => {
                let n = arr_len(pl, version, c.array_size)?.max(0);
                for _ in 0..n {
                    let mut vc = VertexColor::default();
                    if version >= V_MULTI_VCOLOR {
                        vc.name = pl.fstr()?;
                    }
                    let count = pl.i32()?.max(0);
                    let raw = pl.take(count as usize * 4)?;
                    for px in raw.chunks_exact(4) {
                        vc.data.push([px[0], px[1], px[2], px[3]]);
                    }
                    lod.colors.push(vc);
                }
            }
            "MATERIALS" => {
                let n = arr_len(pl, version, c.array_size)?.max(0);
                for _ in 0..n {
                    let mut mat = Material::default();
                    mat.name = pl.fstr()?;
                    if version >= V_MATERIAL_PATH {
                        mat.path = pl.fstr()?;
                    }
                    mat.first_index = pl.i32()?;
                    mat.num_faces = pl.i32()?;
                    lod.materials.push(mat);
                }
            }
            "WEIGHTS" => {
                let n = arr_len(pl, version, c.array_size)?.max(0);
                for _ in 0..n {
                    let bone = if version >= V_ATTR_RESTRUCTURE {
                        pl.u16()? as i32
                    } else {
                        pl.i16()? as i32
                    };
                    let vertex = pl.i32()?;
                    let weight = pl.f32()?;
                    lod.weights.push(Weight {
                        bone,
                        vertex,
                        weight,
                    });
                }
            }
            "MORPHTARGETS" => {
                let n = arr_len(pl, version, c.array_size)?.max(0);
                for _ in 0..n {
                    let mut mo = Morph::default();
                    mo.name = pl.fstr()?;
                    let count = pl.i32()?.max(0);
                    for _ in 0..count {
                        let pos = pl.vec3()?;
                        let normal = pl.vec3()?;
                        let vertex = pl.i32()?;
                        mo.deltas.push(MorphDelta {
                            pos,
                            normal,
                            vertex,
                        });
                    }
                    lod.morphs.push(mo);
                }
            }
            // 未知分块按声明大小跳过（已经按 ByteSize 切片，天然安全）。
            _ => {}
        }
    }
    Ok(lod)
}

/// 尝试按指定布局读 `n` 根骨骼；失败或没有正好吃完负载时返回 `None`。
fn try_read_bones(payload: &[u8], n: usize, with_scale: bool) -> Option<Vec<Bone>> {
    let mut r = Reader::new(payload);
    let mut bones = Vec::new();
    for _ in 0..n {
        let name = r.fstr().ok()?;
        let parent = r.i32().ok()?;
        let pos = r.vec3().ok()?;
        let rot = r.vec4().ok()?;
        let scale = if with_scale {
            r.vec3().ok()?
        } else {
            [1.0, 1.0, 1.0]
        };
        bones.push(Bone {
            name,
            parent,
            pos,
            rot,
            scale,
        });
    }
    if r.p != r.b.len() {
        return None;
    }
    Some(bones)
}

/// 骨骼数组：v10 带 scale；v9 不带。带自动回退以兼容不同写入器。
fn read_bones(payload: &[u8], n: usize, version: u8) -> Option<Vec<Bone>> {
    let with_scale = version >= V_ATTR_RESTRUCTURE;
    // Python 版先按无 scale 读；读取出错或没有正好吃完负载都返回 None。
    let first = try_read_bones(payload, n, with_scale)?;
    if !with_scale {
        // 与 Python 版逐行对应：只有在「无 scale」读正好吃完负载时，才会再尝试
        // 按「有 scale」重读一次（真实 v9 写入器不带 scale，这次重读通常会因
        // 越界失败，于是仍返回第一次的结果）。
        if let Some(alt) = try_read_bones(payload, n, true) {
            return Some(alt);
        }
    }
    Some(first)
}

fn read_skeleton<'a>(r: &mut Reader<'a>, version: u8) -> Result<Skeleton> {
    let mut sk = Skeleton::default();
    for mut c in chunks(r, version)? {
        let pl = &mut c.payload;
        match c.name.as_str() {
            "METADATA" => sk.path = pl.fstr()?,
            "BONES" => {
                let n = arr_len(pl, version, c.array_size)?.max(0);
                if let Some(got) = read_bones(&pl.b[pl.p..], n as usize, version) {
                    sk.bones = got;
                }
            }
            "SOCKETS" => {
                let n = arr_len(pl, version, c.array_size)?.max(0);
                for _ in 0..n {
                    let name = pl.fstr()?;
                    let bone = pl.fstr()?;
                    let pos = pl.vec3()?;
                    let rot = pl.vec4()?;
                    let scale = pl.vec3()?;
                    sk.sockets.push(Socket {
                        name,
                        bone,
                        pos,
                        rot,
                        scale,
                    });
                }
            }
            "VIRTUALBONES" => {
                let n = arr_len(pl, version, c.array_size)?.max(0);
                for _ in 0..n {
                    let a = pl.fstr()?;
                    let b = pl.fstr()?;
                    let c2 = pl.fstr()?;
                    sk.virtual_bones.push((a, b, c2));
                }
            }
            _ => {}
        }
    }
    Ok(sk)
}

fn read_collision(h: &mut Reader<'_>) -> Result<Collision> {
    let mut col = Collision::default();
    col.name = h.fstr()?;
    let nv = h.i32()?.max(0);
    for _ in 0..nv {
        col.vertices.push(h.vec3()?);
    }
    let ni = h.i32()?;
    col.indices = h.u32s(ni)?;
    Ok(col)
}

fn decompress_body(r: &mut Reader<'_>, src: &str) -> Result<Vec<u8>> {
    let cfmt = r.fstr()?.to_uppercase();
    let uncompressed = r.i32()?;
    let compressed = r.i32()?;
    let payload: Vec<u8> = if compressed > 0 {
        r.take(compressed as usize)?.to_vec()
    } else {
        r.take(r.left())?.to_vec()
    };

    if cfmt == "ZSTD" {
        // 与 Python 的 `dctx.decompress(payload, uncompressed)` / `stream_reader`
        // 等价：`decode_all` 既处理帧内带原始大小的，也处理只带流式帧的。
        match zstd::stream::decode_all(payload.as_slice()) {
            Ok(raw) => {
                // Python 版把 UncompressedSize 当作解压输出上限：声明了上限而解压
                // 结果超出时会报错；这里补上同样的上限检查。
                if uncompressed > 0 && raw.len() > uncompressed as usize {
                    return format_err(format!(
                        "ZSTD 解压失败：{src}（解压后 {} 字节超过声明的上限 {} 字节）",
                        raw.len(),
                        uncompressed
                    ));
                }
                Ok(raw)
            }
            Err(e) => format_err(format!("ZSTD 解压失败：{src}（{e}）")),
        }
    } else if cfmt == "GZIP" || cfmt == "GZIPSTREAM" {
        let mut d = flate2::read::MultiGzDecoder::new(payload.as_slice());
        let mut raw = Vec::new();
        match d.read_to_end(&mut raw) {
            Ok(_) => Ok(raw),
            Err(e) => format_err(format!("GZIP 解压失败：{src}（{e}）")),
        }
    } else {
        format_err(format!("不支持的压缩格式 '{cfmt}'：{src}"))
    }
}

fn parse_body(r: &mut Reader<'_>, m: &mut UEModel, version: u8) -> Result<()> {
    for mut c in chunks(r, version)? {
        let pl = &mut c.payload;
        match c.name.as_str() {
            "LODS" => {
                let n = arr_len(pl, version, c.array_size)?.max(0);
                for _ in 0..n {
                    m.lods.push(read_lod(pl, version)?);
                }
            }
            "SKELETON" => {
                m.skeleton = read_skeleton(pl, version)?;
            }
            "COLLISION" => {
                let n = arr_len(pl, version, c.array_size)?.max(0);
                for _ in 0..n {
                    m.collisions.push(read_collision(pl)?);
                }
            }
            // 未知顶层分块忽略。
            _ => {}
        }
    }
    Ok(())
}

fn check_consumed(r: &Reader<'_>) -> Result<()> {
    if r.p != r.b.len() {
        return format_err(format!(
            "解析失步：消费 {} 字节，文件 {} 字节（差 {}）",
            r.p,
            r.b.len(),
            r.b.len() - r.p
        ));
    }
    Ok(())
}

/// 解析内存里的 `.uemodel` 字节。`src` 只用于报错时指明来源。
pub fn parse_uemodel_from(data: &[u8], src: &str) -> Result<UEModel> {
    let mut r = Reader::new(data);
    let magic = r.take(8)?;
    if magic != MAGIC {
        return format_err(format!("不是 UEFormat 文件（魔数不是 UEFORMAT）：{src}"));
    }

    let mut m = UEModel::default();
    m.identifier = r.fstr()?;
    m.version = r.u8()?;
    m.name = r.fstr()?;
    if m.version >= V_ATTR_RESTRUCTURE {
        m.path = r.fstr()?;
    }
    m.compressed = r.bool()?;

    if m.identifier != IDENT_MODEL && !m.identifier.is_empty() {
        return format_err(format!(
            "不是模型文件（Identifier='{}'）：{src}",
            m.identifier
        ));
    }
    if m.version > VERSION_LATEST {
        return format_err(format!(
            "UEFormat 版本 {} 高于本库支持的 {}：{src}",
            m.version, VERSION_LATEST
        ));
    }

    let ver = repair_version(m.version);
    if m.compressed {
        // 压缩体头部：FString CompressionFormat + i32 UncompressedSize
        // + i32 CompressedSize + CompressedData；解压后从偏移 0 起按普通流程解析。
        let raw = decompress_body(&mut r, src)?;
        let mut rr = Reader::new(&raw);
        parse_body(&mut rr, &mut m, ver)?;
        check_consumed(&rr)?;
    } else {
        parse_body(&mut r, &mut m, ver)?;
        check_consumed(&r)?;
    }
    Ok(m)
}

/// 解析内存里的 `.uemodel` 字节（不带来源名）。
pub fn parse_uemodel(data: &[u8]) -> Result<UEModel> {
    parse_uemodel_from(data, "")
}

/// 读 `.uemodel` 文件；末尾字节数不符直接返回错误。
pub fn read_uemodel(path: impl AsRef<Path>) -> Result<UEModel> {
    let path = path.as_ref();
    let data = fs::read(path)?;
    parse_uemodel_from(&data, &path.to_string_lossy())
}

// --------------------------------------------------------------- 骨骼世界坐标 --

fn qmat(q: [f32; 4]) -> [f64; 9] {
    let (mut x, mut y, mut z, mut w) = (q[0] as f64, q[1] as f64, q[2] as f64, q[3] as f64);
    let mut n = (x * x + y * y + z * z + w * w).sqrt();
    if n == 0.0 {
        n = 1.0;
    }
    x /= n;
    y /= n;
    z /= n;
    w /= n;
    [
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y - z * w),
        2.0 * (x * z + y * w),
        2.0 * (x * y + z * w),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z - x * w),
        2.0 * (x * z - y * w),
        2.0 * (y * z + x * w),
        1.0 - 2.0 * (x * x + y * y),
    ]
}

fn mm(a: &[f64; 9], b: &[f64; 9]) -> [f64; 9] {
    let mut out = [0.0f64; 9];
    for i in 0..3 {
        for j in 0..3 {
            out[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j];
        }
    }
    out
}

fn mv(m: &[f64; 9], v: [f64; 3]) -> [f64; 3] {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

type WorldEntry = Option<([f64; 9], [f64; 3])>;

fn build_world(i: isize, depth: usize, bones: &[Bone], world: &mut [WorldEntry], state: &mut [u8]) {
    let n = bones.len();
    if i < 0 || i as usize >= n || depth > 512 {
        return;
    }
    let idx = i as usize;
    if state[idx] == 2 {
        return;
    }
    let b = &bones[idx];
    let local_pos = [b.pos[0] as f64, b.pos[1] as f64, b.pos[2] as f64];
    if state[idx] == 1 {
        // 环：当根处理。
        world[idx] = Some((qmat(b.rot), local_pos));
        state[idx] = 2;
        return;
    }
    state[idx] = 1;
    let p = b.parent;
    if p < 0 || p as usize >= n {
        world[idx] = Some((qmat(b.rot), local_pos));
    } else {
        build_world(p as isize, depth + 1, bones, world, state);
        match world[p as usize] {
            Some((pr, pt)) => {
                world[idx] = Some((mm(&pr, &qmat(b.rot)), add(mv(&pr, local_pos), pt)));
            }
            // Python 版这里本意是父级没有结果时当根处理。
            None => world[idx] = Some((qmat(b.rot), local_pos)),
        }
    }
    state[idx] = 2;
}

/// 骨骼局部坐标（T·R·S，父左乘）→ 源世界坐标列表（单位 cm，f64）。
pub fn bone_world(m: &UEModel) -> Vec<[f64; 3]> {
    let bones = &m.skeleton.bones;
    let n = bones.len();
    let mut world: Vec<WorldEntry> = vec![None; n];
    let mut state = vec![0u8; n];
    for i in 0..n {
        build_world(i as isize, 0, bones, &mut world, &mut state);
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        match world[i] {
            Some((_, p)) => out.push(p),
            None => out.push([
                bones[i].pos[0] as f64,
                bones[i].pos[1] as f64,
                bones[i].pos[2] as f64,
            ]),
        }
    }
    out
}

/// 骨骼世界坐标的包围盒对角线长度（源 cm）。用来判断「这是整身还是部件」。
pub fn bone_spread(m: &UEModel) -> f64 {
    let ws = bone_world(m);
    if ws.is_empty() {
        return 0.0;
    }
    let (mut min_x, mut max_x) = (ws[0][0], ws[0][0]);
    let (mut min_y, mut max_y) = (ws[0][1], ws[0][1]);
    let (mut min_z, mut max_z) = (ws[0][2], ws[0][2]);
    for p in &ws[1..] {
        min_x = min_x.min(p[0]);
        max_x = max_x.max(p[0]);
        min_y = min_y.min(p[1]);
        max_y = max_y.max(p[1]);
        min_z = min_z.min(p[2]);
        max_z = max_z.max(p[2]);
    }
    let dx = max_x - min_x;
    let dy = max_y - min_y;
    let dz = max_z - min_z;
    (dx * dx + dy * dy + dz * dz).sqrt()
}

// ----------------------------------------------------------------- 文本输出 --

fn trunc(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

/// 生成与 Python `print_uemodel` 相同的文本（不打印，返回字符串）。
pub fn format_uemodel(m: &UEModel, src: &str) -> String {
    let mut out = String::new();
    if !src.is_empty() {
        let _ = writeln!(out, "文件：{src}");
    }
    let _ = writeln!(
        out,
        "UEFormat v{} · {} · 名称 {}",
        m.version, m.identifier, m.name
    );
    if !m.path.is_empty() {
        let _ = writeln!(out, "  资源路径：{}", m.path);
    }
    let sk = &m.skeleton;
    let _ = writeln!(
        out,
        "  骨骼 {} · 插槽 {} · 虚拟骨 {} · 碰撞 {}",
        sk.bones.len(),
        sk.sockets.len(),
        sk.virtual_bones.len(),
        m.collisions.len()
    );
    if !sk.path.is_empty() {
        let _ = writeln!(out, "  骨骼资源：{}", sk.path);
    }
    for (i, lod) in m.lods.iter().enumerate() {
        let st = lod.stats();
        let _ = writeln!(
            out,
            "  LOD[{}] {:<8} 顶点 {} · 三角面 {} · 材质 {} · 权重 {} · 表情 {} · UV {}",
            i, lod.name, st.verts, st.tris, st.mats, st.weights, st.morphs, st.uvsets
        );
        for mt in lod.materials.iter().take(40) {
            let _ = writeln!(
                out,
                "      材质 {:<42} 面 {:>6} 起 {}",
                trunc(&mt.name, 42),
                mt.num_faces,
                mt.first_index
            );
        }
        if lod.materials.len() > 40 {
            let _ = writeln!(out, "      …另有 {} 个材质", lod.materials.len() - 40);
        }
        for mo in lod.morphs.iter().take(40) {
            let _ = writeln!(
                out,
                "      表情 {:<30} 顶点 {}",
                trunc(&mo.name, 30),
                mo.deltas.len()
            );
        }
        if lod.morphs.len() > 40 {
            let _ = writeln!(out, "      …另有 {} 个表情", lod.morphs.len() - 40);
        }
    }
    if !sk.bones.is_empty() {
        let _ = writeln!(out, "  前 12 根骨骼：");
        for b in sk.bones.iter().take(12) {
            let _ = writeln!(
                out,
                "      {:<28} parent={:<4} pos=({:.3}, {:.3}, {:.3})",
                trunc(&b.name, 28),
                b.parent,
                b.pos[0],
                b.pos[1],
                b.pos[2]
            );
        }
    }
    out
}

/// 打印模型摘要（对应 Python `print_uemodel`）。
pub fn print_uemodel(m: &UEModel, src: &str) {
    print!("{}", format_uemodel(m, src));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_model() -> UEModel {
        let mut m = UEModel::default();
        m.skeleton.bones = vec![
            Bone {
                name: "root".to_string(),
                parent: -1,
                pos: [0.0; 3],
                rot: [0.0, 0.0, (0.5f64.sqrt()) as f32, (0.5f64.sqrt()) as f32],
                scale: [1.0; 3],
            },
            Bone {
                name: "child".to_string(),
                parent: 0,
                pos: [100.0, 0.0, 0.0],
                rot: [0.0, 0.0, 0.0, 1.0],
                scale: [1.0; 3],
            },
        ];
        m
    }

    #[test]
    fn bone_world_matches_python_rotation_example() {
        let m = tiny_model();
        let ws = bone_world(&m);
        assert!((ws[0][0]).abs() < 1e-5);
        assert!((ws[1][0]).abs() < 1e-4);
        assert!((ws[1][1] - 100.0).abs() < 1e-4);
        assert!((ws[1][2]).abs() < 1e-4);
        assert!((bone_spread(&m) - 100.0).abs() < 1e-4);
    }

    #[test]
    fn bone_world_handles_cycle_and_depth_guard() {
        let mut m = UEModel::default();
        m.skeleton.bones = vec![
            Bone {
                name: "a".to_string(),
                parent: 1,
                pos: [1.0, 0.0, 0.0],
                ..Bone::default()
            },
            Bone {
                name: "b".to_string(),
                parent: 0,
                pos: [0.0, 2.0, 0.0],
                ..Bone::default()
            },
        ];
        let ws = bone_world(&m);
        assert_eq!(ws.len(), 2);
        assert!(ws.iter().all(|p| p.iter().all(|x| x.is_finite())));

        // 超过 512 层的父链不能被无限递归；没建出结果的骨最终按本地变换兜底。
        let mut deep = UEModel::default();
        deep.skeleton.bones = (0..600)
            .map(|i| Bone {
                name: format!("b{i}"),
                parent: i - 1,
                pos: [1.0, 0.0, 0.0],
                ..Bone::default()
            })
            .collect();
        let dw = bone_world(&deep);
        assert_eq!(dw.len(), 600);
        assert!(dw.iter().all(|p| p.iter().all(|x| x.is_finite())));
    }

    #[test]
    fn repair_version_only_changes_zero() {
        assert_eq!(repair_version(0), 1);
        assert_eq!(repair_version(1), 1);
        assert_eq!(repair_version(9), 9);
        assert_eq!(repair_version(10), 10);
    }

    #[test]
    fn stats_match_python_shape() {
        let mut m = tiny_model();
        m.lods.push(LOD::default());
        m.lods[0].weights.push(Weight {
            bone: 0,
            vertex: 0,
            weight: 1.0,
        });
        let st = m.stats();
        assert_eq!(st.version, 10);
        assert_eq!(st.lods, 1);
        assert_eq!(st.bones, 2);
        assert!(st.skinned);
        assert_eq!(st.sockets, 0);
        assert_eq!(st.collisions, 0);
    }

    #[test]
    fn format_uemodel_contains_summary_lines() {
        let mut m = tiny_model();
        m.name = "hero".to_string();
        m.lods.push(LOD::default());
        let text = format_uemodel(&m, "hero.uemodel");
        assert!(text.contains("文件：hero.uemodel"));
        assert!(text.contains("UEFormat v10 · UEMODEL · 名称 hero"));
        assert!(text.contains("骨骼 2 · 插槽 0"));
        assert!(text.contains("LOD[0] LOD0"));
        assert!(text.contains("前 12 根骨骼："));
    }
}
