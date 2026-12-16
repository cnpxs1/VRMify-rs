//! GLB / glTF 容器与访问器工具 —— 移植自 `formats/vrmio.py` 第 1–348 行。
//!
//! 提供与 Python 版一一对应的 [`GlbBuilder`]、[`default_sampler`]、[`write_glb`]、
//! [`read_glb_json`]、[`read_glb`]、[`read_accessor`]、[`accessor_sparse`]、
//! [`node_world_matrices`] 和 [`world_translation`]。
//!
//! 本模块只覆盖 glTF 容器与访问器；`vrmio.py` 后半的图片编解码
//! （`decode_image`、`decode_rgba`、`png_alpha_stats`、`encode_png`、`TextureFinder`、
//! `save_image` 等）尚未移植。
//!
//! glTF JSON 用 [`serde_json::Value`] 表示。为保持与 Python 版相同的 JSON 输出行为，
//! 本 crate 的 `serde_json` 启用了 `preserve_order` 特性（对象键按插入顺序输出），
//! 写出时使用紧凑分隔符，非 ASCII 字符不转义。

use std::fs::File;
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use serde_json::{Map, Number, Value};

/// GLB 文件头魔数，即 ASCII "glTF" 的小端 u32。
pub const GLB_MAGIC: u32 = 0x4654_6C67;
/// JSON chunk 的类型标记。
pub const CHUNK_JSON: u32 = 0x4E4F_534A;
/// BIN chunk 的类型标记。
pub const CHUNK_BIN: u32 = 0x004E_4942;

/// glTF componentType：32 位浮点。
pub const FLOAT: u32 = 5126;
/// glTF componentType：无符号字节。
pub const UNSIGNED_BYTE: u32 = 5121;
/// glTF componentType：有符号 16 位整数。
pub const SHORT: u32 = 5122;
/// glTF componentType：无符号 16 位整数。
pub const UNSIGNED_SHORT: u32 = 5123;
/// glTF componentType：无符号 32 位整数。
pub const UNSIGNED_INT: u32 = 5125;

/// GLB / glTF 读写错误。
#[derive(Debug, thiserror::Error)]
pub enum VrmIoError {
    /// 文件打开、读取或写入失败。
    #[error("读写失败：{0}")]
    Io(#[from] io::Error),
    /// 数据不符合 GLB / glTF 期望的格式。
    #[error("{0}")]
    Format(String),
    /// JSON 解析或序列化失败。
    #[error("JSON 处理失败：{0}")]
    Json(#[from] serde_json::Error),
}

/// 返回 componentType 的字节大小（对应 Python 的 `_COMP_SIZE`）；不认识时返回 `None`。
pub fn component_size(comp_type: u32) -> Option<usize> {
    match comp_type {
        FLOAT | UNSIGNED_INT => Some(4),
        UNSIGNED_BYTE => Some(1),
        SHORT | UNSIGNED_SHORT => Some(2),
        _ => None,
    }
}

/// 返回 accessor 的 `type` 字符串对应几个分量（对应 Python 的 `_TYPE_COUNT`）。
pub fn type_count(type_str: &str) -> Option<usize> {
    match type_str {
        "SCALAR" => Some(1),
        "VEC2" => Some(2),
        "VEC3" => Some(3),
        "VEC4" => Some(4),
        "MAT4" => Some(16),
        _ => None,
    }
}

/// 可写进 accessor 的标量数值类型。
///
/// 实现覆盖 Rust 常用的整数与浮点类型：`add_accessor` 按 `componentType`
/// 把它们编码成对应的小端字节，`min`/`max` 则按原始输入值（转成 f64）统计，
/// 与 Python 版直接对 Python 数字列表做 `min`/`max` 的行为一致。
pub trait AccessorValue: Copy {
    /// 取原始数值的 f64 表示（用于 FLOAT 编码与 min/max 统计）。
    fn to_f64(self) -> f64;
    /// 按 Python `int()` 的语义向零截断取整（用于整型编码和 UNSIGNED_SHORT 掩码）。
    fn to_i64_trunc(self) -> i64;
}

macro_rules! impl_accessor_value_int {
    ($($t:ty),* $(,)?) => {
        $(
            impl AccessorValue for $t {
                fn to_f64(self) -> f64 {
                    self as f64
                }
                fn to_i64_trunc(self) -> i64 {
                    self as i64
                }
            }
        )*
    };
}

impl_accessor_value_int!(u8, u16, u32, u64, usize, i8, i16, i32, i64, isize);

impl AccessorValue for f32 {
    fn to_f64(self) -> f64 {
        self as f64
    }
    fn to_i64_trunc(self) -> i64 {
        self as i64
    }
}

impl AccessorValue for f64 {
    fn to_f64(self) -> f64 {
        self
    }
    fn to_i64_trunc(self) -> i64 {
        self as i64
    }
}

/// 按 `componentType` 把数值编码成小端字节（对应 Python `struct.pack` 的打包行为）。
fn encode_component_values<T: AccessorValue>(values: &[T], comp_type: u32) -> Vec<u8> {
    let size = component_size(comp_type)
        .unwrap_or_else(|| panic!("未知的 accessor componentType：{comp_type}"));
    let mut out = Vec::with_capacity(values.len() * size);
    for &v in values {
        match comp_type {
            FLOAT => out.extend_from_slice(&(v.to_f64() as f32).to_le_bytes()),
            UNSIGNED_BYTE => {
                let n = checked_integer(v, 0, u8::MAX as i64, "UNSIGNED_BYTE");
                out.push(n as u8);
            }
            SHORT => {
                let n = checked_integer(v, i16::MIN as i64, i16::MAX as i64, "SHORT");
                out.extend_from_slice(&(n as i16).to_le_bytes());
            }
            UNSIGNED_SHORT => {
                let n = checked_integer(v, 0, u16::MAX as i64, "UNSIGNED_SHORT");
                out.extend_from_slice(&(n as u16).to_le_bytes());
            }
            UNSIGNED_INT => {
                let n = checked_integer(v, 0, u32::MAX as i64, "UNSIGNED_INT");
                out.extend_from_slice(&(n as u32).to_le_bytes());
            }
            _ => unreachable!(),
        }
    }
    out
}

/// 把标量转成范围内的整数；越界直接 panic（对应 Python `struct.pack` 抛 `struct.error`）。
fn checked_integer<T: AccessorValue>(v: T, min: i64, max: i64, name: &str) -> i64 {
    let n = v.to_i64_trunc();
    assert!(
        (min..=max).contains(&n),
        "{name} 值超出范围（{min}..={max}）：{n}"
    );
    n
}

/// 按列统计 min/max；与 Python 的 `values[i::n]` 分片一致，尾部不足一组的元素也参与统计。
fn column_bounds<T: AccessorValue>(values: &[T], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut lo = Vec::with_capacity(n);
    let mut hi = Vec::with_capacity(n);
    for k in 0..n {
        let mut mn = values[k].to_f64();
        let mut mx = mn;
        let mut idx = k + n;
        while idx < values.len() {
            let x = values[idx].to_f64();
            if x < mn {
                mn = x;
            }
            if x > mx {
                mx = x;
            }
            idx += n;
        }
        lo.push(mn);
        hi.push(mx);
    }
    (lo, hi)
}

/// 生成有限的 JSON 浮点数；serde_json 的 `Number` 不支持 NaN / 无穷大，遇到时直接 panic。
fn finite_number(x: f64) -> Value {
    Number::from_f64(x).map_or_else(
        || panic!("accessor 的 min/max 必须是有限数：{x}"),
        Value::Number,
    )
}

/// 把 min/max 数组按 Python 版的类型规则转成 JSON：UNSIGNED_SHORT 写掩码后的整数，其余写浮点数。
fn bounds_to_json(lo: &[f64], hi: &[f64], comp_type: u32) -> (Value, Value) {
    if comp_type == UNSIGNED_SHORT {
        let ints = |xs: &[f64]| -> Value {
            Value::Array(
                xs.iter()
                    .map(|&x| Value::from((x as i64 & 0xFFFF) as u64))
                    .collect(),
            )
        };
        (ints(lo), ints(hi))
    } else {
        let floats =
            |xs: &[f64]| -> Value { Value::Array(xs.iter().map(|&x| finite_number(x)).collect()) };
        (floats(lo), floats(hi))
    }
}

/// 边填数据边生成 bufferViews / accessors / images 的 GLB 构造器（对应 Python 的 `GLBBuilder`）。
///
/// 字段沿用 Python 的属性名（`buffer_views` 对应 Python 的 `bufferViews`），内容都是
/// glTF JSON 对象，可直接塞进上层 glTF 字典。
#[derive(Debug, Clone, Default)]
pub struct GlbBuilder {
    chunks: Vec<Vec<u8>>,
    bin_len: usize,
    /// 已登记的 bufferView JSON 对象。
    pub buffer_views: Vec<Value>,
    /// 已登记的 accessor JSON 对象。
    pub accessors: Vec<Value>,
    /// 已登记、带 `bufferView` 的图片 JSON 对象。
    pub images: Vec<Value>,
    /// 已登记的 sampler JSON 对象。
    pub samplers: Vec<Value>,
    /// 已登记的 texture JSON 对象。
    pub textures: Vec<Value>,
}

impl GlbBuilder {
    /// 创建一个空的构造器。
    pub fn new() -> Self {
        Self::default()
    }

    /// 当前 BIN 负载的字节数（不含 `write_glb` 末尾的对齐填充）。
    pub fn bin_length(&self) -> usize {
        self.bin_len
    }

    /// 当前 BIN 负载的原始分片（对应 Python 的 `_chunks`，可以直接交给 [`write_glb`]）。
    pub fn chunks(&self) -> &[Vec<u8>] {
        &self.chunks
    }

    /// 合并全部二进制分片为连续字节（对应 Python 的 `bin` 属性）。
    pub fn bin(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.bin_len);
        for c in &self.chunks {
            out.extend_from_slice(c);
        }
        out
    }

    /// 追加一段原始字节并登记一个 bufferView，返回 bufferView 序号。
    ///
    /// 与 Python 版相同：写入前把已有负载对齐到 4 字节（补零）；`data` 为空时仍会
    /// 登记一个 `byteLength=0` 的 bufferView。`target` 为 `None` 或 0 时不写 `target`
    /// 字段（对应 Python 的 `if target:`）。
    pub fn add_bytes(&mut self, data: impl AsRef<[u8]>, target: Option<u32>) -> usize {
        let data = data.as_ref();
        let pad = (4 - self.bin_len % 4) % 4;
        if pad > 0 {
            self.chunks.push(vec![0u8; pad]);
            self.bin_len += pad;
        }
        let off = self.bin_len;
        let n = data.len();
        if n > 0 {
            self.chunks.push(data.to_vec());
            self.bin_len += n;
        }
        let mut bv = Map::new();
        bv.insert("buffer".into(), Value::from(0u64));
        bv.insert("byteOffset".into(), Value::from(off as u64));
        bv.insert("byteLength".into(), Value::from(n as u64));
        if let Some(t) = target {
            if t != 0 {
                bv.insert("target".into(), Value::from(t));
            }
        }
        self.buffer_views.push(Value::Object(bv));
        self.buffer_views.len() - 1
    }

    /// 把展平的数值写入新的 bufferView 并登记一个 accessor，返回 accessor 序号。
    ///
    /// 对应 Python 的 `add_accessor(values, comp_type, type_str, target=None,
    /// minmax=True, bounds=None)`：
    ///
    /// * `count = values.len() / 分量数`（向下取整，与 Python 的 `len(values) // n` 一致）；
    /// * `target` 传 `Some(34962)` 或直接传 `34962` 都行，传 `None` 不写 `target`；
    /// * `minmax=true` 且 `count` 非零时写 `min`/`max`：`bounds` 为 `Some((lo, hi))`
    ///   时直接采用预计算极值（保留 f64 精度），否则按列从输入值统计；
    /// * 未知的 componentType / type 或越界的整型值会 panic（对应 Python 抛异常）。
    pub fn add_accessor<T: AccessorValue>(
        &mut self,
        values: &[T],
        comp_type: u32,
        type_str: &str,
        target: impl Into<Option<u32>>,
        minmax: bool,
        bounds: Option<(&[f64], &[f64])>,
    ) -> usize {
        let target = target.into();
        let n = type_count(type_str).unwrap_or_else(|| panic!("未知的 accessor 类型：{type_str}"));
        let count = values.len() / n;
        let data = encode_component_values(values, comp_type);
        let bv = self.add_bytes(data.as_slice(), target);
        let mut acc = Map::new();
        acc.insert("bufferView".into(), Value::from(bv as u64));
        acc.insert("componentType".into(), Value::from(comp_type));
        acc.insert("count".into(), Value::from(count as u64));
        acc.insert("type".into(), Value::from(type_str));
        if minmax && count > 0 {
            let (lo_json, hi_json) = match bounds {
                Some((lo, hi)) => bounds_to_json(lo, hi, comp_type),
                None => {
                    let (lo, hi) = column_bounds(values, n);
                    bounds_to_json(&lo, &hi, comp_type)
                }
            };
            acc.insert("min".into(), lo_json);
            acc.insert("max".into(), hi_json);
        }
        self.accessors.push(Value::Object(acc));
        self.accessors.len() - 1
    }

    /// `add_accessor` 的简写：min/max 自动统计，不使用预计算 bounds。
    pub fn add_accessor_simple<T: AccessorValue>(
        &mut self,
        values: &[T],
        comp_type: u32,
        type_str: &str,
        target: impl Into<Option<u32>>,
    ) -> usize {
        self.add_accessor(values, comp_type, type_str, target, true, None)
    }

    /// `add_accessor` 的简写：使用预计算 bounds（对应 Python 的 `bounds=(lo, hi)`）。
    pub fn add_accessor_with_bounds<T: AccessorValue>(
        &mut self,
        values: &[T],
        comp_type: u32,
        type_str: &str,
        target: impl Into<Option<u32>>,
        lo: &[f64],
        hi: &[f64],
    ) -> usize {
        self.add_accessor(values, comp_type, type_str, target, true, Some((lo, hi)))
    }

    /// `add_accessor` 的简写：不写 min/max（对应 Python 的 `minmax=False`）。
    pub fn add_accessor_no_minmax<T: AccessorValue>(
        &mut self,
        values: &[T],
        comp_type: u32,
        type_str: &str,
        target: impl Into<Option<u32>>,
    ) -> usize {
        self.add_accessor(values, comp_type, type_str, target, false, None)
    }

    /// 追加一个稀疏 FLOAT accessor，返回 accessor 序号。
    ///
    /// 对应 Python 的 `add_sparse_accessor(count, indices, values, type_str)`：
    /// 没有列出的元素一律为 0。`indices` 是非零元素的下标（升序），`values` 是对应的
    /// 展平值。glTF 要求 `sparse.count >= 1`，所以 `indices` 为空时写入 1 个值为 0 的
    /// 元素（全零 target）。`min`/`max` 按「包含隐式 0 的全集」计算。
    ///
    /// `indices` 传空切片时无法推断元素类型，可以直接用
    /// [`GlbBuilder::add_zero_sparse_accessor`]。
    pub fn add_sparse_accessor<I: AccessorValue, T: AccessorValue>(
        &mut self,
        count: usize,
        indices: &[I],
        values: &[T],
        type_str: &str,
    ) -> usize {
        let n = type_count(type_str).unwrap_or_else(|| panic!("未知的 accessor 类型：{type_str}"));
        let (idx_bytes, val_bytes, lo, hi, sparse_count) = if indices.is_empty() {
            // 全零 target：至少写一项（下标 0，值全 0），与 Python 的 [0] / [0.0] * n 一致。
            let mut ib = Vec::with_capacity(4);
            ib.extend_from_slice(&0u32.to_le_bytes());
            let mut vb = Vec::with_capacity(4 * n);
            for _ in 0..n {
                vb.extend_from_slice(&0.0f32.to_le_bytes());
            }
            (ib, vb, vec![0.0f64; n], vec![0.0f64; n], 1usize)
        } else {
            let mut ib = Vec::with_capacity(indices.len() * 4);
            for &v in indices {
                let x = checked_integer(v, 0, u32::MAX as i64, "稀疏 accessor 下标");
                ib.extend_from_slice(&(x as u32).to_le_bytes());
            }
            let mut vb = Vec::with_capacity(values.len() * 4);
            for &v in values {
                vb.extend_from_slice(&(v.to_f64() as f32).to_le_bytes());
            }
            let mut lo = Vec::with_capacity(n);
            let mut hi = Vec::with_capacity(n);
            for k in 0..n {
                // Python 的 min(values[k::n]) 在 values 为空或不够一组时会抛 ValueError。
                assert!(
                    k < values.len(),
                    "稀疏 accessor 的 values 为空或长度不足一个元素"
                );
                let mut mn = values[k].to_f64();
                let mut mx = mn;
                let mut idx = k + n;
                while idx < values.len() {
                    let x = values[idx].to_f64();
                    if x < mn {
                        mn = x;
                    }
                    if x > mx {
                        mx = x;
                    }
                    idx += n;
                }
                lo.push(if mn < 0.0 { mn } else { 0.0 });
                hi.push(if mx > 0.0 { mx } else { 0.0 });
            }
            (ib, vb, lo, hi, indices.len())
        };

        let ib = self.add_bytes(idx_bytes.as_slice(), None);
        let vb = self.add_bytes(val_bytes.as_slice(), None);
        let min_json = Value::Array(lo.iter().map(|&x| finite_number(x)).collect());
        let max_json = Value::Array(hi.iter().map(|&x| finite_number(x)).collect());

        let mut indices_obj = Map::new();
        indices_obj.insert("bufferView".into(), Value::from(ib as u64));
        indices_obj.insert("componentType".into(), Value::from(UNSIGNED_INT));
        let mut values_obj = Map::new();
        values_obj.insert("bufferView".into(), Value::from(vb as u64));
        let mut sparse = Map::new();
        sparse.insert("count".into(), Value::from(sparse_count as u64));
        sparse.insert("indices".into(), Value::Object(indices_obj));
        sparse.insert("values".into(), Value::Object(values_obj));

        let mut acc = Map::new();
        acc.insert("componentType".into(), Value::from(FLOAT));
        acc.insert("count".into(), Value::from(count as u64));
        acc.insert("type".into(), Value::from(type_str));
        acc.insert("min".into(), min_json);
        acc.insert("max".into(), max_json);
        acc.insert("sparse".into(), Value::Object(sparse));
        self.accessors.push(Value::Object(acc));
        self.accessors.len() - 1
    }

    /// 追加一个全零的稀疏 FLOAT accessor。
    ///
    /// 对应 Python 的 `add_sparse_accessor(count, [], [], type_str)`：避免空切片在
    /// Rust 里推断不出元素类型的麻烦。
    pub fn add_zero_sparse_accessor(&mut self, count: usize, type_str: &str) -> usize {
        self.add_sparse_accessor::<u32, f32>(count, &[], &[], type_str)
    }

    /// 追加一张内嵌图片（字节写入 BIN，登记 `bufferView` + `mimeType`），返回图片序号。
    pub fn add_image(&mut self, data: impl AsRef<[u8]>, mime: &str) -> usize {
        let bv = self.add_bytes(data, None);
        let mut img = Map::new();
        img.insert("bufferView".into(), Value::from(bv as u64));
        img.insert("mimeType".into(), Value::from(mime));
        self.images.push(Value::Object(img));
        self.images.len() - 1
    }

    /// 追加一个使用默认 sampler（0 号）的 texture，返回 texture 序号。
    ///
    /// 对应 Python 的 `add_texture(image_index)`。
    pub fn add_texture(&mut self, image_index: usize) -> usize {
        self.add_texture_with_sampler(image_index, 0)
    }

    /// 追加一个指定 sampler 的 texture，对应 Python 的 `add_texture(image_index, sampler)`。
    pub fn add_texture_with_sampler(&mut self, image_index: usize, sampler: usize) -> usize {
        let mut tex = Map::new();
        tex.insert("sampler".into(), Value::from(sampler as u64));
        tex.insert("source".into(), Value::from(image_index as u64));
        self.textures.push(Value::Object(tex));
        self.textures.len() - 1
    }
}

/// 默认 sampler：线性过滤、重复寻址（对应 Python 的 `default_sampler()`）。
pub fn default_sampler() -> Value {
    let mut m = Map::new();
    m.insert("magFilter".into(), Value::from(9729u32));
    m.insert("minFilter".into(), Value::from(9987u32));
    m.insert("wrapS".into(), Value::from(10497u32));
    m.insert("wrapT".into(), Value::from(10497u32));
    Value::Object(m)
}

/// [`write_glb`] 的二进制负载来源：单块字节（`bytes` / `bytearray` / `memoryview`）
/// 或分片列表都行，与 Python 版一样按顺序直接写盘，不做整块拷贝。
pub trait BinPayload {
    /// 负载总字节数（不含末尾 4 字节对齐填充）。
    fn bin_len(&self) -> usize;
    /// 把负载顺序写入 `w`（不含末尾对齐填充）。
    fn write_bin(&self, w: &mut dyn Write) -> io::Result<()>;
}

impl BinPayload for [u8] {
    fn bin_len(&self) -> usize {
        self.len()
    }
    fn write_bin(&self, w: &mut dyn Write) -> io::Result<()> {
        w.write_all(self)
    }
}

impl BinPayload for Vec<u8> {
    fn bin_len(&self) -> usize {
        self.len()
    }
    fn write_bin(&self, w: &mut dyn Write) -> io::Result<()> {
        w.write_all(self)
    }
}

impl BinPayload for [Vec<u8>] {
    fn bin_len(&self) -> usize {
        self.iter().map(Vec::len).sum()
    }
    fn write_bin(&self, w: &mut dyn Write) -> io::Result<()> {
        for c in self {
            if !c.is_empty() {
                w.write_all(c)?;
            }
        }
        Ok(())
    }
}

impl BinPayload for Vec<Vec<u8>> {
    fn bin_len(&self) -> usize {
        self.as_slice().bin_len()
    }
    fn write_bin(&self, w: &mut dyn Write) -> io::Result<()> {
        self.as_slice().write_bin(w)
    }
}

impl BinPayload for GlbBuilder {
    fn bin_len(&self) -> usize {
        self.bin_len
    }
    fn write_bin(&self, w: &mut dyn Write) -> io::Result<()> {
        self.chunks.as_slice().write_bin(w)
    }
}

/// 把 glTF JSON 与 BIN 负载打包成 GLB / VRM 文件，返回文件总字节数。
///
/// 对应 Python 的 `write_glb(gltf, bin_bytes, path)`：JSON 使用紧凑分隔符、
/// 非 ASCII 字符不转义，补齐到 4 字节时 JSON chunk 补空格、BIN chunk 补零；
/// `bin_bytes` 为空时不写 BIN chunk。
///
/// `bin_bytes` 可以是 `&[u8]`、`&Vec<u8>`、`&Vec<Vec<u8>>` 或 `&GlbBuilder`。
pub fn write_glb<B: BinPayload + ?Sized>(
    gltf: &Value,
    bin_bytes: &B,
    path: impl AsRef<Path>,
) -> Result<usize, VrmIoError> {
    let path = path.as_ref();
    let mut js = serde_json::to_vec(gltf)?;
    let json_pad = (4 - js.len() % 4) % 4;
    js.resize(js.len() + json_pad, b' ');
    let n = bin_bytes.bin_len();
    let pad = (4 - n % 4) % 4;
    let total = 12 + 8 + js.len() + if n > 0 { 8 + n + pad } else { 0 };
    let total_u32 = u32::try_from(total)
        .map_err(|_| VrmIoError::Format("GLB 总长度超出 32 位字段范围".into()))?;
    let json_len = u32::try_from(js.len())
        .map_err(|_| VrmIoError::Format("GLB JSON chunk 超出 32 位长度范围".into()))?;

    let mut f = BufWriter::new(File::create(path)?);
    f.write_all(&GLB_MAGIC.to_le_bytes())?;
    f.write_all(&2u32.to_le_bytes())?;
    f.write_all(&total_u32.to_le_bytes())?;
    f.write_all(&json_len.to_le_bytes())?;
    f.write_all(&CHUNK_JSON.to_le_bytes())?;
    f.write_all(&js)?;
    if n > 0 {
        let bin_chunk_len = u32::try_from(n + pad)
            .map_err(|_| VrmIoError::Format("GLB BIN chunk 超出 32 位长度范围".into()))?;
        f.write_all(&bin_chunk_len.to_le_bytes())?;
        f.write_all(&CHUNK_BIN.to_le_bytes())?;
        bin_bytes.write_bin(&mut f)?;
        if pad > 0 {
            f.write_all(&vec![0u8; pad])?;
        }
    }
    f.flush()?;
    Ok(total)
}

/// 从字节切片读一个小端 u32（调用方保证长度足够）。
fn le_u32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

/// 读满 `buf` 或遇到 EOF，返回实际读到的字节数（对应 Python `f.read(n)` 的“最多 n 字节”语义）。
fn read_up_to<R: Read + ?Sized>(r: &mut R, buf: &mut [u8]) -> io::Result<usize> {
    let mut got = 0usize;
    while got < buf.len() {
        match r.read(&mut buf[got..]) {
            Ok(0) => break,
            Ok(n) => got += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(got)
}

/// 构造“不是 GLB/VRM 文件”的格式错误（与 Python 版的报错文字一致）。
fn not_glb(path: &Path) -> VrmIoError {
    VrmIoError::Format(format!("不是 GLB/VRM 文件：{}", path.display()))
}

/// 只读 GLB / VRM 的 JSON chunk（跳过几十 MB 的 BIN 负载），供元数据查询使用。
///
/// 对应 Python 的 `read_glb_json(path)`：只扫描 chunk 头，遇到 BIN chunk 直接
/// `seek` 跳过，不把 BIN 负载读进内存。
pub fn read_glb_json(path: impl AsRef<Path>) -> Result<Value, VrmIoError> {
    let path = path.as_ref();
    let mut f = File::open(path)?;
    let mut hdr = [0u8; 12];
    if read_up_to(&mut f, &mut hdr)? < 12 || le_u32(&hdr[0..4]) != GLB_MAGIC {
        return Err(not_glb(path));
    }
    let total = le_u32(&hdr[8..12]) as u64;
    if total < 20 {
        return Err(not_glb(path));
    }
    let mut pos = 12u64;
    while pos + 8 <= total {
        let mut ch = [0u8; 8];
        if read_up_to(&mut f, &mut ch)? < 8 {
            break;
        }
        let clen = le_u32(&ch[0..4]) as u64;
        let ctype = le_u32(&ch[4..8]);
        pos += 8;
        if pos + clen > total {
            break;
        }
        if ctype == CHUNK_JSON {
            let mut chunk = vec![0u8; clen as usize];
            if read_up_to(&mut f, &mut chunk)? < chunk.len() {
                break;
            }
            return Ok(serde_json::from_slice(&chunk)?);
        }
        f.seek(SeekFrom::Current(clen as i64))?;
        pos += clen;
    }
    Err(VrmIoError::Format("GLB 里没有 JSON chunk".into()))
}

/// 拆开 `.vrm` / `.glb`，返回 `(glTF JSON, BIN chunk 字节)`。
///
/// 对应 Python 的 `read_glb(path)`：BIN 返回值是 BIN chunk 的完整负载（包含末尾对齐
/// 填充的零字节）。`write_glb` 写出的内容可以原样再传回去。
pub fn read_glb(path: impl AsRef<Path>) -> Result<(Value, Vec<u8>), VrmIoError> {
    let path = path.as_ref();
    let d = std::fs::read(path)?;
    if d.len() < 20 || le_u32(&d[0..4]) != GLB_MAGIC {
        return Err(not_glb(path));
    }
    let total = le_u32(&d[8..12]) as usize;
    let mut js: Option<Value> = None;
    let mut bin_data: Vec<u8> = Vec::new();
    let mut p = 12usize;
    let limit = d.len().min(total);
    while p + 8 <= limit {
        let clen = le_u32(&d[p..p + 4]) as usize;
        let ctype = le_u32(&d[p + 4..p + 8]);
        p += 8;
        let end = p.saturating_add(clen);
        let chunk = &d[p..end.min(d.len())];
        p = end;
        if ctype == CHUNK_JSON {
            js = Some(serde_json::from_slice(chunk)?);
        } else if ctype == CHUNK_BIN {
            bin_data = chunk.to_vec();
        }
    }
    let js = js.ok_or_else(|| VrmIoError::Format("GLB 里没有 JSON chunk".into()))?;
    Ok((js, bin_data))
}

/// 把小的 JSON 数值转成 usize，不是非负整数时返回 `None`。
fn value_usize(v: &Value) -> Option<usize> {
    v.as_u64().and_then(|n| usize::try_from(n).ok())
}

/// 读对象里的可选偏移字段：缺失或 null 视为 0，其它非负整数取值。
fn optional_offset(obj: &Value, key: &str) -> Result<usize, VrmIoError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(0),
        Some(v) => {
            value_usize(v).ok_or_else(|| VrmIoError::Format(format!("字段 {key} 不是非负整数")))
        }
    }
}

/// 按序号取 bufferView 对象。
fn buffer_view_at<'a>(gltf: &'a Value, index: &Value) -> Result<&'a Value, VrmIoError> {
    let i = value_usize(index)
        .ok_or_else(|| VrmIoError::Format(format!("bufferView 序号不是非负整数：{index}")))?;
    gltf.get("bufferViews")
        .and_then(|v| v.get(i))
        .ok_or_else(|| VrmIoError::Format(format!("bufferViews[{i}] 不存在")))
}

/// 从 BIN 中截取 `[off, off+len)`，越界时返回格式错误。
fn bin_slice(bin: &[u8], off: usize, len: usize) -> Result<&[u8], VrmIoError> {
    let end = off
        .checked_add(len)
        .ok_or_else(|| VrmIoError::Format(format!("accessor 偏移溢出：{off}+{len}")))?;
    bin.get(off..end).ok_or_else(|| {
        VrmIoError::Format(format!(
            "accessor 读取越界：偏移 {off}，长度 {len}，BIN 长度 {}",
            bin.len()
        ))
    })
}

/// 从 BIN 里读一个标量并转成 f64（所有受支持的 glTF 分量类型都能被 f64 精确表示）。
fn read_component(bin: &[u8], comp_type: u32, off: usize) -> Result<f64, VrmIoError> {
    let size = component_size(comp_type)
        .ok_or_else(|| VrmIoError::Format(format!("未知的 accessor componentType：{comp_type}")))?;
    let b = bin_slice(bin, off, size)?;
    Ok(match comp_type {
        FLOAT => f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
        UNSIGNED_BYTE => b[0] as f64,
        SHORT => i16::from_le_bytes([b[0], b[1]]) as f64,
        UNSIGNED_SHORT => u16::from_le_bytes([b[0], b[1]]) as f64,
        UNSIGNED_INT => u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
        _ => unreachable!(),
    })
}

/// 把 accessor 读成展平的数值列表，支持稀疏存储。
///
/// 对应 Python 的 `read_accessor(gltf, bin_data, index)`：普通 accessor 与稀疏 accessor
/// 都返回同样长度的扁平列表（稀疏 accessor 未列出的分量补 0）。所有分量值都无损转成
/// `f64`；需要特定类型可用 [`read_accessor_f32`]、[`read_accessor_u32`] 等。
pub fn read_accessor(gltf: &Value, bin_data: &[u8], index: usize) -> Result<Vec<f64>, VrmIoError> {
    accessor_sparse(gltf, bin_data, index)
}

/// 读取 accessor，按 `sparse` 叠加稀疏修改（返回展平的数值列表）。
///
/// 对应 Python 的 `accessor_sparse(gltf, bin_data, index)`。注意 Python 版的
/// docstring 写着返回 `(values, sparse_pairs)`，但实现只返回展平列表 —— 这里以实际
/// 行为为准。
pub fn accessor_sparse(
    gltf: &Value,
    bin_data: &[u8],
    index: usize,
) -> Result<Vec<f64>, VrmIoError> {
    let acc = gltf
        .get("accessors")
        .and_then(|a| a.get(index))
        .ok_or_else(|| VrmIoError::Format(format!("accessors[{index}] 不存在")))?;
    let type_str = acc
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| VrmIoError::Format(format!("accessors[{index}].type 缺失或不是字符串")))?;
    let n = type_count(type_str)
        .ok_or_else(|| VrmIoError::Format(format!("未知的 accessor 类型：{type_str}")))?;
    let count = acc.get("count").and_then(value_usize).ok_or_else(|| {
        VrmIoError::Format(format!("accessors[{index}].count 缺失或不是非负整数"))
    })?;
    let comp = acc
        .get("componentType")
        .and_then(Value::as_u64)
        .and_then(|c| u32::try_from(c).ok())
        .ok_or_else(|| {
            VrmIoError::Format(format!(
                "accessors[{index}].componentType 缺失或不是非负整数"
            ))
        })?;
    let size = component_size(comp)
        .ok_or_else(|| VrmIoError::Format(format!("未知的 accessor componentType：{comp}")))?;
    let total = count
        .checked_mul(n)
        .ok_or_else(|| VrmIoError::Format("accessor 元素总数溢出".into()))?;
    let mut out = vec![0.0f64; total];

    if let Some(bv_value) = acc.get("bufferView") {
        if !bv_value.is_null() {
            let bv = buffer_view_at(gltf, bv_value)?;
            let bv_off = optional_offset(bv, "byteOffset")?;
            let acc_off = optional_offset(acc, "byteOffset")?;
            let off = bv_off
                .checked_add(acc_off)
                .ok_or_else(|| VrmIoError::Format("accessor 偏移溢出".into()))?;
            let default_stride = size * n;
            // Python 写的是 bv.get("byteStride") or (size * n)，0 也回落到紧凑步长。
            let stride = match bv.get("byteStride") {
                None | Some(Value::Null) => default_stride,
                Some(v) => match value_usize(v) {
                    Some(s) if s != 0 => s,
                    Some(_) => default_stride,
                    None => {
                        return Err(VrmIoError::Format(
                            "bufferView.byteStride 不是非负整数".into(),
                        ))
                    }
                },
            };
            for i in 0..count {
                let base = i
                    .checked_mul(stride)
                    .and_then(|x| off.checked_add(x))
                    .ok_or_else(|| VrmIoError::Format("accessor 偏移溢出".into()))?;
                for k in 0..n {
                    let p = k
                        .checked_mul(size)
                        .and_then(|x| base.checked_add(x))
                        .ok_or_else(|| VrmIoError::Format("accessor 偏移溢出".into()))?;
                    out[i * n + k] = read_component(bin_data, comp, p)?;
                }
            }
        }
    }

    if let Some(sp) = acc.get("sparse") {
        // Python 的 if sp: 只对非空 dict 生效。
        if let Some(sp_obj) = sp.as_object() {
            if !sp_obj.is_empty() {
                let icount = sp
                    .get("count")
                    .and_then(value_usize)
                    .ok_or_else(|| VrmIoError::Format("sparse.count 缺失或不是非负整数".into()))?;
                let indices = sp
                    .get("indices")
                    .ok_or_else(|| VrmIoError::Format("sparse.indices 缺失".into()))?;
                let values = sp
                    .get("values")
                    .ok_or_else(|| VrmIoError::Format("sparse.values 缺失".into()))?;
                let ibv_index = indices
                    .get("bufferView")
                    .ok_or_else(|| VrmIoError::Format("sparse.indices.bufferView 缺失".into()))?;
                let ibv = buffer_view_at(gltf, ibv_index)?;
                let icomp = indices
                    .get("componentType")
                    .and_then(Value::as_u64)
                    .and_then(|c| u32::try_from(c).ok())
                    .ok_or_else(|| {
                        VrmIoError::Format("sparse.indices.componentType 缺失或不是非负整数".into())
                    })?;
                let isize = component_size(icomp).ok_or_else(|| {
                    VrmIoError::Format(format!("未知的 sparse indices componentType：{icomp}"))
                })?;
                let ioff = optional_offset(ibv, "byteOffset")?
                    .checked_add(optional_offset(indices, "byteOffset")?)
                    .ok_or_else(|| VrmIoError::Format("稀疏 accessor 偏移溢出".into()))?;
                let vbv_index = values
                    .get("bufferView")
                    .ok_or_else(|| VrmIoError::Format("sparse.values.bufferView 缺失".into()))?;
                let vbv = buffer_view_at(gltf, vbv_index)?;
                let voff = optional_offset(vbv, "byteOffset")?
                    .checked_add(optional_offset(values, "byteOffset")?)
                    .ok_or_else(|| VrmIoError::Format("稀疏 accessor 偏移溢出".into()))?;

                for i in 0..icount {
                    let ipos = i
                        .checked_mul(isize)
                        .and_then(|x| ioff.checked_add(x))
                        .ok_or_else(|| VrmIoError::Format("稀疏 accessor 下标偏移溢出".into()))?;
                    let vi_f = read_component(bin_data, icomp, ipos)?;
                    if !(vi_f >= 0.0) || vi_f.fract() != 0.0 || vi_f > usize::MAX as f64 {
                        return Err(VrmIoError::Format(format!(
                            "稀疏 accessor 下标不是非负整数：{vi_f}"
                        )));
                    }
                    let vi = vi_f as usize;
                    for k in 0..n {
                        let out_pos = vi
                            .checked_mul(n)
                            .and_then(|x| x.checked_add(k))
                            .ok_or_else(|| VrmIoError::Format("稀疏 accessor 下标溢出".into()))?;
                        if out_pos >= out.len() {
                            return Err(VrmIoError::Format(format!(
                                "稀疏 accessor 下标越界：{vi}（count={count}）"
                            )));
                        }
                        let vpos = i
                            .checked_mul(n)
                            .and_then(|x| x.checked_add(k))
                            .and_then(|x| x.checked_mul(size))
                            .and_then(|x| voff.checked_add(x))
                            .ok_or_else(|| VrmIoError::Format("稀疏 accessor 值偏移溢出".into()))?;
                        out[out_pos] = read_component(bin_data, comp, vpos)?;
                    }
                }
            }
        }
    }

    Ok(out)
}

/// 把 accessor 读成 `Vec<f32>`（FLOAT accessor 的便捷入口）。
pub fn read_accessor_f32(
    gltf: &Value,
    bin_data: &[u8],
    index: usize,
) -> Result<Vec<f32>, VrmIoError> {
    Ok(read_accessor(gltf, bin_data, index)?
        .into_iter()
        .map(|x| x as f32)
        .collect())
}

/// 把 accessor 读成 `Vec<u8>`（UNSIGNED_BYTE accessor 的便捷入口）。
pub fn read_accessor_u8(
    gltf: &Value,
    bin_data: &[u8],
    index: usize,
) -> Result<Vec<u8>, VrmIoError> {
    Ok(read_accessor(gltf, bin_data, index)?
        .into_iter()
        .map(|x| x as u8)
        .collect())
}

/// 把 accessor 读成 `Vec<i16>`（SHORT accessor 的便捷入口）。
pub fn read_accessor_i16(
    gltf: &Value,
    bin_data: &[u8],
    index: usize,
) -> Result<Vec<i16>, VrmIoError> {
    Ok(read_accessor(gltf, bin_data, index)?
        .into_iter()
        .map(|x| x as i16)
        .collect())
}

/// 把 accessor 读成 `Vec<u16>`（UNSIGNED_SHORT accessor 的便捷入口）。
pub fn read_accessor_u16(
    gltf: &Value,
    bin_data: &[u8],
    index: usize,
) -> Result<Vec<u16>, VrmIoError> {
    Ok(read_accessor(gltf, bin_data, index)?
        .into_iter()
        .map(|x| x as u16)
        .collect())
}

/// 把 accessor 读成 `Vec<u32>`（UNSIGNED_INT accessor 的便捷入口，索引读取常用）。
pub fn read_accessor_u32(
    gltf: &Value,
    bin_data: &[u8],
    index: usize,
) -> Result<Vec<u32>, VrmIoError> {
    Ok(read_accessor(gltf, bin_data, index)?
        .into_iter()
        .map(|x| x as u32)
        .collect())
}

/// 取节点的 TRS 数值数组：字段缺失或为空数组时用默认值（对应 Python 的 `nd.get(k) or 默认`）。
fn node_numbers(nd: &Value, key: &str, default: &[f64]) -> Vec<f64> {
    match nd.get(key) {
        Some(Value::Array(a)) if !a.is_empty() => a
            .iter()
            .map(|v| v.as_f64().unwrap_or_else(|| panic!("node.{key} 含非数值")))
            .collect(),
        _ => default.to_vec(),
    }
}

/// 计算一个节点的局部矩阵（列主序 4x4，与 Python 版 `local` 的公式逐项一致）。
fn local_matrix(nd: &Value) -> [f64; 16] {
    if let Some(m) = nd.get("matrix").and_then(Value::as_array) {
        let mut out = [0.0f64; 16];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = m
                .get(i)
                .and_then(Value::as_f64)
                .unwrap_or_else(|| panic!("node.matrix 长度不足 16 或含非数值"));
        }
        return out;
    }
    let t = node_numbers(nd, "translation", &[0.0, 0.0, 0.0]);
    let r = node_numbers(nd, "rotation", &[0.0, 0.0, 0.0, 1.0]);
    let s = node_numbers(nd, "scale", &[1.0, 1.0, 1.0]);
    let (x, y, z, w) = (r[0], r[1], r[2], r[3]);
    let (x2, y2, z2) = (x + x, y + y, z + z);
    let (xx, xy, xz) = (x * x2, x * y2, x * z2);
    let (yy, yz, zz) = (y * y2, y * z2, z * z2);
    let (wx, wy, wz) = (w * x2, w * y2, w * z2);
    // 列主序，逐项保持与 Python 版相同的运算顺序，浮点舍入结果才能对齐。
    [
        s[0] * (1.0 - (yy + zz)),
        s[0] * (xy + wz),
        s[0] * (xz - wy),
        0.0,
        s[1] * (xy - wz),
        s[1] * (1.0 - (xx + zz)),
        s[1] * (yz + wx),
        0.0,
        s[2] * (xz + wy),
        s[2] * (yz - wx),
        s[2] * (1.0 - (xx + yy)),
        0.0,
        t[0],
        t[1],
        t[2],
        1.0,
    ]
}

/// 列主序 4x4 矩阵乘法（与 Python 版 `mul` 的运算顺序一致）。
fn mul_matrix(a: &[f64; 16], b: &[f64; 16]) -> [f64; 16] {
    let mut o = [0.0f64; 16];
    for c in 0..4 {
        for r in 0..4 {
            o[c * 4 + r] = a[r] * b[c * 4]
                + a[4 + r] * b[c * 4 + 1]
                + a[8 + r] * b[c * 4 + 2]
                + a[12 + r] * b[c * 4 + 3];
        }
    }
    o
}

/// 返回每个 node 的世界矩阵（列主序 4x4，`Vec<[f64; 16]>`）。
///
/// 对应 Python 的 `node_world_matrices(gltf)`：按节点深度（到根的层数）稳定排序，
/// 逐层把局部矩阵乘到父节点的世界矩阵上。没有 `nodes` 时返回空列表。
pub fn node_world_matrices(gltf: &Value) -> Vec<[f64; 16]> {
    let nodes: &[Value] = match gltf.get("nodes").and_then(Value::as_array) {
        Some(a) => a.as_slice(),
        None => &[],
    };
    let n = nodes.len();
    let mut parent = vec![-1i64; n];
    for (i, nd) in nodes.iter().enumerate() {
        if let Some(children) = nd.get("children").and_then(Value::as_array) {
            for c in children {
                if let Some(c) = c.as_i64() {
                    if c >= 0 && (c as usize) < n {
                        parent[c as usize] = i as i64;
                    }
                }
            }
        }
    }

    let mut depth = vec![0usize; n];
    for i in 0..n {
        let mut d = 0usize;
        let mut cur = i;
        // 正常 glTF 的父子关系无环；加深度上限防止畸形文件把循环变成死循环。
        while parent[cur] >= 0 && d <= n {
            d += 1;
            cur = parent[cur] as usize;
        }
        depth[i] = d;
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| depth[i]);
    let mut world: Vec<Option<[f64; 16]>> = vec![None; n];
    for i in order {
        let loc = local_matrix(&nodes[i]);
        let p = parent[i];
        let m = if p >= 0 {
            let p = p as usize;
            match world[p] {
                Some(parent_world) => mul_matrix(&parent_world, &loc),
                None => loc,
            }
        } else {
            loc
        };
        world[i] = Some(m);
    }
    world.into_iter().map(|m| m.unwrap_or([0.0; 16])).collect()
}

/// 取列主序 4x4 矩阵的平移分量 `(m[12], m[13], m[14])`。
pub fn world_translation(m: &[f64]) -> (f64, f64, f64) {
    (m[12], m[13], m[14])
}
