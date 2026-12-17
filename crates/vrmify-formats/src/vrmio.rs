//! GLB / glTF 容器与访问器工具 —— 移植自 `formats/vrmio.py` 第 1–348 行。
//!
//! 提供与 Python 版一一对应的 [`GlbBuilder`]、[`default_sampler`]、[`write_glb`]、
//! [`read_glb_json`]、[`read_glb`]、[`read_accessor`]、[`accessor_sparse`]、
//! [`node_world_matrices`] 和 [`world_translation`]。
//!
//! 本模块还包含 `vrmio.py` 后半的图片编解码入口（`decode_image`、`decode_rgba`、
//! `png_alpha_stats`、`encode_png`、`TextureFinder`、`load_texture`、`save_image`
//! 等）；PNG / TGA 的纯标准库编解码与去 alpha 工具在 [`crate::imgio`]。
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

// ----------------------------------------------------------------- 图片 --
// 以下移植 `formats/vrmio.py` 第 349 行之后的图片编解码；PNG / TGA 的纯标准库
// 路径在 `crate::imgio`，这里保留与 Python 相同的入口名。

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;

use crate::imgio;
use image::{DynamicImage, ImageFormat};

pub use crate::imgio::AlphaStats;

/// `decode_rgba` 的默认像素上限（4 << 20），与 Python 默认参数一致。
pub const DEFAULT_MAX_PIXELS: usize = 4 << 20;

/// 每像素 RGBA 四元组，对应 Python `decode_rgba` 行里的 `(r, g, b, a)` 元组。
pub type Rgba = [u8; 4];

/// 编码 8 位 RGBA PNG；`rows_rgba` 每项是一行 `width * 4` 字节。
///
/// 对应 Python `vrmio.encode_png(width, height, rows_rgba)`。
pub fn encode_png<S: AsRef<[u8]>>(width: u32, height: u32, rows_rgba: &[S]) -> Vec<u8> {
    imgio::encode_png_rgba_rows(width, height, rows_rgba)
}

/// 编码 8 位 RGB PNG；`rows_rgb` 每项是一行 `width * 3` 字节。
pub fn encode_png_rgb<S: AsRef<[u8]>>(width: u32, height: u32, rows_rgb: &[S]) -> Vec<u8> {
    imgio::encode_png_rows(width, height, 2, rows_rgb.iter().map(|r| r.as_ref()))
}

/// 把连续的 RGBA 像素（自上而下、每像素 4 字节）编码成 PNG。
pub fn png_from_rgba(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    imgio::encode_png_flat(width, height, 6, rgba)
}

/// 把连续的 RGB 像素（自上而下、每像素 3 字节）编码成 PNG。
pub fn png_from_rgb(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
    imgio::encode_png_flat(width, height, 2, rgb)
}

/// 解析 BMP 文件头中后面要用到的字段；数据不够时返回 `None`。
#[derive(Debug, Clone, Copy)]
struct BmpHeader {
    off: usize,
    dib: u32,
    width: i32,
    height: i32,
    bpp: u16,
    comp: u32,
}

/// 读取 BMP 文件头字段（只做边界检查，不负责校验像素数据长度）。
fn parse_bmp_header(data: &[u8]) -> Option<BmpHeader> {
    if data.len() < 34 || &data[..2] != b"BM" {
        return None;
    }
    let off = u32::from_le_bytes([data[10], data[11], data[12], data[13]]) as usize;
    let dib = u32::from_le_bytes([data[14], data[15], data[16], data[17]]);
    let width = i32::from_le_bytes([data[18], data[19], data[20], data[21]]);
    let height = i32::from_le_bytes([data[22], data[23], data[24], data[25]]);
    let bpp = u16::from_le_bytes([data[28], data[29]]);
    let comp = u32::from_le_bytes([data[30], data[31], data[32], data[33]]);
    Some(BmpHeader {
        off,
        dib,
        width,
        height,
        bpp,
        comp,
    })
}

/// 纯标准库 BMP 解码（对应 `_decode_bmp`）：只认 24 / 32 位未压缩 / BI_BITFIELDS。
///
/// 输出 PNG 字节；不支持的 BMP（调色板、灰度、16 位、RLE 等）返回 `None`。
pub fn decode_bmp_pure(data: &[u8]) -> Option<Vec<u8>> {
    if data.len() < 2 || &data[..2] != b"BM" {
        return None;
    }
    let hdr = parse_bmp_header(data)?;
    if hdr.dib < 40 || !matches!(hdr.bpp, 24 | 32) || !matches!(hdr.comp, 0 | 3) {
        return None;
    }
    if hdr.width < 0 {
        return None;
    }
    let w = hdr.width as usize;
    let h = (hdr.height as i64).unsigned_abs() as usize;
    let flip = hdr.height > 0;
    let bits = hdr.bpp as usize;
    let bytes = bits / 8;
    let stride = w.checked_mul(bits)?.checked_add(31)? / 32 * 4;
    let npix = w.checked_mul(h)?;
    if w > 0 && h > 0 {
        // 先按文件头确认像素数据足够，避免恶意的大尺寸头在小文件上直接分配巨量内存。
        let last_row = (h - 1).checked_mul(stride)?;
        let need_end = hdr
            .off
            .checked_add(last_row)?
            .checked_add(w.checked_mul(bytes)?)?;
        if need_end > data.len() {
            return None;
        }
    }
    let mut pix = vec![0u8; npix.checked_mul(4)?];
    for y in 0..h {
        let sy = if flip { h - 1 - y } else { y };
        let row_start = hdr.off.checked_add(sy.checked_mul(stride)?)?;
        let row_end = row_start.checked_add(w.checked_mul(bytes)?)?;
        if w > 0 && row_end > data.len() {
            return None;
        }
        let row = data.get(row_start..row_end)?;
        for x in 0..w {
            let o = (y * w + x) * 4;
            if bits == 24 {
                let base = x * bytes;
                pix[o] = row[base + 2];
                pix[o + 1] = row[base + 1];
                pix[o + 2] = row[base];
                pix[o + 3] = 255;
            } else {
                let base = x * bytes;
                pix[o] = row[base + 2];
                pix[o + 1] = row[base + 1];
                pix[o + 2] = row[base];
                pix[o + 3] = row[base + 3];
            }
        }
    }
    Some(png_from_rgba(hdr.width as u32, h as u32, &pix))
}

/// 24 / 32 位 BMP 的 `_bmp_pil` / `_bmp_pil` 风格原始 RGBA 解码结果。
struct RawBmp {
    width: u32,
    height: u32,
    rgba: Vec<u8>,
    is_32: bool,
}

/// 按 Python `_bmp_pil` 的语义解 24 / 32 位 BMP（保留第 4 字节作 alpha）。
///
/// 调用前需确认文件头满足 `dib >= 40 && bpp in (24, 32) && comp in (0, 3)`；
/// 尺寸非法或数据不够时返回 `None`。
fn decode_bmp_raw(data: &[u8]) -> Option<RawBmp> {
    let hdr = parse_bmp_header(data)?;
    if hdr.width <= 0 || hdr.height == 0 {
        return None;
    }
    let w = hdr.width as usize;
    let h = (hdr.height as i64).unsigned_abs() as usize;
    let bits = hdr.bpp as usize;
    let bytes = bits / 8;
    let stride = w.checked_mul(bits)?.checked_add(31)? / 32 * 4;
    let size = stride.checked_mul(h)?;
    let end = hdr.off.checked_add(size)?;
    if end > data.len() {
        return None;
    }
    let flip = hdr.height > 0;
    let mut pix = vec![0u8; w.checked_mul(h)?.checked_mul(4)?];
    for y in 0..h {
        let sy = if flip { h - 1 - y } else { y };
        let row = &data[hdr.off + sy * stride..hdr.off + (sy + 1) * stride];
        for x in 0..w {
            let o = (y * w + x) * 4;
            if bits == 24 {
                let base = x * bytes;
                pix[o] = row[base + 2];
                pix[o + 1] = row[base + 1];
                pix[o + 2] = row[base];
                pix[o + 3] = 255;
            } else {
                let base = x * bytes;
                pix[o] = row[base + 2];
                pix[o + 1] = row[base + 1];
                pix[o + 2] = row[base];
                pix[o + 3] = row[base + 3];
            }
        }
    }
    Some(RawBmp {
        width: w as u32,
        height: h as u32,
        rgba: pix,
        is_32: bits == 32,
    })
}

/// 把动态图像按 Pillow `_decode_pil` 的规则转成 PNG（RGB 或 RGBA）。
fn dynamic_to_png_like_pillow(img: &DynamicImage) -> Vec<u8> {
    if img.color().has_alpha() {
        let rgba = img.to_rgba8();
        imgio::encode_png_flat(rgba.width(), rgba.height(), 6, rgba.as_raw())
    } else {
        let rgb = img.to_rgb8();
        imgio::encode_png_flat(rgb.width(), rgb.height(), 2, rgb.as_raw())
    }
}

/// 把动态图像转成连续的 RGBA 像素。
fn dynamic_to_rgba(img: DynamicImage) -> (u32, u32, Vec<u8>) {
    let rgba = img.to_rgba8();
    (rgba.width(), rgba.height(), rgba.into_raw())
}

/// 按 `_bmp_pil` / Pillow 分支处理 BMP → PNG。
fn decode_bmp_pillow_like(data: &[u8]) -> Option<Vec<u8>> {
    let hdr = parse_bmp_header(data)?;
    if hdr.dib >= 40 && matches!(hdr.bpp, 24 | 32) && matches!(hdr.comp, 0 | 3) {
        let raw = decode_bmp_raw(data)?;
        if raw.is_32 {
            Some(png_from_rgba(raw.width, raw.height, &raw.rgba))
        } else {
            let mut rgb = Vec::with_capacity((raw.width * raw.height * 3) as usize);
            for px in raw.rgba.chunks_exact(4) {
                rgb.extend_from_slice(&px[..3]);
            }
            Some(png_from_rgb(raw.width, raw.height, &rgb))
        }
    } else {
        let img = imgio::decode_dynamic(data, ImageFormat::Bmp)?;
        Some(dynamic_to_png_like_pillow(&img))
    }
}

/// 纯标准库 TGA 解码（对应 `_decode_tga`）：只认未压缩 / RLE 的 24 / 32 位真彩。
pub fn decode_tga_pure(data: &[u8]) -> Option<Vec<u8>> {
    if data.len() < 18 {
        return None;
    }
    let idlen = data[0] as usize;
    let img_type = data[2];
    let width = u16::from_le_bytes([data[12], data[13]]) as usize;
    let height = u16::from_le_bytes([data[14], data[15]]) as usize;
    let depth = data[16];
    let desc = data[17];
    if !matches!(img_type, 2 | 10) || !matches!(depth, 24 | 32) {
        return None;
    }
    let p0 = 18usize.checked_add(idlen)?;
    let bpp = depth as usize / 8;
    let npix = width.checked_mul(height)?;
    if img_type == 2 {
        let need = npix.checked_mul(bpp)?;
        if p0.checked_add(need)? > data.len() {
            return None;
        }
    } else if npix > 67_108_864 {
        // RLE 的尺寸上限取 8192×8192，防止畸形文件头导致不可控的内存分配。
        return None;
    }
    let mut pix = vec![0u8; npix.checked_mul(4)?];
    let top = desc & 0x20 != 0;
    if img_type == 2 {
        let need = npix.checked_mul(bpp)?;
        let end = p0.checked_add(need)?;
        if end > data.len() {
            return None;
        }
        for i in 0..npix {
            let base = p0 + i * bpp;
            let o = i * 4;
            pix[o] = data[base + 2];
            pix[o + 1] = data[base + 1];
            pix[o + 2] = data[base];
            pix[o + 3] = if bpp == 4 { data[base + 3] } else { 255 };
        }
    } else {
        let mut idx = 0usize;
        let mut p = p0;
        while idx < npix && p < data.len() {
            let rep = data[p];
            p += 1;
            let count = (rep & 0x7F) as usize + 1;
            if rep & 0x80 != 0 {
                if p + bpp > data.len() {
                    return None;
                }
                let px = &data[p..p + bpp];
                p += bpp;
                let (b, g, r) = (px[0], px[1], px[2]);
                let a = if bpp == 4 { px[3] } else { 255 };
                for _ in 0..count {
                    if idx >= npix {
                        break;
                    }
                    let o = idx * 4;
                    pix[o] = r;
                    pix[o + 1] = g;
                    pix[o + 2] = b;
                    pix[o + 3] = a;
                    idx += 1;
                }
            } else {
                for _ in 0..count {
                    if idx >= npix {
                        break;
                    }
                    if p + bpp > data.len() {
                        return None;
                    }
                    let px = &data[p..p + bpp];
                    p += bpp;
                    let o = idx * 4;
                    pix[o] = px[2];
                    pix[o + 1] = px[1];
                    pix[o + 2] = px[0];
                    pix[o + 3] = if bpp == 4 { px[3] } else { 255 };
                    idx += 1;
                }
            }
        }
    }
    if !top {
        // 底到顶存储：翻转行序。
        let stride = width * 4;
        let mut flipped = vec![0u8; npix * 4];
        for y in 0..height {
            let src = (height - 1 - y) * stride;
            flipped[y * stride..(y + 1) * stride].copy_from_slice(&pix[src..src + stride]);
        }
        pix = flipped;
    }
    Some(png_from_rgba(width as u32, height as u32, &pix))
}

/// RGB565 → 8 位 RGB（低位复制补齐），对应 `_rgb565`。
fn rgb565(v: u16) -> (u8, u8, u8) {
    let r = (v >> 11) & 0x1F;
    let g = (v >> 5) & 0x3F;
    let b = v & 0x1F;
    (
        ((r << 3) | (r >> 2)) as u8,
        ((g << 2) | (g >> 4)) as u8,
        ((b << 3) | (b >> 2)) as u8,
    )
}

/// DXT 颜色块调色板，对应 `_dxt_palette`。
fn dxt_palette(c0: u16, c1: u16, allow_transparent: bool) -> [Rgba; 4] {
    let (r0, g0, b0) = rgb565(c0);
    let (r1, g1, b1) = rgb565(c1);
    let p0 = [r0, g0, b0, 255];
    let p1 = [r1, g1, b1, 255];
    if allow_transparent && c0 <= c1 {
        [
            p0,
            p1,
            [
                ((r0 as u16 + r1 as u16) / 2) as u8,
                ((g0 as u16 + g1 as u16) / 2) as u8,
                ((b0 as u16 + b1 as u16) / 2) as u8,
                255,
            ],
            [0, 0, 0, 0],
        ]
    } else {
        [
            p0,
            p1,
            [
                ((2 * r0 as u16 + r1 as u16) / 3) as u8,
                ((2 * g0 as u16 + g1 as u16) / 3) as u8,
                ((2 * b0 as u16 + b1 as u16) / 3) as u8,
                255,
            ],
            [
                ((r0 as u16 + 2 * r1 as u16) / 3) as u8,
                ((g0 as u16 + 2 * g1 as u16) / 3) as u8,
                ((b0 as u16 + 2 * b1 as u16) / 3) as u8,
                255,
            ],
        ]
    }
}

/// DXT5 的 8 个 alpha 插值，对应 `_dxt5_alpha_ramp`。
fn dxt5_alpha_ramp(a0: u8, a1: u8) -> [u8; 8] {
    let mut out = [0u8; 8];
    out[0] = a0;
    out[1] = a1;
    if a0 > a1 {
        for i in 1..7 {
            out[i + 1] = (((7 - i) as u16 * a0 as u16 + i as u16 * a1 as u16) / 7) as u8;
        }
    } else {
        for i in 1..5 {
            out[i + 1] = (((5 - i) as u16 * a0 as u16 + i as u16 * a1 as u16) / 5) as u8;
        }
        out[6] = 0;
        out[7] = 255;
    }
    out
}

/// 取出 u32 位段掩码的起始位移与位宽；掩码为 0 时返回 `(0, 0)`。
fn mask_shift(mask: u32) -> (u32, u32) {
    if mask == 0 {
        return (0, 0);
    }
    (mask.trailing_zeros(), mask.count_ones())
}

/// 位段通用抽取：从 `v` 的 `s` 位移 `n` 位宽取出并缩放到 0..255。
fn extract_component(v: u64, s: u32, n: u32, default: u8) -> u8 {
    if n == 0 {
        return default;
    }
    let x = (v >> s) & ((1u64 << n) - 1);
    (x * 255 / ((1u64 << n) - 1)) as u8
}

/// 纯标准库 DDS 解码（对应 `_decode_dds`）：DXT1 / DXT3 / DXT5 与未压缩 24 / 32 位。
pub fn decode_dds_pure(data: &[u8]) -> Option<Vec<u8>> {
    if data.len() < 128 || &data[..4] != b"DDS " {
        return None;
    }
    let height = u32::from_le_bytes([data[12], data[13], data[14], data[15]]);
    let width = u32::from_le_bytes([data[16], data[17], data[18], data[19]]);
    if width == 0 || height == 0 || width > 16384 || height > 16384 {
        return None;
    }
    let fourcc = &data[84..88];
    let rgb_bits = u32::from_le_bytes([data[88], data[89], data[90], data[91]]);
    let w = width as usize;
    let h = height as usize;
    if matches!(fourcc, b"DXT1" | b"DXT3" | b"DXT5") {
        let block = if fourcc == b"DXT1" { 8 } else { 16 };
        let bw = (w + 3) / 4;
        let bh = (h + 3) / 4;
        let need = 128usize.checked_add(bw.checked_mul(bh)?.checked_mul(block)?)?;
        if data.len() < need {
            return None;
        }
    } else if fourcc == b"\x00\x00\x00\x00" && matches!(rgb_bits, 24 | 32) {
        let bpp = (rgb_bits / 8) as usize;
        let need = 128usize.checked_add(w.checked_mul(h)?.checked_mul(bpp)?)?;
        if data.len() < need {
            return None;
        }
    } else {
        return None;
    }
    let stride = w.checked_mul(4)?;
    let mut pix = vec![0u8; w.checked_mul(h)?.checked_mul(4)?];

    if matches!(fourcc, b"DXT1" | b"DXT3" | b"DXT5") {
        let is_dxt1 = fourcc == b"DXT1";
        let is_dxt3 = fourcc == b"DXT3";
        let block = if is_dxt1 { 8 } else { 16 };
        let bw = (w + 3) / 4;
        let bh = (h + 3) / 4;
        let need = 128usize.checked_add(bw.checked_mul(bh)?.checked_mul(block)?)?;
        if data.len() < need {
            return None;
        }
        let mut off = 128usize;
        for by in 0..bh {
            let y0 = by * 4;
            for bx in 0..bw {
                let x0 = bx * 4;
                if is_dxt1 {
                    let c0 = u16::from_le_bytes([data[off], data[off + 1]]);
                    let c1 = u16::from_le_bytes([data[off + 2], data[off + 3]]);
                    let bits = u32::from_le_bytes([
                        data[off + 4],
                        data[off + 5],
                        data[off + 6],
                        data[off + 7],
                    ]);
                    let pal = dxt_palette(c0, c1, true);
                    off += 8;
                    for r in 0..4 {
                        if y0 + r >= h {
                            break;
                        }
                        let qb = ((bits >> (8 * r)) & 0xFF) as usize;
                        for k in 0..4 {
                            if x0 + k >= w {
                                break;
                            }
                            let q = (qb >> (2 * k)) & 3;
                            let c = pal[q];
                            let o = (y0 + r) * stride + (x0 + k) * 4;
                            pix[o..o + 4].copy_from_slice(&c);
                        }
                    }
                } else if is_dxt3 {
                    let alpha_off = off;
                    let c0 = u16::from_le_bytes([data[off + 8], data[off + 9]]);
                    let c1 = u16::from_le_bytes([data[off + 10], data[off + 11]]);
                    let bits = u32::from_le_bytes([
                        data[off + 12],
                        data[off + 13],
                        data[off + 14],
                        data[off + 15],
                    ]);
                    let pal = dxt_palette(c0, c1, false);
                    off += 16;
                    for r in 0..4 {
                        if y0 + r >= h {
                            break;
                        }
                        for k in 0..4 {
                            if x0 + k >= w {
                                break;
                            }
                            let i = r * 4 + k;
                            let n = (data[alpha_off + (i >> 1)] >> (4 * (i & 1))) & 0x0F;
                            let c = pal[((bits >> (2 * i)) & 3) as usize];
                            let o = (y0 + r) * stride + (x0 + k) * 4;
                            pix[o] = c[0];
                            pix[o + 1] = c[1];
                            pix[o + 2] = c[2];
                            pix[o + 3] = n * 17;
                        }
                    }
                } else {
                    let ramp = dxt5_alpha_ramp(data[off], data[off + 1]);
                    let mut abits: u64 = 0;
                    for j in 0..6 {
                        abits |= (data[off + 2 + j] as u64) << (8 * j);
                    }
                    let c0 = u16::from_le_bytes([data[off + 8], data[off + 9]]);
                    let c1 = u16::from_le_bytes([data[off + 10], data[off + 11]]);
                    let bits = u32::from_le_bytes([
                        data[off + 12],
                        data[off + 13],
                        data[off + 14],
                        data[off + 15],
                    ]);
                    let pal = dxt_palette(c0, c1, false);
                    off += 16;
                    for r in 0..4 {
                        if y0 + r >= h {
                            break;
                        }
                        for k in 0..4 {
                            if x0 + k >= w {
                                break;
                            }
                            let i = r * 4 + k;
                            let c = pal[((bits >> (2 * i)) & 3) as usize];
                            let o = (y0 + r) * stride + (x0 + k) * 4;
                            pix[o] = c[0];
                            pix[o + 1] = c[1];
                            pix[o + 2] = c[2];
                            pix[o + 3] = ramp[((abits >> (3 * i)) & 7) as usize];
                        }
                    }
                }
            }
        }
        return Some(png_from_rgba(width, height, &pix));
    }

    if fourcc == b"\x00\x00\x00\x00" && matches!(rgb_bits, 24 | 32) {
        let rmask = u32::from_le_bytes([data[92], data[93], data[94], data[95]]);
        let gmask = u32::from_le_bytes([data[96], data[97], data[98], data[99]]);
        let bmask = u32::from_le_bytes([data[100], data[101], data[102], data[103]]);
        let amask = u32::from_le_bytes([data[104], data[105], data[106], data[107]]);
        let bpp = (rgb_bits / 8) as usize;
        let need = 128usize.checked_add(w.checked_mul(h)?.checked_mul(bpp)?)?;
        if data.len() < need {
            return None;
        }
        let n = w * h;
        if rgb_bits == 24 && rmask == 0xFF0000 && gmask == 0xFF00 && bmask == 0xFF {
            let src = &data[128..128 + n * 3];
            for i in 0..n {
                let o = i * 4;
                pix[o] = src[i * 3 + 2];
                pix[o + 1] = src[i * 3 + 1];
                pix[o + 2] = src[i * 3];
                pix[o + 3] = 255;
            }
            return Some(png_from_rgba(width, height, &pix));
        }
        if rgb_bits == 32
            && rmask == 0xFF0000
            && gmask == 0xFF00
            && bmask == 0xFF
            && amask == 0xFF000000
        {
            let src = &data[128..128 + n * 4];
            for i in 0..n {
                let o = i * 4;
                pix[o] = src[i * 4 + 2];
                pix[o + 1] = src[i * 4 + 1];
                pix[o + 2] = src[i * 4];
                pix[o + 3] = src[i * 4 + 3];
            }
            return Some(png_from_rgba(width, height, &pix));
        }
        let (rs, rb) = mask_shift(rmask);
        let (gs, gb) = mask_shift(gmask);
        let (bs, bb) = mask_shift(bmask);
        let (as_, ab) = mask_shift(amask);
        let src = &data[128..128 + n * bpp];
        for i in 0..n {
            let mut v: u64 = 0;
            for j in 0..bpp {
                v |= (src[i * bpp + j] as u64) << (8 * j);
            }
            let o = i * 4;
            pix[o] = extract_component(v, rs, rb, 255);
            pix[o + 1] = extract_component(v, gs, gb, 255);
            pix[o + 2] = extract_component(v, bs, bb, 255);
            pix[o + 3] = extract_component(v, as_, ab, 255);
        }
        return Some(png_from_rgba(width, height, &pix));
    }
    None
}

/// 对应 Python `_decode_pil(data, "TGA")`：优先用 `image` crate 解码 TGA 为 PNG，
/// 失败时由 `decode_image` 回退到 [`decode_tga_pure`]。
fn decode_tga_pillow_like(data: &[u8]) -> Option<Vec<u8>> {
    if data.len() >= 18 && matches!(data[2], 2 | 10) && data[16] == 16 {
        let (w, h, rgba) = imgio::decode_tga16_rgba(data)?;
        return Some(png_from_rgba(w, h, &rgba));
    }
    let img = imgio::decode_dynamic(data, ImageFormat::Tga)?;
    Some(dynamic_to_png_like_pillow(&img))
}

/// 对应 Python `decode_image`：任意常见贴图字节 → PNG 字节；无法处理时返回 `None`。
///
/// PNG / JPEG 直接透传；BMP / TGA / DDS 优先走等价 Pillow 的 `image` 解码，
/// 失败时回退到同文件的纯标准库移植（`decode_*_pure`）。
pub fn decode_image(data: &[u8]) -> Option<Vec<u8>> {
    if data.is_empty() {
        return None;
    }
    if data.len() >= 8 && data[..8] == imgio::PNG_MAGIC {
        return Some(data.to_vec());
    }
    if data.len() >= 3 && data[..3] == [0xFF, 0xD8, 0xFF] {
        return Some(data.to_vec());
    }
    if data.len() >= 2 && &data[..2] == b"BM" {
        if let Some(out) = decode_bmp_pillow_like(data) {
            return Some(out);
        }
        return decode_bmp_pure(data);
    }
    if data.len() >= 4 && &data[..4] == b"DDS " {
        if let Some(out) = decode_dds_pure(data) {
            if dds_pillow_mode_has_alpha(data) {
                return Some(out);
            }
            // Pillow 对没有 alpha 标志的 DDS 按 RGB 处理：把纯解码器给出的 alpha 清成 255。
            if let Some((w, h, mut rgba)) = imgio::decode_png_rgba_bytes(&out) {
                for px in rgba.chunks_exact_mut(4) {
                    px[3] = 255;
                }
                return Some(png_from_rgba(w, h, &rgba));
            }
            return Some(out);
        }
        if let Some(img) = imgio::decode_dynamic(data, ImageFormat::Dds) {
            return Some(dynamic_to_png_like_pillow(&img));
        }
        return None;
    }
    if imgio::looks_like_tga(data) {
        if let Some(out) = decode_tga_pillow_like(data) {
            return Some(out);
        }
        return decode_tga_pure(data);
    }
    None
}

/// DDS 在 Pillow 里的模式是否带 alpha（只看像素格式标志与 fourcc）。
pub(crate) fn dds_pillow_mode_has_alpha(data: &[u8]) -> bool {
    if data.len() < 128 || &data[..4] != b"DDS " {
        return false;
    }
    let pfflags = u32::from_le_bytes([data[80], data[81], data[82], data[83]]);
    let fourcc = &data[84..88];
    let bits = u32::from_le_bytes([data[88], data[89], data[90], data[91]]);
    if pfflags & 0x40 != 0 {
        // DDPF_RGB：只有声明了 ALPHAPIXELS 才是 RGBA，否则 RGBA mask 也会被丢掉。
        return pfflags & 0x1 != 0;
    }
    if pfflags & 0x20000 != 0 {
        // DDPF_LUMINANCE：8 位是 L，16 位且带 alpha 才是 LA。
        return bits == 16 && pfflags & 0x1 != 0;
    }
    if pfflags & 0x4 != 0 {
        // DDPF_FOURCC：DXT1 / DXT3 / DXT5（含 DX10 的 BC1..BC3）在 Pillow 里都是 RGBA。
        return matches!(fourcc, b"DXT1" | b"DXT3" | b"DXT5" | b"DX10");
    }
    false
}

/// 按 Pillow 的模式语义解码 DDS 成 RGBA，并返回该模式是否带 alpha。
///
/// DXT1 用纯标准库解码以保留 1 位透明；无 alpha 标志的格式把 alpha 清成 255。
pub(crate) fn dds_pillow_rgba(data: &[u8]) -> Option<(u32, u32, Vec<u8>, bool)> {
    let has_alpha = dds_pillow_mode_has_alpha(data);
    let (w, h, mut rgba) = if let Some(out) = decode_dds_pure(data) {
        imgio::decode_png_rgba_bytes(&out)?
    } else {
        let img = imgio::decode_dynamic(data, ImageFormat::Dds)?;
        dynamic_to_rgba(img)
    };
    if !has_alpha {
        for px in rgba.chunks_exact_mut(4) {
            px[3] = 255;
        }
    }
    Some((w, h, rgba, has_alpha))
}

/// 按 Pillow 语义把任意字节解码成 RGBA（`decode_rgba` 的快路）。
///
/// BMP 走 `_bmp_pil` 规则（24 / 32 位保留第 4 字节 alpha）；DDS 走纯标准库
/// 解码以保留 DXT1 的 1 位透明；其它格式交给 `image` crate。
fn decode_rgba_like_pillow(data: &[u8]) -> Option<(u32, u32, Vec<u8>)> {
    if data.len() >= 2 && &data[..2] == b"BM" {
        if let Some(hdr) = parse_bmp_header(data) {
            if hdr.dib >= 40 && matches!(hdr.bpp, 24 | 32) && matches!(hdr.comp, 0 | 3) {
                let raw = decode_bmp_raw(data)?;
                return Some((raw.width, raw.height, raw.rgba));
            }
        }
        let img = imgio::decode_dynamic(data, ImageFormat::Bmp)?;
        return Some(dynamic_to_rgba(img));
    }
    if data.len() >= 4 && &data[..4] == b"DDS " {
        let (w, h, rgba, _) = dds_pillow_rgba(data)?;
        return Some((w, h, rgba));
    }
    if imgio::looks_like_tga(data) {
        if data.len() >= 18 && matches!(data[2], 2 | 10) && data[16] == 16 {
            return imgio::decode_tga16_rgba(data);
        }
        let img = imgio::decode_dynamic(data, ImageFormat::Tga)?;
        return Some(dynamic_to_rgba(img));
    }
    let (_, img) = imgio::decode_dynamic_guessed(data)?;
    Some(dynamic_to_rgba(img))
}

/// 贴图字节 → `(宽, 高, 行列表)`，每行是 RGBA 四元组的列表；失败返回 `None`。
///
/// 对应 Python `decode_rgba(data, max_pixels=4 << 20)`：装过 Pillow 时直接解码，
/// 解不开或没有 `image` 支持的格式时回退到纯 PNG 路径（BMP / TGA / DDS 先转 PNG）；
/// 像素总数超过 `max_pixels` 时返回 `None`。每行是 `Vec<[u8; 4]>`，行序自上而下。
/// 贴图字节 → `(宽, 高, flat RGBA)`（每像素连续 4 字节），不再构造 `Vec<Vec<Rgba>>`。
///
/// 与 [`decode_rgba`] 使用完全相同的解码路径与像素上限；供只需要 alpha 统计/网格的
/// 调用方复用像素，避免行列表的额外分配。
pub fn decode_rgba_flat(data: &[u8], max_pixels: usize) -> Option<(u32, u32, Vec<u8>)> {
    if data.is_empty() {
        return None;
    }
    let (w, h, flat) = match decode_rgba_like_pillow(data) {
        Some(v) => v,
        None => {
            let png = decode_image(data)?;
            imgio::decode_png_rgba_bytes(&png)?
        }
    };
    if w == 0 || h == 0 || (w as u64).saturating_mul(h as u64) > max_pixels as u64 {
        return None;
    }
    Some((w, h, flat))
}

pub fn decode_rgba(data: &[u8], max_pixels: usize) -> Option<(u32, u32, Vec<Vec<Rgba>>)> {
    let (w, h, flat) = decode_rgba_flat(data, max_pixels)?;
    let pixels: Vec<Rgba> = flat
        .chunks_exact(4)
        .map(|p| [p[0], p[1], p[2], p[3]])
        .collect();
    let rows: Vec<Vec<Rgba>> = pixels
        .chunks(w as usize)
        .take(h as usize)
        .map(|r| r.to_vec())
        .collect();
    Some((w, h, rows))
}

/// PNG 透明度分布统计（Pillow 快路 + 纯标准库回退），对应 Python `png_alpha_stats`。
///
/// 返回 `(采样像素数, 透明像素数 a < 250, 半透明像素数 10 < a < 245)`；
/// 没有 alpha（RGB / 灰度 / 无 tRNS 的调色板 / JPEG）返回 `None`。
/// `image` 能解码时统计整张图（与 Pillow 一致），否则回退到 [`png_alpha_stats_pure`]。
pub fn png_alpha_stats(data: &[u8]) -> Option<AlphaStats> {
    let meta = imgio::png_meta(data)?;
    let eligible = match meta.color_type {
        4 | 6 => true,
        3 => meta.has_trns && meta.has_plte,
        _ => false,
    };
    if !eligible {
        return None;
    }
    if let Some(img) = imgio::decode_dynamic(data, ImageFormat::Png) {
        let rgba = img.to_rgba8();
        return Some(imgio::alpha_stats_from_rgba(rgba.as_raw()));
    }
    png_alpha_stats_pure(data, 512)
}

/// 纯标准库的 PNG alpha 统计（对应 Python 的慢路径，支持 8 / 16 位与行采样）。
pub fn png_alpha_stats_pure(data: &[u8], max_rows: usize) -> Option<AlphaStats> {
    if data.len() < 8 || data[..8] != imgio::PNG_MAGIC {
        return None;
    }
    let mut pos = 8usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut interlace = 0u8;
    let mut trns: Option<Vec<u8>> = None;
    let mut idat = Vec::new();
    while pos + 8 <= data.len() {
        let ln =
            u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        let typ = [data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]];
        let start = pos + 8;
        let end = start.saturating_add(ln).min(data.len());
        let body = &data[start..end];
        if &typ == b"IHDR" {
            if body.len() >= 13 {
                width = u32::from_be_bytes([body[0], body[1], body[2], body[3]]);
                height = u32::from_be_bytes([body[4], body[5], body[6], body[7]]);
                bit_depth = body[8];
                color_type = body[9];
                interlace = body[12];
            }
        } else if &typ == b"IDAT" {
            idat.extend_from_slice(body);
        } else if &typ == b"tRNS" {
            trns = Some(body.to_vec());
        } else if &typ == b"IEND" {
            break;
        }
        pos = pos.saturating_add(12).saturating_add(ln);
    }
    let lut: Option<Vec<u8>> = if color_type == 3 {
        match &trns {
            Some(t) if !t.is_empty() => {
                let mut table = t.clone();
                if table.len() < 256 {
                    table.resize(256, 255);
                } else {
                    table.truncate(256);
                }
                Some(table)
            }
            _ => return None,
        }
    } else if !matches!(color_type, 4 | 6) {
        return None;
    } else {
        None
    };
    if interlace != 0 || (!matches!(bit_depth, 8 | 16) && color_type != 3) {
        return Some((1, 1, 1));
    }
    let raw = match imgio::zlib_decompress(&idat) {
        Some(r) => r,
        None => return Some((1, 1, 1)),
    };
    let (bpp, aoff): (usize, usize) = if color_type == 3 {
        if bit_depth != 8 {
            return Some((1, 1, 1));
        }
        (1, 0)
    } else {
        let ch = if color_type == 6 { 4usize } else { 2usize };
        let bytes = (bit_depth / 8) as usize;
        let bpp = ch * bytes;
        (bpp, bpp - bytes)
    };
    let w = width as usize;
    let h = height as usize;
    let stride = w.checked_mul(bpp)?;
    let need = h.checked_mul(stride.checked_add(1)?)?;
    if raw.len() < need {
        return Some((1, 1, 1));
    }
    let step = (h / max_rows.max(1)).max(1);
    let filt: Vec<u8> = (0..h).map(|y| raw[y * (stride + 1)]).collect();
    let unfilter = |y: usize, prev: Option<&[u8]>| -> Vec<u8> {
        let base = y * (stride + 1) + 1;
        let mut src = Vec::with_capacity(w);
        for x in 0..w {
            src.push(raw[base + aoff + x * bpp]);
        }
        let f = filt[y];
        if f == 0 {
            return src;
        }
        let mut out = vec![0u8; w];
        if f == 1 {
            let mut a = 0u32;
            for x in 0..w {
                a = (src[x] as u32 + a) & 255;
                out[x] = a as u8;
            }
            return out;
        }
        let zeros = vec![0u8; w];
        let up = prev.unwrap_or(&zeros);
        if f == 2 {
            for x in 0..w {
                out[x] = src[x].wrapping_add(up[x]);
            }
            return out;
        }
        let mut a = 0i32;
        let mut c = 0i32;
        for x in 0..w {
            let b = up[x] as i32;
            if f == 3 {
                a = (src[x] as i32 + ((a + b) >> 1)) & 255;
            } else {
                let mut pa = b - c;
                let mut pb = a - c;
                let pc = (pa + pb).abs();
                pa = pa.abs();
                pb = pb.abs();
                let pr = if pa <= pb && pa <= pc {
                    a
                } else if pb <= pc {
                    b
                } else {
                    c
                };
                a = (src[x] as i32 + pr) & 255;
            }
            out[x] = a as u8;
            c = b;
        }
        out
    };
    let mut n = 0u64;
    let mut trans = 0u64;
    let mut mid = 0u64;
    let mut last_y: i64 = -1;
    let mut last_row: Option<Vec<u8>> = None;
    let mut t = 0usize;
    while t < h {
        let (mut y, mut prev): (usize, Option<Vec<u8>>) =
            if last_y >= 0 && (t as i64 - last_y) <= step as i64 {
                (last_y as usize + 1, last_row.clone())
            } else {
                let mut yy = t;
                while yy > 0 && filt[yy] > 1 && yy > (last_y + 1) as usize {
                    yy -= 1;
                }
                let pv = if yy as i64 == last_y + 1 {
                    last_row.clone()
                } else {
                    None
                };
                (yy, pv)
            };
        let mut row: Option<Vec<u8>> = None;
        while y <= t {
            let r = unfilter(y, prev.as_deref());
            prev = Some(r.clone());
            row = Some(r);
            y += 1;
        }
        let mut row = row.unwrap_or_else(|| prev.unwrap_or_default());
        last_y = t as i64;
        last_row = Some(row.clone());
        if let Some(table) = &lut {
            for v in row.iter_mut() {
                *v = table[*v as usize];
            }
        }
        n += row.len() as u64;
        for &v in &row {
            if v < 250 {
                trans += 1;
                if v > 10 && v < 245 {
                    mid += 1;
                }
            }
        }
        t += step;
    }
    Some((n, trans, mid))
}

/// 可查找的图片扩展名（小写、带点），对应 Python `vrmio.IMAGE_EXTS`。
pub const IMAGE_EXTS: [&str; 12] = [
    ".png", ".jpg", ".jpeg", ".bmp", ".tga", ".dds", ".spa", ".sph", ".gif", ".webp", ".tif",
    ".tiff",
];

/// 判断路径（按小写）是否以图片扩展名结尾，对应 Python 的 `endswith(IMAGE_EXTS)`。
pub fn is_image_ext(path: &str) -> bool {
    let low = path.to_lowercase();
    IMAGE_EXTS.iter().any(|ext| low.ends_with(ext))
}

/// 懒建立的贴图文件名索引。
#[derive(Debug, Default)]
struct TextureIndex {
    by_name: HashMap<String, Vec<PathBuf>>,
    by_stem: HashMap<String, Vec<PathBuf>>,
}

/// 模型里记的贴图路径（相对模型所在文件夹）→ 磁盘上的文件。
///
/// 移植 Python `vrmio.TextureFinder`：依次试记录路径、模型文件夹里的同名文件、
/// 子文件夹里的同名文件（不分大小写，扩展名可以不同）；索引按需建立。
/// `find` 可以在多线程里调用（内部用互斥锁保护懒索引）。
#[derive(Debug)]
pub struct TextureFinder {
    /// 模型所在文件夹。
    pub base_dir: PathBuf,
    /// 建立索引时最多看多少个文件（所有文件都计数，不只是图片）。
    pub max_files: usize,
    /// 建立索引时最多下钻多少层子文件夹。
    pub max_depth: usize,
    index: Mutex<Option<TextureIndex>>,
}

/// 类似 Python `os.path.splitext` 的切分（返回去扩展名的部分与扩展名）。
fn py_splitext(name: &str) -> (&str, &str) {
    match name.rfind('.') {
        Some(i)
            if i > 0 && !name[..i].chars().all(|c| c == '.') && !name[i + 1..].contains('/') =>
        {
            (&name[..i], &name[i..])
        }
        _ => (name, ""),
    }
}

/// 建立索引时的递归状态。
struct TextureWalk<'a> {
    max_files: usize,
    max_depth: usize,
    n: usize,
    stop: bool,
    index: &'a mut TextureIndex,
}

/// 深度优先遍历文件夹，按 Python `os.walk` 的顺序收集图片文件名。
fn walk_texture_dir(state: &mut TextureWalk<'_>, dir: &Path, depth: usize) {
    if state.stop {
        return;
    }
    let entries = match std::fs::read_dir(dir) {
        Ok(e) => e,
        Err(_) => return,
    };
    let mut dirs: Vec<(String, PathBuf)> = Vec::new();
    let mut files: Vec<(String, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        let ft = match entry.file_type() {
            Ok(t) => t,
            Err(_) => continue,
        };
        if ft.is_dir() {
            dirs.push((name, path));
        } else if ft.is_file() {
            files.push((name, path));
        } else if ft.is_symlink() {
            if let Ok(meta) = std::fs::metadata(&path) {
                if meta.is_file() {
                    files.push((name, path));
                }
            }
        }
    }
    dirs.sort_by(|a, b| a.0.cmp(&b.0));
    files.sort_by(|a, b| a.0.cmp(&b.0));
    state.n += files.len();
    for (name, path) in files {
        let low = name.to_lowercase();
        if is_image_ext(&low) {
            state
                .index
                .by_name
                .entry(low.clone())
                .or_default()
                .push(path.clone());
            let stem = py_splitext(&low).0.to_string();
            state.index.by_stem.entry(stem).or_default().push(path);
        }
    }
    if state.n >= state.max_files {
        state.stop = true;
        return;
    }
    if depth >= state.max_depth {
        return;
    }
    for (_, path) in dirs {
        if state.stop {
            break;
        }
        walk_texture_dir(state, &path, depth + 1);
    }
}

impl TextureFinder {
    /// 用默认上限（`max_files = 20000`，`max_depth = 6`）创建查找器。
    pub fn new(base_dir: impl Into<PathBuf>) -> Self {
        Self::with_limits(base_dir, 20000, 6)
    }

    /// 用指定上限创建查找器，对应 Python `TextureFinder(base_dir, max_files, max_depth)`。
    pub fn with_limits(base_dir: impl Into<PathBuf>, max_files: usize, max_depth: usize) -> Self {
        TextureFinder {
            base_dir: base_dir.into(),
            max_files,
            max_depth,
            index: Mutex::new(None),
        }
    }

    /// 建立索引：收集小写文件名与去扩展名词干到路径列表的映射。
    fn build_index(&self) -> TextureIndex {
        let root = std::path::absolute(&self.base_dir).unwrap_or_else(|_| self.base_dir.clone());
        let mut index = TextureIndex::default();
        let mut state = TextureWalk {
            max_files: self.max_files,
            max_depth: self.max_depth,
            n: 0,
            stop: false,
            index: &mut index,
        };
        walk_texture_dir(&mut state, &root, 0);
        index
    }

    /// 查找贴图路径 → `(路径, how)`：`"exact"` 在记录位置，`"moved"` 按文件名在别处找到。
    ///
    /// 找不到返回 `(None, None)`，对应 Python `TextureFinder.find`。
    pub fn find(&self, rel: &str) -> (Option<PathBuf>, Option<&'static str>) {
        let normalized = rel.replace('\\', "/");
        let rel = normalized.trim();
        if rel.is_empty() {
            return (None, None);
        }
        let is_abs = rel.starts_with('/') || Path::new(rel).is_absolute();
        let candidate: PathBuf = if is_abs {
            PathBuf::from(rel)
        } else {
            let mut p = self.base_dir.clone();
            for part in rel.split('/').filter(|x| !x.is_empty()) {
                p.push(part);
            }
            p
        };
        if candidate.is_file() {
            return (Some(candidate), Some("exact"));
        }
        let name = rel.rsplit('/').next().unwrap_or(rel);
        let direct = self.base_dir.join(name);
        if direct.is_file() {
            return (Some(direct), Some("moved"));
        }
        let name_low = name.to_lowercase();
        let cands: Vec<PathBuf> = {
            let mut guard = self.index.lock().unwrap_or_else(|e| e.into_inner());
            if guard.is_none() {
                *guard = Some(self.build_index());
            }
            let idx = guard.as_ref().unwrap();
            if let Some(v) = idx.by_name.get(&name_low) {
                v.clone()
            } else {
                let stem = py_splitext(&name_low).0;
                idx.by_stem.get(stem).cloned().unwrap_or_default()
            }
        };
        if cands.is_empty() {
            return (None, None);
        }
        let want_all: Vec<String> = rel.split('/').map(|s| s.to_lowercase()).collect();
        let want = &want_all[..want_all.len().saturating_sub(1)];
        let base_abs =
            std::path::absolute(&self.base_dir).unwrap_or_else(|_| self.base_dir.clone());
        let mut best: Option<(PathBuf, usize, usize, String)> = None;
        for p in cands {
            let relp = p.strip_prefix(&base_abs).unwrap_or(&p);
            let mut parts: Vec<String> = relp
                .components()
                .filter_map(|c| match c {
                    std::path::Component::Normal(s) => Some(s.to_string_lossy().to_lowercase()),
                    _ => None,
                })
                .collect();
            if parts.is_empty() {
                parts.push(".".to_string());
            }
            let matches = want.iter().filter(|x| parts.contains(x)).count();
            // Python 的评分是 (-匹配数, 路径段数, 路径字符串)，取最小。
            let key = (
                std::cmp::Reverse(matches),
                parts.len(),
                p.to_string_lossy().into_owned(),
            );
            let better = match &best {
                None => true,
                Some((_, bm, bl, bp)) => {
                    key.0 .0 > *bm
                        || (key.0 .0 == *bm && (key.1 < *bl || (key.1 == *bl && key.2 < *bp)))
                }
            };
            if better {
                best = Some((p, key.0 .0, key.1, key.2));
            }
        }
        match best {
            Some((p, _, _, _)) => (Some(p), Some("moved")),
            None => (None, None),
        }
    }
}

/// 读取磁盘贴图，返回 `(bytes, mime)`；失败返回 `(None, None)`。
///
/// 对应 Python `vrmio.load_texture(path)`；mime 只会是 `"image/png"` / `"image/jpeg"`。
pub fn load_texture(path: impl AsRef<Path>) -> (Option<Vec<u8>>, Option<&'static str>) {
    let data = match std::fs::read(path) {
        Ok(d) => d,
        Err(_) => return (None, None),
    };
    if data.len() >= 8 && data[..8] == imgio::PNG_MAGIC {
        return (Some(data), Some("image/png"));
    }
    if data.len() >= 3 && data[..3] == [0xFF, 0xD8, 0xFF] {
        return (Some(data), Some("image/jpeg"));
    }
    let out = match decode_image(&data) {
        Some(o) => o,
        None => return (None, None),
    };
    let mime = if out.len() >= 8 && out[..8] == imgio::PNG_MAGIC {
        "image/png"
    } else {
        "image/jpeg"
    };
    (Some(out), Some(mime))
}

/// 按魔数选择扩展名并写出贴图，返回实际写出的路径。
///
/// 对应 Python `vrmio.save_image(data, path)`：PNG → `.png`、JPEG → `.jpg`、
/// WebP → `.webp`、KTX2 → `.ktx2`，其它保持原路径。
pub fn save_image(data: &[u8], path: impl AsRef<Path>) -> io::Result<PathBuf> {
    let path = path.as_ref();
    let ext = if data.len() >= 8 && data[..8] == imgio::PNG_MAGIC {
        Some("png")
    } else if data.len() >= 3 && data[..3] == [0xFF, 0xD8, 0xFF] {
        Some("jpg")
    } else if data.len() >= 12 && &data[..4] == b"RIFF" && &data[8..12] == b"WEBP" {
        Some("webp")
    } else if data.len() >= 4 && &data[..4] == b"\xabKTX" {
        Some("ktx2")
    } else {
        None
    };
    let out = match ext {
        Some(e) => path.with_extension(e),
        None => path.to_path_buf(),
    };
    std::fs::write(&out, data)?;
    Ok(out)
}
