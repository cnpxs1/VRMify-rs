//! 贴图 alpha 检测 / 剥离与纯 PNG、TGA 编解码 —— 移植自 `formats/imgio.py`。
//!
//! 公开 API 概览：
//! - PNG 基础：`PNG_MAGIC`、`png_chunk`、`png_unfilter`、`decode_png_rgba_bytes`、
//!   `decode_png_rgba`（只认 8 位非隔行 PNG，对应 Python 的纯标准库路径）。
//! - alpha 读取：`alpha_stats_from_rgba`（已解码 RGBA 的统计）、`load_alpha`
//!   （返回 [`LoadedAlpha`]，`png` 字段区分「没算」与「算过但无 alpha」）。
//! - 去 alpha：`strip_png_alpha_bytes`、`strip_alpha_pure`、`strip_alpha`、
//!   `strip_alpha_bytes`、`copy_texture`，结果用 [`StripAlphaResult`] 表示
//!   Python 的 `"stripped"` / `"no_alpha"` / `False`。
//!
//! PNG 的 8 位非隔行纯解码与 Python 版逐字节语义一致；需要 Pillow 的分支
//! （任意格式解码、TGA 去 alpha 等）在这里用 `image` crate 实现，PNG / TGA
//! 的纯标准库路径仍按 Python 版移植，供 `decode_image` 在解码失败时回退。
//! 所有公开函数的参数、返回值与 Python 版的对应关系见各函数文档。

use std::fs;
use std::io::{Read, Write};
use std::path::Path;

use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::{Compression, Crc};
use image::codecs::jpeg::JpegEncoder;
use image::{ColorType, DynamicImage, ImageFormat};

/// PNG 文件头魔数（8 字节）。
pub const PNG_MAGIC: [u8; 8] = *b"\x89PNG\r\n\x1a\n";

/// alpha 统计三元组：`(采样像素数, 透明像素数 a < 250, 半透明像素数 10 < a < 245)`。
///
/// 与 Python `png_alpha_stats` 返回的 tuple 下标一一对应：`.0` 总像素数，
/// `.1` 透明数，`.2` 半透明数。
pub type AlphaStats = (u64, u64, u64);

/// `load_alpha` 读到的位图信息：宽、高与 alpha 通道（没有 alpha 通道时为 `None`）。
///
/// 对应 Python 的 `(宽, 高, alpha)` 三元组；`alpha` 是每像素 1 字节、按行自上而下。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AlphaInfo {
    /// 图片宽度（像素）。
    pub width: u32,
    /// 图片高度（像素）。
    pub height: u32,
    /// 每像素 1 字节的 alpha 通道；原图没有 alpha 通道时为 `None`（视作全不透明）。
    pub alpha: Option<Vec<u8>>,
}

/// `load_alpha` 里 PNG 透明度统计的结果状态。
///
/// 对应 Python 用 `NotImplemented` 表示「本次没算」、用 `None` 表示「算过，图没有 alpha」。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PngAlpha {
    /// 不是 PNG 或无法统计（Python 的 `NotImplemented`）。
    NotComputed,
    /// 是 PNG，且统计后确认没有 alpha（Python 的 `None`）。
    NoAlpha,
    /// PNG 的统计结果。
    Stats(AlphaStats),
}

/// `load_alpha` 的返回值，对应 Python 的 `(got, png)` 二元组。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedAlpha {
    /// 位图信息；解码失败时为 `None`。
    pub got: Option<AlphaInfo>,
    /// PNG 统计结果状态。
    pub png: PngAlpha,
}

/// 去 alpha 的结果，映射 Python 的 `"stripped"`、`"no_alpha"` 与 `False`。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StripAlphaResult {
    /// 原图含 alpha，已写成不透明 RGB 或已重新编码。
    Stripped,
    /// 原图无 alpha（原样拷贝，TGA 纯路径会重写为 24 位）。
    NoAlpha,
    /// 解码或写入失败，对应 Python 的 `False`。
    Failed,
}

impl StripAlphaResult {
    /// 对应 Python 结果是否为真值（`"stripped"` / `"no_alpha"` 为真，`False` 为假）。
    pub fn is_ok(self) -> bool {
        !matches!(self, StripAlphaResult::Failed)
    }

    /// 转成 Python 版的字符串结果；失败时为 `None`。
    pub fn as_str(self) -> Option<&'static str> {
        match self {
            StripAlphaResult::Stripped => Some("stripped"),
            StripAlphaResult::NoAlpha => Some("no_alpha"),
            StripAlphaResult::Failed => None,
        }
    }
}

/// 封装一个 PNG chunk（长度 + 类型 + 负载 + CRC32），对应 `imgio.png_chunk`。
pub fn png_chunk(typ: &[u8], data: &[u8]) -> Vec<u8> {
    let len = u32::try_from(data.len()).expect("PNG chunk 负载超过 4 GiB");
    let mut out = Vec::with_capacity(12 + typ.len() + data.len());
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(typ);
    out.extend_from_slice(data);
    let mut crc = Crc::new();
    crc.update(typ);
    crc.update(data);
    out.extend_from_slice(&crc.sum().to_be_bytes());
    out
}

/// 原地还原一条 PNG 扫描线的行滤波（8 位，支持 filter type 0..4）。
///
/// 与 Python `png_unfilter` 一样，未知的 filter type 保持原样不处理。
pub fn png_unfilter(ftype: u8, line: &mut [u8], prev: &[u8], bpp: usize) {
    let n = line.len();
    match ftype {
        0 => {}
        1 => {
            for i in bpp..n {
                line[i] = line[i].wrapping_add(line[i - bpp]);
            }
        }
        2 => {
            for i in 0..n {
                line[i] = line[i].wrapping_add(prev[i]);
            }
        }
        3 => {
            for i in 0..n {
                let a = if i >= bpp { line[i - bpp] as u32 } else { 0 };
                let b = prev[i] as u32;
                line[i] = line[i].wrapping_add(((a + b) >> 1) as u8);
            }
        }
        4 => {
            for i in 0..n {
                let a = if i >= bpp { line[i - bpp] as i32 } else { 0 };
                let b = prev[i] as i32;
                let c = if i >= bpp { prev[i - bpp] as i32 } else { 0 };
                let pa = (b - c).abs();
                let pb = (a - c).abs();
                let pc = (a + b - 2 * c).abs();
                let pr = if pa <= pb && pa <= pc {
                    a
                } else if pb <= pc {
                    b
                } else {
                    c
                };
                line[i] = line[i].wrapping_add(pr as u8);
            }
        }
        _ => {}
    }
}

/// PNG 头部里统计与透明判定需要用到的字段。
pub(crate) struct PngMeta {
    pub color_type: u8,
    pub has_plte: bool,
    pub has_trns: bool,
}

/// 只扫描 PNG 的 chunk 头，读出 IHDR 与 PLTE / tRNS 是否存在（不解压像素）。
pub(crate) fn png_meta(data: &[u8]) -> Option<PngMeta> {
    if data.len() < 8 || data[..8] != PNG_MAGIC {
        return None;
    }
    let mut pos = 8usize;
    let mut color_type = 0u8;
    let mut has_plte = false;
    let mut has_trns = false;
    let mut saw_ihdr = false;
    while pos + 8 <= data.len() {
        let ln =
            u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        let typ = &data[pos + 4..pos + 8];
        let start = pos + 8;
        let end = start.saturating_add(ln).min(data.len());
        let body = &data[start..end];
        if typ == b"IHDR" && body.len() >= 13 {
            color_type = body[9];
            saw_ihdr = true;
        } else if typ == b"PLTE" {
            has_plte = true;
        } else if typ == b"tRNS" {
            has_trns = true;
        } else if typ == b"IEND" {
            break;
        }
        pos = pos.saturating_add(12).saturating_add(ln);
    }
    if !saw_ihdr {
        return None;
    }
    Some(PngMeta {
        color_type,
        has_plte,
        has_trns,
    })
}

/// 解析 8 位、非隔行 PNG（color_type 0/2/3/4/6），可选保留其它 chunk。
struct ParsedPng {
    width: u32,
    height: u32,
    color_type: u8,
    pixels: Vec<u8>,
    plte: Option<Vec<u8>>,
    trns: Option<Vec<u8>>,
    other: Vec<([u8; 4], Vec<u8>)>,
}

/// 对应 Python 的 `_parse_png`：解压、还原行滤波并返回原始通道数据。
fn parse_png(data: &[u8], keep_other: bool) -> Option<ParsedPng> {
    if data.len() < 8 || data[..8] != PNG_MAGIC {
        return None;
    }
    let mut pos = 8usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut bit_depth = 0u8;
    let mut color_type = 0u8;
    let mut interlace = 0u8;
    let mut saw_header = false;
    let mut idat = Vec::new();
    let mut plte: Option<Vec<u8>> = None;
    let mut trns: Option<Vec<u8>> = None;
    let mut other: Vec<([u8; 4], Vec<u8>)> = Vec::new();
    while pos + 8 <= data.len() {
        let ln =
            u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        let typ = [data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]];
        let start = pos + 8;
        let end = start.saturating_add(ln).min(data.len());
        let cdata = &data[start..end];
        if &typ == b"IHDR" {
            if cdata.len() >= 13 {
                width = u32::from_be_bytes([cdata[0], cdata[1], cdata[2], cdata[3]]);
                height = u32::from_be_bytes([cdata[4], cdata[5], cdata[6], cdata[7]]);
                bit_depth = cdata[8];
                color_type = cdata[9];
                interlace = cdata[12];
                saw_header = true;
            }
        } else if &typ == b"IDAT" {
            idat.extend_from_slice(cdata);
        } else if &typ == b"PLTE" {
            plte = Some(cdata.to_vec());
        } else if &typ == b"tRNS" {
            trns = Some(cdata.to_vec());
        } else if &typ == b"IEND" {
            break;
        } else if keep_other {
            other.push((typ, cdata.to_vec()));
        }
        pos = pos.saturating_add(12).saturating_add(ln);
    }
    if !saw_header
        || width == 0
        || height == 0
        || bit_depth != 8
        || interlace != 0
        || !matches!(color_type, 0 | 2 | 3 | 4 | 6)
    {
        return None;
    }
    let raw = zlib_decompress(&idat)?;
    let ch_in: usize = match color_type {
        0 | 3 => 1,
        2 => 3,
        4 => 2,
        _ => 4,
    };
    let w = width as usize;
    let h = height as usize;
    let stride = w.checked_mul(ch_in)?;
    let need = h.checked_mul(stride.checked_add(1)?)?;
    if raw.len() < need {
        return None;
    }
    let mut prev = vec![0u8; stride];
    let mut out = vec![0u8; h.checked_mul(stride)?];
    let mut p = 0usize;
    for y in 0..h {
        let ftype = raw[p];
        p += 1;
        let mut line = raw[p..p + stride].to_vec();
        p += stride;
        png_unfilter(ftype, &mut line, &prev, ch_in);
        out[y * stride..(y + 1) * stride].copy_from_slice(&line);
        prev = line;
    }
    Some(ParsedPng {
        width,
        height,
        color_type,
        pixels: out,
        plte,
        trns,
        other,
    })
}

/// 解压 zlib 流；失败返回 `None`。
pub(crate) fn zlib_decompress(data: &[u8]) -> Option<Vec<u8>> {
    let mut dec = ZlibDecoder::new(data);
    let mut out = Vec::new();
    dec.read_to_end(&mut out).ok()?;
    Some(out)
}

/// 以指定压缩级别写出 zlib 流。
fn zlib_compress(data: &[u8], level: u32) -> Vec<u8> {
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::new(level));
    enc.write_all(data).expect("zlib 压缩写入失败");
    enc.finish().expect("zlib 压缩结束失败")
}

/// 纯标准库 PNG 字节解码 → `(宽, 高, RGBA 字节)`，失败返回 `None`。
///
/// 与 Python `imgio.decode_png_rgba_bytes` 一致：只支持 8 位、非隔行，
/// 调色板图的 alpha 取 tRNS；对真彩 / 灰度的 tRNS 色键不处理。
pub fn decode_png_rgba_bytes(data: &[u8]) -> Option<(u32, u32, Vec<u8>)> {
    let parsed = parse_png(data, false)?;
    let w = parsed.width as usize;
    let h = parsed.height as usize;
    let npix = w.checked_mul(h)?;
    if parsed.color_type == 6 {
        return Some((parsed.width, parsed.height, parsed.pixels));
    }
    let mut out = vec![0u8; npix.checked_mul(4)?];
    match parsed.color_type {
        2 => {
            for i in 0..npix {
                out[i * 4] = parsed.pixels[i * 3];
                out[i * 4 + 1] = parsed.pixels[i * 3 + 1];
                out[i * 4 + 2] = parsed.pixels[i * 3 + 2];
                out[i * 4 + 3] = 255;
            }
        }
        4 => {
            for i in 0..npix {
                let g = parsed.pixels[i * 2];
                out[i * 4] = g;
                out[i * 4 + 1] = g;
                out[i * 4 + 2] = g;
                out[i * 4 + 3] = parsed.pixels[i * 2 + 1];
            }
        }
        0 => {
            for i in 0..npix {
                let g = parsed.pixels[i];
                out[i * 4] = g;
                out[i * 4 + 1] = g;
                out[i * 4 + 2] = g;
                out[i * 4 + 3] = 255;
            }
        }
        _ => {
            // Python 的 _parse_png 返回 tRNS，调色板图解码时用作每索引的 alpha。
            let trns = parsed.trns.as_ref();
            let plte = parsed.plte.as_ref()?;
            let n_pal = plte.len() / 3;
            for i in 0..npix {
                let pi = parsed.pixels[i] as usize;
                let base = i * 4;
                if pi < n_pal {
                    let o = pi * 3;
                    out[base] = plte[o];
                    out[base + 1] = plte[o + 1];
                    out[base + 2] = plte[o + 2];
                }
                out[base + 3] = match trns {
                    Some(t) if pi < t.len() => t[pi],
                    _ => 255,
                };
            }
        }
    }
    Some((parsed.width, parsed.height, out))
}

/// 纯标准库 PNG 文件解码 → `(宽, 高, RGBA 字节)`，失败返回 `None`。
pub fn decode_png_rgba(src: impl AsRef<Path>) -> Option<(u32, u32, Vec<u8>)> {
    let data = fs::read(src).ok()?;
    decode_png_rgba_bytes(&data)
}

/// 已解码 RGBA 像素的 alpha 统计，对应 Python `imgio.png_alpha_stats_image(im)`。
///
/// 输入必须是带 alpha 的 RGBA 像素（每像素 4 字节，按行排列）；返回
/// `(像素数, alpha < 250 的像素数, 10 < alpha < 245 的像素数)`。是否需要 alpha
/// 通道由调用方按图片模式判断（与 Python 的 `None` 返回对应）。
pub fn alpha_stats_from_rgba(rgba: &[u8]) -> AlphaStats {
    let mut n = 0u64;
    let mut trans = 0u64;
    let mut mid = 0u64;
    for px in rgba.chunks_exact(4) {
        n += 1;
        let a = px[3];
        if a < 250 {
            trans += 1;
            if a > 10 && a < 245 {
                mid += 1;
            }
        }
    }
    (n, trans, mid)
}

/// 判断图片是否带 alpha 模式（供 `load_alpha` 使用，近似 Pillow 的 `im.info` 判断）。
pub(crate) fn has_alpha_for_load(data: &[u8], fmt: ImageFormat, img: &DynamicImage) -> bool {
    match fmt {
        ImageFormat::Png => match png_meta(data) {
            Some(m) => m.color_type == 4 || m.color_type == 6 || m.has_trns,
            None => false,
        },
        ImageFormat::Tga => tga_pillow_mode_has_alpha(data),
        ImageFormat::Gif => img.to_rgba8().pixels().any(|p| p[3] < 255),
        _ => img.color().has_alpha(),
    }
}

/// 判断图片是否带 alpha 通道（供去 alpha 的 Pillow 分支使用）。
pub(crate) fn has_alpha_for_strip(data: &[u8], fmt: ImageFormat, img: &DynamicImage) -> bool {
    match fmt {
        ImageFormat::Png => match png_meta(data) {
            Some(m) => m.color_type == 4 || m.color_type == 6 || (m.color_type == 3 && m.has_trns),
            None => false,
        },
        ImageFormat::Tga => tga_pillow_mode_has_alpha(data),
        ImageFormat::Gif => img.to_rgba8().pixels().any(|p| p[3] < 255),
        _ => img.color().has_alpha(),
    }
}

/// TGA 在 Pillow 里的模式是否带 alpha（只看文件头的图像类型与位深）。
///
/// 真彩 24 位是 RGB，16 / 32 位是 RGBA；灰度 16 位是 LA，8 位是 L；
/// 颜色映射图是 P（是否透明取决于调色板，Pillow 的 TGA 插件不给 transparency）。
pub(crate) fn tga_pillow_mode_has_alpha(data: &[u8]) -> bool {
    if data.len() < 18 {
        return false;
    }
    let img_type = data[2];
    let depth = data[16];
    match img_type {
        2 | 10 => depth != 24,
        3 | 11 => depth == 16,
        _ => false,
    }
}

/// 按字节头猜测图片格式（含 Pillow 能按内容识别的 TGA 启发式）。
pub(crate) fn guess_image_format(data: &[u8]) -> Option<ImageFormat> {
    if looks_like_tga(data) {
        return Some(ImageFormat::Tga);
    }
    image::guess_format(data).ok()
}

/// 判断数据头是否符合 Python `decode_image` 认的 TGA 特征。
pub(crate) fn looks_like_tga(data: &[u8]) -> bool {
    data.len() > 18 && matches!(data[2], 2 | 3 | 10 | 11) && matches!(data[1], 0 | 1)
}

/// 按指定格式用 `image` crate 解码成动态图像。
pub(crate) fn decode_dynamic(data: &[u8], fmt: ImageFormat) -> Option<DynamicImage> {
    image::load_from_memory_with_format(data, fmt).ok()
}

/// 按 Pillow 的 16 位真彩 TGA 语义解码成 RGBA。
///
/// Pillow 对 16 位真彩 TGA（类型 2 / 10）固定返回 RGBA：每像素 5-5-5 位色彩
/// 加 1 位属性位，5 位分量按 `v * 255 / 31` 向下取整展开；bit15 置位时 alpha 为 0，
/// 清零时 alpha 为 255（与 Pillow 的 `"BGRA;15Z"` 解包结果一致）。
/// `image` crate 会把 16 位 TGA 当成无 alpha 的 RGB8 且四舍五入，故这里单独实现。
pub(crate) fn decode_tga16_rgba(data: &[u8]) -> Option<(u32, u32, Vec<u8>)> {
    if data.len() < 18 {
        return None;
    }
    let id_len = data[0] as usize;
    let img_type = data[2];
    let width = u16::from_le_bytes([data[12], data[13]]) as usize;
    let height = u16::from_le_bytes([data[14], data[15]]) as usize;
    let depth = data[16];
    let desc = data[17];
    if !matches!(img_type, 2 | 10) || depth != 16 || width == 0 || height == 0 {
        return None;
    }
    let p0 = 18usize.checked_add(id_len)?;
    let npix = width.checked_mul(height)?;
    let raw = if img_type == 2 {
        let need = npix.checked_mul(2)?;
        let end = p0.checked_add(need)?;
        if end > data.len() {
            return None;
        }
        data[p0..end].to_vec()
    } else {
        if p0 > data.len() {
            return None;
        }
        tga_decode_rle(&data[p0..], width, height, 16)
    };
    if raw.len() < npix.checked_mul(2)? {
        return None;
    }
    let top = desc & 0x20 != 0;
    let flip_h = desc & 0x10 != 0;
    let mut out = vec![0u8; npix.checked_mul(4)?];
    for sy in 0..height {
        let y = if top { sy } else { height - 1 - sy };
        for sx in 0..width {
            let x = if flip_h { width - 1 - sx } else { sx };
            let i = sy * width + sx;
            let v = raw[i * 2] as u32 | ((raw[i * 2 + 1] as u32) << 8);
            let b = ((v & 0x1F) * 255 / 31) as u8;
            let g = (((v >> 5) & 0x1F) * 255 / 31) as u8;
            let r = (((v >> 10) & 0x1F) * 255 / 31) as u8;
            let a = if v & 0x8000 != 0 { 0 } else { 255 };
            let o = (y * width + x) * 4;
            out[o] = r;
            out[o + 1] = g;
            out[o + 2] = b;
            out[o + 3] = a;
        }
    }
    Some((width as u32, height as u32, out))
}

/// 按图片字节头猜测格式并解码。
pub(crate) fn decode_dynamic_guessed(data: &[u8]) -> Option<(ImageFormat, DynamicImage)> {
    let fmt = guess_image_format(data)?;
    if fmt == ImageFormat::Tga && data.len() >= 18 && matches!(data[2], 2 | 10) && data[16] == 16 {
        let (w, h, rgba) = decode_tga16_rgba(data)?;
        let img = image::RgbaImage::from_raw(w, h, rgba)?;
        return Some((fmt, DynamicImage::ImageRgba8(img)));
    }
    let img = match decode_dynamic(data, fmt) {
        Some(img) => img,
        None if fmt == ImageFormat::Tga => {
            // Pillow 不检查 24 位 TGA 的 alpha 位；image 的 TGA 解码器会因此拒绝
            // 纯标准库去 alpha 写出的文件（保留原 desc）。回退到移植的 decode_image。
            let png = crate::vrmio::decode_image(data)?;
            image::load_from_memory(&png).ok()?
        }
        None => return None,
    };
    Some((fmt, img))
}

/// 按 RGBA 行数据编码 8 位 RGBA PNG（每行一个 filter type 0，zlib 级别 6）。
///
/// 对应 Python `vrmio.encode_png(width, height, rows_rgba)`；`rows_rgba` 每项
/// 应为一行 `width * 4` 字节。编码结果与 Python 的压缩字节不要求逐字节相同。
pub fn encode_png_rgba_rows<S: AsRef<[u8]>>(width: u32, height: u32, rows_rgba: &[S]) -> Vec<u8> {
    encode_png_rows(width, height, 6, rows_rgba.iter().map(|r| r.as_ref()))
}

/// 内部通用 PNG 编码：按指定 color_type 与逐行字节写 PNG。
pub(crate) fn encode_png_rows<'a, I>(width: u32, height: u32, color_type: u8, rows: I) -> Vec<u8>
where
    I: IntoIterator<Item = &'a [u8]>,
{
    let mut raw = Vec::new();
    for row in rows {
        raw.push(0);
        raw.extend_from_slice(row);
    }
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = color_type;
    let mut out = Vec::new();
    out.extend_from_slice(&PNG_MAGIC);
    out.extend_from_slice(&png_chunk(b"IHDR", &ihdr));
    let comp = zlib_compress(&raw, 6);
    out.extend_from_slice(&png_chunk(b"IDAT", &comp));
    out.extend_from_slice(&png_chunk(b"IEND", &[]));
    out
}

/// 把连续像素数据按行切成 PNG 写入（`color_type` 6=RGBA、2=RGB、0=灰度、4=灰度+alpha）。
pub(crate) fn encode_png_flat(width: u32, height: u32, color_type: u8, data: &[u8]) -> Vec<u8> {
    let channels: usize = match color_type {
        0 | 3 => 1,
        2 => 3,
        4 => 2,
        _ => 4,
    };
    let stride = width as usize * channels;
    if stride == 0 {
        let empty: &[u8] = &[];
        return encode_png_rows(
            width,
            height,
            color_type,
            std::iter::repeat(empty).take(height as usize),
        );
    }
    let rows = data.chunks(stride).take(height as usize);
    encode_png_rows(width, height, color_type, rows)
}

/// 纯标准库 PNG 字节去 alpha → 新的不透明 PNG 字节；原图已不透明或无法处理时返回 `None`。
///
/// 对应 Python `_strip_png_alpha_bytes`：RGBA → RGB、灰度+alpha → 灰度，
/// 调色板 → 真彩 RGB，并保留其它非图像 chunk；不保留 tRNS。
pub fn strip_png_alpha_bytes(data: &[u8]) -> Option<Vec<u8>> {
    if data.len() < 8 || data[..8] != PNG_MAGIC {
        return None;
    }
    let parsed = parse_png(data, true)?;
    let w = parsed.width as usize;
    let h = parsed.height as usize;
    let npix = w.checked_mul(h)?;
    let (new_ct, new_pixels): (u8, Vec<u8>) = match parsed.color_type {
        6 => {
            let mut new = vec![0u8; npix.checked_mul(3)?];
            for i in 0..npix {
                new[i * 3] = parsed.pixels[i * 4];
                new[i * 3 + 1] = parsed.pixels[i * 4 + 1];
                new[i * 3 + 2] = parsed.pixels[i * 4 + 2];
            }
            (2, new)
        }
        4 => {
            let mut new = vec![0u8; npix];
            for i in 0..npix {
                new[i] = parsed.pixels[i * 2];
            }
            (0, new)
        }
        3 => {
            let plte = parsed.plte.as_ref()?;
            let n_pal = plte.len() / 3;
            let mut new = vec![0u8; npix.checked_mul(3)?];
            for i in 0..npix {
                let pi = parsed.pixels[i] as usize;
                if pi < n_pal {
                    let o = pi * 3;
                    let b = i * 3;
                    new[b] = plte[o];
                    new[b + 1] = plte[o + 1];
                    new[b + 2] = plte[o + 2];
                }
            }
            (2, new)
        }
        _ => return None,
    };
    let ch_out: usize = match new_ct {
        0 => 1,
        _ => 3,
    };
    let nstride = w.checked_mul(ch_out)?;
    let mut raw = vec![0u8; h.checked_mul(nstride.checked_add(1)?)?];
    for y in 0..h {
        let dst = y * (nstride + 1);
        raw[dst] = 0;
        raw[dst + 1..dst + 1 + nstride]
            .copy_from_slice(&new_pixels[y * nstride..(y + 1) * nstride]);
    }
    let comp = zlib_compress(&raw, 9);
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&parsed.width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&parsed.height.to_be_bytes());
    ihdr[8] = 8;
    ihdr[9] = new_ct;
    let mut out = Vec::new();
    out.extend_from_slice(&PNG_MAGIC);
    out.extend_from_slice(&png_chunk(b"IHDR", &ihdr));
    for (typ, cdata) in &parsed.other {
        out.extend_from_slice(&png_chunk(typ, cdata));
    }
    out.extend_from_slice(&png_chunk(b"IDAT", &comp));
    out.extend_from_slice(&png_chunk(b"IEND", &[]));
    Some(out)
}

/// TGA RLE 解码的纯标准库辅助函数（对应 `_tga_decode_rle`）。
fn tga_decode_rle(pix: &[u8], width: usize, height: usize, depth: usize) -> Vec<u8> {
    let bpp = depth / 8;
    let want = width.saturating_mul(height).saturating_mul(bpp);
    let mut out = Vec::new();
    let mut i = 0usize;
    while out.len() < want && i < pix.len() {
        let h = pix[i];
        i += 1;
        let run = (h & 0x7F) as usize + 1;
        if h & 0x80 != 0 {
            let chunk_end = (i + bpp).min(pix.len());
            let chunk = &pix[i.min(pix.len())..chunk_end];
            i += bpp;
            for _ in 0..run {
                out.extend_from_slice(chunk);
            }
        } else {
            let ln = run * bpp;
            let end = i.saturating_add(ln).min(pix.len());
            out.extend_from_slice(&pix[i.min(pix.len())..end]);
            i += ln;
        }
    }
    out
}

/// 纯标准库 TGA 去 alpha：写出未压缩 24 位 TGA（对应 `_strip_tga_alpha`）。
fn strip_tga_alpha_file(src: &Path, dst: &Path) -> StripAlphaResult {
    let data = match fs::read(src) {
        Ok(d) => d,
        Err(_) => return StripAlphaResult::Failed,
    };
    if data.len() < 18 {
        return StripAlphaResult::Failed;
    }
    let id_len = data[0] as usize;
    let cmap_type = data[1];
    let img_type = data[2];
    if !matches!(img_type, 1 | 2 | 3 | 9 | 10 | 11) || !matches!(data[16], 16 | 24 | 32) {
        return match fs::copy(src, dst) {
            Ok(_) => StripAlphaResult::NoAlpha,
            Err(_) => StripAlphaResult::Failed,
        };
    }
    let width = u16::from_le_bytes([data[12], data[13]]) as usize;
    let height = u16::from_le_bytes([data[14], data[15]]) as usize;
    let depth = data[16] as usize;
    let desc = data[17];
    if width == 0 || height == 0 || width > 8192 || height > 8192 {
        return match fs::copy(src, dst) {
            Ok(_) => StripAlphaResult::NoAlpha,
            Err(_) => StripAlphaResult::Failed,
        };
    }
    let cmap_len = u16::from_le_bytes([data[3], data[4]]) as usize;
    let cmap_entry = data[7] as usize;
    let mut off = 18 + id_len;
    if cmap_type != 0 {
        off = off.saturating_add(cmap_len.saturating_mul(cmap_entry / 8));
    }
    let pix_raw = if off < data.len() { &data[off..] } else { &[] };
    let pix = if matches!(img_type, 9 | 10 | 11) {
        tga_decode_rle(pix_raw, width, height, depth)
    } else {
        pix_raw.to_vec()
    };
    let bpp_in = depth / 8;
    let n = width * height;
    let need = n * bpp_in;
    let mut pix = pix;
    if pix.len() < need {
        pix.resize(need, 0);
    }
    let had_alpha = depth == 16 || depth == 32;
    let mut out = vec![0u8; n * 3];
    if depth == 32 {
        for i in 0..n {
            out[i * 3] = pix[i * 4];
            out[i * 3 + 1] = pix[i * 4 + 1];
            out[i * 3 + 2] = pix[i * 4 + 2];
        }
    } else if depth == 24 {
        out.copy_from_slice(&pix[..need]);
    } else {
        // 16 位 1555/555：去掉 alpha 位，把 5 位分量扩到 8 位 BGR。
        for i in 0..n {
            let base = i * 2;
            let v = pix[base] as u32 | ((pix[base + 1] as u32) << 8);
            let r = (((v >> 10) & 0x1F) * 255 + 15) / 31;
            let g = (((v >> 5) & 0x1F) * 255 + 15) / 31;
            let b = ((v & 0x1F) * 255 + 15) / 31;
            let o = i * 3;
            out[o] = b as u8;
            out[o + 1] = g as u8;
            out[o + 2] = r as u8;
        }
    }
    let mut hdr = [0u8; 18];
    hdr[2] = 2;
    hdr[12..14].copy_from_slice(&(width as u16).to_le_bytes());
    hdr[14..16].copy_from_slice(&(height as u16).to_le_bytes());
    hdr[16] = 24;
    hdr[17] = desc;
    let mut body = Vec::with_capacity(18 + out.len());
    body.extend_from_slice(&hdr);
    body.extend_from_slice(&out);
    if fs::write(dst, body).is_err() {
        return StripAlphaResult::Failed;
    }
    if had_alpha {
        StripAlphaResult::Stripped
    } else {
        StripAlphaResult::NoAlpha
    }
}

/// 纯标准库 PNG 文件去 alpha（对应 `_strip_png_alpha`）。
fn strip_png_alpha_file(src: &Path, dst: &Path) -> StripAlphaResult {
    let data = match fs::read(src) {
        Ok(d) => d,
        Err(_) => return StripAlphaResult::Failed,
    };
    if data.len() < 8 || data[..8] != PNG_MAGIC {
        return StripAlphaResult::Failed;
    }
    match strip_png_alpha_bytes(&data) {
        Some(out) => match fs::write(dst, out) {
            Ok(_) => StripAlphaResult::Stripped,
            Err(_) => StripAlphaResult::Failed,
        },
        None => match fs::copy(src, dst) {
            Ok(_) => StripAlphaResult::NoAlpha,
            Err(_) => StripAlphaResult::Failed,
        },
    }
}

/// 纯标准库去 alpha（支持 MMD 常用的 PNG 与 TGA，对应 Python `strip_alpha_pure`）。
pub fn strip_alpha_pure(src: impl AsRef<Path>, dst: impl AsRef<Path>) -> StripAlphaResult {
    let src = src.as_ref();
    let dst = dst.as_ref();
    let mut head = [0u8; 18];
    let head_len = match fs::File::open(src).and_then(|mut f| f.read(&mut head)) {
        Ok(n) => n,
        Err(_) => return StripAlphaResult::Failed,
    };
    if head_len >= 8 && head[..8] == PNG_MAGIC {
        return strip_png_alpha_file(src, dst);
    }
    if head_len >= 18
        && matches!(head[2], 1 | 2 | 3 | 9 | 10 | 11)
        && matches!(head[16], 16 | 24 | 32)
    {
        return strip_tga_alpha_file(src, dst);
    }
    match fs::copy(src, dst) {
        Ok(_) => StripAlphaResult::NoAlpha,
        Err(_) => StripAlphaResult::Failed,
    }
}

/// 把 RGB 像素编码成未压缩 24 位 DDS（对应 Pillow 保存 `.dds` 时写出的格式）。
fn encode_dds_rgb(width: u32, height: u32, rgb: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; 128 + width as usize * height as usize * 3];
    out[..4].copy_from_slice(b"DDS ");
    let mut put = |off: usize, v: u32| {
        out[off..off + 4].copy_from_slice(&v.to_le_bytes());
    };
    put(4, 124);
    put(8, 0x0000_100F);
    put(12, height);
    put(16, width);
    put(20, width * 3);
    put(28, 0);
    put(76, 32);
    put(80, 0x40);
    put(84, 0);
    put(88, 24);
    put(92, 0x00FF_0000);
    put(96, 0x0000_FF00);
    put(100, 0x0000_00FF);
    put(104, 0);
    put(108, 0x1000);
    drop(put);
    for (dst, src) in out[128..].chunks_exact_mut(3).zip(rgb.chunks_exact(3)) {
        dst[0] = src[2];
        dst[1] = src[1];
        dst[2] = src[0];
    }
    out
}

/// 把不透明 RGB 像素按目标扩展名保存成图片（模拟 Pillow `im.convert("RGB").save(dst)` 的格式选择）。
fn save_rgb_to_path(img: &image::RgbImage, dst: &Path) -> Result<(), image::ImageError> {
    let fmt = ImageFormat::from_path(dst)?;
    if fmt == ImageFormat::Dds {
        // `image` crate 没有 DDS 编码器；Pillow 能保存未压缩 DDS，这里补一个等价实现。
        let dds = encode_dds_rgb(img.width(), img.height(), img.as_raw());
        return fs::write(dst, dds).map_err(image::ImageError::IoError);
    }
    img.save_with_format(dst, fmt)
}

/// 去掉贴图的透明通道写出到 `dst`（对应 Python `imgio.strip_alpha`）。
///
/// 对应 Pillow 分支：能解码且带 alpha 模式时转 RGB 保存到 `dst`；没有 alpha
/// 时原样拷贝并返回 [`StripAlphaResult::NoAlpha`]；打不开或写不了返回 `Failed`。
pub fn strip_alpha(src: impl AsRef<Path>, dst: impl AsRef<Path>) -> StripAlphaResult {
    let src = src.as_ref();
    let dst = dst.as_ref();
    let data = match fs::read(src) {
        Ok(d) => d,
        Err(_) => return StripAlphaResult::Failed,
    };
    if data.starts_with(b"DDS ") {
        // Pillow 能解的 DDS 按它的模式处理；DXT1 的透明位要保留，所以走 vrmio 的 DDS 路径。
        let Some((w, h, rgba, has_alpha)) = crate::vrmio::dds_pillow_rgba(&data) else {
            return StripAlphaResult::Failed;
        };
        if has_alpha {
            let mut rgb = Vec::with_capacity(rgba.len() / 4 * 3);
            for px in rgba.chunks_exact(4) {
                rgb.extend_from_slice(&px[..3]);
            }
            let Some(img) = image::RgbImage::from_raw(w, h, rgb) else {
                return StripAlphaResult::Failed;
            };
            return match save_rgb_to_path(&img, dst) {
                Ok(_) => StripAlphaResult::Stripped,
                Err(_) => StripAlphaResult::Failed,
            };
        }
        return match fs::copy(src, dst) {
            Ok(_) => StripAlphaResult::NoAlpha,
            Err(_) => StripAlphaResult::Failed,
        };
    }
    let (fmt, img) = match decode_dynamic_guessed(&data) {
        Some(v) => v,
        None => return StripAlphaResult::Failed,
    };
    if has_alpha_for_strip(&data, fmt, &img) {
        let rgb = img.to_rgb8();
        match save_rgb_to_path(&rgb, dst) {
            Ok(_) => StripAlphaResult::Stripped,
            Err(_) => StripAlphaResult::Failed,
        }
    } else {
        match fs::copy(src, dst) {
            Ok(_) => StripAlphaResult::NoAlpha,
            Err(_) => StripAlphaResult::Failed,
        }
    }
}

/// 在内存中去掉图像字节的 alpha 通道 → `(新字节, mime)`。
///
/// 对应 Python `imgio.strip_alpha_bytes`：JPEG 或空数据原样返回；带 alpha 模式
/// 的图转成不透明 RGB PNG；本来不透明或解码失败原样返回。
pub fn strip_alpha_bytes(data: &[u8], mime: &str) -> (Vec<u8>, String) {
    if data.is_empty() || mime == "image/jpeg" {
        return (data.to_vec(), mime.to_string());
    }
    if data.starts_with(b"DDS ") {
        if let Some((w, h, rgba, has_alpha)) = crate::vrmio::dds_pillow_rgba(data) {
            if has_alpha {
                let mut rgb = Vec::with_capacity(rgba.len() / 4 * 3);
                for px in rgba.chunks_exact(4) {
                    rgb.extend_from_slice(&px[..3]);
                }
                return (encode_png_flat(w, h, 2, &rgb), "image/png".to_string());
            }
            return (data.to_vec(), mime.to_string());
        }
        return (data.to_vec(), mime.to_string());
    }
    if let Some((fmt, img)) = decode_dynamic_guessed(data) {
        if has_alpha_for_strip(data, fmt, &img) {
            let rgb = img.to_rgb8();
            let png = encode_png_flat(rgb.width(), rgb.height(), 2, rgb.as_raw());
            return (png, "image/png".to_string());
        }
        return (data.to_vec(), mime.to_string());
    }
    // Pillow 分支解不开时纯标准库版只处理 PNG；这里保留同样的回退能力。
    if data.len() >= 8 && data[..8] == PNG_MAGIC {
        if let Some(out) = strip_png_alpha_bytes(data) {
            return (out, "image/png".to_string());
        }
    }
    (data.to_vec(), mime.to_string())
}

/// 拷贝贴图到 `dst`；`remove_alpha=true` 时尝试写成不透明 RGB，失败回退原样拷贝。
///
/// 对应 Python `imgio.copy_texture`，返回值与 Python 的字符串相同：
/// `"stripped"` / `"no_alpha"` / `"copied"`；拷贝本身失败返回 IO 错误。
pub fn copy_texture(
    src: impl AsRef<Path>,
    dst: impl AsRef<Path>,
    remove_alpha: bool,
) -> std::io::Result<&'static str> {
    let src = src.as_ref();
    let dst = dst.as_ref();
    if remove_alpha {
        match strip_alpha(src, dst) {
            StripAlphaResult::Stripped => return Ok("stripped"),
            StripAlphaResult::NoAlpha => return Ok("no_alpha"),
            StripAlphaResult::Failed => {}
        }
    }
    fs::copy(src, dst)?;
    Ok("copied")
}

/// 贴图瘦身时 JPEG 的质量（对应 Python `textures.JPEG_QUALITY`）。
pub const TEXTURE_JPEG_QUALITY: u8 = 90;

/// 把连续 RGB 像素编码为 JPEG。
///
/// 质量由 `quality` 指定（贴图瘦身用 90）。`image` crate 的 JPEG 编码器固定
/// 使用 4:2:2 采样，和 Pillow 的 `subsampling=0`（4:4:4）在像素上会有细微差别。
pub fn encode_jpeg_rgb(width: u32, height: u32, rgb: &[u8], quality: u8) -> Option<Vec<u8>> {
    let img = image::RgbImage::from_raw(width, height, rgb.to_vec())?;
    let mut out = Vec::new();
    {
        let mut enc = JpegEncoder::new_with_quality(&mut out, quality);
        enc.encode_image(&img).ok()?;
    }
    Some(out)
}

/// 按 Python `round()` 的「四舍六入五成双」取整（只用于正数尺寸计算）。
fn round_half_even(x: f64) -> u32 {
    let f = x.floor();
    let d = x - f;
    let r = if d < 0.5 {
        f
    } else if d > 0.5 {
        f + 1.0
    } else if (f as u64) % 2 == 0 {
        f
    } else {
        f + 1.0
    };
    r as u32
}

/// 贴图瘦身：限制最大边长、把不透明贴图另存 JPEG（移植 `convert/vrmconv/textures.py` 的 `Optimizer`）。
///
/// Pillow 的缩放与 JPEG 编码在这里分别用 `image` crate 的 Lanczos3 与 JPEG 编码器实现；
/// 只有完全不透明的图才会转 JPEG（带透明通道的图保留 PNG）。统计字段 `before` / `after`
/// 是处理前后字节总数，`changed` 是确实变小的张数（按输出字节是否与原数据相同判断）。
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TextureOptimizer {
    /// 最大边长；0 表示不缩放。
    pub max_size: u32,
    /// 不透明贴图是否改存 JPEG。
    pub jpeg: bool,
    /// 处理前字节总数。
    pub before: u64,
    /// 处理后字节总数。
    pub after: u64,
    /// 被改动（瘦身）的贴图张数。
    pub changed: u64,
}

impl TextureOptimizer {
    /// 创建瘦身器，对应 Python `Optimizer(max_size=0, jpeg=False)`。
    pub fn new(max_size: u32, jpeg: bool) -> Self {
        TextureOptimizer {
            max_size,
            jpeg,
            before: 0,
            after: 0,
            changed: 0,
        }
    }

    /// 是否启用了任何瘦身项目（对应 Python `Optimizer.active`）。
    pub fn active(&self) -> bool {
        self.max_size > 0 || self.jpeg
    }

    /// 只做处理、不计数；失败或没有变化时原样返回 `(data, mime)`。
    pub fn process(&self, data: &[u8], mime: &str) -> (Vec<u8>, String) {
        if self.active() {
            if let Some(out) = self.process_inner(data, mime) {
                return out;
            }
        }
        (data.to_vec(), mime.to_string())
    }

    /// 实际处理一张贴图；不需要改动时返回 `None`（调用方回退原数据）。
    fn process_inner(&self, data: &[u8], mime: &str) -> Option<(Vec<u8>, String)> {
        let mut img = if data.starts_with(b"DDS ") {
            let (w, h, rgba, _) = crate::vrmio::dds_pillow_rgba(data)?;
            DynamicImage::ImageRgba8(image::RgbaImage::from_raw(w, h, rgba)?)
        } else {
            decode_dynamic_guessed(data)?.1
        };
        let mut w = img.width();
        let mut h = img.height();
        let mut resized = false;
        if self.max_size > 0 && w.max(h) > self.max_size {
            let k = self.max_size as f64 / w.max(h) as f64;
            let nw = round_half_even(w as f64 * k).max(1);
            let nh = round_half_even(h as f64 * k).max(1);
            if !matches!(
                img.color(),
                ColorType::Rgb8 | ColorType::Rgba8 | ColorType::L8 | ColorType::La8
            ) {
                img = DynamicImage::ImageRgba8(img.to_rgba8());
            }
            img = img.resize_exact(nw, nh, image::imageops::FilterType::Lanczos3);
            w = nw;
            h = nh;
            resized = true;
        }
        let opaque = if img.color().has_alpha() {
            img.to_rgba8().pixels().all(|p| p[3] >= 255)
        } else {
            true
        };
        if self.jpeg && opaque {
            let rgb = img.to_rgb8();
            if let Some(buf) = encode_jpeg_rgb(w, h, rgb.as_raw(), TEXTURE_JPEG_QUALITY) {
                if resized || buf.len() < data.len() {
                    return Some((buf, "image/jpeg".to_string()));
                }
            }
        }
        if !resized {
            return None;
        }
        if mime == "image/jpeg" && opaque {
            let rgb = img.to_rgb8();
            return encode_jpeg_rgb(w, h, rgb.as_raw(), TEXTURE_JPEG_QUALITY)
                .map(|buf| (buf, "image/jpeg".to_string()));
        }
        if opaque {
            let rgb = img.to_rgb8();
            Some((
                encode_png_flat(w, h, 2, rgb.as_raw()),
                "image/png".to_string(),
            ))
        } else {
            let rgba = img.to_rgba8();
            Some((
                encode_png_flat(w, h, 6, rgba.as_raw()),
                "image/png".to_string(),
            ))
        }
    }

    /// 把一次 `process` 的结果记入统计并原样返回，对应 Python `Optimizer.account`。
    pub fn account(&mut self, data: &[u8], out: (Vec<u8>, String)) -> (Vec<u8>, String) {
        self.before += data.len() as u64;
        self.after += out.0.len() as u64;
        if out.0 != data {
            self.changed += 1;
        }
        out
    }

    /// 一行瘦身摘要；没有改动时返回 `None`（对应 Python `Optimizer.summary`）。
    pub fn summary(&self) -> Option<String> {
        if self.changed == 0 {
            return None;
        }
        let size = if self.max_size > 0 {
            format!("最大边长 {}", self.max_size)
        } else {
            String::new()
        };
        let sep = if self.max_size > 0 && self.jpeg {
            "、"
        } else {
            ""
        };
        let jpeg = if self.jpeg { "不透明转 JPEG" } else { "" };
        Some(format!(
            "贴图：{} 张瘦身（{}{}{}）{:.1} MB → {:.1} MB",
            self.changed,
            size,
            sep,
            jpeg,
            self.before as f64 / 1_048_576.0,
            self.after as f64 / 1_048_576.0
        ))
    }
}

/// 读取图片并用 `image` crate 解码，提取 alpha 与 PNG 统计（对应 Python `imgio.load_alpha`）。
///
/// `got` 为 `None` 表示文件读不了或解码失败；`png` 区分本次未统计（非 PNG / 解码失败）
/// 与统计结果。alpha 判定按 Pillow 的模式语义：带 alpha 通道或带 tRNS 的图片给出
/// alpha 字节，其余图片的 `alpha` 为 `None`（全不透明）。
pub fn load_alpha(src: impl AsRef<Path>) -> LoadedAlpha {
    let data = match fs::read(src) {
        Ok(d) => d,
        Err(_) => {
            return LoadedAlpha {
                got: None,
                png: PngAlpha::NotComputed,
            }
        }
    };
    if data.starts_with(b"DDS ") {
        let Some((w, h, rgba, has_alpha)) = crate::vrmio::dds_pillow_rgba(&data) else {
            return LoadedAlpha {
                got: None,
                png: PngAlpha::NotComputed,
            };
        };
        let alpha = if has_alpha {
            Some(rgba.chunks_exact(4).map(|p| p[3]).collect())
        } else {
            None
        };
        return LoadedAlpha {
            got: Some(AlphaInfo {
                width: w,
                height: h,
                alpha,
            }),
            png: PngAlpha::NotComputed,
        };
    }
    let (fmt, img) = match decode_dynamic_guessed(&data) {
        Some(v) => v,
        None => {
            return LoadedAlpha {
                got: None,
                png: PngAlpha::NotComputed,
            }
        }
    };
    let has_alpha = has_alpha_for_load(&data, fmt, &img);
    let rgba = img.to_rgba8();
    let alpha = if has_alpha {
        Some(rgba.as_raw().chunks_exact(4).map(|p| p[3]).collect())
    } else {
        None
    };
    let png = if fmt == ImageFormat::Png {
        match crate::vrmio::png_alpha_stats(&data) {
            Some(stats) => PngAlpha::Stats(stats),
            None => PngAlpha::NoAlpha,
        }
    } else {
        PngAlpha::NotComputed
    };
    LoadedAlpha {
        got: Some(AlphaInfo {
            width: rgba.width(),
            height: rgba.height(),
            alpha,
        }),
        png,
    }
}
