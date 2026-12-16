//! 独立的 FBX（7.x）读取器：二进制与 ASCII 两种格式都读。
//!
//! 移植自 `formats/fbx_reader.py`。不需要 Autodesk FBX SDK，也不需要 Blender；
//! 实现了记录树 + 属性解码，包含 zlib 压缩数组。ASCII FBX 解析后会按长度把
//! 数组子节点折叠回父节点的属性里，使两种格式得到同一棵 [`FbxNode`] 树。
//!
//! 数值语义与 Python 版一致：整型属性是 `i64`，浮点属性和 `f`/`d` 数组是
//! `f64`，`i`/`l` 数组是 `i64`，字节数组（`R` 与 `c` 数组）保留原始字节或
//! 整数序列。

use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::path::Path;

use flate2::read::ZlibDecoder;

/// FBX 读取错误。
#[derive(Debug, thiserror::Error)]
pub enum FbxError {
    /// 文件读写失败。
    #[error("读取 FBX 失败：{0}")]
    Io(#[from] std::io::Error),
    /// 给了二进制入口，但文件头不是二进制 FBX。
    #[error("not a binary FBX")]
    NotBinary,
    /// 数据不足（截断的文件）。
    #[error("FBX 数据不完整：{0}")]
    Truncated(&'static str),
    /// 遇到未知的属性类型标记。
    #[error("未知的 FBX 属性类型 {0:?}（偏移 {1}）")]
    UnknownProperty(char, usize),
    /// zlib 解压失败。
    #[error("zlib 解压失败：{0}")]
    Zlib(String),
    /// 自动识别后既不是二进制，也解析不出任何 ASCII 节点。
    #[error("既不是二进制 FBX，也解析不出 ASCII FBX 节点：{0}")]
    NotFbx(String),
}

/// 一个 FBX 属性值。
///
/// 对应 Python 版 `_read_prop` 的返回值：`Y/C/I/L` 为 [`FbxProp::Int`]，
/// `F/D` 为 [`FbxProp::Float`]，`S` 为 [`FbxProp::Str`]，`R` 为
/// [`FbxProp::Bytes`]，`i/l/c` 数组为 [`FbxProp::IntArray`]，`f/d` 数组为
/// [`FbxProp::FloatArray`]。
#[derive(Clone, Debug, PartialEq)]
pub enum FbxProp {
    /// 整数标量（Y / C / I / L）。
    Int(i64),
    /// 浮点标量（F / D）。
    Float(f64),
    /// 字符串（S，utf-8 解码失败时用替换字符）。
    Str(String),
    /// 原始字节（R）。
    Bytes(Vec<u8>),
    /// 整数数组（i / l / c）。
    IntArray(Vec<i64>),
    /// 浮点数组（f / d）。
    FloatArray(Vec<f64>),
}

impl FbxProp {
    /// 只接受整数标量（对应 Python 的 `isinstance(v, int)`）。
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            FbxProp::Int(v) => Some(*v),
            _ => None,
        }
    }

    /// 任意数值标量转成 `f64`（对应 Python 的 `float(v)`）。
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            FbxProp::Int(v) => Some(*v as f64),
            FbxProp::Float(v) => Some(*v),
            _ => None,
        }
    }

    /// 字符串值。
    pub fn as_str(&self) -> Option<&str> {
        match self {
            FbxProp::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// 原始字节值。
    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            FbxProp::Bytes(b) => Some(b.as_slice()),
            _ => None,
        }
    }

    /// 整数数组的副本；浮点数组逐项截断成整数（对应 Python 里对数字列表的
    /// 下标运算通常会直接失败，这里仅用于宽容处理）。
    pub fn to_i64_vec(&self) -> Option<Vec<i64>> {
        match self {
            FbxProp::IntArray(v) => Some(v.clone()),
            FbxProp::FloatArray(v) => Some(v.iter().map(|x| *x as i64).collect()),
            FbxProp::Bytes(b) => Some(b.iter().map(|x| *x as i64).collect()),
            _ => None,
        }
    }

    /// 浮点数组的副本；整数数组逐项转成 `f64`。
    pub fn to_f64_vec(&self) -> Option<Vec<f64>> {
        match self {
            FbxProp::FloatArray(v) => Some(v.clone()),
            FbxProp::IntArray(v) => Some(v.iter().map(|x| *x as f64).collect()),
            _ => None,
        }
    }

    /// 是否数组类型。
    pub fn is_array(&self) -> bool {
        matches!(
            self,
            FbxProp::IntArray(_) | FbxProp::FloatArray(_) | FbxProp::Bytes(_)
        )
    }

    /// 数组元素个数（标量为 1，字符串为字符数）。
    pub fn len(&self) -> usize {
        match self {
            FbxProp::Int(_) | FbxProp::Float(_) => 1,
            FbxProp::Str(s) => s.chars().count(),
            FbxProp::Bytes(b) => b.len(),
            FbxProp::IntArray(v) => v.len(),
            FbxProp::FloatArray(v) => v.len(),
        }
    }

    /// 是否为空数组 / 空字符串。
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// FBX 记录树的节点。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FbxNode {
    /// 节点名。
    pub name: String,
    /// 属性列表。
    pub props: Vec<FbxProp>,
    /// 子节点。
    pub children: Vec<FbxNode>,
    /// 属性列表在文件里的绝对偏移（ASCII 为 0）。
    pub ps: usize,
    /// 属性列表的字节长度（ASCII 为 0）。
    pub plen: usize,
    /// 类名：`props[2]` 为字符串时取它，否则等于节点名。
    pub cls: String,
}

impl FbxNode {
    /// 新建节点（自动计算 [`FbxNode::cls`]）。
    pub fn new(name: impl Into<String>, props: Vec<FbxProp>, children: Vec<FbxNode>) -> Self {
        let name = name.into();
        let cls = props
            .get(2)
            .and_then(|p| p.as_str())
            .unwrap_or(name.as_str())
            .to_string();
        FbxNode {
            name,
            props,
            children,
            ps: 0,
            plen: 0,
            cls,
        }
    }

    /// 所有同名子节点（对应 Python 的 `find`）。
    pub fn find(&self, name: &str) -> Vec<&FbxNode> {
        self.children
            .iter()
            .filter(|c| c.name == name)
            .collect()
    }

    /// 第一个同名子节点（对应 Python 的 `get`）。
    pub fn get(&self, name: &str) -> Option<&FbxNode> {
        self.children.iter().find(|c| c.name == name)
    }

    /// 先序遍历自身与所有后代（对应 Python 的 `walk` 生成器）。
    pub fn walk(&self) -> Vec<&FbxNode> {
        let mut out = Vec::new();
        fn visit<'a>(n: &'a FbxNode, out: &mut Vec<&'a FbxNode>) {
            out.push(n);
            for c in &n.children {
                visit(c, out);
            }
        }
        visit(self, &mut out);
        out
    }
}

// ------------------------------------------------------------ 二进制读取 --

fn take<'a>(d: &'a [u8], p: &mut usize, n: usize, what: &'static str) -> Result<&'a [u8], FbxError> {
    let end = p
        .checked_add(n)
        .ok_or(FbxError::Truncated(what))?;
    let s = d.get(*p..end).ok_or(FbxError::Truncated(what))?;
    *p = end;
    Ok(s)
}

fn read_u32(d: &[u8], p: &mut usize, what: &'static str) -> Result<u32, FbxError> {
    let b = take(d, p, 4, what)?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn read_u64(d: &[u8], p: &mut usize, what: &'static str) -> Result<u64, FbxError> {
    let b = take(d, p, 8, what)?;
    Ok(u64::from_le_bytes([
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
    ]))
}

/// 读取一个属性（对应 Python `_read_prop`），返回 (值, 新偏移)。
fn read_prop(d: &[u8], p: &mut usize) -> Result<FbxProp, FbxError> {
    let start = *p;
    let t = *d.get(*p).ok_or(FbxError::Truncated("属性类型标记"))? as char;
    *p += 1;
    let v = match t {
        'Y' => {
            let b = take(d, p, 2, "Y 属性")?;
            FbxProp::Int(i16::from_le_bytes([b[0], b[1]]) as i64)
        }
        'C' => {
            let b = *take(d, p, 1, "C 属性")?.first().unwrap();
            FbxProp::Int(b as i64)
        }
        'I' => {
            let b = take(d, p, 4, "I 属性")?;
            FbxProp::Int(i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as i64)
        }
        'F' => {
            let b = take(d, p, 4, "F 属性")?;
            FbxProp::Float(f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64)
        }
        'D' => {
            let b = take(d, p, 8, "D 属性")?;
            FbxProp::Float(f64::from_le_bytes([
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
            ]))
        }
        'L' => {
            let b = take(d, p, 8, "L 属性")?;
            FbxProp::Int(i64::from_le_bytes([
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
            ]))
        }
        'S' => {
            let n = read_u32(d, p, "S 长度")? as usize;
            let b = take(d, p, n, "S 内容")?;
            FbxProp::Str(String::from_utf8_lossy(b).into_owned())
        }
        'R' => {
            let n = read_u32(d, p, "R 长度")? as usize;
            let b = take(d, p, n, "R 内容")?;
            FbxProp::Bytes(b.to_vec())
        }
        'f' | 'd' | 'i' | 'l' | 'c' => {
            let n = read_u32(d, p, "数组长度")? as usize;
            let enc = read_u32(d, p, "数组编码")?;
            let ln = read_u32(d, p, "数组字节数")? as usize;
            let raw = take(d, p, ln, "数组内容")?;
            let decoded: Vec<u8>;
            let data: &[u8] = if enc == 1 {
                let mut z = ZlibDecoder::new(raw);
                let mut buf = Vec::new();
                z.read_to_end(&mut buf)
                    .map_err(|e| FbxError::Zlib(e.to_string()))?;
                decoded = buf;
                &decoded
            } else {
                raw
            };
            match t {
                'f' => {
                    let need = n * 4;
                    if data.len() < need {
                        return Err(FbxError::Truncated("f 数组内容"));
                    }
                    let vals = data[..need]
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64)
                        .collect();
                    FbxProp::FloatArray(vals)
                }
                'd' => {
                    let need = n * 8;
                    if data.len() < need {
                        return Err(FbxError::Truncated("d 数组内容"));
                    }
                    let vals = data[..need]
                        .chunks_exact(8)
                        .map(|b| {
                            f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
                        })
                        .collect();
                    FbxProp::FloatArray(vals)
                }
                'i' => {
                    let need = n * 4;
                    if data.len() < need {
                        return Err(FbxError::Truncated("i 数组内容"));
                    }
                    let vals: Vec<i64> = data[..need]
                        .chunks_exact(4)
                        .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as i64)
                        .collect();
                    FbxProp::IntArray(maybe_delta(vals, enc))
                }
                'l' => {
                    let need = n * 8;
                    if data.len() < need {
                        return Err(FbxError::Truncated("l 数组内容"));
                    }
                    let vals: Vec<i64> = data[..need]
                        .chunks_exact(8)
                        .map(|b| {
                            i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
                        })
                        .collect();
                    FbxProp::IntArray(maybe_delta(vals, enc))
                }
                _ => FbxProp::IntArray(data.iter().map(|b| *b as i64).collect()),
            }
        }
        _ => return Err(FbxError::UnknownProperty(t, start)),
    };
    Ok(v)
}

/// Blender 导出的整数数组并不是 delta+zigzag；只有显式设置
/// `FBX_INT_DELTA=1` 时才按旧文档的 delta 规则解码（与 Python 版一致）。
fn maybe_delta(mut v: Vec<i64>, enc: u32) -> Vec<i64> {
    if enc == 1 && std::env::var("FBX_INT_DELTA").ok().as_deref() == Some("1") {
        for i in 1..v.len() {
            let x = v[i];
            let z = (x >> 1) ^ -(x & 1);
            v[i] = z + v[i - 1];
        }
    }
    v
}

/// 读取一个节点（对应 Python `_read_node`）。节点终止记录返回 `(None, 新偏移)`。
fn read_node(d: &[u8], p: &mut usize, wide: bool) -> Result<Option<FbxNode>, FbxError> {
    let (end, nprop, plen) = if wide {
        (
            read_u64(d, p, "节点头")? as usize,
            read_u64(d, p, "节点头")? as usize,
            read_u64(d, p, "节点头")? as usize,
        )
    } else {
        (
            read_u32(d, p, "节点头")? as usize,
            read_u32(d, p, "节点头")? as usize,
            read_u32(d, p, "节点头")? as usize,
        )
    };
    if end == 0 {
        return Ok(None);
    }
    let nlen = *d.get(*p).ok_or(FbxError::Truncated("节点名长度"))? as usize;
    *p += 1;
    let nb = take(d, p, nlen, "节点名")?;
    let name = String::from_utf8_lossy(nb).into_owned();
    let props_start = *p;
    let mut props = Vec::with_capacity(nprop.min(1 << 20));
    for _ in 0..nprop {
        props.push(read_prop(d, p)?);
    }
    let next = props_start
        .checked_add(plen)
        .ok_or(FbxError::Truncated("属性区长度"))?;
    if next > d.len() {
        return Err(FbxError::Truncated("属性区"));
    }
    *p = next;
    let mut children = Vec::new();
    while *p < end {
        let before = *p;
        match read_node(d, p, wide)? {
            Some(ch) => children.push(ch),
            None => break,
        }
        if *p <= before {
            break;
        }
    }
    *p = end.min(d.len());
    let cls = props
        .get(2)
        .and_then(|p| p.as_str())
        .unwrap_or(name.as_str())
        .to_string();
    Ok(Some(FbxNode {
        name,
        props,
        children,
        ps: props_start,
        plen,
        cls,
    }))
}

/// 解析二进制 FBX 字节，返回 (版本, 顶层节点列表)。
///
/// 与 Python `_load_binary` 一样宽容：某个顶层节点解析出错就停止，已解析的
/// 节点照常返回。
pub fn parse_binary(d: &[u8]) -> Result<(u32, Vec<FbxNode>), FbxError> {
    if !d.starts_with(b"Kaydara FBX Binary  ") {
        return Err(FbxError::NotBinary);
    }
    if d.len() < 27 {
        return Err(FbxError::Truncated("文件头"));
    }
    let ver = u32::from_le_bytes([d[23], d[24], d[25], d[26]]);
    let wide = ver >= 7500;
    let mut p = 27usize;
    let mut top = Vec::new();
    if d.len() >= 32 {
        while p < d.len() - 32 {
            let mut q = p;
            match read_node(d, &mut q, wide) {
                Ok(Some(node)) => {
                    top.push(node);
                    if q <= p {
                        break;
                    }
                    p = q;
                }
                _ => break,
            }
        }
    }
    Ok((ver, top))
}

/// 从文件读二进制 FBX；文件头不是二进制时返回 [`FbxError::NotBinary`]。
pub fn load_binary(path: impl AsRef<Path>) -> Result<(u32, Vec<FbxNode>), FbxError> {
    let d = fs::read(path)?;
    parse_binary(&d)
}

// -------------------------------------------------------------- ASCII 读取 --

#[derive(Clone, Debug)]
enum AsciiNum {
    Int(i64),
    Float(f64),
    Str(String),
}

#[derive(Clone, Debug)]
enum AsciiProp {
    Val(FbxProp),
    Arr,
}

struct AsciiParser<'a> {
    s: &'a str,
    i: usize,
    n: usize,
}

impl<'a> AsciiParser<'a> {
    fn new(s: &'a str) -> Self {
        AsciiParser {
            s,
            i: 0,
            n: s.len(),
        }
    }

    fn byte(&self, j: usize) -> u8 {
        self.s.as_bytes()[j]
    }

    /// 跳过空白和 `;` 行注释。
    fn skip(&mut self) {
        while self.i < self.n {
            let c = self.byte(self.i);
            if c == b' ' || c == b'\t' || c == b'\r' || c == b'\n' {
                self.i += 1;
            } else if c == b';' {
                self.i = match self.s[self.i..].find('\n') {
                    Some(off) => self.i + off + 1,
                    None => self.n,
                };
            } else {
                break;
            }
        }
    }

    fn skip_inline(&mut self) {
        while self.i < self.n && matches!(self.byte(self.i), b' ' | b'\t') {
            self.i += 1;
        }
    }

    fn name(&mut self) -> String {
        let start = self.i;
        let mut j = self.i;
        let bytes = self.s.as_bytes();
        while j < self.n
            && !matches!(bytes[j], b':' | b'{' | b' ' | b'\t' | b'\r' | b'\n')
        {
            j += 1;
        }
        let nm = self.s[start..j].to_string();
        self.i = j;
        nm
    }

    fn string(&mut self) -> String {
        let bytes = self.s.as_bytes();
        let mut j = self.i + 1;
        let mut buf: Vec<u8> = Vec::new();
        while j < self.n {
            let c = bytes[j];
            if c == b'\\' {
                if j + 1 < self.n {
                    let ch = self.s[j + 1..].chars().next().unwrap();
                    let len = ch.len_utf8();
                    buf.extend_from_slice(&bytes[j + 1..j + 1 + len]);
                    j += 1 + len;
                } else {
                    j += 2;
                }
                continue;
            }
            if c == b'"' {
                j += 1;
                break;
            }
            buf.push(c);
            j += 1;
        }
        self.i = j.min(self.n);
        String::from_utf8_lossy(&buf).into_owned()
    }

    fn number(&mut self) -> AsciiNum {
        let start = self.i;
        let bytes = self.s.as_bytes();
        let mut j = self.i;
        while j < self.n
            && matches!(bytes[j], b'+' | b'-' | b'.' | b'0'..=b'9' | b'e' | b'E')
        {
            j += 1;
        }
        let tok = &self.s[start..j];
        self.i = j;
        if tok.contains('.') || tok.contains('e') || tok.contains('E') {
            match tok.parse::<f64>() {
                Ok(v) => AsciiNum::Float(v),
                Err(_) => AsciiNum::Int(0),
            }
        } else {
            match tok.parse::<i64>() {
                Ok(v) => AsciiNum::Int(v),
                Err(_) => AsciiNum::Int(0),
            }
        }
    }

    fn token(&mut self) -> String {
        let bytes = self.s.as_bytes();
        let mut j = self.i;
        while j < self.n && !matches!(bytes[j], b' ' | b'\t' | b'\r' | b'\n' | b',' | b'{' | b'}')
        {
            j += 1;
        }
        let tok = self.s[self.i..j].to_string();
        self.i = j.max(self.i + 1).min(self.n);
        tok
    }

    /// 读数组块 `{ a: v,v,v ... }`，返回展平的数值列表。
    fn array_block(&mut self) -> Vec<AsciiNum> {
        let mut vals = Vec::new();
        self.skip();
        if !(self.i < self.n && self.byte(self.i) == b'{') {
            return vals;
        }
        self.i += 1;
        loop {
            self.skip();
            if self.i >= self.n || self.byte(self.i) == b'}' {
                break;
            }
            // 行首可能是行标签（`a`），也可能直接是数值：先看一眼再决定。
            let save = self.i;
            let _ = self.name();
            self.skip_inline();
            if self.i < self.n && self.byte(self.i) == b':' {
                self.i += 1;
            } else {
                self.i = save;
            }
            // 读这一行的数值，换行即止。
            loop {
                self.skip_inline();
                if self.i >= self.n {
                    break;
                }
                let c = self.byte(self.i);
                if c == b'\r' || c == b'\n' || c == b'}' {
                    break;
                }
                if c == b',' {
                    self.i += 1;
                    continue;
                }
                if c == b'"' {
                    vals.push(AsciiNum::Str(self.string()));
                } else if matches!(c, b'+' | b'-' | b'.' | b'0'..=b'9') {
                    vals.push(self.number());
                } else {
                    // 认不出的 token 丢掉，别污染数值。
                    let _ = self.token();
                }
            }
        }
        if self.i < self.n && self.byte(self.i) == b'}' {
            self.i += 1;
        }
        vals
    }

    /// 解析一个节点（对应 Python `_AsciiParser.node`）。
    fn node(&mut self) -> Option<FbxNode> {
        self.skip();
        if self.i >= self.n || self.byte(self.i) == b'}' {
            return None;
        }
        let name = self.name();
        if name.is_empty() {
            return None;
        }
        self.skip();
        if self.i < self.n && self.byte(self.i) == b':' {
            self.i += 1;
        }
        let mut props: Vec<AsciiProp> = Vec::new();
        let mut counts: Vec<i64> = Vec::new();
        let mut rows: Vec<AsciiNum> = Vec::new();
        loop {
            self.skip_inline();
            if self.i >= self.n {
                break;
            }
            let c = self.byte(self.i);
            if c == b'{' || c == b'\r' || c == b'\n' || c == b'}' {
                break;
            }
            if c == b',' {
                self.i += 1;
                continue;
            }
            if c == b'"' {
                props.push(AsciiProp::Val(FbxProp::Str(self.string())));
            } else if c == b'*' {
                self.i += 1;
                let n_arr = self.number();
                let count = match n_arr {
                    AsciiNum::Int(v) => v,
                    AsciiNum::Float(v) => v as i64,
                    AsciiNum::Str(_) => 0,
                };
                counts.push(count);
                props.push(AsciiProp::Arr);
                rows.extend(self.array_block());
            } else if matches!(c, b'+' | b'-' | b'.' | b'0'..=b'9') {
                props.push(AsciiProp::Val(match self.number() {
                    AsciiNum::Int(v) => FbxProp::Int(v),
                    AsciiNum::Float(v) => FbxProp::Float(v),
                    AsciiNum::Str(s) => FbxProp::Str(s),
                }));
            } else {
                props.push(AsciiProp::Val(FbxProp::Str(self.token())));
            }
        }
        let has_arr = props.iter().any(|p| matches!(p, AsciiProp::Arr));
        let mut children = Vec::new();
        self.skip();
        if self.i < self.n && self.byte(self.i) == b'{' {
            self.i += 1;
            loop {
                let mark = self.i;
                let Some(ch) = self.node() else { break };
                children.push(ch);
                if self.i <= mark {
                    break;
                }
            }
            self.skip();
            if self.i < self.n && self.byte(self.i) == b'}' {
                self.i += 1;
            }
        }
        let mut filled: Vec<FbxProp> = Vec::new();
        if has_arr {
            let mut off = 0usize;
            let mut k = 0usize;
            for p in &props {
                match p {
                    AsciiProp::Arr => {
                        let slice: &[AsciiNum] = if counts.len() > 1 {
                            let n = *counts.get(k).unwrap_or(&0);
                            let n = n.max(0) as usize;
                            let end = off.saturating_add(n).min(rows.len());
                            let s = &rows[off.min(rows.len())..end];
                            off = off.saturating_add(n);
                            s
                        } else {
                            &rows
                        };
                        let all_int = slice.iter().all(|v| matches!(v, AsciiNum::Int(_)));
                        if all_int {
                            filled.push(FbxProp::IntArray(
                                slice
                                    .iter()
                                    .map(|v| match v {
                                        AsciiNum::Int(x) => *x,
                                        AsciiNum::Float(x) => *x as i64,
                                        AsciiNum::Str(_) => 0,
                                    })
                                    .collect(),
                            ));
                        } else {
                            filled.push(FbxProp::FloatArray(
                                slice
                                    .iter()
                                    .map(|v| match v {
                                        AsciiNum::Int(x) => *x as f64,
                                        AsciiNum::Float(x) => *x,
                                        AsciiNum::Str(s) => s.parse::<f64>().unwrap_or(0.0),
                                    })
                                    .collect(),
                            ));
                        }
                        k += 1;
                    }
                    AsciiProp::Val(v) => filled.push(v.clone()),
                }
            }
        } else {
            for p in &props {
                if let AsciiProp::Val(v) = p {
                    filled.push(v.clone());
                }
            }
        }
        Some(FbxNode::new(name, filled, children))
    }
}

/// 解析 ASCII FBX 文本，返回 (版本, 顶层节点列表)。
///
/// 版本默认 7400；若 `FBXHeaderExtension/FBXVersion` 存在则取它的整数值。
pub fn parse_ascii(text: &str) -> (u32, Vec<FbxNode>) {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut p = AsciiParser::new(text);
    let mut top = Vec::new();
    loop {
        let mark = p.i;
        let Some(nd) = p.node() else { break };
        top.push(nd);
        if p.i <= mark {
            break;
        }
    }
    let mut ver = 7400u32;
    for nd in &top {
        if nd.name == "FBXHeaderExtension" {
            for c in &nd.children {
                if c.name == "FBXVersion" {
                    if let Some(first) = c.props.first() {
                        if let Some(v) = prop_to_i64(first) {
                            if v > 0 && v <= u32::MAX as i64 {
                                ver = v as u32;
                            }
                        }
                    }
                }
            }
        }
    }
    (ver, top)
}

/// 按 Python 的 `int(v)` 语义把属性转成整数（只用于版本号这类小字段）。
fn prop_to_i64(p: &FbxProp) -> Option<i64> {
    match p {
        FbxProp::Int(v) => Some(*v),
        FbxProp::Float(v) => Some(*v as i64),
        FbxProp::Str(s) => s.trim().parse::<i64>().ok(),
        _ => None,
    }
}

/// 解析 ASCII FBX 字节（utf-8，允许 BOM；非法字节用替换字符）。
///
/// 顶层没有任何节点时返回错误（与 Python `_load_ascii` 的 ValueError 对应）。
pub fn parse_ascii_bytes(data: &[u8]) -> Result<(u32, Vec<FbxNode>), FbxError> {
    let text = String::from_utf8_lossy(data);
    let (ver, top) = parse_ascii(&text);
    if top.is_empty() {
        return Err(FbxError::NotFbx("解析不出 ASCII FBX 节点".to_string()));
    }
    Ok((ver, top))
}

/// 从文件读 ASCII FBX。
pub fn load_ascii(path: impl AsRef<Path>) -> Result<(u32, Vec<FbxNode>), FbxError> {
    let path = path.as_ref();
    let data = fs::read(path)?;
    let text = String::from_utf8_lossy(&data);
    let (ver, top) = parse_ascii(&text);
    if top.is_empty() {
        return Err(FbxError::NotFbx(path.display().to_string()));
    }
    Ok((ver, top))
}

/// 读取 FBX 字节：二进制 / ASCII 自动识别，返回 (版本, 顶层节点)。
pub fn load_bytes(data: &[u8]) -> Result<(u32, Vec<FbxNode>), FbxError> {
    if data.starts_with(b"Kaydara FBX Binary  ") {
        parse_binary(data)
    } else {
        parse_ascii_bytes(data)
    }
}

/// 读取 FBX 文件：二进制 / ASCII 自动识别，返回 (版本, 顶层节点)。
pub fn load(path: impl AsRef<Path>) -> Result<(u32, Vec<FbxNode>), FbxError> {
    let path = path.as_ref();
    let data = fs::read(path)?;
    if data.starts_with(b"Kaydara FBX Binary  ") {
        parse_binary(&data)
    } else {
        let text = String::from_utf8_lossy(&data);
        let (ver, top) = parse_ascii(&text);
        if top.is_empty() {
            return Err(FbxError::NotFbx(path.display().to_string()));
        }
        Ok((ver, top))
    }
}

/// 收集所有带整数 `props[0]` 且属性数不少于 3 的节点，按 id 建索引
/// （对应 Python `index_by_id`）。
pub fn index_by_id(nodes: &[FbxNode]) -> HashMap<i64, &FbxNode> {
    let mut out = HashMap::new();
    for n in nodes {
        if n.props.len() >= 3 {
            if let Some(id) = n.props[0].as_i64() {
                out.insert(id, n);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ascii_node_and_array_folding() {
        let text = "; comment\nObjects: {\n\tGeometry: 7, \"G\", \"Mesh\" {\n\t\tVertices: *6 {\n\t\t\ta: 1,2,3\n\t\t\ta: 4,5,6\n\t\t}\n\t}\n}\n";
        let (ver, top) = parse_ascii(text);
        assert_eq!(ver, 7400);
        assert_eq!(top.len(), 1);
        let obj = &top[0];
        assert_eq!(obj.name, "Objects");
        let geo = &obj.children[0];
        assert_eq!(geo.name, "Geometry");
        assert_eq!(geo.cls, "Mesh");
        assert_eq!(geo.props[0].as_i64(), Some(7));
        let verts = geo.get("Vertices").unwrap();
        assert_eq!(
            verts.props[0].to_f64_vec().unwrap(),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        );
    }

    #[test]
    fn ascii_version_and_negative_polygon_index() {
        let text = "FBXHeaderExtension: {\n FBXVersion: 7400\n}\nObjects: {\n G: 1, \"x\", \"Mesh\" {\n  PolygonVertexIndex: *3 { a: 0,1,-3 }\n }\n}\n";
        let (ver, top) = parse_ascii(text);
        assert_eq!(ver, 7400);
        let pvi = top[1].children[0]
            .get("PolygonVertexIndex")
            .unwrap()
            .props[0]
            .to_i64_vec()
            .unwrap();
        assert_eq!(pvi, vec![0, 1, -3]);
    }

    #[test]
    fn binary_rejects_ascii_header() {
        let e = parse_binary(b"; not binary\n").unwrap_err();
        assert!(matches!(e, FbxError::NotBinary));
    }

    #[test]
    fn binary_roundtrip_small_tree() {
        // 手工构造一个最小二进制 FBX：版本 7400，顶层只有一个 Objects 节点，
        // 内含一个名称属性 "root" 的 Model 节点。
        let mut d: Vec<u8> = Vec::new();
        d.extend_from_slice(b"Kaydara FBX Binary  \x00\x1a\x00");
        d.extend_from_slice(&7400u32.to_le_bytes());
        let start = d.len();
        // 先占位节点头（end, nprop, plen）。
        d.extend_from_slice(&[0u8; 12]);
        let nlen = 7usize;
        d.push(nlen as u8);
        d.extend_from_slice(b"Objects");
        let props_start = d.len();
        // 字符串属性 "root"。
        d.push(b'S');
        d.extend_from_slice(&4u32.to_le_bytes());
        d.extend_from_slice(b"root");
        let plen = d.len() - props_start;
        // 子节点 Model：属性 3 个（id, name, class）。
        let cstart = d.len();
        d.extend_from_slice(&[0u8; 12]);
        let cname = b"Model";
        d.push(cname.len() as u8);
        d.extend_from_slice(cname);
        let cprops_start = d.len();
        d.push(b'L');
        d.extend_from_slice(&42u64.to_le_bytes());
        d.push(b'S');
        d.extend_from_slice(&4u32.to_le_bytes());
        d.extend_from_slice(b"Bone");
        d.push(b'S');
        d.extend_from_slice(&8u32.to_le_bytes());
        d.extend_from_slice(b"LimbNode");
        let cplen = d.len() - cprops_start;
        d.extend_from_slice(&[0u8; 13]); // 子节点终止记录
        let cend = d.len();
        d[cstart..cstart + 4].copy_from_slice(&(cend as u32).to_le_bytes());
        d[cstart + 4..cstart + 8].copy_from_slice(&3u32.to_le_bytes());
        d[cstart + 8..cstart + 12].copy_from_slice(&(cplen as u32).to_le_bytes());
        // 顶层节点结束记录
        d.extend_from_slice(&[0u8; 13]);
        let end = d.len();
        d[start..start + 4].copy_from_slice(&(end as u32).to_le_bytes());
        d[start + 4..start + 8].copy_from_slice(&1u32.to_le_bytes());
        d[start + 8..start + 12].copy_from_slice(&(plen as u32).to_le_bytes());

        let (ver, top) = parse_binary(&d).unwrap();
        assert_eq!(ver, 7400);
        assert_eq!(top.len(), 1);
        assert_eq!(top[0].name, "Objects");
        assert_eq!(top[0].props[0].as_str(), Some("root"));
        let m = &top[0].children[0];
        assert_eq!(m.name, "Model");
        assert_eq!(m.cls, "LimbNode");
        assert_eq!(m.props[0].as_i64(), Some(42));
        assert_eq!(m.props[1].as_str(), Some("Bone"));
    }

    fn zlib_bytes(raw: &[u8]) -> Vec<u8> {
        use flate2::write::ZlibEncoder;
        use flate2::Compression;
        use std::io::Write;
        let mut e = ZlibEncoder::new(Vec::new(), Compression::default());
        e.write_all(raw).unwrap();
        e.finish().unwrap()
    }

    fn array_prop(t: u8, n: u32, enc: u32, payload: &[u8]) -> Vec<u8> {
        let mut p = vec![t];
        p.extend_from_slice(&n.to_le_bytes());
        p.extend_from_slice(&enc.to_le_bytes());
        p.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        p.extend_from_slice(payload);
        p
    }

    #[test]
    fn binary_all_prop_types_and_zlib_arrays() {
        let mut props: Vec<u8> = Vec::new();
        // Y / C / I / F / D / L / S / R
        props.push(b'Y');
        props.extend_from_slice(&(-1234i16).to_le_bytes());
        props.push(b'C');
        props.push(200);
        props.push(b'I');
        props.extend_from_slice(&(-77i32).to_le_bytes());
        props.push(b'F');
        props.extend_from_slice(&1.5f32.to_le_bytes());
        props.push(b'D');
        props.extend_from_slice(&2.25f64.to_le_bytes());
        props.push(b'L');
        props.extend_from_slice(&(-9_000_000_000i64).to_le_bytes());
        props.push(b'S');
        props.extend_from_slice(&5u32.to_le_bytes());
        props.extend_from_slice(b"h\0llo");
        props.push(b'R');
        props.extend_from_slice(&3u32.to_le_bytes());
        props.extend_from_slice(&[1, 2, 3]);
        // f 数组未压缩
        let fraw: Vec<u8> = [1.0f32, 2.5, -3.25]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        props.extend_from_slice(&array_prop(b'f', 3, 0, &fraw));
        // d 数组未压缩
        let draw: Vec<u8> = [0.5f64, -1.25]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        props.extend_from_slice(&array_prop(b'd', 2, 0, &draw));
        // i 数组 zlib 压缩（不启用 delta 时是普通小端整数）
        let iraw: Vec<u8> = [0i32, 1, -3, 100]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let iz = zlib_bytes(&iraw);
        props.extend_from_slice(&array_prop(b'i', 4, 1, &iz));
        // l 数组未压缩
        let lraw: Vec<u8> = [5i64, -6]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        props.extend_from_slice(&array_prop(b'l', 2, 0, &lraw));
        // c 数组（字节序列 → IntArray）
        let craw: Vec<u8> = vec![250, 1, 2];
        props.extend_from_slice(&array_prop(b'c', 3, 0, &craw));

        let mut d: Vec<u8> = Vec::new();
        d.extend_from_slice(b"Kaydara FBX Binary  \x00\x1a\x00");
        d.extend_from_slice(&7400u32.to_le_bytes());
        let start = d.len();
        d.extend_from_slice(&[0u8; 12]);
        d.push(5);
        d.extend_from_slice(b"Props");
        let ps = d.len();
        d.extend_from_slice(&props);
        let plen = d.len() - ps;
        d.extend_from_slice(&[0u8; 13]);
        let end = d.len();
        d[start..start + 4].copy_from_slice(&(end as u32).to_le_bytes());
        d[start + 4..start + 8].copy_from_slice(&13u32.to_le_bytes());
        d[start + 8..start + 12].copy_from_slice(&(plen as u32).to_le_bytes());
        let (ver, top) = parse_binary(&d).unwrap();
        assert_eq!(ver, 7400);
        assert_eq!(top.len(), 1);
        let p = &top[0].props;
        assert_eq!(p.len(), 13);
        assert_eq!(p[0], FbxProp::Int(-1234));
        assert_eq!(p[1], FbxProp::Int(200));
        assert_eq!(p[2], FbxProp::Int(-77));
        assert_eq!(p[3], FbxProp::Float(1.5));
        assert_eq!(p[4], FbxProp::Float(2.25));
        assert_eq!(p[5], FbxProp::Int(-9_000_000_000));
        assert_eq!(p[6].as_str(), Some("h\0llo"));
        assert_eq!(p[7], FbxProp::Bytes(vec![1, 2, 3]));
        assert_eq!(p[8], FbxProp::FloatArray(vec![1.0, 2.5, -3.25]));
        assert_eq!(p[9], FbxProp::FloatArray(vec![0.5, -1.25]));
        assert_eq!(p[10], FbxProp::IntArray(vec![0, 1, -3, 100]));
        assert_eq!(p[11], FbxProp::IntArray(vec![5, -6]));
        assert_eq!(p[12], FbxProp::IntArray(vec![250, 1, 2]));
    }

    #[test]
    fn binary_wide_7500_node_parses() {
        let mut d: Vec<u8> = Vec::new();
        d.extend_from_slice(b"Kaydara FBX Binary  \x00\x1a\x00");
        d.extend_from_slice(&7500u32.to_le_bytes());
        let start = d.len();
        d.extend_from_slice(&[0u8; 24]);
        d.push(4);
        d.extend_from_slice(b"Wide");
        let ps = d.len();
        d.push(b'S');
        d.extend_from_slice(&2u32.to_le_bytes());
        d.extend_from_slice(b"hi");
        let plen = d.len() - ps;
        d.extend_from_slice(&[0u8; 25]);
        let end = d.len();
        d[start..start + 8].copy_from_slice(&(end as u64).to_le_bytes());
        d[start + 8..start + 16].copy_from_slice(&1u64.to_le_bytes());
        d[start + 16..start + 24].copy_from_slice(&(plen as u64).to_le_bytes());
        let (ver, top) = parse_binary(&d).unwrap();
        assert_eq!(ver, 7500);
        assert_eq!(top.len(), 1);
        assert_eq!(top[0].name, "Wide");
        assert_eq!(top[0].props[0].as_str(), Some("hi"));
    }
}
