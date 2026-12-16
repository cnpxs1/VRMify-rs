//! 与业务无关的小工具：随机 id、指纹、文件名清洗、百分号编码、base64 解码和 MIME 判断。
//!
//! 这里刻意不引入 md5 / base64 / urlencoding 等依赖：预览缓存键、上传目录和缩略图文件名
//! 只是本进程内使用的不透明字符串，不需要和 Python 版逐字节一致（设置、调整和规则文件
//! 才是跨版本共享的数据）。

use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hash, Hasher};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// 生成 `n` 位十六进制随机串（id / token 用）。
pub fn random_hex(n: usize) -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let mut out = String::new();
    while out.len() < n {
        let mut h = RandomState::new().build_hasher();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        nanos.hash(&mut h);
        std::process::id().hash(&mut h);
        COUNTER.fetch_add(1, Ordering::Relaxed).hash(&mut h);
        out.push_str(&format!("{:016x}", h.finish()));
    }
    out.truncate(n);
    out
}

/// FNV-1a 64 位哈希，用于确定性的目录名 / 缓存键。
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in bytes {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// `fnv1a64` 的十六进制形式，截取前 `n` 个字符（最多 16）。
pub fn hash_hex(s: &str, n: usize) -> String {
    let full = format!("{:016x}", fnv1a64(s.as_bytes()));
    full.chars().take(n).collect()
}

/// Python `os.path.normcase` + 绝对路径的近似：Windows 下比较路径时不区分大小写。
pub fn norm_key(path: &Path) -> String {
    let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let s = abs.to_string_lossy().into_owned();
    if cfg!(windows) {
        s.to_lowercase()
    } else {
        s
    }
}

/// 文件名清洗（对应 Python 的 `_safe_name`）：非法字符换成下划线，去掉首尾空白和末尾的点。
pub fn safe_name(s: &str) -> String {
    let cleaned: String = s
        .chars()
        .map(|c| {
            if c.is_control() || matches!(c, '\\' | '/' | ':' | '*' | '?' | '"' | '<' | '>' | '|') {
                '_'
            } else {
                c
            }
        })
        .collect();
    let cleaned = cleaned.trim().trim_end_matches(['.', ' ']).to_string();
    if cleaned.is_empty() || cleaned == "." || cleaned == ".." {
        "_".to_string()
    } else {
        cleaned
    }
}

/// 把相对路径按 `/` 或 `\` 拆成经过清洗的路径段；空段、`.`、`..` 被忽略。
pub fn safe_parts(rel: &str) -> Vec<String> {
    rel.replace('\\', "/")
        .split('/')
        .filter(|x| !x.is_empty() && *x != "." && *x != "..")
        .map(safe_name)
        .collect()
}

/// URL 路径段的百分号编码（只保留 RFC 3986 的 unreserved 字符）。
pub fn percent_encode(s: &str) -> String {
    let mut out = String::new();
    for b in s.as_bytes() {
        let c = *b as char;
        if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '~') {
            out.push(c);
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

/// 反过来把 `%XX` 还原成字节（URL 路径解码）。
pub fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let h = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]));
            if let (Some(a), Some(b)) = h {
                out.push((a << 4) | b);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// 解码标准 base64（忽略空白和 `=` 填充）。失败返回 `None`。
pub fn decode_base64(s: &str) -> Option<Vec<u8>> {
    let mut out: Vec<u8> = Vec::with_capacity(s.len() * 3 / 4);
    let mut buf: u32 = 0;
    let mut bits: u32 = 0;
    for b in s.bytes() {
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' | b'\r' | b'\n' | b' ' | b'\t' => continue,
            _ => return None,
        };
        buf = (buf << 6) | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buf >> bits) as u8);
            buf &= (1 << bits) - 1;
        }
    }
    Some(out)
}

/// 从 `data:image/png;base64,....` 形式的 data URL 里解出图片字节。
pub fn decode_data_url(data: &str) -> Option<Vec<u8>> {
    let (_, payload) = data.split_once(',')?;
    decode_base64(payload)
}

/// 根据扩展名给出静态文件的 Content-Type（js / mjs 必须是 JavaScript）。
pub fn mime_for(path: &Path) -> &'static str {
    let ext = path
        .extension()
        .map(|e| e.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "html" | "htm" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" | "map" => "application/json; charset=utf-8",
        "txt" => "text/plain; charset=utf-8",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "ico" => "image/x-icon",
        "wasm" => "application/wasm",
        "glb" => "model/gltf-binary",
        "gltf" => "model/gltf+json",
        "woff" => "font/woff",
        "woff2" => "font/woff2",
        "ttf" => "font/ttf",
        "bin" => "application/octet-stream",
        _ => "application/octet-stream",
    }
}

/// 取路径的最后一个分量（文件名）。
pub fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// 字符串的小写结尾判断（区分大小写的 Python endswith 语义）。
pub fn ends_with_any(s: &str, exts: &[&str]) -> bool {
    let low = s.to_lowercase();
    exts.iter().any(|e| low.ends_with(e))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn safe_name_matches_python_rules() {
        assert_eq!(safe_name("a\\b/c:d"), "a_b_c_d");
        assert_eq!(safe_name("  name.  "), "name");
        assert_eq!(safe_name(".."), "_");
        assert_eq!(safe_name(""), "_");
        assert_eq!(safe_name("ok 名字.pmx"), "ok 名字.pmx");
    }

    #[test]
    fn safe_parts_drops_parent_and_empty_segments() {
        assert_eq!(safe_parts("a/../b\\c//"), vec!["a", "b", "c"]);
        assert!(safe_parts("..").is_empty());
    }

    #[test]
    fn percent_roundtrip() {
        let s = "模型 a+b.pmx";
        let e = percent_encode(s);
        assert!(e.starts_with('%'));
        assert_eq!(percent_decode(&e), s);
        assert_eq!(percent_decode("/file/tok/a%20b.png"), "/file/tok/a b.png");
    }

    #[test]
    fn base64_decodes_data_url() {
        let raw = decode_data_url("data:image/png;base64,iVBORw0KGgo=").unwrap();
        assert_eq!(&raw[..4], b"\x89PNG");
        assert!(decode_data_url("没有逗号").is_none());
    }

    #[test]
    fn js_and_mjs_are_javascript() {
        assert!(mime_for(Path::new("x/app.js")).starts_with("text/javascript"));
        assert!(mime_for(Path::new("x/core.mjs")).starts_with("text/javascript"));
        assert!(mime_for(Path::new("x/viewer-core.js")).starts_with("text/javascript"));
        assert_eq!(
            mime_for(Path::new("x/index.html")),
            "text/html; charset=utf-8"
        );
        assert!(mime_for(Path::new("x/a.css")).starts_with("text/css"));
    }

    #[test]
    fn hashes_are_deterministic() {
        assert_eq!(hash_hex("abc", 10), hash_hex("abc", 10));
        assert_eq!(hash_hex("abc", 10).len(), 10);
        assert_eq!(random_hex(10).len(), 10);
        assert_ne!(random_hex(10), random_hex(10));
        assert_eq!(fnv1a64(b"hello"), fnv1a64(b"hello"));
    }
}
