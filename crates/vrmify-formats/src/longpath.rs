//! Windows 超长路径（MAX_PATH 260）兼容层，对应 Python `formats/longpath.py`。
//!
//! Rust 标准库在 Windows 上自己的文件 API 会自动改用扩展长度路径；这里补齐的是
//! 需要把路径作为字符串/参数交给子进程（7-Zip、WinRAR、Bandizip、bsdtar）的地方，
//! 以及一个便于自检的 [`probe`]。
//!
//! 与 Python 版一致：短路径原样返回；达到 240 个 UTF-16 单元时取绝对路径并加
//! `\\?\` 前缀（UNC 用 `\\?\UNC\`）。不需要管理员权限或注册表开关。

use std::path::{Path, PathBuf};

/// 路径达到这个长度（UTF-16 单元）才加扩展长度前缀，给目录名留余量。
pub const THRESHOLD: usize = 240;

#[cfg(windows)]
const PREFIX: &[u16] = &[b'\\' as u16, b'\\' as u16, b'?' as u16, b'\\' as u16];
#[cfg(windows)]
const NT_PREFIX: &[u16] = &[b'\\' as u16, b'?' as u16, b'?' as u16, b'\\' as u16];
#[cfg(windows)]
const UNC_PREFIX: &[u16] = &[
    b'\\' as u16,
    b'\\' as u16,
    b'?' as u16,
    b'\\' as u16,
    b'U' as u16,
    b'N' as u16,
    b'C' as u16,
    b'\\' as u16,
];

/// 路径过长时返回带 `\\?\` 前缀的绝对路径；否则原样返回。
///
/// 只处理 Windows；其它平台始终原样返回。已经是扩展长度路径的不会重复加前缀。
pub fn long_path(path: &Path) -> PathBuf {
    #[cfg(not(windows))]
    {
        let _ = path;
        path.to_path_buf()
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::{OsStrExt, OsStringExt};

        if path.as_os_str().is_empty() {
            return path.to_path_buf();
        }
        let raw: Vec<u16> = path.as_os_str().encode_wide().collect();
        if raw.len() < THRESHOLD || raw.starts_with(PREFIX) || raw.starts_with(NT_PREFIX) {
            return path.to_path_buf();
        }
        let abs = match std::path::absolute(path) {
            Ok(p) => p,
            Err(_) => return path.to_path_buf(),
        };
        let abs_wide: Vec<u16> = abs.as_os_str().encode_wide().collect();
        if abs_wide.len() < THRESHOLD {
            return path.to_path_buf();
        }
        let mut out: Vec<u16> = Vec::with_capacity(abs_wide.len() + 8);
        if abs_wide.starts_with(&[b'\\' as u16, b'\\' as u16]) {
            // \\server\share\... → \\?\UNC\server\share\...
            out.extend_from_slice(UNC_PREFIX);
            out.extend_from_slice(&abs_wide[2..]);
        } else {
            out.extend_from_slice(PREFIX);
            out.extend_from_slice(&abs_wide);
        }
        PathBuf::from(std::ffi::OsString::from_wide(&out))
    }
}

/// 自检：在 `base` 下建一条超长路径并写入/读回。
pub fn probe(base: &Path) -> (bool, String) {
    let mut deep = base.join("_longpath_probe");
    while deep.to_string_lossy().chars().count() < 300 {
        deep.push("LongSegmentName_0123456789");
    }
    let target = deep.join("probe.txt");
    let result = (|| -> std::io::Result<()> {
        std::fs::create_dir_all(long_path(&deep))?;
        std::fs::write(long_path(&target), b"ok")?;
        if std::fs::read(long_path(&target))? != b"ok" {
            return Err(std::io::Error::other("读回内容不一致"));
        }
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(long_path(&deep));
    match result {
        Ok(()) => (
            true,
            format!(
                "长度 {}，写入并读回成功",
                target.to_string_lossy().chars().count()
            ),
        ),
        Err(e) => (false, format!("{e}")),
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use std::fs;

    fn temp_base(tag: &str) -> PathBuf {
        let base =
            std::env::temp_dir().join(format!("vrmify_rs_longpath_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(long_path(&base));
        fs::create_dir_all(&base).unwrap();
        base
    }

    fn put_u16(v: &mut Vec<u8>, x: u16) {
        v.extend_from_slice(&x.to_le_bytes());
    }
    fn put_u32(v: &mut Vec<u8>, x: u32) {
        v.extend_from_slice(&x.to_le_bytes());
    }
    fn crc32(data: &[u8]) -> u32 {
        let mut c = 0xFFFF_FFFFu32;
        for &b in data {
            c ^= b as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 {
                    (c >> 1) ^ 0xEDB8_8320
                } else {
                    c >> 1
                };
            }
        }
        !c
    }

    /// 拼一个只含一个 stored 文件的最小 ZIP，避免测试依赖额外的写包库。
    fn stored_zip(name: &str, content: &[u8]) -> Vec<u8> {
        let mut v = Vec::new();
        let crc = crc32(content);
        let name = name.as_bytes();
        put_u32(&mut v, 0x0403_4b50);
        put_u16(&mut v, 20);
        put_u16(&mut v, 0x0800);
        put_u16(&mut v, 0);
        put_u16(&mut v, 0);
        put_u16(&mut v, 0);
        put_u32(&mut v, crc);
        put_u32(&mut v, content.len() as u32);
        put_u32(&mut v, content.len() as u32);
        put_u16(&mut v, name.len() as u16);
        put_u16(&mut v, 0);
        v.extend_from_slice(name);
        v.extend_from_slice(content);
        let cd_off = v.len() as u32;
        put_u32(&mut v, 0x0201_4b50);
        put_u16(&mut v, 20);
        put_u16(&mut v, 20);
        put_u16(&mut v, 0x0800);
        put_u16(&mut v, 0);
        put_u16(&mut v, 0);
        put_u16(&mut v, 0);
        put_u32(&mut v, crc);
        put_u32(&mut v, content.len() as u32);
        put_u32(&mut v, content.len() as u32);
        put_u16(&mut v, name.len() as u16);
        put_u16(&mut v, 0);
        put_u16(&mut v, 0);
        put_u16(&mut v, 0);
        put_u16(&mut v, 0);
        put_u32(&mut v, 0);
        put_u32(&mut v, 0);
        v.extend_from_slice(name);
        let cd_size = v.len() as u32 - cd_off;
        put_u32(&mut v, 0x0605_4b50);
        put_u16(&mut v, 0);
        put_u16(&mut v, 0);
        put_u16(&mut v, 1);
        put_u16(&mut v, 1);
        put_u32(&mut v, cd_size);
        put_u32(&mut v, cd_off);
        put_u16(&mut v, 0);
        v
    }

    #[test]
    fn 短路径原样而长路径加前缀() {
        let short = Path::new(r"C:\short\a.txt");
        assert_eq!(long_path(short), short);
        let base = temp_base("prefix");
        let mut deep = base.clone();
        for _ in 0..9 {
            deep.push("long_segment_0123456789abcdef");
        }
        let target = deep.join("nested_file_name.txt");
        let p = long_path(&target);
        assert!(p.to_string_lossy().starts_with(r"\\?\"), "{:?}", p);
        let _ = fs::remove_dir_all(long_path(&base));
    }

    #[test]
    fn 超长目录真实读写和zip解压可用() {
        let base = temp_base("io");
        let mut deep = base.clone();
        for _ in 0..9 {
            deep.push("long_segment_0123456789abcdef");
        }
        let target = deep.join("nested_file_name.txt");
        assert!(target.to_string_lossy().chars().count() > 270);
        fs::create_dir_all(long_path(&deep)).unwrap();
        fs::write(long_path(&target), b"longpath-ok").unwrap();
        assert_eq!(fs::read(long_path(&target)).unwrap(), b"longpath-ok");

        let zp = base.join("lp.zip");
        fs::write(
            &zp,
            stored_zip("sub_folder_0123456789/model_asset_file.txt", b"zip-lp-ok"),
        )
        .unwrap();
        let ext_dir = deep.join("zip_out");
        crate::archive::extract_zip(&zp, &ext_dir, None, None).unwrap();
        let out_f = ext_dir.join("sub_folder_0123456789/model_asset_file.txt");
        assert!(out_f.to_string_lossy().chars().count() > 290);
        assert_eq!(fs::read(long_path(&out_f)).unwrap(), b"zip-lp-ok");
        let _ = fs::remove_dir_all(long_path(&base));
    }

    #[test]
    fn 自检探针能写入并读回() {
        let base = temp_base("probe");
        let (ok, msg) = probe(&base);
        assert!(ok, "{}", msg);
        let _ = fs::remove_dir_all(long_path(&base));
    }
}
