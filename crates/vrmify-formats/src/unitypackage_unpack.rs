//! 无需 Unity 的 `.unitypackage` 解包器。
//!
//! 移植自 `formats/unitypackage_unpack.py`。`.unitypackage` 是一个 gzip 压缩的
//! tar 归档：每个资源放在以其 32 位十六进制 GUID 命名的文件夹里，包含
//! `asset`（真正的文件）、`asset.meta`、`pathname`（Assets 里的原始路径）、
//! 可选的 `preview.png`。
//!
//! 落盘规则与 Python 版一致：
//! * `asset` → `<输出目录>/<Assets 里的相对路径>`；
//! * 辅助文件 → 与资产同层、名字带上资产名（如 `model.fbx.meta`）；
//! * 文件夹资源（`pathname` 以 `/` 结尾）会建出同名空文件夹；
//! * 没有 `pathname` 的资源按 GUID 落盘。
//!
//! 与 Python 版的一处有意差异：写盘前会检查相对路径是否越出输出目录（拒绝
//! 含 `..`、绝对路径 / 盘符前缀的成员），避免恶意包把文件写到输出目录之外；
//! 正常包的行为完全一致。tar 的 pax 扩展头、GNU 长文件名、ustar 前缀都支持。

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Component, Path, PathBuf};

use flate2::read::MultiGzDecoder;

/// unitypackage 解包错误。
#[derive(Debug, thiserror::Error)]
pub enum UnityPackageError {
    /// 文件读写或 gzip 解压失败。
    #[error("读取 unitypackage 失败：{0}")]
    Io(#[from] std::io::Error),
    /// 归档结构不符合预期。
    #[error("unitypackage 格式错误：{0}")]
    Format(String),
}

/// 解包日志回调（单参数，对应 Python 的 `log` / `print` 回调）。
pub type UnpackLog<'a> = dyn FnMut(&str) + 'a;

/// 一个 tar 成员（解出的文件内容）。
#[derive(Clone, Debug)]
pub struct Member {
    /// 资源 GUID（tar 成员名第一段）。
    pub guid: String,
    /// 资源内文件名（`asset` / `asset.meta` / `pathname` / …）。
    pub file_name: String,
    /// 文件内容。
    pub data: Vec<u8>,
}

// ---------------------------------------------------------------- tar 读取 --

fn read_block<R: Read>(r: &mut R) -> Result<Option<[u8; 512]>, UnityPackageError> {
    let mut buf = [0u8; 512];
    let mut n = 0usize;
    while n < 512 {
        let k = r.read(&mut buf[n..])?;
        if k == 0 {
            break;
        }
        n += k;
    }
    if n == 0 {
        return Ok(None);
    }
    if n < 512 {
        return Err(UnityPackageError::Format("tar 头被截断".to_string()));
    }
    Ok(Some(buf))
}

fn cstr(b: &[u8]) -> String {
    let end = b.iter().position(|&x| x == 0).unwrap_or(b.len());
    String::from_utf8_lossy(&b[..end]).into_owned()
}

/// 解析 tar 里的八进制 / base-256 数字字段。
fn parse_tar_number(b: &[u8]) -> u64 {
    if b.first().map(|x| x & 0x80 != 0).unwrap_or(false) {
        let mut v = (b[0] & 0x7f) as u64;
        for &x in &b[1..] {
            v = (v << 8) | x as u64;
        }
        return v;
    }
    let s = String::from_utf8_lossy(b);
    let t = s.trim_matches(|c: char| c == '\0' || c == ' ');
    if t.is_empty() {
        return 0;
    }
    u64::from_str_radix(t, 8).unwrap_or(0)
}

fn skip_bytes<R: Read>(r: &mut R, mut n: u64) -> Result<(), UnityPackageError> {
    let mut buf = [0u8; 8192];
    while n > 0 {
        let want = n.min(buf.len() as u64) as usize;
        let k = r.read(&mut buf[..want])?;
        if k == 0 {
            return Err(UnityPackageError::Format("tar 数据被截断".to_string()));
        }
        n -= k as u64;
    }
    Ok(())
}

fn padding_of(size: u64) -> u64 {
    (512 - (size % 512)) % 512
}

fn read_tar_data<R: Read>(r: &mut R, size: u64) -> Result<Vec<u8>, UnityPackageError> {
    let n = usize::try_from(size)
        .map_err(|_| UnityPackageError::Format("tar 成员过大".to_string()))?;
    let mut buf = vec![0u8; n];
    r.read_exact(&mut buf)?;
    skip_bytes(r, padding_of(size))?;
    Ok(buf)
}

fn skip_tar_data<R: Read>(r: &mut R, size: u64) -> Result<(), UnityPackageError> {
    skip_bytes(r, size)?;
    skip_bytes(r, padding_of(size))?;
    Ok(())
}

/// 解析 pax 扩展头，返回 (path, size)。
fn parse_pax(data: &[u8]) -> (Option<String>, Option<u64>) {
    let mut path = None;
    let mut size = None;
    let mut i = 0usize;
    while i < data.len() {
        let Some(rel) = data[i..].iter().position(|&b| b == b' ') else {
            break;
        };
        let sp = i + rel;
        let Ok(len) = String::from_utf8_lossy(&data[i..sp])
            .trim()
            .parse::<usize>()
        else {
            break;
        };
        if len == 0 || i.checked_add(len).map(|e| e > data.len()).unwrap_or(true) {
            break;
        }
        let end = i + len;
        let mut rec = &data[sp + 1..end];
        if rec.last() == Some(&b'\n') {
            rec = &rec[..rec.len() - 1];
        }
        if let Some(eq) = rec.iter().position(|&b| b == b'=') {
            let key = &rec[..eq];
            let val = &rec[eq + 1..];
            match key {
                b"path" => path = Some(String::from_utf8_lossy(val).into_owned()),
                b"size" => {
                    size = String::from_utf8_lossy(val).trim().parse::<u64>().ok();
                }
                _ => {}
            }
        }
        i = end;
    }
    (path, size)
}

fn header_name(h: &[u8; 512]) -> String {
    let name = cstr(&h[0..100]);
    let is_ustar = &h[257..262] == b"ustar";
    if is_ustar {
        let prefix = cstr(&h[345..500]);
        if !prefix.is_empty() {
            return format!("{prefix}/{name}");
        }
    }
    name
}

struct MemberReader<R: Read> {
    r: R,
    pending_path: Option<String>,
    pending_size: Option<u64>,
    done: bool,
}

impl<R: Read> MemberReader<R> {
    fn new(r: R) -> Self {
        MemberReader {
            r,
            pending_path: None,
            pending_size: None,
            done: false,
        }
    }

    fn next_member(&mut self) -> Result<Option<Member>, UnityPackageError> {
        loop {
            let Some(h) = read_block(&mut self.r)? else {
                return Ok(None);
            };
            if h.iter().all(|&b| b == 0) {
                return Ok(None);
            }
            let header_size = parse_tar_number(&h[124..136]);
            let typeflag = h[156];
            if matches!(typeflag, b'x' | b'g' | b'L' | b'K') {
                let data = read_tar_data(&mut self.r, header_size)?;
                match typeflag {
                    b'x' => {
                        let (p, s) = parse_pax(&data);
                        if p.is_some() {
                            self.pending_path = p;
                        }
                        if s.is_some() {
                            self.pending_size = s;
                        }
                    }
                    b'L' => {
                        let s = String::from_utf8_lossy(&data)
                            .trim_end_matches('\0')
                            .to_string();
                        self.pending_path = Some(s);
                    }
                    _ => {}
                }
                continue;
            }
            let raw_name = header_name(&h);
            let name = self.pending_path.take().unwrap_or(raw_name);
            let size = self.pending_size.take().unwrap_or(header_size);
            let is_file = matches!(typeflag, 0 | b'0' | b'7');
            if is_file {
                let data = read_tar_data(&mut self.r, size)?;
                let Some((guid, file_name)) = name.split_once('/') else {
                    return Err(UnityPackageError::Format(format!(
                        "tar 成员名缺少 '/'：{name}"
                    )));
                };
                return Ok(Some(Member {
                    guid: guid.to_string(),
                    file_name: file_name.to_string(),
                    data,
                }));
            }
            skip_tar_data(&mut self.r, size)?;
        }
    }
}

impl<R: Read> Iterator for MemberReader<R> {
    type Item = Result<Member, UnityPackageError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        match self.next_member() {
            Ok(Some(m)) => Some(Ok(m)),
            Ok(None) => {
                self.done = true;
                None
            }
            Err(e) => {
                self.done = true;
                Some(Err(e))
            }
        }
    }
}

/// 顺序读出包里的全部文件成员（对应 Python `_members`；整个包只解压一遍）。
pub fn read_members(src: impl AsRef<Path>) -> Result<Vec<Member>, UnityPackageError> {
    let file = File::open(src.as_ref())?;
    let dec = MultiGzDecoder::new(file);
    let mut out = Vec::new();
    for m in MemberReader::new(dec) {
        out.push(m?);
    }
    Ok(out)
}

// ------------------------------------------------------------ 路径与落盘 --

fn basename_str(s: &str) -> &str {
    match s.rfind(['/', '\\']) {
        Some(i) => &s[i + 1..],
        None => s,
    }
}

/// 路径里的目录部分（对应 `os.path.dirname` 的常用情况）。
fn dirname_str(s: &str) -> &str {
    match s.rfind(['/', '\\']) {
        Some(i) => &s[..i],
        None => "",
    }
}

/// 一个成员的落盘路径，以及它是不是「文件夹」资源的辅助文件。
///
/// 对应 Python `_target`。`fn_name` 是成员文件名（asset / asset.meta / …）。
pub fn target(outdir: &Path, raw: &str, guid: &str, fn_name: &str) -> (PathBuf, String, bool) {
    let is_folder = raw.ends_with('/') || raw.is_empty() || raw == guid;
    let stripped = raw.strip_prefix("Assets/").unwrap_or(raw);
    let rel0 = stripped.trim_end_matches('/');
    let rel = if rel0.is_empty() {
        guid.to_string()
    } else {
        rel0.to_string()
    };
    if fn_name == "asset" {
        return (outdir.join(&rel), rel, false);
    }
    let base = basename_str(&rel);
    let base = if base.is_empty() { guid } else { base };
    let aux = if fn_name == "asset.meta" {
        format!("{base}.meta")
    } else {
        format!("{base}.{fn_name}")
    };
    let parent = dirname_str(&rel);
    let dst = if parent.is_empty() {
        outdir.join(&aux)
    } else {
        outdir.join(parent).join(&aux)
    };
    (dst, rel, is_folder)
}

/// 相对路径是否安全（不含 `..`、根目录或盘符前缀）。
fn is_safe_rel(rel: &str) -> bool {
    let p = Path::new(rel);
    let mut any = false;
    for c in p.components() {
        match c {
            Component::Normal(_) => any = true,
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return false,
        }
    }
    any
}

fn emit(log: &mut Option<&mut UnpackLog<'_>>, msg: &str) {
    match log {
        Some(f) => f(msg),
        None => println!("{msg}"),
    }
}

fn write_member(
    outdir: &Path,
    paths: &HashMap<String, String>,
    guid: &str,
    fn_name: &str,
    data: &[u8],
    verbose: bool,
    log: &mut Option<&mut UnpackLog<'_>>,
) -> Result<(), UnityPackageError> {
    let raw = paths.get(guid).map(|s| s.as_str()).unwrap_or("");
    let (dst, rel, folder) = target(outdir, raw, guid, fn_name);
    if !is_safe_rel(&rel) {
        // Python 版会把 .. 原样写出去；这里选择跳过，绝不越出 outdir。
        return Ok(());
    }
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)?;
    }
    if folder {
        fs::create_dir_all(outdir.join(&rel))?;
    }
    fs::write(&dst, data)?;
    if verbose {
        let rel_display = dst
            .strip_prefix(outdir)
            .unwrap_or(dst.as_path())
            .display()
            .to_string();
        emit(
            log,
            &format!(
                "  {:>8.1} KB  {}",
                data.len() as f64 / 1024.0,
                rel_display
            ),
        );
    }
    Ok(())
}

/// 解包到 `outdir`。
///
/// * `list_only = true`：只列出每个资源的大小与原始路径（不写盘），`outdir`
///   不使用；
/// * `verbose = false`：不逐个列出文件（但仍输出最后的汇总行，与 Python 一致）；
/// * `log`：可选日志回调；`None` 时打印到标准输出。
///
/// 成功返回 0（与 Python 版返回值对应）。
pub fn unpack(
    src: impl AsRef<Path>,
    outdir: impl AsRef<Path>,
    list_only: bool,
    verbose: bool,
    log: Option<&mut UnpackLog<'_>>,
) -> Result<usize, UnityPackageError> {
    let src = src.as_ref();
    let outdir = outdir.as_ref();
    let mut log = log;

    if list_only {
        let mut paths: HashMap<String, String> = HashMap::new();
        let mut sizes: Vec<(String, usize)> = Vec::new();
        for m in read_members(src)? {
            if m.file_name == "pathname" {
                paths.insert(
                    m.guid.clone(),
                    String::from_utf8_lossy(&m.data).trim().to_string(),
                );
            } else if m.file_name == "asset" {
                sizes.push((m.guid.clone(), m.data.len()));
            }
        }
        for (guid, size) in sizes {
            let p = paths.get(&guid).map(|s| s.as_str()).unwrap_or("?");
            emit(&mut log, &format!("{size:>10}  {p}"));
        }
        return Ok(0);
    }

    if outdir.is_dir() {
        fs::remove_dir_all(outdir)?;
    }
    fs::create_dir_all(outdir)?;

    let mut paths: HashMap<String, String> = HashMap::new();
    let mut pending: HashMap<String, Vec<(String, Vec<u8>)>> = HashMap::new();
    let mut pending_order: Vec<String> = Vec::new();
    let mut n = 0usize;

    let file = File::open(src)?;
    let dec = MultiGzDecoder::new(file);
    for item in MemberReader::new(dec) {
        let m = item?;
        if m.file_name == "pathname" {
            paths.insert(
                m.guid.clone(),
                String::from_utf8_lossy(&m.data).trim().to_string(),
            );
        }
        if paths.contains_key(&m.guid) {
            if let Some(items) = pending.remove(&m.guid) {
                for (fn_name, data) in items {
                    write_member(
                        outdir,
                        &paths,
                        &m.guid,
                        &fn_name,
                        &data,
                        verbose,
                        &mut log,
                    )?;
                }
            }
            write_member(
                outdir,
                &paths,
                &m.guid,
                &m.file_name,
                &m.data,
                verbose,
                &mut log,
            )?;
        } else {
            if !pending.contains_key(&m.guid) {
                pending_order.push(m.guid.clone());
            }
            pending
                .entry(m.guid.clone())
                .or_default()
                .push((m.file_name.clone(), m.data.clone()));
        }
        n += 1;
    }
    for guid in pending_order {
        if let Some(items) = pending.remove(&guid) {
            for (fn_name, data) in items {
                write_member(outdir, &paths, &guid, &fn_name, &data, verbose, &mut log)?;
            }
        }
    }
    if verbose {
        emit(
            &mut log,
            &format!("\n{} files -> {}", n, outdir.display()),
        );
    }
    Ok(0)
}

/// 解包到 `outdir`（默认 verbose = true、打印到标准输出）。
pub fn unpack_simple(
    src: impl AsRef<Path>,
    outdir: impl AsRef<Path>,
) -> Result<usize, UnityPackageError> {
    unpack(src, outdir, false, true, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::io::Write;

    fn tar_header(name: &str, size: usize, typeflag: u8) -> [u8; 512] {
        let mut h = [0u8; 512];
        h[..name.len()].copy_from_slice(name.as_bytes());
        h[100..108].copy_from_slice(b"0000644\0");
        h[108..116].copy_from_slice(b"0000000\0");
        h[116..124].copy_from_slice(b"0000000\0");
        let sz = format!("{:011o}\0", size);
        h[124..136].copy_from_slice(sz.as_bytes());
        h[136..148].copy_from_slice(b"00000000000\0");
        h[148..156].copy_from_slice(b"        ");
        h[156] = typeflag;
        h[257..263].copy_from_slice(b"ustar\0");
        h[263..265].copy_from_slice(b"00");
        let sum: u32 = h.iter().map(|&b| b as u32).sum();
        let cs = format!("{:06o}\0 ", sum);
        h[148..156].copy_from_slice(cs.as_bytes());
        h
    }

    fn make_pkg(path: &Path, members: &[(&str, &[u8])]) {
        let mut raw: Vec<u8> = Vec::new();
        for (name, data) in members {
            raw.extend_from_slice(&tar_header(name, data.len(), b'0'));
            raw.extend_from_slice(data);
            let pad = (512 - data.len() % 512) % 512;
            raw.extend(std::iter::repeat(0u8).take(pad));
        }
        raw.extend(std::iter::repeat(0u8).take(1024));
        let f = File::create(path).unwrap();
        let mut gz = GzEncoder::new(f, Compression::default());
        gz.write_all(&raw).unwrap();
        gz.finish().unwrap();
    }

    #[test]
    fn target_strips_only_exact_assets_prefix() {
        let out = Path::new("/out");
        for (raw, want) in [
            ("Assets/steven.fbx", "steven.fbx"),
            ("Assets/Asset_01/tex.png", "Asset_01/tex.png"),
            ("Assets/shaders/x.shader", "shaders/x.shader"),
            ("Assets/textures/a.png", "textures/a.png"),
        ] {
            let (dst, rel, is_folder) = target(out, raw, &"0".repeat(32), "asset");
            assert_eq!(rel, want);
            assert!(!is_folder);
            assert_eq!(dst, out.join(want));
        }
    }

    #[test]
    fn unpack_streaming_matches_python_expectation() {
        let tmp = std::env::temp_dir().join(format!("vrmify_rs_up_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let pkg = tmp.join("a.unitypackage");
        make_pkg(
            &pkg,
            &[
                ("a1/asset", b"FBX"),
                ("a1/asset.meta", b"m1"),
                ("a1/pathname", b"Assets/Chara/model.fbx"),
                ("a1/preview.png", b"png"),
                ("b2/pathname", b"Assets/Chara/tex.png"),
                ("b2/asset", b"PNG"),
                ("c3/asset.meta", b"m3"),
                ("c3/pathname", b"Assets/Empty/"),
                ("d4/asset", b"lost"),
            ],
        );
        let out = tmp.join("out");
        unpack(&pkg, &out, false, false, None).unwrap();
        let read = |p: &str| fs::read(out.join(p)).unwrap();
        assert_eq!(read("Chara/model.fbx"), b"FBX");
        assert_eq!(read("Chara/model.fbx.meta"), b"m1");
        assert_eq!(read("Chara/model.fbx.pathname"), b"Assets/Chara/model.fbx");
        assert_eq!(read("Chara/model.fbx.preview.png"), b"png");
        assert_eq!(read("Chara/tex.png"), b"PNG");
        assert_eq!(read("Chara/tex.png.pathname"), b"Assets/Chara/tex.png");
        assert!(out.join("Empty").is_dir());
        assert_eq!(read("Empty.meta"), b"m3");
        assert_eq!(read("Empty.pathname"), b"Assets/Empty/");
        assert_eq!(read("d4"), b"lost");
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn path_traversal_is_not_written_outside() {
        let tmp = std::env::temp_dir().join(format!("vrmify_rs_up_evil_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();
        let pkg = tmp.join("evil.unitypackage");
        make_pkg(&pkg, &[("g1/pathname", b"Assets/../../evil.txt"), ("g1/asset", b"x")]);
        let out = tmp.join("out");
        unpack(&pkg, &out, false, false, None).unwrap();
        assert!(!tmp.join("evil.txt").exists());
        let _ = fs::remove_dir_all(&tmp);
    }
}
