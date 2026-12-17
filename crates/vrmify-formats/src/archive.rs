//! 压缩包扫描与解压：zip（含传统 ZipCrypto 密码）、7z、rar、tar。
//!
//! 对应 Python 的 `formats/archive.py` 以及 `convert/pipeline.py` 里的 zip
//! 文件名解码、安全解压与 PMX 贴图名纠正逻辑。tar 的未压缩 / gzip 变体由本模块
//! 原生读取（只取普通文件，去掉绝对路径与 `..`）；7z / rar / AES 加密 zip 以及
//! bzip2 / xz 压缩的 tar 使用电脑上已有的外部解压工具（7-Zip、WinRAR、Bandizip、
//! Windows 自带的 bsdtar）。
//!
//! 安全约定：只往 `dest` 里写普通文件，不创建链接、设备等特殊节点；解完会再次
//! 检查并清掉跑到 `dest` 外面的链接或文件。有密码的包不会等待标准输入，密码错误
//! 以 [`ArchiveError::Password`] 返回，错误信息里的明文密码会被替换成 `***`。

use std::borrow::Cow;
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use encoding_rs::{Encoding, GBK, SHIFT_JIS, UTF_8};

use crate::pmxio;

/// 需要密码时的中文提示（与 Python 版一致）。
pub const PASSWORD_MSG: &str = "压缩包有密码，请输入解压密码后重试（也可先手动解压再拖入文件夹）";
/// 提供的密码不正确时的中文提示（与 Python 版一致）。
pub const PASSWORD_WRONG_MSG: &str = "解压密码不正确，请重新输入";

/// 压缩包日志回调：`(消息, 标签)`，标签与转换日志相同（通常是 `Some("info")`）。
pub type ArchiveLogFn<'a> = dyn FnMut(&str, Option<&str>) + 'a;

/// 文件对话框过滤 / 拖放识别支持的外部分卷扩展名。
pub const EXTS: &[&str] = &[
    ".7z", ".rar", ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tbz", ".tar.xz", ".txz",
];

/// 压缩包需要密码或提供的密码不正确。
///
/// `wrong == false` 表示尚未提供密码；`wrong == true` 表示已经尝试过密码但校验失败。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PasswordError {
    /// 是否已经尝试过密码但校验失败。
    pub wrong: bool,
}

impl PasswordError {
    /// 构造一个密码错误描述。
    pub fn new(wrong: bool) -> Self {
        PasswordError { wrong }
    }

    /// 对应的中文提示文本。
    pub fn message(&self) -> &'static str {
        if self.wrong {
            PASSWORD_WRONG_MSG
        } else {
            PASSWORD_MSG
        }
    }
}

impl std::fmt::Display for PasswordError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for PasswordError {}

/// 压缩包操作的错误。
#[derive(Debug, thiserror::Error)]
pub enum ArchiveError {
    /// 压缩包需要密码或密码不正确。
    #[error("{0}")]
    Password(#[from] PasswordError),
    /// 解压失败、工具缺失或格式不支持。
    #[error("{0}")]
    Message(String),
    /// 文件系统读写失败。
    #[error("文件读写失败：{0}")]
    Io(#[from] io::Error),
}

impl ArchiveError {
    /// 是否为密码相关错误（`Some(wrong)`），其它错误为 `None`。
    pub fn password_wrong(&self) -> Option<bool> {
        match self {
            ArchiveError::Password(p) => Some(p.wrong),
            _ => None,
        }
    }
}

// ------------------------------------------------------------------ 工具 --

/// 找到的外部解压工具（找不到的字段为 `None`）。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Tools {
    /// 7-Zip 的 `7z` / `7za` / `7zz` 可执行文件。
    pub sevenzip: Option<PathBuf>,
    /// WinRAR 的 `UnRAR` / `Rar` 可执行文件。
    pub unrar: Option<PathBuf>,
    /// Bandizip 的 `bz.exe`。
    pub bandizip: Option<PathBuf>,
    /// bsdtar（libarchive）可执行文件。
    pub bsdtar: Option<PathBuf>,
    /// 是否可用的 py7zr；Rust 版不内嵌 py7zr，恒为 `false`。
    pub py7zr: bool,
}

impl Tools {
    /// 按 Python 的工具键名读取路径：`"7z"`、`"unrar"`、`"bandizip"`、`"bsdtar"`。
    pub fn get(&self, key: &str) -> Option<&Path> {
        match key {
            "7z" => self.sevenzip.as_deref(),
            "unrar" => self.unrar.as_deref(),
            "bandizip" => self.bandizip.as_deref(),
            "bsdtar" => self.bsdtar.as_deref(),
            _ => None,
        }
    }
}

static TOOLS_CACHE: Mutex<Option<Tools>> = Mutex::new(None);

/// 读取并缓存本机可用的解压工具；`refresh = true` 时重新探测。
pub fn tools(refresh: bool) -> Tools {
    let mut guard = match TOOLS_CACHE.lock() {
        Ok(g) => g,
        Err(e) => e.into_inner(),
    };
    if guard.is_none() || refresh {
        *guard = Some(detect_tools());
    }
    guard.clone().unwrap_or_default()
}

fn detect_tools() -> Tools {
    let mut dirs: Vec<PathBuf> = reg_paths();
    let mut pf: Vec<PathBuf> = Vec::new();
    for key in ["ProgramW6432", "ProgramFiles", "ProgramFiles(x86)"] {
        if let Some(v) = std::env::var_os(key) {
            if !v.is_empty() {
                pf.push(PathBuf::from(v));
            }
        }
    }
    for p in &pf {
        dirs.push(p.join("7-Zip"));
    }
    let mut unrar_dirs = dirs.clone();
    for p in &pf {
        unrar_dirs.push(p.join("WinRAR"));
    }
    let mut bz_dirs = dirs.clone();
    for p in &pf {
        bz_dirs.push(p.join("Bandizip"));
    }
    if cfg!(not(windows)) {
        for d in ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"] {
            let p = PathBuf::from(d);
            dirs.push(p.clone());
            unrar_dirs.push(p.clone());
            bz_dirs.push(p);
        }
    }
    Tools {
        sevenzip: find_tool(
            &["7z.exe", "7za.exe", "7zz.exe", "7z", "7za", "7zz", "7zr"],
            &dirs,
        ),
        unrar: find_tool(&["UnRAR.exe", "Rar.exe", "unrar", "rar"], &unrar_dirs),
        bandizip: find_tool(&["bz.exe"], &bz_dirs),
        bsdtar: find_bsdtar(),
        py7zr: false,
    }
}

fn find_tool(names: &[&str], dirs: &[PathBuf]) -> Option<PathBuf> {
    for d in dirs {
        for n in names {
            let p = d.join(n);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    let path = std::env::var_os("PATH")?;
    for d in std::env::split_paths(&path) {
        for n in names {
            let p = d.join(n);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

/// 从注册表读取 7-Zip / WinRAR / Bandizip 的安装目录（非 Windows 返回空）。
#[cfg(windows)]
fn reg_paths() -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::new();
    let queries: [(&str, &[&str]); 3] = [
        (r"SOFTWARE\7-Zip", &["Path64", "Path"]),
        (r"SOFTWARE\WinRAR", &["exe64", "exe32"]),
        (r"SOFTWARE\Bandizip", &["ProgramFolder"]),
    ];
    for (key, vals) in queries {
        for root in ["HKLM", "HKCU"] {
            for view in ["/reg:64", "/reg:32"] {
                let full = format!("{root}\\{key}");
                for val in vals {
                    let mut cmd = Command::new("reg");
                    cmd.args(["query", &full, "/v", val, view])
                        .stdin(Stdio::null())
                        .stdout(Stdio::piped())
                        .stderr(Stdio::null());
                    #[cfg(windows)]
                    {
                        use std::os::windows::process::CommandExt;
                        cmd.creation_flags(0x0800_0000);
                    }
                    let Ok(o) = cmd.output() else { continue };
                    if !o.status.success() {
                        continue;
                    }
                    let text = decode_output(&o.stdout);
                    for line in text.lines() {
                        if let Some(pos) =
                            line.find("REG_SZ").or_else(|| line.find("REG_EXPAND_SZ"))
                        {
                            let kind_len = if line[pos..].starts_with("REG_EXPAND_SZ") {
                                "REG_EXPAND_SZ".len()
                            } else {
                                "REG_SZ".len()
                            };
                            let value = line[pos + kind_len..].trim();
                            if value.is_empty() {
                                continue;
                            }
                            let p = PathBuf::from(value);
                            let dir = if value.to_lowercase().ends_with(".exe") {
                                p.parent().map(Path::to_path_buf).unwrap_or(p)
                            } else {
                                p
                            };
                            if !out.contains(&dir) {
                                out.push(dir);
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// 非 Windows 没有注册表。
#[cfg(not(windows))]
fn reg_paths() -> Vec<PathBuf> {
    Vec::new()
}

fn find_bsdtar() -> Option<PathBuf> {
    let mut cands: Vec<PathBuf> = Vec::new();
    if cfg!(windows) {
        let root = std::env::var_os("SystemRoot").unwrap_or_else(|| "C:\\Windows".into());
        cands.push(PathBuf::from(root).join("System32").join("tar.exe"));
    } else if cfg!(target_os = "macos") {
        for p in [
            "/opt/homebrew/bin/bsdtar",
            "/usr/local/bin/bsdtar",
            "/usr/bin/tar",
        ] {
            cands.push(PathBuf::from(p));
        }
    }
    if let Some(path) = std::env::var_os("PATH") {
        for d in std::env::split_paths(&path) {
            let p = d.join("bsdtar");
            if !cands.contains(&p) {
                cands.push(p);
            }
        }
    }
    for p in cands {
        if !p.is_file() {
            continue;
        }
        let cmd = vec![p.as_os_str().to_os_string(), "--version".into()];
        match run_process(&cmd, Duration::from_secs(10)) {
            Ok(o) => {
                let text = decode_output(&o.stdout);
                if text.contains("bsdtar") || text.contains("libarchive") {
                    return Some(p);
                }
            }
            Err(_) => continue,
        }
    }
    None
}

// ------------------------------------------------------------------ 子进程 --

struct ProcessOutput {
    success: bool,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
}

/// 启动子进程并等待（带超时）；标准输入固定为空，避免外部工具卡在密码提示。
fn run_process(cmd: &[std::ffi::OsString], timeout: Duration) -> Result<ProcessOutput, String> {
    let Some(program) = cmd.first() else {
        return Err("命令为空".to_string());
    };
    // 外部工具自己的命令行路径不经过 Rust 标准库，超长路径先转成扩展长度形式。
    let program_path = Path::new(program);
    let mut c = if program_path.is_absolute() {
        Command::new(crate::longpath::long_path(program_path))
    } else {
        Command::new(program)
    };
    c.args(&cmd[1..])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x0800_0000);
    }
    let mut child = c.spawn().map_err(|e| e.to_string())?;
    let mut out_pipe = child.stdout.take();
    let mut err_pipe = child.stderr.take();
    let out_thread = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(p) = out_pipe.as_mut() {
            let _ = p.read_to_end(&mut buf);
        }
        buf
    });
    let err_thread = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(p) = err_pipe.as_mut() {
            let _ = p.read_to_end(&mut buf);
        }
        buf
    });
    let start = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Ok(st),
            Ok(None) => {
                if start.elapsed() >= timeout {
                    let _ = child.kill();
                    let _ = child.wait();
                    break Err("超时".to_string());
                }
                thread::sleep(Duration::from_millis(20));
            }
            Err(e) => break Err(e.to_string()),
        }
    };
    let stdout = out_thread.join().unwrap_or_default();
    let stderr = err_thread.join().unwrap_or_default();
    status.map(|st| ProcessOutput {
        success: st.success(),
        stdout,
        stderr,
    })
}

/// 执行外部命令并返回 `(是否成功, 最后 400 个字符的输出)`，与 Python `_run` 一致。
fn run_tool(cmd: &[std::ffi::OsString], timeout_secs: u64) -> (bool, String) {
    let r = match run_process(cmd, Duration::from_secs(timeout_secs)) {
        Ok(o) => o,
        Err(e) => return (false, e),
    };
    let err = decode_output(&r.stderr).trim().to_string();
    let out = decode_output(&r.stdout).trim().to_string();
    let msg = if !r.success {
        if !err.is_empty() && !out.is_empty() && !err.contains(&out) {
            format!("{out}\n{err}").trim().to_string()
        } else if !err.is_empty() {
            err
        } else {
            out
        }
    } else if !err.is_empty() {
        err
    } else {
        out
    };
    let chars: Vec<char> = msg.chars().collect();
    let tail: String = if chars.len() > 400 {
        chars[chars.len() - 400..].iter().collect()
    } else {
        msg
    };
    (r.success, tail)
}

/// 优先严格按 UTF-8 解码外部工具输出，失败后按系统本地编码（这里用 GBK）解码。
fn decode_output(raw: &[u8]) -> String {
    if raw.is_empty() {
        return String::new();
    }
    match std::str::from_utf8(raw) {
        Ok(s) => s.to_string(),
        Err(_) => GBK.decode(raw).0.into_owned(),
    }
}

fn mask_password(msg: &str, password: &str) -> String {
    if password.is_empty() || msg.is_empty() {
        msg.to_string()
    } else {
        msg.replace(password, "***")
    }
}

/// 外部工具输出里的密码提示检测（对应 Python 的 `_PASSWORD` 正则）。
fn has_password_phrase(msg: &str) -> bool {
    let s = msg.to_lowercase();
    if s.contains("passphrase") || s.contains("encrypt") {
        return true;
    }
    for word in [
        "wrong",
        "bad",
        "invalid",
        "incorrect",
        "missing",
        "need",
        "enter",
        "require",
        "requires",
        "required",
    ] {
        if s.contains(&format!("{word} password")) {
            return true;
        }
    }
    let bytes = s.as_bytes();
    let p = b"password";
    let mut from = 0usize;
    while from + p.len() <= bytes.len() {
        let Some(rel) = bytes[from..].windows(p.len()).position(|w| w == p) else {
            break;
        };
        let mut i = from + rel + p.len();
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if s[i..].starts_with("is") {
            let mut j = i + 2;
            if j < bytes.len() && bytes[j].is_ascii_whitespace() {
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                i = j;
            }
        }
        for word in [
            "required",
            "needed",
            "wrong",
            "incorrect",
            "invalid",
            "error",
            "missing",
            "mismatch",
            ":",
        ] {
            if s[i..].starts_with(word) {
                return true;
            }
        }
        from += rel + p.len();
    }
    for phrase in [
        "密码错误",
        "需要密码",
        "请输入密码",
        "输入密码",
        "加密",
        "密碼錯誤",
        "需要密碼",
        "請輸入密碼",
        "輸入密碼",
        "パスワードが違",
        "パスワードが必要",
        "パスワードを入力",
        "暗号化",
    ] {
        if msg.contains(phrase) {
            return true;
        }
    }
    false
}

fn strip_paths(msg: &str, paths: &[&Path]) -> String {
    let mut tokens: Vec<String> = Vec::new();
    for p in paths {
        for v in [Some(*p), p.parent(), p.file_name().map(Path::new)] {
            let Some(v) = v else { continue };
            let text = v.to_string_lossy();
            if text.chars().count() < 2 {
                continue;
            }
            for t in [text.to_string(), text.replace('\\', "/")] {
                if !tokens.contains(&t) {
                    tokens.push(t);
                }
            }
        }
    }
    tokens.sort_by_key(|t| std::cmp::Reverse(t.chars().count()));
    let mut clean = msg.to_string();
    for tok in tokens {
        clean = replace_ci(&clean, &tok, " ");
    }
    clean
}

fn replace_ci(hay: &str, needle: &str, replacement: &str) -> String {
    if needle.is_empty() {
        return hay.to_string();
    }
    // 用 ASCII 小写化：字节位置与原文一一对应，切片不会落到多字节字符中间。
    let lower_hay = hay.to_ascii_lowercase();
    let lower_needle = needle.to_ascii_lowercase();
    let mut out = String::new();
    let mut pos = 0usize;
    while let Some(rel) = lower_hay[pos..].find(&lower_needle) {
        let start = pos + rel;
        out.push_str(&hay[pos..start]);
        out.push_str(replacement);
        pos = start + lower_needle.len();
        if pos > hay.len() {
            break;
        }
    }
    out.push_str(&hay[pos..]);
    out
}

fn emit(log: &mut Option<&mut ArchiveLogFn<'_>>, msg: &str, tag: Option<&str>) {
    if let Some(f) = log.as_mut() {
        (**f)(msg, tag);
    }
}

// ------------------------------------------------------------------ 路径 --

fn abs_path(path: &Path) -> PathBuf {
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|d| d.join(path))
            .unwrap_or_else(|_| path.to_path_buf())
    }
}

/// 把压缩包里的名字拆成安全的相对路径片段（去掉绝对路径、盘符与 `.` / `..`）。
fn safe_parts(name: &str) -> Vec<String> {
    let norm = name.replace('\\', "/");
    let mut parts: Vec<String> = norm
        .split('/')
        .filter(|p| !p.is_empty() && *p != "." && *p != "..")
        .map(str::to_string)
        .collect();
    if parts.first().map(|p| p.contains(':')).unwrap_or(false) {
        parts.remove(0);
    }
    parts
}

fn join_parts(base: &Path, rel: &str) -> PathBuf {
    let mut p = base.to_path_buf();
    for part in rel.split('/') {
        if !part.is_empty() {
            p.push(part);
        }
    }
    p
}

fn clear_dir_impl(dest: &Path) -> io::Result<()> {
    for ent in fs::read_dir(dest)? {
        let ent = ent?;
        let p = ent.path();
        let ft = ent.file_type()?;
        if ft.is_dir() && !ft.is_symlink() {
            let _ = fs::remove_dir_all(&p);
        } else {
            let _ = fs::remove_file(&p);
        }
    }
    Ok(())
}

/// 清空目录里的所有内容（目录本身保留）。
pub fn clear_dir(dest: &Path) -> io::Result<()> {
    clear_dir_impl(dest)
}

/// 解完检查：不在 `dest` 内的文件 / 链接都删掉，返回普通文件数。
pub fn count_and_check(dest: &Path) -> io::Result<usize> {
    let root = fs::canonicalize(dest)?;
    fn walk(dir: &Path, root: &Path, n: &mut usize) -> io::Result<()> {
        for ent in fs::read_dir(dir)? {
            let ent = ent?;
            let p = ent.path();
            let md = fs::symlink_metadata(&p)?;
            let ft = md.file_type();
            let mut bad = ft.is_symlink();
            if !bad {
                match fs::canonicalize(&p) {
                    Ok(real) => {
                        if real == root || !real.starts_with(root) {
                            bad = true;
                        }
                    }
                    Err(_) => bad = true,
                }
            }
            if bad {
                if ft.is_dir() && !ft.is_symlink() {
                    let _ = fs::remove_dir_all(&p);
                } else {
                    let _ = fs::remove_file(&p);
                }
                continue;
            }
            if ft.is_dir() {
                walk(&p, root, n)?;
            } else if ft.is_file() {
                *n += 1;
            }
        }
        Ok(())
    }
    let mut n = 0usize;
    walk(dest, &root, &mut n)?;
    Ok(n)
}

// ------------------------------------------------------------------ 类型识别 --

const TAR_SUFFIXES: &[&str] = &[
    ".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tbz", ".tar.xz", ".txz",
];

/// 识别扩展名对应的类型：`"7z"` / `"rar"` / `"tar"`，其它返回 `None`。
/// 分卷包只认第一卷（`.part1.rar`、`.7z.001`）。
pub fn kind(path: &Path) -> Option<&'static str> {
    let n = path
        .file_name()
        .map(|s| s.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    if let Some(rest) = n.strip_suffix(".rar") {
        if let Some(pos) = rest.rfind(".part") {
            let num = &rest[pos + 5..];
            if !num.is_empty() && num.bytes().all(|b| b.is_ascii_digit()) {
                return if num.parse::<u64>().ok() == Some(1) {
                    Some("rar")
                } else {
                    None
                };
            }
        }
        return Some("rar");
    }
    if let Some(pos) = n.rfind(".7z.") {
        let num = &n[pos + 4..];
        if num.len() == 3 && num.bytes().all(|b| b.is_ascii_digit()) {
            return if num.parse::<u64>().ok() == Some(1) {
                Some("7z")
            } else {
                None
            };
        }
    }
    if n.ends_with(".7z") {
        return Some("7z");
    }
    if TAR_SUFFIXES.iter().any(|s| n.ends_with(s)) {
        return Some("tar");
    }
    None
}

// ------------------------------------------------------------------ tar --

fn is_zero_block(h: &[u8; 512]) -> bool {
    h.iter().all(|&b| b == 0)
}

fn tar_field(h: &[u8], start: usize, len: usize) -> String {
    let mut end = start + len;
    while end > start && (h[end - 1] == 0 || h[end - 1] == b' ') {
        end -= 1;
    }
    String::from_utf8_lossy(&h[start..end]).into_owned()
}

fn tar_number(bytes: &[u8]) -> Option<u64> {
    if bytes.is_empty() {
        return Some(0);
    }
    if bytes[0] & 0x80 != 0 {
        let mut v: u64 = 0;
        for &b in bytes {
            v = v.checked_mul(256)?.checked_add(b as u64)?;
        }
        let high = 1u64 << (bytes.len() * 8 - 1);
        let mask = if bytes.len() >= 8 { 0 } else { high };
        return Some(v & !mask);
    }
    let text: String = bytes
        .iter()
        .take_while(|&&b| b != 0)
        .take_while(|&&b| b != b' ')
        .map(|&b| b as char)
        .collect();
    let text = text.trim();
    if text.is_empty() {
        return Some(0);
    }
    u64::from_str_radix(text, 8).ok()
}

fn tar_checksum(h: &[u8; 512]) -> Option<u64> {
    let mut sum: u64 = 0;
    for (i, &b) in h.iter().enumerate() {
        sum += if (148..156).contains(&i) {
            b' ' as u64
        } else {
            b as u64
        };
    }
    Some(sum)
}

fn read_block<R: Read>(r: &mut R) -> io::Result<Option<[u8; 512]>> {
    let mut h = [0u8; 512];
    let mut got = 0usize;
    while got < 512 {
        let n = r.read(&mut h[got..])?;
        if n == 0 {
            if got == 0 {
                return Ok(None);
            }
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "tar 头不完整"));
        }
        got += n;
    }
    Ok(Some(h))
}

fn skip_exact<R: Read>(r: &mut R, mut n: usize) -> io::Result<()> {
    let mut buf = [0u8; 8192];
    while n > 0 {
        let k = n.min(buf.len());
        r.read_exact(&mut buf[..k])?;
        n -= k;
    }
    Ok(())
}

fn read_all_padded<R: Read>(r: &mut R, size: usize, out: &mut Vec<u8>) -> io::Result<()> {
    out.resize(size, 0);
    r.read_exact(out)?;
    let pad = (512 - size % 512) % 512;
    skip_exact(r, pad)
}

fn parse_pax(data: &[u8]) -> (Option<String>, Option<u64>) {
    let mut path = None;
    let mut size = None;
    let mut pos = 0usize;
    while pos < data.len() {
        let Some(space) = data[pos..].iter().position(|&b| b == b' ') else {
            break;
        };
        let len_txt = String::from_utf8_lossy(&data[pos..pos + space]);
        let Ok(len) = len_txt.trim().parse::<usize>() else {
            break;
        };
        if len == 0 || pos + len > data.len() {
            break;
        }
        let rec = &data[pos + space + 1..pos + len];
        let rec = rec.strip_suffix(b"\n").unwrap_or(rec);
        if let Some(eq) = rec.iter().position(|&b| b == b'=') {
            let key = String::from_utf8_lossy(&rec[..eq]);
            let val = String::from_utf8_lossy(&rec[eq + 1..]).into_owned();
            if key == "path" {
                path = Some(val);
            } else if key == "size" {
                size = val.trim().parse::<u64>().ok();
            }
        }
        pos += len;
    }
    (path, size)
}

fn safe_tar_reader<R: Read>(mut r: &mut R, dest: &Path) -> Result<usize, ArchiveError> {
    fs::create_dir_all(dest)?;
    let root = fs::canonicalize(dest)?;
    let mut count = 0usize;
    let mut pending_path: Option<String> = None;
    let mut pending_size: Option<u64> = None;
    loop {
        let Some(h) = read_block(&mut r)? else { break };
        if is_zero_block(&h) {
            break;
        }
        let Some(stored) = tar_number(&h[148..156]) else {
            return Err(ArchiveError::Message("tar 头校验和无法解析".to_string()));
        };
        let Some(sum) = tar_checksum(&h) else {
            return Err(ArchiveError::Message("tar 头校验和无法计算".to_string()));
        };
        if stored != sum {
            return Err(ArchiveError::Message(
                "tar 头校验失败（文件可能已损坏）".to_string(),
            ));
        }
        let typeflag = h[156];
        let mut header_name = tar_field(&h, 0, 100);
        let prefix = tar_field(&h, 345, 155);
        if !prefix.is_empty() && &h[257..262] == b"ustar" {
            header_name = format!("{prefix}/{header_name}");
        }
        let Some(header_size) = tar_number(&h[124..136]) else {
            return Err(ArchiveError::Message("tar 文件大小无法解析".to_string()));
        };
        let size = pending_size.take().unwrap_or(header_size);
        let usize_size =
            usize::try_from(size).map_err(|_| ArchiveError::Message("tar 文件过大".to_string()))?;
        let padded = |n: usize| -> usize {
            let pad = (512 - n % 512) % 512;
            n + pad
        };
        let add_pad = padded(usize_size) - usize_size;
        match typeflag {
            b'x' | b'X' | b'g' => {
                let mut data = Vec::new();
                read_all_padded(&mut r, usize_size, &mut data)?;
                if typeflag != b'g' {
                    let (p, s) = parse_pax(&data);
                    if p.is_some() {
                        pending_path = p;
                    }
                    if s.is_some() {
                        pending_size = s;
                    }
                }
                continue;
            }
            b'L' => {
                let mut data = Vec::new();
                read_all_padded(&mut r, usize_size, &mut data)?;
                let end = data.iter().position(|&b| b == 0).unwrap_or(data.len());
                pending_path = Some(String::from_utf8_lossy(&data[..end]).into_owned());
                continue;
            }
            b'K' => {
                skip_exact(&mut r, padded(usize_size))?;
                continue;
            }
            _ => {}
        }
        let name = pending_path.take().unwrap_or(header_name);
        let is_file = typeflag == 0 || typeflag == b'0' || typeflag == b'7';
        if !is_file {
            skip_exact(&mut r, padded(usize_size))?;
            pending_size = None;
            continue;
        }
        let parts = safe_parts(&name);
        let mut target: Option<PathBuf> = None;
        if !parts.is_empty() {
            let mut cur = root.clone();
            let mut ok = true;
            for comp in &parts[..parts.len() - 1] {
                cur.push(comp);
                match fs::symlink_metadata(&cur) {
                    Ok(md) => {
                        if md.file_type().is_symlink() || !md.is_dir() {
                            ok = false;
                            break;
                        }
                    }
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {
                        if fs::create_dir(&cur).is_err() {
                            ok = false;
                            break;
                        }
                    }
                    Err(_) => {
                        ok = false;
                        break;
                    }
                }
                if let Ok(real) = fs::canonicalize(&cur) {
                    if real != root && !real.starts_with(&root) {
                        ok = false;
                        break;
                    }
                } else {
                    ok = false;
                    break;
                }
            }
            if ok {
                let p = cur.join(&parts[parts.len() - 1]);
                if let Ok(md) = fs::symlink_metadata(&p) {
                    if md.file_type().is_symlink() || md.is_dir() {
                        ok = false;
                    }
                }
                if ok {
                    target = Some(p);
                }
            }
        }
        match target {
            Some(target) => {
                let mut f = File::create(&target)?;
                let mut remaining = usize_size;
                let mut buf = [0u8; 65536];
                while remaining > 0 {
                    let k = remaining.min(buf.len());
                    r.read_exact(&mut buf[..k])?;
                    f.write_all(&buf[..k])?;
                    remaining -= k;
                }
                skip_exact(&mut r, add_pad)?;
                count += 1;
            }
            None => {
                skip_exact(&mut r, padded(usize_size))?;
            }
        }
    }
    Ok(count)
}

fn extract_tar_native(path: &Path, dest: &Path) -> Result<usize, ArchiveError> {
    let mut file = File::open(path)?;
    let mut magic = [0u8; 6];
    let n = file.read(&mut magic)?;
    file.seek(SeekFrom::Start(0))?;
    if n >= 2 && magic[0] == 0x1f && magic[1] == 0x8b {
        let mut gz = flate2::read::MultiGzDecoder::new(file);
        return safe_tar_reader(&mut gz, dest);
    }
    if (n >= 3 && &magic[..3] == b"BZh") || (n >= 6 && &magic[..6] == b"\xfd7zXZ\x00") {
        return extract_tar_external(path, dest);
    }
    safe_tar_reader(&mut file, dest)
}

fn extract_tar_external(path: &Path, dest: &Path) -> Result<usize, ArchiveError> {
    let t = tools(false);
    let Some(tar) = t.bsdtar else {
        return Err(ArchiveError::Message(
            "没有找到能解这种 tar 压缩的工具，请安装 7-Zip（https://www.7-zip.org/）后重试，\
             或者先手动解压再把文件夹拖进来"
                .to_string(),
        ));
    };
    let src = crate::longpath::long_path(&abs_path(path));
    let dest_abs = crate::longpath::long_path(&abs_path(dest));
    let cmd: Vec<std::ffi::OsString> = vec![
        tar.into_os_string(),
        "-xf".into(),
        src.into_os_string(),
        "-C".into(),
        dest_abs.into_os_string(),
    ];
    let (ok, msg) = run_tool(&cmd, 1800);
    if ok {
        let n = count_and_check(dest)?;
        if n > 0 {
            return Ok(n);
        }
    }
    Err(ArchiveError::Message(format!(
        "解压失败。常见原因：有密码、分卷不全、文件损坏；只用 Windows 自带的 tar 时，\
         文件名里有系统编码（简体中文系统是 GBK）以外的字符、或者是 Windows 10 上 LZMA 压缩的 7z \
         都解不了——装 7-Zip（https://www.7-zip.org/）可以解决：\n  {msg}"
    )))
}

// ------------------------------------------------------------------ zip 文件名解码 --

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LegacyEnc {
    Utf8,
    Gbk,
    Cp932,
}

fn encoding_of(e: LegacyEnc) -> &'static Encoding {
    match e {
        LegacyEnc::Utf8 => UTF_8,
        LegacyEnc::Gbk => GBK,
        LegacyEnc::Cp932 => SHIFT_JIS,
    }
}

fn decode_strict(raw: &[u8], enc: &'static Encoding) -> Option<String> {
    enc.decode_without_bom_handling_and_without_replacement(raw)
        .map(Cow::into_owned)
}

/// 文件名解码结果像不像正常的中日文：常用汉字、假名、ASCII 加分，半角片假名等乱码特征扣分。
fn score_text(text: &str) -> i64 {
    let mut sc = 0i64;
    for ch in text.chars() {
        let o = ch as u32;
        if o < 0x80
            || (0x4e00..=0x9fff).contains(&o)
            || (0x3040..=0x30ff).contains(&o)
            || (0x3000..=0x303f).contains(&o)
            || (0xff01..=0xff5e).contains(&o)
        {
            sc += 1;
        } else if (0xff61..=0xff9f).contains(&o) || (0xe000..=0xf8ff).contains(&o) {
            sc -= 3;
        }
    }
    sc
}

/// 判断一个字符是否属于 GB2312（Python 用 `ch.encode("gb2312")` 判断常用字）。
fn is_gb2312_char(ch: char) -> bool {
    if ch.is_ascii() {
        return true;
    }
    let mut buf = [0u8; 4];
    let s = ch.encode_utf8(&mut buf);
    let (bytes, _, had_errors) = GBK.encode(s);
    if had_errors || bytes.len() != 2 {
        return false;
    }
    let lead = bytes[0];
    let trail = bytes[1];
    if !(0xa1..=0xfe).contains(&trail) {
        return false;
    }
    // GB2312 的区：符号区 A1-A9，汉字区 B0-F7；AA-AF 是 GBK 扩展区，不算常用字。
    (0xa1..=0xa9).contains(&lead) || (0xb0..=0xf7).contains(&lead)
}

fn common_count(text: &str) -> i64 {
    text.chars().filter(|&c| is_gb2312_char(c)).count() as i64
}

fn cp932_slash_fix(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len());
    let mut i = 0usize;
    while i < raw.len() {
        let b = raw[i];
        let is_lead = (0x81..=0x9f).contains(&b) || (0xe0..=0xfc).contains(&b);
        if is_lead && i + 1 < raw.len() && raw[i + 1] == b'/' {
            out.push(b);
            out.push(b'\\');
            i += 2;
        } else {
            out.push(b);
            i += 1;
        }
    }
    out
}

/// 一个文件名的候选解码，按「常用字多」排序（同分时 `first` 优先），只保留严格解码得通的。
fn decodings(raw: &[u8], first: LegacyEnc) -> Vec<String> {
    let mut tries: Vec<Vec<u8>> = vec![raw.to_vec()];
    let fixed = cp932_slash_fix(raw);
    if fixed != raw {
        tries.push(fixed);
    }
    let mut out: Vec<String> = Vec::new();
    for r in &tries {
        for enc in [first, LegacyEnc::Gbk, LegacyEnc::Cp932, LegacyEnc::Utf8] {
            if let Some(name) = decode_strict(r, encoding_of(enc)) {
                let name = name.replace('\\', "/");
                if !out.contains(&name) {
                    out.push(name);
                }
            }
        }
    }
    if out.is_empty() {
        let s = encoding_of(first).decode(raw).0.into_owned();
        return vec![s.replace('\\', "/")];
    }
    let mut indexed: Vec<(usize, String)> = out.into_iter().enumerate().collect();
    indexed.sort_by(|(ia, a), (ib, b)| {
        common_count(b)
            .cmp(&common_count(a))
            .then_with(|| ia.cmp(ib))
    });
    indexed.into_iter().map(|(_, s)| s).collect()
}

fn unicode_path_extra(extra: &[u8]) -> Option<(u32, String)> {
    let mut pos = 0usize;
    let n = extra.len();
    while pos + 4 <= n {
        let tp = u16::from_le_bytes([extra[pos], extra[pos + 1]]);
        let ln = u16::from_le_bytes([extra[pos + 2], extra[pos + 3]]) as usize;
        let end = pos + 4 + ln;
        if end > n {
            break;
        }
        if tp == 0x7075 && ln >= 5 {
            let ver = extra[pos + 4];
            let crc = u32::from_le_bytes([
                extra[pos + 5],
                extra[pos + 6],
                extra[pos + 7],
                extra[pos + 8],
            ]);
            if ver == 1 {
                if let Ok(s) = std::str::from_utf8(&extra[pos + 9..end]) {
                    let name = s.split('\0').next().unwrap_or("");
                    if !name.is_empty() {
                        return Some((crc, name.to_string()));
                    }
                }
            }
        }
        pos = end;
    }
    None
}

// ------------------------------------------------------------------ zip 结构 --

fn rd16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

fn rd32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn rd64(b: &[u8], off: usize) -> u64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[off..off + 8]);
    u64::from_le_bytes(a)
}

/// zip 中央目录里一个条目的信息（已经过文件名解码）。
#[derive(Clone, Debug)]
pub struct ZipInfo {
    /// 默认解码后的文件名。
    pub name: String,
    /// 中央目录里的原始文件名字节。
    pub raw_name: Vec<u8>,
    /// 通用标志位（`0x800` 表示 UTF-8，`0x1` 表示加密）。
    pub flags: u16,
    /// 压缩方式（0 = 存储，8 = deflate，99 = AES）。
    pub method: u16,
    /// DOS 修改时间。
    pub mod_time: u16,
    /// 未压缩数据的 CRC32。
    pub crc32: u32,
    /// 压缩后大小。
    pub compressed_size: u64,
    /// 未压缩大小。
    pub uncompressed_size: u64,
    /// 本地文件头相对压缩包起点的偏移。
    pub local_header_offset: u64,
    /// 外部属性。
    pub external_attrs: u32,
    /// 中央目录扩展字段原文。
    pub extra: Vec<u8>,
    /// 文件名是否以 `/` 结尾。
    pub is_dir: bool,
}

impl ZipInfo {
    /// 是否加了传统 ZipCrypto 或 AES 密码。
    pub fn is_encrypted(&self) -> bool {
        self.flags & 0x1 != 0
    }
}

/// 一个 zip 条目和它所有可能的文件名解码（第一个是默认）。
#[derive(Clone, Debug)]
pub struct ZipMember {
    /// 条目信息，`info.name` 为默认候选名。
    pub info: ZipInfo,
    /// 候选文件名（至少一个）。
    pub names: Vec<String>,
}

#[derive(Clone, Debug)]
struct CentralEntry {
    raw_name: Vec<u8>,
    flags: u16,
    method: u16,
    mod_time: u16,
    crc32: u32,
    compressed_size: u64,
    uncompressed_size: u64,
    local_header_offset: u64,
    external_attrs: u32,
    extra: Vec<u8>,
}

fn extra_zip64(
    extra: &[u8],
    need_uncomp: bool,
    need_comp: bool,
    need_off: bool,
) -> Option<(u64, u64, u64)> {
    let mut pos = 0usize;
    while pos + 4 <= extra.len() {
        let tp = rd16(extra, pos);
        let ln = rd16(extra, pos + 2) as usize;
        let end = pos + 4 + ln;
        if end > extra.len() {
            break;
        }
        if tp == 0x0001 {
            let body = &extra[pos + 4..end];
            let mut p = 0usize;
            let mut get = |need: bool| -> Option<u64> {
                if !need {
                    return Some(0);
                }
                if p + 8 > body.len() {
                    return None;
                }
                let v = rd64(body, p);
                p += 8;
                Some(v)
            };
            let u = get(need_uncomp)?;
            let c = get(need_comp)?;
            let o = get(need_off)?;
            return Some((u, c, o));
        }
        pos = end;
    }
    None
}

fn read_central(path: &Path) -> Result<Vec<CentralEntry>, ArchiveError> {
    let mut f = File::open(path)?;
    let len = f.metadata()?.len();
    if len < 22 {
        return Err(ArchiveError::Message(
            "不是有效的 zip 文件（文件过短）".to_string(),
        ));
    }
    let tail_len = len.min(65557) as usize;
    let tail_start = len - tail_len as u64;
    f.seek(SeekFrom::Start(tail_start))?;
    let mut tail = vec![0u8; tail_len];
    f.read_exact(&mut tail)?;
    let mut eocd: Option<usize> = None;
    let mut i = tail.len().saturating_sub(22);
    loop {
        if &tail[i..i + 4] == b"PK\x05\x06" {
            eocd = Some(i);
            break;
        }
        if i == 0 {
            break;
        }
        i -= 1;
    }
    let Some(ei) = eocd else {
        return Err(ArchiveError::Message(
            "不是有效的 zip 文件（找不到中央目录结尾）".to_string(),
        ));
    };
    let mut total = rd16(&tail, ei + 10) as u64;
    let mut cd_size = rd32(&tail, ei + 12) as u64;
    let mut cd_offset = rd32(&tail, ei + 16) as u64;
    if total == 0xffff || cd_size == 0xffff_ffff || cd_offset == 0xffff_ffff {
        let eocd_abs = tail_start + ei as u64;
        if eocd_abs >= 20 {
            f.seek(SeekFrom::Start(eocd_abs - 20))?;
            let mut loc = [0u8; 20];
            f.read_exact(&mut loc)?;
            if &loc[..4] == b"PK\x06\x07" {
                let z64_off = rd64(&loc, 8);
                f.seek(SeekFrom::Start(z64_off))?;
                let mut z = [0u8; 56];
                f.read_exact(&mut z)?;
                if &z[..4] == b"PK\x06\x06" {
                    total = rd64(&z, 32);
                    cd_size = rd64(&z, 40);
                    cd_offset = rd64(&z, 48);
                }
            }
        }
    }
    if cd_offset > len || cd_size > len - cd_offset {
        return Err(ArchiveError::Message("zip 中央目录越界".to_string()));
    }
    f.seek(SeekFrom::Start(cd_offset))?;
    let cd_len = cd_size as usize;
    let mut cd = vec![0u8; cd_len];
    f.read_exact(&mut cd)?;
    let mut out = Vec::new();
    let mut pos = 0usize;
    let max_entries = total as usize;
    while pos + 46 <= cd.len() && out.len() < max_entries {
        if &cd[pos..pos + 4] != b"PK\x01\x02" {
            break;
        }
        let flags = rd16(&cd, pos + 8);
        let method = rd16(&cd, pos + 10);
        let mod_time = rd16(&cd, pos + 12);
        let crc32 = rd32(&cd, pos + 16);
        let mut comp = rd32(&cd, pos + 20) as u64;
        let mut uncomp = rd32(&cd, pos + 24) as u64;
        let name_len = rd16(&cd, pos + 28) as usize;
        let extra_len = rd16(&cd, pos + 30) as usize;
        let comment_len = rd16(&cd, pos + 32) as usize;
        let external_attrs = rd32(&cd, pos + 38);
        let mut off = rd32(&cd, pos + 42) as u64;
        let end = pos + 46 + name_len + extra_len + comment_len;
        if end > cd.len() {
            break;
        }
        let raw_name = cd[pos + 46..pos + 46 + name_len].to_vec();
        let extra = cd[pos + 46 + name_len..pos + 46 + name_len + extra_len].to_vec();
        if uncomp == 0xffff_ffff || comp == 0xffff_ffff || off == 0xffff_ffff {
            if let Some((u, c, o)) = extra_zip64(
                &extra,
                uncomp == 0xffff_ffff,
                comp == 0xffff_ffff,
                off == 0xffff_ffff,
            ) {
                if uncomp == 0xffff_ffff {
                    uncomp = u;
                }
                if comp == 0xffff_ffff {
                    comp = c;
                }
                if off == 0xffff_ffff {
                    off = o;
                }
            }
        }
        out.push(CentralEntry {
            raw_name,
            flags,
            method,
            mod_time,
            crc32,
            compressed_size: comp,
            uncompressed_size: uncomp,
            local_header_offset: off,
            external_attrs,
            extra,
        });
        pos = end;
    }
    Ok(out)
}

fn crc_table() -> &'static [u32; 256] {
    static TABLE: OnceLock<[u32; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [0u32; 256];
        for (i, slot) in t.iter_mut().enumerate() {
            let mut c = i as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 {
                    (c >> 1) ^ 0xedb8_8320
                } else {
                    c >> 1
                };
            }
            *slot = c;
        }
        t
    })
}

fn crc_update(crc: u32, byte: u8) -> u32 {
    let t = crc_table();
    t[((crc ^ byte as u32) & 0xff) as usize] ^ (crc >> 8)
}

fn crc32_bytes(data: &[u8]) -> u32 {
    let mut c = 0xffff_ffffu32;
    for &b in data {
        c = crc_update(c, b);
    }
    !c
}

fn resolve_members(entries: Vec<CentralEntry>) -> Vec<ZipMember> {
    let n = entries.len();
    let mut resolved: Vec<Option<String>> = vec![None; n];
    let mut raw_left: Vec<Option<Vec<u8>>> = vec![None; n];
    for (i, e) in entries.iter().enumerate() {
        if e.flags & 0x800 != 0 {
            let s = String::from_utf8_lossy(&e.raw_name).replace('\\', "/");
            resolved[i] = Some(s);
            continue;
        }
        if let Some((crc, name)) = unicode_path_extra(&e.extra) {
            if crc32_bytes(&e.raw_name) == crc {
                resolved[i] = Some(name.replace('\\', "/"));
                continue;
            }
        }
        raw_left[i] = Some(e.raw_name.clone());
    }
    let legacy: Vec<&[u8]> = raw_left.iter().filter_map(|r| r.as_deref()).collect();
    let mut best = LegacyEnc::Gbk;
    let mut best_score: Option<i64> = None;
    if !legacy.is_empty() {
        for enc in [LegacyEnc::Utf8, LegacyEnc::Gbk, LegacyEnc::Cp932] {
            let mut text = String::new();
            let mut ok = true;
            for raw in &legacy {
                match decode_strict(raw, encoding_of(enc)) {
                    Some(s) => text.push_str(&s),
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok {
                continue;
            }
            let mut sc = score_text(&text);
            if enc == LegacyEnc::Utf8 {
                sc += text.chars().count() as i64;
            }
            if best_score.map_or(true, |b| sc > b) {
                best = enc;
                best_score = Some(sc);
            }
        }
    }
    let mut out = Vec::with_capacity(n);
    for (i, e) in entries.into_iter().enumerate() {
        let names = match resolved[i].take() {
            Some(name) => vec![name],
            None => {
                let raw = raw_left[i].take().unwrap_or_default();
                decodings(&raw, best)
            }
        };
        let chosen = names
            .first()
            .cloned()
            .unwrap_or_else(|| String::from_utf8_lossy(&e.raw_name).into_owned());
        let is_dir = chosen.ends_with('/');
        out.push(ZipMember {
            info: ZipInfo {
                name: chosen,
                raw_name: e.raw_name,
                flags: e.flags,
                method: e.method,
                mod_time: e.mod_time,
                crc32: e.crc32,
                compressed_size: e.compressed_size,
                uncompressed_size: e.uncompressed_size,
                local_header_offset: e.local_header_offset,
                external_attrs: e.external_attrs,
                extra: e.extra,
                is_dir,
            },
            names,
        });
    }
    out
}

/// 读取 zip 的中央目录并解析每个条目的候选文件名（对应 Python `zip_members`）。
pub fn zip_members(path: &Path) -> Result<Vec<ZipMember>, ArchiveError> {
    Ok(resolve_members(read_central(path)?))
}

fn is_zip_aes(e: &CentralEntry) -> bool {
    if e.method == 99 {
        return true;
    }
    let mut pos = 0usize;
    while pos + 4 <= e.extra.len() {
        let tp = rd16(&e.extra, pos);
        let ln = rd16(&e.extra, pos + 2) as usize;
        let end = pos + 4 + ln;
        if end > e.extra.len() {
            break;
        }
        if tp == 0x9901 {
            return true;
        }
        pos = end;
    }
    false
}

fn password_byte_candidates(password: &str) -> Vec<Vec<u8>> {
    let mut out: Vec<Vec<u8>> = Vec::new();
    let utf8 = password.as_bytes().to_vec();
    if !out.contains(&utf8) {
        out.push(utf8);
    }
    for enc in [GBK, SHIFT_JIS] {
        let (bytes, _, had_errors) = enc.encode(password);
        if !had_errors {
            let v = bytes.into_owned();
            if !out.contains(&v) {
                out.push(v);
            }
        }
    }
    out
}

struct ZipCrypto {
    k0: u32,
    k1: u32,
    k2: u32,
}

impl ZipCrypto {
    fn new() -> Self {
        ZipCrypto {
            k0: 0x1234_5678,
            k1: 0x2345_6789,
            k2: 0x3456_7890,
        }
    }

    fn update(&mut self, b: u8) {
        self.k0 = crc_update(self.k0, b);
        self.k1 = self
            .k1
            .wrapping_add(self.k0 & 0xff)
            .wrapping_mul(134_775_813)
            .wrapping_add(1);
        self.k2 = crc_update(self.k2, (self.k1 >> 24) as u8);
    }

    fn decrypt(&mut self, c: u8) -> u8 {
        let t = (self.k2 | 2) & 0xffff;
        let p = ((t.wrapping_mul(t ^ 1)) >> 8) as u8;
        let b = c ^ p;
        self.update(b);
        b
    }
}

/// 读取一个 zip 条目的数据（按需解密 / 解压），失败返回适合放进错误信息的文本。
fn read_entry_bytes(
    f: &mut File,
    e: &CentralEntry,
    password: Option<&[u8]>,
) -> Result<Vec<u8>, String> {
    f.seek(SeekFrom::Start(e.local_header_offset))
        .map_err(|er| er.to_string())?;
    let mut lh = [0u8; 30];
    f.read_exact(&mut lh).map_err(|er| er.to_string())?;
    if &lh[..4] != b"PK\x03\x04" {
        return Err("本地文件头不正确".to_string());
    }
    let name_len = rd16(&lh, 26) as u64;
    let extra_len = rd16(&lh, 28) as u64;
    let data_off = e.local_header_offset + 30 + name_len + extra_len;
    f.seek(SeekFrom::Start(data_off))
        .map_err(|er| er.to_string())?;
    let comp_len = usize::try_from(e.compressed_size).map_err(|_| "压缩数据过大".to_string())?;
    let mut comp = vec![0u8; comp_len];
    f.read_exact(&mut comp).map_err(|er| er.to_string())?;
    if e.flags & 0x1 != 0 {
        let Some(pw) = password else {
            return Err("需要密码".to_string());
        };
        let mut zc = ZipCrypto::new();
        for &b in pw {
            zc.update(b);
        }
        if comp.len() < 12 {
            return Err("加密数据不完整".to_string());
        }
        let mut dec = Vec::with_capacity(comp.len());
        for &c in &comp {
            dec.push(zc.decrypt(c));
        }
        let check = if e.flags & 0x08 != 0 {
            (e.mod_time >> 8) as u8
        } else {
            (e.crc32 >> 24) as u8
        };
        if dec[11] != check {
            return Err("密码不正确".to_string());
        }
        comp = dec.split_off(12);
    }
    let data: Vec<u8> = match e.method {
        0 => comp,
        8 => {
            let mut out = Vec::with_capacity(e.uncompressed_size.min(1 << 30) as usize);
            let mut dec = flate2::read::DeflateDecoder::new(&comp[..]);
            dec.read_to_end(&mut out)
                .map_err(|er| format!("解压失败：{er}"))?;
            out
        }
        m => return Err(format!("不支持的 ZIP 压缩方式：{m}")),
    };
    if data.len() as u64 != e.uncompressed_size {
        return Err("解压后大小不符（密码错误或文件损坏）".to_string());
    }
    if crc32_bytes(&data) != e.crc32 {
        return Err("CRC32 校验失败（密码错误或文件损坏）".to_string());
    }
    Ok(data)
}

fn rename_renames(src: &Path, dst: &Path, dest_root: &Path) -> io::Result<()> {
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)?;
    }
    if dst.exists() {
        let _ = fs::remove_file(dst);
        let _ = fs::remove_dir_all(dst);
    }
    fs::rename(src, dst)?;
    // 类似 os.renames：把源文件留下的一串空目录清掉，但不越过 dest。
    let mut cur = src.parent().map(Path::to_path_buf);
    while let Some(d) = cur {
        if d == dest_root || !d.starts_with(dest_root) {
            break;
        }
        if fs::remove_dir(&d).is_ok() {
            cur = d.parent().map(Path::to_path_buf);
        } else {
            break;
        }
    }
    Ok(())
}

fn stem_of_rel(rel: &str) -> &str {
    let base = rel.rsplit('/').next().unwrap_or(rel);
    match base.rfind('.') {
        Some(pos) if pos > 0 => &base[..pos],
        _ => base,
    }
}

fn correct_pmx_texture_names(dest: &Path, entries: &[(String, Vec<String>)]) {
    use std::collections::{HashMap, HashSet};
    let mut wanted: HashSet<String> = HashSet::new();
    let mut pmx_names: HashMap<String, String> = HashMap::new();
    for (rel, _) in entries {
        if !rel.to_lowercase().ends_with(".pmx") {
            continue;
        }
        let p = join_parts(dest, rel);
        let Ok(bytes) = fs::read(&p) else { continue };
        let Ok((name, textures)) = pmxio::read_pmx_textures(&bytes) else {
            continue;
        };
        let base = match rel.rsplit_once('/') {
            Some((dir, _)) => format!("{dir}/"),
            None => String::new(),
        };
        for t in textures {
            let joined = safe_parts(&t).join("/");
            wanted.insert(format!("{base}{joined}").to_lowercase());
        }
        pmx_names.insert(rel.clone(), name.trim().to_string());
    }
    for (rel, cands) in entries {
        if cands.len() < 2 {
            continue;
        }
        let mut fix: Option<&String> = None;
        if !wanted.contains(&rel.to_lowercase()) {
            fix = cands[1..]
                .iter()
                .find(|c| wanted.contains(&c.to_lowercase()));
        }
        if fix.is_none() {
            if let Some(want_name) = pmx_names.get(rel) {
                if stem_of_rel(rel) != want_name {
                    fix = cands[1..].iter().find(|c| stem_of_rel(c) == want_name);
                }
            }
        }
        if let Some(fix) = fix {
            if fix != rel {
                let src = join_parts(dest, rel);
                let dst = join_parts(dest, fix);
                let _ = rename_renames(&src, &dst, dest);
            }
        }
    }
}

fn extract_zip_impl(
    path: &Path,
    dest: &Path,
    password: Option<&str>,
    log: &mut Option<&mut ArchiveLogFn<'_>>,
) -> Result<usize, ArchiveError> {
    fs::create_dir_all(dest)?;
    let raw_entries = read_central(path)?;
    let encrypted = raw_entries.iter().any(|e| e.flags & 0x1 != 0);
    let has_pw = password.map(|p| !p.is_empty()).unwrap_or(false);
    if encrypted && !has_pw {
        return Err(ArchiveError::Password(PasswordError::new(false)));
    }
    if encrypted && raw_entries.iter().any(is_zip_aes) {
        clear_dir_impl(dest)?;
        return extract_external_impl(path, "zip", dest, password, log);
    }
    let members = resolve_members(raw_entries.clone());
    let candidates: Vec<Option<Vec<u8>>> = if encrypted {
        let pw = password.unwrap_or("");
        password_byte_candidates(pw).into_iter().map(Some).collect()
    } else {
        vec![None]
    };
    let mut last_err: Option<String> = None;
    let mut entries: Vec<(String, Vec<String>)> = Vec::new();
    let mut n = 0usize;
    let mut f = File::open(path)?;
    for pw in &candidates {
        entries.clear();
        n = 0;
        let mut failed: Option<String> = None;
        for (m, ce) in members.iter().zip(raw_entries.iter()) {
            if m.info.is_dir {
                continue;
            }
            let cands: Vec<String> = m
                .names
                .iter()
                .map(|x| safe_parts(x).join("/"))
                .filter(|x| !x.is_empty())
                .collect();
            let Some(rel) = cands.first().cloned() else {
                continue;
            };
            let data = match read_entry_bytes(&mut f, ce, pw.as_deref()) {
                Ok(d) => d,
                Err(er) => {
                    failed = Some(er);
                    break;
                }
            };
            let target = join_parts(dest, &rel);
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(&target, &data)?;
            entries.push((rel, cands));
            n += 1;
        }
        match failed {
            None => {
                last_err = None;
                break;
            }
            Some(er) => {
                clear_dir_impl(dest)?;
                if !encrypted {
                    return Err(ArchiveError::Message(format!("解压失败：{er}")));
                }
                last_err = Some(er);
            }
        }
    }
    if last_err.is_some() {
        return Err(ArchiveError::Password(PasswordError::new(true)));
    }
    if entries.iter().all(|(_, c)| c.len() == 1) {
        return Ok(n);
    }
    correct_pmx_texture_names(dest, &entries);
    Ok(n)
}

/// 安全解压 zip：去掉绝对路径与 `..`，返回解出的文件数。
///
/// 没设 UTF-8 标志的文件名按整包选择 GBK / CP932 / UTF-8 主编码，并为每个文件保留
/// 候选解码；解压后会读取包内 PMX，用其中的贴图路径纠正贴图文件的名字。
/// 传统 ZipCrypto 加密在这里原生解密；AES 加密或原生解不了时交给外部解压工具。
pub fn extract_zip(
    path: &Path,
    dest: &Path,
    password: Option<&str>,
    log: Option<&mut ArchiveLogFn<'_>>,
) -> Result<usize, ArchiveError> {
    let mut log = log;
    extract_zip_impl(path, dest, password, &mut log)
}

// ------------------------------------------------------------------ 外部解压 --

fn extract_external_impl(
    path: &Path,
    k: &str,
    dest: &Path,
    password: Option<&str>,
    log: &mut Option<&mut ArchiveLogFn<'_>>,
) -> Result<usize, ArchiveError> {
    fs::create_dir_all(dest)?;
    let t = tools(false);
    let src_short = abs_path(path);
    let dest_short = abs_path(dest);
    let src = crate::longpath::long_path(&src_short);
    let dest_abs = crate::longpath::long_path(&dest_short);
    let pwd = password.unwrap_or("");
    let mut tries: Vec<(&str, Vec<std::ffi::OsString>)> = Vec::new();
    if let Some(z) = &t.sevenzip {
        let mut cmd: Vec<std::ffi::OsString> = vec![z.into()];
        cmd.push("x".into());
        cmd.push("-y".into());
        cmd.push("-bd".into());
        cmd.push(format!("-p{}", if pwd.is_empty() { "nopassword" } else { pwd }).into());
        let mut o = std::ffi::OsString::from("-o");
        o.push(dest_abs.as_os_str());
        cmd.push(o);
        cmd.push("--".into());
        cmd.push(src.clone().into_os_string());
        tries.push(("7-Zip", cmd));
    }
    if let Some(u) = &t.unrar {
        if k == "rar" {
            let mut cmd: Vec<std::ffi::OsString> = vec![u.into()];
            cmd.push("x".into());
            cmd.push("-y".into());
            cmd.push("-o+".into());
            if pwd.is_empty() {
                cmd.push("-p-".into());
            } else {
                let mut p = std::ffi::OsString::from("-p");
                p.push(pwd);
                cmd.push(p);
            }
            cmd.push("-idq".into());
            cmd.push(src.clone().into_os_string());
            let mut d = dest_abs.clone().into_os_string();
            d.push(std::path::MAIN_SEPARATOR.to_string());
            cmd.push(d);
            tries.push(("WinRAR", cmd));
        }
    }
    if let Some(b) = &t.bandizip {
        let mut cmd: Vec<std::ffi::OsString> = vec![b.into()];
        cmd.push("x".into());
        cmd.push("-y".into());
        if !pwd.is_empty() {
            cmd.push(format!("-p:{pwd}").into());
        }
        let mut o = std::ffi::OsString::from("-o:");
        o.push(dest_abs.as_os_str());
        cmd.push(o);
        cmd.push(src.clone().into_os_string());
        tries.push(("Bandizip", cmd));
    }
    if let Some(bt) = &t.bsdtar {
        if pwd.is_empty() && k != "zip" {
            tries.push((
                "tar",
                vec![
                    bt.into(),
                    "-xf".into(),
                    src.clone().into_os_string(),
                    "-C".into(),
                    dest_abs.clone().into_os_string(),
                ],
            ));
        }
    }
    let mut errors: Vec<String> = Vec::new();
    for (name, cmd) in &tries {
        let (ok, msg) = run_tool(cmd, 1800);
        let msg = mask_password(&msg, pwd);
        let n = count_and_check(dest)?;
        if ok && n > 0 {
            emit(log, &format!("用 {name} 解压"), Some("info"));
            return Ok(n);
        }
        errors.push(format!(
            "{name}：{}",
            if msg.is_empty() {
                "没有解出文件"
            } else {
                &msg
            }
        ));
        clear_dir_impl(dest)?;
    }
    let stripped: Vec<String> = errors
        .iter()
        .map(|e| {
            strip_paths(
                e,
                &[
                    src.as_path(),
                    src_short.as_path(),
                    dest_abs.as_path(),
                    dest_short.as_path(),
                ],
            )
        })
        .collect();
    if stripped.iter().any(|e| has_password_phrase(e)) {
        return Err(ArchiveError::Password(PasswordError::new(!pwd.is_empty())));
    }
    if !pwd.is_empty() && tries.is_empty() {
        return Err(ArchiveError::Message(format!(
            "解压带密码的 {k} 需要安装 7-Zip（https://www.7-zip.org/）后重试，\
             或者先手动解压再把文件夹拖进来"
        )));
    }
    if !errors.is_empty() {
        let joined = errors.join("\n  ");
        return Err(ArchiveError::Message(format!(
            "解压失败。常见原因：有密码、分卷不全、文件损坏；只用 Windows 自带的 tar 时，\
             文件名里有系统编码（简体中文系统是 GBK）以外的字符、或者是 Windows 10 上 LZMA 压缩的 7z \
             都解不了——装 7-Zip（https://www.7-zip.org/）可以解决：\n  {joined}"
        )));
    }
    Err(ArchiveError::Message(format!(
        "没有找到能解 {k} 的工具，请安装 7-Zip（https://www.7-zip.org/）后重试，\
         或者先手动解压再把文件夹拖进来"
    )))
}

/// 把 7z / rar / tar（以及 `allow_zip = true` 时的加密 zip）解到 `dest`，返回解出的文件数。
///
/// `kind` 为 `"tar"` 时：未压缩与 gzip 变体由原生 tar 读取器安全解包，bzip2 / xz
/// 变体交给外部 bsdtar。其余格式按顺序尝试 7-Zip、WinRAR、Bandizip、bsdtar。
pub fn extract(
    path: &Path,
    dest: &Path,
    log: Option<&mut ArchiveLogFn<'_>>,
    password: Option<&str>,
    allow_zip: bool,
) -> Result<usize, ArchiveError> {
    let mut log = log;
    let ext_zip = path
        .extension()
        .map(|e| e.to_string_lossy().eq_ignore_ascii_case("zip"))
        .unwrap_or(false);
    let k = match kind(path) {
        Some(k) => Some(k),
        None if allow_zip && ext_zip => Some("zip"),
        None => None,
    };
    let Some(k) = k else {
        let base = path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        return Err(ArchiveError::Message(format!("不是支持的压缩包：{base}")));
    };
    fs::create_dir_all(dest)?;
    if k == "tar" {
        return extract_tar_native(path, dest);
    }
    extract_external_impl(path, k, dest, password, &mut log)
}

/// 扫描压缩包：解到 `dest`（包里套包时只再解一层），返回解出的文件数。
/// 这是 [`extract_zip`] 的别名之外，给需要 zip 的调用方一个统一入口。
pub fn extract_any(
    path: &Path,
    kind: Option<&str>,
    dest: &Path,
    log: Option<&mut ArchiveLogFn<'_>>,
    password: Option<&str>,
) -> Result<usize, ArchiveError> {
    match kind {
        Some("zip") => extract_zip(path, dest, password, log),
        _ => extract(path, dest, log, password, false),
    }
}
