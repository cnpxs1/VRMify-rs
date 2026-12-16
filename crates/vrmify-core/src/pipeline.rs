//! 转换流程（与界面无关）：识别输入格式 → 必要时先转 PMX → 再转 VRM。
//!
//! 对应 Python `convert/pipeline.py`。压缩包先解压到临时目录再转换里面的模型：
//! 有 PMX 就只转 PMX，没有再转其它能识别的格式；包里只有另一个压缩包时再解一层。
//! 输出放在压缩包旁边或指定目录，临时目录用完自动删除。
//!
//! 选项是形状与界面一致的 JSON 值，缺的键由 [`merged`] 用 [`defaults`] 补齐：
//! `{"target","jobs","output":{...},"vrm":{...},"meta":{...},"fbx":{...},
//! "uemodel":{...},"psk":{...},"xps":{...},"rules":{...}}`。
//! 各转换器的选项会被映射到 [`pmx2vrm::ConvertOptions`]、`fbx2pmx::BuildOptions`、
//! `uemodel2pmx::BuildOptions`、`psk2pmx::BuildOptions`、`xps2pmx::BuildOptions`。

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime as StdSystemTime, UNIX_EPOCH};

use regex::Regex;
use serde_json::{json, Value};
use vrmify_formats::archive::{self, ArchiveError};
use vrmify_formats::imgio::{AlphaStats, PngAlpha};
use vrmify_formats::model::Model;
use vrmify_formats::pmxio;
use vrmify_formats::unitypackage_unpack;
use vrmify_rules::RuleSet;

use crate::fbx2pmx;
use crate::humanoid;
use crate::logging::Logger;
use crate::mesh;
use crate::parallel::{self, TaskFailure};
use crate::pmx2vrm::{self, ConvertInputs, ConvertOptions};
use crate::psk2pmx;
use crate::uemodel2pmx;
use crate::vrm_edit;
use crate::xps2pmx;

// 把 archive 里的 zip 接口也挂在本模块下，方便原来调用 `pipeline.zip_members` /
// `pipeline.extract_zip` 的地方直接迁移。
pub use vrmify_formats::archive::{extract_zip, zip_members};

/// 已解压容器里的一个候选模型（对应 Python 的 member 字典）。
#[derive(Clone, Debug)]
pub struct ExtractedMember {
    /// 相对于容器解压根目录的路径（统一用 `/`）。
    pub rel: String,
    /// 磁盘上的绝对 / 实际路径。
    pub path: PathBuf,
    /// 输出时使用的唯一名字（不含扩展名）。
    pub name: String,
    /// `classify` 的结果：`pmx` / `fbx` / `uemodel` / `psk` / `xps` 等。
    pub kind: String,
    /// 文件大小（字节）。
    pub size: u64,
}

/// 预览阶段已经解压好的容器缓存（`dir` 是解压根目录，`members` 是候选模型）。
#[derive(Clone, Debug, Default)]
pub struct Extracted {
    /// 解压根目录。
    pub dir: PathBuf,
    /// 候选模型列表。
    pub members: Vec<ExtractedMember>,
}

/// 管线错误：保留各转换器与压缩包的原始错误类型，并统一 `Display` 文本。
#[derive(Debug, thiserror::Error)]
pub enum PipelineError {
    /// 管线自身或组合多个任务时的摘要错误。
    #[error("{0}")]
    Message(String),
    /// 文件系统读写失败。
    #[error("文件读写失败：{0}")]
    Io(#[from] io::Error),
    /// 压缩包解压失败（含密码错误）。
    #[error(transparent)]
    Archive(#[from] ArchiveError),
    /// PMX 读写失败。
    #[error(transparent)]
    Pmx(#[from] pmxio::PmxError),
    /// FBX 转换失败。
    #[error(transparent)]
    Fbx(#[from] fbx2pmx::Fbx2PmxError),
    /// uemodel 转换失败。
    #[error(transparent)]
    Uemodel(#[from] uemodel2pmx::Uemodel2PmxError),
    /// PSK 转换失败。
    #[error(transparent)]
    Psk(#[from] psk2pmx::Psk2PmxError),
    /// XPS 转换失败。
    #[error(transparent)]
    Xps(#[from] xps2pmx::Xps2PmxError),
    /// PMX → VRM 转换失败。
    #[error(transparent)]
    Pmx2Vrm(#[from] pmx2vrm::ConvertError),
    /// VRM 调整应用失败。
    #[error(transparent)]
    Edit(#[from] vrm_edit::EditError),
    /// unitypackage 解包失败。
    #[error(transparent)]
    Unity(#[from] unitypackage_unpack::UnityPackageError),
}

impl PipelineError {
    /// 是否为压缩包密码错误；是则返回 `Some(wrong)`。
    pub fn password_wrong(&self) -> Option<bool> {
        match self {
            PipelineError::Archive(ArchiveError::Password(p)) => Some(p.wrong),
            _ => None,
        }
    }

    /// 是否是密码相关错误（尚未提供密码或密码不正确）。
    pub fn is_password(&self) -> bool {
        self.password_wrong().is_some()
    }
}

/// 压缩包类型。
pub const ARCHIVES: &[&str] = &["zip", "7z", "rar", "tar"];
/// 容器类型（压缩包或 unitypackage）。
pub const CONTAINERS: &[&str] = &["zip", "7z", "rar", "tar", "unitypackage"];
/// 能作为转换入口的类型。
pub const CONVERTIBLE: &[&str] = &[
    "pmx",
    "fbx",
    "unitypackage",
    "uemodel",
    "psk",
    "xps",
    "zip",
    "7z",
    "rar",
    "tar",
];
/// 小于 1 MB 的模型不为它单独开并行。
pub const SMALL_MODEL: u64 = 1 << 20;
/// 看不到里面的包按这么多内存估计（GB）。
pub const UNKNOWN_GB: f64 = 1.0;
/// 下载站游戏名到简称的映射。
pub const GAMES: &[(&str, &str)] = &[("崩坏：星穹铁道", "星穹铁道")];

/// 默认选项（与 Python `pipeline.DEFAULTS` 形状完全一致）。
pub fn defaults() -> Value {
    json!({
        "target": "vrm",
        "jobs": 0,
        "output": {"mode": "beside", "folder": "", "subfolder": true},
        "vrm": {
            "spec": "1.0", "avatar_only": true, "spring": true, "spring_skirt": true,
            "spring_stiffness": 1.0, "auto_spring": true, "gaze": true,
            "combo_expr": true, "extra_expr": true, "morphs": true, "outline": false,
            "keep_pose": false, "double_sided": false, "collapse_bones": true,
            "auto_thumb": true, "tex_max": 0, "tex_jpeg": false
        },
        "meta": {
            "author": "", "version": "", "contact": "", "copyright": "",
            "license_url": "", "avatar_permission": "everyone",
            "commercial_usage": "personalNonProfit", "credit_notation": "required",
            "allow_redistribution": false, "modification": "prohibited"
        },
        "fbx": {
            "alpha": "auto", "auto_facing": true, "face_180": false, "morphs": true,
            "center": true, "flip_z": true
        },
        "uemodel": {"alpha": true, "align_ref": ""},
        "psk": {"jp_bones": true, "ik": true, "morphs": true, "alpha": true},
        "xps": {
            "jp_bones": true, "ik": true, "hide_unused": true,
            "double_sided": true, "edge": false
        },
        "rules": {"disabled": []}
    })
}

/// [`defaults`] 的别名。
pub fn default_opts() -> Value {
    defaults()
}

/// Python 真值判断（JSON 版本）：`null`、`false`、`0`、空串、空数组、空对象为假。
fn py_truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map(|f| f != 0.0).unwrap_or(false),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

fn get_bool(v: &Value, key: &str, default: bool) -> bool {
    v.get(key).map(py_truthy).unwrap_or(default)
}

fn get_f64(v: &Value, key: &str, default: f64) -> f64 {
    match v.get(key) {
        Some(Value::Number(n)) => n.as_f64().unwrap_or(default),
        Some(Value::Bool(b)) => {
            if *b {
                1.0
            } else {
                0.0
            }
        }
        Some(Value::String(s)) => s.trim().parse::<f64>().unwrap_or(default),
        _ => default,
    }
}

fn get_i64(v: &Value, key: &str, default: i64) -> i64 {
    match v.get(key) {
        Some(Value::Number(n)) => n
            .as_i64()
            .or_else(|| n.as_u64().map(|x| x as i64))
            .or_else(|| n.as_f64().map(|x| x as i64))
            .unwrap_or(default),
        Some(Value::Bool(b)) => {
            if *b {
                1
            } else {
                0
            }
        }
        Some(Value::String(s)) => s.trim().parse::<i64>().unwrap_or(default),
        _ => default,
    }
}

fn value_to_string(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => "None".to_string(),
        Value::Bool(b) => {
            if *b {
                "True".to_string()
            } else {
                "False".to_string()
            }
        }
        other => other.to_string(),
    }
}

fn file_name_lossy(path: &Path) -> String {
    path.file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// Python `os.path.splitext(os.path.basename(path))[0]` 的近似（保留多点名字的前半部分）。
pub fn file_stem(path: &Path) -> String {
    let name = file_name_lossy(path);
    match name.rfind('.') {
        Some(pos) if pos > 0 => name[..pos].to_string(),
        _ => name,
    }
}

/// 识别路径（扩展名或压缩包特征）的输入类型；不支持返回 `None`。
pub fn classify(path: &Path) -> Option<&'static str> {
    let ext = path
        .extension()
        .map(|e| e.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "pmx" => Some("pmx"),
        "vrm" => Some("vrm"),
        "fbx" => Some("fbx"),
        "unitypackage" => Some("unitypackage"),
        "uemodel" => Some("uemodel"),
        "psk" | "pskx" => Some("psk"),
        "xps" => Some("xps"),
        "zip" => Some("zip"),
        _ => archive::kind(path),
    }
}

/// 用户选项和 [`defaults`] 合并（两层），不改动传入的 JSON。
pub fn merged(opts: Option<&Value>) -> Value {
    let mut out = defaults();
    let Some(src) = opts.and_then(Value::as_object) else {
        return out;
    };
    for (k, v) in src {
        let merge = v.is_object() && out.get(k).map(Value::is_object).unwrap_or(false);
        if merge {
            if let (Some(dst), Some(sv)) =
                (out.get_mut(k).and_then(Value::as_object_mut), v.as_object())
            {
                for (kk, vv) in sv {
                    dst.insert(kk.clone(), vv.clone());
                }
            }
        } else if let Some(obj) = out.as_object_mut() {
            obj.insert(k.clone(), v.clone());
        }
    }
    out
}

/// 某个输入格式的选项，`morphs` 与 VRM 的「表情」开关联动（只转 PMX 时用格式自己的开关）。
pub fn fmt_opts(opts: &Value, kind: &str) -> Value {
    let mut o = opts.get(kind).cloned().unwrap_or_else(|| json!({}));
    let target = opts.get("target").and_then(Value::as_str).unwrap_or("vrm");
    if target != "pmx" {
        if let Some(m) = o.get("morphs").is_some().then(|| {
            opts.get("vrm")
                .and_then(|v| v.get("morphs"))
                .cloned()
                .unwrap_or(Value::Bool(true))
        }) {
            if let Some(obj) = o.as_object_mut() {
                obj.insert("morphs".to_string(), m);
            }
        }
    }
    o
}

fn target_is_pmx(opts: &Value) -> bool {
    opts.get("target").and_then(Value::as_str) == Some("pmx")
}

/// 文件夹里（递归）所有能转换或预览的文件；跳过点开头的目录。
pub fn find_inputs(folder: &Path) -> Vec<PathBuf> {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(rd) = fs::read_dir(dir) else { return };
        let mut dirs: Vec<PathBuf> = Vec::new();
        let mut files: Vec<PathBuf> = Vec::new();
        for ent in rd.flatten() {
            let Ok(ft) = ent.file_type() else { continue };
            let p = ent.path();
            if ft.is_dir() {
                let hidden = ent.file_name().to_string_lossy().starts_with('.');
                if !hidden {
                    dirs.push(p);
                }
            } else if ft.is_file() || ft.is_symlink() {
                if classify(&p).is_some() {
                    files.push(p);
                }
            }
        }
        files.sort_by(|a, b| file_name_lossy(a).cmp(&file_name_lossy(b)));
        dirs.sort();
        out.extend(files);
        for d in dirs {
            walk(&d, out);
        }
    }
    let mut out = Vec::new();
    walk(folder, &mut out);
    out
}

/// 递归找出所有以 `ext`（小写，比如 `.fbx`）结尾的文件。
pub fn find_files(root: &Path, ext: &str) -> Vec<PathBuf> {
    fn walk(dir: &Path, ext: &str, out: &mut Vec<PathBuf>) {
        let Ok(rd) = fs::read_dir(dir) else { return };
        for ent in rd.flatten() {
            let Ok(ft) = ent.file_type() else { continue };
            let p = ent.path();
            if ft.is_dir() {
                walk(&p, ext, out);
            } else if ft.is_file() || ft.is_symlink() {
                if p.to_string_lossy().to_lowercase().ends_with(ext) {
                    out.push(p);
                }
            }
        }
    }
    let mut out = Vec::new();
    walk(root, ext, &mut out);
    out
}

/// 下载站命名 `「<名字>_by_<游戏>_<哈希>」` → `「<游戏>—<名字>」`，其它名字原样返回。
pub fn nice_name(stem: &str) -> String {
    let Some((name, rest)) = stem.split_once("_by_") else {
        return stem.to_string();
    };
    let game_raw = match rest.rsplit_once('_') {
        Some((g, _)) => g,
        None => rest,
    };
    let game = GAMES
        .iter()
        .find(|(k, _)| *k == game_raw)
        .map(|(_, v)| *v)
        .unwrap_or(game_raw);
    let mut name = name.trim_matches(|c| c == '【' || c == '】').to_string();
    let open_re = Regex::new(r"[（(][^（(]*$").expect("内置正则有效");
    if let Some(m) = open_re.find(&name) {
        let tail = m.as_str();
        if tail.contains('修')
            || tail.contains('绑')
            || tail.contains("更新")
            || tail.contains('版')
        {
            name.truncate(m.start());
        }
    }
    let version_re = Regex::new(r"\d+(\.\d+)*$").expect("内置正则有效");
    name = version_re.replace(&name, "").to_string();
    for pre in [format!("{game}—"), format!("{game}_")] {
        if name.starts_with(&pre) {
            name = name[pre.len()..].to_string();
        }
    }
    let name = name.trim_matches(|c| c == '_' || c == '—' || c == ' ');
    format!("{game}—{name}")
}

fn today_compact() -> String {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct WinSystemTime {
            year: u16,
            month: u16,
            day_of_week: u16,
            day: u16,
            hour: u16,
            minute: u16,
            second: u16,
            milliseconds: u16,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetLocalTime(out: *mut WinSystemTime);
        }
        // SAFETY：按 Windows API 布局声明结构体，由系统填充本地时间。
        unsafe {
            let mut st: WinSystemTime = std::mem::zeroed();
            GetLocalTime(&mut st);
            format!("{:04}{:02}{:02}", st.year, st.month, st.day)
        }
    }
    #[cfg(not(windows))]
    {
        if let Ok(out) = std::process::Command::new("date")
            .args(["+%Y%m%d"])
            .output()
        {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !s.is_empty() {
                    return s;
                }
            }
        }
        // 兜底：按 UTC 算日期（Howard Hinnant 的 civil_from_days 算法）。
        let secs = StdSystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        let z = secs.div_euclid(86400) + 719468;
        let era = if z >= 0 { z } else { z - 146096 } / 146097;
        let doe = z - era * 146097;
        let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
        let y = yoe + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let d = doy - (153 * mp + 2) / 5 + 1;
        let m = mp + if mp < 10 { 3 } else { -9 };
        let y = y + if m <= 2 { 1 } else { 0 };
        format!("{y:04}{m:02}{d:02}")
    }
}

/// 按 `output` 选项决定源文件的输出目录（会创建目录）。
pub fn output_dir(path: &Path, opts: &Value) -> Result<PathBuf, PipelineError> {
    let o = opts
        .get("output")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let mode = o.get("mode").and_then(Value::as_str).unwrap_or("beside");
    let folder = o
        .get("folder")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let app_folder = o
        .get("app_folder")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty());
    let mut base = if mode == "folder" {
        match folder {
            Some(f) => PathBuf::from(f),
            None => fallback_dir(path),
        }
    } else if mode == "app" {
        match app_folder {
            Some(f) => PathBuf::from(f),
            None => fallback_dir(path),
        }
    } else {
        fallback_dir(path)
    };
    let subfolder = o.get("subfolder").map(py_truthy).unwrap_or(true);
    if subfolder {
        let stem = nice_name(&file_stem(path));
        let day = today_compact();
        for n in 1..10000 {
            let d = base.join(format!("{stem}_{day}_{n:03}"));
            if !d.exists() {
                base = d;
                break;
            }
        }
    }
    fs::create_dir_all(&base)?;
    Ok(base)
}

fn fallback_dir(path: &Path) -> PathBuf {
    let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    abs.parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."))
}

// ------------------------------------------------------------------ 临时目录 --

struct TempDir {
    path: PathBuf,
    removed: bool,
}

impl TempDir {
    fn new(prefix: &str) -> io::Result<Self> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let nanos = StdSystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        for _ in 0..100 {
            let c = COUNTER.fetch_add(1, Ordering::Relaxed);
            let p = std::env::temp_dir().join(format!(
                "{prefix}{}_{}_{}",
                std::process::id(),
                nanos,
                c
            ));
            match fs::create_dir(&p) {
                Ok(()) => {
                    return Ok(TempDir {
                        path: p,
                        removed: false,
                    })
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
        Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "无法创建临时目录",
        ))
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn remove_now(mut self) {
        let _ = fs::remove_dir_all(&self.path);
        self.removed = true;
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if !self.removed {
            let _ = fs::remove_dir_all(&self.path);
            self.removed = true;
        }
    }
}

fn count_files(dir: &Path) -> usize {
    fn walk(dir: &Path, n: &mut usize) {
        let Ok(rd) = fs::read_dir(dir) else { return };
        for ent in rd.flatten() {
            let Ok(ft) = ent.file_type() else { continue };
            if ft.is_dir() {
                walk(&ent.path(), n);
            } else if ft.is_file() {
                *n += 1;
            }
        }
    }
    let mut n = 0usize;
    walk(dir, &mut n);
    n
}

fn rel_display(p: &Path, base: &Path) -> String {
    p.strip_prefix(base)
        .map(|r| r.to_string_lossy().replace('\\', "/"))
        .unwrap_or_else(|_| p.to_string_lossy().replace('\\', "/"))
}

// ------------------------------------------------------------------ 压缩包与容器 --

fn usable_extracted(extracted: Option<&Extracted>) -> bool {
    let Some(ex) = extracted else { return false };
    if ex.members.is_empty() || !ex.dir.is_dir() {
        return false;
    }
    ex.members.iter().all(|m| m.path.is_file())
}

fn unpack_unitypackage(
    path: &Path,
    dest: &Path,
    log: &mut Logger<'_>,
) -> Result<usize, PipelineError> {
    let mut sink = |msg: &str| log.log(msg, None);
    unitypackage_unpack::unpack(path, dest, false, false, Some(&mut sink))?;
    Ok(count_files(dest))
}

fn fbxs_in(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = find_files(dir, ".fbx")
        .into_iter()
        .filter(|p| fs::metadata(p).map(|m| m.len() > 1024).unwrap_or(false))
        .collect();
    v.sort_by(|a, b| {
        let sa = fs::metadata(a).map(|m| m.len()).unwrap_or(0);
        let sb = fs::metadata(b).map(|m| m.len()).unwrap_or(0);
        sb.cmp(&sa)
    });
    v
}

/// 解包 unitypackage，统计文件与 FBX 数并记日志，返回按体积从大到小排序的 FBX 路径。
fn unpack_fbxs_info(
    path: &Path,
    dest: &Path,
    log: &mut Logger<'_>,
) -> Result<Vec<PathBuf>, PipelineError> {
    let n = unpack_unitypackage(path, dest, log)?;
    let fbxs = fbxs_in(dest);
    log.log(
        format!(
            "解包 {}：{} 个文件，{} 个 FBX",
            file_name_lossy(path),
            n,
            fbxs.len()
        ),
        Some("info"),
    );
    Ok(fbxs)
}

fn unpack_fbxs(
    path: &Path,
    log: &mut Logger<'_>,
) -> Result<(Vec<PathBuf>, TempDir), PipelineError> {
    let tmp = TempDir::new("vrmify_unitypackage_")?;
    let fbxs = unpack_fbxs_info(path, tmp.path(), log)?;
    if fbxs.is_empty() {
        tmp.remove_now();
        return Err(PipelineError::Message("包中没有 FBX 文件".to_string()));
    }
    Ok((fbxs, tmp))
}

/// 每个模型的输出名（文件名去掉扩展名）；不同文件夹下的同名模型加 `_2`、`_3`。
fn unique_names(paths: &[PathBuf]) -> Vec<String> {
    let mut names = Vec::with_capacity(paths.len());
    let mut used: HashSet<String> = HashSet::new();
    for p in paths {
        let base = file_stem(p);
        let mut name = base.clone();
        let mut k = 2usize;
        while used.contains(&name.to_lowercase()) {
            name = format!("{base}_{k}");
            k += 1;
        }
        used.insert(name.to_lowercase());
        names.push(name);
    }
    names
}

/// 解压任意支持的压缩包（zip 走原生路径，其余交给 [`archive`]），返回文件数。
pub fn extract_archive(
    path: &Path,
    kind: &str,
    dest: &Path,
    log: &mut Logger<'_>,
    password: Option<&str>,
) -> Result<usize, PipelineError> {
    let mut sink = |msg: &str, tag: Option<&str>| log.log(msg, tag);
    if kind == "zip" {
        Ok(archive::extract_zip(path, dest, password, Some(&mut sink))?)
    } else {
        Ok(archive::extract(
            path,
            dest,
            Some(&mut sink),
            password,
            false,
        )?)
    }
}

fn model_kind(kind: Option<&str>) -> bool {
    match kind {
        Some(k) => CONVERTIBLE.contains(&k) && !ARCHIVES.contains(&k),
        None => false,
    }
}

fn archive_members(todo: &[PathBuf], dest: &Path) -> Result<Vec<ExtractedMember>, PipelineError> {
    let names = unique_names(todo);
    let mut members = Vec::with_capacity(todo.len());
    for (i, p) in todo.iter().enumerate() {
        let kind = classify(p)
            .ok_or_else(|| PipelineError::Message(format!("不支持的输入：{}", p.display())))?
            .to_string();
        let size = fs::metadata(p)?.len();
        members.push(ExtractedMember {
            rel: rel_display(p, dest),
            path: p.clone(),
            name: names[i].clone(),
            kind,
            size,
        });
    }
    Ok(members)
}

/// 解压压缩包到 `dest`（包里套包再解一层），返回 `(文件数, 候选模型列表)`。
/// 有 PMX 时只列 PMX，与实际转换清单一致。
pub fn scan_archive(
    path: &Path,
    kind: &str,
    dest: &Path,
    log: &mut Logger<'_>,
    password: Option<&str>,
) -> Result<(usize, Vec<ExtractedMember>), PipelineError> {
    let mut n = extract_archive(path, kind, dest, log, password)?;
    let found = find_inputs(dest);
    let mut inner: Vec<PathBuf> = found
        .iter()
        .filter(|p| model_kind(classify(p)))
        .cloned()
        .collect();
    if inner.is_empty() {
        let inner_archives: Vec<PathBuf> = found
            .iter()
            .filter(|p| classify(p).map(|k| ARCHIVES.contains(&k)).unwrap_or(false))
            .cloned()
            .collect();
        for (i, p) in inner_archives.iter().enumerate() {
            let sub = dest.join(format!("__inner{i}"));
            let k = classify(p).unwrap_or("zip");
            log.log(
                format!("解压内层压缩包 {}", rel_display(p, dest)),
                Some("info"),
            );
            n += extract_archive(p, k, &sub, log, password)?;
            inner.extend(
                find_inputs(&sub)
                    .into_iter()
                    .filter(|q| model_kind(classify(q))),
            );
        }
    }
    let pmx: Vec<PathBuf> = inner
        .iter()
        .filter(|p| classify(p) == Some("pmx"))
        .cloned()
        .collect();
    let todo = if pmx.is_empty() { inner } else { pmx };
    let members = archive_members(&todo, dest)?;
    Ok((n, members))
}

/// 解压压缩包或 unitypackage 到 `dest`，返回 `(文件数, 候选模型列表)`；
/// 没有可转换模型时抛 `RuntimeError` 对应的错误。
pub fn scan_container(
    path: &Path,
    kind: &str,
    dest: &Path,
    log: &mut Logger<'_>,
    password: Option<&str>,
) -> Result<(usize, Vec<ExtractedMember>), PipelineError> {
    if ARCHIVES.contains(&kind) {
        let (n, members) = scan_archive(path, kind, dest, log, password)?;
        let rels: Vec<String> = members.iter().map(|m| rel_display(&m.path, dest)).collect();
        log.log(
            format!(
                "解压出 {} 个文件，其中模型 {} 个：{}",
                n,
                members.len(),
                rels.join("、")
            ),
            Some("info"),
        );
        if members.is_empty() {
            return Err(PipelineError::Message(
                "压缩包中没有可转换的模型（PMX / FBX / uemodel / psk / xps）".to_string(),
            ));
        }
        return Ok((n, members));
    }
    if kind == "unitypackage" {
        let n = unpack_unitypackage(path, dest, log)?;
        let fbxs = fbxs_in(dest);
        log.log(
            format!(
                "解包 {}：{} 个文件，{} 个 FBX",
                file_name_lossy(path),
                n,
                fbxs.len()
            ),
            Some("info"),
        );
        if fbxs.is_empty() {
            return Err(PipelineError::Message("包中没有 FBX 文件".to_string()));
        }
        let names = unique_names(&fbxs);
        let mut members = Vec::with_capacity(fbxs.len());
        for (i, p) in fbxs.iter().enumerate() {
            let size = fs::metadata(p).map(|m| m.len()).unwrap_or(0);
            members.push(ExtractedMember {
                rel: rel_display(p, dest),
                path: p.clone(),
                name: names[i].clone(),
                kind: "fbx".to_string(),
                size,
            });
        }
        return Ok((n, members));
    }
    Err(PipelineError::Message(format!("不支持的输入：{kind}")))
}

// ------------------------------------------------------------------ 内存估算 --

fn model_gb(size: u64) -> f64 {
    let gb = 1024.0 * 1024.0 * 1024.0;
    (0.10 + size as f64 * 18.0 / gb).min(parallel::GB_PER_JOB)
}

/// 转换这个文件时的进程内存峰值估计（GB），给 [`parallel::jobs_for`] 决定同时转几个。
pub fn memory_estimate(path: &Path) -> f64 {
    let Some(kind) = classify(path) else {
        return UNKNOWN_GB;
    };
    if kind == "zip" {
        let Ok(members) = archive::zip_members(path) else {
            return UNKNOWN_GB;
        };
        let inner: Vec<Option<&'static str>> = members
            .iter()
            .map(|m| classify(Path::new(&m.info.name)))
            .collect();
        if inner.iter().any(|k| {
            k.map(|x| ARCHIVES.contains(&x) || x == "unitypackage")
                .unwrap_or(false)
        }) {
            return UNKNOWN_GB;
        }
        let mut sizes: Vec<u64> = Vec::new();
        for (i, k) in inner.iter().enumerate() {
            if k.map(|x| CONVERTIBLE.contains(&x)).unwrap_or(false) {
                sizes.push(members[i].info.uncompressed_size);
            }
        }
        return match sizes.into_iter().max() {
            Some(s) => model_gb(s),
            None => UNKNOWN_GB,
        };
    }
    if ARCHIVES.contains(&kind) || kind == "unitypackage" {
        return UNKNOWN_GB;
    }
    match fs::metadata(path) {
        Ok(m) => model_gb(m.len()),
        Err(_) => UNKNOWN_GB,
    }
}

// ------------------------------------------------------------------ 人物判断 --

fn subtree(parents: &[i32], root: usize) -> HashSet<usize> {
    let mut out: HashSet<usize> = HashSet::new();
    out.insert(root);
    let mut grew = true;
    while grew {
        grew = false;
        for (i, &p) in parents.iter().enumerate() {
            if p >= 0 && out.contains(&(p as usize)) && !out.contains(&i) {
                out.insert(i);
                grew = true;
            }
        }
    }
    out
}

/// 看起来不是人物时返回原因，否则 `None`（「只转换人物」用）。
///
/// * 道具：骨架里认不出头或腰；
/// * 只有衣服 / 配件：头部（含头发、眼睛）没挂任何顶点，或两只手都没挂顶点。
pub fn not_an_avatar(
    model: &Model,
    weights: Option<&crate::skeleton::VertexWeights>,
    rules: Option<&Value>,
    path: Option<&Path>,
) -> Option<String> {
    let rs_opt: Option<RuleSet> = if rules.map(py_truthy).unwrap_or(false) {
        let path_str = path.map(|p| p.to_string_lossy().into_owned());
        Some(vrmify_rules::resolve(
            rules,
            Some(model),
            path_str.as_deref(),
            None,
        ))
    } else {
        None
    };
    let alias: BTreeMap<usize, usize> = BTreeMap::new();
    let human = humanoid::map_humanoid(&model.bones, true, &alias, rs_opt.as_ref());
    let parents: Vec<i32> = model.bones.iter().map(|b| b.parent).collect();
    if !human.contains_key("head") || !human.contains_key("hips") {
        return Some("未识别到人形骨架，可能是道具".to_string());
    }
    let computed;
    let weights_ref: &crate::skeleton::VertexWeights = match weights {
        Some(w) => w,
        None => {
            computed = mesh::vertex_weights(&model.vertices, model.bones.len(), &alias, None);
            &computed
        }
    };
    let mut used: HashSet<usize> = HashSet::new();
    for wl in weights_ref {
        for &(b, w) in wl {
            if w > 0.3 {
                used.insert(b);
            }
        }
    }
    let head_set = subtree(&parents, human["head"]);
    if used.is_disjoint(&head_set) {
        return Some("头部没有网格，可能只有服装或配件".to_string());
    }
    let hands: Vec<usize> = ["leftHand", "rightHand"]
        .iter()
        .filter_map(|h| human.get(*h).copied())
        .collect();
    if hands.len() == 2 {
        let mut union = subtree(&parents, hands[0]);
        union.extend(subtree(&parents, hands[1]));
        if used.is_disjoint(&union) {
            return Some("手部没有网格，可能只有服装或配件".to_string());
        }
    }
    None
}

// ------------------------------------------------------------------ 各格式选项映射 --

fn fbx_build_options(o: &Value, name: &str) -> fbx2pmx::BuildOptions {
    let mut b = fbx2pmx::BuildOptions::default();
    b.scale_mode = fbx2pmx::ScaleMode::Mmd;
    b.flip_z = get_bool(o, "flip_z", b.flip_z);
    b.name = Some(name.to_string());
    b.center = get_bool(o, "center", b.center);
    b.morphs = get_bool(o, "morphs", b.morphs);
    b.alpha_mode = o
        .get("alpha")
        .and_then(Value::as_str)
        .and_then(fbx2pmx::AlphaMode::parse);
    b.auto_facing = get_bool(o, "auto_facing", b.auto_facing);
    b.face_180 = get_bool(o, "face_180", b.face_180);
    b.threads = parallel::threads();
    b.verbose = true;
    b
}

fn uemodel_build_options(opts: &Value, name: &str, for_vrm: bool) -> uemodel2pmx::BuildOptions {
    let o = opts.get("uemodel").cloned().unwrap_or_else(|| json!({}));
    let mut b = uemodel2pmx::BuildOptions::default();
    b.scale_mode = uemodel2pmx::ScaleMode::Fixed;
    b.name = Some(name.to_string());
    b.remove_alpha = get_bool(&o, "alpha", true);
    b.align_to = o
        .get("align_ref")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    b.force_double_sided = get_bool(
        opts.get("vrm").unwrap_or(&Value::Null),
        "double_sided",
        false,
    );
    let _ = for_vrm;
    b
}

fn psk_build_options(opts: &Value, name: &str, for_vrm: bool) -> psk2pmx::BuildOptions {
    let o = fmt_opts(opts, "psk");
    let mut b = psk2pmx::BuildOptions::default();
    b.scale_mode = psk2pmx::ScaleMode::Mmd;
    b.name = Some(name.to_string());
    b.jp_bones = get_bool(&o, "jp_bones", b.jp_bones);
    b.make_ik = if for_vrm {
        false
    } else {
        get_bool(&o, "ik", b.make_ik)
    };
    b.export_morphs = get_bool(&o, "morphs", b.export_morphs);
    b.remove_alpha = get_bool(&o, "alpha", b.remove_alpha);
    b.force_double_sided = get_bool(
        opts.get("vrm").unwrap_or(&Value::Null),
        "double_sided",
        false,
    );
    b
}

fn xps_build_options(opts: &Value, name: &str, for_vrm: bool) -> xps2pmx::BuildOptions {
    let o = opts.get("xps").cloned().unwrap_or_else(|| json!({}));
    let mut b = xps2pmx::BuildOptions::default();
    b.scale_mode = xps2pmx::ScaleMode::Mmd;
    b.name = Some(name.to_string());
    b.jp_bones = get_bool(&o, "jp_bones", b.jp_bones);
    b.make_ik = if for_vrm {
        false
    } else {
        get_bool(&o, "ik", b.make_ik)
    };
    b.hide_unused = get_bool(&o, "hide_unused", b.hide_unused);
    b.all_double_sided = get_bool(&o, "double_sided", b.all_double_sided);
    b.enable_edge = get_bool(&o, "edge", b.enable_edge);
    b.force_double_sided = get_bool(
        opts.get("vrm").unwrap_or(&Value::Null),
        "double_sided",
        false,
    );
    b
}

fn known_from_png_alpha(
    png_alpha: &HashMap<String, PngAlpha>,
) -> HashMap<String, Option<AlphaStats>> {
    let mut out = HashMap::new();
    for (k, v) in png_alpha {
        match v {
            PngAlpha::Stats(s) => {
                out.insert(k.clone(), Some(*s));
            }
            PngAlpha::NoAlpha => {
                out.insert(k.clone(), None);
            }
            PngAlpha::NotComputed => {}
        }
    }
    out
}

// ------------------------------------------------------------------ 转换入口 --

/// 非 PMX 输入 → PMX，返回写出的 PMX 路径列表。
pub fn to_pmx(
    path: &Path,
    kind: &str,
    out_dir: &Path,
    opts: &Value,
    log: &mut Logger<'_>,
) -> Result<Vec<PathBuf>, PipelineError> {
    let stem = file_stem(path);
    fs::create_dir_all(out_dir)?;
    if kind == "fbx" || kind == "unitypackage" {
        let (fbxs, tmp): (Vec<PathBuf>, Option<TempDir>) = if kind == "unitypackage" {
            let (f, t) = unpack_fbxs(path, log)?;
            (f, Some(t))
        } else {
            (vec![path.to_path_buf()], None)
        };
        let fbx_opts = fmt_opts(opts, "fbx");
        let result = fbxs_to_pmx(&fbxs, out_dir, &fbx_opts, log);
        drop(tmp);
        return result;
    }
    let out = out_dir.join(format!("{stem}.pmx"));
    match kind {
        "uemodel" => {
            let b = uemodel_build_options(opts, &stem, false);
            uemodel2pmx::convert(path, &out, &b, log)?;
        }
        "psk" => {
            let b = psk_build_options(opts, &stem, false);
            psk2pmx::convert(path, &out, &b, log)?;
        }
        "xps" => {
            let b = xps_build_options(opts, &stem, false);
            xps2pmx::convert(path, &out, &b, log)?;
        }
        _ => {
            return Err(PipelineError::Message(format!("不支持的输入：{kind}")));
        }
    }
    Ok(vec![out])
}

fn fbx_to_pmx(
    fbx: &Path,
    out: &Path,
    name: &str,
    o: &Value,
    log: &mut Logger<'_>,
) -> Result<(), PipelineError> {
    log.log(format!("读取 FBX：{}", file_name_lossy(fbx)), Some("info"));
    let b = fbx_build_options(o, name);
    fbx2pmx::convert_file(fbx, out, &b, log)?;
    Ok(())
}

fn fbxs_to_pmx(
    fbxs: &[PathBuf],
    out_dir: &Path,
    o: &Value,
    log: &mut Logger<'_>,
) -> Result<Vec<PathBuf>, PipelineError> {
    let mut outs = Vec::with_capacity(fbxs.len());
    for (fbx, name) in fbxs.iter().zip(unique_names(fbxs)) {
        let out = out_dir.join(format!("{name}.pmx"));
        fbx_to_pmx(fbx, &out, &name, o, log)?;
        outs.push(out);
    }
    Ok(outs)
}

/// PMX → VRM，返回 VRM 路径；`inputs` 是调用方已经读好 / 算好的模型、权重与贴图信息。
pub fn pmx_to_vrm(
    pmx: &Path,
    out_dir: &Path,
    opts: &Value,
    log: &mut Logger<'_>,
    name: Option<&str>,
    edits: Option<&Value>,
    inputs: ConvertInputs,
) -> Result<PathBuf, PipelineError> {
    let o = opts.get("vrm").cloned().unwrap_or_else(|| json!({}));
    let stem = name
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| file_stem(pmx));
    let out = out_dir.join(format!("{stem}.vrm"));
    let spec_val = o.get("spec").cloned().unwrap_or_else(|| json!("1.0"));
    let spec_str = value_to_string(&spec_val);
    let spec = if spec_str.starts_with('1') {
        "1.0"
    } else {
        "0.x"
    };
    let mut meta = opts.get("meta").cloned().unwrap_or_else(|| json!({}));
    if !meta.is_object() {
        meta = json!({});
    }
    if let Some(m) = meta.as_object_mut() {
        m.insert("title".to_string(), Value::String(stem.clone()));
    }
    let mut co = ConvertOptions::default();
    co.spec = spec.to_string();
    co.meta = meta;
    co.max_morphs = if get_bool(&o, "morphs", true) {
        None
    } else {
        Some(0)
    };
    co.force_double_sided = get_bool(&o, "double_sided", false);
    co.tpose = !get_bool(&o, "keep_pose", false);
    co.outline = get_bool(&o, "outline", false);
    co.spring = get_bool(&o, "spring", true);
    co.spring_skirt = get_bool(&o, "spring_skirt", true);
    co.spring_stiffness = get_f64(&o, "spring_stiffness", 1.0);
    co.tex_max = get_i64(&o, "tex_max", 0).max(0) as u32;
    co.tex_jpeg = get_bool(&o, "tex_jpeg", false);
    co.auto_spring = get_bool(&o, "auto_spring", true);
    co.gaze = get_bool(&o, "gaze", true);
    co.combo_expr = get_bool(&o, "combo_expr", true);
    co.extra_expr = get_bool(&o, "extra_expr", true);
    co.collapse_bones = get_bool(&o, "collapse_bones", true);
    co.threads = parallel::threads();
    co.rules = opts.get("rules").cloned();
    pmx2vrm::convert_with_inputs(pmx, &out, &co, log, inputs)?;
    if let Some(ed) = edits {
        if py_truthy(ed) && !vrm_edit::is_empty(ed) {
            let n = vrm_edit::apply(&out, ed, None)?;
            log.log(format!("已应用保存的调整（{n} 项）"), Some("info"));
        }
    }
    Ok(out)
}

/// PMX → `[VRM 路径]`；开启 `vrm.avatar_only` 时先判断是不是人物，不是就跳过返回空列表。
pub fn to_vrm(
    pmx: &Path,
    out_dir: &Path,
    opts: &Value,
    log: &mut Logger<'_>,
    name: Option<&str>,
    edits: Option<&Value>,
    mut inputs: ConvertInputs,
    step: Option<&str>,
) -> Result<Vec<PathBuf>, PipelineError> {
    let vrm_opts = opts.get("vrm").cloned().unwrap_or_else(|| json!({}));
    let avatar_only = get_bool(&vrm_opts, "avatar_only", true);
    let mut model_holder: Option<Model> = inputs.model.take();
    if avatar_only {
        if model_holder.is_none() {
            model_holder = Some(pmxio::read_pmx(pmx)?);
        }
        let model_ref = model_holder.as_ref().expect("上面已确保有模型");
        let mut weights = match inputs.raw_weights.take() {
            Some(w) => w,
            None => {
                let alias: BTreeMap<usize, usize> = BTreeMap::new();
                mesh::vertex_weights(&model_ref.vertices, model_ref.bones.len(), &alias, None)
            }
        };
        let why = not_an_avatar(model_ref, Some(&weights), opts.get("rules"), Some(pmx));
        if let Some(why) = why {
            let label = name
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| file_stem(pmx));
            log.log(
                format!("跳过 {label}：{why}（如需转换，请在「转换」页关闭「只转换人物」）"),
                Some("warn"),
            );
            return Ok(Vec::new());
        }
        inputs.raw_weights = Some(std::mem::take(&mut weights));
    }
    inputs.model = model_holder;
    if let Some(s) = step {
        log.log(s, Some("info"));
    }
    let out = pmx_to_vrm(pmx, out_dir, opts, log, name, edits, inputs)?;
    Ok(vec![out])
}

/// 一个 FBX → VRM（内存直通，不写临时 PMX / 贴图）。被「只转换人物」跳过时返回空列表。
pub fn fbx_to_vrm(
    fbx: &Path,
    name: &str,
    out_dir: &Path,
    opts: &Value,
    log: &mut Logger<'_>,
    edits: Option<&Value>,
) -> Result<Vec<PathBuf>, PipelineError> {
    let o = fmt_opts(opts, "fbx");
    log.log(format!("读取 FBX：{}", file_name_lossy(fbx)), Some("info"));
    let b = fbx_build_options(&o, name);
    let scene = fbx2pmx::Scene::new(fbx)?;
    let (model, meta) = fbx2pmx::build_model(&scene, &b, log, None)?;
    let inputs = ConvertInputs {
        model: Some(model),
        raw_weights: None,
        tex_alpha: Some(known_from_png_alpha(&meta.png_alpha)),
        tex_files: Some(meta.tex_files.into_iter().collect()),
        opaque_tex: Some(meta.opaque_tex),
    };
    let step = format!("PMX → VRM：{name}.pmx");
    to_vrm(
        fbx,
        out_dir,
        opts,
        log,
        Some(name),
        edits,
        inputs,
        Some(&step),
    )
}

/// 几个 FBX → VRM（unitypackage 里常有好几套服装）。
fn fbxs_to_vrm(
    fbxs: &[PathBuf],
    out_dir: &Path,
    opts: &Value,
    log: &mut Logger<'_>,
    edits: Option<&Value>,
    name: Option<&str>,
) -> Result<Vec<PathBuf>, PipelineError> {
    let names = if name.is_some() && fbxs.len() == 1 {
        vec![name.unwrap_or_default().to_string()]
    } else {
        unique_names(fbxs)
    };
    if fbxs.len() == 1 {
        return fbx_to_vrm(&fbxs[0], &names[0], out_dir, opts, log, edits);
    }
    let mut tasks: Vec<ConvertTask<'_>> = Vec::with_capacity(fbxs.len());
    for (i, fbx) in fbxs.iter().enumerate() {
        let fbx = fbx.clone();
        let nm = names[i].clone();
        let out_dir = out_dir.to_path_buf();
        tasks.push(Box::new(move |log: &mut Logger<'_>| {
            fbx_to_vrm(&fbx, &nm, &out_dir, opts, log, edits)
        }));
    }
    let sizes: Vec<u64> = fbxs
        .iter()
        .map(|p| fs::metadata(p).map(|m| m.len()).unwrap_or(0))
        .collect();
    convert_each(tasks, &names, &sizes, opts, log, "包中")
}

/// uemodel / psk / xps → 内存 PMX 模型与元数据（转 VRM 直通，不写临时 PMX / 贴图）。
fn build_other(
    path: &Path,
    kind: &str,
    opts: &Value,
    log: &mut Logger<'_>,
    name: &str,
) -> Result<ConvertInputs, PipelineError> {
    let fix_inputs = |model: Model,
                      tex_files: BTreeMap<i32, PathBuf>,
                      opaque_tex: BTreeSet<i32>|
     -> ConvertInputs {
        ConvertInputs {
            model: Some(model),
            raw_weights: None,
            tex_alpha: None,
            tex_files: Some(tex_files.into_iter().collect()),
            opaque_tex: Some(opaque_tex),
        }
    };
    match kind {
        "uemodel" => {
            let b = uemodel_build_options(opts, name, true);
            let (model, meta) = uemodel2pmx::build_model(path, &b, log, None)?;
            Ok(fix_inputs(model, meta.tex_files, meta.opaque_tex))
        }
        "psk" => {
            let b = psk_build_options(opts, name, true);
            let (model, meta) = psk2pmx::build_model(path, &b, log, None)?;
            Ok(fix_inputs(model, meta.tex_files, meta.opaque_tex))
        }
        "xps" => {
            let b = xps_build_options(opts, name, true);
            let (model, meta) = xps2pmx::build_model(path, &b, log, None)?;
            Ok(fix_inputs(model, meta.tex_files, meta.opaque_tex))
        }
        other => Err(PipelineError::Message(format!("不支持的输入：{other}"))),
    }
}

type ConvertTask<'a> =
    Box<dyn FnOnce(&mut Logger<'_>) -> Result<Vec<PathBuf>, PipelineError> + Send + 'a>;

/// 几个模型 → 输出路径列表：能并行时同时转，日志带模型名前缀；
/// 某个模型失败不影响其它的，都失败才报错。
fn convert_each(
    tasks: Vec<ConvertTask<'_>>,
    names: &[String],
    sizes: &[u64],
    opts: &Value,
    log: &mut Logger<'_>,
    where_: &str,
) -> Result<Vec<PathBuf>, PipelineError> {
    let n = tasks.len();
    if n == 1 {
        let task = tasks.into_iter().next().expect("长度已检查");
        return task(log);
    }
    let big = sizes.iter().filter(|&&s| s >= SMALL_MODEL).count();
    let setting = get_i64(opts, "jobs", 0);
    let jobs = if big > 1 {
        let mems: Vec<f64> = sizes
            .iter()
            .filter(|&&s| s >= SMALL_MODEL)
            .map(|&s| model_gb(s))
            .collect();
        parallel::jobs_for(big, setting, Some(&mems))
    } else {
        1
    };
    let mut outs: Vec<PathBuf> = Vec::new();
    let mut errors: Vec<String> = Vec::new();
    if jobs > 1 {
        log.log(
            format!("{where_}共有 {n} 个模型，并行转换 {jobs} 个"),
            Some("info"),
        );
        let mut ptasks: Vec<parallel::Task<'_, usize, Vec<PathBuf>>> = Vec::with_capacity(n);
        for (i, task) in tasks.into_iter().enumerate() {
            ptasks.push(parallel::Task::new(i, sizes[i] as f64, move |sink| {
                let mut logger = Logger::new(sink);
                task(&mut logger).map_err(TaskFailure::from_error)
            }));
        }
        let mut results = parallel::run(
            ptasks,
            jobs,
            |i, msg, tag| {
                log.log(format!("[{}] {msg}", names[*i]), tag);
            },
            None,
            None,
            None,
        );
        for i in 0..n {
            let r = results
                .remove(&i)
                .unwrap_or_else(|| Err(TaskFailure::new("没有执行", "")));
            match r {
                Ok(v) => outs.extend(v),
                Err(f) => {
                    errors.push(f.summary.clone());
                    log.log(format!("{} 转换失败：{}", names[i], f.summary), Some("err"));
                }
            }
        }
    } else {
        for (i, task) in tasks.into_iter().enumerate() {
            match task(log) {
                Ok(v) => outs.extend(v),
                Err(e) => {
                    let summary = format!("{e}");
                    log.log(format!("{} 转换失败：{}", names[i], summary), Some("err"));
                    errors.push(summary);
                }
            }
        }
    }
    if !errors.is_empty() && outs.is_empty() {
        return Err(PipelineError::Message(errors[0].clone()));
    }
    Ok(outs)
}

fn convert_inner(
    path: &Path,
    rel: &str,
    out_dir: &Path,
    opts: &Value,
    log: &mut Logger<'_>,
    edits: Option<&Value>,
    name: Option<&str>,
) -> Result<Vec<PathBuf>, PipelineError> {
    log.log(format!("→ {rel}"), Some("head"));
    let kind = classify(path)
        .ok_or_else(|| PipelineError::Message(format!("不支持的输入：{}", path.display())))?;
    convert_model(path, kind, out_dir, opts, log, edits, name, None)
}

fn convert_archive(
    path: &Path,
    kind: &str,
    out_dir: &Path,
    opts: &Value,
    log: &mut Logger<'_>,
    edits: Option<&Value>,
    password: Option<&str>,
    extracted: Option<&Extracted>,
) -> Result<Vec<PathBuf>, PipelineError> {
    let each_opts = if target_is_pmx(opts) {
        let mut v = opts.clone();
        if let Some(o) = v.as_object_mut() {
            o.insert("jobs".to_string(), json!(1));
        }
        v
    } else {
        opts.clone()
    };
    let members: Vec<ExtractedMember>;
    let base: PathBuf;
    let mut _tmp: Option<TempDir> = None;
    if usable_extracted(extracted) {
        let ex = extracted.expect("可用性检查已确认");
        log.log(
            format!("复用已解压的预览缓存（{} 个模型）", ex.members.len()),
            Some("info"),
        );
        members = ex.members.clone();
        base = ex.dir.clone();
    } else {
        let tmp = TempDir::new(&format!("vrmify_{kind}_"))?;
        let (_, found) = scan_container(path, kind, tmp.path(), log, password)?;
        members = found;
        base = tmp.path().to_path_buf();
        _tmp = Some(tmp);
    }
    let mut tasks: Vec<ConvertTask<'_>> = Vec::with_capacity(members.len());
    let mut names: Vec<String> = Vec::with_capacity(members.len());
    let mut sizes: Vec<u64> = Vec::with_capacity(members.len());
    for m in &members {
        let p = m.path.clone();
        let rel = rel_display(&p, &base);
        let nm = m.name.clone();
        let out_dir = out_dir.to_path_buf();
        let opts_ref: &Value = &each_opts;
        tasks.push(Box::new(move |log: &mut Logger<'_>| {
            convert_inner(&p, &rel, &out_dir, opts_ref, log, edits, Some(&nm))
        }));
        names.push(m.name.clone());
        sizes.push(m.size);
    }
    let result = convert_each(tasks, &names, &sizes, &each_opts, log, "压缩包中");
    drop(_tmp);
    result
}

fn convert_model(
    path: &Path,
    kind: &str,
    out_dir: &Path,
    opts: &Value,
    log: &mut Logger<'_>,
    edits: Option<&Value>,
    name: Option<&str>,
    extracted: Option<&Extracted>,
) -> Result<Vec<PathBuf>, PipelineError> {
    if kind == "pmx" {
        return to_vrm(
            path,
            out_dir,
            opts,
            log,
            name,
            edits,
            ConvertInputs::default(),
            None,
        );
    }
    if target_is_pmx(opts) {
        let pmxs = to_pmx(path, kind, out_dir, opts, log)?;
        for p in &pmxs {
            log.log(format!("已写出 {}", file_name_lossy(p)), Some("ok"));
        }
        return Ok(pmxs);
    }
    if kind == "fbx" || kind == "unitypackage" {
        if kind == "unitypackage" && usable_extracted(extracted) {
            let ex = extracted.expect("可用性检查已确认");
            let fbxs: Vec<PathBuf> = ex.members.iter().map(|m| m.path.clone()).collect();
            log.log(
                format!("复用已解压的预览缓存（{} 个模型）", fbxs.len()),
                Some("info"),
            );
            return fbxs_to_vrm(&fbxs, out_dir, opts, log, edits, None);
        }
        let (fbxs, tmp): (Vec<PathBuf>, Option<TempDir>) = if kind == "unitypackage" {
            let (f, t) = unpack_fbxs(path, log)?;
            (f, Some(t))
        } else {
            (vec![path.to_path_buf()], None)
        };
        let res = fbxs_to_vrm(
            &fbxs,
            out_dir,
            opts,
            log,
            edits,
            if kind == "fbx" { name } else { None },
        );
        drop(tmp);
        return res;
    }
    let stem = file_stem(path);
    let inputs = build_other(path, kind, opts, log, &stem)?;
    let vrm_name = name
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| stem.clone());
    let step = format!("PMX → VRM：{stem}.pmx");
    to_vrm(
        path,
        out_dir,
        opts,
        log,
        Some(&vrm_name),
        edits,
        inputs,
        Some(&step),
    )
}

/// 转换已解压容器里的单个模型（单模型预览用）。
pub fn convert_member(
    member: &ExtractedMember,
    out_dir: &Path,
    opts: Option<&Value>,
    log: &mut Logger<'_>,
    edits: Option<&Value>,
) -> Result<Vec<PathBuf>, PipelineError> {
    let opts = merged(opts);
    convert_inner(
        &member.path,
        &member.rel,
        out_dir,
        &opts,
        log,
        edits,
        Some(&member.name),
    )
}

/// 转换一个文件，返回输出文件列表。`out_dir` 不给时按 `opts["output"]` 决定；
/// `edits` 套到每个输出的 VRM 上；`password` 是加密压缩包密码；
/// `extracted` 是可复用的已解压容器缓存。
pub fn convert_file(
    path: impl AsRef<Path>,
    opts: Option<&Value>,
    log: &mut Logger<'_>,
    out_dir: Option<&Path>,
    edits: Option<&Value>,
    password: Option<&str>,
    extracted: Option<&Extracted>,
) -> Result<Vec<PathBuf>, PipelineError> {
    let path = path.as_ref();
    let opts = merged(opts);
    let kind = classify(path).ok_or_else(|| {
        PipelineError::Message(format!("无法转换此文件：{}", file_name_lossy(path)))
    })?;
    if !CONVERTIBLE.contains(&kind) {
        return Err(PipelineError::Message(format!(
            "无法转换此文件：{}",
            file_name_lossy(path)
        )));
    }
    let out_dir_owned;
    let out_dir_ref: &Path = match out_dir {
        Some(p) => p,
        None => {
            out_dir_owned = output_dir(path, &opts)?;
            &out_dir_owned
        }
    };
    log.log(format!("→ {}", file_name_lossy(path)), Some("head"));
    log.log(format!("输出目录：{}", out_dir_ref.display()), Some("info"));
    if ARCHIVES.contains(&kind) {
        convert_archive(
            path,
            kind,
            out_dir_ref,
            &opts,
            log,
            edits,
            password,
            extracted,
        )
    } else {
        convert_model(path, kind, out_dir_ref, &opts, log, edits, None, extracted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_and_merge_are_two_level() {
        let d = defaults();
        assert_eq!(d["target"], "vrm");
        assert_eq!(d["output"]["mode"], "beside");
        let m = merged(Some(&json!({"vrm": {"morphs": false}, "target": "pmx"})));
        assert_eq!(m["vrm"]["morphs"], false);
        assert_eq!(m["vrm"]["spec"], "1.0");
        assert_eq!(m["target"], "pmx");
    }

    #[test]
    fn morphs_follow_vrm_switch() {
        let opts = merged(Some(&json!({
            "vrm": {"morphs": false},
            "fbx": {"morphs": true},
            "psk": {"morphs": true}
        })));
        assert_eq!(fmt_opts(&opts, "fbx")["morphs"], false);
        assert_eq!(fmt_opts(&opts, "psk")["morphs"], false);
        assert_eq!(opts["fbx"]["morphs"], true);
        let mut pmx_target = opts.clone();
        pmx_target["target"] = json!("pmx");
        assert_eq!(fmt_opts(&pmx_target, "fbx")["morphs"], true);
        assert_eq!(fmt_opts(&opts, "uemodel"), opts["uemodel"]);
    }

    #[test]
    fn classify_matches_python_table() {
        for (name, kind) in [
            ("a.zip", Some("zip")),
            ("a.7z", Some("7z")),
            ("a.7z.001", Some("7z")),
            ("a.7z.002", None),
            ("a.rar", Some("rar")),
            ("a.part1.rar", Some("rar")),
            ("a.part02.rar", None),
            ("a.tar.gz", Some("tar")),
            ("a.TGZ", Some("tar")),
            ("a.tar.xz", Some("tar")),
            ("a.gz", None),
            ("a.pskx", Some("psk")),
            ("a.PMX", Some("pmx")),
            ("a.vrm", Some("vrm")),
        ] {
            assert_eq!(classify(Path::new(name)), kind, "{name}");
        }
    }

    #[test]
    fn nice_name_keeps_parens_and_strips_version() {
        assert_eq!(nice_name("少女_by_原神_abc"), "原神—少女");
        assert_eq!(
            nice_name("星穹铁道—昔涟_by_崩坏：星穹铁道_abc"),
            "星穹铁道—昔涟"
        );
        assert_eq!(nice_name("普通名字"), "普通名字");
        assert_eq!(nice_name("角色（星）_by_原神_1.2.3"), "原神—角色（星）");
        assert_eq!(nice_name("角色(修模绑骨后)_by_原神_abc"), "原神—角色");
    }

    #[test]
    fn memory_estimate_pmx_formula() {
        let dir = TempDir::new("vrmify_mem_test_").unwrap();
        let pmx = dir.path().join("a.pmx");
        fs::write(&pmx, vec![0u8; 4 << 20]).unwrap();
        let got = memory_estimate(&pmx);
        let want = 0.10 + (4u64 << 20) as f64 * 18.0 / (1024.0 * 1024.0 * 1024.0);
        assert!((got - want).abs() < 1e-9, "{got} vs {want}");
        assert_eq!(memory_estimate(&dir.path().join("x.7z")), UNKNOWN_GB);
    }
}
