//! 用户规则文件的读取、目录扫描、内容指纹与规则束求值。
//!
//! 对应 Python `_read_overlay_file`、`scan_dir`、`compute_sig`、
//! `ensure_rules_dir` 与 `RuleBundle`。所有磁盘访问都只读；唯一会写盘的
//! 是 [`ensure_rules_dir`] 在空目录里写入 `example.json.disabled` 模板。

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use md5::{Digest, Md5};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use vrmify_formats::model::Model;

use crate::constants::{EXAMPLE_CONTENT, EXAMPLE_FILENAME, SECTION_KEYS};
use crate::merge::merge_data;
use crate::ruleset::{default_raw, default_ruleset, RuleSet};
use crate::util::py_truthy;
use crate::when::matches_when;

/// 规则日志回调：`(消息, 级别标签)`，标签为 `None` 表示普通信息，
/// `Some("warn")` 表示警告（对应 Python `log(msg, "warn")`）。
pub type RuleLog<'a> = dyn FnMut(&str, Option<&str>) + 'a;

/// 单份规则文件（或不存在路径、显式构造条目）的加载状态。
///
/// 字段与 Python `RuleBundle.entries` 中每个字典一一对应。
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RuleEntry {
    /// 文件名（不含目录）。
    pub file: String,
    /// 绝对路径。
    pub path: PathBuf,
    /// 展示名：默认取文件主名，合法规则可用 `name` 字段覆盖。
    pub name: String,
    /// 描述：合法规则可用 `description` 字段提供。
    pub description: String,
    /// 是否启用（目录规则受 `disabled` 黑名单控制，显式文件默认为真）。
    pub enabled: bool,
    /// 是否通过校验并可参与合并。
    pub ok: bool,
    /// 读取/解析/校验错误消息。
    pub errors: Vec<String>,
    /// 规则中出现的非空段名，顺序为 `bones/expressions/materials/physics`。
    pub sections: Vec<String>,
    /// 是否带条件指纹 `when`。
    pub conditional: bool,
    /// 通过校验后的原始规则 JSON；失败时为 `None`。
    pub data: Option<Value>,
}

/// 加载后的规则层集合（支持按模型指纹求值出最终 [`RuleSet`]）。
#[derive(Clone, Debug, Serialize)]
pub struct RuleBundle {
    /// 规则层列表（用户目录 + 显式规则）。
    pub entries: Vec<RuleEntry>,
    /// 启用且合法规则文件的内容指纹（MD5 前 12 位十六进制）。
    pub sig: String,
}

impl RuleBundle {
    /// 用给定条目构造并立即计算 `sig`。
    pub fn new(entries: Vec<RuleEntry>) -> Self {
        let sig = compute_sig(&entries);
        RuleBundle { entries, sig }
    }

    /// 空规则束（仅内置默认规则）。
    pub fn empty() -> Self {
        Self::new(Vec::new())
    }

    /// 从纯 JSON 规则 spec 加载规则束。
    ///
    /// spec 支持（与 Python `RuleBundle.from_spec` 对应）：
    ///
    /// * `None` / `null` / `{}` / 空数组 / 空字符串 → 仅内置 default；
    /// * 字符串（`.json` 文件或目录路径）→ 加载该文件或目录；
    /// * 字符串数组 → 依次加载文件/目录；
    /// * 对象 `{"dir": ..., "disabled": [...], "extra": [...]}`；
    ///   其中 `disabled` 只作用于 `dir`，`extra` 可以是单个路径字符串或路径数组。
    ///
    /// 已构造好的 [`RuleSet`] 直接使用即可；Python 中传入 RuleBundle / RuleSet
    /// 的分支在 Rust 里由调用方按类型自行选择，不需要再经过 spec。
    pub fn from_spec(spec: Option<&Value>) -> Self {
        let Some(spec) = spec else {
            return Self::empty();
        };
        if !py_truthy(spec) {
            return Self::empty();
        }

        let mut rules_dir: Option<String> = None;
        let mut disabled: Vec<String> = Vec::new();
        let mut paths: Vec<String> = Vec::new();

        match spec {
            Value::String(s) => paths.push(s.clone()),
            Value::Array(items) => {
                for it in items {
                    if let Some(s) = it.as_str() {
                        paths.push(s.to_string());
                    }
                }
            }
            Value::Object(map) => {
                if let Some(dir) = map.get("dir") {
                    if py_truthy(dir) {
                        if let Some(s) = dir.as_str() {
                            rules_dir = Some(s.to_string());
                        }
                    }
                }
                if let Some(v) = map.get("disabled") {
                    if let Some(arr) = v.as_array() {
                        disabled = arr
                            .iter()
                            .filter_map(|x| x.as_str().map(str::to_string))
                            .collect();
                    }
                }
                if let Some(extra) = map.get("extra") {
                    if py_truthy(extra) {
                        match extra {
                            Value::String(s) => paths.push(s.clone()),
                            Value::Array(arr) => {
                                for it in arr {
                                    if let Some(s) = it.as_str() {
                                        paths.push(s.to_string());
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            _ => return Self::empty(),
        }

        let mut entries: Vec<RuleEntry> = Vec::new();
        if let Some(dir) = &rules_dir {
            entries.extend(scan_dir(Path::new(dir), &disabled));
        }
        for p in paths {
            if p.is_empty() {
                continue;
            }
            let path = Path::new(&p);
            if path.is_dir() {
                entries.extend(scan_dir(path, &[]));
            } else if path.is_file() {
                let mut info = read_overlay_file(path);
                info.enabled = true;
                entries.push(info);
            } else {
                entries.push(nonexistent_entry(&p));
            }
        }
        Self::new(entries)
    }

    /// 从单个规则文件或目录路径加载（等价于字符串 spec）。
    pub fn from_path(path: impl AsRef<Path>) -> Self {
        let path = path.as_ref();
        if path.is_dir() {
            // 目录路径交给 from_spec 走 scan_dir（与 Python 字符串 spec 一致）。
            return Self::from_spec(Some(&Value::String(path.to_string_lossy().into_owned())));
        }
        let mut info = if path.is_file() {
            read_overlay_file(path)
        } else {
            nonexistent_entry(&path.to_string_lossy())
        };
        info.enabled = true;
        Self::new(vec![info])
    }

    /// 只加载某个用户规则目录（`disabled` 为文件名黑名单）。
    pub fn from_dir(dir: impl AsRef<Path>, disabled: &[String]) -> Self {
        Self::new(scan_dir(dir.as_ref(), disabled))
    }

    /// 针对给定模型合并所有启用且命中条件指纹的规则层，返回规则快照。
    ///
    /// 没有任何可生效的自定义规则时直接返回缓存的默认规则；合并或编译
    /// 失败时记录警告并回退默认规则（对应 Python 的 try/except 回退）。
    pub fn resolve_for_model(
        &self,
        model: Option<&Model>,
        path: Option<&str>,
        mut log: Option<&mut RuleLog<'_>>,
    ) -> RuleSet {
        if self.entries.is_empty() {
            return default_ruleset();
        }
        let mut active_ok: Vec<&RuleEntry> = Vec::new();
        for it in &self.entries {
            if !it.enabled {
                continue;
            }
            if !it.ok {
                if let Some(log) = log.as_deref_mut() {
                    let detail: Vec<&str> = it.errors.iter().take(2).map(String::as_str).collect();
                    log(
                        &format!("规则：{} 格式有误已跳过（{}）", it.file, detail.join("；")),
                        Some("warn"),
                    );
                }
                continue;
            }
            let when = it
                .data
                .as_ref()
                .and_then(|d| d.get("when"))
                .filter(|w| py_truthy(w));
            if let Some(when) = when {
                if !matches_when(Some(when), model, path) {
                    continue;
                }
            }
            active_ok.push(it);
        }
        if active_ok.is_empty() {
            return default_ruleset();
        }

        let mut merged = default_raw();
        let mut applied: Vec<String> = Vec::new();
        for it in &active_ok {
            if let Some(data) = it.data.as_ref() {
                merged = merge_data(&merged, data);
            }
            // 与 Python 一样：即使 data 为 None（仅手工构造的异常条目）也记入 applied。
            applied.push(it.file.clone());
        }
        match RuleSet::try_with_applied(merged, applied.clone()) {
            Ok(rs) => {
                if let Some(log) = log.as_deref_mut() {
                    if !applied.is_empty() {
                        log(
                            &format!(
                                "规则：已应用 {} 个自定义规则（{}）",
                                applied.len(),
                                applied.join("、")
                            ),
                            None,
                        );
                    }
                }
                rs
            }
            Err(e) => {
                if let Some(log) = log.as_deref_mut() {
                    log(
                        &format!("规则：合并或编译自定义规则失败，已回退默认规则（{e}）"),
                        Some("warn"),
                    );
                }
                default_ruleset()
            }
        }
    }

    /// [`RuleBundle::resolve_for_model`] 的短别名（对应任务里的 `resolve(model, path, log)`）。
    pub fn resolve(
        &self,
        model: Option<&Model>,
        path: Option<&str>,
        log: Option<&mut RuleLog<'_>>,
    ) -> RuleSet {
        self.resolve_for_model(model, path, log)
    }
}

/// 读取并校验单份用户规则文件 → 元数据 + 解析后数据。
///
/// 文件按 UTF-8（允许 BOM）读取；`enabled` 先设为 `false`，由调用方根据
/// 来源（扫描目录的黑名单 / 显式文件）设置，与 Python `_read_overlay_file`
/// 返回的字典一致（该字典本身没有 `enabled` 键）。
pub fn read_overlay_file(path: &Path) -> RuleEntry {
    let fname = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let stem = python_splitext_stem(&fname);
    let mut info = RuleEntry {
        file: fname,
        path: absolute_path(path),
        name: stem,
        description: String::new(),
        enabled: false,
        ok: false,
        errors: Vec::new(),
        sections: Vec::new(),
        conditional: false,
        data: None,
    };

    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            info.errors = vec![e.to_string()];
            return info;
        }
    };
    let text = match decode_utf8_sig(&bytes) {
        Ok(t) => t,
        Err(e) => {
            info.errors = vec![e];
            return info;
        }
    };
    let data: Value = match serde_json::from_str(&text) {
        Ok(v) => v,
        Err(e) => {
            info.errors = vec![e.to_string()];
            return info;
        }
    };

    let errs = crate::validate::validate_overlay(&data);
    if let Some(obj) = data.as_object() {
        if let Some(name) = obj.get("name").and_then(Value::as_str) {
            let trimmed = name.trim();
            if !trimmed.is_empty() {
                info.name = trimmed.to_string();
            }
        }
        if let Some(desc) = obj.get("description").and_then(Value::as_str) {
            info.description = desc.trim().to_string();
        }
        info.sections = SECTION_KEYS
            .iter()
            .filter(|k| obj.get(**k).map(|v| !v.is_null()).unwrap_or(false))
            .map(|k| (*k).to_string())
            .collect();
        info.conditional = obj.get("when").map(py_truthy).unwrap_or(false);
    }
    if !errs.is_empty() {
        info.errors = errs;
        return info;
    }
    info.ok = true;
    info.data = Some(data);
    info
}

/// 扫描用户规则目录中的所有 `*.json` 文件（按文件名排序），返回状态列表。
///
/// `disabled` 是文件名黑名单（不是路径、不区分大小写以外的归一化），
/// 命中者仍出现在结果里但 `enabled=false`。目录不存在或不可读时返回空列表。
pub fn scan_dir(rules_dir: &Path, disabled: &[String]) -> Vec<RuleEntry> {
    if rules_dir.as_os_str().is_empty() || !rules_dir.is_dir() {
        return Vec::new();
    }
    let dis: HashSet<&str> = disabled.iter().map(String::as_str).collect();
    let Ok(rd) = fs::read_dir(rules_dir) else {
        return Vec::new();
    };
    let mut names: Vec<String> = Vec::new();
    for entry in rd.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.to_lowercase().ends_with(".json") {
            continue;
        }
        if !entry.path().is_file() {
            continue;
        }
        names.push(name);
    }
    names.sort();
    let mut out = Vec::new();
    for fn_name in names {
        let mut info = read_overlay_file(&rules_dir.join(&fn_name));
        info.enabled = !dis.contains(fn_name.as_str());
        out.push(info);
    }
    out
}

/// 按已启用且合法的规则文件列表计算内容指纹哈希（用于预览缓存失效判定）。
///
/// 算法与 Python 完全一致：MD5 依次更新 `b"v1"`，然后对每个启用且 `ok`
/// 的条目更新 `\0 + 文件名(UTF-8) + \1 + 原始文件字节`，最后取十六进制前 12 位。
/// 读取失败的条目跳过（不报错）。
pub fn compute_sig(entries: &[RuleEntry]) -> String {
    let mut hasher = Md5::new();
    hasher.update(b"v1");
    for it in entries {
        if !it.enabled || !it.ok {
            continue;
        }
        let Ok(raw) = fs::read(&it.path) else {
            continue;
        };
        hasher.update(b"\x00");
        hasher.update(it.file.as_bytes());
        hasher.update(b"\x01");
        hasher.update(&raw);
    }
    let digest = hasher.finalize();
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    hex.chars().take(12).collect()
}

/// 确保规则目录存在；目录内还没有任何 `.json` 或示例模板时写入
/// `example.json.disabled`（UTF-8，Windows 上按 Python 文本模式写 CRLF）。
///
/// 返回传入的目录路径（与 Python 一致）；创建目录失败时返回 `io::Error`，
/// 模板写入失败则静默忽略。
pub fn ensure_rules_dir(rules_dir: &Path) -> std::io::Result<PathBuf> {
    fs::create_dir_all(rules_dir)?;
    let existing: Vec<String> = match fs::read_dir(rules_dir) {
        Ok(rd) => rd
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect(),
        Err(_) => Vec::new(),
    };
    let has_any = existing.iter().any(|f| {
        let lower = f.to_lowercase();
        lower.ends_with(".json") || lower.ends_with(".json.disabled")
    });
    let ex_path = rules_dir.join(EXAMPLE_FILENAME);
    if !has_any && !ex_path.exists() {
        let content = if cfg!(windows) {
            EXAMPLE_CONTENT.replace('\n', "\r\n")
        } else {
            EXAMPLE_CONTENT.to_string()
        };
        let _ = fs::write(&ex_path, content.as_bytes());
    }
    Ok(rules_dir.to_path_buf())
}

/// 统一入口：把 `None` / 纯 JSON spec 解析为 `RuleSet`。
///
/// 已经拿到 [`RuleSet`] 的调用方直接使用即可（Python 里传 RuleSet 会原样返回）。
pub fn resolve(
    rules: Option<&Value>,
    model: Option<&Model>,
    path: Option<&str>,
    log: Option<&mut RuleLog<'_>>,
) -> RuleSet {
    match rules {
        None => default_ruleset(),
        Some(v) if v.is_null() => default_ruleset(),
        Some(v) => RuleBundle::from_spec(Some(v)).resolve_for_model(model, path, log),
    }
}

/// 不存在的显式规则路径对应的条目（`ok=false`、`enabled=true`）。
fn nonexistent_entry(p: &str) -> RuleEntry {
    let base = crate::when::basename_of_path(p);
    let file = if base.is_empty() { p.to_string() } else { base };
    RuleEntry {
        file: file.clone(),
        path: absolute_path(Path::new(p)),
        name: file,
        description: String::new(),
        enabled: true,
        ok: false,
        errors: vec![format!("文件不存在：{p}")],
        sections: Vec::new(),
        conditional: false,
        data: None,
    }
}

/// Python `os.path.splitext(fname)[0]` 的常见情形：
/// 取最后一个点之前的部分，但开头的点不算扩展名分隔符。
fn python_splitext_stem(fname: &str) -> String {
    match fname.rfind('.') {
        Some(idx) if idx > 0 => fname[..idx].to_string(),
        _ => fname.to_string(),
    }
}

/// 去掉 UTF-8 BOM 后解码；失败时返回错误文本。
fn decode_utf8_sig(bytes: &[u8]) -> Result<String, String> {
    let body = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
    String::from_utf8(body.to_vec()).map_err(|e| e.to_string())
}

/// 规则文件绝对路径（与 Python `os.path.abspath` 一样只做词法规范化，
/// 不解析符号链接）。Windows 下去掉 `std::path::absolute` 可能附带的
/// `\\?\` 前缀以贴近 Python 输出。
fn absolute_path(path: &Path) -> PathBuf {
    let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let text = abs.to_string_lossy();
    if let Some(rest) = text.strip_prefix(r"\\?\") {
        if rest.as_bytes().get(1) == Some(&b':') {
            return PathBuf::from(rest);
        }
    }
    abs
}
