//! 界面后端：文件列表、选项、转换任务、长轮询事件、预览缓存和 Tune 调整。
//!
//! 对应 Python 的 `ui/server.py` 里的 `Backend` 类（HTTP 路由在 `http.rs`）。
//! 状态放在 `Mutex<Inner>` 里，转换 / 预览 / 解压任务各用一条普通线程，日志和进度通过事件
//! 队列推给前端的长轮询接口。

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Map, Value};
use tokio::sync::Notify;
use vrmify_core::logging::Logger;
use vrmify_core::pipeline::{self, Extracted, ExtractedMember};
use vrmify_core::vrm_edit;
use vrmify_formats::archive;
use vrmify_rules::RuleEntry;

use crate::util;

/// 界面顶栏显示的版本号，对应 `ui/version.py` 的 `__version__`。
pub const VERSION: &str = "1.1.0";

/// 单份运行日志上限（超过后轮转到 `.1`）。
const LOG_MAX_BYTES: u64 = 2 * 1024 * 1024;
/// 浏览器模式单文件上传默认上限（4 GiB）；桌面原生模式不走上传。
pub const DEFAULT_MAX_UPLOAD_BYTES: u64 = 4 * 1024 * 1024 * 1024;
/// 每个文件最多保留几份临时预览 VRM。
const PREVIEW_KEEP: usize = 3;
/// 小于这个大小的模型不单独开并行（与 `pipeline::SMALL_MODEL` 一致，展示成员时用）。
const SMALL_MODEL: u64 = pipeline::SMALL_MODEL;

/// Tune 调整里可以按模型分开保存的字段（对应 Python 的 `vrm_edit._MODEL_FIELDS`）。
const MODEL_FIELDS: [&str; 5] = ["title", "expressions", "intensity", "lookAt", "spring"];

/// 启动服务的配置：静态资源根目录、数据目录和是否显示规则入口。
#[derive(Clone, Debug)]
pub struct BackendConfig {
    /// 仓库根目录（下面有 `ui/web` 和 `ui/viewer`）。
    pub root_dir: PathBuf,
    /// `settings.json` / `edits.json` / `rules/` 所在目录。
    pub data_dir: PathBuf,
    /// 是否在界面上显示规则管理的入口（命令行参数传进来）。
    pub rules_ui: bool,
    /// 是否由桌面窗口托管（原生对话框 / 原生路径拖放，不走浏览器上传）。
    pub native: bool,
    /// 浏览器模式上传文件的落盘目录；不传时用系统临时目录下的 `vrmify_uploads`。
    pub uploads_dir: Option<PathBuf>,
    /// 浏览器模式单文件上传上限（字节）。
    pub max_upload_bytes: u64,
}

/// 一份临时预览 VRM 的缓存项。
#[derive(Clone, Debug)]
pub struct PreviewEntry {
    /// 缓存键（模式 + 源文件 + 修改时间 + 选项指数 + 规则指纹 + 成员）。
    pub key: String,
    /// 提供给前端的 `/file/<token>/<name>` 地址。
    pub url: String,
    /// 临时 VRM 的实际路径。
    pub vrm: PathBuf,
    /// 该预览独占的临时目录（淘汰时整个删掉）。
    pub out_dir: PathBuf,
    /// 是否是忽略「只转换人物」强制生成的。
    pub forced: bool,
    /// 展示名（PMX 直通预览用，这里是 VRM 文件名）。
    pub display_name: String,
}

/// 容器解压缓存。
#[derive(Clone, Debug)]
pub struct ExtractCache {
    /// 源文件的修改时间（毫秒时间戳），用来判断缓存是否过期。
    pub mtime_ms: u128,
    /// 解压根目录。
    pub dir: PathBuf,
    /// 候选模型。
    pub members: Vec<ExtractedMember>,
}

/// 列表里的一个文件。
#[derive(Clone, Debug)]
pub struct FileRec {
    pub id: String,
    pub path: PathBuf,
    pub name: String,
    pub kind: String,
    pub size: u64,
    pub status: String,
    pub outputs: Vec<Value>,
    pub error: Option<String>,
    pub preview: Option<String>,
    pub preview_path: Option<String>,
    pub previews: Vec<PreviewEntry>,
    pub preview_want: Value,
    pub members: Option<Vec<Value>>,
    pub active_member: Option<String>,
    pub need_password: Option<String>,
    pub extract: Option<ExtractCache>,
}

/// 受同一把锁保护的可变状态。
pub struct Inner {
    files: Vec<FileRec>,
    events: Vec<Value>,
    logs: Vec<Value>,
    seq: u64,
    tokens: HashMap<String, String>,
    preview_jobs: HashSet<String>,
    extract_order: Vec<String>,
    extract_jobs: HashSet<String>,
    passwords: HashMap<String, String>,
    busy: bool,
    stop_flag: bool,
    rules_entries: Vec<RuleEntry>,
    rules_sig: String,
    rules_ui_flag: bool,
    opts: Value,
    lang: String,
    ui: Value,
    edits: Value,
}

/// 解压失败的摘要（消息 + 密码状态）。
#[derive(Debug)]
struct ExtractFailure {
    msg: String,
    pw: Option<String>,
}

/// 界面后端。用 `Arc<Backend>` 在 HTTP 处理函数和后台线程之间共享。
pub struct Backend {
    /// 仓库根目录。
    pub root_dir: PathBuf,
    /// 数据目录。
    pub data_dir: PathBuf,
    /// 静态资源：`ui/web`。
    pub web_dir: PathBuf,
    /// 静态资源：`ui/viewer`。
    pub viewer_dir: PathBuf,
    /// 本次会话的临时目录（预览、解压缓存）。
    pub tmp_dir: PathBuf,
    /// 浏览器模式上传目录。
    pub uploads_dir: PathBuf,
    /// 是否处于桌面原生模式。
    pub native: bool,
    /// 浏览器模式单文件上传上限（字节）。
    pub max_upload_bytes: u64,
    settings_path: PathBuf,
    edits_path: PathBuf,
    edits_dir: PathBuf,
    rules_dir: PathBuf,
    app_out: PathBuf,
    inner: Mutex<Inner>,
    /// 有新事件时唤醒长轮询。
    pub notify: Notify,
    log_lock: Mutex<()>,
    extract_locks: Mutex<HashMap<String, Arc<Mutex<()>>>>,
}

/// Python 真值语义。
pub fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map(|x| x != 0.0).unwrap_or(false),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

fn truthy_opt(v: Option<&Value>) -> bool {
    v.map(truthy).unwrap_or(false)
}

/// 修改时间（毫秒时间戳，0 表示读不到）。
fn mtime_ms(path: &Path) -> u128 {
    fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

/// 修改时间的秒数（浮点，作为预览缓存键的一部分）。
fn mtime_secs(path: &Path) -> f64 {
    fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// 从错误文本里识别压缩包密码状态（`wrong` / `need` / 其它）。
pub fn pw_kind_from_str(s: &str) -> Option<&'static str> {
    if s.contains(archive::PASSWORD_WRONG_MSG) {
        Some("wrong")
    } else if s.contains(archive::PASSWORD_MSG) {
        Some("need")
    } else {
        None
    }
}

fn pw_kind_from_error(e: &pipeline::PipelineError) -> Option<&'static str> {
    e.password_wrong().map(|w| if w { "wrong" } else { "need" })
}

/// 去掉自动生成的缩略图后的调整（判断「调整过」、关掉自动缩略图时转换用）。
pub fn user_edits(e: &Value) -> Value {
    let mut obj = e.as_object().cloned().unwrap_or_default();
    let auto = obj
        .remove("thumbnail_auto")
        .map(|v| truthy(&v))
        .unwrap_or(false);
    if auto {
        obj.remove("thumbnail");
    }
    let ths = obj.get("thumbnails").and_then(Value::as_object).cloned();
    if let Some(ts) = ths {
        let kept: Map<String, Value> = ts
            .into_iter()
            .filter(|(_, t)| !truthy_opt(t.get("auto")))
            .collect();
        if kept.is_empty() {
            obj.remove("thumbnails");
        } else {
            obj.insert("thumbnails".to_string(), Value::Object(kept));
        }
    }
    Value::Object(obj)
}

/// 把界面传来的 `ui` 栏宽 / 标志清洗成合法值。
pub fn clean_ui(ui: Option<&Value>) -> Value {
    let mut out = Map::new();
    let Some(Value::Object(o)) = ui else {
        return Value::Object(out);
    };
    for (k, (lo, hi)) in [
        ("left", (300.0, 900.0)),
        ("side", (220.0, 900.0)),
        ("sideWide", (280.0, 900.0)),
    ] {
        if let Some(v) = o.get(k) {
            if let Some(n) = v.as_f64() {
                out.insert(k.to_string(), json!(n.clamp(lo, hi) as i64));
            }
        }
    }
    if let Some(Value::Bool(b)) = o.get("rules_ui") {
        out.insert("rules_ui".to_string(), Value::Bool(*b));
    }
    Value::Object(out)
}

/// 默认界面语言：没有保存过语言时按系统语言判断（这里简单地在 Windows 上读系统默认 UI 语言）。
pub fn system_lang() -> &'static str {
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetUserDefaultUILanguage() -> u16;
        }
        // SAFETY：GetUserDefaultUILanguage 不接收参数、只返回 LANGID。
        let id = unsafe { GetUserDefaultUILanguage() };
        if id & 0x3FF == 0x04 {
            return "zh_CN";
        }
        return "en";
    }
    #[allow(unreachable_code)]
    {
        let loc = std::env::var("LANG")
            .or_else(|_| std::env::var("LC_ALL"))
            .unwrap_or_default();
        if loc.to_lowercase().starts_with("zh") {
            "zh_CN"
        } else {
            "en"
        }
    }
}

/// 不依赖外部哈希库的选项指纹：JSON 值按 key 排序后序列化。
fn opts_sig(opts: &Value, mode: &str) -> String {
    let sub = if mode == "pmx" {
        let mut m = Map::new();
        for k in ["fbx", "uemodel", "psk", "xps"] {
            m.insert(k.to_string(), opts.get(k).cloned().unwrap_or(Value::Null));
        }
        m.insert(
            "double_sided".to_string(),
            json!(truthy_opt(
                opts.get("vrm").and_then(|v| v.get("double_sided"))
            )),
        );
        Value::Object(m)
    } else {
        match opts.as_object() {
            Some(o) => Value::Object(
                o.iter()
                    .filter(|(k, _)| !matches!(k.as_str(), "target" | "jobs" | "output"))
                    .map(|(k, v)| (k.clone(), sort_value(v)))
                    .collect(),
            ),
            None => Value::Null,
        }
    };
    serde_json::to_string(&sub).unwrap_or_default()
}

/// 递归把对象里的 key 排序（只为了指纹稳定）。
fn sort_value(v: &Value) -> Value {
    match v {
        Value::Object(o) => {
            let mut keys: Vec<&String> = o.keys().collect();
            keys.sort();
            let mut m = Map::new();
            for k in keys {
                m.insert(k.clone(), sort_value(&o[k]));
            }
            Value::Object(m)
        }
        Value::Array(a) => Value::Array(a.iter().map(sort_value).collect()),
        other => other.clone(),
    }
}

fn public_members(members: &[ExtractedMember]) -> Vec<Value> {
    members
        .iter()
        .map(|m| {
            json!({
                "rel": m.rel,
                "name": m.name,
                "kind": m.kind,
                "size": m.size,
            })
        })
        .collect()
}

/// 没指定成员时挑一个：优先选不小于 1 MB 的第一个，否则最大的。
fn default_member(members: &[ExtractedMember]) -> Option<&ExtractedMember> {
    if members.is_empty() {
        return None;
    }
    if let Some(m) = members.iter().find(|m| m.size >= SMALL_MODEL) {
        return Some(m);
    }
    members.iter().max_by_key(|m| m.size)
}

/// 在成员列表里找：先按 rel / name 精确匹配；`want` 为空时取默认成员。
fn find_member<'a>(
    members: &'a [ExtractedMember],
    want: Option<&str>,
) -> Option<&'a ExtractedMember> {
    match want {
        Some(w) if !w.is_empty() => members.iter().find(|m| m.rel == w || m.name == w).or(None),
        _ => default_member(members),
    }
}

/// 预览结果的公共结构（对应 Python 的 `_pv_res`）。
fn pv_res(url: &str, name: &str, source: &str, member: Option<&str>, model: Option<&str>) -> Value {
    let mut m = Map::new();
    m.insert("url".to_string(), json!(url));
    m.insert("name".to_string(), json!(name));
    m.insert("source".to_string(), json!(source));
    m.insert("kind".to_string(), json!("vrm"));
    if let Some(x) = member {
        m.insert("member".to_string(), json!(x));
    }
    if let Some(x) = model {
        m.insert("model".to_string(), json!(x));
    }
    Value::Object(m)
}

fn str_array(v: Option<&Value>) -> Vec<String> {
    v.and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

fn rules_disabled(opts: &Value) -> Vec<String> {
    let Some(dis) = opts
        .get("rules")
        .and_then(|r| r.get("disabled"))
        .and_then(Value::as_array)
    else {
        return Vec::new();
    };
    dis.iter()
        .filter_map(|x| x.as_str().map(str::to_string))
        .collect()
}

/// 给转换 / 预览的选项注入规则目录（不写回 settings.json）。
fn with_rules_dir(opts: &Value, rules_dir: &Path) -> Value {
    let mut out = opts.clone();
    let dis: Vec<Value> = opts
        .get("rules")
        .and_then(|r| r.get("disabled"))
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    out["rules"] = json!({
        "dir": rules_dir.to_string_lossy(),
        "disabled": dis,
    });
    out
}

impl Backend {
    /// 创建后端：建临时目录、打扫过期预览、读设置 / 调整 / 规则。
    pub fn new(cfg: BackendConfig) -> Arc<Backend> {
        let root_dir = std::path::absolute(&cfg.root_dir).unwrap_or(cfg.root_dir);
        let web_dir = root_dir.join("ui").join("web");
        let viewer_dir = root_dir.join("ui").join("viewer");
        let data_dir = std::path::absolute(&cfg.data_dir).unwrap_or(cfg.data_dir);
        let _ = fs::create_dir_all(&data_dir);
        let tmp_dir = std::env::temp_dir().join(format!("vrmify_preview_{}", util::random_hex(8)));
        let _ = fs::create_dir_all(&tmp_dir);
        sweep_stale_previews();
        let uploads_dir = cfg
            .uploads_dir
            .unwrap_or_else(|| std::env::temp_dir().join("vrmify_uploads"));
        let uploads_dir = std::path::absolute(&uploads_dir).unwrap_or(uploads_dir);
        let _ = fs::create_dir_all(&uploads_dir);
        let settings_path = data_dir.join("settings.json");
        let edits_path = data_dir.join("edits.json");
        let edits_dir = data_dir.join("edits");
        let rules_dir = data_dir.join("rules");
        let app_out = data_dir.join("vrm");

        let (opts, lang, ui) = load_settings(&settings_path);
        let edits = load_edits(&edits_path);

        let backend = Arc::new(Backend {
            root_dir,
            data_dir,
            web_dir,
            viewer_dir,
            tmp_dir,
            uploads_dir,
            native: cfg.native,
            max_upload_bytes: cfg.max_upload_bytes,
            settings_path,
            edits_path,
            edits_dir,
            rules_dir,
            app_out,
            inner: Mutex::new(Inner {
                files: Vec::new(),
                events: Vec::new(),
                logs: Vec::new(),
                seq: 0,
                tokens: HashMap::new(),
                preview_jobs: HashSet::new(),
                extract_order: Vec::new(),
                extract_jobs: HashSet::new(),
                passwords: HashMap::new(),
                busy: false,
                stop_flag: false,
                rules_entries: Vec::new(),
                rules_sig: String::new(),
                rules_ui_flag: cfg.rules_ui,
                opts,
                lang,
                ui,
                edits,
            }),
            notify: Notify::new(),
            log_lock: Mutex::new(()),
            extract_locks: Mutex::new(HashMap::new()),
        });
        {
            let mut g = backend.lock();
            backend.refresh_rules_locked(&mut g);
        }
        backend
    }

    /// 取状态锁；某个后台线程 panic 把锁毒化时也继续使用（日志里已经记录了错误）。
    pub fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// 运行日志文件路径（数据目录下的 `vrmify.log`）。
    pub fn log_file_path(&self) -> PathBuf {
        self.data_dir.join("vrmify.log")
    }

    // ------------------------------------------------------------- 日志 --

    /// 线程安全地追加一条 UTF-8 运行日志；超过 2 MB 时轮转到 `.1`。绝不抛出异常。
    pub fn write_disk_log(&self, msg: &str, tag: Option<&str>) {
        let path = self.log_file_path();
        let level = tag.unwrap_or("info").to_uppercase();
        let stamp = chrono::Local::now().format("%Y-%m-%d %H:%M:%S").to_string();
        let text = msg.to_string();
        let out = if text.contains('\n') {
            let mut lines = text.lines();
            let first = lines.next().unwrap_or("");
            let mut s = format!("{stamp} [{level:<4}] {first}\n");
            for ln in lines {
                s.push_str(&format!("    {ln}\n"));
            }
            s
        } else {
            format!("{stamp} [{level:<4}] {text}\n")
        };
        let _guard = self.log_lock.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(meta) = fs::metadata(&path) {
            if meta.len() >= LOG_MAX_BYTES {
                let mut os = path.as_os_str().to_os_string();
                os.push(".1");
                let backup = PathBuf::from(os);
                let _ = fs::remove_file(&backup);
                let _ = fs::rename(&path, &backup);
            }
        }
        if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&path) {
            let _ = f.write_all(out.as_bytes());
        }
    }

    /// 追加一条日志事件（同时写盘、进日志缓冲）。`en` 为空时用原版日志模板自动翻译。
    pub fn log(&self, msg: &str, tag: Option<&str>, fid: Option<&str>, en: Option<&str>) -> u64 {
        let ts = chrono::Local::now().format("%H:%M:%S").to_string();
        let en_text = en
            .map(str::to_string)
            .or_else(|| vrmify_core::logtext::to_en(msg));
        let mut ev = json!({
            "type": "log",
            "msg": msg,
            "en": en_text,
            "tag": tag,
            "file": fid,
            "ts": ts,
        });
        let seq;
        {
            let mut g = self.lock();
            g.seq += 1;
            seq = g.seq;
            ev["seq"] = json!(seq);
            g.events.push(ev.clone());
            if g.events.len() > 5000 {
                g.events.drain(0..1000);
            }
            g.logs.push(ev);
            if g.logs.len() > 3000 {
                g.logs.drain(0..500);
            }
        }
        self.notify.notify_waiters();
        self.write_disk_log(msg, tag);
        seq
    }

    /// 失败摘要日志：密码错误只记 warn，其它记 err。
    fn log_failure(&self, summary: &str, fid: Option<&str>, pw: Option<&str>) {
        if pw.is_some() {
            self.log(summary, Some("warn"), fid, None);
        } else {
            self.log(summary, Some("err"), fid, None);
        }
    }

    /// 预览阶段的日志回调：加 `[预览] ` 前缀、跳过「输出目录：」。
    fn preview_log(&self, msg: &str, tag: Option<&str>, fid: &str) {
        if msg.starts_with("输出目录：") {
            return;
        }
        let s = if msg.starts_with("[预览] ") {
            msg.to_string()
        } else {
            format!("[预览] {msg}")
        };
        self.log(&s, tag, Some(fid), None);
    }

    /// 推一个事件（自动补 seq）。
    pub fn emit(&self, mut ev: Value) -> u64 {
        let seq = {
            let mut g = self.lock();
            g.seq += 1;
            let s = g.seq;
            if let Some(o) = ev.as_object_mut() {
                o.insert("seq".to_string(), json!(s));
            }
            g.events.push(ev);
            if g.events.len() > 5000 {
                g.events.drain(0..1000);
            }
            s
        };
        self.notify.notify_waiters();
        seq
    }

    /// 取出 `seq > after` 的全部事件（长轮询检查用）。
    pub fn events_after(&self, after: u64) -> Vec<Value> {
        let g = self.lock();
        g.events
            .iter()
            .filter(|e| e.get("seq").and_then(Value::as_u64).unwrap_or(0) > after)
            .cloned()
            .collect()
    }

    // ------------------------------------------------------- 设置 / 调整 --

    fn save_settings_locked(&self, g: &Inner) {
        let _ = fs::create_dir_all(&self.data_dir);
        let v = json!({"v": 2, "lang": g.lang, "opts": g.opts, "ui": g.ui});
        if let Ok(s) = serde_json::to_string_pretty(&v) {
            let _ = fs::write(&self.settings_path, s);
        }
    }

    fn save_edits_locked(&self, g: &Inner) {
        let _ = fs::create_dir_all(&self.data_dir);
        if let Ok(s) = serde_json::to_string_pretty(&g.edits) {
            let _ = fs::write(&self.edits_path, s);
        }
    }

    /// 更新设置：选项、语言、界面栏宽；关掉「只转换人物」时把之前跳过的文件放回待转换。
    pub fn set_options(
        &self,
        opts: Option<&Value>,
        lang: Option<&str>,
        ui: Option<&Value>,
    ) -> Value {
        let mut reopen: Vec<String> = Vec::new();
        {
            let mut g = self.lock();
            if let Some(o) = opts {
                let was = truthy_opt(g.opts.get("vrm").and_then(|v| v.get("avatar_only")));
                g.opts = pipeline::merged(Some(o));
                let now = truthy_opt(g.opts.get("vrm").and_then(|v| v.get("avatar_only")));
                if was && !now {
                    reopen = g
                        .files
                        .iter()
                        .filter(|f| f.status == "skipped")
                        .map(|f| f.id.clone())
                        .collect();
                }
                self.refresh_rules_locked(&mut g);
            }
            if let Some(l) = lang {
                if l == "zh_CN" || l == "en" {
                    g.lang = l.to_string();
                }
            }
            if let Some(u) = ui {
                g.ui = if let Value::Object(new_ui) = u {
                    let mut base = g.ui.as_object().cloned().unwrap_or_default();
                    for (k, v) in new_ui {
                        base.insert(k.clone(), v.clone());
                    }
                    clean_ui(Some(&Value::Object(base)))
                } else {
                    clean_ui(None)
                };
            }
            self.save_settings_locked(&g);
        }
        for fid in reopen {
            self.update(&fid, json!({"status": "pending"}));
        }
        let g = self.lock();
        json!({"opts": g.opts, "lang": g.lang})
    }

    // ------------------------------------------------------------- 规则 --

    fn refresh_rules_locked(&self, g: &mut Inner) {
        let disabled = rules_disabled(&g.opts);
        let entries = vrmify_rules::scan_dir(&self.rules_dir, &disabled);
        g.rules_sig = vrmify_rules::compute_sig(&entries);
        g.rules_entries = entries;
    }

    fn rules_payload_locked(&self, g: &Inner) -> Value {
        let active = g
            .rules_entries
            .iter()
            .filter(|it| it.enabled && it.ok)
            .count();
        let has_custom = !g.rules_entries.is_empty();
        let manual_ui = truthy_opt(g.ui.get("rules_ui"));
        let files: Vec<Value> = g
            .rules_entries
            .iter()
            .map(|it| {
                json!({
                    "file": it.file,
                    "name": it.name,
                    "description": it.description,
                    "enabled": it.enabled,
                    "ok": it.ok,
                    "errors": it.errors,
                    "sections": it.sections,
                    "conditional": it.conditional,
                })
            })
            .collect();
        json!({
            "dir": self.rules_dir.to_string_lossy(),
            "has_custom": has_custom,
            "show_entry": has_custom || g.rules_ui_flag || manual_ui,
            "manual_ui": manual_ui,
            "cli_ui": g.rules_ui_flag,
            "active": active,
            "sig": g.rules_sig,
            "builtin": {"file": "default.json", "version": vrmify_rules::SUPPORTED_VERSION},
            "files": files,
        })
    }

    fn rules_summary_locked(&self, g: &Inner) -> Value {
        let active = g
            .rules_entries
            .iter()
            .filter(|it| it.enabled && it.ok)
            .count();
        let manual_ui = truthy_opt(g.ui.get("rules_ui"));
        let show = !g.rules_entries.is_empty() || g.rules_ui_flag || manual_ui;
        json!({"show": show, "active": active, "sig": g.rules_sig})
    }

    /// `GET /api/rules`
    pub fn rules_info(&self) -> Value {
        let mut g = self.lock();
        self.refresh_rules_locked(&mut g);
        self.rules_payload_locked(&g)
    }

    /// `/api/rules/select`：按文件名黑名单停用规则。
    pub fn rules_select(&self, disabled: &[String]) -> Value {
        let clean: Vec<String> = disabled
            .iter()
            .filter(|x| !x.is_empty())
            .cloned()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let mut g = self.lock();
        if !g.opts.get("rules").map(Value::is_object).unwrap_or(false) {
            g.opts["rules"] = json!({"disabled": []});
        }
        g.opts["rules"]["disabled"] = json!(clean);
        self.save_settings_locked(&g);
        self.refresh_rules_locked(&mut g);
        self.rules_payload_locked(&g)
    }

    /// `/api/rules/reload`
    pub fn rules_reload(&self) -> Value {
        let mut g = self.lock();
        self.refresh_rules_locked(&mut g);
        self.rules_payload_locked(&g)
    }

    /// `/api/rules/open`：确保规则目录存在并用文件管理器打开。
    pub fn rules_open(&self) -> Value {
        let _ = vrmify_rules::ensure_rules_dir(&self.rules_dir);
        let opened = open_dir(&self.rules_dir);
        let mut g = self.lock();
        self.refresh_rules_locked(&mut g);
        let mut res = self.rules_payload_locked(&g);
        res["opened"] = json!(opened);
        res
    }

    /// `/api/rules/import`：校验并导入一份或多份规则 JSON，自动启用并刷新规则签名。
    pub fn rules_import(&self, items: &[Value]) -> Value {
        if items.is_empty() {
            return json!({"error": "未提供规则文件"});
        }
        let _ = vrmify_rules::ensure_rules_dir(&self.rules_dir);
        let mut imported: Vec<String> = Vec::new();
        let mut failed: Vec<Value> = Vec::new();
        for it in items {
            let Some(obj) = it.as_object() else {
                continue;
            };
            let mut raw_name = obj
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .replace('\\', "/");
            raw_name = raw_name.rsplit('/').next().unwrap_or("").trim().to_string();
            if raw_name.to_lowercase().ends_with(".json.disabled") {
                raw_name.truncate(raw_name.len() - ".disabled".len());
            }
            let stem = match raw_name.rfind('.') {
                Some(pos) if pos > 0 => raw_name[..pos].to_string(),
                _ => raw_name.clone(),
            };
            let mut safe_stem = if stem.is_empty() {
                String::new()
            } else {
                util::safe_name(&stem)
            };
            if safe_stem.is_empty() || safe_stem == "_" {
                safe_stem = "custom_rule".to_string();
            }
            let fn_name = format!("{safe_stem}.json");
            let Some(content) = obj.get("content").and_then(Value::as_str) else {
                failed.push(json!({"file": fn_name, "errors": ["文件内容不是有效文本"]}));
                continue;
            };
            if content.len() > 2 * 1024 * 1024 {
                failed.push(json!({"file": fn_name, "errors": ["规则文件超过 2 MB 上限"]}));
                continue;
            }
            let data: Value = match serde_json::from_str(content) {
                Ok(v) => v,
                Err(e) => {
                    failed
                        .push(json!({"file": fn_name, "errors": [format!("JSON 语法错误：{e}")]}));
                    continue;
                }
            };
            let errs = vrmify_rules::validate_overlay(&data);
            if !errs.is_empty() {
                failed.push(json!({"file": fn_name, "errors": errs}));
                continue;
            }
            let dest = self.rules_dir.join(&fn_name);
            if let Err(e) = fs::write(&dest, content.as_bytes()) {
                failed.push(json!({"file": fn_name, "errors": [format!("写入失败：{e}")]}));
                continue;
            }
            imported.push(fn_name);
        }
        let mut g = self.lock();
        if !imported.is_empty() {
            let mut dis = rules_disabled(&g.opts);
            dis.retain(|x| !imported.contains(x));
            if !g.opts.get("rules").map(Value::is_object).unwrap_or(false) {
                g.opts["rules"] = json!({"disabled": []});
            }
            g.opts["rules"]["disabled"] = json!(dis);
            self.save_settings_locked(&g);
        }
        self.refresh_rules_locked(&mut g);
        let mut res = self.rules_payload_locked(&g);
        res["imported"] = json!(imported);
        res["failed"] = json!(failed);
        res
    }

    // ------------------------------------------------------------- 状态 --

    /// `GET /api/state`
    pub fn state(&self) -> Value {
        let mut g = self.lock();
        self.refresh_rules_locked(&mut g);
        let files: Vec<Value> = (0..g.files.len()).map(|i| entry_at(&g, i)).collect();
        let last_seq = g
            .events
            .last()
            .and_then(|e| e.get("seq").and_then(Value::as_u64))
            .unwrap_or(0);
        let rules = self.rules_summary_locked(&g);
        json!({
            "files": files,
            "opts": g.opts,
            "lang": g.lang,
            "busy": g.busy,
            "ui": g.ui,
            "seq": last_seq,
            "logs": g.logs,
            "log_file": self.log_file_path().to_string_lossy(),
            "native": self.native,
            "version": VERSION,
            "features": {
                "pillow": true,
                "auto_jobs": vrmify_core::parallel::auto_jobs(),
                "max_upload_bytes": self.max_upload_bytes,
            },
            "rules": rules,
            "app_out": self.app_out.to_string_lossy(),
            "mode_note": Value::Null,
        })
    }

    /// `_entry`：给前端看的文件条目。
    pub fn entry_for(&self, f: &FileRec, edits: &Value) -> Value {
        let mut m = Map::new();
        m.insert("id".to_string(), json!(f.id));
        m.insert("path".to_string(), json!(f.path.to_string_lossy()));
        m.insert("name".to_string(), json!(f.name));
        m.insert("kind".to_string(), json!(f.kind));
        m.insert("size".to_string(), json!(f.size));
        m.insert("status".to_string(), json!(f.status));
        m.insert("outputs".to_string(), Value::Array(f.outputs.clone()));
        m.insert(
            "error".to_string(),
            f.error.clone().map(Value::String).unwrap_or(Value::Null),
        );
        let error_en = f.error.as_deref().and_then(vrmify_core::logtext::to_en);
        m.insert("error_en".to_string(), json!(error_en));
        m.insert(
            "tuned".to_string(),
            json!(!vrm_edit::is_empty(&user_edits(edits))),
        );
        m.insert(
            "container".to_string(),
            json!(pipeline::CONTAINERS.contains(&f.kind.as_str())),
        );
        if let Some(members) = &f.members {
            m.insert("members".to_string(), Value::Array(members.clone()));
        }
        if let Some(am) = &f.active_member {
            m.insert("active_member".to_string(), json!(am));
        }
        if let Some(np) = &f.need_password {
            m.insert("need_password".to_string(), json!(np));
        }
        Value::Object(m)
    }

    fn edits_for_inner(g: &Inner, f: &FileRec) -> Value {
        g.edits
            .get(util::norm_key(&f.path))
            .cloned()
            .unwrap_or_else(|| json!({}))
    }

    fn convert_edits_inner(&self, g: &Inner, f: &FileRec) -> Value {
        let e = Self::edits_for_inner(g, f);
        if truthy_opt(g.opts.get("vrm").and_then(|v| v.get("auto_thumb"))) {
            e
        } else {
            user_edits(&e)
        }
    }

    /// 更新文件的若干字段并推 file 事件。
    pub fn update(&self, fid: &str, patch: Value) {
        let entry = {
            let mut g = self.lock();
            let Some(idx) = g.files.iter().position(|f| f.id == fid) else {
                return;
            };
            apply_patch(&mut g.files[idx], &patch);
            let edits = Self::edits_for_inner(&g, &g.files[idx]);
            self.entry_for(&g.files[idx], &edits)
        };
        self.emit(json!({"type": "file", "file": entry}));
    }

    // ------------------------------------------------------------- 文件 --

    /// `/api/add`：加文件（文件夹递归展开），已在列表里的路径跳过。返回新 id 列表。
    pub fn add_paths(&self, paths: &[String]) -> Vec<String> {
        let mut added: Vec<(String, Value)> = Vec::new();
        {
            let mut g = self.lock();
            let mut known: HashSet<String> =
                g.files.iter().map(|f| util::norm_key(&f.path)).collect();
            let mut todo: Vec<PathBuf> = Vec::new();
            for p in paths {
                if p.is_empty() {
                    continue;
                }
                let pb = PathBuf::from(p);
                if pb.is_dir() {
                    todo.extend(pipeline::find_inputs(&pb));
                } else {
                    todo.push(pb);
                }
            }
            for p in todo {
                let Some(kind) = pipeline::classify(&p) else {
                    continue;
                };
                let abs = std::path::absolute(&p).unwrap_or(p.clone());
                let key = util::norm_key(&abs);
                if known.contains(&key) || !abs.is_file() {
                    continue;
                }
                known.insert(key);
                let id = util::random_hex(10);
                let size = fs::metadata(&abs).map(|m| m.len()).unwrap_or(0);
                let name = util::file_name(&abs);
                let rec = FileRec {
                    id: id.clone(),
                    path: abs,
                    name,
                    kind: kind.to_string(),
                    size,
                    status: if kind == "vrm" { "preview" } else { "pending" }.to_string(),
                    outputs: Vec::new(),
                    error: None,
                    preview: None,
                    preview_path: None,
                    previews: Vec::new(),
                    preview_want: Value::Null,
                    members: None,
                    active_member: None,
                    need_password: None,
                    extract: None,
                };
                g.files.push(rec);
                let idx = g.files.len() - 1;
                let edits = Self::edits_for_inner(&g, &g.files[idx]);
                let entry = self.entry_for(&g.files[idx], &edits);
                added.push((id, entry));
            }
        }
        for (_, entry) in &added {
            self.emit(json!({"type": "file", "file": entry}));
        }
        added.into_iter().map(|(id, _)| id).collect()
    }

    /// `/api/remove`
    pub fn remove(&self, ids: &[String]) {
        let mut drop_dirs: Vec<PathBuf> = Vec::new();
        {
            let mut g = self.lock();
            let mut removed: Vec<String> = Vec::new();
            g.files.retain(|f| {
                if ids.contains(&f.id) && f.status != "running" {
                    removed.push(f.id.clone());
                    drop_dirs.push(self.tmp_dir.join(&f.id));
                    false
                } else {
                    true
                }
            });
            for id in removed {
                g.passwords.remove(&id);
                g.extract_order.retain(|x| x != &id);
            }
        }
        for d in drop_dirs {
            let _ = fs::remove_dir_all(d);
        }
        self.emit(json!({"type": "files"}));
    }

    /// `/api/clear`
    pub fn clear(&self) {
        let mut drop_dirs: Vec<PathBuf> = Vec::new();
        {
            let mut g = self.lock();
            let mut removed: Vec<String> = Vec::new();
            g.files.retain(|f| {
                if f.status != "running" {
                    removed.push(f.id.clone());
                    drop_dirs.push(self.tmp_dir.join(&f.id));
                    false
                } else {
                    true
                }
            });
            for id in removed {
                g.passwords.remove(&id);
                g.extract_order.retain(|x| x != &id);
            }
        }
        for d in drop_dirs {
            let _ = fs::remove_dir_all(d);
        }
        self.emit(json!({"type": "files"}));
    }

    /// `/api/archive/password`：登记加密压缩包密码（仅存内存，不落盘）。
    pub fn set_password(&self, fid: &str, password: &str, apply_all: bool) -> Value {
        let mut updated: Vec<Value> = Vec::new();
        let mut ids: Vec<String> = Vec::new();
        {
            let mut g = self.lock();
            let Some(idx) = g.files.iter().position(|f| f.id == fid) else {
                return json!({"error": "no such file"});
            };
            let mut targets = vec![idx];
            if apply_all {
                for (i, f) in g.files.iter().enumerate() {
                    if f.id != fid
                        && pipeline::ARCHIVES.contains(&f.kind.as_str())
                        && f.need_password.is_some()
                    {
                        targets.push(i);
                    }
                }
            }
            for i in targets {
                let id = g.files[i].id.clone();
                let old_pw = g.files[i].need_password.clone();
                let old_err_pw =
                    pw_kind_from_str(g.files[i].error.as_deref().unwrap_or("")).is_some();
                if password.is_empty() {
                    g.passwords.remove(&id);
                } else {
                    g.passwords.insert(id.clone(), password.to_string());
                }
                g.files[i].need_password = None;
                if g.files[i].status == "error" && (old_pw.is_some() || old_err_pw) {
                    g.files[i].status = "pending".to_string();
                    g.files[i].error = None;
                }
                ids.push(id);
                let edits = Self::edits_for_inner(&g, &g.files[i]);
                updated.push(self.entry_for(&g.files[i], &edits));
            }
        }
        for e in updated {
            self.emit(json!({"type": "file", "file": e}));
        }
        json!({"ok": true, "ids": ids})
    }

    // --------------------------------------------------------- token / 输出 --

    /// 为登记过的文件生成（或复用）可读 token。
    pub fn token_for(&self, path: &Path) -> String {
        let p = path.to_string_lossy().into_owned();
        let mut g = self.lock();
        if let Some((t, _)) = g.tokens.iter().find(|(_, v)| **v == p) {
            return t.clone();
        }
        let t = util::random_hex(32);
        g.tokens.insert(t.clone(), p);
        t
    }

    /// 按 token 查登记过的文件路径。
    pub fn token_path(&self, token: &str) -> Option<PathBuf> {
        let g = self.lock();
        g.tokens.get(token).map(PathBuf::from)
    }

    /// 文件可读地址：`/file/<token>/<百分号编码的文件名>`。
    pub fn file_url(&self, path: &Path) -> String {
        format!(
            "/file/{}/{}",
            self.token_for(path),
            util::percent_encode(&util::file_name(path))
        )
    }

    /// 输出路径列表 → 前端用的输出条目。
    pub fn outputs(&self, paths: &[PathBuf]) -> Vec<Value> {
        let mut out = Vec::new();
        for p0 in paths {
            let p = std::path::absolute(p0).unwrap_or_else(|_| p0.clone());
            let s = p.to_string_lossy().into_owned();
            let low = s.to_lowercase();
            let name = util::file_name(&p);
            let url = if low.ends_with(".vrm") {
                Some(self.file_url(&p))
            } else {
                None
            };
            out.push(json!({
                "path": s,
                "name": name,
                "kind": pipeline::classify(&p),
                "url": url,
                "previewable": low.ends_with(".vrm") || low.ends_with(".pmx"),
            }));
        }
        out
    }
}

/// 从 `Inner` 里按 id 找文件下标。
fn find_idx(g: &Inner, fid: &str) -> Option<usize> {
    g.files.iter().position(|f| f.id == fid)
}

/// 已持有 `Inner` 锁时登记文件 token 并返回 `/file/...` 地址（不能调用 `Backend::file_url`）。
fn register_token_locked(g: &mut Inner, path: &Path) -> String {
    let p = path.to_string_lossy().into_owned();
    if let Some((t, _)) = g.tokens.iter().find(|(_, v)| **v == p) {
        return format!(
            "/file/{}/{}",
            t,
            util::percent_encode(&util::file_name(path))
        );
    }
    let t = util::random_hex(32);
    g.tokens.insert(t.clone(), p);
    format!(
        "/file/{}/{}",
        t,
        util::percent_encode(&util::file_name(path))
    )
}

/// 根据内部状态生成条目（自动带上编辑状态）。
fn entry_at(g: &Inner, idx: usize) -> Value {
    let f = &g.files[idx];
    let edits = Backend::edits_for_inner(g, f);
    let tuned = !vrm_edit::is_empty(&user_edits(&edits));
    let mut m = Map::new();
    m.insert("id".to_string(), json!(f.id));
    m.insert("path".to_string(), json!(f.path.to_string_lossy()));
    m.insert("name".to_string(), json!(f.name));
    m.insert("kind".to_string(), json!(f.kind));
    m.insert("size".to_string(), json!(f.size));
    m.insert("status".to_string(), json!(f.status));
    m.insert("outputs".to_string(), Value::Array(f.outputs.clone()));
    m.insert(
        "error".to_string(),
        f.error.clone().map(Value::String).unwrap_or(Value::Null),
    );
    let error_en = f.error.as_deref().and_then(vrmify_core::logtext::to_en);
    m.insert("error_en".to_string(), json!(error_en));
    m.insert("tuned".to_string(), json!(tuned));
    m.insert(
        "container".to_string(),
        json!(pipeline::CONTAINERS.contains(&f.kind.as_str())),
    );
    if let Some(members) = &f.members {
        m.insert("members".to_string(), Value::Array(members.clone()));
    }
    if let Some(am) = &f.active_member {
        m.insert("active_member".to_string(), json!(am));
    }
    if let Some(np) = &f.need_password {
        m.insert("need_password".to_string(), json!(np));
    }
    Value::Object(m)
}

/// 把 `update` 的补丁写到文件记录上。
fn apply_patch(f: &mut FileRec, patch: &Value) {
    let Some(o) = patch.as_object() else {
        return;
    };
    for (k, v) in o {
        match k.as_str() {
            "status" => {
                if let Some(s) = v.as_str() {
                    f.status = s.to_string();
                }
            }
            "error" => f.error = v.as_str().map(str::to_string),
            "outputs" => {
                if let Some(a) = v.as_array() {
                    f.outputs = a.clone();
                }
            }
            "need_password" => f.need_password = v.as_str().map(str::to_string),
            "members" => {
                if let Some(a) = v.as_array() {
                    f.members = Some(a.clone());
                } else if v.is_null() {
                    f.members = None;
                }
            }
            "active_member" => f.active_member = v.as_str().map(str::to_string),
            "preview" => f.preview = v.as_str().map(str::to_string),
            "preview_path" => f.preview_path = v.as_str().map(str::to_string),
            _ => {}
        }
    }
}

/// 读设置文件（缺的键用默认值补齐，兼容旧版 v1 的默认输出位置）。
fn load_settings(path: &Path) -> (Value, String, Value) {
    let s: Value = fs::read_to_string(path)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_else(|| json!({}));
    let lang = match s.get("lang").and_then(Value::as_str) {
        Some(l) if l == "zh_CN" || l == "en" => l.to_string(),
        _ => system_lang().to_string(),
    };
    let mut opts = pipeline::merged(s.get("opts"));
    let old_default = json!({"mode": "beside", "folder": "", "subfolder": true});
    let saved_out = s.get("opts").and_then(|o| o.get("output"));
    let v = s.get("v").and_then(Value::as_i64).unwrap_or(1);
    if v < 2 && (saved_out.is_none() || saved_out == Some(&old_default)) {
        opts["output"]["mode"] = json!("app");
    }
    let ui = clean_ui(s.get("ui"));
    (opts, lang, ui)
}

/// 读调整文件（不是对象时当作空）。
fn load_edits(path: &Path) -> Value {
    let d: Value = fs::read_to_string(path)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_else(|| json!({}));
    if d.is_object() {
        d
    } else {
        json!({})
    }
}

/// 删掉一天以前遗留的预览临时目录（程序崩溃后可能留在系统临时目录里）。
fn sweep_stale_previews() {
    let root = std::env::temp_dir();
    let now = SystemTime::now();
    let Ok(rd) = fs::read_dir(&root) else {
        return;
    };
    for ent in rd.flatten() {
        let name = ent.file_name().to_string_lossy().into_owned();
        if !(name.starts_with("vrmify_") || name.starts_with("model2vrm_")) {
            continue;
        }
        let p = ent.path();
        if !p.is_dir() || name == "vrmify_uploads" {
            continue;
        }
        let mut newest = fs::metadata(&p)
            .and_then(|m| m.modified())
            .unwrap_or(UNIX_EPOCH);
        if let Ok(children) = fs::read_dir(&p) {
            for c in children.flatten() {
                if let Ok(m) = fs::metadata(c.path()).and_then(|m| m.modified()) {
                    if m > newest {
                        newest = m;
                    }
                }
            }
        }
        let age = now.duration_since(newest).unwrap_or(Duration::ZERO);
        if age.as_secs() > 86400 {
            let _ = fs::remove_dir_all(&p);
        }
    }
}

/// 打开系统文件管理器直接显示目录（`rules/open`、日志打开用）。
fn open_dir(path: &Path) -> bool {
    if !path.is_dir() {
        return false;
    }
    #[cfg(windows)]
    {
        std::process::Command::new("explorer")
            .arg(path)
            .spawn()
            .is_ok()
    }
    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("open").arg(path).spawn().is_ok()
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        std::process::Command::new("xdg-open")
            .arg(path)
            .spawn()
            .is_ok()
    }
}

/// 在文件管理器里定位某个文件（`/api/open` 用）。
pub fn reveal(path: &Path) -> bool {
    if path.as_os_str().is_empty() || !path.exists() {
        return false;
    }
    #[cfg(windows)]
    {
        let norm = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
        std::process::Command::new("explorer")
            .arg("/select,")
            .arg(norm)
            .spawn()
            .is_ok()
    }
    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("open")
            .arg("-R")
            .arg(path)
            .spawn()
            .is_ok()
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let target = if path.is_dir() {
            path.to_path_buf()
        } else {
            path.parent()
                .map(Path::to_path_buf)
                .unwrap_or_else(|| path.to_path_buf())
        };
        std::process::Command::new("xdg-open")
            .arg(target)
            .spawn()
            .is_ok()
    }
}

// ================================================================ 转换任务 ==

impl Backend {
    /// `/api/convert`：开始转换。`ids` 为空 / None 表示全部待转的。
    pub fn convert(self: &Arc<Self>, ids: Option<&[String]>) -> bool {
        let (todo, opts) = {
            let mut g = self.lock();
            if g.busy {
                return false;
            }
            let filter = ids.filter(|v| !v.is_empty());
            let mut cand: Vec<String> = Vec::new();
            for f in &g.files {
                if let Some(ids) = filter {
                    if !ids.contains(&f.id) {
                        continue;
                    }
                }
                if !pipeline::CONVERTIBLE.contains(&f.kind.as_str()) || f.status == "running" {
                    continue;
                }
                cand.push(f.id.clone());
            }
            let mut todo: Vec<String> = cand
                .iter()
                .filter(|id| {
                    g.files
                        .iter()
                        .find(|f| &&f.id == id)
                        .map(|f| f.status == "pending" || f.status == "error")
                        .unwrap_or(false)
                })
                .cloned()
                .collect();
            if todo.is_empty() {
                todo = cand;
            }
            if todo.is_empty() {
                return false;
            }
            g.busy = true;
            g.stop_flag = false;
            self.refresh_rules_locked(&mut g);
            let mut opts = g.opts.clone();
            if !opts.get("output").map(Value::is_object).unwrap_or(false) {
                opts["output"] = json!({});
            }
            opts["output"]["app_folder"] = json!(self.app_out.to_string_lossy());
            let opts = with_rules_dir(&opts, &self.rules_dir);
            (todo, opts)
        };
        let b = self.clone();
        std::thread::spawn(move || b.run_conversion(todo, opts));
        true
    }

    fn stop_requested(&self) -> bool {
        self.lock().stop_flag
    }

    fn is_uploaded(&self, path: &Path) -> bool {
        let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
        abs.starts_with(&self.uploads_dir)
    }

    /// 转换线程体：按列表顺序逐个转换（逐文件进度、日志、错误互不影响）。
    fn run_conversion(self: &Arc<Self>, ids: Vec<String>, opts: Value) {
        let total = ids.len();
        self.emit(json!({"type": "busy", "busy": true, "total": total}));
        let mut todo: Vec<(
            String,
            PathBuf,
            String,
            Value,
            Value,
            Option<String>,
            Option<Extracted>,
            u64,
        )> = Vec::new();
        {
            let mut g = self.lock();
            for fid in &ids {
                let Some(idx) = find_idx(&g, fid) else {
                    continue;
                };
                let path = g.files[idx].path.clone();
                let name = g.files[idx].name.clone();
                let size = g.files[idx].size;
                let pwd = g.passwords.get(fid).cloned();
                let kind = g.files[idx].kind.clone();
                let ext = if pipeline::CONTAINERS.contains(&kind.as_str()) {
                    valid_extract_locked(&mut g, fid).map(|c| Extracted {
                        dir: c.dir,
                        members: c.members,
                    })
                } else {
                    None
                };
                let edits = {
                    let f = &g.files[idx];
                    self.convert_edits_inner(&g, f)
                };
                let mut fopts = opts.clone();
                if fopts
                    .get("output")
                    .and_then(|o| o.get("mode"))
                    .and_then(Value::as_str)
                    == Some("beside")
                    && self.is_uploaded(&path)
                {
                    fopts["output"]["mode"] = json!("app");
                }
                todo.push((fid.clone(), path, name, edits, fopts, pwd, ext, size));
            }
        }
        let total = todo.len();
        let memories: Vec<f64> = todo
            .iter()
            .map(|t| pipeline::memory_estimate(&t.1))
            .collect();
        let jobs = vrmify_core::parallel::jobs_for(
            total,
            opts.get("jobs").and_then(Value::as_i64).unwrap_or(0),
            Some(&memories),
        );
        struct ConvProgress {
            done: usize,
            failed: usize,
            skipped: usize,
            finished: usize,
            running: HashMap<String, String>,
            started_at: HashMap<String, Instant>,
        }
        let state = Mutex::new(ConvProgress {
            done: 0,
            failed: 0,
            skipped: 0,
            finished: 0,
            running: HashMap::new(),
            started_at: HashMap::new(),
        });
        let names: HashMap<String, String> =
            todo.iter().map(|t| (t.0.clone(), t.2.clone())).collect();
        if total > 0 {
            self.log(
                &format!("开始转换（{total} 个文件）"),
                Some("run"),
                None,
                None,
            );
        }
        if jobs > 1 {
            self.log(
                &format!("并行转换 {jobs} 个文件（共 {total} 个）"),
                Some("info"),
                None,
                None,
            );
        }
        // Task 的结果保留 PipelineError，以便 done 回调像顺序路径一样识别压缩包密码错误；
        // 外层 TaskFailure 只用于工作线程 panic 的兜底。
        let mut tasks: Vec<
            vrmify_core::parallel::Task<'_, String, Result<Vec<PathBuf>, pipeline::PipelineError>>,
        > = Vec::with_capacity(total);
        for (fid, path, _name, edits, fopts, pwd, ext, size) in todo {
            tasks.push(vrmify_core::parallel::Task::new(
                fid.clone(),
                if jobs > 1 { size as f64 } else { 1.0 },
                move |sink| {
                    let mut logger = Logger::new(sink);
                    Ok(pipeline::convert_file(
                        &path,
                        Some(&fopts),
                        &mut logger,
                        None,
                        Some(&edits),
                        pwd.as_deref(),
                        ext.as_ref(),
                    ))
                },
            ));
        }
        let _results = vrmify_core::parallel::run(
            tasks,
            jobs,
            |fid: &String, msg: &str, tag: Option<&str>| {
                self.log(msg, tag, Some(fid.as_str()), None);
            },
            Some(&mut |fid: &String| {
                {
                    let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
                    s.running
                        .insert(fid.clone(), names.get(fid).cloned().unwrap_or_default());
                    s.started_at.insert(fid.clone(), Instant::now());
                }
                self.update(
                    fid,
                    json!({"status": "running", "error": null, "need_password": null}),
                );
                let s = state.lock().unwrap_or_else(|e| e.into_inner());
                self.emit(json!({
                    "type": "progress", "index": s.finished, "total": total,
                    "name": s.running.values().cloned().collect::<Vec<_>>().join("、"),
                }));
            }),
            Some(&mut |fid: &String,
                       res: &Result<
                Result<Vec<PathBuf>, pipeline::PipelineError>,
                vrmify_core::parallel::TaskFailure,
            >| {
                let elapsed = {
                    let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
                    s.running.remove(fid);
                    s.finished += 1;
                    s.started_at
                        .remove(fid)
                        .map(|t| t.elapsed().as_secs_f64())
                        .unwrap_or(0.0)
                };
                match res {
                    Ok(Ok(paths)) if !paths.is_empty() => {
                        let outputs = self.outputs(paths);
                        self.update(
                            fid,
                            json!({"status": "done", "outputs": outputs, "need_password": null}),
                        );
                        self.log(
                            &format!("完成，用时 {elapsed:.1} 秒"),
                            Some("ok"),
                            Some(fid.as_str()),
                            None,
                        );
                        state.lock().unwrap_or_else(|e| e.into_inner()).done += 1;
                    }
                    Ok(Ok(_)) => {
                        self.update(
                            fid,
                            json!({"status": "skipped", "outputs": [], "need_password": null}),
                        );
                        state.lock().unwrap_or_else(|e| e.into_inner()).skipped += 1;
                    }
                    Ok(Err(e)) => {
                        let pw = pw_kind_from_error(e).map(str::to_string);
                        if pw.as_deref() == Some("wrong") {
                            self.lock().passwords.remove(fid);
                        }
                        let summary = e.to_string();
                        self.log_failure(&summary, Some(fid.as_str()), pw.as_deref());
                        self.update(
                            fid,
                            json!({"status": "error", "error": summary, "need_password": pw}),
                        );
                        state.lock().unwrap_or_else(|e| e.into_inner()).failed += 1;
                    }
                    Err(f) => {
                        let summary = f.summary.clone();
                        self.log_failure(&summary, Some(fid.as_str()), None);
                        self.update(
                            fid,
                            json!({"status": "error", "error": summary, "need_password": null}),
                        );
                        state.lock().unwrap_or_else(|e| e.into_inner()).failed += 1;
                    }
                }
                let s = state.lock().unwrap_or_else(|e| e.into_inner());
                self.emit(json!({
                    "type": "progress", "index": s.finished, "total": total,
                    "name": s.running.values().cloned().collect::<Vec<_>>().join("、"),
                }));
            }),
            Some(&|| self.stop_requested()),
        );
        let (st_done, failed, skipped, finished) = {
            let s = state.lock().unwrap_or_else(|e| e.into_inner());
            (s.done, s.failed, s.skipped, s.finished)
        };
        if finished < total {
            self.log(
                &format!("已停止，{} 个文件未转换", total - finished),
                Some("warn"),
                None,
                None,
            );
        }
        self.lock().busy = false;
        self.emit(json!({
            "type": "busy",
            "busy": false,
            "done": st_done,
            "failed": failed,
            "skipped": skipped,
        }));
    }

    /// `/api/stop`：当前文件转完后停止，还没开始的跳过。
    pub fn stop(&self) {
        self.lock().stop_flag = true;
    }
}

// ================================================================ 预览 ==

/// 判断容器的解压缓存是否还有效；有效时刷新 LRU 顺序并返回缓存的拷贝。
fn valid_extract_locked(g: &mut Inner, fid: &str) -> Option<ExtractCache> {
    let idx = find_idx(g, fid)?;
    let ext = g.files[idx].extract.clone()?;
    if !ext.dir.is_dir() {
        return None;
    }
    if mtime_ms(&g.files[idx].path) != ext.mtime_ms {
        return None;
    }
    g.extract_order.retain(|x| x != fid);
    g.extract_order.push(fid.to_string());
    Some(ext)
}

fn keep_limit_for(member_count: usize) -> usize {
    PREVIEW_KEEP.max(member_count.min(8))
}

/// 预览入口（对应 Python `Backend.preview`）。
pub fn preview_locked(
    b: &Arc<Backend>,
    g: &mut Inner,
    fid: &str,
    output: Option<usize>,
    member: Option<&str>,
    force_temp: bool,
) -> Value {
    let Some(idx0) = find_idx(g, fid) else {
        return json!({"error": "no such file"});
    };
    if g.files[idx0].kind == "vrm" {
        let path = g.files[idx0].path.clone();
        let name = g.files[idx0].name.clone();
        // 这里已经持有 g 锁，不能调用 b.file_url()/b.outputs()（会再次加锁）。
        let url = register_token_locked(g, &path);
        return pv_res(
            &url,
            &name,
            "output",
            None,
            Some(&vrm_edit::model_key(&path)),
        );
    }
    b.refresh_rules_locked(g);
    let want_pmx = g.opts.get("target").and_then(Value::as_str) == Some("pmx");
    let mut opts = g.opts.clone();
    opts["target"] = json!(if want_pmx { "pmx" } else { "vrm" });
    if want_pmx {
        // 「只转 PMX」：直接生成忠实于源文件的预览 GLB（不套 VRM 修正）。
        let f = &g.files[idx0];
        if f.kind == "pmx" {
            let src = f.path.clone();
            let name = f.name.clone();
            let model = vrmify_core::vrm_edit::model_key(&src);
            let dir = b.tmp_dir.join("pmx_previews");
            if let Err(e) = std::fs::create_dir_all(&dir) {
                return json!({"error": format!("无法创建预览目录：{e}")});
            }
            let glb_path = dir.join(format!("{model}.glb"));
            let mut log = vrmify_core::logging::Logger::none();
            // 与 Python 服务端一致：预览也按机器可用线程并行预读贴图。
            let preview_opts = vrmify_core::pmx_preview::PreviewOptions {
                threads: vrmify_core::parallel::threads(),
                ..Default::default()
            };
            return match vrmify_core::pmx_preview::build_glb(
                Some(&src),
                &glb_path,
                None,
                None,
                &mut log,
                &preview_opts,
            ) {
                Ok(_) => {
                    let url = register_token_locked(g, &glb_path);
                    g.files[idx0].preview = Some(url.clone());
                    json!({
                        "url": url,
                        "name": name,
                        "source": "preview",
                        "kind": "pmx",
                        "model": model,
                    })
                }
                Err(e) => json!({"error": format!("PMX 预览失败：{e}")}),
            };
        }
        // 压缩包成员或非 PMX 源文件：先解压/转 PMX，再在后台生成直通 GLB。
        let req_member: Option<String> = member.filter(|m| !m.is_empty()).map(str::to_string);
        let token = format!(
            "extract|pmx|{fid}|{}|{}|{}|{}",
            req_member.clone().unwrap_or_default(),
            opts_sig(&opts, "pmx"),
            g.rules_sig,
            force_temp
        );
        if g.preview_jobs.contains(&token) {
            return json!({"pending": true});
        }
        g.preview_jobs.insert(token.clone());
        g.files[idx0].preview_want = json!(token.clone());
        let b2 = b.clone();
        let fid2 = fid.to_string();
        let opts2 = opts.clone();
        let token2 = token.clone();
        std::thread::spawn(move || {
            run_pmx_preview_job(
                &b2,
                &fid2,
                &token2,
                req_member.as_deref(),
                &opts2,
                force_temp,
            )
        });
        return json!({"pending": true});
    }
    let kind = g.files[idx0].kind.clone();
    let is_container = pipeline::CONTAINERS.contains(&kind.as_str());
    let mut req_member: Option<String> = member.filter(|m| !m.is_empty()).map(str::to_string);
    if let Some(out_i) = output {
        let outs = g.files[idx0].outputs.clone();
        if out_i >= outs.len()
            || !outs[out_i]
                .get("previewable")
                .and_then(Value::as_bool)
                .unwrap_or(false)
        {
            return json!({"error": "not previewable"});
        }
        let o = &outs[out_i];
        let opath = PathBuf::from(o["path"].as_str().unwrap_or(""));
        let m_key = vrm_edit::model_key(&opath);
        let matched_rel = g.files[idx0].members.as_ref().and_then(|ms| {
            ms.iter()
                .find(|m| m.get("name").and_then(Value::as_str) == Some(m_key.as_str()))
                .and_then(|m| m.get("rel").and_then(Value::as_str).map(str::to_string))
        });
        if let Some(rel) = &matched_rel {
            g.files[idx0].active_member = Some(rel.clone());
        }
        let has_url = o.get("url").map(Value::is_string).unwrap_or(false);
        if has_url && !force_temp {
            g.files[idx0].preview_want = json!(["output", o["path"].clone()]);
            return pv_res(
                o["url"].as_str().unwrap_or(""),
                o["name"].as_str().unwrap_or(""),
                "output",
                matched_rel.as_deref(),
                Some(&m_key),
            );
        }
        req_member = Some(matched_rel.unwrap_or_else(|| m_key.clone()));
        if !is_container {
            // 强制重生成或旧输出没有可用 URL：从源文件（或最后一份 PMX 输出）重转
            let src = if !force_temp {
                last_existing_pmx_output(&g.files[idx0].outputs)
            } else {
                None
            }
            .unwrap_or_else(|| g.files[idx0].path.clone());
            return start_vrm_preview_locked(b, g, fid, &src, &opts, None, None);
        }
    }
    if is_container {
        if valid_extract_locked(g, fid).is_some() {
            let want = req_member
                .clone()
                .or_else(|| g.files[idx0].active_member.clone());
            return resolve_container_member_locked(
                b,
                g,
                fid,
                want.as_deref(),
                &opts,
                force_temp,
                None,
            );
        }
        if output.is_none() && !force_temp {
            // 尚未解压：先看有没有已经转好的 VRM 输出
            let outs = g.files[idx0].outputs.clone();
            let vrms: Vec<&Value> = outs
                .iter()
                .filter(|o| o.get("url").and_then(Value::as_str).is_some())
                .collect();
            if !vrms.is_empty() {
                let want = req_member
                    .clone()
                    .or_else(|| g.files[idx0].active_member.clone());
                let members = g.files[idx0].members.clone().unwrap_or_default();
                let matched_m = want.as_deref().and_then(|w| {
                    members
                        .iter()
                        .find(|m| m["rel"].as_str() == Some(w) || m["name"].as_str() == Some(w))
                        .cloned()
                });
                let pick: Option<Value> = if let Some(m) = &matched_m {
                    vrms.iter()
                        .find(|o| {
                            vrm_edit::model_key(Path::new(o["path"].as_str().unwrap_or("")))
                                == m["name"].as_str().unwrap_or("")
                        })
                        .map(|o| (*o).clone())
                } else if let Some(w) = &req_member {
                    vrms.iter()
                        .find(|o| {
                            vrm_edit::model_key(Path::new(o["path"].as_str().unwrap_or(""))) == *w
                        })
                        .map(|o| (*o).clone())
                } else {
                    vrms.first().map(|o| (*o).clone())
                };
                if let Some(pick) = pick {
                    let mk = vrm_edit::model_key(Path::new(pick["path"].as_str().unwrap_or("")));
                    let mm = matched_m.or_else(|| {
                        members
                            .iter()
                            .find(|m| m["name"].as_str() == Some(mk.as_str()))
                            .cloned()
                    });
                    if let Some(m) = &mm {
                        g.files[idx0].active_member = m["rel"].as_str().map(str::to_string);
                    }
                    g.files[idx0].preview_want = json!(["output", pick["path"].clone()]);
                    return pv_res(
                        pick["url"].as_str().unwrap_or(""),
                        pick["name"].as_str().unwrap_or(""),
                        "output",
                        mm.as_ref().and_then(|m| m["rel"].as_str()),
                        Some(&mk),
                    );
                }
            }
        }
        // 后台解压 + 预览（同一个解压请求只跑一次）
        let token = format!(
            "extract|vrm|{fid}|{}|{}|{}|{}",
            req_member.clone().unwrap_or_default(),
            opts_sig(&opts, "vrm"),
            g.rules_sig,
            force_temp
        );
        if g.preview_jobs.contains(&token) {
            return json!({"pending": true});
        }
        g.preview_jobs.insert(token.clone());
        g.files[idx0].preview_want = json!(token.clone());
        let b2 = b.clone();
        let fid2 = fid.to_string();
        let opts2 = opts.clone();
        let req2 = req_member.clone();
        let token2 = token.clone();
        std::thread::spawn(move || {
            run_container_preview(&b2, &fid2, &token2, req2.as_deref(), &opts2, force_temp)
        });
        return json!({"pending": true});
    }
    // 单文件非容器
    if !force_temp {
        let outs = g.files[idx0].outputs.clone();
        if let Some(o) = outs
            .iter()
            .rev()
            .find(|o| o.get("url").and_then(Value::as_str).is_some())
        {
            let mk = vrm_edit::model_key(Path::new(o["path"].as_str().unwrap_or("")));
            g.files[idx0].preview_want = json!(["output", o["path"].clone()]);
            return pv_res(
                o["url"].as_str().unwrap_or(""),
                o["name"].as_str().unwrap_or(""),
                "output",
                None,
                Some(&mk),
            );
        }
    }
    let src = if !force_temp {
        last_existing_pmx_output(&g.files[idx0].outputs)
    } else {
        None
    }
    .unwrap_or_else(|| g.files[idx0].path.clone());
    start_vrm_preview_locked(b, g, fid, &src, &opts, None, None)
}

/// 已存在的最后一份 PMX 输出（预览非 VRM 源文件时优先拿它当输入）。
fn last_existing_pmx_output(outs: &[Value]) -> Option<PathBuf> {
    outs.iter()
        .rev()
        .find(|o| {
            o.get("kind").and_then(Value::as_str) == Some("pmx")
                && o.get("path")
                    .and_then(Value::as_str)
                    .map(|p| Path::new(p).is_file())
                    .unwrap_or(false)
        })
        .and_then(|o| o["path"].as_str())
        .map(PathBuf::from)
}

/// 开始临时 VRM 预览。需在锁内调用；线程在函数内起好。
fn start_vrm_preview_locked(
    b: &Arc<Backend>,
    g: &mut Inner,
    fid: &str,
    src: &Path,
    opts: &Value,
    member: Option<&ExtractedMember>,
    keep_limit: Option<usize>,
) -> Value {
    let Some(idx) = find_idx(g, fid) else {
        return json!({"error": "no such file"});
    };
    let member_rel = member.map(|m| m.rel.clone());
    let key = {
        let base = format!(
            "vrm|{}|{}|{}|{}",
            util::norm_key(src),
            mtime_secs(src),
            opts_sig(opts, "vrm"),
            g.rules_sig
        );
        match &member_rel {
            Some(r) => format!("{base}|{r}"),
            None => base,
        }
    };
    g.files[idx].preview_want = json!(key.clone());
    if let Some(pos) = g.files[idx]
        .previews
        .iter()
        .position(|p| p.key == key && p.vrm.is_file())
    {
        let entry = g.files[idx].previews.remove(pos);
        g.files[idx].previews.push(entry.clone());
        g.files[idx].preview = Some(entry.url.clone());
        g.files[idx].preview_path = Some(entry.vrm.to_string_lossy().into_owned());
        let model = member
            .map(|m| m.name.clone())
            .unwrap_or_else(|| vrm_edit::model_key(&entry.vrm));
        let name = util::file_name(&entry.vrm);
        return pv_res(
            &entry.url,
            &name,
            "preview",
            member_rel.as_deref(),
            Some(&model),
        );
    }
    if g.preview_jobs.contains(&key) {
        return json!({"pending": true});
    }
    g.preview_jobs.insert(key.clone());
    let out_dir = b.tmp_dir.join(fid).join(util::hash_hex(&key, 10));
    let b2 = b.clone();
    let fid2 = fid.to_string();
    let key2 = key.clone();
    let opts2 = opts.clone();
    let src2 = src.to_path_buf();
    let member2 = member.cloned();
    let out2 = out_dir.clone();
    std::thread::spawn(move || {
        run_vrm_preview(
            &b2,
            &fid2,
            &key2,
            &opts2,
            &out2,
            &src2,
            member2.as_ref(),
            keep_limit,
        )
    });
    json!({"pending": true})
}

/// 解压缓存已就绪时，解析要预览的容器成员。
fn resolve_container_member_locked(
    b: &Arc<Backend>,
    g: &mut Inner,
    fid: &str,
    want: Option<&str>,
    opts: &Value,
    force_temp: bool,
    keep_limit: Option<usize>,
) -> Value {
    let Some(idx) = find_idx(g, fid) else {
        return json!({"error": "no such file"});
    };
    let Some(ext) = g.files[idx].extract.clone() else {
        return json!({"error": "file not found"});
    };
    let members = &ext.members;
    let want_eff = want
        .filter(|m| !m.is_empty())
        .map(str::to_string)
        .or_else(|| g.files[idx].active_member.clone());
    let Some(m) = find_member(members, want_eff.as_deref()).cloned() else {
        if want_eff.is_some() {
            return json!({"error": "file not found"});
        }
        return json!({"error": "file not found"});
    };
    g.files[idx].active_member = Some(m.rel.clone());
    let keep = keep_limit.unwrap_or_else(|| keep_limit_for(members.len()));
    if !force_temp {
        let out = g.files[idx].outputs.iter().find(|o| {
            o.get("url").and_then(Value::as_str).is_some()
                && vrm_edit::model_key(Path::new(o["path"].as_str().unwrap_or(""))) == m.name
        });
        if let Some(o) = out.cloned() {
            g.files[idx].preview_want = json!(["output", o["path"].clone()]);
            return pv_res(
                o["url"].as_str().unwrap_or(""),
                o["name"].as_str().unwrap_or(""),
                "output",
                Some(&m.rel),
                Some(&m.name),
            );
        }
    }
    let src = g.files[idx].path.clone();
    start_vrm_preview_locked(b, g, fid, &src, opts, Some(&m), Some(keep))
}

/// 后台线程：生成单个文件或单个容器成员的临时 VRM 并更新缓存 / 推事件。
#[allow(clippy::too_many_arguments)]
fn run_vrm_preview(
    b: &Arc<Backend>,
    fid: &str,
    key: &str,
    opts: &Value,
    out_dir: &Path,
    src: &Path,
    member: Option<&ExtractedMember>,
    keep_limit: Option<usize>,
) {
    b.emit(json!({"type": "preview_busy", "file": fid}));
    let _ = fs::create_dir_all(out_dir);
    let (exists, edits) = {
        let g = b.lock();
        (
            find_idx(&g, fid).is_some(),
            find_idx(&g, fid)
                .map(|i| Backend::edits_for_inner(&g, &g.files[i]))
                .unwrap_or_else(|| json!({})),
        )
    };
    if !exists {
        let _ = fs::remove_dir_all(out_dir);
        b.lock().preview_jobs.remove(key);
        return;
    }
    let mut run_opts = opts.clone();
    let mut res = {
        let mut logf = |msg: &str, tag: Option<&str>| b.preview_log(msg, tag, fid);
        let mut logger = Logger::new(&mut logf);
        match member {
            Some(m) => {
                pipeline::convert_member(m, out_dir, Some(&run_opts), &mut logger, Some(&edits))
            }
            None => pipeline::convert_file(
                src,
                Some(&run_opts),
                &mut logger,
                Some(out_dir),
                Some(&edits),
                None,
                None,
            ),
        }
    };
    if let Ok(paths) = &res {
        if paths.is_empty() && truthy_opt(run_opts.get("vrm").and_then(|v| v.get("avatar_only"))) {
            b.log(
                "预览：未找到人物模型，忽略「只转换人物」生成预览",
                Some("info"),
                Some(fid),
                None,
            );
            run_opts["vrm"]["avatar_only"] = json!(false);
            res = {
                let mut logf = |msg: &str, tag: Option<&str>| b.preview_log(msg, tag, fid);
                let mut logger = Logger::new(&mut logf);
                match member {
                    Some(m) => pipeline::convert_member(
                        m,
                        out_dir,
                        Some(&run_opts),
                        &mut logger,
                        Some(&edits),
                    ),
                    None => pipeline::convert_file(
                        src,
                        Some(&run_opts),
                        &mut logger,
                        Some(out_dir),
                        Some(&edits),
                        None,
                        None,
                    ),
                }
            };
        }
    }
    match res {
        Ok(paths) => {
            let vrm = paths.iter().rev().find(|p| {
                p.extension()
                    .map(|e| e.eq_ignore_ascii_case("vrm"))
                    .unwrap_or(false)
            });
            let Some(vrm) = vrm.cloned() else {
                let msg = "没有生成 VRM 文件".to_string();
                b.log_failure(&format!("[预览] {msg}"), Some(fid), None);
                finish_preview_error(b, fid, key, msg, None);
                return;
            };
            let url = b.file_url(&vrm);
            let name = util::file_name(&vrm);
            let model = member
                .map(|m| m.name.clone())
                .unwrap_or_else(|| vrm_edit::model_key(&vrm));
            let member_rel = member.map(|m| m.rel.clone());
            let mut evict: Vec<PathBuf> = Vec::new();
            let mut ev: Option<Value> = None;
            let mut gone = false;
            {
                let mut g = b.lock();
                g.preview_jobs.remove(key);
                if let Some(idx) = find_idx(&g, fid) {
                    let limit = keep_limit.unwrap_or(PREVIEW_KEEP);
                    g.files[idx].previews.retain(|p| p.key != key);
                    g.files[idx].previews.push(PreviewEntry {
                        key: key.to_string(),
                        url: url.clone(),
                        vrm: vrm.clone(),
                        out_dir: out_dir.to_path_buf(),
                        forced: false,
                        display_name: name.clone(),
                    });
                    while g.files[idx].previews.len() > limit {
                        let old = g.files[idx].previews.remove(0);
                        if old.out_dir != out_dir {
                            evict.push(old.out_dir);
                        }
                    }
                    let show = g.files[idx].preview_want.as_str() == Some(key);
                    if show {
                        g.files[idx].preview = Some(url.clone());
                        g.files[idx].preview_path = Some(vrm.to_string_lossy().into_owned());
                        ev = Some(json!({
                            "type": "preview",
                            "file": fid,
                            "url": url,
                            "name": name,
                            "source": "preview",
                            "kind": "vrm",
                            "member": member_rel,
                            "model": model,
                        }));
                    }
                } else {
                    gone = true;
                }
            }
            for d in evict {
                let _ = fs::remove_dir_all(d);
            }
            if gone {
                let _ = fs::remove_dir_all(out_dir);
                return;
            }
            if let Some(e) = ev {
                b.emit(e);
            }
        }
        Err(e) => {
            let pw = pw_kind_from_error(&e).map(str::to_string);
            let msg = format!("[预览] {e}");
            b.log_failure(&msg, Some(fid), pw.as_deref());
            finish_preview_error(b, fid, key, e.to_string(), pw);
        }
    }
}

/// 预览失败：清掉任务标记、推一条带 error（和可选 need_password）的 preview 事件。
fn finish_preview_error(b: &Arc<Backend>, fid: &str, key: &str, err: String, pw: Option<String>) {
    b.lock().preview_jobs.remove(key);
    let err_en = vrmify_core::logtext::to_en(&err);
    let mut ev = json!({
        "type": "preview",
        "file": fid,
        "error": err,
        "error_en": err_en,
    });
    if let Some(p) = pw {
        ev["need_password"] = json!(p);
    }
    b.emit(ev);
}

/// PMX 直通预览失败：写 `[预览]` 日志并推 preview 错误事件。
fn finish_pmx_preview_error(b: &Arc<Backend>, fid: &str, token: &str, msg: &str, pw: Option<&str>) {
    b.log_failure(&format!("[预览] {msg}"), Some(fid), pw);
    finish_preview_error(b, fid, token, msg.to_string(), pw.map(str::to_string));
}

/// 后台：为压缩包成员或非 PMX 源文件生成 PMX 直通预览 GLB。
///
/// 容器成员先解压，PMX 直接用；其它格式先走 `pipeline::to_pmx` 转成临时 PMX，
/// 再调用 `pmx_preview::build_glb`（不需要 VRM 修正，也没套规则）。
fn run_pmx_preview_job(
    b: &Arc<Backend>,
    fid: &str,
    token: &str,
    req_member: Option<&str>,
    opts: &Value,
    _force_temp: bool,
) {
    let (kind, path) = {
        let mut g = b.lock();
        let Some(idx) = find_idx(&g, fid) else {
            g.preview_jobs.remove(token);
            return;
        };
        (g.files[idx].kind.clone(), g.files[idx].path.clone())
    };
    let is_container = pipeline::CONTAINERS.contains(&kind.as_str());
    let mut member: Option<ExtractedMember> = None;
    let mut src = path;
    let mut src_kind = kind;
    let mut source_tag = "preview";
    if is_container {
        b.emit(json!({"type": "preview_busy", "file": fid, "stage": "extract"}));
        let ext = match b.extract_sync(fid) {
            Ok(Some(ext)) => ext,
            Ok(None) => {
                b.lock().preview_jobs.remove(token);
                return;
            }
            Err(e) => {
                finish_pmx_preview_error(b, fid, token, &e.msg, e.pw.as_deref());
                return;
            }
        };
        let mut g = b.lock();
        let Some(idx) = find_idx(&g, fid) else {
            g.preview_jobs.remove(token);
            return;
        };
        if g.files[idx].preview_want.as_str() != Some(token) {
            g.preview_jobs.remove(token);
            return;
        }
        let want = req_member
            .map(str::to_string)
            .or_else(|| g.files[idx].active_member.clone());
        let Some(m) = find_member(&ext.members, want.as_deref()).cloned() else {
            g.preview_jobs.remove(token);
            drop(g);
            finish_pmx_preview_error(b, fid, token, "file not found", None);
            return;
        };
        g.files[idx].active_member = Some(m.rel.clone());
        src = m.path.clone();
        src_kind = m.kind.clone();
        source_tag = if m.kind == "pmx" { "output" } else { "preview" };
        member = Some(m);
    }
    b.emit(json!({"type": "preview_busy", "file": fid}));
    let out_dir = b.tmp_dir.join(fid).join(util::hash_hex(token, 10));
    if let Err(e) = fs::create_dir_all(&out_dir) {
        finish_pmx_preview_error(b, fid, token, &format!("无法创建预览目录：{e}"), None);
        return;
    }
    let mut logf = |msg: &str, tag: Option<&str>| b.preview_log(msg, tag, fid);
    let mut logger = Logger::new(&mut logf);
    let pmx_path = if src_kind == "pmx" {
        src.clone()
    } else {
        match pipeline::to_pmx(&src, &src_kind, &out_dir.join("pmx"), opts, &mut logger) {
            Ok(paths) if !paths.is_empty() => paths[paths.len() - 1].clone(),
            Ok(_) => {
                finish_pmx_preview_error(b, fid, token, "没有生成 PMX 文件", None);
                return;
            }
            Err(e) => {
                let msg = e.to_string();
                finish_pmx_preview_error(b, fid, token, &msg, pw_kind_from_error(&e));
                return;
            }
        }
    };
    let glb_path = out_dir.join(format!("{}.glb", util::hash_hex(token, 16)));
    let preview_opts = vrmify_core::pmx_preview::PreviewOptions {
        threads: vrmify_core::parallel::threads(),
        ..Default::default()
    };
    if let Err(e) = vrmify_core::pmx_preview::build_glb(
        Some(&pmx_path),
        &glb_path,
        None,
        None,
        &mut logger,
        &preview_opts,
    ) {
        finish_pmx_preview_error(b, fid, token, &format!("PMX 预览失败：{e}"), None);
        return;
    }
    let url = b.file_url(&glb_path);
    {
        let mut g = b.lock();
        g.preview_jobs.remove(token);
        if let Some(idx) = find_idx(&g, fid) {
            g.files[idx].preview = Some(url.clone());
            g.files[idx].preview_path = None;
        }
    }
    let display_name = util::file_name(&pmx_path);
    let model = member
        .as_ref()
        .map(|m| m.name.clone())
        .unwrap_or_else(|| vrm_edit::model_key(&pmx_path));
    let mut ev = pv_res(
        &url,
        &display_name,
        source_tag,
        member.as_ref().map(|m| m.rel.as_str()),
        Some(&model),
    );
    ev["type"] = json!("preview");
    ev["file"] = json!(fid);
    ev["kind"] = json!("pmx");
    b.emit(ev);
}

/// 后台线程：容器先解压，再对单个成员生成临时预览（或直接返回已转好的输出）。
fn run_container_preview(
    b: &Arc<Backend>,
    fid: &str,
    token: &str,
    req_member: Option<&str>,
    opts: &Value,
    force_temp: bool,
) {
    b.emit(json!({"type": "preview_busy", "file": fid, "stage": "extract"}));
    let ext = match b.extract_sync(fid) {
        Ok(Some(ext)) => ext,
        Ok(None) => {
            b.lock().preview_jobs.remove(token);
            return;
        }
        Err(e) => {
            let msg = format!("[预览] {}", e.msg);
            b.log_failure(&msg, Some(fid), e.pw.as_deref());
            b.lock().preview_jobs.remove(token);
            let err_en = vrmify_core::logtext::to_en(&e.msg);
            let mut ev = json!({
                "type": "preview",
                "file": fid,
                "error": e.msg,
                "error_en": err_en,
            });
            if let Some(p) = e.pw {
                ev["need_password"] = json!(p);
            }
            b.emit(ev);
            return;
        }
    };
    let mut g = b.lock();
    let Some(idx) = find_idx(&g, fid) else {
        g.preview_jobs.remove(token);
        return;
    };
    if g.files[idx].preview_want.as_str() != Some(token) {
        g.preview_jobs.remove(token);
        return;
    }
    let members = ext.members.clone();
    let want = req_member
        .map(str::to_string)
        .or_else(|| g.files[idx].active_member.clone());
    let Some(m) = find_member(&members, want.as_deref()).cloned() else {
        g.preview_jobs.remove(token);
        drop(g);
        let err = "file not found".to_string();
        b.log_failure(&format!("[预览] {err}"), Some(fid), None);
        let err_en = vrmify_core::logtext::to_en(&err);
        b.emit(json!({"type": "preview", "file": fid, "error": err, "error_en": err_en}));
        return;
    };
    g.files[idx].active_member = Some(m.rel.clone());
    let keep = keep_limit_for(members.len());
    if !force_temp {
        let out = g.files[idx]
            .outputs
            .iter()
            .find(|o| {
                o.get("url").and_then(Value::as_str).is_some()
                    && vrm_edit::model_key(Path::new(o["path"].as_str().unwrap_or(""))) == m.name
            })
            .cloned();
        if let Some(o) = out {
            g.files[idx].preview_want = json!(["output", o["path"].clone()]);
            g.preview_jobs.remove(token);
            drop(g);
            let _ = o;
            let mut ev = json!({
                "type": "preview",
                "file": fid,
                "url": o["url"].clone(),
                "name": o["name"].clone(),
                "source": "output",
                "kind": "vrm",
                "member": m.rel,
                "model": m.name,
            });
            ev["previewable"] = json!(true);
            b.emit(ev);
            return;
        }
    }
    let src = g.files[idx].path.clone();
    let res = start_vrm_preview_locked(b, &mut g, fid, &src, opts, Some(&m), Some(keep));
    g.preview_jobs.remove(token);
    drop(g);
    if res.get("url").is_some() {
        let mut ev = res;
        ev["type"] = json!("preview");
        ev["file"] = json!(fid);
        b.emit(ev);
    } else if let Some(err) = res.get("error").cloned() {
        let err_en = vrmify_core::logtext::to_en(err.as_str().unwrap_or(""));
        b.emit(json!({"type": "preview", "file": fid, "error": err, "error_en": err_en}));
    }
}

// ================================================================ 解压缓存 ==

impl Backend {
    /// 确保容器已解压到临时缓存并返回候选成员。同一个 fid 的并发请求通过每文件互斥锁串行。
    fn extract_sync(&self, fid: &str) -> Result<Option<Extracted>, ExtractFailure> {
        let serial = {
            let mut map = self.extract_locks.lock().unwrap_or_else(|e| e.into_inner());
            map.entry(fid.to_string())
                .or_insert_with(|| Arc::new(Mutex::new(())))
                .clone()
        };
        let _guard = serial.lock().unwrap_or_else(|e| e.into_inner());
        let (path, kind, pwd, dest) = {
            let mut g = self.lock();
            let Some(idx) = find_idx(&g, fid) else {
                return Ok(None);
            };
            if let Some(ext) = valid_extract_locked(&mut g, fid) {
                return Ok(Some(Extracted {
                    dir: ext.dir,
                    members: ext.members,
                }));
            }
            let f = &g.files[idx];
            if !pipeline::CONTAINERS.contains(&f.kind.as_str()) {
                return Ok(None);
            }
            (
                f.path.clone(),
                f.kind.clone(),
                g.passwords.get(fid).cloned(),
                self.tmp_dir.join(fid).join("src"),
            )
        };
        let _ = fs::remove_dir_all(&dest);
        if let Err(e) = fs::create_dir_all(&dest) {
            return Err(ExtractFailure {
                msg: format!("创建解压目录失败：{e}"),
                pw: None,
            });
        }
        let scan = {
            let mut logf = |msg: &str, tag: Option<&str>| self.preview_log(msg, tag, fid);
            let mut logger = Logger::new(&mut logf);
            pipeline::scan_container(&path, &kind, &dest, &mut logger, pwd.as_deref())
        };
        match scan {
            Ok((_n, members)) => {
                let ext = Extracted {
                    dir: dest.clone(),
                    members,
                };
                let pubm = public_members(&ext.members);
                let mut file_ev: Option<Value> = None;
                let mut missing = false;
                {
                    let mut g = self.lock();
                    if let Some(idx) = find_idx(&g, fid) {
                        let mtime = mtime_ms(&path);
                        g.files[idx].extract = Some(ExtractCache {
                            mtime_ms: mtime,
                            dir: ext.dir.clone(),
                            members: ext.members.clone(),
                        });
                        g.files[idx].members = Some(pubm.clone());
                        let old_pw = g.files[idx].need_password.clone();
                        let old_err =
                            pw_kind_from_str(g.files[idx].error.as_deref().unwrap_or("")).is_some();
                        if old_pw.is_some() || old_err {
                            g.files[idx].need_password = None;
                            if g.files[idx].status == "error" && old_err {
                                g.files[idx].status = "pending".into();
                                g.files[idx].error = None;
                            }
                            file_ev = Some(entry_at(&g, idx));
                        }
                        g.extract_order.retain(|x| x != fid);
                        g.extract_order.push(fid.to_string());
                    } else {
                        missing = true;
                    }
                }
                if missing {
                    let _ = fs::remove_dir_all(&dest);
                    return Ok(None);
                }
                if let Some(e) = file_ev {
                    self.emit(json!({"type": "file", "file": e}));
                }
                self.emit(json!({"type": "members", "file": fid, "members": pubm}));
                Ok(Some(ext))
            }
            Err(e) => {
                let _ = fs::remove_dir_all(&dest);
                let pw = pw_kind_from_error(&e).map(str::to_string);
                if pw.as_deref() == Some("wrong") {
                    self.lock().passwords.remove(fid);
                }
                if pw.is_some() {
                    self.update(fid, json!({"need_password": pw}));
                }
                Err(ExtractFailure {
                    msg: e.to_string(),
                    pw,
                })
            }
        }
    }

    /// `/api/archive/members`：扫描容器里的候选模型；已缓存直接返回，否则后台解压并推 members 事件。
    pub fn archive_members(self: &Arc<Self>, fid: &str) -> Value {
        let mut g = self.lock();
        let Some(idx) = find_idx(&g, fid) else {
            return json!({"error": "no such file"});
        };
        if !pipeline::CONTAINERS.contains(&g.files[idx].kind.as_str()) {
            return json!({"members": [], "ready": true});
        }
        if let Some(m) = &g.files[idx].members {
            return json!({"members": m, "ready": true});
        }
        if g.extract_jobs.contains(fid) {
            return json!({"pending": true});
        }
        g.extract_jobs.insert(fid.to_string());
        drop(g);
        let b = self.clone();
        let fid2 = fid.to_string();
        std::thread::spawn(move || {
            let res = b.extract_sync(&fid2);
            if let Err(e) = res {
                let msg = format!("[预览] {}", e.msg);
                b.log_failure(&msg, Some(&fid2), e.pw.as_deref());
                let err_en = vrmify_core::logtext::to_en(&e.msg);
                let mut ev = json!({
                    "type": "members",
                    "file": fid2,
                    "error": e.msg,
                    "error_en": err_en,
                });
                if let Some(p) = e.pw {
                    ev["need_password"] = json!(p);
                }
                b.emit(ev);
            }
            b.lock().extract_jobs.remove(&fid2);
        });
        json!({"pending": true})
    }
}

// ================================================================ Tune 调整 ==

/// 这个文件已有的 VRM：正式输出 + 当前预览和各成员的临时预览缓存（去重）。
fn tune_targets(f: &FileRec) -> Vec<PathBuf> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut out: Vec<PathBuf> = Vec::new();
    let mut add = |p: Option<&str>| {
        if let Some(ps) = p {
            let pb = PathBuf::from(ps);
            let low = ps.to_lowercase();
            if low.ends_with(".vrm") && pb.is_file() {
                let k = util::norm_key(&pb);
                if seen.insert(k) {
                    out.push(pb);
                }
            }
        }
    };
    let prefer_pv = match &f.preview_want {
        Value::Null => false,
        Value::Array(a) => a.first().and_then(Value::as_str) != Some("output"),
        _ => true,
    };
    if prefer_pv {
        add(f.preview_path.as_deref());
    }
    for o in &f.outputs {
        add(o.get("path").and_then(Value::as_str));
    }
    add(f.preview_path.as_deref());
    for e in f.previews.iter().rev() {
        let s = e.vrm.to_string_lossy().into_owned();
        add(Some(&s));
    }
    out
}

impl Backend {
    /// `/api/tune`：调整面板要的信息（可选表情、物理链、当前调整）。
    pub fn tune_info(&self, fid: &str, model: Option<&str>) -> Value {
        let (targets, edits, is_container) = {
            let g = self.lock();
            let Some(idx) = find_idx(&g, fid) else {
                return json!({"error": "no such file"});
            };
            let f = &g.files[idx];
            if !pipeline::CONVERTIBLE.contains(&f.kind.as_str()) {
                return json!({"editable": false});
            }
            (
                tune_targets(f),
                Backend::edits_for_inner(&g, f),
                pipeline::CONTAINERS.contains(&f.kind.as_str()),
            )
        };
        let model_str = model.unwrap_or("");
        if targets.is_empty() {
            return json!({
                "editable": true,
                "ready": false,
                "model": model,
                "edits": vrm_edit::for_model(&edits, model_str),
            });
        }
        let mut targets = targets;
        if !model_str.is_empty() {
            let matched: Vec<PathBuf> = targets
                .iter()
                .filter(|p| vrm_edit::model_key(p) == model_str)
                .cloned()
                .collect();
            if !matched.is_empty() {
                targets = matched;
            } else if is_container {
                return json!({
                    "editable": true,
                    "ready": false,
                    "model": model,
                    "edits": vrm_edit::for_model(&edits, model_str),
                });
            } else {
                targets.sort_by_key(|p| vrm_edit::model_key(p) != model_str);
            }
        }
        let info = match vrm_edit::describe(&targets[0]) {
            Ok(v) => v,
            Err(e) => {
                let msg = e.to_string();
                let en = vrmify_core::logtext::to_en(&msg);
                return json!({"error": msg, "error_en": en});
            }
        };
        let key = vrm_edit::model_key(&targets[0]);
        let th = vrm_edit::thumb_for(&edits, &targets[0]);
        let own = edits.get("thumbnails").and_then(|t| t.get(&key)).cloned();
        let auto = match &own {
            Some(o) => truthy_opt(o.get("auto")),
            None => truthy_opt(edits.get("thumbnail_auto")),
        };
        let ok = th.as_ref().map(|p| Path::new(p).is_file()).unwrap_or(false);
        let mut m = info.as_object().cloned().unwrap_or_default();
        m.insert("editable".to_string(), json!(true));
        m.insert("ready".to_string(), json!(true));
        m.insert("edits".to_string(), vrm_edit::for_model(&edits, &key));
        m.insert("model".to_string(), json!(key));
        m.insert("thumbnail_auto".to_string(), json!(ok && auto));
        m.insert(
            "thumbnail".to_string(),
            if ok {
                let p = th.as_deref().unwrap_or("");
                json!(format!("/file/{}/thumb.png", self.token_for(Path::new(p))))
            } else {
                Value::Null
            },
        );
        Value::Object(m)
    }

    /// `/api/tune/save`：保存某个文件（或包内某个模型）的调整，并套到已有的输出 / 预览 VRM 上。
    #[allow(clippy::too_many_arguments)]
    pub fn tune_save(
        &self,
        fid: &str,
        edits: &Value,
        done_msg: Option<&str>,
        only: Option<Vec<String>>,
        keep_thumbs: bool,
        model: Option<&str>,
    ) -> Value {
        let (targets, edits_store) = {
            let mut g = self.lock();
            let Some(idx) = find_idx(&g, fid) else {
                return json!({"error": "no such file"});
            };
            if !pipeline::CONVERTIBLE.contains(&g.files[idx].kind.as_str()) {
                return json!({"error": "no such file"});
            }
            let key = util::norm_key(&g.files[idx].path);
            let old = g
                .edits
                .get(&key)
                .cloned()
                .filter(Value::is_object)
                .unwrap_or_else(|| json!({}));
            let all_targets = tune_targets(&g.files[idx]);
            let model_eff = model.filter(|m| !m.is_empty());
            let multi = model_eff.is_some()
                && (g.files[idx]
                    .members
                    .as_ref()
                    .map(|m| m.len() > 1)
                    .unwrap_or(false)
                    || {
                        let set: HashSet<String> =
                            all_targets.iter().map(|p| vrm_edit::model_key(p)).collect();
                        set.len() > 1
                    }
                    || old.get("models").map(Value::is_object).unwrap_or(false));
            let mut only_eff = only.clone();
            let store: Value;
            if multi {
                let md = model_eff.unwrap();
                let mut saved = old.clone();
                let per: Map<String, Value> = edits
                    .as_object()
                    .map(|o| {
                        o.iter()
                            .filter(|(k, _)| MODEL_FIELDS.contains(&k.as_str()))
                            .map(|(k, v)| (k.clone(), v.clone()))
                            .collect()
                    })
                    .unwrap_or_default();
                let mut models = saved
                    .get("models")
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_default();
                let has_top = MODEL_FIELDS.iter().any(|k| truthy_opt(saved.get(*k)));
                if vrm_edit::is_empty(&Value::Object(per.clone())) {
                    if has_top {
                        models.insert(md.to_string(), json!({}));
                    } else {
                        models.remove(md);
                    }
                } else {
                    models.insert(md.to_string(), Value::Object(per));
                }
                if let Some(o) = saved.as_object_mut() {
                    if models.is_empty() {
                        o.remove("models");
                    } else {
                        o.insert("models".to_string(), Value::Object(models));
                    }
                }
                if !keep_thumbs {
                    for k in ["thumbnail", "thumbnail_auto", "thumbnails"] {
                        match edits.get(k) {
                            Some(v) => {
                                saved[k] = v.clone();
                            }
                            None => {
                                if let Some(o) = saved.as_object_mut() {
                                    o.remove(k);
                                }
                            }
                        }
                    }
                }
                if only_eff.is_none() {
                    only_eff = Some(vec![md.to_string()]);
                }
                store = saved;
            } else {
                let mut s = edits.as_object().cloned().unwrap_or_default();
                if keep_thumbs {
                    for k in ["thumbnail", "thumbnail_auto", "thumbnails"] {
                        if !s.contains_key(k) {
                            if let Some(v) = old.get(k) {
                                if truthy(v) {
                                    s.insert(k.to_string(), v.clone());
                                }
                            }
                        }
                    }
                }
                store = Value::Object(s);
            }
            if !g.edits.is_object() {
                g.edits = json!({});
            }
            if vrm_edit::is_empty(&store) {
                if let Some(o) = g.edits.as_object_mut() {
                    o.remove(&key);
                }
            } else if let Some(o) = g.edits.as_object_mut() {
                o.insert(key.clone(), store.clone());
            }
            self.save_edits_locked(&g);
            let targets: Vec<PathBuf> = all_targets
                .into_iter()
                .filter(|p| {
                    only_eff
                        .as_ref()
                        .map(|o| o.contains(&vrm_edit::model_key(p)))
                        .unwrap_or(true)
                })
                .collect();
            (targets, store)
        };
        let mut applied = 0usize;
        let mut applied_names: Vec<String> = Vec::new();
        for p in &targets {
            match vrm_edit::apply(p, &edits_store, None) {
                Ok(_) => {
                    applied += 1;
                    applied_names.push(util::file_name(p));
                }
                Err(e) => {
                    let msg = format!("调整写入 {} 失败：{e}", util::file_name(p));
                    self.log(&msg, Some("err"), Some(fid), None);
                }
            }
        }
        if applied > 0 {
            let joined = applied_names.join("、");
            let msg = match done_msg {
                Some(dm) => dm.replace("%s", &joined),
                None => format!("调整已写入 {joined}"),
            };
            self.log(&msg, Some("ok"), Some(fid), None);
        }
        self.update(fid, json!({}));
        json!({"ok": true, "applied": applied})
    }

    /// `/api/tune/thumb`：把预览截图存成某个模型的 VRM 缩略图（`data` 为空表示去掉）。
    pub fn tune_thumb(&self, fid: &str, data: &str, auto: bool, model: Option<&str>) -> Value {
        let (model_eff, edits_save, new_path): (String, Value, Option<PathBuf>) = {
            let g = self.lock();
            let Some(idx) = find_idx(&g, fid) else {
                return json!({"error": "no such file"});
            };
            if !pipeline::CONVERTIBLE.contains(&g.files[idx].kind.as_str()) {
                return json!({"error": "no such file"});
            }
            let mut edits = Backend::edits_for_inner(&g, &g.files[idx]);
            if !edits.is_object() {
                edits = json!({});
            }
            let keys: Vec<String> = {
                let mut v: Vec<String> = tune_targets(&g.files[idx])
                    .iter()
                    .map(|p| vrm_edit::model_key(p))
                    .collect();
                let mut seen = HashSet::new();
                v.retain(|k| seen.insert(k.clone()));
                v
            };
            let file_name = g.files[idx].name.clone();
            let model_eff = model
                .filter(|m| !m.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| {
                    keys.first()
                        .cloned()
                        .unwrap_or_else(|| match file_name.rfind('.') {
                            Some(p) if p > 0 => file_name[..p].to_string(),
                            _ => file_name.clone(),
                        })
                });
            let mut ths = edits
                .get("thumbnails")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            let legacy = edits
                .as_object_mut()
                .and_then(|o| o.remove("thumbnail"))
                .filter(truthy);
            let legacy_auto = edits
                .as_object_mut()
                .and_then(|o| o.remove("thumbnail_auto"))
                .map(|v| truthy(&v))
                .unwrap_or(false);
            if let Some(Value::String(lp)) = legacy {
                for k in keys
                    .iter()
                    .cloned()
                    .chain(std::iter::once(model_eff.clone()))
                {
                    ths.entry(k)
                        .or_insert_with(|| json!({"path": lp, "auto": legacy_auto}));
                }
            }
            let cur = ths.get(&model_eff).cloned().unwrap_or_else(|| json!({}));
            let cur_path = cur
                .get("path")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let cur_auto = truthy_opt(cur.get("auto"));
            let has_data = !data.is_empty();
            if auto && (!has_data || (!cur_path.is_empty() && !cur_auto)) {
                return json!({"skipped": true});
            }
            let mut new_path: Option<PathBuf> = None;
            if has_data {
                let Some(bytes) = util::decode_data_url(data) else {
                    return json!({"error": "bad image data"});
                };
                let _ = fs::create_dir_all(&self.edits_dir);
                let name = format!(
                    "{}.png",
                    util::hash_hex(
                        &format!("{}|{}", util::norm_key(&g.files[idx].path), model_eff),
                        16
                    )
                );
                let p = self.edits_dir.join(name);
                if let Err(e) = fs::write(&p, &bytes) {
                    return json!({"error": format!("写入缩略图失败：{e}")});
                }
                ths.insert(
                    model_eff.clone(),
                    json!({"path": p.to_string_lossy(), "auto": auto}),
                );
                new_path = Some(p);
            } else {
                ths.remove(&model_eff);
            }
            if !cur_path.is_empty() {
                let new_str = new_path
                    .as_ref()
                    .map(|p| p.to_string_lossy().into_owned())
                    .unwrap_or_default();
                if new_str != cur_path {
                    let old_p = PathBuf::from(&cur_path);
                    let old_abs = std::path::absolute(&old_p).unwrap_or(old_p.clone());
                    let edits_abs = std::path::absolute(&self.edits_dir)
                        .unwrap_or_else(|_| self.edits_dir.clone());
                    let still_used = ths
                        .values()
                        .any(|t| t.get("path").and_then(Value::as_str) == Some(cur_path.as_str()));
                    if old_abs.parent() == Some(edits_abs.as_path()) && !still_used {
                        let _ = fs::remove_file(&old_abs);
                    }
                }
            }
            if ths.is_empty() {
                if let Some(o) = edits.as_object_mut() {
                    o.remove("thumbnails");
                }
            } else if let Some(o) = edits.as_object_mut() {
                o.insert("thumbnails".to_string(), Value::Object(ths));
            }
            drop(g);
            (model_eff, edits, new_path)
        };
        let done_msg = if auto {
            Some("缩略图已自动生成并写入 %s")
        } else {
            None
        };
        let mut r = self.tune_save(
            fid,
            &edits_save,
            done_msg,
            Some(vec![model_eff]),
            false,
            None,
        );
        if let Some(p) = &new_path {
            r["thumbnail"] = json!(format!(
                "/file/{}/thumb.png?t={}",
                self.token_for(p),
                chrono::Local::now().timestamp_millis()
            ));
        }
        r
    }

    /// `/api/snapshot`：把预览截图存到模型旁边（临时预览则存到「图片」文件夹）。
    pub fn snapshot(&self, name: Option<&str>, data: &str, model_url: Option<&str>) -> String {
        let mut folder: Option<PathBuf> = None;
        if let Some(url) = model_url {
            if url.starts_with("/file/") {
                let parts: Vec<&str> = url.split('/').collect();
                if parts.len() > 2 {
                    let g = self.lock();
                    if let Some(p) = g.tokens.get(parts[2]) {
                        let low = p.to_lowercase();
                        let tmp_low = self.tmp_dir.to_string_lossy().to_lowercase();
                        if !low.starts_with(&tmp_low) {
                            folder = Path::new(p).parent().map(Path::to_path_buf);
                        }
                    }
                }
            }
        }
        let folder = folder.unwrap_or_else(|| home_dir().join("Pictures"));
        let _ = fs::create_dir_all(&folder);
        let filtered: String = name
            .unwrap_or("vrm")
            .chars()
            .filter(|c| !matches!(c, '\\' | '/' | ':' | '*' | '?' | '"' | '<' | '>' | '|'))
            .collect();
        let safe = if filtered.is_empty() {
            "vrm".to_string()
        } else {
            filtered
        };
        let mut out: Option<PathBuf> = None;
        for n in 1..1000 {
            let cand = folder.join(format!("{safe}_preview_{n:02}.png"));
            if !cand.exists() {
                out = Some(cand);
                break;
            }
        }
        let out = out.unwrap_or_else(|| folder.join(format!("{safe}_preview_999.png")));
        if let Some(bytes) = util::decode_data_url(data) {
            let _ = fs::write(&out, bytes);
        }
        out.to_string_lossy().into_owned()
    }
}

/// 用户主目录（Windows 用 USERPROFILE，其它系统用 HOME）。
fn home_dir() -> PathBuf {
    std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

// ================================================================ 上传 / 对话框 / 日志 ==

impl Backend {
    /// 准备一次流式上传：返回最终路径和本请求独有的临时 `.part` 路径。
    pub(crate) fn prepare_upload(&self, key: &str, rel: &str) -> Result<UploadSlot, String> {
        let parts = util::safe_parts(rel);
        if parts.is_empty() || key.is_empty() {
            return Err("bad path".to_string());
        }
        let mut dest = self.uploads_dir.join(util::hash_hex(key, 12));
        for p in &parts {
            dest.push(p);
        }
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let mut os = dest.as_os_str().to_os_string();
        os.push(format!(".part-{}", util::random_hex(6)));
        Ok(UploadSlot {
            dest,
            part: PathBuf::from(os),
        })
    }

    /// 上传内容已经完整写入 `.part`，原子替换成最终文件。
    pub(crate) fn commit_upload(&self, slot: &UploadSlot) -> Result<(), String> {
        if let Err(first) = fs::rename(&slot.part, &slot.dest) {
            // Windows 的 rename 不能覆盖已有文件；Unix 通常第一次就成功。
            let _ = fs::remove_file(&slot.dest);
            fs::rename(&slot.part, &slot.dest).map_err(|second| {
                let _ = fs::remove_file(&slot.part);
                format!("{first}; {second}")
            })
        } else {
            Ok(())
        }
    }

    /// `/api/upload/done`：一批传完，把顶层文件 / 文件夹加入列表。
    pub fn upload_done(&self, items: &Value) -> Vec<String> {
        let mut paths: Vec<String> = Vec::new();
        let mut lone_pmx: Vec<String> = Vec::new();
        if let Some(arr) = items.as_array() {
            for it in arr {
                let key = it.get("key").and_then(Value::as_str).unwrap_or("");
                let dir = self.uploads_dir.join(util::hash_hex(key, 12));
                let roots = str_array(it.get("roots"));
                let mut mine: Vec<PathBuf> = Vec::new();
                for r in roots {
                    let p = dir.join(util::safe_name(&r));
                    if p.exists() {
                        mine.push(p);
                    }
                }
                let has_dir_or_image = mine.iter().any(|p| {
                    p.is_dir()
                        || util::ends_with_any(
                            &p.to_string_lossy(),
                            &vrmify_formats::vrmio::IMAGE_EXTS,
                        )
                });
                if !has_dir_or_image {
                    for p in &mine {
                        if p.to_string_lossy().to_lowercase().ends_with(".pmx") {
                            lone_pmx.push(util::file_name(p));
                        }
                    }
                }
                for p in mine {
                    paths.push(p.to_string_lossy().into_owned());
                }
            }
        }
        let added = self.add_paths(&paths);
        if !lone_pmx.is_empty() {
            let msg = format!(
                "浏览器模式下只加入了 {} 本身，旁边的贴图没有一起传过来，转出来可能没有贴图：请拖入整个模型文件夹或压缩包",
                lone_pmx.join("、")
            );
            self.log(&msg, Some("warn"), None, None);
        }
        added
    }

    /// 弹系统文件对话框（用 rfd）。失败或用户取消返回空列表。
    pub fn pick_dialog(folder: bool, uemodel: bool) -> Vec<String> {
        let dialog = rfd::FileDialog::new();
        if folder {
            return dialog
                .pick_folder()
                .map(|p| vec![p.to_string_lossy().into_owned()])
                .unwrap_or_default();
        }
        if uemodel {
            return dialog
                .add_filter("UEFormat", &["uemodel"])
                .add_filter("All files", &["*"])
                .pick_file()
                .map(|p| vec![p.to_string_lossy().into_owned()])
                .unwrap_or_default();
        }
        dialog
            .add_filter(
                "Models",
                &[
                    "pmx",
                    "vrm",
                    "zip",
                    "7z",
                    "rar",
                    "tar",
                    "tgz",
                    "gz",
                    "bz2",
                    "xz",
                    "fbx",
                    "unitypackage",
                    "uemodel",
                    "psk",
                    "pskx",
                    "xps",
                ],
            )
            .add_filter("All files", &["*"])
            .pick_files()
            .map(|ps| {
                ps.into_iter()
                    .map(|p| p.to_string_lossy().into_owned())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// `/api/pick_ue_ref`：选 uemodel 的整身对齐参考；参考像部件时带 warn（骨架铺开小于 120 cm）。
    pub fn pick_ue_ref(&self) -> Value {
        let r = Self::pick_dialog(false, true);
        if r.is_empty() {
            return json!({"path": ""});
        }
        let mut out = json!({"path": r[0]});
        if let Ok(m) = vrmify_formats::uemodelio::read_uemodel(&r[0]) {
            let spread = vrmify_formats::uemodelio::bone_spread(&m);
            if spread > 0.0 && spread < 120.0 {
                out["warn"] = json!(format!("{spread:.0}"));
            }
        }
        out
    }

    /// `/api/logs/clear`
    pub fn clear_logs(&self) {
        self.lock().logs.clear();
    }

    /// `/api/logs/client`：记录前端上报的预览 / WebGL / 缩略图异常。
    pub fn log_client(
        &self,
        msg: &str,
        tag: Option<&str>,
        fid: Option<&str>,
        en: Option<&str>,
    ) -> Value {
        let msg = msg.trim();
        if msg.is_empty() {
            return json!({"ok": false});
        }
        let allowed = ["info", "ok", "warn", "err", "head", "run", "tb"];
        let tag = match tag {
            Some(t) if allowed.contains(&t) => Some(t),
            _ => Some("warn"),
        };
        self.log(msg, tag, fid, en);
        json!({"ok": true})
    }

    /// `/api/logs/open`：在文件管理器中定位 vrmify.log（尚未生成时打开数据目录）。
    pub fn open_log_file(&self) -> bool {
        let path = self.log_file_path();
        if path.is_file() {
            return reveal(&path);
        }
        let _ = fs::create_dir_all(&self.data_dir);
        open_dir(&self.data_dir)
    }

    /// 启动时写一行版本信息到运行日志。
    pub fn write_startup_log(&self) {
        let msg = format!(
            "=== VRMify {VERSION} · Rust 服务 · {} {} ===",
            std::env::consts::OS,
            std::env::consts::ARCH
        );
        self.write_disk_log(&msg, Some("head"));
    }
}

impl Backend {
    /// `/api/preview` 的公开入口（加锁后交给 `preview_locked`）。
    pub fn preview(
        self: &Arc<Self>,
        fid: &str,
        output: Option<usize>,
        member: Option<&str>,
        force_temp: bool,
    ) -> Value {
        let mut g = self.lock();
        preview_locked(self, &mut g, fid, output, member, force_temp)
    }

    /// 退出时清掉本次会话的临时目录（预览和解压缓存）。
    pub fn close(&self) {
        // 让正在转换的任务在当前文件结束后停下，尽量不在文件仍被写入时删目录。
        self.stop();
        let deadline = Instant::now() + Duration::from_secs(1);
        while self.lock().busy && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        let _ = fs::remove_dir_all(&self.tmp_dir);
    }
}

/// 浏览器上传的落盘位置：先写本请求独占的临时文件，完成后再换名。
pub(crate) struct UploadSlot {
    pub(crate) dest: PathBuf,
    pub(crate) part: PathBuf,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn user_edits_drops_auto_thumbnail_only() {
        let auto = json!({
            "title": "名字",
            "thumbnail": "auto.png",
            "thumbnail_auto": true,
            "thumbnails": {
                "a": {"path": "auto-a.png", "auto": true},
                "b": {"path": "mine-b.png", "auto": false},
            },
        });
        let u = user_edits(&auto);
        assert!(u.get("thumbnail").is_none());
        assert!(u.get("thumbnail_auto").is_none());
        assert!(u["thumbnails"].get("a").is_none());
        assert_eq!(u["thumbnails"]["b"]["path"], "mine-b.png");
        assert_eq!(u["title"], "名字");

        // 手动缩略图保留
        let manual = json!({"thumbnail": "mine.png", "thumbnail_auto": false, "thumbnails": {}});
        let u = user_edits(&manual);
        assert_eq!(u["thumbnail"], "mine.png");
        assert!(u.get("thumbnail_auto").is_none());
        assert!(u.get("thumbnails").is_none());

        // 只剩中性值时 is_empty 为真
        assert!(vrm_edit::is_empty(&user_edits(
            &json!({"title": "", "thumbnail": "a.png", "thumbnail_auto": true})
        )));
        assert!(!vrm_edit::is_empty(&user_edits(&json!({"title": "t"}))));
    }

    #[test]
    fn clean_ui_clamps_and_drops_unknown() {
        let u = clean_ui(Some(&json!({
            "left": 10, "side": 5000, "sideWide": 300.9, "rules_ui": true, "other": 1,
        })));
        assert_eq!(u["left"], 300);
        assert_eq!(u["side"], 900);
        assert_eq!(u["sideWide"], 300);
        assert_eq!(u["rules_ui"], true);
        assert!(u.get("other").is_none());
        // null 去掉对应键
        assert!(clean_ui(Some(&json!({"left": null}))).get("left").is_none());
        assert_eq!(clean_ui(None), json!({}));
    }

    #[test]
    fn opts_sig_ignores_output_target_jobs() {
        let a = json!({"target": "vrm", "jobs": 0, "output": {"mode": "beside"}, "vrm": {"spec": "1.0", "spring": true}});
        let b = json!({"target": "pmx", "jobs": 4, "output": {"mode": "app"}, "vrm": {"spec": "1.0", "spring": true}});
        assert_eq!(opts_sig(&a, "vrm"), opts_sig(&b, "vrm"));
        let c = json!({"vrm": {"spec": "0.x", "spring": true}});
        assert_ne!(opts_sig(&a, "vrm"), opts_sig(&c, "vrm"));
        // 对象 key 顺序不影响指纹
        let d1: Value = serde_json::from_str(r#"{"vrm":{"spec":"1.0","spring":true}}"#).unwrap();
        let d2: Value = serde_json::from_str(r#"{"vrm":{"spring":true,"spec":"1.0"}}"#).unwrap();
        assert_eq!(opts_sig(&d1, "vrm"), opts_sig(&d2, "vrm"));
        // PMX 模式只看几个输入格式选项 + double_sided
        let e1 = json!({"fbx": {"alpha": "auto"}, "uemodel": {}, "psk": {}, "xps": {}, "vrm": {"double_sided": true}});
        let e2 = json!({"fbx": {"alpha": "auto"}, "uemodel": {}, "psk": {}, "xps": {}, "vrm": {"double_sided": true, "spec": "0.x"}});
        assert_eq!(opts_sig(&e1, "pmx"), opts_sig(&e2, "pmx"));
    }

    #[test]
    fn find_member_prefers_large_and_falls_back_to_max() {
        let mk = |rel: &str, name: &str, size: u64| ExtractedMember {
            rel: rel.to_string(),
            path: PathBuf::from(rel),
            name: name.to_string(),
            kind: "pmx".to_string(),
            size,
        };
        let small = vec![mk("a.pmx", "a", 10), mk("b.pmx", "b", 20)];
        assert_eq!(find_member(&small, None).unwrap().name, "b");
        let big = vec![
            mk("a.pmx", "a", 10),
            mk("b.pmx", "b", SMALL_MODEL + 1),
            mk("c.pmx", "c", 5),
        ];
        assert_eq!(find_member(&big, None).unwrap().name, "b");
        assert_eq!(find_member(&big, Some("c.pmx")).unwrap().name, "c");
        assert_eq!(find_member(&big, Some("c")).unwrap().name, "c");
        assert!(find_member(&big, Some("nope")).is_none());
    }
}
