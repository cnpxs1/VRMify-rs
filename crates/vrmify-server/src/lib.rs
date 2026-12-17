//! # vrmify-server：VRMify 界面用的本机 HTTP 服务（Rust 移植）
//!
//! 对应 Python 的 `ui/server.py` 和 `ui/app.py` 的启动方式：把现有的 `ui/web` + `ui/viewer`
//! 页面（不改前端代码）通过 HTTP 接口接到 Rust 转换核心上。
//!
//! * 静态文件：`/` → `ui/web/`，`/viewer/` → `ui/viewer/`；
//! * 接口：`/api/*`（状态、长轮询事件、加文件、选项、转换、预览、Tune 调整、规则、日志、上传…）；
//! * 预览 / 缩略图通过 `/file/<token>` 读取，只提供登记过的文件；
//! * 设置 / 调整 / 规则放在数据目录（`VRMIFY_DATA` 环境变量可重定向，默认与 Python 版一致）。
//!
//! 最简单的启动方式：
//!
//! ```no_run
//! let rt = tokio::runtime::Runtime::new().unwrap();
//! rt.block_on(async {
//!     let srv = vrmify_server::serve(vrmify_server::ServeOptions::default()).await.unwrap();
//!     println!("{}", srv.url);
//! });
//! ```

#![forbid(unsafe_code)]

mod backend;
mod http;
mod util;

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use tokio::net::TcpListener;

pub use backend::{Backend, BackendConfig, DEFAULT_MAX_UPLOAD_BYTES, VERSION};
pub use http::router;

/// 启动参数。
#[derive(Clone, Debug)]
pub struct ServeOptions {
    /// 监听端口（只绑定 127.0.0.1）；0 表示由系统分配。
    pub port: u16,
    /// 是否在界面上显示规则管理入口。
    pub rules_ui: bool,
    /// 仓库根目录（下面有 `ui/web` 和 `ui/viewer`）；不传时自动查找。
    pub root: Option<PathBuf>,
    /// 数据目录；不传时按 `VRMIFY_DATA` / 程序目录 / 系统用户数据目录的顺序决定。
    pub data_dir: Option<PathBuf>,
    /// 浏览器模式上传文件的落盘目录；不传时用系统临时目录下的 `vrmify_uploads`。
    pub uploads_dir: Option<PathBuf>,
    /// 是否由桌面窗口托管（原生对话框 / 原生路径拖放，禁用上传接口）。
    pub native: bool,
    /// 浏览器模式单文件上传上限（字节）。
    pub max_upload_bytes: u64,
}

impl Default for ServeOptions {
    fn default() -> Self {
        ServeOptions {
            port: 8765,
            rules_ui: false,
            root: None,
            data_dir: None,
            uploads_dir: None,
            native: false,
            max_upload_bytes: DEFAULT_MAX_UPLOAD_BYTES,
        }
    }
}

/// 启动失败的原因（目前只有绑定端口失败）。
#[derive(Debug)]
pub enum ServeError {
    /// 监听端口 / 创建服务失败。
    Io(std::io::Error),
}

impl std::fmt::Display for ServeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ServeError::Io(e) => write!(f, "启动 HTTP 服务失败：{e}"),
        }
    }
}

impl std::error::Error for ServeError {}

impl From<std::io::Error> for ServeError {
    fn from(e: std::io::Error) -> Self {
        ServeError::Io(e)
    }
}

/// 正在运行的服务句柄。
pub struct RunningServer {
    /// 后端状态（测试 / 命令行直接使用）。
    pub backend: Arc<Backend>,
    /// 实际监听地址。
    pub addr: SocketAddr,
    /// 页面地址（`http://127.0.0.1:<端口>/`）。
    pub url: String,
    /// 实际使用的仓库根目录。
    pub root_dir: PathBuf,
    /// 实际使用的数据目录。
    pub data_dir: PathBuf,
}

fn looks_like_root(p: &Path) -> bool {
    p.join("ui").join("web").join("index.html").is_file()
}

/// 查找仓库根目录：`VRMIFY_ROOT` → 可执行文件各级父目录 → 当前目录各级父目录 → 编译时的仓库路径。
pub fn find_root() -> PathBuf {
    if let Some(r) = std::env::var_os("VRMIFY_ROOT") {
        let p = PathBuf::from(r);
        if looks_like_root(&p) {
            return std::path::absolute(&p).unwrap_or(p);
        }
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.parent().map(Path::to_path_buf);
        while let Some(d) = cur {
            candidates.push(d.clone());
            cur = d.parent().map(Path::to_path_buf);
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let mut cur = Some(cwd);
        while let Some(d) = cur {
            candidates.push(d.clone());
            cur = d.parent().map(Path::to_path_buf);
        }
    }
    candidates.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join(".."));
    for c in candidates {
        if looks_like_root(&c) {
            return std::path::absolute(&c).unwrap_or(c);
        }
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

/// 目录可写探测（尝试建目录并写一个探针文件）。
pub fn writable(folder: &Path) -> bool {
    if std::fs::create_dir_all(folder).is_err() {
        return false;
    }
    let probe = folder.join(format!(".write_test_{}", std::process::id()));
    match std::fs::write(&probe, b"") {
        Ok(_) => {
            let _ = std::fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

fn home_dir() -> PathBuf {
    std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
}

/// 数据目录：`VRMIFY_DATA` → 程序 / 源码根目录（可写时）→ 系统用户数据目录（含旧名 Model-To-VRM 迁移）。
pub fn default_data_dir(root: &Path) -> PathBuf {
    if let Some(v) = std::env::var_os("VRMIFY_DATA") {
        if !v.is_empty() {
            let p = PathBuf::from(v);
            return std::path::absolute(&p).unwrap_or(p);
        }
    }
    if writable(root) {
        return root.to_path_buf();
    }
    let base = if let Some(a) = std::env::var_os("APPDATA") {
        PathBuf::from(a)
    } else if cfg!(target_os = "macos") {
        home_dir().join("Library").join("Application Support")
    } else if cfg!(windows) {
        home_dir()
    } else {
        std::env::var_os("XDG_DATA_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| home_dir().join(".local").join("share"))
    };
    let new = base.join("VRMify");
    let old = base.join("Model-To-VRM");
    if !new.exists() && old.is_dir() && std::fs::rename(&old, &new).is_err() {
        return old;
    }
    new
}

/// 启动后端和 HTTP 服务（绑定 127.0.0.1）。返回的句柄里带有实际端口和访问地址。
pub async fn serve(opts: ServeOptions) -> Result<RunningServer, ServeError> {
    let root = opts.root.unwrap_or_else(find_root);
    let root = std::path::absolute(&root).unwrap_or(root);
    let data_dir = opts.data_dir.unwrap_or_else(|| default_data_dir(&root));
    let data_dir = std::path::absolute(&data_dir).unwrap_or(data_dir);
    let backend = Backend::new(BackendConfig {
        root_dir: root.clone(),
        data_dir: data_dir.clone(),
        rules_ui: opts.rules_ui,
        uploads_dir: opts.uploads_dir,
        native: opts.native,
        max_upload_bytes: opts.max_upload_bytes,
    });
    backend.write_startup_log();
    let app = router(backend.clone());
    let listener = TcpListener::bind(("127.0.0.1", opts.port)).await?;
    let addr = listener.local_addr()?;
    let url = format!("http://127.0.0.1:{}/", addr.port());
    tokio::spawn(async move {
        if let Err(e) = axum::serve(listener, app).await {
            eprintln!("VRMify 服务异常退出：{e}");
        }
    });
    Ok(RunningServer {
        backend,
        addr,
        url,
        root_dir: root,
        data_dir,
    })
}

/// `serve` 的简写：只指定端口（其余全部用默认值 / 自动查找）。
pub async fn serve_on(port: u16) -> Result<RunningServer, ServeError> {
    serve(ServeOptions {
        port,
        ..ServeOptions::default()
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_root_points_to_repository_with_ui() {
        let root = find_root();
        assert!(root.join("ui").join("web").join("index.html").is_file());
        assert!(root
            .join("ui")
            .join("viewer")
            .join("viewer-core.js")
            .is_file());
    }

    #[test]
    fn default_data_dir_honours_env_override() {
        // 用唯一目录名，避免污染真实数据目录。
        let dir = std::env::temp_dir().join(format!("vrmify_srv_test_{}", util::random_hex(8)));
        // 只在当前测试进程里临时改环境变量；其它测试不依赖 VRMIFY_DATA。
        std::env::set_var("VRMIFY_DATA", &dir);
        let got = default_data_dir(Path::new("."));
        std::env::remove_var("VRMIFY_DATA");
        assert_eq!(got, std::path::absolute(&dir).unwrap());
    }
}
