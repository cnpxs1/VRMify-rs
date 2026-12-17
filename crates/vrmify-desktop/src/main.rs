//! VRMify 桌面壳（Tauri 2）。
//!
//! 启动时先在后台线程里运行 `vrmify_server`（只监听 `127.0.0.1`，以 native 模式运行），再把
//! Tauri 主窗口加载到该本机地址，因此界面仍是现有 `ui/web` + `ui/viewer`。原生模式的选文件、
//! 拖放、打开输出位置都直接操作本机路径，不再复制到浏览器上传目录。
//!
//! 端口选择顺序：命令行 `--port <端口>` / `--port=<端口>` → 环境变量 `VRMIFY_PORT` → 系统分配
//! 空闲端口（默认，避免与已经在运行的浏览器模式服务冲突）。传 `0` 同样表示系统分配。
//! 仓库根目录由 `vrmify_server::find_root` 查找，也可以用 `VRMIFY_ROOT` 指定。

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
#![forbid(unsafe_code)]

use std::io;
use std::path::PathBuf;
use std::sync::{mpsc, Arc, Mutex, MutexGuard};
use std::time::Duration;

use tauri::{DragDropEvent, RunEvent, WebviewUrl, WebviewWindowBuilder, WindowEvent};
use tauri_plugin_window_state::StateFlags;
use vrmify_server::{Backend, ServeOptions};

/// 窗口默认宽度（逻辑像素）。
const WINDOW_WIDTH: f64 = 1280.0;
/// 窗口默认高度（逻辑像素）。
const WINDOW_HEIGHT: f64 = 820.0;
/// 窗口最小宽度（逻辑像素）。
const WINDOW_MIN_WIDTH: f64 = 960.0;
/// 窗口最小高度（逻辑像素）。
const WINDOW_MIN_HEIGHT: f64 = 600.0;
/// 等待后台服务启动的最长时间。
const SERVER_START_TIMEOUT: Duration = Duration::from_secs(30);

/// 读取端口配置：`--port` 优先于 `VRMIFY_PORT`，都没给时返回 `0`（由系统分配空闲端口）。
fn requested_port() -> Result<u16, String> {
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let value = if arg == "--port" {
            args.next()
                .ok_or_else(|| "参数 --port 缺少端口号".to_string())?
        } else if let Some(value) = arg.strip_prefix("--port=") {
            value.to_string()
        } else {
            continue;
        };
        return value
            .parse::<u16>()
            .map_err(|_| format!("无效端口号：{value}（应为 0–65535）"));
    }
    match std::env::var("VRMIFY_PORT") {
        Ok(value) if !value.trim().is_empty() => value
            .trim()
            .parse::<u16>()
            .map_err(|_| format!("环境变量 VRMIFY_PORT 不是有效端口：{value}")),
        _ => Ok(0),
    }
}

/// 已启动、正在运行的本机服务句柄。`shutdown` 通知服务线程退出并完成临时文件清理。
struct ServerRuntime {
    url: String,
    backend: Arc<Backend>,
    shutdown: Option<tokio::sync::oneshot::Sender<()>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl ServerRuntime {
    fn shutdown(&mut self) {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl Drop for ServerRuntime {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct StartedServer {
    url: String,
    backend: Arc<Backend>,
    shutdown: tokio::sync::oneshot::Sender<()>,
}

type SharedServer = Arc<Mutex<Option<ServerRuntime>>>;

fn lock_server(shared: &SharedServer) -> MutexGuard<'_, Option<ServerRuntime>> {
    shared
        .lock()
        .unwrap_or_else(|evaluate| evaluate.into_inner())
}

fn stop_server(shared: &SharedServer) {
    let runtime = lock_server(shared).take();
    if let Some(mut runtime) = runtime {
        runtime.shutdown();
    }
}

/// 把 Tauri 收到的原生拖放路径交给后端；目录由后端递归展开，不经过上传。
fn queue_dropped_paths(shared: &SharedServer, paths: &[PathBuf]) {
    if paths.is_empty() {
        return;
    }
    let backend = lock_server(shared)
        .as_ref()
        .map(|runtime| runtime.backend.clone());
    let Some(backend) = backend else {
        return;
    };
    let paths: Vec<String> = paths
        .iter()
        .map(|path| path.to_string_lossy().into_owned())
        .collect();
    let _ = std::thread::Builder::new()
        .name("vrmify-drop".to_string())
        .spawn(move || {
            backend.add_paths(&paths);
        });
}

/// 桌面窗口启动的后端默认使用原生模式。
fn start_server(port: u16) -> Result<ServerRuntime, String> {
    start_server_with(ServeOptions {
        port,
        native: true,
        ..ServeOptions::default()
    })
}

/// 在独立线程和 tokio 运行时里启动本机 HTTP 服务，返回界面地址和服务句柄。
fn start_server_with(options: ServeOptions) -> Result<ServerRuntime, String> {
    let (tx, rx) = mpsc::sync_channel::<Result<StartedServer, String>>(1);
    let thread = std::thread::Builder::new()
        .name("vrmify-server".to_string())
        .spawn(move || {
            let runtime = match tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
            {
                Ok(runtime) => runtime,
                Err(err) => {
                    let _ = tx.send(Err(format!("创建后端异步运行时失败：{err}")));
                    return;
                }
            };
            runtime.block_on(async move {
                let port = options.port;
                match vrmify_server::serve(options).await {
                    Ok(server) => {
                        let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel();
                        let _ = tx.send(Ok(StartedServer {
                            url: server.url.clone(),
                            backend: server.backend.clone(),
                            shutdown: shutdown_tx,
                        }));
                        // 窗口关闭时收到退出信号，停掉后端并清理本次会话的临时目录。
                        let _ = shutdown_rx.await;
                        server.backend.close();
                    }
                    Err(err) => {
                        let _ = tx.send(Err(format!(
                            "启动 VRMify 本机服务失败（端口 {port}）：{err}"
                        )));
                    }
                }
            });
        })
        .map_err(|err| format!("创建后端线程失败：{err}"))?;

    let started = match rx.recv_timeout(SERVER_START_TIMEOUT) {
        Ok(started) => started,
        Err(err) => {
            drop(rx);
            let _ = thread.join();
            return Err(format!("等待 VRMify 本机服务启动超时或中断：{err}"));
        }
    };
    match started {
        Ok(started) => Ok(ServerRuntime {
            url: started.url,
            backend: started.backend,
            shutdown: Some(started.shutdown),
            thread: Some(thread),
        }),
        Err(err) => {
            let _ = thread.join();
            Err(err)
        }
    }
}

/// 组装并运行 Tauri 应用：先启动后端，再创建加载该地址的主窗口。
fn run() -> Result<(), String> {
    let port = requested_port()?;
    let shared: SharedServer = Arc::new(Mutex::new(None));
    let shared_setup = shared.clone();
    let shared_events = shared.clone();

    let app = tauri::Builder::default()
        // 保存并恢复窗口大小、位置、最大化/全屏状态，下次打开沿用上次布局。
        .plugin(
            tauri_plugin_window_state::Builder::default()
                .with_state_flags(
                    StateFlags::SIZE
                        | StateFlags::POSITION
                        | StateFlags::MAXIMIZED
                        | StateFlags::FULLSCREEN,
                )
                .build(),
        )
        .on_window_event(move |_window, event| {
            if let WindowEvent::DragDrop(DragDropEvent::Drop { paths, .. }) = event {
                queue_dropped_paths(&shared_events, paths);
            }
        })
        .setup(move |app| {
            let runtime = start_server(port).map_err(io::Error::other)?;
            let url = runtime.url.parse().map_err(|err| {
                io::Error::new(io::ErrorKind::InvalidData, format!("后端地址无效：{err}"))
            })?;
            WebviewWindowBuilder::new(app, "main", WebviewUrl::External(url))
                .title("VRMify")
                .inner_size(WINDOW_WIDTH, WINDOW_HEIGHT)
                .min_inner_size(WINDOW_MIN_WIDTH, WINDOW_MIN_HEIGHT)
                .resizable(true)
                .center()
                // 保持 Tauri 的原生拖放处理开启：drop 事件由上面的 window event 接住并直接
                // 把本机路径加入后端，不再走 HTML5 文件上传。
                .build()?;
            *lock_server(&shared_setup) = Some(runtime);
            Ok(())
        })
        .build(tauri::generate_context!());
    let app = match app {
        Ok(app) => app,
        Err(err) => {
            stop_server(&shared);
            return Err(format!("创建 VRMify 桌面窗口失败：{err}"));
        }
    };
    let shared_run = shared.clone();
    app.run(move |_app_handle, event| {
        if matches!(event, RunEvent::Exit) {
            stop_server(&shared_run);
        }
    });
    // 兜底：正常退出回调已经清理；即使回调未触发，也保证服务线程收尾。
    stop_server(&shared);
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("{err}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "vrmify_desktop_{tag}_{}_{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn native_server_reports_native_mode_adds_dropped_paths_and_cleans_up() {
        let dir = temp_dir("native");
        let runtime = start_server_with(ServeOptions {
            port: 0,
            rules_ui: false,
            root: Some(vrmify_server::find_root()),
            data_dir: Some(dir.join("data")),
            uploads_dir: Some(dir.join("uploads")),
            native: true,
            max_upload_bytes: 1024,
        })
        .expect("启动本机服务");

        assert!(runtime.url.starts_with("http://127.0.0.1:"));
        let state = runtime.backend.state();
        assert_eq!(state["native"], true);
        assert_eq!(state["features"]["max_upload_bytes"], 1024);

        let preview_dir = runtime.backend.tmp_dir.clone();
        std::fs::write(preview_dir.join("leftover.part"), b"x").unwrap();
        assert!(preview_dir.is_dir());

        // 原生拖放走 backend.add_paths：保留源路径，不复制到上传目录。
        let dropped = dir.join("dropped.pmx");
        std::fs::write(&dropped, b"not a real pmx").unwrap();
        let backend = runtime.backend.clone();
        let shared: SharedServer = Arc::new(Mutex::new(Some(runtime)));
        queue_dropped_paths(&shared, std::slice::from_ref(&dropped));
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        loop {
            let st = backend.state();
            if let Some(first) = st["files"].as_array().and_then(|files| files.first()) {
                assert_eq!(
                    PathBuf::from(first["path"].as_str().unwrap()),
                    std::path::absolute(&dropped).unwrap()
                );
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "拖放的文件应在超时前加入列表"
            );
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(std::fs::read_dir(dir.join("uploads"))
            .unwrap()
            .next()
            .is_none());

        stop_server(&shared);
        assert!(!preview_dir.exists(), "关闭窗口后应清理会话临时目录");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
