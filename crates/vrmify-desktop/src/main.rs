//! VRMify 桌面壳（Tauri 2）。
//!
//! 启动时先在后台线程里运行 `vrmify_server`（只监听 `127.0.0.1`），再把 Tauri 主窗口加载到该
//! 本机地址，因此界面仍是现有 `ui/web` + `ui/viewer`，不需要修改前端代码。
//!
//! 端口选择顺序：命令行 `--port <端口>` / `--port=<端口>` → 环境变量 `VRMIFY_PORT` → 系统分配
//! 空闲端口（默认，避免与已经在运行的浏览器模式服务冲突）。传 `0` 同样表示系统分配。
//! 仓库根目录由 `vrmify_server::find_root` 查找，也可以用 `VRMIFY_ROOT` 指定。

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::io;
use std::sync::mpsc;
use std::time::Duration;

use tauri::{WebviewUrl, WebviewWindowBuilder};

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

/// 在独立线程和 tokio 运行时里启动本机 HTTP 服务，返回界面地址。
///
/// 服务启动后该线程会一直存活（`serve` 已把 HTTP 服务挂到运行时上），进程退出时随操作系统结束。
fn start_server(port: u16) -> Result<String, String> {
    let (tx, rx) = mpsc::sync_channel::<Result<String, String>>(1);
    std::thread::Builder::new()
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
                let options = vrmify_server::ServeOptions {
                    port,
                    ..vrmify_server::ServeOptions::default()
                };
                match vrmify_server::serve(options).await {
                    Ok(server) => {
                        let _ = tx.send(Ok(server.url.clone()));
                        // 保持服务句柄和运行时存活，直到窗口关闭、进程退出。
                        let _server = server;
                        std::future::pending::<()>().await;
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

    match rx.recv_timeout(SERVER_START_TIMEOUT) {
        Ok(result) => result,
        Err(err) => Err(format!("等待 VRMify 本机服务启动超时或中断：{err}")),
    }
}

/// 组装并运行 Tauri 应用：先启动后端，再创建加载该地址的主窗口。
fn run() -> Result<(), String> {
    let port = requested_port()?;
    tauri::Builder::default()
        .setup(move |app| {
            let url = start_server(port).map_err(io::Error::other)?;
            let url = url.parse().map_err(|err| {
                io::Error::new(io::ErrorKind::InvalidData, format!("后端地址无效：{err}"))
            })?;
            WebviewWindowBuilder::new(app, "main", WebviewUrl::External(url))
                .title("VRMify")
                .inner_size(WINDOW_WIDTH, WINDOW_HEIGHT)
                .min_inner_size(WINDOW_MIN_WIDTH, WINDOW_MIN_HEIGHT)
                .resizable(true)
                .center()
                // 关闭 Tauri 的路径拖放拦截，让页面按浏览器模式自己处理 HTML5 拖放上传
                // （ui/web/files.js 的 drop 事件依赖 dataTransfer）。
                .disable_drag_drop_handler()
                .build()?;
            Ok(())
        })
        .run(tauri::generate_context!())
        .map_err(|err| format!("运行 VRMify 桌面窗口失败：{err}"))
}

fn main() {
    if let Err(err) = run() {
        eprintln!("{err}");
        std::process::exit(1);
    }
}
