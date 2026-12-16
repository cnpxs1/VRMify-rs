# vrmify-desktop

VRMify 的桌面壳（Tauri 2）。启动时先在后台线程运行 `vrmify_server`（HTTP 只监听 `127.0.0.1`），
再把标题为 **VRMify** 的主窗口（默认 1280×820）加载到该地址。窗口里就是现有的
`ui/web` + `ui/viewer` 页面，因此前端不需要引入 Tauri API，也不需要改动。

## 环境要求

- Rust 1.85 及以上（当前仓库用 Rust 1.100.1 验证）。
- Windows 10/11 需要系统已安装 Microsoft Edge WebView2 Runtime（Windows 11 通常自带）。
- 不需要预装 `cargo-tauri`、也不依赖 npm：直接使用根目录的 Cargo workspace 构建即可。

## 构建与运行

```powershell
# 只检查编译
cargo check -p vrmify-desktop

# 调试版（带控制台，方便看启动错误）
cargo run -p vrmify-desktop

# 构建 exe
cargo build -p vrmify-desktop
.\target\debug\vrmify-desktop.exe
```

发布版请用 `cargo build -p vrmify-desktop --release`。发布版在 Windows 上使用 GUI 子系统，
不会弹出额外的控制台窗口；启动失败时进程以非零状态退出（需要看输出时请用调试版）。

## 配置

| 来源 | 说明 |
| --- | --- |
| `--port <端口>` / `--port=<端口>` | 指定本机 HTTP 端口，优先级最高；`0` 表示由系统分配空闲端口。 |
| 环境变量 `VRMIFY_PORT` | 未传 `--port` 时使用。 |
| 默认 | 端口 `0`：由系统分配一个空闲端口，避免与正在运行的浏览器模式（8765）冲突。 |
| 环境变量 `VRMIFY_ROOT` | 指定包含 `ui/web` 的仓库根目录；不设时由 `vrmify_server::find_root` 自动查找。 |
| 环境变量 `VRMIFY_DATA` | 透传给 `vrmify_server`：设置 / 调整 / 规则等数据目录。 |

仓库根目录的自动查找顺序是：`VRMIFY_ROOT` → exe 的各级父目录 → 当前工作目录的各级父目录 →
编译时的仓库路径。把 exe 复制到仓库外运行时，如果找不到界面文件，请设置 `VRMIFY_ROOT` 指向仓库根目录。

## 说明

- `tauri.conf.json` 中的 `frontendDist` 指向 `../../ui/web`，供 Tauri 的编译期资源配置使用；
  运行时窗口实际加载的是后台服务给出的 `http://127.0.0.1:<端口>/` 地址，因此
  `/viewer/`、`/api/*`、`/file/*` 等路由走的都是 `vrmify_server`。
- 窗口关闭了 Tauri 的文件拖放拦截（`disable_drag_drop_handler()`），保留页面原本在浏览器模式下
  使用的 HTML5 拖放上传（`ui/web/files.js` 依赖 `dataTransfer`）。
- 没有使用 Tauri 命令或插件，因此没有 `capabilities` 权限清单。
- 当前只验证 `cargo check` / `cargo build` 与直接运行 exe；未制作安装包（`cargo tauri build`
  需要另装 Tauri CLI 与打包工具）。退出窗口即结束进程，后台服务线程随进程一起结束。
