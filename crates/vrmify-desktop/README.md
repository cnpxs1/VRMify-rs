# vrmify-desktop

VRMify 的桌面壳（Tauri 2）。启动时先在后台线程以 `native=true` 运行 `vrmify_server`
（HTTP 只监听 `127.0.0.1`），再把标题为 **VRMify** 的主窗口（默认 1280×820）加载到该地址。
窗口里就是现有的 `ui/web` + `ui/viewer` 页面；前端根据 `/api/state` 的 `native` 字段切换到
本机路径模式，不需要引入 Tauri JS API。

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
- **原生选文件**：`native=true` 时“添加文件/文件夹”调用 `/api/pick`，由 `rfd` 弹系统对话框并把
  原始路径直接 `add_paths`，不再走 `<input type=file>`。
- **原生拖放**：保留 Tauri 的拖放处理，在 `WindowEvent::DragDrop(DragDropEvent::Drop { paths, .. })`
  中把路径直接交给后端 `add_paths`（文件夹会递归展开）。不会把文件复制到上传目录。页面自身的
  HTML5 drop 处理在原生模式下不运行。
- **打开输出位置**：`/api/open` 调系统文件管理器（Windows `explorer /select,`、macOS `open -R`、
  Linux `xdg-open`）定位最新输出文件。
- **窗口状态**：通过 `tauri-plugin-window-state` 保存/恢复大小、位置、最大化和全屏状态
  （存在 Tauri 的应用配置目录，Windows 为 `%APPDATA%\com.vrmify.desktop`）。
- **关闭清理**：最后一个窗口关闭触发 `RunEvent::Exit`，桌面壳发出关停信号并等待服务线程调用
  `Backend::close()`；`close()` 会停止转换任务并删除本次会话的 `tmp_dir`（预览/解压缓存）。
  `ServerRuntime` 的 `Drop` 也会兜底执行同一清理。
- **上传**：桌面原生模式拒绝 `/api/upload`、`/api/upload/done`（403），不会把大文件读进内存。
  浏览器模式 `vrmify-serve` 仍用上传：服务端按请求体分块写入本请求独立的 `.part` 文件，默认单文件
  上限 4 GiB（`DEFAULT_MAX_UPLOAD_BYTES`），超限返回 413 并删除 `.part`；其他 JSON 接口有 32 MiB
  请求体上限。
- 没有使用 Tauri IPC 命令，因此没有 `capabilities` 权限清单；窗口状态插件只在 Rust 侧注册。
- 未制作安装包（`cargo tauri build` 需要另装 Tauri CLI 与打包工具）。

## 验证

```powershell
cargo test -p vrmify-desktop --bin vrmify-desktop   # native 状态、原始路径拖放、关停清理
cargo test -p vrmify-server                         # 流式上传/大小上限/native 拒绝上传/清理
```
