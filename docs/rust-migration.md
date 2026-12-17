# VRMify Rust 重写（方案 A）

目标：后端与转换核心改为 Rust；桌面壳用 Tauri；3D 预览继续使用现有
`ui/web` + `ui/viewer` + three-vrm。Python 实现只保留在独立的 oracle worktree 中作为对照基准，
dev 工作区不再包含它。

## 分层

```
vrmify-formats   格式读写（PMX、GLB/VRM、FBX、PSK、XPS、uemodel、压缩包、图像）
vrmify-rules     JSON 转换规则引擎
vrmify-core      领域层：vrmconv 各阶段、Tune、校验；不依赖 UI / 网络 / Tauri
vrmify-cli       clap 命令行（第一阶段的“前端”）
vrmify-api       传输无关的命令 / 事件模型（serde）
vrmify-server    可选：axum 暴露现有 /api/* 与长轮询事件
src-tauri        Tauri 壳，直接调用 vrmify-core 或加载本地 HTTP 页面
```

约束：

- `vrmify-core` 不得依赖 Tauri、axum、webview。
- 现有 `ui/web` 只通过 HTTP 接口与后端通信（见 `ui/server.py` 顶部列表），
  新后端的接口语义要与之一致；之后换成 Tauri command 时只换适配层。
- 磁盘数据格式保持兼容：`settings.json`、`edits.json`、`edits/`、预览缓存。
- 预览引擎沿用 three-vrm，不在迁移阶段更换；物理参数保持 VRM 原始语义。

## 对照测试

Python 实现是行为基准。`.docs` 目录下的参考模型（git 忽略）解压到
`.docs/extracted`；Python 生成的结果放 `.docs/baseline`，Rust 中间产物放
`.docs/parity`。

```powershell
py -3 tools/rust_parity/check_pmx.py     # 解析逐字段 + 写出逐字节对照
```

目前通过项（7 个参考 PMX，含 2 个道具模型）：

- PMX 读取：`Model` 全字段与 Python `pmxio.read_pmx` 一致。
- PMX 写出：Rust read→write 与 Python read→write 字节完全一致。

## 进度

- [x] Cargo workspace：`vrmify-formats` / `vrmify-rules` / `vrmify-core` / `vrmify-cli`
- [x] `formats/pmxio.py` 读取 + 写出 + `detect_winding` / `read_pmx_textures`
- [x] `convert/vrmconv/mathutil.py`、统一日志接口 `logging.rs`
- [x] `formats/vrmio.py`（GLB/glTF 容器 + 图片编解码）、`formats/imgio.py`、`textures.py` 的瘦身能力
- [x] `convert/rules/__init__.py`（Rust oracle 对照 202/202）
- [x] `convert/vrmconv/humanoid.py`、`skeleton.py`（7 个真实模型 humanoid 映射与 T-pose 对照一致）
- [x] `convert/vrmconv/mesh.py`（7 个真实模型权重全量对照一致）
- [x] `convert/vrmconv/autophys.py`、`checks.py`（7 个真实模型 needed/report 对照一致）
- [x] `convert/vrmconv/vrm_ext.py`
- [x] `convert/vrmconv/*`：materials / expressions / morphbake / springbone / springbone_v0
- [x] `convert/pmx2vrm.py` 主流程：`pmx2vrm.rs` + CLI `vrmify convert`
- [x] 7 个参考 PMX ×（VRM 1.0 / VRM 0.x）= **14/14 语义对照通过**
      （glTF JSON、accessor 数值、图片解码像素；PNG 重新编码导致字节不同）
- [x] Tune（`convert/vrm_edit.py`）：`vrm_edit.rs` + CLI `describe` / `apply`；
      14/14 基准的 describe 完全一致，apply（标题/表情/强度/视线/物理/缩略图/重复套用/空 edits 还原）语义与逐字节均一致
- [x] uemodel 输入链路（`formats/uemodelio.py` + `convert/uemodel2pmx.py`，含 ZSTD）
- [x] PSK/PSKX、XPS/XNALara 输入链路（`pskio.rs`、`xpsio.rs`、`psk2pmx.rs`、`xps2pmx.rs`）
- [x] FBX / unitypackage 输入链路（`fbx_reader`、`fbxout`、`unityasset`、`unitypackage_unpack`、`fbx2pmx`）
- [x] `pipeline.py` / `parallel.rs` / `archive.rs`：压缩包、输出目录、并发、其它格式选项
- [x] `ui/server.py` → Rust HTTP 后端 `vrmify-server`（`/api/*`、长轮询事件、预览缓存、Tune、规则、上传）
- [x] `ui/app.py` → Tauri 2 桌面壳 `vrmify-desktop`（Rust 启动 `vrmify-server`，WebView 加载 `ui/web` + three-vrm）
- [x] Tauri 原生集成：桌面后端 `native=true`，`/api/pick` 接回选文件/选文件夹；Tauri 拖放事件直接
      `add_paths` 原始路径（含文件夹）；窗口大小/位置/最大化状态用 `tauri-plugin-window-state` 保存恢复；
      最后一个窗口关闭时停掉服务并清理会话临时目录。浏览器模式上传改为分块流式落盘，默认单文件上限
      4 GiB，超限返回 413 并清理 `.part`。
- [x] `pmx_preview.py`：`pmx_preview.rs` + CLI `pmx-preview` + 服务器 target=pmx 直通预览；
      7/7 真实模型预览 GLB 语义对照通过
- [x] `logtext.py`：`logtext.rs`（320 条模板 + 参数/异常前缀匹配，模板表由 `tools/gen_logtext_templates.py` 从原版生成），服务端日志与错误 `en` / `error_en` 已接通
- [x] `longpath.py`：`vrmify-formats/longpath.rs`（`\\?\` / `\\?\UNC\` 前缀、短路径透传、`probe`）；外部解压工具（7-Zip / WinRAR / Bandizip / bsdtar）的命令行路径也走扩展长度形式；Rust 标准库文件 API 在 Windows 自带长路径处理
- [x] 服务端差异补齐：多文件按 `jobs` 并行转换（`parallel::run`，带权重/停止/进度）、压缩包成员与非 PMX 源的 `target=pmx` 预览（后台解压→必要时转 PMX→`pmx_preview`）
- [x] 撤掉 dev 的 Python 实现：Python 源码、测试、requirements、PyInstaller 脚本与旧 Python 工具迁出；
      只保留 Rust/Tauri、JS 前端和 Python QA/对照工具（QA 工具通过独立 oracle worktree 使用原版读取器）

## 运行 Rust 版

```powershell
cargo run -p vrmify-desktop                      # Tauri 桌面窗口（系统 WebView2）
cargo run -p vrmify-server -- --port 8765        # 浏览器模式：打开 http://127.0.0.1:8765
cargo run -p vrmify-cli -- convert model.pmx -o model.vrm [--spec 0x]
cargo run -p vrmify-cli -- describe model.vrm    # Tune 面板信息
cargo run -p vrmify-cli -- apply model.vrm edits.json --out tuned.vrm
```

`cargo test --workspace`：单元/集成测试全部通过（2 个既有 doctest ignored）。

### 最终回归（2026-12-17）

- `check_pmx.py`：7/7（读取逐字段 + 写出逐字节）
- `check_rules.py`：202/202
- `check_skeleton.py`：7/7（humanoid / T-pose）
- `check_mesh.py`：7/7
- `check_autophys_checks.py`：7/7（含合成无刚体模型 synthesize）
- `check_materials.py`：7/7
- `check_expressions.py`：7 个模型、373 个表情、0 不一致
- `check_pmx_preview.py`：7/7（PMX 直通预览 GLB）
- `compare_vrm.py`：7 个 PMX × VRM 1.0/0.x = 14/14 语义一致
- `check_vrm_edit.py`：Tune 14/14（describe、apply、重复套用、空 edits 还原）

Rust 运行时与 Python 已解耦：`crates/` 中没有任何运行时代码调用 Python；
实测在把 `PATH` 限制为 `C:\Windows\System32;C:\Windows`（找不到 `py`/`python`）时
`vrmify.exe convert ...` 仍成功写出 VRM。dev 工作区已没有 `convert/`、`formats/`、`tests/` 等
Python 实现；它们只存在于独立的 `VRMify-oracle` worktree，供 `tools/rust_parity` 和 QA 工具读取。

对照脚本（.docs 参考模型在本地，不入库）：

```powershell
py -3 tools/rust_parity/check_pmx.py       # PMX 读写逐字节
py -3 tools/rust_parity/check_rules.py     # 规则 202/202
py -3 tools/rust_parity/check_skeleton.py  # humanoid / T-pose
py -3 tools/rust_parity/check_mesh.py
py -3 tools/rust_parity/check_autophys_checks.py
py -3 tools/rust_parity/check_materials.py
py -3 tools/rust_parity/check_expressions.py
py -3 tools/rust_parity/compare_vrm.py     # 14 份 VRM 1.0/0.x 基线语义对照
py -3 tools/rust_parity/check_vrm_edit.py  # Tune 14/14
py -3 tools/rust_parity/check_pmx_preview.py  # PMX 直通预览 7/7
```

## 已知 Rust 版与 Python 版差异（尚未补齐）

- 浏览器模式可用；Tauri 窗口使用系统 WebView2，并以 `native=true` 运行后端（原生对话框、原生路径拖放）。
- 尚未构建安装包（bundle），新的 Rust/Tauri 发布流程也还未接入（旧 Python release workflow 已移除）。

已知有意差异：Rust 的 `human_b` 用 `BTreeMap`，VRM 0.x 扩展里的
`humanoid.humanBones` 与 `blendShapeGroups` 数组顺序与 Python 不同（按名字解释，
顺序无语义）；对照脚本对这两个数组排序后比较。图片 PNG 编码器不同（像素相同）。

## 与 Python 的有意差异

- PMX 写出时冲击表情（morph kind 10）按规范写 `local` 字节。Python 写出侧漏了
  这个字节，和它自己的读取侧不一致；参考模型里没有这类表情，因此对照结果一致。
