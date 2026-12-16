# VRMify Rust 重写（方案 A）

目标：后端与转换核心改为 Rust；桌面壳用 Tauri；3D 预览继续使用现有
`ui/web` + `ui/viewer` + three-vrm。迁移期间 Python 实现保留为 oracle（对照基准），
对照测试通过后逐步撤掉 Python。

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
- [ ] `logtext.py`、`pmx_preview.py`、`longpath.py`（可选/后续）
- [ ] `ui/server.py` → Rust API；Tauri 壳 + 现有前端
- [ ] 对照测试全部通过后撤掉 Python

已知有意差异：Rust 的 `human_b` 用 `BTreeMap`，VRM 0.x 扩展里的
`humanoid.humanBones` 与 `blendShapeGroups` 数组顺序与 Python 不同（按名字解释，
顺序无语义）；对照脚本对这两个数组排序后比较。图片 PNG 编码器不同（像素相同）。

## 与 Python 的有意差异

- PMX 写出时冲击表情（morph kind 10）按规范写 `local` 字节。Python 写出侧漏了
  这个字节，和它自己的读取侧不一致；参考模型里没有这类表情，因此对照结果一致。
