# Rust 版性能分析（第一轮：阶段分解与贴图处理）

测试模型：`星穹铁道—昔涟5.pmx`（参考模型里最重：55,830 顶点、64 个 primitive、
16 张贴图 + 2 张自定义 toon，含 4096×2048 RGBA PNG）。本机 Windows，Python 3.15.3
+ Pillow 13.0.0，Rust 1.100.1 release。

端到端 CLI 对照（3 次中位数）：Python 1.60 s，Rust release 1.33 s，单模型约 1.2×。

> **优化已实施**：见文末「优化结果」。上面是优化前的阶段分析与发现。

## 每阶段耗时（单次代表运行，单位 ms）

Python 在进程内 `convert(..., log=None)` 插桩；Rust 设 `VRMIFY_PROFILE=1` 后输出
`PROFILE<TAB>阶段<TAB>毫秒`。墙钟有 ±15% 左右噪声，看占比即可。

| 阶段 | Python | Rust | 备注 |
|---|---:|---:|---|
| 读 PMX / 规则 / 朝向 / 缩放 | ~81 | ~44 | Rust 拆成 read_pmx 30 + setup 14 |
| 权重与骨架预处理 | ~176 | 62 | Python 含 mesh.vertex_weights 77、mirror 51 等 |
| T-pose + 绕序 | ~54 | 6 | Rust 快约 8× |
| NodeTree / humanoid / autophys | ~0 | ~0.2 | 可忽略 |
| split_partial + checks.report | ~21 | 20 | 持平 |
| SpringBone | ~61 | 8 | Rust 快约 8× |
| prune / 节点 / 视线范围 | ~10 | 6 | |
| 展开表情 + gaze + add_extras | ~59 | 17.5 | |
| MaterialBuilder::new | 很小 | 0.1 | |
| **贴图预读 prefetch** | **246（墙钟）** | **787** | **Python 用 4 线程；Rust 目前顺序** |
| **build_primitives** | **372** | **134** | Python 含 make→used_alpha 170；Rust 约快 2.8× |
| finalize / 写 accessor | ~9 | 4 | |
| build_expressions | 94 | 22 | |
| group/build meshes | <1 | 0.7 | |
| 组装 glTF + VRM 扩展 + 写 GLB | ~24 | ~23 | write_glb 24 vs 16 |
| 其余收尾 | ~74 | ~0.1 | |
| **合计（墙钟）** | **~1281 ms** | **~1137 ms** | Rust 阶段和；CLI 中位分别为 1600 / 1330 ms |

结论：除贴图预读外，Rust 各阶段基本都更快（T-pose、SpringBone、build_primitives、
build_expressions 明显）。**Rust 当前慢在贴图预读，占其总时间约 69%；Python 只有 19%。**
`MaterialBuilder::prefetch(threads)` 的 Rust 实现把 `_threads` 忽略了（顺序执行），
而 Python 版用 `ThreadPoolExecutor(min(threads, total))`、默认 threads=4。

## 贴图预读内部

Python `_load` 每张图只 `Image.open` 一次（4 线程），单次样本里各调用墙钟合计约
796 ms（线程时间，非总墙钟），实际 `prefetch` 墙钟 246 ms。
Rust `prefetch` 顺序执行，按贴图的 `load()` 总耗时合计约 787 ms，与 Python 的
“线程时间总和”几乎相等——**不是 Rust 单次解码更慢，而是没有并行**。

Rust 顺序 `load()` 里最重的几张（ms，来自 `PROFILE_TEX`）：

| 贴图 | 读取+格式转换 | png_alpha_stats | alpha_grid | 总计 |
|---|---:|---:|---:|---:|
| 衣2.png (4096×2048 RGBA) | 2.2 | 92.4 | 120.9 | 217.6 |
| 衣3.png (4096×2048 RGBA) | 0.5 | 45.0 | 84.9 | 130.8 |
| 衣5.png (4096×2048 RGBA) | 0.6 | 44.7 | 84.5 | 130.2 |
| 纱.png (2048×2048 RGBA) | 2.0 | 42.3 | 63.4 | 109.0 |
| 衣.png (4096×2048 RGBA) | 2.5 | 103.2 | 0 | 108.3 |
| 颜赤.tga (1024×1024 RGBA) | 39.8 | 4.6 | 8.9 | 53.3 |
| 其余 10 张贴图 + 2 张 toon | | | | 约 38 |
| **合计** | | **约 341** | **约 366** | **787.3** |

透明 PNG 的 `png_alpha_stats`（整图 RGBA 解码）+ `alpha_grid`（又整图解码一次）
占了大头：**同一张透明 PNG 被解码两次**。例如 衣2.png：alpha 92 ms + grid 121 ms；
其中 `alpha_grid` 的 `decode_rgba` 单独微基准是 107 ms。4 张 4096×2048 RGBA 和
纱.png 都走了这两步。Python 在同一 `Image.open` 里拿 alpha 通道后，直方图与网格复用，
不重复解码。

## PNG 解码 / 编码微基准（同一 RGBA 数据）

| 文件 | Rust alpha_stats | Rust alpha_grid | Rust decode_rgba | Rust encode_png | Python PIL 解码(→RGBA) | Python PIL PNG 编码 |
|---|---:|---:|---:|---:|---:|---:|
| 衣2.png | 84.8 | 125.9 | 106.8 | 641.2 | 191.0 | 867.5 |
| 衣3.png | 49.4 | 94.0 | 82.2 | 250.2 | 84.7 | 326.2 |
| 纱.png | 52.4 | 76.5 | 64.6 | 462.5 | 97.3 | 484.0 |
| 髪.png | 0（无 alpha） | 55.1 | 47.8 | 365.1 | 69.3 | 445.9 |
| 颜赤.tga | — | — | 7.6 | 38.2 | 12.3 | 33.3 |
| 31.bmp | — | — | 0.7 | 2.4 | 0.8 | 4.2 |

- 单次解码两边同量级；Rust 的 PNG 编码比 Pillow 略快，但绝对值很大（4096×2048
  RGBA 要 0.4–0.6 s）。**默认转换只在非 PNG 贴图（TGA/BMP 等）转 PNG 时编码**，
  本模型只有颜赤.tga 一张，所以编码不是默认路径主因；开启 `--tex-max`/`--tex-jpeg`
  或输入大量 BMP/TGA 时才需要重点优化。
- 缩略图：转换器只是把 WebView 传来的 PNG 原样写盘 / 嵌进 VRM（`vrm_edit` 不做解码、
  缩放或重新编码），所以不在这条转换耗时里；真正的截图编码在 three.js/WebView 内。

## 优先优化项（待做）

1. **Rust `prefetch` 真正并行**（`std::thread::scope` 或线程池，按 `threads` 参数）：
   按 Python 4 线程的实测并行收益，787 ms 可望降到 250 ms 左右，直接使整体从
   ~1.14 s 降到 ~0.6 s。
2. **透明 PNG 解码一次复用**：`png_alpha_stats` 得到 RGBA 后直接用它做 alpha 直方图
   与 `alpha_grid`，省掉约 366 ms 的第二次整图解码；可与 1 叠加。
3. 若之后要优化 PNG 编码：目前 `png_from_rgba` 对大图很慢（约 0.4–0.6 s/张），
   换更快的压缩级别或编码器前先确认 `--tex-max` / `--tex-jpeg` 的实际使用频率。

## 复现

```powershell
# Rust 阶段 + 每张贴图耗时（stderr 输出 PROFILE / PROFILE_TEX）
$env:VRMIFY_PROFILE='1'
target\release\vrmify.exe convert <昔涟5.pmx> --out out.vrm --quiet 2>profile.txt

# Rust 贴图微基准
cargo run --release -p vrmify-core --example tex_bench -- <图片...>
```

`.docs/stage_profile.py`（Python 插桩）与 `.docs/profile_textures_py.py` 是本次测量用的
临时脚本（.docs git 忽略）；Rust 阶段计时与微基准代码已经入库。

## 优化结果

已实现两项（都在 `crates/vrmify-core/src/materials.rs`）：

1. **`prefetch` 真正并行**：用 `std::thread::scope` + 共享原子下标动态取任务
   （避免静态分块时最大贴图和一堆小图落在同一块）。`threads` 参数现在生效。
2. **透明 PNG 只解码一次**：对 PNG color type 4/6 用 `vrmio::decode_rgba` 解出 RGBA
   后直接算 alpha 统计，`alpha_grid_rows` 复用同一份像素；不再让 `alpha_grid` 再解一次。
   其它颜色类型仍走原 `png_alpha_stats` 路径。

优化后实测（同一台机器，期间系统有负载波动，看量级）：

- `星穹铁道—昔涟5.pmx` 阶段计时：**prefetch 787 ms → 244 ms**（3.2×）；
  阶段合计 **1137 ms → 682 ms**。直接测 Rust CLI（无 psutil 轮询、5 次中位）：
  昔涟5 **0.503 s**、少女 0.384 s、镰 0.070 s。
- `perf_bench.py` 全量重跑：Rust 14 次转换合计 **9.22 s → 5.99 s**；
  与同一轮 Python 合计 15.78 s 相比 **约 2.6×**（VRM1 2.35×、VRM0 2.94×；
  之前是约 1.6×）。该脚本测到的 Python 自身也有 ±15% 波动。
- **内存代价**：并行解码 + 持有 RGBA 让 Rust 峰值 RSS 上升。基准脚本里 Rust 中位
  RSS 约 **122 MB → 203 MB**，昔涟5 的峰值约 **189 MB → 315 MB**（Python 约 230–240 MB）。
  原因：4 个线程同时各自持有一张 4096×2048 的 RGBA 像素缓冲（`decode_rgba` 还会先建
  flat 再转 `Vec<Vec<[u8;4]>>`，有额外临时分配）。
- 正确性：优化后 7 个参考 PMX × 2 规格 VRM 输出仍 **14/14 语义一致**；
  `cargo test --workspace` 全部通过。

后续若要把内存降回去：给 `vrmio` 增加直接返回 flat RGBA 的解码函数，`materials::
load` 用 flat 数据算 alpha 统计与网格，省掉 `Vec<Vec<[u8;4]>>` 的额外分配；
或按贴图像素大小限制并行度 / 在大图时把 `threads` 降到 2。

## 第二轮：降低内存而保持速度

已实现：

3. **flat RGBA**：`vrmio::decode_rgba_flat` 返回连续的 `Vec<u8>`（每像素 4 字节），
   `materials::load` 直接用它算 alpha 统计与网格，不再构造 `Vec<Vec<[u8;4]>>`。
   `decode_rgba` 保留原 API，内部改为调用 flat 再分行。
4. **不重复存一份贴图字节**：`LoadedTexture.slim` 改成 `Option<(Vec<u8>, String)>`；
   优化器未激活（默认 tex_max=0、tex_jpeg=false）时不再 `data.clone()`。启用瘦身时行为不变。

第二轮结果（同一基准脚本）：

- 昔涟5：`tex_prefetch` **244 → 169 ms**（相对最初 787 ms 共 4.7×）；
  阶段合计 **682 → ~539 ms**。
- `perf_bench.py`：Rust 14 次合计 **5.99 → 5.76 s**；同轮 Python 15.71 s，整体 **≈2.7×**
  （VRM1 2.74×、VRM0 2.71×）。
- 内存回到 Python 同量级：Rust 中位 RSS **203 → 149/144 MB**（Python 135/140 MB）；
  昔涟5 峰值 **315 → 228 MB**（Python 约 247 MB）。相比第一轮优化，峰值降低约 28%。
- 回归：7 个模型 × 2 规格仍 **14/14 语义一致**；`check_materials.py` 7/7；
  `cargo test --workspace` 全部通过。

## 预览路径的主要耗时

### 普通 VRM 预览（默认 target=vrm）

服务端预览就是在后台线程里跑一次临时 VRM 转换（同样的转换流程，只是输出到临时目录，
并带上 Tune edits）。优化后昔涟5的一次阶段采样（ms，合计约 539）：

| 阶段 | ms | 占比 |
|---|---:|---:|
| tex_prefetch | 168.8 | 31% |
| build_primitives | 142.6 | 27% |
| weights_skeleton | 59.4 | 11% |
| read_pmx | 34.2 | 6% |
| build_expressions | 23.5 | 4% |
| gaze+flatten_morphs | 22.2 | 4% |
| split_partial+checks | 19.9 | 4% |
| write_glb | 16.4 | 3% |
| rules+setup | 14.6 | 3% |
| springbone | 8.9 | 2% |
| apply_tpose+winding | 7.2 | 1% |
| 其它 | ~30 | 6% |

最大头仍是贴图预读，其次是 build_primitives；CLI 直接测墙钟约 0.5–0.6 s。
相同选项/规则指纹的预览命中缓存时约 0，改选项会换 key 重新走上面的完整流程。

### “只转 PMX”的 PMX 直通预览

`target=pmx` 走的是 `pmx_preview::build_glb`，不做 VRM 转换。昔涟5的一次采样：
**墙钟约 0.99 s，阶段合计 931 ms**：

| 阶段 | ms | 占比 |
|---|---:|---:|
| tex_prefetch | 642.0 | 69% |
| build_primitives | 157.9 | 17% |
| read_pmx | 40.9 | 4% |
| vertex_morphs | 34.0 | 4% |
| setup_weights | 23.7 | 3% |
| write_glb | 23.6 | 3% |
| write_accessors / nodes / ibm / build_meshes | ~9 | 1% |

**这里是目前预览的最大问题**：`PreviewOptions::default()` 的 `threads` 是 **1**，
服务端 `preview_locked` 的 PMX 分支传的正是 `PreviewOptions::default()`；也就是说
贴图预读是顺序跑的（642 ms）。Python 服务端 `_run_pmx_preview` 会显式传
`threads=parallel.threads()`（4）；对照实测 Python PMX 预览 threads=1 约 1.6–1.9 s，
threads=4 约 1.0 s。Rust 用 1 线程已经约 1.0 s，如果把服务端也改成传 4 线程，
预计预读可降到 ~170 ms、总时间约 0.5 s。已按此修改 `backend.rs` 的调用
（`PreviewOptions { threads: vrmify_core::parallel::threads(), ..Default::default() }`），
CLI `pmx-preview` 也改为用 `parallel::threads()`。

### 实测 HTTP 预览与 dev/release 差异

同一台机器、昔涟5、`target=vrm`，从 `POST /api/preview` 到拿到可用 URL：

| 服务端二进制 | 就绪耗时 | 下载 25.7 MB VRM |
|---|---:|---:|
| release `vrmify-serve.exe` | **0.785 s** | 0.073 s |
| debug `vrmify-serve.exe` | **6.936 s** | 0.085 s |

同轮直接 CLI 转换：release ~0.98 s，debug ~6.83 s（另有首次 10.9 s 的冷启动）。
当前运行的 Tauri 桌面进程是 `target/debug/vrmify-desktop.exe`（debug 构建），
因此实际 UI 预览 >2 s 是 debug 未优化导致的，不是 release 的优化失效。
要用真实性能需构建/运行 release：`cargo build --release -p vrmify-desktop`
（本轮之前还没有生成 release 的 Tauri 可执行文件）；以 release 服务端实测为
0.785 s 就绪 + 0.073 s 下载，WebView 解析/首帧渲染尚未单独计时。

### 预览优化（已实施）

1. **PMX 直通预览并行**：服务端 PMX 分支和 CLI `pmx-preview` 的 `PreviewOptions.threads`
   改为 `parallel::threads()`（本机 4）。CLI 实测：
   - 昔涟5：**0.994 → 0.575 s**（4 次中位）；
   - 少女：0.856 → 0.479 s；
   - release 服务端 `target=pmx` 从请求到拿到 URL：**0.50 s**（之后下载 0.075 s）。
   - `check_pmx_preview.py` 7/7 仍一致。
2. **跨转换贴图缓存**：默认路径（无 known_alpha、无透明剥离、瘦身未开启）的
   `LoadedTexture` 按「路径 + 文件大小 + mtime」缓存，`Arc` 零拷贝复用；总容量上限
   64 MB（超限淘汰最早项），`VRMIFY_NO_TEX_CACHE=1` 可关闭。带规则/选项变化重转时，
   `tex_prefetch` 不再重做 PNG 解码与 alpha 网格。
   - release 服务端同进程重复预览（昔涟5，关→开→关 `vrm.outline`）：
     关缓存时 首次 0.797 s、改选项后 0.765 s；开缓存时 首次 0.797 s、改选项后 **0.593 s**
     （省约 170 ms，约 22%）；再改回已见过的选项命中旧预览缓存 0.002 s。
   - 缓存开启/关闭生成的服务端文件逐字节相同（25718068 字节）；
     全量 14/14 语义一致，`cargo test --workspace` 通过。

### 与 Python 原版预览速度对比

默认 VRM 预览（target=vrm、VRM 1.0、默认选项）。Python 用原版
`pipeline.convert_file`（服务端预览线程实际调用的函数，取 2 次中位，进程内计时）；
Rust 用 release `vrmify-serve` 从 `POST /api/preview` 到拿到 URL（含 HTTP/poll，首次、
空贴图缓存），昔涟5 再加下载。时间为秒：

| 模型 | Python 原版 | Rust release | 提速 |
|---|---:|---:|---:|
| 少女 | 1.486 | 0.621 | 2.39× |
| 少女_闭眼 | 1.416 | 0.526 | 2.69× |
| 星穹铁道—昔涟 | 0.873 | 0.379 | 2.30× |
| 弓（小道具） | 0.197 | 0.158 | 1.25× |
| 星穹铁道—昔涟5 | 1.627 | 0.782 | 2.08× |
| 星穹铁道—遐蝶 | 1.224 | 0.565 | 2.17× |
| 镰（小道具） | 0.072 | 0.076 | 约持平 |
| **合计** | **6.895** | **3.107** | **2.22×** |

- 弓/镰原版会先因 `avatar_only` 跳过再自动重试，上表已把首轮（5/12 ms）加到原版
  时间；小模型本身只需几十毫秒，提升有限。身形较大的模型约 2.0–2.7×。
- 改选项后的预览（昔涟5，`vrm.outline` 关闭→开启）：Python 1.680 s，Rust 开启贴图缓存
  后 0.593 s（约 2.8×）；不开缓存 0.765 s（约 2.2×）。
- PMX 直通预览（昔涟5，Python `threads=parallel.threads()`）：Python 约 1.00 s，
  Rust release 服务端约 0.50 s（约 2×）。
- 以上都是 release 的数据；debug 版仍慢数倍（见上一节）。
