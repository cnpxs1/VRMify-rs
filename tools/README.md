# 工具

开发和 QA 用的脚本，不随程序打包，也不是运行时依赖。`dev` 的转换器和桌面后端都在 `crates/` 的 Rust crate 里；
旧的 Python 实现与配套的批量转换、回归、打包脚本已经移除，只留在独立的 `VRMify-oracle` worktree（见
[oracle-worktree.md](../docs/oracle-worktree.md)）。

`qa/check_vrm.py`、`qa/snapshots.py`（非 VRM 输入）和 `rust_parity/*` 会从独立 oracle 工作区 import 原版读取器：
按 `VRMIFY_ORACLE` → 同级 `../VRMify-oracle` → 仓库内 `oracle/` 查找。`qa/dynamics.py` 只需要 Node 依赖，
`gen_logtext_templates.py` 需要 oracle 里的 `convert/logtext.py`。

## 静态检查 `qa/check_vrm.py`

```bash
python tools/qa/check_vrm.py vrm          # 递归检查目录下所有 .vrm
python tools/qa/check_vrm.py a.vrm -v     # 通过的也打印摘要
```

检查 humanoid 结构、网格、表情绑定、SpringBone 链，以及 **VRM 官方 JSON Schema**
（第一次运行时从 vrm-c/vrm-specification 下载固定版本，缓存在 `qa/.schema-cache/`）。有错误时退出码为 1。
这是开发工具，结构和 Schema 检查使用 oracle 工作区里的 `formats/vrmio` 与原版 humanoid 辅助函数；
普通用户格式化/导入问题请以实际 UniVRM 导入结果为准。

## 动态测试 `qa/dynamics.py`

```bash
pnpm install                              # 第一次，在仓库根目录装前端与 QA 的依赖
python tools/qa/dynamics.py vrm/有SpringBone -j 4
python tools/qa/dynamics.py a.vrm --fps 30 --jitter 0.3 --motions idle,walk_real,run,leg_raise
```

用 three.js + three-vrm 在 Node 里无界面地跑 SpringBone（和 UniVRM 同一套规则），测：

| 指标 | 含义 | 参考范围（VRoid / 官方示例模型） |
|---|---|---|
| 静止偏移 | 站着不动 2 秒后弹簧末端离绑定姿势的距离 | < 5 cm |
| hf | 末端 8 Hz 以上的颤动能量 / 链长 ×1000（平均 / 最大） | 头发 2～16，裙摆 3～58 |
| swing | 末端最大摆幅 / 链长 | — |
| 穿腿 | 裙摆关节落在模型自己腿部碰撞体里的比例（含静止时的重叠，和 idle 对比看） | — |
| 张开 | 相邻裙摆链末端比静止时多分开的距离（平均 / 90% / 最大，cm） | 原 PMX 的 MMD 物理：走路 4～15 |

动作定义在 `qa/harness/motions.mjs`。超出参考范围的数值标「!」，`--strict` 时返回 1。

## 表情截图 `qa/snapshots.py`

```bash
python tools/qa/snapshots.py a.vrm -o a.png                     # 全身、脸、表情预设、口型、眨眼、视线四个方向
python tools/qa/snapshots.py 旧/a.vrm 新/a.vrm -o 对比.png       # 每个输入一行，上下对照
python tools/qa/snapshots.py model/角色/角色.pmx -o a.png         # 非 VRM 先用 oracle 的 Python 转换器转一份
python tools/qa/snapshots.py a.vrm --custom -o a.png              # 再加上模型自己的自定义表情
```

用无界面的 Edge / Chrome（`--browser` 指定路径）加载界面预览用的 `ui/viewer/viewer-core.js` 来拍，
和程序里看到的一致；WebGL 走软件渲染，不依赖显卡。改表情相关的代码前后各拍一张对照。

## 日志模板 `gen_logtext_templates.py`

```bash
python tools/gen_logtext_templates.py     # 从 oracle 的 convert/logtext.py 生成 crates/vrmify-core/src/logtext_templates.rs
python tools/gen_logtext_templates.py --source D:\Code\VRMify-oracle\convert\logtext.py
```

只生成模板表；匹配算法在 `crates/vrmify-core/src/logtext.rs`。上游 `logtext.py` 更新后重新运行生成器。

## 对照脚本 `rust_parity/`

`tools/rust_parity/*.py` 用原版 Python 实现当 oracle 对比 Rust 输出（模型读取、规则、骨架、网格、材质、表情、
VRM 1.0/0.x、Tune、PMX 直通预览）。运行前需要 oracle 工作区；`.docs` 里的本地参考模型不进仓库。
用法和清单见 [rust-migration.md](../docs/rust-migration.md)，路径约定见
[oracle-worktree.md](../docs/oracle-worktree.md)。

## 程序图标 `make_icon.py`

```bash
python tools/make_icon.py      # → ui/icon.ico、ui/icon.icns、ui/web/icon.png，需要 Pillow
```

生成后如需 Tauri 图标同步到 `crates/vrmify-desktop/icons/`。
