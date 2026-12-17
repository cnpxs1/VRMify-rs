# Python oracle 工作区

原版 Python 实现（`formats/`、`convert/`、`tests/` 等）会持续从上游更新。
为避免 `git mv` 后依赖 Git 的重命名检测合并上游改动，oracle 放在独立 worktree：
dev 工作区已不再包含 Python 实现；原版及它的批量转换、回归和发布工具只在这个 worktree 中。

- 本机位置：`D:\Code\VRMify-oracle`
- 分支：`oracle`，跟踪 `origin/main`
- 主工作区：`D:\Code\VRMify`，分支 `dev`（Rust/Tauri）

创建命令（只需一次）：

```powershell
git worktree add -b oracle ..\VRMify-oracle origin/main
```

更新原版：

```powershell
git -C ..\VRMify-oracle fetch origin
git -C ..\VRMify-oracle pull --ff-only
```

`tools/rust_parity` 的对照脚本会按以下顺序寻找 oracle：
`VRMIFY_ORACLE` 环境变量 → 同级 `../VRMify-oracle` → 仓库内 `oracle/`。
找到后把 oracle 根目录插入 `sys.path`，
因此仍可直接 `import formats` / `import convert`；`.docs` 参考模型和 Rust
可执行文件仍从 dev 工作区读取。

`tools/qa/check_vrm.py`、`tools/qa/snapshots.py`（非 VRM 输入）和
`tools/gen_logtext_templates.py` 也复用同一个 oracle 查找逻辑。

例如：

```powershell
$env:VRMIFY_ORACLE = 'D:\Code\VRMify-oracle'
py -3 tools/rust_parity/check_materials.py
```

更新后请跑一遍对照脚本，确认上游变化没有破坏 oracle 约定。
