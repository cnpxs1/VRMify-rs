# 第三方前端库（离线预览用）

| 库 | 版本 | 许可证 | 来源 |
|---|---|---|---|
| three.js（`three.module.js` + `three.core.js`，`addons/` 下的 GLTFLoader、BufferGeometryUtils、SkeletonUtils、OrbitControls） | 0.187.0 | MIT（`three/LICENSE`） | npm `three` |
| @pixiv/three-vrm（`three-vrm.module.min.js`） | 3.6.1 | MIT（`three-vrm/LICENSE`） | npm `@pixiv/three-vrm` |

依赖由仓库根目录的 pnpm workspace 管理：`ui/viewer/package.json` 固定预览用的版本，
`tools/qa/harness/package.json` 用同一组版本跑动态测试。首次运行 `pnpm install`，
改版本后运行 `pnpm run vendor:sync` 更新这里的文件；`pnpm run vendor:check` 会逐个
比对 vendor 与 `node_modules` 是否一致。升级时两个 package.json 必须保持同一版本。
