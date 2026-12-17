// VRMify 预览用的第三方前端库同步脚本。
//
// 依赖由仓库根目录的 pnpm workspace 管理（ui/viewer/package.json）。
// 本脚本把 node_modules 里的 three / three-vrm 文件复制到 vendor/，
// 或者用 `--check` 验证已提交的 vendor 与锁定的 npm 版本逐字节一致。
import { copyFileSync, existsSync, mkdirSync, readFileSync } from 'node:fs';
import { dirname, join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const nm = join(here, 'node_modules');
const vendor = join(here, 'vendor');
const checkOnly = process.argv.includes('--check');

const files = [
  ['three/build/three.module.js', 'three/three.module.js'],
  ['three/build/three.core.js', 'three/three.core.js'],
  ['three/LICENSE', 'three/LICENSE'],
  ['three/examples/jsm/controls/OrbitControls.js', 'three/addons/controls/OrbitControls.js'],
  ['three/examples/jsm/loaders/GLTFLoader.js', 'three/addons/loaders/GLTFLoader.js'],
  ['three/examples/jsm/utils/BufferGeometryUtils.js', 'three/addons/utils/BufferGeometryUtils.js'],
  ['three/examples/jsm/utils/SkeletonUtils.js', 'three/addons/utils/SkeletonUtils.js'],
  ['@pixiv/three-vrm/lib/three-vrm.module.min.js', 'three-vrm/three-vrm.module.min.js'],
  ['@pixiv/three-vrm/LICENSE', 'three-vrm/LICENSE'],
];

let changed = 0;
let missing = 0;
for (const [srcRel, dstRel] of files) {
  const src = join(nm, srcRel);
  const dst = join(vendor, dstRel);
  if (!existsSync(src)) {
    console.error(`缺少依赖文件：${relative(here, src)}；先运行 pnpm install`);
    missing++;
    continue;
  }
  if (checkOnly) {
    if (!existsSync(dst) || !readFileSync(src).equals(readFileSync(dst))) {
      console.error(`不一致：${dstRel}`);
      changed++;
    }
  } else {
    mkdirSync(dirname(dst), { recursive: true });
    copyFileSync(src, dst);
    changed++;
  }
}

if (checkOnly) {
  if (changed || missing) {
    console.error(`vendor 检查失败：${changed} 个不一致，${missing} 个缺少依赖来源`);
    process.exit(1);
  }
  console.log(`vendor 检查通过：${files.length} 个文件与锁定版本一致`);
} else {
  console.log(`已从 node_modules 同步 ${changed} 个 vendor 文件`);
  process.exit(missing ? 1 : 0);
}
