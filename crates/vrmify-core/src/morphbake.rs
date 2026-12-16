//! VRM 表情只能动顶点（morph target）、材质颜色和贴图偏移，PMX 里另外两种表情要先「烘焙」：
//!
//! * [`BoneBaker`]：骨骼表情（kind 2，寄り目 / +目上 / 齿轮旋转 …）→ 顶点偏移：在静止姿势下
//!   按表情给的平移 / 旋转摆骨（付与骨跟着付与親转、子骨跟着父骨），线性混合蒙皮算出每个
//!   顶点的位移。以前直接丢掉，含骨骼表情的グループ表情也就缺了一块。
//! * [`gaze_offsets`]：视线表情（lookUp / lookDown / lookLeft / lookRight）：转左右眼骨的
//!   骨骼表情，同样烘焙成顶点偏移。lookAt 仍然是 bone 类型；有的程序（游戏的表情动画）
//!   直接播这四个表情，模型里没有就看不到眼珠动。
//! * [`uv_binds`]：UV 表情（kind 3，漫符 / 表情贴图切换）→ 贴图的缩放 + 偏移（VRM 1.0 的
//!   textureTransformBinds、0.x 的 _MainTex_ST）。只有整个材质的 UV 按同一个仿射变换移动时
//!   才能表示（漫符那种一个材质一块面片的正好是）。
//!
//! 都在 PMX 坐标里算（左手系，脸朝 -Z、左手 +X）；结果和普通顶点表情一样交给 expressions。
//!
//! 这是 `convert/vrmconv/morphbake.py` 的逐函数移植。Rust 版与 Python 的差异：
//!
//! * 顶点偏移存成 `f32`（与 [`crate::flat::FlatMorph`] 一致）；计算过程仍用 `f64`。
//! * Python 的字典改成 `BTreeMap`（按顶点号 / 名字排序），排序不影响数值结果。
//! * 视线角度用 [`GazeDegrees`]（表情名 → 角度）表示；[`eye_look_range`] 另外返回可直接
//!   塞进 `vrm_ext::build_vrm1` / `build_vrm0` 的 `serde_json::Value` 对象。
//! * 骨骼表情的 offsets 用 [`BoneOffset`] 元组 `(骨索引, 平移, 旋转四元数)`，骨索引可以
//!   是负数（烘焙时跳过，与 Python 的 `0 <= b < nb` 判断一致）。

use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde_json::{json, Value};
use vrmify_formats::model::{Bone, Model, Morph, Vertex};

use crate::mathutil::{axis_angle, m3mul, m3vec, to_axis_angle, I3};
use crate::mesh;
use crate::skeleton::VertexWeights;

/// 一组顶点偏移：顶点号 → `(dx, dy, dz)`（PMX 坐标）。
///
/// 与 [`crate::flat::FlatMorph::deltas`] 的元素类型相同。
pub type Deltas = BTreeMap<usize, [f32; 3]>;

/// 一条骨骼表情偏移：`(骨索引, (tx, ty, tz), (qx, qy, qz, qw))`（对应 PMX 骨骼表情的
/// offsets 项，也就是 Python 里的三元组）。骨索引为负时烘焙阶段会跳过。
pub type BoneOffset = (i32, [f64; 3], [f64; 4]);

/// 合成视线表情的列表：`[(表情名, 骨骼表情 offsets)]`（[`gaze_offsets`] 的返回值，
/// 可直接作为 `expressions::_flatten_morphs` 的 `extra_bone` 参数）。
pub type GazeExtras = Vec<(String, Vec<BoneOffset>)>;

/// 视线表情角度表：表情名（lookLeft / lookRight / lookUp / lookDown）→ 角度（度）。
pub type GazeDegrees = BTreeMap<String, f64>;

/// 四元数 `(x, y, z, w)` → 旋转矩阵。
///
/// PMX 骨骼表情的四元数；MMD 的矩阵是行向量约定（v' = v·M），换成列向量正好是标准
/// 公式，数值上不用改符号。对应 Python `_quat_m3`。
pub fn quat_m3(q: &[f64; 4]) -> [f64; 9] {
    let (x, y, z, w) = (q[0], q[1], q[2], q[3]);
    let s = (x * x + y * y + z * z).sqrt();
    if s < 1e-9 {
        return I3;
    }
    axis_angle(&[x / s, y / s, z / s], 2.0 * s.atan2(w))
}

/// 旋转按比例缩放（付与率）：轴不变、角度 × rate。对应 Python `_scale_rot`。
pub fn scale_rot(m: &[f64; 9], rate: f64) -> [f64; 9] {
    if *m == I3 || (rate - 1.0).abs() < 1e-9 {
        return *m;
    }
    let (ax, ang) = to_axis_angle(m);
    if (ang * rate).abs() < 1e-9 {
        return I3;
    }
    axis_angle(&ax, ang * rate)
}

/// 躯干与四肢大骨（不含 head / neck / jaw / eye / 手指 / 脚趾）：
/// 仅驱动这些大骨的骨骼表情通常是绑定调姿（如 T-Pose / A-Pose / ElbowBlend /
/// ShoulderBlend），烘焙成顶点 morph target 会把静态身体 / 衣服网格拆出大量无用
/// BlendShape，且与骨骼动画叠加变形。
pub const POSE_ROLES: [&str; 18] = [
    "hips",
    "spine",
    "chest",
    "upperChest",
    "leftShoulder",
    "rightShoulder",
    "leftUpperArm",
    "rightUpperArm",
    "leftLowerArm",
    "rightLowerArm",
    "leftHand",
    "rightHand",
    "leftUpperLeg",
    "rightUpperLeg",
    "leftLowerLeg",
    "rightLowerLeg",
    "leftFoot",
    "rightFoot",
];

/// 骨骼表情（kind 2）是否仅驱动躯干 / 四肢大骨的绑定调试姿势（非面部 / 眼 / 耳尾 / 饰品表情）。
///
/// 对应 Python `is_pose_bone_morph(mo, human_b, alias=None)`：
///
/// * 眉 / 目 / 口面板（1 / 2 / 3）上的骨骼表情不跳过；
/// * 零位移且零旋转（只看四元数 xyz，不看 w）的占位项忽略；
/// * `alias` 是 `付与骨 -> 付与親`，用于把表情里引用的骨映射后再判断。
pub fn is_pose_bone_morph(
    mo: &Morph,
    human_b: &BTreeMap<String, usize>,
    alias: Option<&BTreeMap<usize, usize>>,
) -> bool {
    if mo.kind != 2 || human_b.is_empty() {
        return false;
    }
    if matches!(mo.panel, 1 | 2 | 3) {
        return false;
    }
    if mo.offsets.is_empty() {
        return false;
    }
    let pose_bones: BTreeSet<usize> = human_b
        .iter()
        .filter(|(role, _)| POSE_ROLES.contains(&role.as_str()))
        .map(|(_, &b)| b)
        .collect();
    if pose_bones.is_empty() {
        return false;
    }
    let mut seen = false;
    for off in &mo.offsets {
        let vrmify_formats::model::MorphOffset::Bone {
            index,
            translation,
            rotation,
        } = off
        else {
            continue;
        };
        if *index < 0 {
            continue;
        }
        let trans_max = translation.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
        let quat_max = rotation[..3].iter().fold(0.0f32, |a, &b| a.max(b.abs()));
        // 忽略零位移且零旋转的空占位项，避免无害占位干扰判定
        if trans_max <= 1e-6 && quat_max <= 1e-6 {
            continue;
        }
        seen = true;
        let b = *index as usize;
        let mapped = alias.and_then(|a| a.get(&b).copied()).unwrap_or(b);
        if !pose_bones.contains(&mapped) {
            return false;
        }
    }
    seen
}

/// 骨骼表情 → `{顶点: (dx, dy, dz)}`（PMX 坐标）。
///
/// 对应 Python `BoneBaker`。`weights` 是已经算好的**不带付与别名**的顶点权重
/// （`mesh::vertex_weights(..., &BTreeMap::new(), None)`，对应 Python
/// `mesh.vertex_weights(..., {})`）；没给时第一次 [`BoneBaker::deltas`] 再用到才计算。
/// 内部缓存「骨 → 用到它的顶点」倒排表。
pub struct BoneBaker<'a> {
    bones: &'a [Bone],
    verts: &'a [Vertex],
    weights: Option<&'a VertexWeights>,
    owned_weights: Option<VertexWeights>,
    users: Option<Vec<Vec<usize>>>,
}

impl<'a> BoneBaker<'a> {
    /// 创建烘焙器。`weights` 为 `None` 时惰性计算裸权重。
    pub fn new(model: &'a Model, weights: Option<&'a VertexWeights>) -> Self {
        BoneBaker {
            bones: &model.bones,
            verts: &model.vertices,
            weights,
            owned_weights: None,
            users: None,
        }
    }

    /// 确保权重与「骨 → 顶点用户」倒排表已经算好（对应 Python `_vertex_weights`）。
    fn ensure_weights(&mut self) {
        if self.users.is_some() {
            return;
        }
        if self.weights.is_none() && self.owned_weights.is_none() {
            let empty = BTreeMap::new();
            let w = mesh::vertex_weights(self.verts, self.bones.len(), &empty, None);
            self.owned_weights = Some(w);
        }
        let weights: &VertexWeights = match self.weights {
            Some(w) => w,
            None => self.owned_weights.as_ref().expect("刚刚计算过权重"),
        };
        let nb = self.bones.len();
        let mut users: Vec<Vec<usize>> = vec![Vec::new(); nb];
        for (vi, wl) in weights.iter().enumerate() {
            for &(b, _) in wl {
                if b < nb {
                    users[b].push(vi);
                }
            }
        }
        self.users = Some(users);
    }

    /// 烘焙一组骨骼表情 offsets，返回顶点偏移（只保留 L1 位移 > 1e-7 的顶点）。
    ///
    /// 对应 Python `BoneBaker.deltas(offsets)`：先叠加同一根骨上的局部旋转 / 平移，
    /// 再沿付与链算出每根骨的有效局部变换，最后按父骨关系合成全局变换，并用
    /// 线性混合蒙皮算出顶点位移。
    pub fn deltas(&mut self, offsets: &[BoneOffset]) -> Deltas {
        let bones = self.bones;
        let nb = bones.len();
        let mut loc_r: HashMap<usize, [f64; 9]> = HashMap::new();
        let mut loc_t: HashMap<usize, [f64; 3]> = HashMap::new();

        for &(b, t, q) in offsets {
            if b < 0 || b as usize >= nb {
                continue;
            }
            let b = b as usize;
            let r = quat_m3(&q);
            if r != I3 {
                let cur = loc_r.get(&b).copied().unwrap_or(I3);
                loc_r.insert(b, m3mul(&r, &cur));
            }
            if t[0].abs() + t[1].abs() + t[2].abs() > 1e-9 {
                let o = loc_t.get(&b).copied().unwrap_or([0.0; 3]);
                loc_t.insert(b, [o[0] + t[0], o[1] + t[1], o[2] + t[2]]);
            }
        }
        if loc_r.is_empty() && loc_t.is_empty() {
            return BTreeMap::new();
        }

        // 付与：付与先的局部旋转 / 移动 = 自己的 + 付与親的 × 付与率（付与親也可能是付与骨）
        let mut eff: HashMap<usize, ([f64; 9], [f64; 3])> = HashMap::new();

        /// 递归求一根骨（含付与链）的有效局部变换；`depth` 限制付与链长度防止环。
        #[allow(clippy::too_many_arguments)]
        fn local(
            b: usize,
            depth: usize,
            bones: &[Bone],
            nb: usize,
            loc_r: &HashMap<usize, [f64; 9]>,
            loc_t: &HashMap<usize, [f64; 3]>,
            eff: &mut HashMap<usize, ([f64; 9], [f64; 3])>,
        ) -> ([f64; 9], [f64; 3]) {
            if let Some(v) = eff.get(&b) {
                return *v;
            }
            let mut r = loc_r.get(&b).copied().unwrap_or(I3);
            let mut t = loc_t.get(&b).copied().unwrap_or([0.0; 3]);
            if depth < 32 {
                if let Some((ib, rate)) = bones[b].inherit_rot {
                    if ib >= 0 && (ib as usize) < nb && ib as usize != b {
                        let pr = local(ib as usize, depth + 1, bones, nb, loc_r, loc_t, eff).0;
                        let rs = scale_rot(&pr, rate as f64);
                        if rs != I3 {
                            r = if r == I3 { rs } else { m3mul(&rs, &r) };
                        }
                    }
                }
                if let Some((ib, rate)) = bones[b].inherit_mov {
                    if ib >= 0 && (ib as usize) < nb && ib as usize != b {
                        let ts = local(ib as usize, depth + 1, bones, nb, loc_r, loc_t, eff).1;
                        let rate = rate as f64;
                        t = [
                            t[0] + ts[0] * rate,
                            t[1] + ts[1] * rate,
                            t[2] + ts[2] * rate,
                        ];
                    }
                }
            }
            let out = (r, t);
            eff.insert(b, out);
            out
        }

        // 全局：G_b = G_父 ∘ 平移(骨位置 + t) ∘ R ∘ 平移(-骨位置)，只记不是恒等的
        let mut glob: HashMap<usize, ([f64; 9], [f64; 3])> = HashMap::new();
        let mut state: Vec<bool> = vec![false; nb];
        for start in 0..nb {
            let mut stack: Vec<usize> = vec![start];
            while let Some(&b) = stack.last() {
                if state[b] {
                    stack.pop();
                    continue;
                }
                let p = bones[b].parent;
                let p_ok = p >= 0 && (p as usize) < nb && (p as usize) != b;
                if p_ok && !state[p as usize] && stack.len() < nb {
                    stack.push(p as usize);
                    continue;
                }
                stack.pop();
                let (r, t) = local(b, 0, bones, nb, &loc_r, &loc_t, &mut eff);
                let par = if p_ok {
                    glob.get(&(p as usize)).copied()
                } else {
                    None
                };
                if r == I3 && t[0].abs() + t[1].abs() + t[2].abs() < 1e-12 && par.is_none() {
                    state[b] = true;
                    continue;
                }
                let pos = [
                    bones[b].pos[0] as f64,
                    bones[b].pos[1] as f64,
                    bones[b].pos[2] as f64,
                ];
                let rp = m3vec(&r, &pos);
                let lt = [
                    pos[0] + t[0] - rp[0],
                    pos[1] + t[1] - rp[1],
                    pos[2] + t[2] - rp[2],
                ];
                if let Some((pm, pt)) = par {
                    let q = m3vec(&pm, &lt);
                    glob.insert(
                        b,
                        (m3mul(&pm, &r), [q[0] + pt[0], q[1] + pt[1], q[2] + pt[2]]),
                    );
                } else {
                    glob.insert(b, (r, lt));
                }
                state[b] = true;
            }
        }
        if glob.is_empty() {
            return BTreeMap::new();
        }

        self.ensure_weights();
        let weights: &VertexWeights = match self.weights {
            Some(w) => w,
            None => self.owned_weights.as_ref().expect("刚刚计算过权重"),
        };
        let users = self.users.as_ref().expect("刚刚计算过倒排表");
        let mut touched: BTreeSet<usize> = BTreeSet::new();
        for &b in glob.keys() {
            if let Some(list) = users.get(b) {
                touched.extend(list.iter().copied());
            }
        }
        let mut out: Deltas = BTreeMap::new();
        for vi in touched {
            let p = [
                self.verts[vi].pos[0] as f64,
                self.verts[vi].pos[1] as f64,
                self.verts[vi].pos[2] as f64,
            ];
            let mut x = 0.0f64;
            let mut y = 0.0f64;
            let mut z = 0.0f64;
            let wl = &weights[vi];
            for &(b, w) in wl.iter() {
                let q = match glob.get(&b) {
                    Some((m, t)) => {
                        let v = m3vec(m, &p);
                        [v[0] + t[0], v[1] + t[1], v[2] + t[2]]
                    }
                    None => p,
                };
                x += q[0] * w;
                y += q[1] * w;
                z += q[2] * w;
            }
            let d = [x - p[0], y - p[1], z - p[2]];
            if d[0].abs() + d[1].abs() + d[2].abs() > 1e-7 {
                out.insert(vi, [d[0] as f32, d[1] as f32, d[2] as f32]);
            }
        }
        out
    }
}

/// 视线表情的默认夹角：VRoid 的 lookAt 量程（水平 / 垂直）同量级；眼骨在眼球中心附近，
/// 转 12° 眼珠大约移动眼宽的 1/4。对应 Python `GAZE_DEG`。
pub const GAZE_DEG: [(&str, f64); 4] = [
    ("lookLeft", 12.0),
    ("lookRight", 12.0),
    ("lookUp", 10.0),
    ("lookDown", 10.0),
];

/// 看到最边上时瞳孔走多远（瞳孔宽度的比例；VRoid 向内看约 29%）。对应 Python `LOOK_TRAVEL`。
pub const LOOK_TRAVEL: f64 = 0.28;

/// 默认视线角度表（内容同 [`GAZE_DEG`]，便于像 Python `dict(GAZE_DEG)` 那样修改）。
pub fn gaze_deg() -> GazeDegrees {
    GAZE_DEG.iter().map(|&(k, v)| (k.to_string(), v)).collect()
}

/// 视线表情按这个角度烘焙（和调整面板滑块的上限一样）：实际角度靠权重，转眼骨 θ 时顶点的
/// 位移恰好是「横向场 × sinθ + 深度场 ×（1 − cosθ）」（Rodrigues），左右一对 ±Θ 的烘焙
/// 结果正好拆出这两个场。对应 Python `GAZE_MAX`（`h` 水平、`v` 垂直）。
pub const GAZE_MAX: [(&str, f64); 2] = [("h", 40.0), ("v", 30.0)];

/// 视线表情的成对关系：`(正向名, 反向名, 轴)`。对应 Python `GAZE_PAIRS`。
pub const GAZE_PAIRS: [(&str, &str, &str); 2] =
    [("lookLeft", "lookRight", "h"), ("lookUp", "lookDown", "v")];

/// 深度场的名字：轴 → 表情名。对应 Python `GAZE_DEPTH`。
pub const GAZE_DEPTH: [(&str, &str); 2] = [("h", "lookLeftRight_depth"), ("v", "lookUpDown_depth")];

/// 视线表情对应 lookAt 的哪个转角。对应 Python `GAZE_KEY`。
pub const GAZE_KEY: [(&str, &str); 4] = [
    ("lookLeft", "h"),
    ("lookRight", "h"),
    ("lookUp", "up"),
    ("lookDown", "down"),
];

/// 取烘焙角度上限（对应 Python `GAZE_MAX[axis]`）。
pub fn gaze_max(axis: &str) -> f64 {
    GAZE_MAX
        .iter()
        .find(|&&(a, _)| a == axis)
        .map(|&(_, v)| v)
        .unwrap_or_else(|| panic!("未知的视线轴：{axis}"))
}

/// 取轴对应的深度场名（对应 Python `GAZE_DEPTH[axis]`）。
pub fn gaze_depth_name(axis: &str) -> &'static str {
    GAZE_DEPTH
        .iter()
        .find(|&&(a, _)| a == axis)
        .map(|&(_, v)| v)
        .unwrap_or_else(|| panic!("未知的视线轴：{axis}"))
}

/// 与 Python `round(x, 2)` / `round(x, 6)` 对应的四舍六入五成双。
fn py_round(x: f64, digits: usize) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{:.*}", digits, x).parse::<f64>().unwrap_or(x)
}

/// 按眼球几何算视线最大转角 → `(角度对象, 说明)`。
///
/// 角度：JSON 对象 `{"lookLeft": h, "lookRight": h, "lookUp": .., "lookDown": ..}`（度）。
/// 算不出或测出来不合理时为 `None`（调用方用默认的 10°），说明给日志用。这个对象与
/// Python 版 `eye_look_range` 的返回值同形，可以直接交给 `vrm_ext::build_vrm1` /
/// `build_vrm0` 的 `look` 参数（它们接收 `Option<&Value>`）。
///
/// 瞳孔看起来移动多少 = 转角 × 支点到瞳孔的距离。VRoid 的眼骨支点很深（约 6 cm），转 8° 就走
/// 瞳孔宽度的 29%；MMD 模型的支点常常贴着眼球（2~4 cm），固定 10° 只走 15~25%，转眼不明显。
/// 所以按「瞳孔走 LOOK_TRAVEL × 瞳孔宽度」反推左右的角度（8°~20°）。上下按左右的比例：
/// 向下 0.7（动画眼睛竖向本来就扁，再多会钻到下眼皮里），向上 0.5（上眼皮挡着；VRoid 是 0°）。
/// 瞳孔 = 跟着眼骨及其子骨（左目先 等）走的顶点（权重 > 0.5）。
///
/// `parents` 来自 [`crate::skeleton::BoneState::parents`]；`eyes` 是
/// `[human_b.get("leftEye"), human_b.get("rightEye")]` 等价的 `[Option<usize>; 2]`。
pub fn eye_look_range(
    model: &Model,
    vweights: &[Vec<(usize, f64)>],
    parents: &[i32],
    eyes: [Option<usize>; 2],
) -> (Option<Value>, Option<String>) {
    let bones = &model.bones;
    let verts = &model.vertices;
    let real: Vec<usize> = eyes.iter().filter_map(|e| *e).collect();
    if real.is_empty() {
        return (None, Some("眼骨上没有瞳孔顶点，使用默认值 10°".to_string()));
    }
    // 两眼间距：测出来的「瞳孔」比它还宽、或者支点离瞳孔比它还远，就是把别的东西也挂在眼骨上了
    // （整个眼部、脸），这时候算出来的角度不可信
    let span: Option<f64> = if real.len() == 2 {
        Some((bones[real[0]].pos[0] as f64 - bones[real[1]].pos[0] as f64).abs())
    } else {
        None
    };
    let mut subs: Vec<BTreeSet<usize>> = Vec::new();
    for &eye in &real {
        let mut sub: BTreeSet<usize> = BTreeSet::new();
        sub.insert(eye);
        let mut grew = true;
        while grew {
            grew = false;
            for (i, &p) in parents.iter().enumerate() {
                if p >= 0 && sub.contains(&(p as usize)) && !sub.contains(&i) {
                    sub.insert(i);
                    grew = true;
                }
            }
        }
        subs.push(sub);
    }
    // 每个眼骨统计：权重累加 > 0.5 的顶点（跟着该眼骨及其子骨走的瞳孔）
    let mut pts_by_eye: Vec<Vec<[f64; 3]>> = vec![Vec::new(); real.len()];
    for (vi, wl) in vweights.iter().enumerate() {
        if vi >= verts.len() {
            break;
        }
        let pos = [
            verts[vi].pos[0] as f64,
            verts[vi].pos[1] as f64,
            verts[vi].pos[2] as f64,
        ];
        for (k, s) in subs.iter().enumerate() {
            let mut tot = 0.0f64;
            for &(b, w) in wl.iter() {
                if s.contains(&b) {
                    tot += w;
                }
            }
            if tot > 0.5 {
                pts_by_eye[k].push(pos);
            }
        }
    }

    let mut angles: Vec<f64> = Vec::new();
    for (&eye, pts) in real.iter().zip(pts_by_eye.iter()) {
        if pts.len() < 8 {
            continue;
        }
        let px = bones[eye].pos[0] as f64;
        let pz = bones[eye].pos[2] as f64;
        let mut xs: Vec<f64> = pts.iter().map(|q| q[0]).collect();
        let mut dist: Vec<f64> = pts.iter().map(|q| (q[0] - px).hypot(q[2] - pz)).collect();
        dist.sort_by(|a, b| a.total_cmp(b));
        let far = &dist[dist.len() / 2..];
        let r = far.iter().sum::<f64>() / far.len() as f64;
        xs.sort_by(|a, b| a.total_cmp(b));
        let width = xs[xs.len() - 1] - xs[0];
        if let Some(span) = span {
            if span != 0.0 && (width > 0.8 * span || r > 1.5 * span) {
                return (
                    None,
                    Some(format!(
                        "眼骨上的顶点不像一只眼睛（宽 {:.2}、支点到表面 {:.2}，两眼相距 {:.2}），使用默认值 10°",
                        width, r, span
                    )),
                );
            }
        }
        if r > 1e-6 && width > 1e-6 {
            angles.push((LOOK_TRAVEL * width / r).atan().to_degrees());
        }
    }
    if angles.is_empty() {
        return (None, Some("眼骨上没有瞳孔顶点，使用默认值 10°".to_string()));
    }
    let raw = angles.iter().sum::<f64>() / angles.len() as f64;
    let h = raw.clamp(8.0, 20.0);
    let mut note = format!(
        "按眼球结构计算，瞳孔最多移动约 {}% 瞳孔宽度",
        py_round(LOOK_TRAVEL * 100.0, 0) as i64
    );
    if h != raw {
        note.push_str(&format!("；算出 {:.1}°，限制到 {:.0}°", raw, h));
    }
    let obj = json!({
        "lookLeft": h,
        "lookRight": h,
        "lookDown": py_round(h * 0.7, 2),
        "lookUp": py_round(h * 0.5, 2),
    });
    (Some(obj), Some(note))
}

/// 把 [`eye_look_range`] 的返回值（或任意含四个视线键的 JSON 对象）转成角度表；
/// `look` 为 `None` 或缺某个键时用 [`GAZE_DEG`] 的默认值。
pub fn gaze_deg_from_value(look: Option<&Value>) -> GazeDegrees {
    let mut deg = gaze_deg();
    if let Some(obj) = look.and_then(|v| v.as_object()) {
        for (k, v) in obj {
            if let Some(x) = v.as_f64() {
                deg.insert(k.clone(), x);
            }
        }
    }
    deg
}

/// → `[(表情名, 骨骼表情 offsets)]`：两只眼骨一起转（角度 `deg`，默认 [`GAZE_DEG`]）。
///
/// PMX 坐标里脸朝 -Z、角色的左边是 +X、上是 +Y：
/// * 向左看（角色自己的左边，VRM 规范的 lookLeft）= 绕 Y 轴转负角，`(0,0,-1) → +X`
/// * 向上看 = 绕 X 轴转正角，`(0,0,-1) → +Y`
///
/// `deg` 的键是 lookLeft / lookRight / lookUp / lookDown；`None` 时用默认角度。
/// 返回值可直接作为 `expressions::_flatten_morphs` 的 `extra_bone`。对应 Python `gaze_offsets`。
pub fn gaze_offsets(
    left_eye: Option<usize>,
    right_eye: Option<usize>,
    deg: Option<&GazeDegrees>,
) -> GazeExtras {
    let defaults: GazeDegrees = gaze_deg();
    let table: &GazeDegrees = deg.unwrap_or(&defaults);
    let mut out: GazeExtras = Vec::new();
    let specs: [(&str, [f64; 3], f64); 4] = [
        ("lookLeft", [0.0, 1.0, 0.0], -1.0),
        ("lookRight", [0.0, 1.0, 0.0], 1.0),
        ("lookUp", [1.0, 0.0, 0.0], 1.0),
        ("lookDown", [1.0, 0.0, 0.0], -1.0),
    ];
    for (name, axis, sign) in specs {
        let angle = table.get(name).copied().unwrap_or_else(|| {
            GAZE_DEG
                .iter()
                .find(|&&(k, _)| k == name)
                .map(|&(_, v)| v)
                .unwrap_or(10.0)
        });
        let half = angle.to_radians() * sign * 0.5;
        let q = [
            axis[0] * half.sin(),
            axis[1] * half.sin(),
            axis[2] * half.sin(),
            half.cos(),
        ];
        let mut offsets: Vec<BoneOffset> = Vec::new();
        for b in [left_eye, right_eye].into_iter().flatten() {
            offsets.push((b as i32, [0.0, 0.0, 0.0], q));
        }
        out.push((name.to_string(), offsets));
    }
    out
}

/// 转 `deg` 度 → `(横向权重, 深度权重)`。超过烘焙角度时按烘焙角度。对应 Python `gaze_weights`。
pub fn gaze_weights(deg: f64, axis: &str) -> (f64, f64) {
    let big = gaze_max(axis).to_radians();
    let t = deg.clamp(0.0, gaze_max(axis)).to_radians();
    (
        py_round(t.sin() / big.sin(), 6),
        py_round((1.0 - t.cos()) / (1.0 - big.cos()), 6),
    )
}

/// `flat`（[`crate::expressions::_flatten_morphs`] 的结果）里按 [`GAZE_MAX`] 烘焙的视线
/// 表情（成对的、从末尾找）拆成横向场 + 深度场：lookLeft / lookRight / lookUp / lookDown
/// 原地换成横向场，再追加两个深度场。
///
/// → `{预设: (横向名, 深度名, 轴)}`；`names` 是补进去的视线表情名，不成对的不拆。
/// 对应 Python `split_gaze(flat, names)`。因为 [`crate::flat::FlatMorph`] 是结构体，
/// 这里的 `flat` 是 `Vec<FlatMorph>` 的可变借用（Python 里原地改 list 的元组）。
pub fn split_gaze(
    flat: &mut Vec<crate::flat::FlatMorph>,
    names: &std::collections::HashSet<String>,
) -> BTreeMap<String, (String, String, String)> {
    use crate::flat::FlatMorph;
    let mut pos: HashMap<String, usize> = HashMap::new();
    for k in (0..flat.len()).rev() {
        let n = &flat[k].name;
        if names.contains(n) && !pos.contains_key(n) {
            pos.insert(n.clone(), k);
        }
    }
    let mut out: BTreeMap<String, (String, String, String)> = BTreeMap::new();
    for (a, b, axis) in GAZE_PAIRS {
        let (Some(&pa), Some(&pb)) = (pos.get(a), pos.get(b)) else {
            continue;
        };
        let da = flat[pa].deltas.clone();
        let db = flat[pb].deltas.clone();
        let keys: BTreeSet<usize> = da.keys().chain(db.keys()).copied().collect();
        let mut tan: Deltas = BTreeMap::new();
        let mut depth: Deltas = BTreeMap::new();
        for v in keys {
            let x = da.get(&v).copied().unwrap_or([0.0, 0.0, 0.0]);
            let y = db.get(&v).copied().unwrap_or([0.0, 0.0, 0.0]);
            let mut t = [0.0f64; 3];
            let mut d = [0.0f64; 3];
            for i in 0..3 {
                t[i] = (x[i] as f64 - y[i] as f64) * 0.5;
                d[i] = (x[i] as f64 + y[i] as f64) * 0.5;
            }
            if t[0].abs() + t[1].abs() + t[2].abs() > 1e-9 {
                tan.insert(v, [t[0] as f32, t[1] as f32, t[2] as f32]);
            }
            if d[0].abs() + d[1].abs() + d[2].abs() > 1e-9 {
                depth.insert(v, [d[0] as f32, d[1] as f32, d[2] as f32]);
            }
        }
        let neg_tan: Deltas = tan
            .iter()
            .map(|(&v, t)| (v, [-t[0], -t[1], -t[2]]))
            .collect();
        let depth_name = gaze_depth_name(axis).to_string();
        flat[pa].deltas = tan;
        flat[pa].ops.clear();
        flat[pa].uvs.clear();
        flat[pb].deltas = neg_tan;
        flat[pb].ops.clear();
        flat[pb].uvs.clear();
        flat.push(FlatMorph::new(
            depth_name.clone(),
            depth,
            Vec::new(),
            BTreeMap::new(),
        ));
        out.insert(
            a.to_string(),
            (a.to_string(), depth_name.clone(), axis.to_string()),
        );
        out.insert(b.to_string(), (b.to_string(), depth_name, axis.to_string()));
    }
    out
}

/// → 每个材质用到的顶点集合。对应 Python `material_vertices`。
pub fn material_vertices(model: &Model) -> Vec<BTreeSet<usize>> {
    let faces = &model.faces;
    let mut out: Vec<BTreeSet<usize>> = Vec::with_capacity(model.materials.len());
    let mut f0 = 0usize;
    for mat in &model.materials {
        let n = mat.faces.max(0) as usize;
        let end = (f0 + n).min(faces.len());
        let set: BTreeSet<usize> = if f0 <= end {
            faces[f0..end].iter().map(|&v| v as usize).collect()
        } else {
            BTreeSet::new()
        };
        out.push(set);
        f0 += n;
    }
    out
}

/// 一条可以写成整材质贴图变换的 UV 绑定：`(PMX 材质号, (su, sv), (ou, ov))`。
#[derive(Clone, Debug, PartialEq)]
pub struct UvBind {
    /// PMX 材质序号。
    pub mat: usize,
    /// UV 缩放 `(su, sv)`。
    pub scale: [f64; 2],
    /// UV 偏移 `(ou, ov)`。
    pub offset: [f64; 2],
}

/// UV 表情 `{顶点: (du, dv)}` → `(可表示的材质绑定列表, 表示不了的材质数)`。
///
/// 每个被动到的材质：所有顶点（没动的偏移算 0）的新 UV 要能写成
/// `u' = su·u + ou`、`v' = sv·v + ov`（最小二乘拟合后误差 < tol），否则算「表示不了」。
/// 对应 Python `uv_binds(model, uvs, mat_verts=None, tol=2e-3)`。
pub fn uv_binds(
    model: &Model,
    uvs: &BTreeMap<usize, [f32; 2]>,
    mat_verts: Option<&[BTreeSet<usize>]>,
    tol: f64,
) -> (Vec<UvBind>, usize) {
    if uvs.is_empty() {
        return (Vec::new(), 0);
    }
    let owned: Vec<BTreeSet<usize>>;
    let mat_verts: &[BTreeSet<usize>] = match mat_verts {
        Some(m) => m,
        None => {
            owned = material_vertices(model);
            &owned
        }
    };
    let verts = &model.vertices;
    let mut out: Vec<UvBind> = Vec::new();
    let mut bad = 0usize;
    for (mi, vs) in mat_verts.iter().enumerate() {
        if vs.is_empty() || vs.iter().all(|v| !uvs.contains_key(v)) {
            continue;
        }
        let mut fit: Option<[(f64, f64); 2]> = None;
        let mut ok = true;
        for k in 0..2 {
            let xs: Vec<f64> = vs.iter().map(|&v| verts[v].uv[k] as f64).collect();
            let ys: Vec<f64> = xs
                .iter()
                .zip(vs.iter())
                .map(|(&x, &v)| x + uvs.get(&v).map(|u| u[k] as f64).unwrap_or(0.0))
                .collect();
            let n = xs.len() as f64;
            let mx = xs.iter().sum::<f64>() / n;
            let my = ys.iter().sum::<f64>() / n;
            let sxx: f64 = xs.iter().map(|x| (x - mx) * (x - mx)).sum();
            // 所有顶点 UV 一样：只能是纯偏移
            let s = if sxx < 1e-12 {
                1.0
            } else {
                xs.iter()
                    .zip(ys.iter())
                    .map(|(x, y)| (x - mx) * (y - my))
                    .sum::<f64>()
                    / sxx
            };
            let o = my - s * mx;
            if xs
                .iter()
                .zip(ys.iter())
                .map(|(x, y)| (s * x + o - y).abs())
                .fold(0.0f64, f64::max)
                > tol
            {
                ok = false;
                break;
            }
            if fit.is_none() {
                fit = Some([(0.0, 0.0); 2]);
            }
            if let Some(f) = fit.as_mut() {
                f[k] = (s, o);
            }
        }
        let Some([(su, ou), (sv, ov)]) = fit else {
            bad += 1;
            continue;
        };
        if !ok {
            bad += 1;
            continue;
        }
        if (su - 1.0).abs() < 1e-6 && (sv - 1.0).abs() < 1e-6 && ou.abs() < 1e-6 && ov.abs() < 1e-6
        {
            continue;
        }
        out.push(UvBind {
            mat: mi,
            scale: [su, sv],
            offset: [ou, ov],
        });
    }
    (out, bad)
}
