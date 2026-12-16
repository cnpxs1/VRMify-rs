//! 自动物理：给没有任何摆动刚体的模型按骨骼名和骨架结构补一套 MMD 刚体。
//!
//! 1:1 移植自 `convert/vrmconv/autophys.py`：
//!
//! * 摆动链（动态刚体，mode 1）：名字像头发 / 裙摆 / 袖子 / 飘带 / 尾巴的非人形骨；
//!   另外挂在头骨下面、不像五官和头饰的非人形骨，在模型里一根头发名的骨都没有时也算头发；
//! * 碰撞体（跟随骨骼的刚体，mode 0）：头、胸 / 腰和上下臂、大小腿的球 / 胶囊；
//! * 链尾骨没有子骨时，按它带动的最远顶点估计 tail。
//!
//! Rust 端说明：`Model` 没有 compact 顶点表，所以只实现 Python 里的普通顶点列表分支；
//! 日志统一走 [`Logger`]，静默模式对应 Python 的 `log=None`。

use std::collections::{BTreeMap, HashSet};

use vrmify_formats::model::{Model, RigidBody, Tail};
use vrmify_rules::{default_ruleset_ref, RuleSet};

use crate::logging::Logger;

/// 手臂胶囊对应的起止骨位（对应 Python 的 `_ARM_SEG`）。
const ARM_SEG: [(&str, &str); 4] = [
    ("leftUpperArm", "leftLowerArm"),
    ("leftLowerArm", "leftHand"),
    ("rightUpperArm", "rightLowerArm"),
    ("rightLowerArm", "rightHand"),
];

/// 腿部胶囊对应的起止骨位（对应 Python 的 `_LEG_SEG`）。
const LEG_SEG: [(&str, &str); 4] = [
    ("leftUpperLeg", "leftLowerLeg"),
    ("leftLowerLeg", "leftFoot"),
    ("rightUpperLeg", "rightLowerLeg"),
    ("rightLowerLeg", "rightFoot"),
];

/// 胶囊沿局部 Y 轴：求 PMX 刚体旋转（Ry·Rx·Rz，取 ry=0）使 Y 轴指向 `d`。
///
/// 对应 Python 的 `_rot_for_dir`。
fn rot_for_dir(d: [f64; 3]) -> [f64; 3] {
    let mut n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if n == 0.0 {
        n = 1.0;
    }
    let dx = d[0] / n;
    let dy = d[1] / n;
    let dz = d[2] / n;
    let rz = (-dx).clamp(-1.0, 1.0).asin();
    let rx = dz.atan2(dy);
    [rx, 0.0, rz]
}

/// 构造一根自动生成的刚体（对应 Python 的 `_rb`）。
///
/// `radius` 是球半径或胶囊半径，`height > 0` 时形状为胶囊（2），否则为球（0）；
/// `mode` 为 1 是动态摆动刚体，为 0 是跟随骨骼的碰撞体。
fn make_rigid_body(
    name: &str,
    bone: i32,
    pos: [f32; 3],
    mode: u8,
    radius: f64,
    height: f64,
    rot: [f64; 3],
) -> RigidBody {
    RigidBody {
        name: name.to_string(),
        name_en: name.to_string(),
        bone,
        group: if mode != 0 { 1 } else { 0 },
        mask: 0xFFFF,
        shape: if height > 0.0 { 2 } else { 0 },
        size: [radius as f32, height as f32, 0.0],
        pos,
        rot: [rot[0] as f32, rot[1] as f32, rot[2] as f32],
        mass: 1.0,
        move_damp: 0.5,
        rot_damp: 0.5,
        repulsion: 0.0,
        friction: 0.5,
        mode,
    }
}

/// 链尾骨没有子骨时，按它带动的顶点估计长度。
///
/// 对应 Python 的 `_leaf_tails`。以这根骨为主权重的顶点里离骨头最远的那个，
/// 取 90% 当 tail；只有新 tail 比现有尾部长度更长时才改写。
/// 不估的话 tail 只有默认的一小截，整条链会被当成「过短」不做物理。
fn leaf_tails(model: &mut Model, dyn_bones: &[usize], children: &[Vec<usize>]) {
    let dset: HashSet<usize> = dyn_bones.iter().copied().collect();
    // 只处理：没有任何子骨的动态骨（有子骨但子骨不在动态集合里也不算链尾）。
    let leaves: Vec<usize> = dyn_bones
        .iter()
        .copied()
        .filter(|&b| {
            !children[b].iter().any(|c| dset.contains(c))
                && !children[b].iter().any(|c| !dset.contains(c))
        })
        .collect();
    if leaves.is_empty() {
        return;
    }
    let mut far: BTreeMap<usize, (f64, Option<[f64; 3]>)> =
        leaves.iter().map(|&b| (b, (0.0, None))).collect();

    // 第一阶段只读：找出每个链尾骨带动的、离它最远的顶点。
    {
        let bones = &model.bones;
        for v in &model.vertices {
            let bones_idx = &v.wbones;
            if bones_idx.is_empty() {
                continue;
            }
            // `wweights` 为空（BDEF1 等）按隐式权重 [1.0] 处理，取首骨。
            let k = if v.wweights.is_empty() {
                0
            } else {
                let m = bones_idx.len().min(v.wweights.len());
                let mut best = 0usize;
                let mut best_w = v.wweights[0];
                for i in 1..m {
                    let w = v.wweights[i];
                    if w > best_w {
                        best = i;
                        best_w = w;
                    }
                }
                best
            };
            let b = bones_idx[k];
            if b < 0 {
                continue;
            }
            let Some(entry) = far.get_mut(&(b as usize)) else {
                continue;
            };
            let p = [v.pos[0] as f64, v.pos[1] as f64, v.pos[2] as f64];
            let q = bones[b as usize].pos;
            let d = (p[0] - q[0] as f64) * (p[0] - q[0] as f64)
                + (p[1] - q[1] as f64) * (p[1] - q[1] as f64)
                + (p[2] - q[2] as f64) * (p[2] - q[2] as f64);
            if d > entry.0 {
                *entry = (d, Some(p));
            }
        }
    }

    // 第二阶段：算出需要改写 tail 的骨，集中写回，避免借用冲突。
    let updates: Vec<(usize, [f32; 3])> = {
        let bones = &model.bones;
        let mut ups = Vec::new();
        for &b in &leaves {
            let (d, p) = far[&b];
            let Some(p) = p else {
                continue;
            };
            let q = bones[b].pos;
            let off = [
                ((p[0] - q[0] as f64) * 0.9) as f32,
                ((p[1] - q[1] as f64) * 0.9) as f32,
                ((p[2] - q[2] as f64) * 0.9) as f32,
            ];
            let cur_len = if bones[b].tail_kind == 0 {
                if let Tail::Offset(cur) = bones[b].tail {
                    let (x, y, z) = (cur[0] as f64, cur[1] as f64, cur[2] as f64);
                    (x * x + y * y + z * z).sqrt()
                } else {
                    0.0
                }
            } else {
                0.0
            };
            if d.sqrt() * 0.9 > cur_len {
                ups.push((b, off));
            }
        }
        ups
    };
    for (b, off) in updates {
        model.bones[b].tail_kind = 0;
        model.bones[b].tail = Tail::Offset(off);
    }
}

/// 模型里没有任何会动的刚体（mode 1/2）时才返回 `true`，表示需要自动补物理。
///
/// 对应 Python 的 `needed`。只有 mode 0 碰撞体的模型仍然算「没有物理」。
pub fn needed(model: &Model) -> bool {
    !model
        .rigid_bodies
        .iter()
        .any(|rb| rb.mode == 1 || rb.mode == 2)
}

/// 往 `model.rigid_bodies` 里追加自动生成的刚体，并可能改写链尾骨的 `tail`。
///
/// 对应 Python 的 `synthesize`，返回 `(摆动骨数, 碰撞体数)`。
/// `parents` / `alias` / `human_b` 来自骨骼预处理的结果；`log` 静默时用 [`Logger::none`]；
/// `rules` 为 `None` 时使用默认规则快照。
pub fn synthesize(
    model: &mut Model,
    parents: &[i32],
    alias: &BTreeMap<usize, usize>,
    human_b: &BTreeMap<String, usize>,
    log: &mut Logger,
    rules: Option<&RuleSet>,
) -> (usize, usize) {
    let rs: &RuleSet = rules.unwrap_or_else(|| default_ruleset_ref());
    let swing_re = &rs.auto_swing_re;
    let never_re = &rs.auto_never_re;
    let face_re = &rs.auto_face_re;
    let hair_re = &rs.auto_hair_re;
    let skirt_re = &rs.auto_skirt_re;

    let nb = model.bones.len();
    let human: HashSet<usize> = human_b.values().copied().collect();
    let head = human_b.get("head").copied();

    // 模型身高（PMX 单位）：优先用全部顶点 Y 跨度，没有顶点再用骨骼，最后兜底 0。
    let ys: Vec<f64> = if !model.vertices.is_empty() {
        model.vertices.iter().map(|v| v.pos[1] as f64).collect()
    } else if !model.bones.is_empty() {
        model.bones.iter().map(|b| b.pos[1] as f64).collect()
    } else {
        vec![0.0]
    };
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    for y in ys {
        if y < ymin {
            ymin = y;
        }
        if y > ymax {
            ymax = y;
        }
    }
    let height = (ymax - ymin).max(1e-6);

    let mut children: Vec<Vec<usize>> = vec![Vec::new(); nb];
    for (i, p) in parents.iter().enumerate().take(nb) {
        if *p >= 0 && (*p as usize) < nb {
            children[*p as usize].push(i);
        }
    }

    // 沿父骨链往上找 `anc`，中间遇到别的人形骨就不算直接挂在 `anc` 下面。
    let under = |mut p: i32, anc: usize| -> bool {
        let mut seen: HashSet<i32> = HashSet::new();
        while p >= 0 && (p as usize) < nb && !seen.contains(&p) {
            if p as usize == anc {
                return true;
            }
            if human.contains(&(p as usize)) {
                return false;
            }
            seen.insert(p);
            match parents.get(p as usize) {
                Some(&np) => p = np,
                None => break,
            }
        }
        false
    };

    // 只有模型里一根名字像头发的骨都没有时，才把挂在头下面、不像五官的骨当头发。
    let by_struct = !model
        .bones
        .iter()
        .enumerate()
        .any(|(b, bone)| !human.contains(&b) && hair_re.search(&bone.name));

    let swing = |b: usize| -> bool {
        if human.contains(&b) || alias.contains_key(&b) {
            return false;
        }
        let nm = &model.bones[b].name;
        if never_re.search(nm) {
            return false;
        }
        if swing_re.search(nm) {
            return true;
        }
        by_struct
            && head.is_some_and(|h| under(parents.get(b).copied().unwrap_or(-1), h))
            && !face_re.search(nm)
    };

    let dyn_bones: Vec<usize> = (0..nb).filter(|&b| swing(b)).collect();
    leaf_tails(model, &dyn_bones, &children);

    // ---- 摆动刚体（mode 1）
    let mut new_bodies: Vec<RigidBody> = Vec::new();
    for &b in &dyn_bones {
        let bone = &model.bones[b];
        let name = if bone.name.is_empty() {
            format!("auto_{b}")
        } else {
            format!("auto_{}", bone.name)
        };
        let lower = skirt_re.search(&bone.name.to_lowercase());
        let radius = height * if lower { 0.02 } else { 0.012 };
        new_bodies.push(make_rigid_body(
            &name,
            b as i32,
            bone.pos,
            1,
            radius,
            0.0,
            [0.0, 0.0, 0.0],
        ));
    }

    // ---- 碰撞体（mode 0）
    let mut n_col = 0usize;
    if let Some(&hbone) = human_b.get("head") {
        let c = model.bones[hbone].pos;
        let pos = [c[0], (c[1] as f64 + height * 0.045) as f32, c[2]];
        new_bodies.push(make_rigid_body(
            "auto_col_head",
            hbone as i32,
            pos,
            0,
            height * 0.055,
            0.0,
            [0.0, 0.0, 0.0],
        ));
        n_col += 1;
    }
    for (k, ratio) in [
        ("upperChest", 0.065),
        ("chest", 0.065),
        ("spine", 0.06),
        ("hips", 0.06),
    ] {
        let Some(&bi) = human_b.get(k) else {
            continue;
        };
        if k == "chest" && human_b.contains_key("upperChest") {
            continue;
        }
        let name = format!("auto_col_{k}");
        new_bodies.push(make_rigid_body(
            &name,
            bi as i32,
            model.bones[bi].pos,
            0,
            height * ratio,
            0.0,
            [0.0, 0.0, 0.0],
        ));
        n_col += 1;
    }
    for (a, b) in ARM_SEG.iter().chain(LEG_SEG.iter()) {
        let (Some(&ia), Some(&ib)) = (human_b.get(*a), human_b.get(*b)) else {
            continue;
        };
        let p0 = model.bones[ia].pos;
        let p1 = model.bones[ib].pos;
        let d = [
            p1[0] as f64 - p0[0] as f64,
            p1[1] as f64 - p0[1] as f64,
            p1[2] as f64 - p0[2] as f64,
        ];
        let ln = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if ln < 1e-6 {
            continue;
        }
        let r = height
            * if a.contains("UpperLeg") {
                0.04
            } else if a.contains("LowerLeg") {
                0.03
            } else {
                0.028
            };
        let mid = [
            ((p0[0] as f64 + p1[0] as f64) / 2.0) as f32,
            ((p0[1] as f64 + p1[1] as f64) / 2.0) as f32,
            ((p0[2] as f64 + p1[2] as f64) / 2.0) as f32,
        ];
        let trimmed = (ln - 2.0 * r).max(0.0);
        let cap_height = if trimmed == 0.0 { ln * 0.5 } else { trimmed };
        let name = format!("auto_col_{a}");
        new_bodies.push(make_rigid_body(
            &name,
            ia as i32,
            mid,
            0,
            r,
            cap_height,
            rot_for_dir(d),
        ));
        n_col += 1;
    }
    model.rigid_bodies.extend(new_bodies);

    if log.enabled() && !dyn_bones.is_empty() {
        log.log(
            format!(
                "物理：模型不含物理刚体，已按骨骼名和骨架结构自动添加 {} 根摆动骨（头发、裙摆、袖子、飘带等）和 {} 个身体碰撞体",
                dyn_bones.len(),
                n_col
            ),
            None,
        );
    }
    (dyn_bones.len(), n_col)
}
