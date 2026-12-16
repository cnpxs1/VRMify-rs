//! 骨骼预处理和 glTF 节点树。
//!
//! 1:1 移植自 `convert/vrmconv/skeleton.py`：
//!
//! * [`fix_facing`]：模型侧着 / 背对时绕 Y 轴转正；
//! * [`prepare_bones`]：付与骨合并、humanoid 映射与层级修正、拓扑排序（PMX 坐标）；
//! * [`apply_tpose`]：A-pose → T-pose，骨骼位置和顶点一起重摆；
//! * [`NodeTree`]：骨骼 → glTF 节点，先记父节点 + 世界坐标，最后统一换算 translation。
//!
//! Rust 端说明：
//!
//! * Python 用 `SimpleNamespace` 表示 `prepare_bones` 的返回值，这里用强类型 [`BoneState`]；
//! * `Model` 没有 compact 顶点表，所以 `fix_facing` / `apply_tpose` 只走普通顶点列表路径；
//! * [`Vec3View`] 在 Python 里是 compact 顶点表的稀疏覆盖视图；Rust 侧没有 compact 表，
//!   改为拥有 `Vec<[f64; 3]>` 的普通结构，调用方仍可用下标 / 迭代 / 切片读取；
//! * 权重用 [`VertexWeights`]（`Vec<Vec<(骨索引, 权重)>>`），入参只读，返回新表（Python 版同样
//!   不原地篡改调用方的权重表）。

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::LazyLock;

use regex::Regex;
use serde::{Deserialize, Serialize};
use vrmify_formats::model::{Bone, Model, MorphOffset, RigidBody, Tail, Vertex};
use vrmify_rules::RuleSet;

use crate::humanoid::{
    append_aliases, bone_len, clean_parents, dist3, fix_humanoid_hierarchy, is_ancestor,
    map_humanoid, pick_toes, reparent, to_f64, topo_bones, tpose_globals, vrm_anchor_by, HIPS_Y,
    REQUIRED_0X, SYNTH,
};
use crate::logging::Logger;
use crate::mathutil::{m3vec, I3};

/// 裙摆 / 衣摆的骨名关键词（对应 Python `_WAIST_SKIRT_RE`）。
pub static WAIST_SKIRT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)skirt|スカート|裙|裾|suso|腰チェーン").expect("内置裙摆正则应当合法")
});
/// 袖 / sleeve 辅助骨的关键词（对应 Python `_SLEEVE_HELPER_RE`）。
pub static SLEEVE_HELPER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)袖|sleeve").expect("内置袖骨正则应当合法"));

/// 单个顶点的权重表：`(PMX 骨索引, 权重)`。
pub type WeightList = Vec<(usize, f64)>;
/// 整个模型的逐顶点权重表。
pub type VertexWeights = Vec<WeightList>;

/// `prepare_bones` 的结果（对应 Python 的 `SimpleNamespace`）。
///
/// * `parents[骨]`：合并付与骨 / 层级修正之后的父骨索引（`-1` 表示无父）；
/// * `alias[付与骨] = 付与親`：被并入的骨及其目标；
/// * `required`：必需 humanoid 骨位列表（始终为 0.x 的集合，与 Python 一致）；
/// * `human_b[骨位] = PMX 骨索引`：最终 humanoid 映射；
/// * `order[新序] = 原骨索引`，`remap[原索引] = 新序`：拓扑排序；
/// * `ik_follow[辅助骨] = 骨骼`：改为层级跟随的单节 IK 辅助骨；
/// * `full_grant_follow[辅助骨] = 膝骨`：累计 100% 付与被改挂的骨
///   （对应 Python 动态属性 `full_grant_follow`）。
#[derive(Clone, Debug)]
pub struct BoneState {
    pub parents: Vec<i32>,
    pub alias: BTreeMap<usize, usize>,
    pub required: Vec<String>,
    pub human_b: BTreeMap<String, usize>,
    pub order: Vec<usize>,
    pub remap: Vec<usize>,
    pub ik_follow: BTreeMap<usize, usize>,
    pub full_grant_follow: BTreeMap<usize, usize>,
}

fn rot_y(v: [f32; 3], c: f64, s: f64) -> [f32; 3] {
    [
        (v[0] as f64 * c + v[2] as f64 * s) as f32,
        v[1],
        (-v[0] as f64 * s + v[2] as f64 * c) as f32,
    ]
}

/// 模型侧着 / 背对时绕 Y 轴转正，返回转过的角度（0 / 90 / 180 / 270）。
///
/// 与 Python 版一样会原地修改 `model`。有物理刚体时不转（直接返回 0）。
pub fn fix_facing(model: &mut Model, log: &mut Logger, rules: Option<&RuleSet>) -> i32 {
    if !model.rigid_bodies.is_empty() {
        return 0;
    }
    let human = map_humanoid(&model.bones, true, &BTreeMap::new(), rules);
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for (a, b) in [
        ("leftUpperArm", "rightUpperArm"),
        ("leftUpperLeg", "rightUpperLeg"),
        ("leftShoulder", "rightShoulder"),
    ] {
        if let (Some(&l), Some(&r)) = (human.get(a), human.get(b)) {
            pairs.push((l, r));
        }
    }
    if pairs.is_empty() {
        return 0;
    }
    let mut sx = 0.0f64;
    let mut sz = 0.0f64;
    for &(l, r) in &pairs {
        sx += model.bones[l].pos[0] as f64 - model.bones[r].pos[0] as f64;
        sz += model.bones[l].pos[2] as f64 - model.bones[r].pos[2] as f64;
    }
    if sx.hypot(sz) < 1e-6 {
        return 0;
    }
    let quarter =
        ((sz.atan2(sx) / (std::f64::consts::PI / 2.0)).round_ties_even() as i64).rem_euclid(4);
    if quarter == 0 {
        return 0;
    }
    let t = quarter as f64 * std::f64::consts::PI / 2.0;
    let c = t.cos().round();
    let s = t.sin().round();
    for v in &mut model.vertices {
        v.pos = rot_y(v.pos, c, s);
        v.normal = rot_y(v.normal, c, s);
        if let Some(sdef) = &mut v.sdef {
            for p in sdef.iter_mut() {
                *p = rot_y(*p, c, s);
            }
        }
    }
    for b in &mut model.bones {
        b.pos = rot_y(b.pos, c, s);
        if b.tail_kind == 0 {
            if let Tail::Offset(tail) = &mut b.tail {
                *tail = rot_y(*tail, c, s);
            }
        }
        if let Some(axis) = &mut b.fixed_axis {
            *axis = rot_y(*axis, c, s);
        }
        if let Some((a, b2)) = &mut b.local_axis {
            *a = rot_y(*a, c, s);
            *b2 = rot_y(*b2, c, s);
        }
    }
    for mo in &mut model.morphs {
        match mo.kind {
            1 => {
                for off in &mut mo.offsets {
                    if let MorphOffset::Vertex { value, .. } = off {
                        *value = rot_y(*value, c, s);
                    }
                }
            }
            2 => {
                for off in &mut mo.offsets {
                    if let MorphOffset::Bone { translation, .. } = off {
                        *translation = rot_y(*translation, c, s);
                    }
                }
            }
            _ => {}
        }
    }
    let deg = quarter * 90;
    let which = if quarter == 2 {
        "背向前方"
    } else {
        "朝向侧面"
    };
    log.log(
        format!("朝向：模型{which}，已绕 Y 轴旋转 {deg}° 校正（左右肩 / 胯不在 X 轴上）"),
        Some("warn"),
    );
    deg as i32
}

/// 骨骼预处理入口，对应 Python 的 `prepare_bones`。
///
/// `weighted` 是挂了网格权重的骨索引集合（由上层从原始顶点权重统计得到）。
/// `rules == None` 时使用默认规则快照。
pub fn prepare_bones(
    bones: &[Bone],
    is1: bool,
    log: &mut Logger,
    weighted: &HashSet<usize>,
    rules: Option<&RuleSet>,
) -> BoneState {
    let nb = bones.len();
    let mut parents = clean_parents(bones);
    let mut alias = append_aliases(bones, &parents, 0.01, 0.5, rules);
    if !alias.is_empty() {
        for (&i, &dst) in &alias {
            for c in 0..nb {
                if parents[c] == i as i32 {
                    reparent(&mut parents, c as i32, dst as i32);
                }
            }
        }
        let names: Vec<&str> = alias
            .keys()
            .take(6)
            .map(|&i| bones[i].name.as_str())
            .collect();
        let ell = if alias.len() > 6 { "…" } else { "" };
        log.log(
            format!(
                "付与骨合并：{} 根（{}）→ 权重并入付与親",
                alias.len(),
                format!("{}{}", names.join("、"), ell)
            ),
            None,
        );
        let off: Vec<&str> = alias
            .iter()
            .filter(|(i, s)| dist3(bones[**i].pos, bones[**s].pos) > 0.01)
            .map(|(i, _)| bones[*i].name.as_str())
            .collect();
        if !off.is_empty() {
            log.log(
                format!(
                    "付与骨合并：{} 与付与親的位置略有偏差，合并后绕付与親的位置转动",
                    off.join("、")
                ),
                None,
            );
        }
    }
    // 1.0 规范里 chest / neck 可选，但不少程序、动作数据默认有，缺的话和 0.x 一样补占位骨。
    let required: Vec<String> = REQUIRED_0X.iter().map(|s| s.to_string()).collect();
    let mut human_b = map_humanoid(bones, is1, &alias, rules);
    alias_weighted_foot_ik(bones, &mut parents, &human_b, weighted, &mut alias, log);
    pick_toes(bones, &mut human_b, &alias, weighted);
    let required_set: HashSet<String> = required.iter().cloned().collect();
    fix_humanoid_hierarchy(&mut human_b, &mut parents, bones, &required_set, log);
    attach_waist_skirts(bones, &mut parents, &human_b, log);
    let ik_follow = attach_limb_ik_helpers(bones, &mut parents, &human_b, log);
    apply_rule_reparent(bones, &mut parents, &alias, &human_b, rules, log);
    let (order, remap) = topo_bones(&parents);
    BoneState {
        parents,
        alias,
        required,
        human_b,
        order,
        remap,
        ik_follow,
        full_grant_follow: BTreeMap::new(),
    }
}

/// 按 `rules.bone_reparent` 调整非人形辅助骨的父骨骼（禁止改动人形骨及其祖先，自动防环）。
pub fn apply_rule_reparent(
    bones: &[Bone],
    parents: &mut [i32],
    alias: &BTreeMap<usize, usize>,
    human_b: &BTreeMap<String, usize>,
    rules: Option<&RuleSet>,
    log: &mut Logger,
) {
    let items = match rules {
        Some(r) => r.bone_reparent.as_slice(),
        None => &[],
    };
    if items.is_empty() {
        return;
    }
    let nb = bones.len();
    let mut protected: HashSet<usize> = HashSet::new();
    for &h in human_b.values() {
        let mut cur = h as i32;
        while cur >= 0 && (cur as usize) < nb && !protected.contains(&(cur as usize)) {
            protected.insert(cur as usize);
            cur = parents[cur as usize];
        }
    }
    let mut changed: HashSet<usize> = HashSet::new();
    for rule in items {
        let to = &rule.to;
        let mut dst: Option<usize> = human_b.get(to).copied();
        if dst.is_none() {
            for (i, b) in bones.iter().enumerate() {
                if b.name == *to || b.name_en == *to {
                    dst = alias.get(&i).copied().or(Some(i));
                    if !alias.contains_key(&i) {
                        break;
                    }
                }
            }
        }
        let Some(dst) = dst else {
            continue;
        };
        if dst >= nb {
            continue;
        }
        for (i, b) in bones.iter().enumerate() {
            if protected.contains(&i)
                || alias.contains_key(&i)
                || i == dst
                || parents[i] == dst as i32
            {
                continue;
            }
            if !(rule.match_re.search(&b.name) || rule.match_re.search(&b.name_en)) {
                continue;
            }
            if let Some(ex) = &rule.exclude {
                if ex.search(&b.name) || ex.search(&b.name_en) {
                    continue;
                }
            }
            if reparent(parents, i as i32, dst as i32) {
                changed.insert(i);
            }
        }
    }
    if !changed.is_empty() {
        log.log(
            format!("规则改挂：{} 根非人形骨已按规则调整父骨骼", changed.len()),
            None,
        );
    }
}

/// 带权重且与脚踝重合的 2-link 足部 IK 控制骨并入对应 Foot。
///
/// 返回 `{并入的骨: 脚踝}`（也同时写入 `alias` / 修改 `parents`）。
pub fn alias_weighted_foot_ik(
    bones: &[Bone],
    parents: &mut [i32],
    human: &BTreeMap<String, usize>,
    weighted: &HashSet<usize>,
    alias: &mut BTreeMap<usize, usize>,
    log: &mut Logger,
) -> BTreeMap<usize, usize> {
    let mut changed: BTreeMap<usize, usize> = BTreeMap::new();
    let human_vals: HashSet<usize> = human.values().copied().collect();
    let nb = bones.len();
    let mut sorted_weighted: Vec<usize> = weighted.iter().copied().collect();
    sorted_weighted.sort_unstable();
    for side in ["left", "right"] {
        let foot = human.get(&format!("{side}Foot")).copied();
        let knee = human.get(&format!("{side}LowerLeg")).copied();
        let thigh = human.get(&format!("{side}UpperLeg")).copied();
        let (Some(foot), Some(knee), Some(thigh)) = (foot, knee, thigh) else {
            continue;
        };
        let tolerance = (dist3(bones[foot].pos, bones[knee].pos) * 0.001).max(1e-6);
        let target_links: HashSet<i32> = [knee as i32, thigh as i32].into_iter().collect();
        for &i in &sorted_weighted {
            if i >= nb || human_vals.contains(&i) || alias.contains_key(&i) {
                continue;
            }
            let Some(ik) = &bones[i].ik else {
                continue;
            };
            if ik.target != foot as i32 {
                continue;
            }
            if ik.links.len() != 2 {
                continue;
            }
            let links_set: HashSet<i32> = ik.links.iter().map(|l| l.bone).collect();
            if links_set != target_links {
                continue;
            }
            if dist3(bones[i].pos, bones[foot].pos) > tolerance {
                continue;
            }
            if is_ancestor(parents, i as i32, foot as i32) {
                continue;
            }
            alias.insert(i, foot);
            changed.insert(i, foot);
            for child in 0..nb {
                if parents[child] == i as i32 {
                    reparent(parents, child as i32, foot as i32);
                }
            }
        }
    }
    if !changed.is_empty() {
        log.log(
            format!(
                "脚部 IK 权重修复：{} 根带权重的控制骨并入对应脚踝",
                changed.len()
            ),
            None,
        );
    }
    changed
}

/// 直接挂在「腰」控制骨下（且「腰」位于 hips 之上）的裙摆 / 衣摆根骨改挂到 hips。
pub fn attach_waist_skirts(
    bones: &[Bone],
    parents: &mut [i32],
    human: &BTreeMap<String, usize>,
    log: &mut Logger,
) {
    let Some(&hips) = human.get("hips") else {
        return;
    };
    let roles: HashSet<usize> = human.values().copied().collect();
    let mut changed: Vec<String> = Vec::new();
    let nb = bones.len();
    for (i, bone) in bones.iter().enumerate() {
        let p = parents[i];
        if roles.contains(&i) || p < 0 || p as usize >= nb {
            continue;
        }
        if bones[p as usize].name != "腰" {
            continue;
        }
        if p as usize == hips || !is_ancestor(parents, p, hips as i32) {
            continue;
        }
        if !WAIST_SKIRT_RE.is_match(&bone.name) {
            continue;
        }
        if roles
            .iter()
            .any(|&h| is_ancestor(parents, i as i32, h as i32))
        {
            continue;
        }
        if reparent(parents, i as i32, hips as i32) {
            changed.push(bone.name.clone());
        }
    }
    if !changed.is_empty() {
        log.log(
            format!(
                "裙摆挂点：{} 条裙摆/衣摆从腰控制骨改挂到 hips，保留静止位置并跟随腰部转动",
                changed.len()
            ),
            None,
        );
    }
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm3(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

/// 同轴单节肢体跟随 IK 辅助骨改为父子层级跟随，返回 `{helper: driver}`。
pub fn attach_limb_ik_helpers(
    bones: &[Bone],
    parents: &mut [i32],
    human: &BTreeMap<String, usize>,
    log: &mut Logger,
) -> BTreeMap<usize, usize> {
    let nb = bones.len();
    let mut roles: BTreeMap<usize, String> = BTreeMap::new();
    for (role, &idx) in human {
        roles.insert(idx, role.clone());
    }
    let mut allowed: HashSet<String> = HashSet::new();
    for side in ["left", "right"] {
        for limb in ["Shoulder", "UpperArm", "LowerArm", "Hand", "UpperLeg"] {
            allowed.insert(format!("{side}{limb}"));
        }
    }
    let mut follow: BTreeMap<usize, usize> = BTreeMap::new();
    let anchor = |mut i: i32, parents: &[i32]| -> i32 {
        let mut seen: HashSet<i32> = HashSet::new();
        while i >= 0 && (i as usize) < nb && !seen.contains(&i) {
            if roles.contains_key(&(i as usize)) {
                return i;
            }
            seen.insert(i);
            i = parents[i as usize];
        }
        -1
    };
    // 由近端到远端迭代（肩 → 上臂 → 前臂），消除源骨序依赖。
    for _ in 0..3 {
        let mut changed = false;
        for goal in 0..nb {
            let Some(ik) = &bones[goal].ik else {
                continue;
            };
            if ik.links.len() != 1 {
                continue;
            }
            let link = &ik.links[0];
            let helper = link.bone;
            let tip = ik.target;
            if helper < 0 || helper as usize >= nb || tip < 0 || tip as usize >= nb {
                continue;
            }
            let helper_u = helper as usize;
            let tip_u = tip as usize;
            if roles.contains_key(&helper_u)
                || follow.contains_key(&helper_u)
                || parents[tip_u] != helper
            {
                continue;
            }
            if link.min.is_some() || link.max.is_some() {
                continue;
            }
            {
                let hb = &bones[helper_u];
                if hb.inherit_rot.is_some() || hb.inherit_mov.is_some() || hb.fixed_axis.is_some() {
                    continue;
                }
            }
            let length = dist3(bones[helper_u].pos, bones[tip_u].pos);
            if length < 1e-6 {
                continue;
            }
            let mut driver = anchor(parents[goal], parents);
            let mut seen: HashSet<i32> = HashSet::new();
            while driver >= 0 && !seen.contains(&driver) {
                seen.insert(driver);
                let role_opt = roles.get(&(driver as usize)).cloned();
                if let Some(role) = role_opt {
                    if allowed.contains(role.as_str()) {
                        let leg = role.ends_with("UpperLeg");
                        let mut pivot_ok = dist3(bones[helper_u].pos, bones[driver as usize].pos)
                            <= (length * if leg { 0.03 } else { 0.001 }).max(1e-6);
                        let mut tip_ok = dist3(bones[tip_u].pos, bones[goal].pos)
                            <= (length * if leg { 0.08 } else { 0.001 }).max(1e-6);
                        // 贴合袖骨可能与手臂存在轻微静止偏移，仍由单节 IK 指向手臂目标：
                        // 同向共线时允许小偏移改挂。
                        let arm_role = role.ends_with("Shoulder")
                            || role.ends_with("UpperArm")
                            || role.ends_with("LowerArm");
                        if (!pivot_ok || !tip_ok)
                            && arm_role
                            && SLEEVE_HELPER_RE.is_match(&bones[helper_u].name)
                        {
                            let origin = to_f64(bones[helper_u].pos);
                            let a = sub3(to_f64(bones[tip_u].pos), origin);
                            let z = sub3(to_f64(bones[goal].pos), origin);
                            let goal_len = norm3(z);
                            if goal_len > 1e-6 && dot3(a, z) / (length * goal_len) >= 0.995 {
                                pivot_ok = dist3(bones[helper_u].pos, bones[driver as usize].pos)
                                    <= length * 0.15;
                                tip_ok = dist3(bones[tip_u].pos, bones[goal].pos) <= length * 0.05;
                            }
                        }
                        // 短瞄准杆式单节跟随 IK：枢轴重合且前向射线同向。
                        let short_aim_role = role.ends_with("UpperArm")
                            || role.ends_with("LowerArm")
                            || role.ends_with("Hand");
                        if pivot_ok && !tip_ok && short_aim_role {
                            let origin = to_f64(bones[helper_u].pos);
                            let a = sub3(to_f64(bones[tip_u].pos), origin);
                            let z = sub3(to_f64(bones[goal].pos), origin);
                            let goal_len = norm3(z);
                            if goal_len > 1e-6
                                && length / goal_len >= 0.2
                                && length / goal_len <= 2.0
                            {
                                tip_ok = dot3(a, z) / (length * goal_len) >= 0.9995;
                            }
                        }
                        if pivot_ok && tip_ok {
                            if parents[helper_u] == driver {
                                follow.insert(helper_u, driver as usize);
                            } else if anchor(parents[helper_u], parents)
                                == anchor(parents[driver as usize], parents)
                                && !roles
                                    .keys()
                                    .any(|&h| is_ancestor(parents, helper, h as i32))
                                && reparent(parents, helper, driver)
                            {
                                follow.insert(helper_u, driver as usize);
                                changed = true;
                            }
                            if follow.contains_key(&helper_u) {
                                break;
                            }
                        }
                    }
                }
                driver = anchor(parents[driver as usize], parents);
            }
        }
        if !changed {
            break;
        }
    }
    if !follow.is_empty() {
        log.log(
            format!("肢体辅助 IK：{} 根辅助骨改为跟随对应关节", follow.len()),
            None,
        );
    }
    follow
}

fn add_acc(acc: &mut Vec<(usize, f64)>, b: usize, w: f64) {
    if let Some(e) = acc.iter_mut().find(|(k, _)| *k == b) {
        e.1 += w;
    } else {
        acc.push((b, w));
    }
}

/// 将位于 hips 祖先链上的「腰」控制骨蒙皮权重转给 hips。
pub fn remap_waist_weights(
    bones: &[Bone],
    bs: &BoneState,
    vweights: &VertexWeights,
    log: &mut Logger,
) -> VertexWeights {
    let Some(&hips) = bs.human_b.get("hips") else {
        return vweights.clone();
    };
    let human_vals: HashSet<usize> = bs.human_b.values().copied().collect();
    let controls: HashSet<usize> = bones
        .iter()
        .enumerate()
        .filter(|(i, b)| {
            b.name == "腰"
                && *i != hips
                && !human_vals.contains(i)
                && is_ancestor(&bs.parents, *i as i32, hips as i32)
        })
        .map(|(i, _)| i)
        .collect();
    if controls.is_empty() {
        return vweights.clone();
    }
    let mut out: Option<VertexWeights> = None;
    let mut count = 0usize;
    for (vi, weights) in vweights.iter().enumerate() {
        if !weights
            .iter()
            .any(|(b, w)| controls.contains(b) && *w > 0.0)
        {
            continue;
        }
        if out.is_none() {
            out = Some(vweights.clone());
        }
        let mut acc: Vec<(usize, f64)> = Vec::new();
        for &(b, w) in weights {
            let dst = if controls.contains(&b) { hips } else { b };
            add_acc(&mut acc, dst, w);
        }
        acc.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
        if let Some(o) = out.as_mut() {
            o[vi] = acc;
        }
        count += 1;
    }
    if count > 0 {
        log.log(
            format!("腰部蒙皮：{count} 个顶点的腰控制骨权重转移到 hips，保持初始位置"),
            None,
        );
    }
    out.unwrap_or_else(|| vweights.clone())
}

fn physics_set(rigid_bodies: &[RigidBody]) -> HashSet<usize> {
    rigid_bodies
        .iter()
        .filter(|rb| rb.mode == 1 || rb.mode == 2)
        .filter_map(|rb| {
            if rb.bone >= 0 {
                Some(rb.bone as usize)
            } else {
                None
            }
        })
        .collect()
}

fn alias_source(mut i: i32, alias: &BTreeMap<usize, usize>) -> i32 {
    let mut seen: HashSet<i32> = HashSet::new();
    while i >= 0 {
        if alias.get(&(i as usize)).is_none() {
            break;
        }
        if !seen.insert(i) {
            break;
        }
        i = alias[&(i as usize)] as i32;
    }
    i
}

fn physics_below(
    i: usize,
    phys: &HashSet<usize>,
    human: &HashSet<usize>,
    original: &[i32],
    nb: usize,
) -> bool {
    for &dynamic in phys {
        let mut p = dynamic as i32;
        let mut seen: HashSet<i32> = HashSet::new();
        while p >= 0 && (p as usize) < nb && !seen.contains(&p) {
            if p == i as i32 {
                return true;
            }
            if human.contains(&(p as usize)) {
                break;
            }
            seen.insert(p);
            p = original[p as usize];
        }
    }
    false
}

/// 将串联正付与累计达 100% 且下游带物理分支的静态小腿辅助骨直接改挂到膝骨。
///
/// 成功时修改 `bs.parents`、`bs.order`、`bs.remap`，并写 `bs.full_grant_follow`。
/// 返回本次改挂的 `{辅助骨: 膝骨}`。
pub fn attach_full_knee_grants(
    bones: &[Bone],
    bs: &mut BoneState,
    weighted: &HashSet<usize>,
    rigid_bodies: &[RigidBody],
    log: &mut Logger,
) -> BTreeMap<usize, usize> {
    let nb = bones.len();
    let phys = physics_set(rigid_bodies);
    if phys.is_empty() || nb == 0 {
        return BTreeMap::new();
    }
    let human: HashSet<usize> = bs.human_b.values().copied().collect();
    let targets: HashSet<usize> = bs
        .human_b
        .iter()
        .filter(|(k, _)| k.as_str() == "leftLowerLeg" || k.as_str() == "rightLowerLeg")
        .map(|(_, &v)| v)
        .collect();
    if targets.is_empty() {
        return BTreeMap::new();
    }
    let original: Vec<i32> = bs.parents.clone();
    let mut parents = bs.parents.clone();
    let mut plan: BTreeMap<usize, usize> = BTreeMap::new();
    for (i, bone) in bones.iter().enumerate() {
        let Some((grant_src, _grant_rate)) = bone.inherit_rot else {
            continue;
        };
        if !weighted.contains(&i)
            || human.contains(&i)
            || bs.alias.contains_key(&i)
            || phys.contains(&i)
        {
            continue;
        }
        let target_i32 = alias_source(grant_src, &bs.alias);
        if target_i32 < 0 {
            continue;
        }
        let target = target_i32 as usize;
        if !targets.contains(&target) || phys.contains(&target) {
            continue;
        }
        let length = bone_len(bones, &original, target);
        if length < 1e-6 {
            continue;
        }
        let mut p = i as i32;
        let mut seen: HashSet<i32> = HashSet::new();
        let mut rate = 0.0f64;
        let mut count = 0usize;
        while p >= 0 && (p as usize) < nb && !human.contains(&(p as usize)) && !seen.contains(&p) {
            seen.insert(p);
            let b = &bones[p as usize];
            let Some((ir_src, ir_rate)) = b.inherit_rot else {
                break;
            };
            let ir_rate = ir_rate as f64;
            if phys.contains(&(p as usize))
                || alias_source(ir_src, &bs.alias) != target as i32
                || !(0.05 <= ir_rate && ir_rate < 0.999)
                || b.inherit_mov.is_some()
                || b.fixed_axis.is_some()
                || b.ik.is_some()
                || dist3(b.pos, bones[target].pos) > length * 0.1
            {
                break;
            }
            rate += ir_rate;
            count += 1;
            p = original[p as usize];
        }
        if count < 2
            || (rate - 1.0).abs() > 1e-5
            || p != original[target]
            || !physics_below(i, &phys, &human, &original, nb)
            || human
                .iter()
                .any(|&h| is_ancestor(&original, i as i32, h as i32))
        {
            continue;
        }
        plan.insert(i, target);
    }
    let mut changed: BTreeMap<usize, usize> = BTreeMap::new();
    for (&i, &target) in &plan {
        if reparent(&mut parents, i as i32, target as i32) {
            changed.insert(i, target);
        }
    }
    if !changed.is_empty() {
        bs.parents = parents;
        bs.full_grant_follow = changed.clone();
        let (order, remap) = topo_bones(&bs.parents);
        bs.order = order;
        bs.remap = remap;
        log.log(
            format!(
                "膝部累计付与：{} 根累计 100% 的小腿辅助骨改为跟随膝盖，保留末端配饰物理",
                changed.len()
            ),
            None,
        );
    }
    changed
}

fn follow_target(
    src: i32,
    alias: &BTreeMap<usize, usize>,
    ik_follow: &BTreeMap<usize, usize>,
) -> i32 {
    if src < 0 {
        return src;
    }
    let a = alias.get(&(src as usize)).copied().unwrap_or(src as usize);
    ik_follow.get(&a).copied().unwrap_or(a) as i32
}

/// 按比例跟随关节的付与骨 → 新的逐顶点权重。
///
/// 只拆：付与親（并入后）是 humanoid 骨、付与率在 0.05～1 之间、和关节骨跟着同一根
/// humanoid 骨移动的骨。返回新权重表；没有可拆的骨时返回输入的一份拷贝。
pub fn split_partial(
    bones: &[Bone],
    bs: &BoneState,
    vweights: &VertexWeights,
    rigid_bodies: &[RigidBody],
    log: &mut Logger,
) -> VertexWeights {
    let n = bones.len();
    if n == 0 {
        return vweights.clone();
    }
    let hum: HashSet<usize> = bs.human_b.values().copied().collect();
    let phys = physics_set(rigid_bodies);
    let mut kids: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (c, &p) in bs.parents.iter().enumerate() {
        if p >= 0 && (p as usize) < n && p as usize != c {
            kids[p as usize].push(c);
        }
    }
    let anchor = |mut i: i32| -> i32 {
        let mut seen: HashSet<i32> = HashSet::new();
        while i >= 0 && (i as usize) < n && !seen.contains(&i) {
            if hum.contains(&(i as usize)) {
                return i;
            }
            seen.insert(i);
            i = bs.parents[i as usize];
        }
        -1
    };
    let subtree = |start: usize| -> BTreeSet<usize> {
        let mut out: BTreeSet<usize> = BTreeSet::new();
        out.insert(start);
        let mut todo = vec![start];
        while let Some(node) = todo.pop() {
            for &c in &kids[node] {
                if !hum.contains(&c) && !out.contains(&c) {
                    out.insert(c);
                    todo.push(c);
                }
            }
        }
        out
    };
    let ik_follow = &bs.ik_follow;
    let mut plan: BTreeMap<usize, (usize, f64)> = BTreeMap::new();
    let mut names: Vec<String> = Vec::new();
    for (i, b) in bones.iter().enumerate() {
        let Some((ir_src, ir_rate_f)) = b.inherit_rot else {
            continue;
        };
        let ir_rate = ir_rate_f as f64;
        if hum.contains(&i)
            || bs.alias.contains_key(&i)
            || ir_src < 0
            || ir_src as usize >= n
            || !(0.05 <= ir_rate && ir_rate <= 1.0001)
        {
            continue;
        }
        let mut s = bs
            .alias
            .get(&(ir_src as usize))
            .copied()
            .unwrap_or(ir_src as usize);
        s = ik_follow.get(&s).copied().unwrap_or(s);
        if !hum.contains(&s)
            || is_ancestor(&bs.parents, i as i32, s as i32)
            || is_ancestor(&bs.parents, s as i32, i as i32)
        {
            continue;
        }
        if anchor(bs.parents[i]) != anchor(bs.parents[s]) {
            continue;
        }
        // 串联辅助骨逐层叠加同一关节的正付与（如 0.5 + 0.5 → 1.0），超出 1.0 时回退单层付与率。
        let mut rate = ir_rate;
        let mut parent = bs.parents[i];
        let mut seen: HashSet<usize> = HashSet::new();
        seen.insert(i);
        while parent >= 0
            && (parent as usize) < n
            && !seen.contains(&(parent as usize))
            && !hum.contains(&(parent as usize))
            && !bs.alias.contains_key(&(parent as usize))
        {
            let pu = parent as usize;
            seen.insert(pu);
            if phys.contains(&pu)
                || bones[pu].inherit_mov.is_some()
                || bones[pu].fixed_axis.is_some()
            {
                break;
            }
            if let Some((prior_src, prior_rate_f)) = bones[pu].inherit_rot {
                let prior_rate = prior_rate_f as f64;
                let target = follow_target(prior_src, &bs.alias, ik_follow);
                if target != s as i32 || !(0.05 <= prior_rate && prior_rate <= 1.0001) {
                    break;
                }
                rate += prior_rate;
            }
            parent = bs.parents[pu];
        }
        if rate > 1.0001 {
            rate = ir_rate;
        }
        rate = rate.min(1.0);
        if rate >= 0.999
            && dist3(b.pos, bones[s].pos) > {
                let sp = bs.parents[s];
                let parent_dist = if sp >= 0 {
                    dist3(bones[sp as usize].pos, bones[s].pos)
                } else {
                    0.0
                };
                parent_dist.max(bone_len(bones, &bs.parents, s))
            }
        {
            continue;
        }
        let sub = subtree(i);
        if sub.iter().any(|k| phys.contains(k)) {
            continue;
        }
        for &k in &sub {
            if k == i || bones[k].inherit_rot.is_none() {
                plan.entry(k).or_insert((s, rate));
            }
        }
        names.push(bones[i].name.clone());
    }
    if plan.is_empty() {
        return vweights.clone();
    }
    let mut out = vweights.clone();
    let mut nv = 0usize;
    for (vi, wl) in vweights.iter().enumerate() {
        if !wl.iter().any(|(b, _)| plan.contains_key(b)) {
            continue;
        }
        let mut acc: Vec<(usize, f64)> = Vec::new();
        for &(b, w) in wl {
            if let Some(&(s, r)) = plan.get(&b) {
                add_acc(&mut acc, s, w * r);
                if r < 1.0 {
                    add_acc(&mut acc, b, w * (1.0 - r));
                }
            } else {
                add_acc(&mut acc, b, w);
            }
        }
        acc.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
        acc.truncate(4);
        let tot_raw: f64 = acc.iter().map(|&(_, w)| w).sum();
        let tot = if tot_raw == 0.0 { 1.0 } else { tot_raw };
        out[vi] = acc.iter().map(|&(b, w)| (b, w / tot)).collect();
        nv += 1;
    }
    if nv > 0 {
        let shown = names.iter().take(6).cloned().collect::<Vec<_>>().join("、");
        let ell = if names.len() > 6 { "…" } else { "" };
        log.log(
            format!(
                "付与骨：{} 根按比例跟随关节的骨（{}{}）→ 权重按付与率分给关节骨，共 {} 个顶点",
                names.len(),
                shown,
                ell,
                nv
            ),
            None,
        );
    }
    out
}

/// 朴素的 3D 向量集合（Python `Vec3View` 的拥有数据简化版）。
///
/// 对应 Python 的 `skeleton.Vec3View`：Python 版是 compact 顶点表上的稀疏 float64
/// 覆盖视图，Rust 侧没有 compact 表，这里直接拥有全部 `[f64; 3]`。支持下标、切片、
/// 迭代和 `Deref` 到切片。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Vec3View {
    pub data: Vec<[f64; 3]>,
}

impl Vec3View {
    /// 从已有向量构造。
    pub fn new(data: Vec<[f64; 3]>) -> Self {
        Vec3View { data }
    }

    /// 从 PMX 的 f32 坐标表构造（提升为 f64）。
    pub fn from_f32(values: &[[f32; 3]]) -> Self {
        Vec3View {
            data: values.iter().map(|&v| to_f64(v)).collect(),
        }
    }

    /// 元素个数。
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// 是否为空。
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// 按索引取值（越界返回 `None`）。
    pub fn get(&self, i: usize) -> Option<[f64; 3]> {
        self.data.get(i).copied()
    }

    /// 按索引写值（越界忽略）。
    pub fn set(&mut self, i: usize, v: [f64; 3]) {
        if let Some(slot) = self.data.get_mut(i) {
            *slot = v;
        }
    }

    /// 迭代所有向量。
    pub fn iter(&self) -> impl Iterator<Item = [f64; 3]> + '_ {
        self.data.iter().copied()
    }

    /// 作为切片读取。
    pub fn as_slice(&self) -> &[[f64; 3]] {
        &self.data
    }

    /// 取出内部数据。
    pub fn into_vec(self) -> Vec<[f64; 3]> {
        self.data
    }

    /// 与 Python 类的 `is_vec3view` 标记同义；始终为 `true`。
    pub fn is_vec3view(&self) -> bool {
        true
    }
}

impl std::ops::Deref for Vec3View {
    type Target = [[f64; 3]];
    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

impl From<Vec<[f64; 3]>> for Vec3View {
    fn from(data: Vec<[f64; 3]>) -> Self {
        Vec3View { data }
    }
}

impl From<Vec3View> for Vec<[f64; 3]> {
    fn from(v: Vec3View) -> Self {
        v.data
    }
}

impl FromIterator<[f64; 3]> for Vec3View {
    fn from_iter<T: IntoIterator<Item = [f64; 3]>>(iter: T) -> Self {
        Vec3View {
            data: iter.into_iter().collect(),
        }
    }
}

/// `apply_tpose` 的返回值（与 Python 的五元组同义）。
#[derive(Clone, Debug, Default)]
pub struct TposeResult {
    /// 每根骨的 T-pose 全局变换；没做 T-pose 时为 `None`。
    pub glob: Option<BTreeMap<usize, ([f64; 9], [f64; 3])>>,
    /// T-pose 后的骨骼位置（PMX 坐标，未缩放）。
    pub bpos: Vec<[f64; 3]>,
    /// T-pose 后的顶点位置。
    pub vpos: Vec<[f64; 3]>,
    /// T-pose 后的顶点法线。
    pub vnrm: Vec<[f64; 3]>,
    /// 每个顶点的混合旋转；没动或没做 T-pose 时为 `None`。
    pub vmat: Option<Vec<Option<[f64; 9]>>>,
}

impl TposeResult {
    /// 转成与 Python 返回值同顺序的五元组。
    pub fn into_tuple(
        self,
    ) -> (
        Option<BTreeMap<usize, ([f64; 9], [f64; 3])>>,
        Vec<[f64; 3]>,
        Vec<[f64; 3]>,
        Vec<[f64; 3]>,
        Option<Vec<Option<[f64; 9]>>>,
    ) {
        (self.glob, self.bpos, self.vpos, self.vnrm, self.vmat)
    }
}

/// A-pose → T-pose（线性混合蒙皮），对应 Python `apply_tpose`。
///
/// 输入顶点 / 骨骼 / 权重只读；返回 [`TposeResult`]（可用 [`TposeResult::into_tuple`]
/// 转成 Python 顺序的五元组）。`vweights` 的索引与 `verts` 一一对应。
pub fn apply_tpose(
    verts: &[Vertex],
    bones: &[Bone],
    bs: &BoneState,
    vweights: &VertexWeights,
    tpose: bool,
    log: &mut Logger,
) -> TposeResult {
    let nb = bones.len();
    let mut vmat: Option<Vec<Option<[f64; 9]>>> = None;
    let mut bpos: Vec<[f64; 3]> = bones.iter().map(|b| to_f64(b.pos)).collect();
    let glob = if tpose && nb > 0 {
        tpose_globals(bones, &bs.parents, &bs.order, &bs.human_b, log)
    } else {
        None
    };
    let mut vpos: Vec<[f64; 3]> = verts.iter().map(|v| to_f64(v.pos)).collect();
    let mut vnrm: Vec<[f64; 3]> = verts.iter().map(|v| to_f64(v.normal)).collect();
    if let Some(glob) = &glob {
        bpos = Vec::with_capacity(nb);
        for i in 0..nb {
            let (m, t) = glob[&i];
            let q = m3vec(&m, &to_f64(bones[i].pos));
            bpos.push([q[0] + t[0], q[1] + t[1], q[2] + t[2]]);
        }
        let mut vm: Vec<Option<[f64; 9]>> = vec![None; verts.len()];
        let moved: HashSet<usize> = glob
            .iter()
            .filter(|(_, (m, _))| *m != I3)
            .map(|(&b, _)| b)
            .collect();
        if !moved.is_empty() {
            for (vi, wl) in vweights.iter().enumerate() {
                let (m_arr, t_arr): ([f64; 9], [f64; 3]) = if wl.len() == 1 {
                    let (b0, w0) = wl[0];
                    if !moved.contains(&b0) {
                        continue;
                    }
                    let (gm, gt) = *glob.get(&b0).expect("顶点权重引用了不存在的骨");
                    if w0 == 1.0 {
                        (gm, gt)
                    } else {
                        let mut mm = [0.0f64; 9];
                        for k in 0..9 {
                            mm[k] = gm[k] * w0;
                        }
                        (mm, [gt[0] * w0, gt[1] * w0, gt[2] * w0])
                    }
                } else {
                    if !wl.iter().any(|(b, _)| moved.contains(b)) {
                        continue;
                    }
                    let mut mm = [0.0f64; 9];
                    let mut tt = [0.0f64; 3];
                    for &(b, w) in wl {
                        let (gm, gt) = *glob.get(&b).expect("顶点权重引用了不存在的骨");
                        for k in 0..9 {
                            mm[k] += gm[k] * w;
                        }
                        tt[0] += gt[0] * w;
                        tt[1] += gt[1] * w;
                        tt[2] += gt[2] * w;
                    }
                    (mm, tt)
                };
                let (m0, m1, m2, m3, m4, m5, m6, m7, m8) = (
                    m_arr[0], m_arr[1], m_arr[2], m_arr[3], m_arr[4], m_arr[5], m_arr[6], m_arr[7],
                    m_arr[8],
                );
                let (t0, t1, t2) = (t_arr[0], t_arr[1], t_arr[2]);
                let (px, py, pz) = (vpos[vi][0], vpos[vi][1], vpos[vi][2]);
                vpos[vi] = [
                    m0 * px + m1 * py + m2 * pz + t0,
                    m3 * px + m4 * py + m5 * pz + t1,
                    m6 * px + m7 * py + m8 * pz + t2,
                ];
                let (nx, ny, nz) = (vnrm[vi][0], vnrm[vi][1], vnrm[vi][2]);
                vnrm[vi] = [
                    m0 * nx + m1 * ny + m2 * nz,
                    m3 * nx + m4 * ny + m5 * nz,
                    m6 * nx + m7 * ny + m8 * nz,
                ];
                vm[vi] = Some(m_arr);
            }
        }
        vmat = Some(vm);
    }
    TposeResult {
        glob,
        bpos,
        vpos,
        vnrm,
        vmat,
    }
}

/// 一个 glTF 节点（[`NodeTree::gltf_nodes`] 的输出元素）。
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct GltfNode {
    pub name: String,
    pub translation: [f64; 3],
    /// 子节点序号；没有子节点时为空，不序列化。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub children: Option<Vec<usize>>,
}

/// glTF 节点：名字、父节点、世界坐标（VRM 坐标）。骨骼按拓扑序排在最前面。
///
/// 对应 Python 的 `NodeTree`。`names` / `parent` / `wpos` 与 Python 同名属性一样
/// 公开可读写（SpringBone 等后续阶段会直接改父节点 / 读取位置）。
#[derive(Clone, Debug)]
pub struct NodeTree {
    pub names: Vec<String>,
    pub parent: Vec<Option<usize>>,
    pub wpos: Vec<[f64; 3]>,
    /// 原骨索引 → 拓扑序号（对应 Python `_remap`，由 `BoneState.remap` 复制而来）。
    remap: Vec<usize>,
    /// 拓扑序号 → 当前节点序号（删节点后可能为 `None`），对应 Python `_of_bone`。
    of_bone: Vec<Option<usize>>,
    name_set: Option<HashSet<String>>,
}

impl NodeTree {
    /// 构造节点树。`bpos` 是按**原骨索引**排列的骨骼位置；`xf` 把 PMX 坐标映射成
    /// VRM 坐标（缩放 / 手性修正，由上层传入）。
    pub fn new<F>(bones: &[Bone], bs: &BoneState, bpos: &[[f64; 3]], xf: F) -> Self
    where
        F: Fn([f64; 3]) -> [f64; 3],
    {
        let mut names: Vec<String> = Vec::new();
        let mut parent: Vec<Option<usize>> = Vec::new();
        let mut wpos: Vec<[f64; 3]> = Vec::new();
        let mut of_bone: Vec<Option<usize>> = vec![Some(0); bones.len()];
        for (new_i, &old_i) in bs.order.iter().enumerate() {
            let par = bs.parents[old_i];
            if new_i < of_bone.len() {
                of_bone[new_i] = Some(names.len());
            }
            let nm = if bones[old_i].name.is_empty() {
                format!("bone{old_i}")
            } else {
                bones[old_i].name.clone()
            };
            names.push(nm);
            let pnode = if par >= 0 {
                let pnew = bs.remap[par as usize];
                if pnew < new_i {
                    of_bone.get(pnew).copied().flatten()
                } else {
                    None
                }
            } else {
                None
            };
            parent.push(pnode);
            wpos.push(xf(bpos[old_i]));
        }
        if bones.is_empty() {
            // 极端情况：没有骨骼。
            names.push("root_bone".to_string());
            parent.push(None);
            wpos.push([0.0, 0.0, 0.0]);
        }
        NodeTree {
            names,
            parent,
            wpos,
            remap: bs.remap.clone(),
            of_bone,
            name_set: None,
        }
    }

    /// PMX 骨骼序号 → 节点序号；无效 / 已删除返回 `None`。
    pub fn bone_node(&self, pmx_index: usize) -> Option<usize> {
        if pmx_index >= self.of_bone.len() {
            return None;
        }
        let new_i = *self.remap.get(pmx_index)?;
        self.of_bone.get(new_i).copied().flatten()
    }

    /// 节点世界坐标。
    pub fn node_pos(&self, n: usize) -> [f64; 3] {
        self.wpos[n]
    }

    /// 节点世界坐标的引用形式。
    pub fn node_pos_ref(&self, n: usize) -> &[f64; 3] {
        &self.wpos[n]
    }

    /// `a` 是否是 `b` 的祖先（含 `a == b`）；遇到环也会停。
    pub fn is_ancestor(&self, a: usize, b: usize) -> bool {
        let mut seen: HashSet<usize> = HashSet::new();
        let mut cur: Option<usize> = Some(b);
        while let Some(x) = cur {
            if seen.contains(&x) {
                break;
            }
            if x == a {
                return true;
            }
            seen.insert(x);
            cur = self.parent[x];
        }
        false
    }

    /// 新增一个节点（重名时加 `_2`、`_3` …），返回序号。
    pub fn add_node(&mut self, name: &str, parent: Option<usize>, pos: [f64; 3]) -> usize {
        if self.name_set.is_none() {
            self.name_set = Some(self.names.iter().cloned().collect());
        }
        let mut nm = name.to_string();
        let mut k = 2usize;
        while self
            .name_set
            .as_ref()
            .map(|s| s.contains(&nm))
            .unwrap_or(false)
        {
            nm = format!("{name}_{k}");
            k += 1;
        }
        if let Some(s) = self.name_set.as_mut() {
            s.insert(nm.clone());
        }
        self.names.push(nm);
        self.parent.push(parent);
        self.wpos.push(pos);
        self.names.len() - 1
    }

    /// 修改节点的父节点。
    pub fn set_parent(&mut self, node: usize, parent: Option<usize>) {
        self.parent[node] = parent;
    }

    fn ensure_humanoid_node<U: Fn(f64, f64, f64) -> [f64; 3]>(
        &mut self,
        name: &str,
        human: &mut BTreeMap<String, usize>,
        required: &HashSet<String>,
        unit: &U,
    ) -> usize {
        if let Some(&idx) = human.get(name) {
            return idx;
        }
        let pname = vrm_anchor_by(name, |k| human.contains_key(k) || required.contains(k));
        let pnode = match pname {
            Some(pn) => Some(self.ensure_humanoid_node(pn, human, required, unit)),
            None => None,
        };
        // 已有的、规范上应挂在本骨位下的 humanoid 骨（比如缺 spine 时的 chest）。
        let keys: Vec<String> = human.keys().cloned().collect();
        let mut kids: Vec<usize> = Vec::new();
        for h in &keys {
            if vrm_anchor_by(h, |k| human.contains_key(k) || k == name) == Some(name) {
                let node = human[h];
                let skip = match pnode {
                    Some(pn) => self.is_ancestor(node, pn),
                    None => false,
                };
                if !skip {
                    kids.push(node);
                }
            }
        }
        let pos: [f64; 3] = if !kids.is_empty() {
            let nk = kids.len() as f64;
            let mut kc = [0.0f64; 3];
            for &k in &kids {
                for j in 0..3 {
                    kc[j] += self.wpos[k][j];
                }
            }
            for j in 0..3 {
                kc[j] /= nk;
            }
            match pnode {
                Some(pn) => {
                    let mut p = [0.0f64; 3];
                    for j in 0..3 {
                        p[j] = (self.wpos[pn][j] + kc[j]) * 0.5;
                    }
                    p
                }
                None => kc,
            }
        } else {
            let off = SYNTH.get(name).copied().unwrap_or([0.0, 0.05, 0.0]);
            let d = unit(off[0], off[1], off[2]);
            match pnode {
                None => {
                    if name == "hips" {
                        [0.0, HIPS_Y, 0.0]
                    } else {
                        d
                    }
                }
                Some(pn) => {
                    let mut p = [0.0f64; 3];
                    for j in 0..3 {
                        p[j] = self.wpos[pn][j] + d[j];
                    }
                    p
                }
            }
        };
        let idx = self.names.len();
        self.names.push(format!("vrm_{name}"));
        self.parent.push(pnode);
        self.wpos.push(pos);
        for k in kids {
            self.parent[k] = Some(idx);
        }
        human.insert(name.to_string(), idx);
        idx
    }

    /// humanoid 骨位 → 节点；缺失的必需骨位补占位骨（`vrm_*`）。
    ///
    /// `required` 要补的骨位列表；`roots` 是另外要补的骨位（0.x 的两节拇指缺掌根那节
    /// `ThumbProximal` 时补一个，插在手和第二节之间）。
    ///
    /// `unit(left, up, front)` 把规范方向换算成当前坐标系里的向量（VRM 1.0 左 +X、
    /// 前 +Z；0.x 左 −X、前 −Z）。Rust 端用泛型闭包传入，也可直接用 [`unit_vector`]:
    ///
    /// ```ignore
    /// let human = tree.humanoid(&bs.human_b, &bs.required, unit_vector(true), &mut log, &roots);
    /// ```
    pub fn humanoid<U>(
        &mut self,
        human_b: &BTreeMap<String, usize>,
        required: &[String],
        unit: U,
        log: &mut Logger,
        roots: &[String],
    ) -> BTreeMap<String, usize>
    where
        U: Fn(f64, f64, f64) -> [f64; 3],
    {
        let mut human: BTreeMap<String, usize> = BTreeMap::new();
        for (k, &v) in human_b {
            let node = self
                .bone_node(v)
                .unwrap_or_else(|| panic!("humanoid 骨位 {k} 指向无效骨骼 {v}"));
            human.insert(k.clone(), node);
        }
        let req: HashSet<String> = required.iter().cloned().collect();
        for r in required {
            if !human.contains_key(r) {
                self.ensure_humanoid_node(r, &mut human, &req, &unit);
                log.log(format!("骨骼：模型缺少 {r}，已生成占位骨骼"), Some("warn"));
            }
        }
        let added: Vec<String> = roots
            .iter()
            .filter(|r| !human.contains_key(*r))
            .cloned()
            .collect();
        for r in &added {
            self.ensure_humanoid_node(r, &mut human, &req, &unit);
        }
        if !added.is_empty() {
            log.log(
                format!(
                    "骨骼：拇指只有两节（{}），已在手腕和第二节之间补上掌根那节，0.x 和 1.0 的拇指各节对应一致",
                    added.join("、")
                ),
                None,
            );
        }
        human
    }

    /// hips 放到骨盆（大腿根往上一点），不和 spine 重合。只改节点世界位置。
    pub fn lower_hips(&mut self, human: &BTreeMap<String, usize>, log: &mut Logger) {
        for k in ["hips", "spine", "leftUpperLeg", "rightUpperLeg"] {
            if !human.contains_key(k) {
                return;
            }
        }
        let h = human["hips"];
        let s = human["spine"];
        let leg_y =
            (self.wpos[human["leftUpperLeg"]][1] + self.wpos[human["rightUpperLeg"]][1]) * 0.5;
        let gap = self.wpos[s][1] - leg_y;
        if gap <= 0.02 || self.wpos[s][1] - self.wpos[h][1] >= 0.1 * gap {
            return;
        }
        let old = self.wpos[h];
        self.wpos[h] = [old[0], leg_y + 0.43 * gap, old[2]];
        log.log(
            format!(
                "hips：已移至骨盆，下移 {:.1} cm（原与 spine 相距 {:.1} mm）",
                (old[1] - self.wpos[h][1]) * 100.0,
                (self.wpos[s][1] - old[1]).abs() * 1000.0
            ),
            None,
        );
    }

    /// 只留 `core` 里的节点和连接它们所需的祖先，其余删掉，返回 `旧序号 → 新序号`。
    ///
    /// `collapse == true` 时祖先也不留：没有权重的中间节点一并去掉，子节点挂到最近的
    /// 保留祖先上。节点位置是世界坐标，删掉中间节点不改变其余节点的位置。
    pub fn prune<I>(&mut self, core: I, collapse: bool) -> BTreeMap<usize, usize>
    where
        I: IntoIterator<Item = usize>,
    {
        let mut keep: HashSet<usize> = core.into_iter().collect();
        if !collapse {
            let initial: Vec<usize> = keep.iter().copied().collect();
            for n in initial {
                let mut p = self.parent[n];
                while let Some(pi) = p {
                    if keep.contains(&pi) {
                        break;
                    }
                    keep.insert(pi);
                    p = self.parent[pi];
                }
            }
        }
        let order: Vec<usize> = (0..self.names.len()).filter(|i| keep.contains(i)).collect();
        let new: BTreeMap<usize, usize> = order.iter().enumerate().map(|(k, &o)| (o, k)).collect();
        let mut new_parents: Vec<Option<usize>> = Vec::with_capacity(order.len());
        for &i in &order {
            let mut p = self.parent[i];
            let mut found: Option<usize> = None;
            while let Some(pi) = p {
                if let Some(&nn) = new.get(&pi) {
                    found = Some(nn);
                    break;
                }
                p = self.parent[pi];
            }
            new_parents.push(found);
        }
        self.parent = new_parents;
        self.names = order.iter().map(|&i| self.names[i].clone()).collect();
        self.wpos = order.iter().map(|&i| self.wpos[i]).collect();
        self.of_bone = self
            .of_bone
            .iter()
            .map(|o| o.and_then(|n| new.get(&n).copied()))
            .collect();
        self.name_set = None;
        new
    }

    /// → (glTF 节点列表, 没有父节点的节点序号)。`translation` 按父节点换算成局部值。
    pub fn gltf_nodes(&self) -> (Vec<GltfNode>, Vec<usize>) {
        let mut nodes: Vec<GltfNode> = Vec::with_capacity(self.names.len());
        let mut top: Vec<usize> = Vec::new();
        for (i, nm) in self.names.iter().enumerate() {
            let p = self.parent[i];
            let base = match p {
                Some(pi) => self.wpos[pi],
                None => [0.0, 0.0, 0.0],
            };
            nodes.push(GltfNode {
                name: nm.clone(),
                translation: [
                    self.wpos[i][0] - base[0],
                    self.wpos[i][1] - base[1],
                    self.wpos[i][2] - base[2],
                ],
                children: None,
            });
        }
        for (i, p) in self.parent.iter().enumerate() {
            match p {
                Some(pi) => nodes[*pi].children.get_or_insert_with(Vec::new).push(i),
                None => top.push(i),
            }
        }
        (nodes, top)
    }
}

/// 对应 Python `pmx2vrm` 里的 `unit(left, up, front)` 闭包。
///
/// `is1 == true` 时 VRM 1.0 左 +X、前 +Z；否则 0.x 左右前后取反。
pub fn unit_vector(is1: bool) -> impl Fn(f64, f64, f64) -> [f64; 3] {
    move |left, up, front| {
        if is1 {
            [left, up, front]
        } else {
            [-left, up, -front]
        }
    }
}
