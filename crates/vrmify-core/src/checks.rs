//! 转换后的自检：只在日志里提示，不改输出。
//!
//! 1:1 移植自 `convert/vrmconv/checks.py`：
//!
//! * [`follow`]：网格在 MMD 里跟着哪些关节动、在 VRM 里还跟不跟；
//! * [`odd_bones`]：humanoid 骨位置明显不对（在身体另一侧、离父骨太远、离网格太远）；
//! * [`report`]：跑两项检查，把问题写进日志（`warn`）。
//!
//! Rust 端的 `bpos` / `vpos` 是按原骨索引 / 顶点顺序排列的 `[f64; 3]`，
//! 权重用 [`VertexWeights`]，骨骼状态用 [`BoneState`]。

use std::collections::{HashMap, HashSet};

use vrmify_formats::model::Bone;

use crate::humanoid::{clean_parents, vrm_anchor_by};
use crate::logging::Logger;
use crate::skeleton::{BoneState, VertexWeights};

/// 少于这么多顶点的问题不提示（个别顶点权重刷错很常见，看不出来）。
pub const MIN_VERTS: usize = 20;
/// [`follow`] 的默认容差。
pub const DEFAULT_FOLLOW_TOL: f64 = 0.3;
/// [`odd_bones`] 的默认离网格阈值（模型高度的倍数）。
pub const DEFAULT_FAR: f64 = 0.1;
/// [`odd_bones`] 的默认离父骨位阈值（模型高度的倍数）。
pub const DEFAULT_SEG: f64 = 0.35;
/// [`odd_bones`] 的默认左右侧阈值（模型高度的倍数）。
pub const DEFAULT_SIDE: f64 = 0.02;

/// 一条「MMD 里跟着动、VRM 里不跟着动」的顶点统计。
///
/// 与 Python `follow` 返回的五元组同义；Rust 端用元组表达：
/// `(顶点数, 主要挂到的骨, humanoid 骨位, MMD 跟随率, VRM 跟随率)`。
pub type FollowItem = (usize, usize, String, f64, f64);

/// `odd_bones` 的原因与数值。
///
/// 数值约定与 Python 一致：`Side` / `Far` 是模型高度的倍数，
/// `Seg` 是 `(父骨位, 距离 / 模型高度)`。
#[derive(Clone, Debug, PartialEq)]
pub enum OddKind {
    /// 左边的骨在身体右侧（或反过来）；值为 `|x| / 身高`。
    Side(f64),
    /// 离 humanoid 父骨位太远；值为 `(父骨位, 距离 / 身高)`。
    Seg(String, f64),
    /// 附近没有任何顶点；值为 `far` 阈值（模型高度的倍数）。
    Far(f64),
}

/// `odd_bones` 的一条结果（对应 Python 的四元组 `(骨位, 骨, 原因, 数值)`）。
#[derive(Clone, Debug, PartialEq)]
pub struct OddBone {
    /// VRM humanoid 骨位。
    pub slot: String,
    /// PMX 骨索引。
    pub bone: usize,
    /// 原因与数值。
    pub kind: OddKind,
}

/// 在有序字典式累加表里加一项：存在则原位相加，不存在则追加到末尾。
///
/// 用 `Vec` 保留 Python `dict` 的插入顺序，确保同顶点数时的输出顺序及日志顺序稳定。
fn om_add(map: &mut Vec<(String, f64)>, key: &str, value: f64) {
    if let Some(e) = map.iter_mut().find(|(k, _)| k == key) {
        e.1 += value;
    } else {
        map.push((key.to_string(), value));
    }
}

/// 读取累加表里的值；不存在按 0 处理（对应 Python `dict.get(key, 0.0)`）。
fn om_get(map: &[(String, f64)], key: &str) -> f64 {
    map.iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| *v)
        .unwrap_or(0.0)
}

/// 骨自己的旋转里有哪些关节：`{骨位: 比例}`（对应 Python `follow` 里的 `local`）。
fn local_slots(
    i: usize,
    depth: usize,
    bones: &[Bone],
    slot: &HashMap<usize, String>,
    memo: &mut HashMap<usize, Vec<(String, f64)>>,
) -> Vec<(String, f64)> {
    if let Some(v) = memo.get(&i) {
        return v.clone();
    }
    let mut out: Vec<(String, f64)> = Vec::new();
    if let Some(h) = slot.get(&i) {
        out.push((h.clone(), 1.0));
    }
    if let Some((src, rate)) = bones[i].inherit_rot {
        if depth < 16 && src >= 0 && (src as usize) < bones.len() && src as usize != i {
            let sub = local_slots(src as usize, depth + 1, bones, slot, memo);
            for (h, r) in sub {
                om_add(&mut out, &h, rate as f64 * r);
            }
        }
    }
    memo.insert(i, out.clone());
    out
}

/// 骨在（清理后的）父骨链上的深度，对应 Python `_depth`。
fn depth(parents: &[i32], i: usize) -> usize {
    let mut d = 0usize;
    let mut seen: HashSet<usize> = HashSet::new();
    let mut cur = i;
    loop {
        if cur >= parents.len() {
            break;
        }
        let p = parents[cur];
        if !(p >= 0 && (p as usize) < parents.len()) {
            break;
        }
        if !seen.insert(cur) {
            break;
        }
        cur = p as usize;
        d += 1;
    }
    d
}

/// 从骨 `b` 沿 VRM 父骨链往上，收集祖先里的 humanoid 骨位（hips 除外）。
///
/// 对应 Python `follow` 里的 `vrm_of`；结果按骨缓存。
fn vrm_slots_of(
    b: usize,
    n: usize,
    bs: &BoneState,
    slot: &HashMap<usize, String>,
    memo: &mut HashMap<usize, HashSet<String>>,
) -> HashSet<String> {
    if let Some(v) = memo.get(&b) {
        return v.clone();
    }
    let mut set: HashSet<String> = HashSet::new();
    let mut k: i64 = b as i64;
    let mut seen: HashSet<i64> = HashSet::new();
    while k >= 0 && (k as usize) < n && !seen.contains(&k) {
        let ku = k as usize;
        if let Some(h) = slot.get(&ku) {
            set.insert(h.clone());
        }
        seen.insert(k);
        k = bs.parents.get(ku).copied().unwrap_or(-1) as i64;
    }
    memo.insert(b, set.clone());
    set
}

/// 找出 MMD 里跟着动、VRM 里跟不动的顶点，按顶点数从多到少返回。
///
/// 对应 Python 的 `follow(bones, bs, raw_weights, vweights, tol=0.3)`。
/// 每个元素是 `(顶点数, 骨, humanoid 骨位, MMD 跟随率, VRM 跟随率)`。
/// `raw_weights` 是不带付与别名的原始权重，`vweights` 是最终权重；
/// hips 不比（MMD 的上半身不在下半身下，VRM 要求在，这是有意改的）。
pub fn follow(
    bones: &[Bone],
    bs: &BoneState,
    raw_weights: &VertexWeights,
    vweights: &VertexWeights,
    tol: f64,
) -> Vec<FollowItem> {
    let n = bones.len();
    if n == 0 {
        return Vec::new();
    }
    // Python 这里用的是原始骨骼的父骨表（清理越界 / 自指），不是 bs.parents。
    let orig = clean_parents(bones);
    // 骨索引 → humanoid 骨位（hips 不参与跟随判断）。
    let mut slot: HashMap<usize, String> = HashMap::new();
    for (h, &i) in bs.human_b.iter() {
        if h != "hips" {
            slot.insert(i, h.clone());
        }
    }

    // 每根骨的局部贡献：沿 inherit_rot 递归，最多 16 层。
    let mut memo_l: HashMap<usize, Vec<(String, f64)>> = HashMap::new();
    // 每根骨沿「MMD 原始父骨链」累计的关节贡献；按深度从浅到深算，父在前。
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| depth(&orig, i));
    let mut memo_m: HashMap<usize, Vec<(String, f64)>> = HashMap::new();
    for &i in &order {
        let mut out: Vec<(String, f64)> = if orig[i] >= 0 {
            memo_m.get(&(orig[i] as usize)).cloned().unwrap_or_default()
        } else {
            Vec::new()
        };
        let loc = local_slots(i, 0, bones, &slot, &mut memo_l);
        for (h, r) in loc {
            om_add(&mut out, &h, r);
        }
        memo_m.insert(i, out);
    }

    // 只检查可能不一致的骨：MMD 里的跟随比例与（并入别名后）VRM 祖先里的存在性不同。
    let mut vrm: HashMap<usize, HashSet<String>> = HashMap::new();
    let mut odd: HashSet<usize> = HashSet::new();
    for b in 0..n {
        let want = &memo_m[&b];
        let ab = bs.alias.get(&b).copied().unwrap_or(b);
        let got = vrm_slots_of(ab, n, bs, &slot, &mut vrm);
        let mismatch = want.iter().any(|(h, r)| {
            let target = if got.contains(h) { 1.0 } else { 0.0 };
            (r - target).abs() >= tol
        }) || got.iter().any(|h| !want.iter().any(|(k, _)| k == h));
        if mismatch {
            odd.insert(b);
        }
    }
    if odd.is_empty() {
        return Vec::new();
    }

    // 按首次出现顺序保存 (主要骨, 骨位) 的统计，匹配 Python dict 的遍历顺序。
    struct Found {
        main: usize,
        slot: String,
        count: usize,
        sum_want: f64,
        sum_got: f64,
    }
    let mut found: Vec<Found> = Vec::new();

    for (vi, wl) in raw_weights.iter().enumerate() {
        if wl.len() == 1 {
            if !odd.contains(&wl[0].0) {
                continue;
            }
        } else if !wl.iter().any(|(b, _)| odd.contains(b)) {
            continue;
        }

        // MMD 侧：按原始权重累加每根骨沿原始父骨链 / 付与得到的关节旋转比例。
        let mut want: Vec<(String, f64)> = Vec::new();
        for &(b, w) in wl {
            if let Some(mm) = memo_m.get(&b) {
                for (h, r) in mm {
                    om_add(&mut want, h, w * r);
                }
            }
        }
        // VRM 侧：按最终权重，累加祖先里有该关节的骨。
        let mut got: Vec<(String, f64)> = Vec::new();
        if let Some(vwl) = vweights.get(vi) {
            for &(b, w) in vwl {
                let slots = vrm_slots_of(b, n, bs, &slot, &mut vrm);
                for h in &slots {
                    om_add(&mut got, h, w);
                }
            }
        }

        for (h, r) in &want {
            let g = om_get(&got, h);
            if r - g >= tol {
                // 主要挂在哪根骨上：权重最大者，并列取最先出现的那根（Python max 语义）。
                let Some(&(first_b, first_w)) = wl.first() else {
                    continue;
                };
                let mut main = first_b;
                let mut best_w = first_w;
                for &(b, w) in wl.iter().skip(1) {
                    if w > best_w {
                        main = b;
                        best_w = w;
                    }
                }
                if let Some(e) = found
                    .iter_mut()
                    .find(|e| e.main == main && e.slot.as_str() == h.as_str())
                {
                    e.count += 1;
                    e.sum_want += r;
                    e.sum_got += g;
                } else {
                    found.push(Found {
                        main,
                        slot: h.clone(),
                        count: 1,
                        sum_want: *r,
                        sum_got: g,
                    });
                }
            }
        }
    }

    let mut out: Vec<FollowItem> = found
        .into_iter()
        .filter(|e| e.count >= MIN_VERTS)
        .map(|e| {
            (
                e.count,
                e.main,
                e.slot,
                e.sum_want / e.count as f64,
                e.sum_got / e.count as f64,
            )
        })
        .collect();
    // 按顶点数从多到少；Rust 的 sort_by 是稳定排序，与 Python sorted 的并列顺序一致。
    out.sort_by(|a, b| b.0.cmp(&a.0));
    out
}

/// 计算 `vpos` 的 Y 轴跨度（模型身高）。
///
/// 对应 Python `_vpos_height` 的普通序列分支；空序列返回 0。
pub fn vpos_height(vpos: &[[f64; 3]]) -> f64 {
    if vpos.is_empty() {
        return 0.0;
    }
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for p in vpos {
        let y = p[1];
        if y < lo {
            lo = y;
        }
        if y > hi {
            hi = y;
        }
    }
    hi - lo
}

/// 两个 f64 三维点的欧氏距离（对应 Python `math.dist`）。
fn dist_f64(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// 点的网格坐标：`int(x // cell)` 的等价写法（向下取整）。
fn cell_of(p: [f64; 3], cell: f64) -> (i64, i64, i64) {
    (
        (p[0] / cell).floor() as i64,
        (p[1] / cell).floor() as i64,
        (p[2] / cell).floor() as i64,
    )
}

/// 检查网格网格哈希里 `(x,y,z)` 相邻 ±2 格内是否有顶点（对应 Python 的 27 点检查）。
fn has_neighbor(occ: &HashSet<(i64, i64, i64)>, x: i64, y: i64, z: i64) -> bool {
    for dx in -2i64..=2 {
        for dy in -2i64..=2 {
            for dz in -2i64..=2 {
                if occ.contains(&(x + dx, y + dy, z + dz)) {
                    return true;
                }
            }
        }
    }
    false
}

/// 位置明显不对的 humanoid 骨（PMX 坐标、T-pose 后，角色左边是 +X）。
///
/// 对应 Python 的 `odd_bones(bs, bpos, vpos, far=0.1, seg=0.35, side=0.02, _height=None)`。
/// Rust 版把默认参数显式列出；`height` 为 `None` 时用 `vpos` 的 Y 跨度。
/// 返回顺序与 `bs.human_b` 的遍历顺序一致（`BTreeMap` 按骨位名排序）。
pub fn odd_bones(
    bs: &BoneState,
    bpos: &[[f64; 3]],
    vpos: &[[f64; 3]],
    far: f64,
    seg: f64,
    side: f64,
    height: Option<f64>,
) -> Vec<OddBone> {
    if vpos.is_empty() || bs.human_b.is_empty() {
        return Vec::new();
    }
    let h = height.unwrap_or_else(|| vpos_height(vpos));
    if h <= 1e-6 {
        return Vec::new();
    }
    let cell = h * far / 2.0;
    let mut out: Vec<Option<OddBone>> = Vec::new();
    let mut need_far: Vec<(usize, String, usize, i64, i64, i64)> = Vec::new();

    for (slot_, &i) in bs.human_b.iter() {
        let p = bpos[i];
        if (slot_.starts_with("left") && p[0] < -side * h)
            || (slot_.starts_with("right") && p[0] > side * h)
        {
            out.push(Some(OddBone {
                slot: slot_.clone(),
                bone: i,
                kind: OddKind::Side(p[0].abs() / h),
            }));
            continue;
        }
        if let Some(par) = vrm_anchor_by(slot_, |k| bs.human_b.contains_key(k)) {
            if let Some(&par_i) = bs.human_b.get(par) {
                let d = dist_f64(p, bpos[par_i]);
                if d > seg * h {
                    out.push(Some(OddBone {
                        slot: slot_.clone(),
                        bone: i,
                        kind: OddKind::Seg(par.to_string(), d / h),
                    }));
                    continue;
                }
            }
        }
        let pos_idx = out.len();
        need_far.push((
            pos_idx,
            slot_.clone(),
            i,
            (p[0] / cell).floor() as i64,
            (p[1] / cell).floor() as i64,
            (p[2] / cell).floor() as i64,
        ));
        out.push(None);
    }

    if !need_far.is_empty() {
        // 先用每 16 个顶点抽样建粗略占用表；绝大多数正常人形骨能立即命中。
        let occ: HashSet<(i64, i64, i64)> =
            vpos.iter().step_by(16).map(|&p| cell_of(p, cell)).collect();
        let mut miss: Vec<(usize, String, usize, i64, i64, i64)> = Vec::new();
        for item in need_far {
            if !has_neighbor(&occ, item.3, item.4, item.5) {
                miss.push(item);
            }
        }
        if !miss.is_empty() {
            // 只对未命中的极少数骨骼，在它们张成的合并包围盒内全量精确复核。
            let min_x = miss.iter().map(|m| m.3).min().unwrap_or(0);
            let max_x = miss.iter().map(|m| m.3).max().unwrap_or(0);
            let min_y = miss.iter().map(|m| m.4).min().unwrap_or(0);
            let max_y = miss.iter().map(|m| m.4).max().unwrap_or(0);
            let min_z = miss.iter().map(|m| m.5).min().unwrap_or(0);
            let max_z = miss.iter().map(|m| m.5).max().unwrap_or(0);
            let bx0 = (min_x - 2) as f64 * cell - 1e-6;
            let bx1 = (max_x + 3) as f64 * cell + 1e-6;
            let by0 = (min_y - 2) as f64 * cell - 1e-6;
            let by1 = (max_y + 3) as f64 * cell + 1e-6;
            let bz0 = (min_z - 2) as f64 * cell - 1e-6;
            let bz1 = (max_z + 3) as f64 * cell + 1e-6;
            let occ_box: HashSet<(i64, i64, i64)> = vpos
                .iter()
                .filter(|p| {
                    bx0 <= p[0]
                        && p[0] <= bx1
                        && by0 <= p[1]
                        && p[1] <= by1
                        && bz0 <= p[2]
                        && p[2] <= bz1
                })
                .map(|&p| cell_of(p, cell))
                .collect();
            for (pos_idx, slot_, i, x, y, z) in miss {
                if !has_neighbor(&occ_box, x, y, z) {
                    out[pos_idx] = Some(OddBone {
                        slot: slot_,
                        bone: i,
                        kind: OddKind::Far(far),
                    });
                }
            }
        }
    }
    out.into_iter().flatten().collect()
}

/// Python `round(float)` 的取整语义：四舍六入五取偶。
fn round_int(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// 跑两项检查，把问题写进日志（`warn`）；没有返回值（对应 Python `report` 的 `None`）。
///
/// 参数顺序与 Python 一致：`bones, bs, raw_weights, vweights, bpos, vpos, scale, log`。
/// `bpos` / `vpos` 是 `apply_tpose` 返回的按原骨索引 / 顶点顺序的位置，`scale` 是 PMX → 米的缩放。
pub fn report(
    bones: &[Bone],
    bs: &BoneState,
    raw_weights: &VertexWeights,
    vweights: &VertexWeights,
    bpos: &[[f64; 3]],
    vpos: &[[f64; 3]],
    scale: f64,
    log: &mut Logger,
) {
    for (c, b, h, want, got) in follow(bones, bs, raw_weights, vweights, DEFAULT_FOLLOW_TOL)
        .iter()
        .take(6)
    {
        let name = bones.get(*b).map(|bone| bone.name.as_str()).unwrap_or("");
        log.log(
            format!(
                "自检：{c} 个顶点主要挂在 {name} 上，MMD 里跟着 {h} 转 {}%，VRM 里只跟 {}%，动作时这部分会变形",
                round_int(*want * 100.0),
                round_int(*got * 100.0)
            ),
            Some("warn"),
        );
    }
    let height = vpos_height(vpos);
    let cm = height * scale * 100.0;
    let odds = odd_bones(
        bs,
        bpos,
        vpos,
        DEFAULT_FAR,
        DEFAULT_SEG,
        DEFAULT_SIDE,
        Some(height),
    );
    for odd in odds.iter().take(6) {
        let h = &odd.slot;
        let name = bones
            .get(odd.bone)
            .map(|bone| bone.name.as_str())
            .unwrap_or("");
        match &odd.kind {
            OddKind::Side(_) => log.log(
                format!(
                    "自检：humanoid 骨 {h}（{name}）在身体的另一侧，可能对应错了骨骼，动作时这部分会被拉开"
                ),
                Some("warn"),
            ),
            OddKind::Seg(par, v) => log.log(
                format!(
                    "自检：humanoid 骨 {h}（{name}）离 {par} 有 {} cm，可能对应错了骨骼，动作时这部分会被拉开",
                    round_int(*v * cm)
                ),
                Some("warn"),
            ),
            OddKind::Far(v) => log.log(
                format!(
                    "自检：humanoid 骨 {h}（{name}）离网格超过 {} cm，可能对应错了骨骼，动作时这部分会被拉开",
                    round_int(*v * cm)
                ),
                Some("warn"),
            ),
        }
    }
}
