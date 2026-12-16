//! 网格：顶点权重整理、按材质切成 glTF primitive、写 accessor、按表情分成几个网格。
//!
//! 1:1 移植自 `convert/vrmconv/mesh.py`（只走普通 `Vec<Vertex>` 路径；Python 的 compact
//! `VertexTable` 与 `Vec3View` 特化分支在 Rust 侧没有对应实现，这里不移植，但所有语义
//! 与 Python 的普通路径一致）。
//!
//! 与 Python 的对应关系：
//!
//! * Python 的 `prim` 是 dict，这里用强类型 [`Prim`]；`bounds` 用 [`Bounds`]；
//! * Python 的 `pr["tmap"]` 是 `{全局 morph target 序号: accessor 序号}`，这里的
//!   [`Prim::tmap`] 用 `BTreeMap<usize, usize>`，键是全局 morph target（即
//!   `target_names` 的下标），值是已写入 GLB 的 morph target POSITION accessor 序号；
//! * Python 的 `pr["acc"]` / `pr["indices"]` 在 [`write_accessors`] 之后才有值，这里用
//!   `Option` 表示；`acc` 是 [`PrimAccessors`]，可用 [`PrimAccessors::to_json`] 得到与
//!   Python 同名同顺序的 attribute 字典；
//! * Python 的表达式结果用 dict 表示，[`remap_binds`] 直接在 `serde_json::Value` 上改；
//!   期望的 JSON 形状见该函数文档；
//! * 坐标、法线、UV、权重都在 f64 里计算，最后转 f32 写进缓冲区；`bounds` 保留 f64
//!   精度（与 Python compact 路径把 `struct.pack` 前的 f64 极值传给 accessor 一致）。
//!   权重求和按 Python 3.12+ 的 Neumaier 补偿求和实现。

use std::cmp::{Ordering, Reverse};
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet};
use std::sync::LazyLock;

use regex::Regex;
use serde_json::{Map, Value};
use vrmify_formats::model::{Material, Model, Vertex};
use vrmify_formats::vrmio::{self, GlbBuilder};

use crate::logging::Logger;
use crate::skeleton::VertexWeights;

/// 面部材质名正则（对应 Python `_FACE_MAT_RE`）。
static FACE_MAT_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?i)(?:^|[^a-z])(?:face|brow|eyelash|eyelid)(?:[^a-z]|$)|顔|眉|まつげ|睫|脸|面部")
        .expect("内置面部材质正则应当合法")
});

/// 头发骨名正则（对应 Python `_HAIR_BONE_RE`）。
static HAIR_BONE_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)hair|髪|髮|发").expect("内置头发骨正则应当合法"));

/// 四肢部位英文名 → 中文说明（对应 Python `LIMB_PART`）。
///
/// 键是 humanoid 骨位去掉 `left` / `right` 前缀之后的英文部位名，值是日志里使用的中文。
pub static LIMB_PART: LazyLock<BTreeMap<&'static str, &'static str>> = LazyLock::new(|| {
    [
        ("Shoulder", "肩"),
        ("UpperArm", "上臂"),
        ("LowerArm", "前臂"),
        ("Hand", "手"),
        ("UpperLeg", "大腿"),
        ("LowerLeg", "小腿"),
        ("Foot", "脚"),
        ("Toes", "脚趾"),
    ]
    .into_iter()
    .collect()
});

/// 取四肢部位的中文名；不是已知四肢部位时原样返回。
pub fn limb_part(part: &str) -> &str {
    LIMB_PART.get(part).copied().unwrap_or(part)
}

/// Python 3.12+ 的 `sum(浮点序列)` 语义：Neumaier 补偿求和。
///
/// Python 3.12 起对浮点数求和会额外记录补偿项 `c`，最后返回 `s + c`。这里保持同样的
/// 累加与补充分支，避免与 Python 的归一化结果在最后一位上产生差异。
#[inline]
fn py_sum(values: &[f64]) -> f64 {
    let mut s = 0.0f64;
    let mut c = 0.0f64;
    for &x in values {
        let t = s + x;
        if s.abs() >= x.abs() {
            c += (s - t) + x;
        } else {
            c += (x - t) + s;
        }
        s = t;
    }
    s + c
}

/// 在保持插入顺序的小累加器里加一项（Python dict 的 `acc[k] = acc.get(k, 0.0) + w`）。
#[inline]
fn acc_add(acc: &mut Vec<(usize, f64)>, key: usize, delta: f64) {
    if let Some(entry) = acc.iter_mut().find(|entry| entry.0 == key) {
        entry.1 += delta;
    } else {
        acc.push((key, delta));
    }
}

#[inline]
fn valid_bone(bone: i32, nb: usize) -> bool {
    bone >= 0 && (bone as usize) < nb
}

#[inline]
fn alias_bone(bone: usize, alias: &BTreeMap<usize, usize>) -> usize {
    if alias.is_empty() {
        bone
    } else {
        alias.get(&bone).copied().unwrap_or(bone)
    }
}

/// 单个顶点的 `[(PMX 骨, 权重)]`（对应 Python `_weights_of`）。
///
/// 返回值已归一、已按付与别名合并、最多 4 项；排序保持 Python 的稳定降序语义。
fn weights_of(v: &Vertex, nb: usize, alias: &BTreeMap<usize, usize>) -> Vec<(usize, f64)> {
    let wt = v.wtype;
    let wb_raw = &v.wbones;
    let ww = &v.wweights;
    if wt == 0 {
        let mut b0 = 0usize;
        if !wb_raw.is_empty() && valid_bone(wb_raw[0], nb) {
            b0 = wb_raw[0] as usize;
        } else {
            for &x in wb_raw {
                if valid_bone(x, nb) {
                    b0 = x as usize;
                    break;
                }
            }
        }
        return vec![(alias_bone(b0, alias), 1.0)];
    }
    if wt == 1 || wt == 3 {
        // BDEF2 / SDEF（SDEF 退化成线性混合）。
        let (mut a, mut b) =
            if wb_raw.len() >= 2 && valid_bone(wb_raw[0], nb) && valid_bone(wb_raw[1], nb) {
                (wb_raw[0] as usize, wb_raw[1] as usize)
            } else {
                let bs: Vec<usize> = wb_raw
                    .iter()
                    .filter(|&&x| valid_bone(x, nb))
                    .map(|&x| x as usize)
                    .collect();
                if bs.is_empty() {
                    (0, 0)
                } else {
                    (bs[0], if bs.len() > 1 { bs[1] } else { bs[0] })
                }
            };
        a = alias_bone(a, alias);
        b = alias_bone(b, alias);
        let w0 = ww.first().map(|&x| x as f64).unwrap_or(1.0);
        let mut wa = if w0 > 0.0 { w0 } else { 0.0 };
        let mut wb = 1.0 - w0;
        if wb <= 0.0 {
            wb = 0.0;
        }
        if a == b {
            return vec![(a, 1.0)];
        }
        if wb > wa {
            std::mem::swap(&mut a, &mut b);
            std::mem::swap(&mut wa, &mut wb);
        }
        let tot = wa + wb;
        if tot <= 1e-9 {
            return vec![(a, 1.0)];
        }
        return vec![(a, wa / tot), (b, wb / tot)];
    }
    // BDEF4 / QDEF（未知 wtype 也落入这一支，与 Python 的普通路径一致）。
    let four_valid =
        wb_raw.len() >= 4 && ww.len() >= 4 && (0..4).all(|k| valid_bone(wb_raw[k], nb));
    if four_valid {
        let mut b = [
            wb_raw[0] as usize,
            wb_raw[1] as usize,
            wb_raw[2] as usize,
            wb_raw[3] as usize,
        ];
        let mut w = [ww[0] as f64, ww[1] as f64, ww[2] as f64, ww[3] as f64];
        if py_sum(&w) <= 1e-9 {
            if !alias.is_empty() {
                b[0] = alias_bone(b[0], alias);
            }
            return vec![(b[0], 1.0)];
        }
        if !alias.is_empty() {
            for k in 0..4 {
                b[k] = alias_bone(b[k], alias);
            }
        }
        for x in &mut w {
            if *x <= 0.0 {
                *x = 0.0;
            }
        }
        let distinct = b[0] != b[1]
            && b[0] != b[2]
            && b[0] != b[3]
            && b[1] != b[2]
            && b[1] != b[3]
            && b[2] != b[3];
        if distinct {
            // 稳定的 4 元素降序插入排序。
            if w[1] > w[0] {
                w.swap(0, 1);
                b.swap(0, 1);
            }
            if w[2] > w[1] {
                w.swap(1, 2);
                b.swap(1, 2);
                if w[1] > w[0] {
                    w.swap(0, 1);
                    b.swap(0, 1);
                }
            }
            if w[3] > w[2] {
                w.swap(2, 3);
                b.swap(2, 3);
                if w[2] > w[1] {
                    w.swap(1, 2);
                    b.swap(1, 2);
                    if w[1] > w[0] {
                        w.swap(0, 1);
                        b.swap(0, 1);
                    }
                }
            }
            let tot = py_sum(&w);
            if tot <= 1e-9 {
                return vec![(b[0], 1.0)];
            }
            return vec![
                (b[0], w[0] / tot),
                (b[1], w[1] / tot),
                (b[2], w[2] / tot),
                (b[3], w[3] / tot),
            ];
        }
        let mut acc: Vec<(usize, f64)> = vec![(b[0], w[0])];
        acc_add(&mut acc, b[1], w[1]);
        acc_add(&mut acc, b[2], w[2]);
        acc_add(&mut acc, b[3], w[3]);
        match acc.len() {
            1 => return vec![(b[0], 1.0)],
            2 => {
                let (mut ka, mut va) = acc[0];
                let (mut kb, mut vb) = acc[1];
                if vb > va {
                    std::mem::swap(&mut ka, &mut kb);
                    std::mem::swap(&mut va, &mut vb);
                }
                let tot = va + vb;
                return if tot <= 1e-9 {
                    vec![(ka, 1.0)]
                } else {
                    vec![(ka, va / tot), (kb, vb / tot)]
                };
            }
            _ => {
                let (mut ka, mut va) = acc[0];
                let (mut kb, mut vb) = acc[1];
                let (mut kc, mut vc) = acc[2];
                if vb > va {
                    std::mem::swap(&mut ka, &mut kb);
                    std::mem::swap(&mut va, &mut vb);
                }
                if vc > vb {
                    std::mem::swap(&mut kb, &mut kc);
                    std::mem::swap(&mut vb, &mut vc);
                    if vb > va {
                        std::mem::swap(&mut ka, &mut kb);
                        std::mem::swap(&mut va, &mut vb);
                    }
                }
                let tot = py_sum(&[va, vb, vc]);
                return if tot <= 1e-9 {
                    vec![(ka, 1.0)]
                } else {
                    vec![(ka, va / tot), (kb, vb / tot), (kc, vc / tot)]
                };
            }
        }
    }
    // 骨数不足或存在无效骨：按 Python 的通用分支补齐、累加、排序并截断到 4 项。
    let mut bs: Vec<usize> = wb_raw
        .iter()
        .filter(|&&x| valid_bone(x, nb))
        .map(|&x| x as usize)
        .collect();
    if bs.is_empty() {
        bs.push(0);
    }
    let mut wl: Vec<(usize, f64)> = Vec::with_capacity(4);
    for k in 0..4 {
        let bone = if k < bs.len() { bs[k] } else { bs[0] };
        let w = ww.get(k).map(|&x| x as f64).unwrap_or(0.0);
        wl.push((bone, w));
    }
    let raw_sum = wl[0].1 + wl[1].1 + wl[2].1 + wl[3].1;
    if raw_sum <= 1e-9 {
        wl = vec![(bs[0], 1.0)];
    }
    let mut acc: Vec<(usize, f64)> = Vec::new();
    for &(bone, w) in &wl {
        let key = alias_bone(bone, alias);
        acc_add(&mut acc, key, if w > 0.0 { w } else { 0.0 });
    }
    let b0 = bs[0];
    acc.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
    acc.truncate(4);
    let weights: Vec<f64> = acc.iter().map(|entry| entry.1).collect();
    let tot = py_sum(&weights);
    if tot <= 1e-9 {
        return vec![(acc.first().map(|entry| entry.0).unwrap_or(b0), 1.0)];
    }
    acc.into_iter().map(|(bone, w)| (bone, w / tot)).collect()
}

/// 逐顶点 `[(PMX 骨, 权重)]`：已归一、已按付与别名合并、最多 4 个。
///
/// `alias` 是 `付与骨 -> 付与親`（通常是 [`crate::skeleton::BoneState::alias`]）。
/// `base` 是同一批顶点不带别名（空 alias）的结果：给定时只重算挂在别名骨上的顶点——
/// 网格要带别名的权重、骨骼表情烘焙要不带别名的权重，两份不必各从头算一遍。
///
/// 与 Python 一样：`nb == 0` 时所有顶点都返回 `[(0, 1.0)]`；只有 `0` 不在 alias 里时
/// 才能复用 `base`（因为无效骨会落到骨 0 上，别名表里若有 0 就必须整体重算）。
pub fn vertex_weights(
    verts: &[Vertex],
    nb: usize,
    alias: &BTreeMap<usize, usize>,
    base: Option<&VertexWeights>,
) -> VertexWeights {
    if nb == 0 {
        return vec![vec![(0, 1.0)]; verts.len()];
    }
    if let Some(base) = base {
        if !alias.contains_key(&0) {
            if alias.is_empty() {
                return base.clone();
            }
            let mut out = base.clone();
            for (i, v) in verts.iter().enumerate() {
                let hit = v
                    .wbones
                    .iter()
                    .any(|&b| b >= 0 && alias.contains_key(&(b as usize)));
                if hit {
                    out[i] = weights_of(v, nb, alias);
                }
            }
            return out;
        }
    }
    verts.iter().map(|v| weights_of(v, nb, alias)).collect()
}

/// 修复脸部材质上误绑到远端低位头发骨的顶点权重（归回 head）。
///
/// 仅处理同时满足以下条件的顶点（对应 Python `repair_face_weights`）：
///
/// * 只属于脸 / 眉 / 睫毛材质（不与头发或身体材质共享顶点）；
/// * 静止 Y 坐标不低于颈骨；
/// * 绑在映射到 head 的头发后代骨上，且该头发骨枢轴明显低于颈骨。
///
/// 保留眼 / 睫毛骨、正常发片和局部面部控制骨。`weights` 只读，没有改动时返回其副本；
/// 有改动时写一条日志（标签为 `None`）。Rust 侧只有普通顶点列表路径（没有 compact 表）。
pub fn repair_face_weights(
    model: &Model,
    bs: &crate::skeleton::BoneState,
    weights: &[Vec<(usize, f64)>],
    log: &mut Logger,
) -> VertexWeights {
    let bones = &model.bones;
    let Some(&head) = bs.human_b.get("head") else {
        return weights.to_vec();
    };
    let Some(&neck) = bs.human_b.get("neck") else {
        return weights.to_vec();
    };
    let neck_y = bones[neck].pos[1] as f64;
    let head_pos = bones[head].pos;
    let neck_pos = bones[neck].pos;
    let dx = head_pos[0] as f64 - neck_pos[0] as f64;
    let dy = head_pos[1] as f64 - neck_pos[1] as f64;
    let dz = head_pos[2] as f64 - neck_pos[2] as f64;
    let margin = ((dx * dx + dy * dy + dz * dz).sqrt() * 0.5).max(1e-6);
    let human_vals: HashSet<usize> = bs.human_b.values().copied().collect();
    let mut bad: HashSet<usize> = HashSet::new();
    let nb = bones.len();
    for (i, bone) in bones.iter().enumerate() {
        if human_vals.contains(&i)
            || bs.alias.contains_key(&i)
            || bone.pos[1] as f64 >= neck_y - margin
        {
            continue;
        }
        if !HAIR_BONE_RE.is_match(&bone.name) {
            continue;
        }
        let mut anc = i as i32;
        let mut seen: HashSet<usize> = HashSet::new();
        while anc >= 0 && (anc as usize) < nb && !seen.contains(&(anc as usize)) {
            if anc as usize == head {
                bad.insert(i);
                break;
            }
            seen.insert(anc as usize);
            anc = bs.parents[anc as usize];
        }
    }
    if bad.is_empty() {
        return weights.to_vec();
    }
    let faces = &model.faces;
    let mut facial: HashSet<u32> = HashSet::new();
    let mut other: HashSet<u32> = HashSet::new();
    let mut offset = 0usize;
    for mat in &model.materials {
        let cnt = mat.faces.max(0) as usize;
        let start = offset.min(faces.len());
        let end = offset.saturating_add(cnt).min(faces.len());
        offset += cnt;
        let name = format!("{} {}", mat.name, mat.name_en);
        let dest = if FACE_MAT_RE.is_match(&name) {
            &mut facial
        } else {
            &mut other
        };
        dest.extend(faces[start..end].iter().copied());
    }
    let mut candidates: Vec<u32> = facial.difference(&other).copied().collect();
    if candidates.is_empty() {
        return weights.to_vec();
    }
    candidates.sort_unstable();
    let verts = &model.vertices;
    let nvert = verts.len();
    let mut out: Option<VertexWeights> = None;
    let mut changed = 0usize;
    for vi in candidates {
        let i = vi as usize;
        if i >= nvert {
            continue;
        }
        let vy = verts[i].pos[1] as f64;
        if vy < neck_y {
            continue;
        }
        let wl = &weights[i];
        if !wl.iter().any(|&(b, w)| bad.contains(&b) && w > 0.0) {
            continue;
        }
        let out_ref = out.get_or_insert_with(|| weights.to_vec());
        let mut merged: Vec<(usize, f64)> = Vec::new();
        for &(b, w) in wl {
            let dst = if bad.contains(&b) { head } else { b };
            acc_add(&mut merged, dst, w);
        }
        merged.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
        out_ref[i] = merged;
        changed += 1;
    }
    if changed > 0 {
        log.log(
            format!("面部权重修复：{changed} 个顶点从远离面部的头发骨改为跟随头部"),
            None,
        );
    }
    match out {
        Some(out) => out,
        None => weights.to_vec(),
    }
}

/// 左右对称位置的顶点被绑在四肢不同部位上的统计（对应 Python `mirror_mismatches` 的元组）。
///
/// 字段顺序与 Python 元组 `(顶点对数, 右侧骨, 右侧部位, 左侧骨, 左侧部位)` 一致；
/// 派生排序也按这个顺序做字典序比较。
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct MirrorMismatch {
    /// 满足条件的对称顶点对数。
    pub pairs: usize,
    /// 右侧主要骨（PMX 索引）。
    pub right_bone: usize,
    /// 右侧 humanoid 骨位去掉 `left` / `right` 前缀后的部位名。
    pub right_part: String,
    /// 左侧主要骨（PMX 索引）。
    pub left_bone: usize,
    /// 左侧 humanoid 骨位去掉 `left` / `right` 前缀后的部位名。
    pub left_part: String,
}

/// 取主要权重骨（权重最大、并列时取靠前；与 Python 的选择规则一致）。
fn main_weight(wl: &[(usize, f64)]) -> Option<(usize, f64)> {
    let n = wl.len();
    if n == 0 {
        return None;
    }
    if n == 1 {
        return Some(wl[0]);
    }
    if n == 2 {
        return Some(if wl[0].1 >= wl[1].1 { wl[0] } else { wl[1] });
    }
    let (mut br, mut wr) = wl[0];
    for &(tb, tw) in &wl[1..] {
        if tw > wr {
            br = tb;
            wr = tw;
        }
    }
    Some((br, wr))
}

/// 把 Python `round(x, 3)` 的结果转成整数毫单位，便于放进可哈希元组当键。
///
/// Python 的 `round(x, 3)` 按十进制正确舍入（平局取偶）；Rust 的 `{:.3}` 格式化也
/// 采用正确舍入，因此先格式化再解析回数值、乘 1000 取整，可保持同等的键等价关系。
#[inline]
fn round3_key(x: f64) -> i64 {
    let text = format!("{x:.3}");
    let rounded: f64 = text.parse().expect("格式化后的十进制数应当可解析");
    (rounded * 1000.0).round() as i64
}

/// 左右对称位置的顶点绑在四肢的不同部位上 → 返回失配统计（按数量等降序）。
///
/// 多半是模型镜像权重时弄错了：MMD 里同样会变形，转换器不改模型，只在日志里提示。
/// PMX 坐标里角色的左边是 +X。只统计：
///
/// * 两边都主要（≥ 0.5）挂在四肢的 humanoid 骨上；
/// * 各自几乎不挂对面部位（< 0.2）的顶点对。
///
/// `min_count` 对应 Python 的默认参数 20；调用方要完整列表时传 1。
/// 返回结果按 `(pairs, right_bone, right_part, left_bone, left_part)` 降序排列，
/// 与 Python `sorted(..., reverse=True)` 的元组比较结果一致。
pub fn mirror_mismatches(
    verts: &[Vertex],
    raw_weights: &[Vec<(usize, f64)>],
    vweights: &[Vec<(usize, f64)>],
    human: &BTreeMap<String, usize>,
    min_count: usize,
) -> Vec<MirrorMismatch> {
    let mut part: HashMap<usize, &str> = HashMap::new();
    for (slot, &bone) in human {
        for side in ["left", "right"] {
            if slot.starts_with(side) {
                part.insert(bone, &slot[side.len()..]);
            }
        }
    }
    if part.is_empty() {
        return Vec::new();
    }
    let mut right_cands: Vec<(usize, &str, (i64, i64, i64))> = Vec::new();
    let mut need_keys: HashSet<(i64, i64, i64)> = HashSet::new();
    let mut xmin = 1e30f64;
    let mut ymin = 1e30f64;
    let mut zmin = 1e30f64;
    let mut xmax = -1e30f64;
    let mut ymax = -1e30f64;
    let mut zmax = -1e30f64;
    for (i, v) in verts.iter().enumerate() {
        let x = v.pos[0] as f64;
        if x >= -1e-4 {
            continue;
        }
        let y = v.pos[1] as f64;
        let z = v.pos[2] as f64;
        let Some((br, wr)) = main_weight(&vweights[i]) else {
            continue;
        };
        if wr < 0.5 {
            continue;
        }
        let Some(&pr) = part.get(&br) else {
            continue;
        };
        let mx = -x;
        if mx < xmin {
            xmin = mx;
        }
        if mx > xmax {
            xmax = mx;
        }
        if y < ymin {
            ymin = y;
        }
        if y > ymax {
            ymax = y;
        }
        if z < zmin {
            zmin = z;
        }
        if z > zmax {
            zmax = z;
        }
        let key = (round3_key(mx), round3_key(y), round3_key(z));
        right_cands.push((i, pr, key));
        need_keys.insert(key);
    }
    if right_cands.is_empty() {
        return Vec::new();
    }
    xmin -= 0.002;
    xmax += 0.002;
    ymin -= 0.002;
    ymax += 0.002;
    zmin -= 0.002;
    zmax += 0.002;
    let mut left: HashMap<(i64, i64, i64), usize> = HashMap::new();
    for (j, v) in verts.iter().enumerate() {
        let x = v.pos[0] as f64;
        if x <= 1e-4 || x < xmin || x > xmax {
            continue;
        }
        let y = v.pos[1] as f64;
        if y < ymin || y > ymax {
            continue;
        }
        let z = v.pos[2] as f64;
        if z < zmin || z > zmax {
            continue;
        }
        let key = (round3_key(x), round3_key(y), round3_key(z));
        if need_keys.contains(&key) {
            left.insert(key, j);
        }
    }
    let mut groups: HashMap<(usize, String, usize, String), usize> = HashMap::new();
    for &(i, pr, key) in &right_cands {
        let Some(&j) = left.get(&key) else {
            continue;
        };
        let Some((bl, wl)) = main_weight(&vweights[j]) else {
            continue;
        };
        if wl < 0.5 {
            continue;
        }
        let Some(&pl) = part.get(&bl) else {
            continue;
        };
        if pr == pl {
            continue;
        }
        let mut s_i = 0.0f64;
        for &(b, w) in &vweights[i] {
            if part.get(&b).copied() == Some(pl) {
                s_i += w;
            }
        }
        if s_i >= 0.2 {
            continue;
        }
        let mut s_j = 0.0f64;
        for &(b, w) in &vweights[j] {
            if part.get(&b).copied() == Some(pr) {
                s_j += w;
            }
        }
        if s_j >= 0.2 {
            continue;
        }
        let Some((rb, _)) = main_weight(&raw_weights[i]) else {
            continue;
        };
        let Some((lb, _)) = main_weight(&raw_weights[j]) else {
            continue;
        };
        let key = (rb, pr.to_string(), lb, pl.to_string());
        *groups.entry(key).or_insert(0) += 1;
    }
    let mut out: Vec<MirrorMismatch> = groups
        .into_iter()
        .filter(|(_, count)| *count >= min_count)
        .map(|((rb, pr, lb, pl), count)| MirrorMismatch {
            pairs: count,
            right_bone: rb,
            right_part: pr,
            left_bone: lb,
            left_part: pl,
        })
        .collect();
    out.sort_by(|a, b| b.cmp(a));
    out
}

/// 一个 primitive 的顶点属性极值（f64，对应 Python compact 路径的 `bounds` 字典）。
///
/// 坐标、法线、UV、权重分别保存 `([分量下界...], [分量上界...])`。极值取的是转成
/// f32 写入缓冲区之前的 f64 值，与 Python 把预计算 bounds 传给 accessor 时一致。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds {
    /// 位置下界 / 上界。
    pub pos: ([f64; 3], [f64; 3]),
    /// 法线下界 / 上界。
    pub nrm: ([f64; 3], [f64; 3]),
    /// UV 下界 / 上界。
    pub uv: ([f64; 2], [f64; 2]),
    /// 四分量权重下界 / 上界。
    pub wt: ([f64; 4], [f64; 4]),
}

impl Default for Bounds {
    fn default() -> Self {
        Bounds {
            pos: ([0.0; 3], [0.0; 3]),
            nrm: ([0.0; 3], [0.0; 3]),
            uv: ([0.0; 2], [0.0; 2]),
            wt: ([0.0; 4], [0.0; 4]),
        }
    }
}

impl Bounds {
    /// 构造空极值（下界 +∞、上界 -∞），与 Python 初始化包围盒的写法一致。
    pub fn empty() -> Self {
        Bounds {
            pos: ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]),
            nrm: ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]),
            uv: ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]),
            wt: ([f64::INFINITY; 4], [f64::NEG_INFINITY; 4]),
        }
    }
}

/// `write_accessors` 写出的顶点属性 accessor 序号（键名与 glTF / Python dict 一致）。
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PrimAccessors {
    /// `POSITION` accessor 序号。
    pub position: usize,
    /// `NORMAL` accessor 序号。
    pub normal: usize,
    /// `TEXCOORD_0` accessor 序号。
    pub texcoord_0: usize,
    /// `JOINTS_0` accessor 序号。
    pub joints_0: usize,
    /// `WEIGHTS_0` accessor 序号。
    pub weights_0: usize,
}

impl PrimAccessors {
    /// 转成 Python `pr["acc"]` 形状的 JSON 对象（字段顺序相同）。
    pub fn to_json(&self) -> Value {
        let mut map = Map::new();
        map.insert("POSITION".into(), Value::from(self.position as u64));
        map.insert("NORMAL".into(), Value::from(self.normal as u64));
        map.insert("TEXCOORD_0".into(), Value::from(self.texcoord_0 as u64));
        map.insert("JOINTS_0".into(), Value::from(self.joints_0 as u64));
        map.insert("WEIGHTS_0".into(), Value::from(self.weights_0 as u64));
        Value::Object(map)
    }
}

/// 一个按材质切出来的 glTF primitive（对应 Python `build_primitives` 返回的 dict）。
///
/// 数组类字段都是展平的：`pos` 每顶点 3 个 f32、`uv` 每顶点 2 个 f32、`jn` 每顶点
/// 4 个 u16、`wt` 每顶点 4 个 f32。`idxs` 是 primitive 局部顶点索引（u32）。
#[derive(Clone, Debug, Default)]
pub struct Prim {
    /// PMX 顶点序号 → 本 primitive 的局部顶点序号（对应 Python `local`）。
    pub local: BTreeMap<usize, usize>,
    /// 局部顶点序号 → PMX 顶点序号（按加入顺序排列，索引即局部顶点序号）。
    pub local_vertices: Vec<usize>,
    /// 本 primitive 的顶点数。
    pub vcount: usize,
    /// 三角形索引（展平，3 的倍数；已按 `reverse_winding` 决定是否反转）。
    pub idxs: Vec<u32>,
    /// 位置（每顶点 3 个 f32）。
    pub pos: Vec<f32>,
    /// 法线（每顶点 3 个 f32，已归一）。
    pub nrm: Vec<f32>,
    /// UV（每顶点 2 个 f32）。
    pub uv: Vec<f32>,
    /// `JOINTS_0`（每顶点 4 个 u16。传了 `joint_slot` 时已是 skin.joints 位置，
    /// 否则暂存 PMX 骨序号，待 [`remap_joints`] 或 write 前转换）。
    pub jn: Vec<u16>,
    /// `WEIGHTS_0`（每顶点 4 个 f32）。
    pub wt: Vec<f32>,
    /// 顶点属性极值；`release=True` 写完 accessor 后会被重置为默认值。
    pub bounds: Bounds,
    /// glTF 材质号（由 `make_material` 返回）。
    pub mat: i32,
    /// PMX 材质名（glTF 网格命名用）。
    pub mat_name: String,
    /// 全局 morph target 序号 → 该 target 在本 primitive 上的 POSITION accessor 序号。
    ///
    /// 键是 `build_expressions` 里 `target_names` 的下标（全局 target 序号），值是
    /// accessor 序号；只有动得到本 primitive 的 target 才会出现在表里，其余 target 在
    /// [`build_meshes`] 分组后按需补零（[`zero_target`]）。
    pub tmap: BTreeMap<usize, usize>,
    /// `write_accessors` 写出的顶点属性 accessor 序号；写之前为 `None`。
    pub acc: Option<PrimAccessors>,
    /// `write_accessors` 写出的索引 accessor 序号；写之前为 `None`。
    pub indices: Option<usize>,
    /// 本 primitive 的全零 morph target accessor（所有缺失 target 共用一个）；见 [`zero_target`]。
    pub zero: Option<usize>,
}

/// 把内部使用的小 s 入队到 `u16`；Python 在 `struct.pack("<H")` 时才会因越界报错。
#[inline]
fn joint_u16(value: usize) -> u16 {
    value.try_into().expect("JOINTS_0 的关节下标超过 u16 上限")
}

/// 取顶点权重中某个骨的 joint 槽位：`joint_slot` 为 `None` 时用 PMX 骨序号本身，
/// 否则查表，查不到用 `default`（对应 Python 的 `slot.get(b, default)` 与 `b` 两条路径）。
#[inline]
fn joint_slot_or_bone(
    bone: usize,
    default: u16,
    joint_slot: Option<&HashMap<usize, usize>>,
) -> u16 {
    match joint_slot {
        Some(slot) => slot
            .get(&bone)
            .map(|&value| joint_u16(value))
            .unwrap_or(default),
        None => joint_u16(bone),
    }
}

/// 坐标 / 方向变换闭包；若探测出是纯对角线性变换则内联乘法（与 Python 的 `diag_xf` /
/// `diag_dir` 优化等价）。
struct Xf<'a, F, D> {
    xf: &'a F,
    xf_dir: &'a D,
    diag_xf: bool,
    diag_dir: bool,
    s: [f64; 3],
    d: [f64; 3],
}

impl<'a, F, D> Xf<'a, F, D>
where
    F: Fn([f64; 3]) -> [f64; 3],
    D: Fn([f64; 3]) -> [f64; 3],
{
    fn new(xf: &'a F, xf_dir: &'a D) -> Self {
        let e0 = xf([0.0, 0.0, 0.0]);
        let ex = xf([1.0, 0.0, 0.0]);
        let ey = xf([0.0, 1.0, 0.0]);
        let ez = xf([0.0, 0.0, 1.0]);
        let diag_xf = e0 == [0.0, 0.0, 0.0]
            && ex[1] == 0.0
            && ex[2] == 0.0
            && ey[0] == 0.0
            && ey[2] == 0.0
            && ez[0] == 0.0
            && ez[1] == 0.0;
        let d0 = xf_dir([0.0, 0.0, 0.0]);
        let dxv = xf_dir([1.0, 0.0, 0.0]);
        let dyv = xf_dir([0.0, 1.0, 0.0]);
        let dzv = xf_dir([0.0, 0.0, 1.0]);
        let diag_dir = d0 == [0.0, 0.0, 0.0]
            && dxv[1] == 0.0
            && dxv[2] == 0.0
            && dyv[0] == 0.0
            && dyv[2] == 0.0
            && dzv[0] == 0.0
            && dzv[1] == 0.0;
        Xf {
            xf,
            xf_dir,
            diag_xf,
            diag_dir,
            s: [ex[0], ey[1], ez[2]],
            d: [dxv[0], dyv[1], dzv[2]],
        }
    }

    #[inline]
    fn pos(&self, p: [f64; 3]) -> [f64; 3] {
        if self.diag_xf {
            [p[0] * self.s[0], p[1] * self.s[1], p[2] * self.s[2]]
        } else {
            (self.xf)(p)
        }
    }

    #[inline]
    fn dir(&self, p: [f64; 3]) -> [f64; 3] {
        if self.diag_dir {
            [p[0] * self.d[0], p[1] * self.d[1], p[2] * self.d[2]]
        } else {
            (self.xf_dir)(p)
        }
    }
}

#[inline]
fn bound_lo(lo: &mut f64, x: f64) {
    if x < *lo {
        *lo = x;
    }
}

#[inline]
fn bound_hi(hi: &mut f64, x: f64) {
    if x > *hi {
        *hi = x;
    }
}

/// 构建一个 primitive 期间的中间数组与本地顶点映射。
struct PrimBuild {
    positions: Vec<f32>,
    normals: Vec<f32>,
    uvs: Vec<f32>,
    joints: Vec<u16>,
    weights: Vec<f32>,
    local: HashMap<usize, usize>,
    local_vertices: Vec<usize>,
    idxs: Vec<u32>,
    bounds: Bounds,
}

impl PrimBuild {
    fn new() -> Self {
        PrimBuild {
            positions: Vec::new(),
            normals: Vec::new(),
            uvs: Vec::new(),
            joints: Vec::new(),
            weights: Vec::new(),
            local: HashMap::new(),
            local_vertices: Vec::new(),
            idxs: Vec::new(),
            bounds: Bounds::empty(),
        }
    }

    fn add_vertex<F, D>(
        &mut self,
        vi: usize,
        verts: &[Vertex],
        vpos: &[[f64; 3]],
        vnrm: &[[f64; 3]],
        vweights: &VertexWeights,
        xform: &Xf<'_, F, D>,
        joint_slot: Option<&HashMap<usize, usize>>,
    ) -> usize
    where
        F: Fn([f64; 3]) -> [f64; 3],
        D: Fn([f64; 3]) -> [f64; 3],
    {
        let j = self.local.len();
        self.local.insert(vi, j);
        self.local_vertices.push(vi);

        let p = xform.pos(vpos[vi]);
        self.positions
            .extend([p[0] as f32, p[1] as f32, p[2] as f32]);
        bound_lo(&mut self.bounds.pos.0[0], p[0]);
        bound_hi(&mut self.bounds.pos.1[0], p[0]);
        bound_lo(&mut self.bounds.pos.0[1], p[1]);
        bound_hi(&mut self.bounds.pos.1[1], p[1]);
        bound_lo(&mut self.bounds.pos.0[2], p[2]);
        bound_hi(&mut self.bounds.pos.1[2], p[2]);

        let n0 = xform.dir(vnrm[vi]);
        let ln0 = (n0[0] * n0[0] + n0[1] * n0[1] + n0[2] * n0[2]).sqrt();
        let ln = if ln0 != 0.0 { ln0 } else { 1.0 };
        let nx = n0[0] / ln;
        let ny = n0[1] / ln;
        let nz = n0[2] / ln;
        self.normals.extend([nx as f32, ny as f32, nz as f32]);
        bound_lo(&mut self.bounds.nrm.0[0], nx);
        bound_hi(&mut self.bounds.nrm.1[0], nx);
        bound_lo(&mut self.bounds.nrm.0[1], ny);
        bound_hi(&mut self.bounds.nrm.1[1], ny);
        bound_lo(&mut self.bounds.nrm.0[2], nz);
        bound_hi(&mut self.bounds.nrm.1[2], nz);

        let u0 = verts[vi].uv[0] as f64;
        let v0 = verts[vi].uv[1] as f64;
        self.uvs.extend([u0 as f32, v0 as f32]);
        bound_lo(&mut self.bounds.uv.0[0], u0);
        bound_hi(&mut self.bounds.uv.1[0], u0);
        bound_lo(&mut self.bounds.uv.0[1], v0);
        bound_hi(&mut self.bounds.uv.1[1], v0);

        let wl = &vweights[vi];
        if wl.is_empty() {
            panic!("顶点 {vi} 没有权重");
        }
        let (b0, w0) = wl[0];
        let nwl = wl.len();
        let s0 = joint_slot_or_bone(b0, 0, joint_slot);
        let (j4, w4): ([u16; 4], [f64; 4]) = match nwl {
            1 => ([s0, s0, s0, s0], [w0, 0.0, 0.0, 0.0]),
            2 => {
                let (b1, w1) = wl[1];
                (
                    [s0, joint_slot_or_bone(b1, s0, joint_slot), s0, s0],
                    [w0, w1, 0.0, 0.0],
                )
            }
            3 => {
                let (b1, w1) = wl[1];
                let (b2, w2) = wl[2];
                (
                    [
                        s0,
                        joint_slot_or_bone(b1, s0, joint_slot),
                        joint_slot_or_bone(b2, s0, joint_slot),
                        s0,
                    ],
                    [w0, w1, w2, 0.0],
                )
            }
            _ => {
                let (b1, w1) = wl[1];
                let (b2, w2) = wl[2];
                let (b3, w3) = wl[3];
                (
                    [
                        s0,
                        joint_slot_or_bone(b1, s0, joint_slot),
                        joint_slot_or_bone(b2, s0, joint_slot),
                        joint_slot_or_bone(b3, s0, joint_slot),
                    ],
                    [w0, w1, w2, w3],
                )
            }
        };
        self.joints.extend_from_slice(&j4);
        self.weights.extend(w4.iter().map(|&x| x as f32));
        for k in 0..4 {
            bound_lo(&mut self.bounds.wt.0[k], w4[k]);
            bound_hi(&mut self.bounds.wt.1[k], w4[k]);
        }
        j
    }
}

/// 按 PMX 材质切网格（对应 Python `build_primitives`）。
///
/// `make_material(PMX 材质号, 材质)` 返回 glTF 材质号，只给最终会产出 primitive 的
/// 材质调用。`skip_mats` 是跳过导出的 PMX 材质序号集合（如初始 alpha=0 且无表情控制
/// 的死隐藏材质），被跳过的材质不会调用 `make_material`。`joint_slot` 是可选
/// `{PMX 骨序号: skin.joints 位置}`：给定后直接写入重映射后的 JOINTS_0，省去后续
/// [`remap_joints`] 遍历；未给时 JOINTS_0 暂存 PMX 骨序号。
///
/// `vpos` / `vnrm` 按顶点序号给出 [`crate::skeleton::Vec3View`] 或普通向量；调用方
/// 可传 `view.as_slice()`。`xf` / `xf_dir` 分别变换位置与方向（法线在变换后重新归一）。
///
/// 返回 `(prims, mat_gidx)`：`mat_gidx` 是 `PMX 材质号 -> glTF 材质号`（0 面或跳过的
/// 材质不在里面）。每个 primitive 的 `tmap` 初始为空，由后续 expressions 阶段填入
/// `全局 morph target 序号 -> POSITION accessor 序号`。
pub fn build_primitives<F, D, M>(
    model: &Model,
    xf: F,
    xf_dir: D,
    vpos: &[[f64; 3]],
    vnrm: &[[f64; 3]],
    vweights: &VertexWeights,
    reverse_winding: bool,
    mut make_material: M,
    skip_mats: Option<&HashSet<usize>>,
    joint_slot: Option<&HashMap<usize, usize>>,
) -> (Vec<Prim>, BTreeMap<usize, i32>)
where
    F: Fn([f64; 3]) -> [f64; 3],
    D: Fn([f64; 3]) -> [f64; 3],
    M: FnMut(usize, &Material) -> i32,
{
    let verts = &model.vertices;
    let faces = &model.faces;
    let xform = Xf::new(&xf, &xf_dir);
    let mut prims: Vec<Prim> = Vec::new();
    let mut mat_gidx: BTreeMap<usize, i32> = BTreeMap::new();
    let mut cursor = 0usize;
    for (mi, mat) in model.materials.iter().enumerate() {
        let cnt = mat.faces.max(0) as usize;
        if let Some(skip) = skip_mats {
            if skip.contains(&mi) {
                cursor += cnt;
                continue;
            }
        }
        let tri_count = cnt / 3;
        let end3 = cursor + tri_count * 3;
        let start = cursor;
        cursor += cnt;
        if tri_count <= 0 {
            continue;
        }
        let mut pb = PrimBuild::new();
        if reverse_winding {
            for t in (start..end3).step_by(3) {
                let a = faces[t] as usize;
                let b = faces[t + 1] as usize;
                let c = faces[t + 2] as usize;
                let ia = match pb.local.get(&a).copied() {
                    Some(i) => i,
                    None => pb.add_vertex(a, verts, vpos, vnrm, vweights, &xform, joint_slot),
                };
                let ib = match pb.local.get(&b).copied() {
                    Some(i) => i,
                    None => pb.add_vertex(b, verts, vpos, vnrm, vweights, &xform, joint_slot),
                };
                let ic = match pb.local.get(&c).copied() {
                    Some(i) => i,
                    None => pb.add_vertex(c, verts, vpos, vnrm, vweights, &xform, joint_slot),
                };
                pb.idxs.extend([ic as u32, ib as u32, ia as u32]);
            }
        } else {
            for t in (start..end3).step_by(3) {
                let a = faces[t] as usize;
                let b = faces[t + 1] as usize;
                let c = faces[t + 2] as usize;
                let ia = match pb.local.get(&a).copied() {
                    Some(i) => i,
                    None => pb.add_vertex(a, verts, vpos, vnrm, vweights, &xform, joint_slot),
                };
                let ib = match pb.local.get(&b).copied() {
                    Some(i) => i,
                    None => pb.add_vertex(b, verts, vpos, vnrm, vweights, &xform, joint_slot),
                };
                let ic = match pb.local.get(&c).copied() {
                    Some(i) => i,
                    None => pb.add_vertex(c, verts, vpos, vnrm, vweights, &xform, joint_slot),
                };
                pb.idxs.extend([ia as u32, ib as u32, ic as u32]);
            }
        }
        if pb.idxs.is_empty() {
            continue;
        }
        let mat_idx = make_material(mi, mat);
        mat_gidx.insert(mi, mat_idx);
        let vcount = pb.local.len();
        prims.push(Prim {
            local: pb.local.into_iter().collect(),
            local_vertices: pb.local_vertices,
            vcount,
            idxs: pb.idxs,
            pos: pb.positions,
            nrm: pb.normals,
            uv: pb.uvs,
            jn: pb.joints,
            wt: pb.weights,
            bounds: pb.bounds,
            mat: mat_idx,
            mat_name: mat.name.clone(),
            tmap: BTreeMap::new(),
            acc: None,
            indices: None,
            zero: None,
        });
    }
    (prims, mat_gidx)
}

/// 把 JOINTS_0 里的 PMX 骨序号换成 `skin.joints` 里的位置（`slot`：PMX 骨 → 位置）。
///
/// 不在 slot 里的骨（被去掉的节点）只会以权重 0 出现（凑满 4 个的占位），换成本顶点
/// 第一根骨对应的槽位（第一根骨也不在 slot 里时为 0）。与 Python 的嵌套默认值逻辑一致。
pub fn remap_joints(prims: &mut [Prim], slot: &HashMap<usize, usize>) {
    for pr in prims.iter_mut() {
        let jn = &mut pr.jn;
        for k in (0..jn.len()).step_by(4) {
            let first = slot
                .get(&(jn[k] as usize))
                .map(|&value| joint_u16(value))
                .unwrap_or(0);
            for q in k..k + 4 {
                let bone = jn[q] as usize;
                jn[q] = slot
                    .get(&bone)
                    .map(|&value| joint_u16(value))
                    .unwrap_or(first);
            }
        }
    }
}

/// 顶点属性和索引写进 GLB，结果放在 `pr.acc` / `pr.indices`。
///
/// 坐标 / 法线 / UV / 权重使用 `pr.bounds` 里保留 f64 精度的极值写 min/max；
/// `JOINTS_0` 写 u16 值；索引 accessor 不写 min/max（与 Python 相同）。
/// `release = true` 时每写完一个 primitive 立即释放原始几何数组（`pos`、`nrm`、`uv`、
/// `jn`、`wt`、`idxs` 置空并释放内存）并把 `bounds` 重置为默认值，降低峰值内存。
pub fn write_accessors(gb: &mut GlbBuilder, prims: &mut [Prim], release: bool) {
    for pr in prims.iter_mut() {
        let b = pr.bounds;
        let acc = PrimAccessors {
            position: gb.add_accessor(
                &pr.pos,
                vrmio::FLOAT,
                "VEC3",
                Some(34962),
                true,
                Some((b.pos.0.as_slice(), b.pos.1.as_slice())),
            ),
            normal: gb.add_accessor(
                &pr.nrm,
                vrmio::FLOAT,
                "VEC3",
                Some(34962),
                true,
                Some((b.nrm.0.as_slice(), b.nrm.1.as_slice())),
            ),
            texcoord_0: gb.add_accessor(
                &pr.uv,
                vrmio::FLOAT,
                "VEC2",
                Some(34962),
                true,
                Some((b.uv.0.as_slice(), b.uv.1.as_slice())),
            ),
            joints_0: gb.add_accessor(
                &pr.jn,
                vrmio::UNSIGNED_SHORT,
                "VEC4",
                Some(34962),
                true,
                None,
            ),
            weights_0: gb.add_accessor(
                &pr.wt,
                vrmio::FLOAT,
                "VEC4",
                Some(34962),
                true,
                Some((b.wt.0.as_slice(), b.wt.1.as_slice())),
            ),
        };
        let indices = gb.add_accessor(
            &pr.idxs,
            vrmio::UNSIGNED_INT,
            "SCALAR",
            Some(34963),
            false,
            None,
        );
        pr.acc = Some(acc);
        pr.indices = Some(indices);
        if release {
            let _ = std::mem::take(&mut pr.pos);
            let _ = std::mem::take(&mut pr.nrm);
            let _ = std::mem::take(&mut pr.uv);
            let _ = std::mem::take(&mut pr.jn);
            let _ = std::mem::take(&mut pr.wt);
            let _ = std::mem::take(&mut pr.idxs);
            pr.bounds = Bounds::default();
        }
    }
}

/// 多分一个网格折合多少「顶点 × morph target」：省下的不到这么多就不分。
///
/// 与 Python `MESH_COST = 100000` 相同（密集存储约 1.2 MB）。
pub const MESH_COST: i64 = 100_000;
/// 最多拆成几个网格（对应 Python `MAX_MESHES = 8`）。
pub const MAX_MESHES: usize = 8;

/// 按表情把 primitive 分成几个网格 → `[(primitive 序号列表, 全局 morph target 序号列表)]`。
///
/// 对应 Python `group_meshes(prims, n_targets)`，使用默认的 [`MESH_COST`] 与
/// [`MAX_MESHES`]。返回值按每组首个 primitive 序号升序。
///
/// glTF 要求同一个网格里每个 primitive 带同样的 morph target，读取端又多半按
/// 「顶点数 × target 数」展开成密集数组。这里像 VRoid 的 Face / Body / Hair 那样分开：
/// 从「target 集合相同的放一起」开始，每次合并代价最小的两组（代价 = 网格顶点数 ×
/// target 数），直到再合并多出的比 `MESH_COST` 多、且网格数不超过 `MAX_MESHES`。
/// 哪个 primitive 都没动到的 target 放进 target 最多的网格（并列取排序后靠前的那组），
/// 让表情还能引用它。
pub fn group_meshes(prims: &[Prim], n_targets: usize) -> Vec<(Vec<usize>, Vec<usize>)> {
    group_meshes_with_limits(prims, n_targets, MESH_COST, MAX_MESHES)
}

/// [`group_meshes`] 的可调阈值版本（对应 Python 测试里 `mock.patch` 改 `MESH_COST`
/// 的场景）：`mesh_cost` 与 `max_meshes` 分别替换 [`MESH_COST`] / [`MAX_MESHES`]。
pub fn group_meshes_with_limits(
    prims: &[Prim],
    n_targets: usize,
    mesh_cost: i64,
    max_meshes: usize,
) -> Vec<(Vec<usize>, Vec<usize>)> {
    #[derive(Clone)]
    struct Group {
        ts: BTreeSet<usize>,
        vcount: usize,
        ids: Vec<usize>,
    }
    let mut set_index: HashMap<BTreeSet<usize>, usize> = HashMap::new();
    let mut groups: BTreeMap<usize, Group> = BTreeMap::new();
    for (i, pr) in prims.iter().enumerate() {
        let ts: BTreeSet<usize> = pr.tmap.keys().copied().collect();
        let k = match set_index.get(&ts) {
            Some(&k) => k,
            None => {
                let k = set_index.len();
                set_index.insert(ts.clone(), k);
                groups.insert(
                    k,
                    Group {
                        ts,
                        vcount: 0,
                        ids: Vec::new(),
                    },
                );
                k
            }
        };
        let group = groups.get_mut(&k).expect("刚登记的 target 集合组一定存在");
        group.vcount += pr.vcount;
        group.ids.push(i);
    }
    let extra = |groups: &BTreeMap<usize, Group>, a: usize, b: usize| -> i64 {
        let ga = &groups[&a];
        let gb = &groups[&b];
        let union_len = ga.ts.union(&gb.ts).count() as i64;
        let ta = ga.ts.len() as i64;
        let tb = gb.ts.len() as i64;
        let va = ga.vcount as i64;
        let vb = gb.vcount as i64;
        (va + vb) * union_len - va * ta - vb * tb
    };
    let keys: Vec<usize> = groups.keys().copied().collect();
    let mut heap: BinaryHeap<Reverse<(i64, usize, usize)>> = BinaryHeap::new();
    for &a in &keys {
        for &b in &keys {
            if a < b {
                heap.push(Reverse((extra(&groups, a, b), a, b)));
            }
        }
    }
    let mut nxt = groups.len();
    while !heap.is_empty() && groups.len() > 1 {
        let Reverse((d, a, b)) = heap.pop().expect("堆非空");
        if !groups.contains_key(&a) || !groups.contains_key(&b) {
            continue;
        }
        if d > mesh_cost && groups.len() <= max_meshes {
            break;
        }
        let ga = groups.remove(&a).expect("a 组存在");
        let gb = groups.remove(&b).expect("b 组存在");
        let mut ts = ga.ts;
        ts.extend(gb.ts);
        let mut ids = ga.ids;
        ids.extend(gb.ids);
        ids.sort_unstable();
        let vcount = ga.vcount + gb.vcount;
        groups.insert(nxt, Group { ts, vcount, ids });
        let existing: Vec<usize> = groups.keys().copied().filter(|&c| c != nxt).collect();
        for c in existing {
            heap.push(Reverse((extra(&groups, c, nxt), c, nxt)));
        }
        nxt += 1;
    }
    let mut out: Vec<(Vec<usize>, BTreeSet<usize>)> = groups
        .into_values()
        .map(|group| (group.ids, group.ts))
        .collect();
    out.sort_by_key(|group| group.0.first().copied().unwrap_or(usize::MAX));
    if out.is_empty() {
        return Vec::new();
    }
    let mut used: BTreeSet<usize> = BTreeSet::new();
    for (_, ts) in &out {
        used.extend(ts.iter().copied());
    }
    let orphans: Vec<usize> = (0..n_targets).filter(|t| !used.contains(t)).collect();
    if !orphans.is_empty() {
        // Python 的 max(...) 在并列时取第一个最大值。
        let mut best = 0usize;
        for (idx, (_, ts)) in out.iter().enumerate() {
            if ts.len() > out[best].1.len() {
                best = idx;
            }
        }
        out[best].1.extend(orphans);
    }
    out.into_iter()
        .map(|(ids, ts)| (ids, ts.into_iter().collect()))
        .collect()
}

/// 这个 primitive 上的全零 morph target（同一个 primitive 共用一个）。
///
/// 对应 Python `_zero_target`：sparse 时写一个至少一项的稀疏全零 VEC3 accessor
/// （[`GlbBuilder::add_zero_sparse_accessor`]），否则写密集全零 VEC3 accessor。
/// 结果缓存在 [`Prim::zero`] 里，后续缺失的 target 复用同一个 accessor。
pub fn zero_target(gb: &mut GlbBuilder, pr: &mut Prim, sparse: bool) -> usize {
    if let Some(existing) = pr.zero {
        return existing;
    }
    let acc = if sparse {
        gb.add_zero_sparse_accessor(pr.vcount, "VEC3")
    } else {
        let zeros = vec![0.0f32; pr.vcount * 3];
        gb.add_accessor(&zeros, vrmio::FLOAT, "VEC3", Some(34962), true, None)
    };
    pr.zero = Some(acc);
    acc
}

/// Python 原名 `_zero_target` 的公开别名。
pub use self::zero_target as _zero_target;

/// 几个网格时按里面最大的 primitive 的材质起名（在 Unity 的层级里一眼能认出是哪一块）。
///
/// 对应 Python `_mesh_name(prims, ids, name)`：`ids` 里取 `vcount` 最大的第一个
/// primitive，材质名为空则退回 `name`。
pub fn mesh_name(prims: &[Prim], ids: &[usize], name: &str) -> String {
    assert!(!ids.is_empty(), "mesh_name 需要非空的 primitive 列表");
    let mut big = ids[0];
    let mut best = prims[big].vcount;
    for &i in &ids[1..] {
        if prims[i].vcount > best {
            best = prims[i].vcount;
            big = i;
        }
    }
    if prims[big].mat_name.is_empty() {
        name.to_string()
    } else {
        prims[big].mat_name.clone()
    }
}

/// Python 原名 `_mesh_name` 的公开别名。
pub use self::mesh_name as _mesh_name;

/// 把 [`group_meshes`] 的分组变成 glTF mesh JSON 和绑定映射。
///
/// 对应 Python `build_meshes(gb, prims, groups, target_names, name, sparse=True,
/// prim_names=False)`，返回 `(meshes, where)`：
///
/// * `meshes` 是 glTF `meshes` 数组的 `serde_json::Value`，字段名与顺序和 Python dict
///   一致：`name`、`primitives`、`extras`，每个 primitive 是 `attributes`、`indices`、
///   `material`、可选 `targets` / `extras`；
/// * `where[全局 target 序号]` = `[(网格号, 网格内 target 序号)]`，供 [`remap_binds`]
///   拆分绑定；长度等于 `target_names.len()`；
/// * `prims` 必须是已经调用过 [`write_accessors`] 的 primitive（`acc` / `indices`
///   已填）。缺失的 morph target 用 [`zero_target`] 补零并缓存在 `pr.zero` 里；
///   `sparse` 选择稀疏或密集补零；
/// * `prim_names = true` 时把 `targetNames` 也写进每个 primitive 的 `extras`
///   （VRM 0.x 的 UniVRM 兼容：老读取端只看 primitive 的 extras）；
/// * 网格名重复时按 Python 规则追加 `_2`、`_3`……（网格名在 Unity 里会成为物体名）。
pub fn build_meshes(
    gb: &mut GlbBuilder,
    prims: &mut [Prim],
    groups: &[(Vec<usize>, Vec<usize>)],
    target_names: &[String],
    name: &str,
    sparse: bool,
    prim_names: bool,
) -> (Vec<Value>, Vec<Vec<(usize, usize)>>) {
    let mut meshes: Vec<Value> = Vec::new();
    let mut where_: Vec<Vec<(usize, usize)>> = vec![Vec::new(); target_names.len()];
    for (mi, (ids, slots)) in groups.iter().enumerate() {
        let mesh_name_value = if groups.len() == 1 {
            name.to_string()
        } else {
            mesh_name(prims, ids, name)
        };
        let mut primitives: Vec<Value> = Vec::new();
        for &i in ids {
            let pr = &mut prims[i];
            let attributes = pr
                .acc
                .as_ref()
                .expect("build_meshes 之前必须先调用 write_accessors")
                .to_json();
            let indices = pr
                .indices
                .expect("build_meshes 之前必须先调用 write_accessors");
            let mut p = Map::new();
            p.insert("attributes".into(), attributes);
            p.insert("indices".into(), Value::from(indices as u64));
            p.insert("material".into(), Value::from(pr.mat));
            if !slots.is_empty() {
                let mut targets: Vec<Value> = Vec::with_capacity(slots.len());
                for &s in slots {
                    let acc = match pr.tmap.get(&s).copied() {
                        Some(acc) => acc,
                        None => zero_target(gb, pr, sparse),
                    };
                    let mut t = Map::new();
                    t.insert("POSITION".into(), Value::from(acc as u64));
                    targets.push(Value::Object(t));
                }
                p.insert("targets".into(), Value::Array(targets));
                if prim_names {
                    let names: Vec<Value> = slots
                        .iter()
                        .map(|&s| Value::from(target_names[s].clone()))
                        .collect();
                    let mut extras = Map::new();
                    extras.insert("targetNames".into(), Value::Array(names));
                    p.insert("extras".into(), Value::Object(extras));
                }
            }
            primitives.push(Value::Object(p));
        }
        let mut m = Map::new();
        m.insert("name".into(), Value::from(mesh_name_value));
        m.insert("primitives".into(), Value::Array(primitives));
        if !slots.is_empty() {
            let names: Vec<Value> = slots
                .iter()
                .map(|&s| Value::from(target_names[s].clone()))
                .collect();
            let mut extras = Map::new();
            extras.insert("targetNames".into(), Value::Array(names));
            m.insert("extras".into(), Value::Object(extras));
        }
        for (j, &s) in slots.iter().enumerate() {
            where_[s].push((mi, j));
        }
        meshes.push(Value::Object(m));
    }
    let mut used: HashSet<String> = HashSet::new();
    for m in meshes.iter_mut() {
        let base = m
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let mut k = 2usize;
        loop {
            let current = m
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            if !used.contains(&current) {
                used.insert(current);
                break;
            }
            m["name"] = Value::from(format!("{base}_{k}"));
            k += 1;
        }
    }
    (meshes, where_)
}

/// 取表达式绑定里的整数 `index`。
fn bind_index(b: &Value) -> usize {
    b.get("index")
        .and_then(Value::as_u64)
        .unwrap_or_else(|| panic!("表情绑定缺少整数 index：{b}")) as usize
}

/// 表情绑定里的全局 morph target 序号 → 各网格里的（一个 target 分在几个网格时拆成
/// 几个绑定）。对应 Python `remap_binds(expr, where, mesh_nodes, is1)`。
///
/// **`build_expressions` 应产出的 JSON 形状**（与 Python 版 dict 一致）：
///
/// * VRM 1.0（`is1 = true`）：
///   ```text
///   {
///     "target_names": ["...", ...],
///     "preset": { 预设名: 表情对象, ... },
///     "custom": { 自定义表情名: 表情对象, ... },
///     ...其它字段原样保留
///   }
///   ```
///   表情对象里可选字段 `"morphTargetBinds": [{"node": 0, "index": 全局target序号,
///   "weight": 数值}, ...]`。`node` 只是占位（Python 侧先写 0），`index` 是先按全局
///   target 序号记录的 morph target 索引。本函数把 `morphTargetBinds` 展开成
///   `[{"node": mesh_nodes[m], "index": j, "weight": 原 weight}, ...]`：每个旧绑定
///   按 `where[index]` 里的每个 `(m, j)` 生成一个绑定；若展开后为空则删除该表情对象的
///   `morphTargetBinds` 字段。没有 `morphTargetBinds` 的表情对象原样不动。
///
/// * VRM 0.x（`is1 = false`）：
///   ```text
///   {
///     "target_names": ["...", ...],
///     "blend_groups": [
///       {"binds": [{"mesh": 0, "index": 全局target序号, "weight": 数值}, ...], ...},
///       ...
///     ],
///     ...其它字段原样保留
///   }
///   ```
///   本函数把每个组的 `"binds"` 替换成展开后的
///   `[{"mesh": m, "index": j, "weight": 原 weight}, ...]`（展开为空时保留空数组，
///   与 Python 一致）。0.x 的 `mesh` 是网格号（不是节点号）。
///
/// `where` 由 [`build_meshes`] 返回；`mesh_nodes[网格号]` 是 VRM 1.0 里网格节点在
/// glTF `nodes` 里的下标。`index` 超出 `where` 长度属于表达式结果与网格不同步，会
/// panic（对应 Python 的 IndexError）。
pub fn remap_binds(
    expr: &mut Value,
    where_: &[Vec<(usize, usize)>],
    mesh_nodes: &[usize],
    is1: bool,
) {
    let root = expr
        .as_object_mut()
        .expect("remap_binds 需要表达式结果是一个 JSON 对象");
    if is1 {
        for group_name in ["preset", "custom"] {
            let group = root
                .get_mut(group_name)
                .unwrap_or_else(|| panic!("1.0 表达式结果缺少 {group_name}"));
            let objs = group
                .as_object_mut()
                .unwrap_or_else(|| panic!("表达式结果里的 {group_name} 必须是对象"));
            for obj in objs.values_mut() {
                let Some(obj_map) = obj.as_object_mut() else {
                    panic!("表情对象必须是 JSON 对象");
                };
                if !obj_map.contains_key("morphTargetBinds") {
                    continue;
                }
                let old = match obj_map.get("morphTargetBinds") {
                    Some(Value::Array(items)) => items.clone(),
                    _ => panic!("morphTargetBinds 必须是数组"),
                };
                let mut new_binds: Vec<Value> = Vec::new();
                for b in &old {
                    let idx = bind_index(b);
                    let weight = b
                        .get("weight")
                        .cloned()
                        .unwrap_or_else(|| panic!("表情绑定缺少 weight：{b}"));
                    let branches = where_.get(idx).unwrap_or_else(|| {
                        panic!("morph target 序号 {idx} 超出 where 长度 {}", where_.len())
                    });
                    for &(m, j) in branches {
                        let node = *mesh_nodes.get(m).unwrap_or_else(|| {
                            panic!("网格号 {m} 超出 mesh_nodes 长度 {}", mesh_nodes.len())
                        });
                        let mut nb = Map::new();
                        nb.insert("node".into(), Value::from(node as u64));
                        nb.insert("index".into(), Value::from(j as u64));
                        nb.insert("weight".into(), weight.clone());
                        new_binds.push(Value::Object(nb));
                    }
                }
                if new_binds.is_empty() {
                    obj_map.remove("morphTargetBinds");
                } else {
                    obj_map.insert("morphTargetBinds".into(), Value::Array(new_binds));
                }
            }
        }
    } else {
        let groups = root
            .get_mut("blend_groups")
            .expect("0.x 表达式结果缺少 blend_groups");
        let groups = groups
            .as_array_mut()
            .expect("表达式结果里的 blend_groups 必须是数组");
        for g in groups {
            let g_map = g.as_object_mut().expect("blend_groups 的元素必须是对象");
            let old = match g_map.get("binds") {
                Some(Value::Array(items)) => items.clone(),
                _ => panic!("blend_group 缺少数组 binds"),
            };
            let mut new_binds: Vec<Value> = Vec::new();
            for b in &old {
                let idx = bind_index(b);
                let weight = b
                    .get("weight")
                    .cloned()
                    .unwrap_or_else(|| panic!("表情绑定缺少 weight：{b}"));
                let branches = where_.get(idx).unwrap_or_else(|| {
                    panic!("morph target 序号 {idx} 超出 where 长度 {}", where_.len())
                });
                for &(m, j) in branches {
                    let mut nb = Map::new();
                    nb.insert("mesh".into(), Value::from(m as u64));
                    nb.insert("index".into(), Value::from(j as u64));
                    nb.insert("weight".into(), weight.clone());
                    new_binds.push(Value::Object(nb));
                }
            }
            g_map.insert("binds".into(), Value::Array(new_binds));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::logging::Logger;
    use crate::skeleton::BoneState;
    use serde_json::json;
    use vrmify_formats::model::{Bone, Tail};

    fn vertex(pos: [f32; 3], normal: [f32; 3], uv: [f32; 2]) -> Vertex {
        Vertex {
            pos,
            normal,
            uv,
            add_uv: Vec::new(),
            wtype: 0,
            wbones: Vec::new(),
            wweights: Vec::new(),
            sdef: None,
            edge: 0.0,
        }
    }

    fn material(name: &str, faces: i32) -> Material {
        Material {
            name: name.to_string(),
            name_en: String::new(),
            diffuse: [1.0; 4],
            specular: [0.0; 3],
            shininess: 0.0,
            ambient: [0.0; 3],
            flag: 0,
            edge_color: [0.0; 4],
            edge_size: 0.0,
            tex: -1,
            sph: -1,
            sph_mode: 0,
            toon_flag: 0,
            toon: -1,
            memo: String::new(),
            faces,
        }
    }

    fn bone(name: &str, pos: [f32; 3], parent: i32) -> Bone {
        Bone {
            name: name.to_string(),
            name_en: String::new(),
            pos,
            parent,
            layer: 0,
            flag: 0,
            tail_kind: 0,
            tail: Tail::Offset([0.0; 3]),
            inherit_rot: None,
            inherit_mov: None,
            fixed_axis: None,
            local_axis: None,
            external: None,
            ik: None,
        }
    }

    fn bone_state(
        parents: Vec<i32>,
        human: &[(&str, usize)],
        alias: BTreeMap<usize, usize>,
    ) -> BoneState {
        BoneState {
            parents,
            alias,
            required: Vec::new(),
            human_b: human
                .iter()
                .map(|&(name, index)| (name.to_string(), index))
                .collect(),
            order: Vec::new(),
            remap: Vec::new(),
            ik_follow: BTreeMap::new(),
            full_grant_follow: BTreeMap::new(),
        }
    }

    fn single_vertex_weights(
        wtype: u8,
        wbones: &[i32],
        wweights: &[f32],
        alias: &BTreeMap<usize, usize>,
    ) -> Vec<(usize, f64)> {
        let mut v = vertex([0.0; 3], [0.0; 3], [0.0; 2]);
        v.wtype = wtype;
        v.wbones = wbones.to_vec();
        v.wweights = wweights.to_vec();
        let mut out = vertex_weights(&[v], 4, alias, None);
        out.remove(0)
    }

    #[test]
    fn vertex_weights_basic_cases() {
        let empty = BTreeMap::new();
        assert_eq!(single_vertex_weights(0, &[2], &[], &empty), vec![(2, 1.0)]);
        assert_eq!(
            single_vertex_weights(1, &[1, 2], &[0.25], &empty),
            vec![(2, 0.75), (1, 0.25)]
        );
        assert_eq!(
            single_vertex_weights(1, &[1, 2], &[1.0], &empty),
            vec![(1, 1.0), (2, 0.0)]
        );
        assert_eq!(
            single_vertex_weights(1, &[1, 2], &[0.5], &empty),
            vec![(1, 0.5), (2, 0.5)]
        );
        let alias: BTreeMap<usize, usize> = [(2, 1)].into_iter().collect();
        assert_eq!(
            single_vertex_weights(1, &[1, 2], &[0.25], &alias),
            vec![(1, 1.0)]
        );
        assert_eq!(
            single_vertex_weights(1, &[9, 2], &[0.25], &empty),
            vec![(2, 1.0)]
        );
        assert_eq!(
            single_vertex_weights(2, &[1, 2, 3, 0], &[0.5, 0.25, 0.25, 0.0], &empty),
            vec![(1, 0.5), (2, 0.25), (3, 0.25), (0, 0.0)]
        );
        // 没有有效骨时落到骨 0；nb == 0 时全部返回 [(0, 1.0)]。
        assert_eq!(
            single_vertex_weights(0, &[9, -1], &[], &empty),
            vec![(0, 1.0)]
        );
        let mut v = vertex([0.0; 3], [0.0; 3], [0.0; 2]);
        v.wtype = 1;
        v.wbones = vec![1, 2];
        v.wweights = vec![0.25];
        assert_eq!(vertex_weights(&[v], 0, &empty, None), vec![vec![(0, 1.0)]]);
    }

    #[test]
    fn vertex_weights_base_reuse_and_alias_zero() {
        let mut v0 = vertex([0.0; 3], [0.0; 3], [0.0; 2]);
        v0.wtype = 0;
        v0.wbones = vec![2];
        let mut v1 = vertex([0.0; 3], [0.0; 3], [0.0; 2]);
        v1.wtype = 1;
        v1.wbones = vec![1, 2];
        v1.wweights = vec![0.25];
        let mut v2 = vertex([0.0; 3], [0.0; 3], [0.0; 2]);
        v2.wtype = 2;
        v2.wbones = vec![1, 2, 3, 0];
        v2.wweights = vec![0.5, 0.25, 0.25, 0.0];
        let verts = vec![v0, v1, v2];
        let empty = BTreeMap::new();
        let base = vertex_weights(&verts, 6, &empty, None);
        let alias: BTreeMap<usize, usize> = [(2, 1)].into_iter().collect();
        let direct = vertex_weights(&verts, 6, &alias, None);
        assert_eq!(vertex_weights(&verts, 6, &alias, Some(&base)), direct);
        assert_eq!(vertex_weights(&verts, 6, &empty, Some(&base)), base);
        // alias 里有 0 时不能复用 base（无效骨都会落到骨 0）。
        let alias0: BTreeMap<usize, usize> = [(0, 2)].into_iter().collect();
        assert_eq!(
            vertex_weights(&verts, 6, &alias0, Some(&base)),
            vertex_weights(&verts, 6, &alias0, None)
        );
    }

    /// 测试用的确定性伪随机数发生器（线性同余）。
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 33
        }

        fn below(&mut self, n: u64) -> usize {
            (self.next() % n) as usize
        }
    }

    /// Python 测试 `_reference_weights` 的逐行移植（通用归一化分支）。
    fn reference_weights(
        v: &Vertex,
        nb: usize,
        alias: &BTreeMap<usize, usize>,
    ) -> Vec<(usize, f64)> {
        let mut bs: Vec<usize> = v
            .wbones
            .iter()
            .filter(|&&x| x >= 0 && (x as usize) < nb)
            .map(|&x| x as usize)
            .collect();
        if bs.is_empty() {
            bs.push(0);
        }
        let wl: Vec<(usize, f64)> = if v.wtype == 0 {
            vec![(bs[0], 1.0)]
        } else if v.wtype == 1 || v.wtype == 3 {
            let w0 = v.wweights.first().map(|&x| x as f64).unwrap_or(1.0);
            vec![
                (bs[0], w0),
                (if bs.len() > 1 { bs[1] } else { bs[0] }, 1.0 - w0),
            ]
        } else {
            let mut ws: Vec<f64> = v.wweights.iter().map(|&x| x as f64).collect();
            ws.resize(4, 0.0);
            let mut wl: Vec<(usize, f64)> = (0..4)
                .map(|k| (if k < bs.len() { bs[k] } else { bs[0] }, ws[k]))
                .collect();
            let total = py_sum(&wl.iter().map(|x| x.1).collect::<Vec<_>>());
            if total <= 1e-9 {
                wl = vec![(bs[0], 1.0)];
            }
            wl
        };
        let mut acc: Vec<(usize, f64)> = Vec::new();
        for &(b, w) in &wl {
            let key = alias.get(&b).copied().unwrap_or(b);
            acc_add(&mut acc, key, if w > 0.0 { w } else { 0.0 });
        }
        acc.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
        acc.truncate(4);
        let values: Vec<f64> = acc.iter().map(|entry| entry.1).collect();
        let tot = py_sum(&values);
        if tot <= 1e-9 {
            return vec![(acc.first().map(|entry| entry.0).unwrap_or(bs[0]), 1.0)];
        }
        acc.into_iter().map(|(b, w)| (b, w / tot)).collect()
    }

    #[test]
    fn vertex_weights_random_matches_reference() {
        let mut rng = Lcg(7);
        let vals: [f32; 11] = [0.0, -0.0, 1.0, 0.5, 0.3, 0.7, -0.2, 1.2, 1e-12, 0.1, 0.9];
        let bone_choices = [-1i32, 0, 1, 2, 3, 5, 9];
        let mut verts = Vec::new();
        for _ in 0..500 {
            let wt = [0u8, 1, 2, 3, 4][rng.below(5)];
            let n = match wt {
                0 => 0,
                1 => 1,
                2 => 4,
                3 => 1,
                _ => 4,
            };
            let bone_count = rng.below(5);
            let wbones: Vec<i32> = (0..bone_count)
                .map(|_| bone_choices[rng.below(7)])
                .collect();
            let weight_count = if rng.below(2) == 0 { n } else { 0 };
            let wweights: Vec<f32> = (0..weight_count).map(|_| vals[rng.below(11)]).collect();
            let mut v = vertex([0.0; 3], [0.0; 3], [0.0; 2]);
            v.wtype = wt;
            v.wbones = wbones;
            v.wweights = wweights;
            verts.push(v);
        }
        let empty = BTreeMap::new();
        let base = vertex_weights(&verts, 6, &empty, None);
        let aliases: Vec<BTreeMap<usize, usize>> = vec![
            empty.clone(),
            [(2, 1)].into_iter().collect(),
            [(3, 0), (5, 2)].into_iter().collect(),
            [(0, 1)].into_iter().collect(),
            [(1, 2), (2, 3)].into_iter().collect(),
        ];
        for alias in &aliases {
            let want: VertexWeights = verts
                .iter()
                .map(|v| reference_weights(v, 6, alias))
                .collect();
            assert_eq!(vertex_weights(&verts, 6, alias, None), want);
            assert_eq!(vertex_weights(&verts, 6, alias, Some(&base)), want);
        }
    }

    /// 构建一个两材质（外加一个 0 面材质）的简单模型，供 build_* 测试共用。
    fn simple_model() -> Model {
        let mut m = Model::new("网格测试");
        let mut v0 = vertex([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0]);
        v0.wtype = 1;
        v0.wbones = vec![0, 1];
        v0.wweights = vec![0.75];
        let mut v1 = vertex([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0]);
        v1.wbones = vec![1];
        let mut v2 = vertex([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0]);
        v2.wtype = 2;
        v2.wbones = vec![0, 1, 0, 1];
        v2.wweights = vec![0.5, 0.5, 0.0, 0.0];
        let mut v3 = vertex([1.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0]);
        v3.wbones = vec![0];
        m.vertices = vec![v0, v1, v2, v3];
        m.faces = vec![0, 1, 2, 2, 1, 3, 0, 1, 2];
        m.materials = vec![
            material("matA", 6),
            material("matB", 3),
            material("empty", 0),
        ];
        m
    }

    fn built_simple() -> (Vec<Prim>, BTreeMap<usize, i32>) {
        let m = simple_model();
        let vpos: Vec<[f64; 3]> = m
            .vertices
            .iter()
            .map(|v| [v.pos[0] as f64, v.pos[1] as f64, v.pos[2] as f64])
            .collect();
        let vnrm: Vec<[f64; 3]> = m
            .vertices
            .iter()
            .map(|v| [v.normal[0] as f64, v.normal[1] as f64, v.normal[2] as f64])
            .collect();
        let empty = BTreeMap::new();
        let vw = vertex_weights(&m.vertices, 2, &empty, None);
        build_primitives(
            &m,
            |p| [p[0] * 2.0, p[1] * 2.0, -p[2] * 2.0],
            |d| [d[0], d[1], -d[2]],
            &vpos,
            &vnrm,
            &vw,
            false,
            |mi, _mat| mi as i32,
            None,
            None,
        )
    }

    #[test]
    fn build_primitives_simple_model() {
        let (prims, gidx) = built_simple();
        assert_eq!(gidx.len(), 2);
        assert_eq!(gidx[&0], 0);
        assert_eq!(gidx[&1], 1);
        assert!(!gidx.contains_key(&2));
        assert_eq!(prims.len(), 2);
        let p0 = &prims[0];
        assert_eq!(p0.vcount, 4);
        assert_eq!(p0.local.len(), 4);
        assert_eq!(p0.local[&3], 3);
        assert_eq!(p0.local_vertices, vec![0, 1, 2, 3]);
        assert_eq!(p0.vcount, p0.local_vertices.len());
        assert_eq!(p0.idxs, vec![0, 1, 2, 2, 1, 3]);
        assert_eq!(
            p0.pos,
            vec![0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 2.0, 2.0, 0.0]
        );
        let normal = [0.0f32, 0.0, -1.0];
        assert_eq!(p0.nrm, normal.repeat(4));
        assert_eq!(p0.uv, vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
        assert_eq!(p0.jn, vec![0, 1, 0, 0, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0]);
        assert_eq!(
            p0.wt,
            vec![0.75, 0.25, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        );
        assert_eq!(p0.bounds.pos, ([0.0, 0.0, 0.0], [2.0, 2.0, 0.0]));
        assert_eq!(p0.bounds.nrm, ([0.0, 0.0, -1.0], [0.0, 0.0, -1.0]));
        assert_eq!(p0.bounds.uv, ([0.0, 0.0], [1.0, 1.0]));
        assert_eq!(p0.bounds.wt, ([0.5, 0.0, 0.0, 0.0], [1.0, 0.5, 0.0, 0.0]));
        assert_eq!(p0.mat, 0);
        assert_eq!(p0.mat_name, "matA");
        assert!(p0.tmap.is_empty());
        assert!(p0.acc.is_none() && p0.indices.is_none() && p0.zero.is_none());
        let p1 = &prims[1];
        assert_eq!(p1.vcount, 3);
        assert_eq!(p1.local_vertices, vec![0, 1, 2]);
        assert_eq!(p1.idxs, vec![0, 1, 2]);
        assert_eq!(p1.mat, 1);
        assert_eq!(p1.mat_name, "matB");
    }

    #[test]
    fn build_primitives_reverse_skip_and_joint_slot() {
        let m = simple_model();
        let vpos: Vec<[f64; 3]> = m
            .vertices
            .iter()
            .map(|v| [v.pos[0] as f64, v.pos[1] as f64, v.pos[2] as f64])
            .collect();
        let vnrm: Vec<[f64; 3]> = m
            .vertices
            .iter()
            .map(|v| [v.normal[0] as f64, v.normal[1] as f64, v.normal[2] as f64])
            .collect();
        let empty = BTreeMap::new();
        let vw = vertex_weights(&m.vertices, 2, &empty, None);
        let xf = |p: [f64; 3]| [p[0] * 2.0, p[1] * 2.0, -p[2] * 2.0];
        let xfd = |d: [f64; 3]| [d[0], d[1], -d[2]];
        let (rev, _) = build_primitives(
            &m,
            xf,
            xfd,
            &vpos,
            &vnrm,
            &vw,
            true,
            |mi, _mat| mi as i32,
            None,
            None,
        );
        assert_eq!(rev.len(), 2);
        assert_eq!(rev[0].local_vertices, vec![0, 1, 2, 3]);
        assert_eq!(rev[0].idxs, vec![2, 1, 0, 3, 1, 2]);
        assert_eq!(rev[0].pos[0..3], [0.0, 0.0, 0.0]);
        assert_eq!(rev[1].idxs, vec![2, 1, 0]);

        let skip: HashSet<usize> = [1usize].into_iter().collect();
        let mut called = Vec::new();
        let (skipped, skipped_idx) = build_primitives(
            &m,
            xf,
            xfd,
            &vpos,
            &vnrm,
            &vw,
            false,
            |mi, _mat| {
                called.push(mi);
                mi as i32
            },
            Some(&skip),
            None,
        );
        assert_eq!(called, vec![0]);
        assert_eq!(skipped.len(), 1);
        assert_eq!(skipped[0].mat_name, "matA");
        assert_eq!(skipped_idx.len(), 1);
        assert!(!skipped_idx.contains_key(&1));
        assert!(!skipped_idx.contains_key(&2));

        let slot: HashMap<usize, usize> = [(0usize, 5usize), (1, 7)].into_iter().collect();
        let (slotted, _) = build_primitives(
            &m,
            xf,
            xfd,
            &vpos,
            &vnrm,
            &vw,
            false,
            |mi, _mat| mi as i32,
            None,
            Some(&slot),
        );
        let j0 = &slotted[0].jn;
        assert_eq!(&j0[0..4], &[5, 7, 5, 5]);
        assert_eq!(&j0[4..8], &[7, 7, 7, 7]);
        assert_eq!(&j0[8..12], &[5, 7, 5, 5]);
        assert_eq!(&j0[12..16], &[5, 5, 5, 5]);
    }

    #[test]
    fn write_accessors_keep_and_release() {
        let (mut keep, _) = built_simple();
        let (mut release, _) = built_simple();
        let mut gb_keep = GlbBuilder::new();
        let mut gb_release = GlbBuilder::new();
        write_accessors(&mut gb_keep, &mut keep, false);
        write_accessors(&mut gb_release, &mut release, true);
        assert_eq!(gb_keep.accessors, gb_release.accessors);
        assert_eq!(gb_keep.bin(), gb_release.bin());
        assert_eq!(gb_keep.accessors.len(), 12);
        let acc0 = keep[0].acc.as_ref().unwrap();
        assert_eq!(acc0.position, 0);
        assert_eq!(acc0.normal, 1);
        assert_eq!(acc0.texcoord_0, 2);
        assert_eq!(acc0.joints_0, 3);
        assert_eq!(acc0.weights_0, 4);
        assert_eq!(keep[0].indices, Some(5));
        assert_eq!(gb_keep.accessors[0]["type"], "VEC3");
        assert_eq!(gb_keep.accessors[0]["count"], 4);
        assert_eq!(gb_keep.accessors[0]["componentType"], vrmio::FLOAT);
        assert_eq!(gb_keep.buffer_views[0]["target"], 34962);
        assert_eq!(gb_keep.accessors[5]["type"], "SCALAR");
        assert_eq!(gb_keep.accessors[5]["componentType"], vrmio::UNSIGNED_INT);
        assert!(gb_keep.accessors[5].get("min").is_none());
        assert_eq!(acc0.to_json()["POSITION"], 0);
        assert!(!keep[0].pos.is_empty());
        assert!(!keep[0].idxs.is_empty());
        assert!(release[0].pos.is_empty());
        assert!(release[0].nrm.is_empty());
        assert!(release[0].uv.is_empty());
        assert!(release[0].jn.is_empty());
        assert!(release[0].wt.is_empty());
        assert!(release[0].idxs.is_empty());
        assert_eq!(release[0].bounds, Bounds::default());
        assert_eq!(release[0].vcount, 4);
        assert_eq!(release[0].mat_name, "matA");
        assert!(release[0].acc.is_some());
        assert_eq!(release[0].indices, Some(5));
    }

    #[test]
    fn group_meshes_policy() {
        let pr = |vcount: usize, targets: &[usize]| Prim {
            vcount,
            tmap: targets.iter().map(|&t| (t, 0)).collect(),
            ..Prim::default()
        };
        let prims = vec![
            pr(1000, &[0, 1, 2]),
            pr(1000, &[0, 1, 2]),
            pr(50000, &[]),
            pr(50000, &[5]),
            pr(10, &[3]),
        ];
        assert_eq!(
            group_meshes(&prims, 6),
            vec![(vec![0, 1, 4], vec![0, 1, 2, 3, 4]), (vec![2, 3], vec![5]),]
        );
        assert_eq!(
            group_meshes_with_limits(&prims, 6, 0, MAX_MESHES),
            vec![
                (vec![0, 1], vec![0, 1, 2, 4]),
                (vec![2], vec![]),
                (vec![3], vec![5]),
                (vec![4], vec![3]),
            ]
        );
        assert_eq!(group_meshes(&[pr(5, &[])], 0), vec![(vec![0], vec![])]);
    }

    #[test]
    fn zero_target_and_build_meshes() {
        let (mut prims, _) = built_simple();
        let mut gb = GlbBuilder::new();
        write_accessors(&mut gb, &mut prims, false);
        let target_names: Vec<String> = vec!["表情0".to_string(), "表情1".to_string()];
        let a0 = gb.add_zero_sparse_accessor(prims[0].vcount, "VEC3");
        prims[0].tmap.insert(0, a0);
        let groups = vec![(vec![0usize, 1], vec![0usize, 1])];
        let (meshes, where_) = build_meshes(
            &mut gb,
            &mut prims,
            &groups,
            &target_names,
            "身体",
            true,
            true,
        );
        assert_eq!(where_, vec![vec![(0, 0)], vec![(0, 1)]]);
        assert_eq!(meshes.len(), 1);
        let m = &meshes[0];
        assert_eq!(m["name"], "身体");
        assert_eq!(m["primitives"].as_array().unwrap().len(), 2);
        assert_eq!(m["extras"]["targetNames"], json!(["表情0", "表情1"]));
        let p0 = &m["primitives"][0];
        assert_eq!(p0["attributes"]["POSITION"], 0);
        assert_eq!(p0["indices"], 5);
        assert_eq!(p0["material"], 0);
        assert_eq!(p0["targets"][0]["POSITION"], a0 as u64);
        let zero0 = prims[0].zero.expect("第一个 primitive 应补零 target");
        assert_eq!(p0["targets"][1]["POSITION"], zero0 as u64);
        assert_eq!(p0["extras"]["targetNames"], json!(["表情0", "表情1"]));
        let p1 = &m["primitives"][1];
        assert_eq!(p1["attributes"]["POSITION"], 6);
        assert_eq!(p1["indices"], 11);
        assert_eq!(p1["material"], 1);
        let zero1 = prims[1].zero.expect("第二个 primitive 应补零 target");
        assert_eq!(p1["targets"][0]["POSITION"], zero1 as u64);
        assert_eq!(p1["targets"][1]["POSITION"], zero1 as u64);
        assert_eq!(zero_target(&mut gb, &mut prims[1], true), zero1);
        // 稀疏全零 accessor 至少有 1 项且带 sparse 字段。
        assert_eq!(gb.accessors[zero0]["type"], "VEC3");
        assert!(gb.accessors[zero0].get("sparse").is_some());
    }

    #[test]
    fn zero_target_dense_and_mesh_name_dedupe() {
        let (mut prims, _) = built_simple();
        let mut gb = GlbBuilder::new();
        write_accessors(&mut gb, &mut prims, false);
        let z = zero_target(&mut gb, &mut prims[0], false);
        assert_eq!(z, zero_target(&mut gb, &mut prims[0], false));
        assert_eq!(gb.accessors[z]["type"], "VEC3");
        assert_eq!(gb.accessors[z]["count"], prims[0].vcount);
        assert!(gb.accessors[z].get("sparse").is_none());
        assert_eq!(gb.accessors[z]["min"], json!([0.0, 0.0, 0.0]));
        assert_eq!(gb.accessors[z]["max"], json!([0.0, 0.0, 0.0]));

        prims[0].mat_name = "同材质".to_string();
        prims[1].mat_name = "同材质".to_string();
        let target_names: Vec<String> = Vec::new();
        let groups = vec![(vec![0usize], vec![]), (vec![1usize], vec![])];
        let (meshes, where_) = build_meshes(
            &mut gb,
            &mut prims,
            &groups,
            &target_names,
            "兜底名",
            true,
            false,
        );
        assert!(where_.is_empty());
        assert_eq!(meshes.len(), 2);
        assert_eq!(meshes[0]["name"], "同材质");
        assert_eq!(meshes[1]["name"], "同材质_2");
        assert!(meshes[0]["primitives"][0].get("targets").is_none());
        assert_eq!(mesh_name(&prims, &[0, 1], "兜底名"), "同材质");
        assert_eq!(mesh_name(&prims, &[0], "兜底名"), "同材质");
    }

    #[test]
    fn remap_joints_maps_missing_to_first_slot() {
        let mut pr = Prim::default();
        pr.jn = vec![0, 1, 0, 0, 2, 3, 0, 0];
        let slot: HashMap<usize, usize> = [(0usize, 5usize), (1, 7), (3, 9)].into_iter().collect();
        let mut prims = vec![pr];
        remap_joints(&mut prims, &slot);
        assert_eq!(prims[0].jn, vec![5, 7, 5, 5, 0, 9, 5, 5]);
    }

    #[test]
    fn remap_binds_vrm1_and_vrm0() {
        let where_: Vec<Vec<(usize, usize)>> = vec![vec![(0, 1), (1, 0)], vec![], vec![(1, 2)]];
        let mesh_nodes = [10usize, 20];
        let mut expr = json!({
            "preset": {
                "a": {
                    "morphTargetBinds": [
                        {"node": 0, "index": 0, "weight": 0.5},
                        {"node": 0, "index": 2, "weight": 1.0}
                    ],
                    "other": 1
                },
                "b": {"morphTargetBinds": [{"node": 0, "index": 1, "weight": 1.0}]}
            },
            "custom": {
                "c": {"morphTargetBinds": []},
                "d": {"nothing": true}
            }
        });
        remap_binds(&mut expr, &where_, &mesh_nodes, true);
        assert_eq!(
            expr["preset"]["a"]["morphTargetBinds"],
            json!([
                {"node": 10, "index": 1, "weight": 0.5},
                {"node": 20, "index": 0, "weight": 0.5},
                {"node": 20, "index": 2, "weight": 1.0}
            ])
        );
        assert_eq!(expr["preset"]["a"]["other"], 1);
        assert!(expr["preset"]["b"].get("morphTargetBinds").is_none());
        assert!(expr["custom"]["c"].get("morphTargetBinds").is_none());
        assert_eq!(expr["custom"]["d"]["nothing"], true);

        let mut expr0 = json!({
            "blend_groups": [
                {
                    "binds": [
                        {"mesh": 0, "index": 0, "weight": 1},
                        {"mesh": 0, "index": 2, "weight": 0.25}
                    ],
                    "name": "x"
                },
                {"binds": []}
            ],
            "target_names": ["表情0", "表情1", "表情2"]
        });
        remap_binds(&mut expr0, &where_, &mesh_nodes, false);
        assert_eq!(
            expr0["blend_groups"][0]["binds"],
            json!([
                {"mesh": 0, "index": 1, "weight": 1},
                {"mesh": 1, "index": 0, "weight": 1},
                {"mesh": 1, "index": 2, "weight": 0.25}
            ])
        );
        assert_eq!(expr0["blend_groups"][0]["name"], "x");
        assert_eq!(expr0["blend_groups"][1]["binds"], json!([]));
        assert_eq!(expr0["target_names"][1], "表情1");
    }

    fn face_model() -> Model {
        let mut m = Model::new("脸权重");
        m.bones = vec![
            bone("neck", [0.0, 10.0, 0.0], -1),
            bone("head", [0.0, 11.0, 0.0], 0),
            bone("eye", [0.3, 12.0, 0.0], 1),
            bone("右髪3", [0.0, 1.0, 1.0], 1),
            bone("local hair", [0.0, 11.0, 1.0], 1),
            bone("lash", [0.0, 12.0, 0.0], 1),
        ];
        let mut base = vertex([0.0, 12.0, 0.0], [0.0, 0.0, -1.0], [0.0, 0.0]);
        base.wbones = vec![3];
        m.vertices = vec![base; 6];
        m.faces = vec![0, 1, 2, 3, 4, 5];
        m.materials = vec![material("mat_mod_face", 3), material("hair", 3)];
        m
    }

    fn face_weights() -> VertexWeights {
        vec![
            vec![(3, 0.4), (2, 0.35), (5, 0.25)],
            vec![(3, 1.0)],
            vec![(4, 1.0)],
            vec![(3, 1.0)],
            vec![(3, 1.0)],
            vec![(3, 1.0)],
        ]
    }

    #[test]
    fn repair_face_weights_simple() {
        let model = face_model();
        let bs = bone_state(
            vec![-1, 0, 1, 1, 1, 1],
            &[("neck", 0), ("head", 1), ("leftEye", 2)],
            BTreeMap::new(),
        );
        let weights = face_weights();
        let mut logs: Vec<String> = Vec::new();
        let out = {
            let mut sink = |msg: &str, _tag: Option<&str>| logs.push(msg.to_string());
            let mut log = Logger::new(&mut sink);
            repair_face_weights(&model, &bs, &weights, &mut log)
        };
        assert_eq!(out[0], vec![(1, 0.4), (2, 0.35), (5, 0.25)]);
        assert_eq!(out[1], vec![(1, 1.0)]);
        assert_eq!(&out[2..], &weights[2..]);
        assert!(logs
            .iter()
            .any(|msg| msg == "面部权重修复：2 个顶点从远离面部的头发骨改为跟随头部"));

        // 低于颈骨：该顶点不动。
        let mut below = face_model();
        below.vertices[0].pos = [0.0, 9.0, 0.0];
        let mut log = Logger::none();
        let out_below = repair_face_weights(&below, &bs, &weights, &mut log);
        assert_eq!(out_below[0], weights[0]);

        // 不是 head 的后代：没有可修复的骨，原样返回。
        let mut unrelated = bone_state(
            vec![-1, 0, 1, -1, 1, 1],
            &[("neck", 0), ("head", 1), ("leftEye", 2)],
            BTreeMap::new(),
        );
        unrelated.parents[3] = -1;
        let out_unrelated = repair_face_weights(&model, &unrelated, &weights, &mut log);
        assert_eq!(out_unrelated, weights);

        // 与头发材质共享顶点：该顶点不是纯面部顶点，不动。
        let mut shared = face_model();
        shared.faces[3] = 0;
        let out_shared = repair_face_weights(&shared, &bs, &weights, &mut log);
        assert_eq!(out_shared[0], weights[0]);

        // 缺 head：直接原样返回。
        let missing_head = bone_state(
            vec![-1, 0, 1, 1, 1, 1],
            &[("neck", 0), ("leftEye", 2)],
            BTreeMap::new(),
        );
        let out_missing = repair_face_weights(&model, &missing_head, &weights, &mut log);
        assert_eq!(out_missing, weights);
    }

    #[test]
    fn mirror_mismatches_counts_limb_pairs() {
        let human: BTreeMap<String, usize> = [
            ("leftUpperLeg", 1usize),
            ("rightUpperLeg", 2),
            ("leftLowerLeg", 3),
            ("rightLowerLeg", 4),
        ]
        .into_iter()
        .map(|(name, index)| (name.to_string(), index))
        .collect();
        let mut verts: Vec<Vertex> = Vec::new();
        let mut weights: VertexWeights = Vec::new();
        for k in 0..30 {
            let y = 1.0 + k as f32 * 0.01;
            verts.push(vertex([-1.0, y, 0.0], [0.0; 3], [0.0; 2]));
            weights.push(vec![(2, 0.8), (4, 0.1)]);
            verts.push(vertex([1.0, y, 0.0], [0.0; 3], [0.0; 2]));
            weights.push(vec![(3, 0.8), (1, 0.1)]);
        }
        for k in 0..30 {
            let y = 1.0 + k as f32 * 0.01;
            verts.push(vertex([-2.0, y, 0.0], [0.0; 3], [0.0; 2]));
            weights.push(vec![(4, 1.0)]);
            verts.push(vertex([2.0, y, 0.0], [0.0; 3], [0.0; 2]));
            weights.push(vec![(3, 1.0)]);
        }
        assert_eq!(
            mirror_mismatches(&verts, &weights, &weights, &human, 20),
            vec![MirrorMismatch {
                pairs: 30,
                right_bone: 2,
                right_part: "UpperLeg".to_string(),
                left_bone: 3,
                left_part: "LowerLeg".to_string(),
            }]
        );
        assert!(
            mirror_mismatches(&verts[60..], &weights[60..], &weights[60..], &human, 20).is_empty()
        );
    }

    #[test]
    fn limb_part_translations() {
        assert_eq!(limb_part("UpperArm"), "上臂");
        assert_eq!(limb_part("Toes"), "脚趾");
        assert_eq!(limb_part("Unknown"), "Unknown");
    }
}
