//! VRM 0.x 的 SpringBone（secondaryAnimation）：由 `springbone::build_springs` 算好的 1.0 结构换算。
//!
//! 1:1 移植自 `convert/vrmconv/springbone_v0.py`。参数换算、碰撞关系、裙摆处理只在
//! 1.0 那边维护一份，这里只处理两种结构的差别：
//!
//! * 0.x 的 `boneGroups.bones` 只列根骨，**整棵子树都参与模拟**，每节的方向取它的第一个子节点。
//!   1.0 里有些骨只是跟着上一个关节刚性转动（抽稀掉的短节、链末端的配饰），照搬过去会全变成
//!   摆动骨。[`fold`]：把这些骨的权重并到最近的摆动关节上、子节点改挂过去，再由上层删除；
//!   [`order_children`]：每个关节的下一节排在第一个子节点。
//! * 同一节点落在两个组的子树里会被模拟两次：从别的链上分叉出来的链并入上层链的组；
//!   组内的碰撞体按关节数多数决定。
//! * 参数是每组一套：硬度 / 重力 / 阻尼取组内中位数；碰撞半径也取中位数，静止时会和碰撞体
//!   重叠的，给这一组配一个缩小的碰撞体副本（缩不下去才取消这处碰撞）。
//! * 碰撞体只有球：胶囊沿轴线每隔一个半径放一个球。`offset` 是 Unity 坐标，Z 和 glTF 相反。
//! * 参数相同的链也不合并成一组。
//! * 硬度的键名是规范里拼错的 `stiffiness`。
//!
//! Rust 端接口：
//!
//! * `spring_ext` 与 `nodes` 都用 `serde_json::Value`（与 `pmx2vrm` 后续写 glTF 的
//!   数据结构一致）。`nodes` 是 gLTF 节点对象数组，子节点用数组下标引用；
//! * Python 的 `log` 回调统一使用 [`Logger`]，`Logger::none()` 即静默；
//! * [`fold`] 会原地修改 `spring_ext`（尾节点回指、碰撞体改挂 / 平移）与 `tree` 的父节点，
//!   返回值是新的顶点权重表；[`to_secondary`] 只读输入，返回全新的 0.x 扩展对象。

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet};

use serde_json::{json, Map, Value};
use vrmify_formats::model::Bone;

use crate::logging::Logger;
use crate::skeleton::{NodeTree, VertexWeights};
use crate::springbone::py_round;

fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

/// 从 JSON 读取节点序号；缺失 / `null` 时与 Python 访问 `j["node"]` 后当作整数一样报错。
fn node_of(v: &Value) -> usize {
    v.as_u64()
        .unwrap_or_else(|| panic!("节点序号应为非负整数：{v}")) as usize
}

fn arr<'a>(v: &'a Value, key: &str) -> &'a Vec<Value> {
    v.get(key)
        .and_then(Value::as_array)
        .unwrap_or_else(|| panic!("字段 {key} 应为数组"))
}

/// 读取三点数组（整数或浮点 JSON 数值）。
fn vec3_from_value(v: &Value) -> Option<[f64; 3]> {
    let a = v.as_array()?;
    if a.len() < 3 {
        return None;
    }
    Some([a[0].as_f64()?, a[1].as_f64()?, a[2].as_f64()?])
}

/// `joint_sets` 的返回值：`(模拟的关节节点, 尾节点, 关节 → 链上的下一节)`。
pub fn joint_sets(spring_ext: &Value) -> (HashSet<usize>, HashSet<usize>, BTreeMap<usize, usize>) {
    let mut sim: HashSet<usize> = HashSet::new();
    let mut tails: HashSet<usize> = HashSet::new();
    let mut nxt: BTreeMap<usize, usize> = BTreeMap::new();
    let springs = arr(spring_ext, "springs");
    for sp in springs {
        let joints = arr(sp, "joints");
        if joints.is_empty() {
            continue;
        }
        let nodes: Vec<usize> = joints.iter().map(|j| node_of(&j["node"])).collect();
        for &n in &nodes[..nodes.len() - 1] {
            sim.insert(n);
        }
        tails.insert(*nodes.last().unwrap());
        for pair in nodes.windows(2) {
            nxt.insert(pair[0], pair[1]);
        }
    }
    (sim, tails, nxt)
}

/// 从 `x` 向上找最近的模拟关节祖先（不含 `x` 自身）；遇到环会停。
pub fn sim_ancestor<F>(parent_of: F, sim: &HashSet<usize>, x: usize) -> Option<usize>
where
    F: Fn(usize) -> Option<usize>,
{
    let mut p = parent_of(x);
    let mut seen: HashSet<usize> = HashSet::new();
    while let Some(pi) = p {
        if sim.contains(&pi) {
            return Some(pi);
        }
        if !seen.insert(pi) {
            break;
        }
        p = parent_of(pi);
    }
    None
}

/// 组根子树里不是摆动关节的节点：权重并到最近的摆动关节、子节点改挂过去。返回新的 `vweights`。
///
/// 在 `_prune_nodes` 之前调用（节点号是 `tree` 的）。`keep_nodes`：不动的节点（humanoid 骨）。
pub fn fold(
    tree: &mut NodeTree,
    bones: &[Bone],
    vweights: &VertexWeights,
    spring_ext: &mut Value,
    keep_nodes: &[usize],
    log: &mut Logger,
) -> VertexWeights {
    let par: Vec<Option<usize>> = tree.parent.clone();
    let mut kids: Vec<Vec<usize>> = vec![Vec::new(); par.len()];
    for (i, p) in par.iter().enumerate() {
        if let Some(pi) = p {
            kids[*pi].push(i);
        }
    }
    let mut bone_of: HashMap<usize, usize> = HashMap::new();
    for b in 0..bones.len() {
        if let Some(n) = tree.bone_node(b) {
            bone_of.entry(n).or_insert(b);
        }
    }
    let (sim, _, _) = joint_sets(spring_ext);
    let mut keep_set: HashSet<usize> = keep_nodes.iter().copied().collect();
    if let Some(springs) = spring_ext.get("springs").and_then(Value::as_array) {
        for sp in springs {
            if let Some(c) = sp.get("center").and_then(Value::as_u64) {
                keep_set.insert(c as usize);
            }
        }
    }
    // 1.0 按碰撞掩码切链时会在切分边界生成与下游首节点重合的虚拟尾节点；0.x 会将同链合并成一组，
    // 这里把该虚拟尾节点回指到重合的真实子关节，随后由上层清理，避免 0.x 出现多余死分支。
    if let Some(springs) = spring_ext.get_mut("springs").and_then(Value::as_array_mut) {
        for sp in springs.iter_mut() {
            let Some(joints) = sp.get_mut("joints").and_then(Value::as_array_mut) else {
                continue;
            };
            let Some(last) = joints.last() else {
                continue;
            };
            let t = node_of(&last["node"]);
            if t < par.len()
                && !sim.contains(&t)
                && !bone_of.contains_key(&t)
                && !keep_set.contains(&t)
                && kids[t].is_empty()
            {
                if let Some(p) = par[t] {
                    if sim.contains(&p) {
                        let sib = kids[p].iter().copied().find(|&c| {
                            c != t && sim.contains(&c) && dist3(tree.wpos[t], tree.wpos[c]) < 1e-5
                        });
                        if let Some(sib) = sib {
                            if let Some(last_mut) = joints.last_mut() {
                                last_mut["node"] = json!(sib as u64);
                            }
                        }
                    }
                }
            }
        }
    }
    let (sim, tails, _) = joint_sets(spring_ext);
    let up = |x: usize| -> Option<usize> { par.get(x).copied().flatten() };
    let mut roots: Vec<usize> = Vec::new();
    for sp in arr(spring_ext, "springs") {
        let js = arr(sp, "joints");
        if let Some(first) = js.first() {
            roots.push(node_of(&first["node"]));
        }
    }
    let tops: Vec<usize> = roots
        .into_iter()
        .filter(|&r| sim_ancestor(&up, &sim, r).is_none())
        .collect();
    let mut sub: HashSet<usize> = HashSet::new();
    let mut stack: Vec<usize> = tops;
    while let Some(x) = stack.pop() {
        if sub.insert(x) {
            stack.extend(kids[x].iter().copied());
        }
    }
    let mut target: BTreeMap<usize, usize> = BTreeMap::new();
    for x in sub.iter().copied() {
        if sim.contains(&x) || keep_set.contains(&x) {
            continue;
        }
        if let Some(a) = sim_ancestor(&up, &sim, x) {
            target.insert(x, a);
        }
    }
    let remove: HashSet<usize> = target
        .keys()
        .copied()
        .filter(|x| !tails.contains(x))
        .collect();

    let mut bmap: BTreeMap<usize, usize> = BTreeMap::new();
    for b in 0..bones.len() {
        let n = tree.bone_node(b);
        if let Some(n) = n {
            if let Some(&t) = target.get(&n) {
                if let Some(&tb) = bone_of.get(&t) {
                    bmap.insert(b, tb);
                }
            }
        }
    }
    let mut out: VertexWeights = Vec::with_capacity(vweights.len());
    let mut n_verts = 0usize;
    for wl in vweights {
        if !wl.iter().any(|(b, w)| bmap.contains_key(b) && *w > 0.0) {
            out.push(wl.clone());
            continue;
        }
        n_verts += 1;
        let mut acc: Vec<(usize, f64)> = Vec::new();
        for &(b, w) in wl {
            let b2 = bmap.get(&b).copied().unwrap_or(b);
            if let Some(e) = acc.iter_mut().find(|(k, _)| *k == b2) {
                e.1 += w;
            } else {
                acc.push((b2, w));
            }
        }
        // 稳定排序：权重相同的项保持原权重表中的出现顺序（对应 Python 的 sorted）。
        acc.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal));
        out.push(acc);
    }

    for x in 0..par.len() {
        if let Some(p) = par[x] {
            if remove.contains(&p) && !remove.contains(&x) {
                if let Some(&t) = target.get(&p) {
                    tree.set_parent(x, Some(t));
                }
            }
        }
    }
    if let Some(cols) = spring_ext
        .get_mut("colliders")
        .and_then(Value::as_array_mut)
    {
        for c in cols.iter_mut() {
            let old = node_of(&c["node"]);
            if !remove.contains(&old) {
                continue;
            }
            let Some(&a) = target.get(&old) else {
                continue;
            };
            let d = [
                tree.wpos[old][0] - tree.wpos[a][0],
                tree.wpos[old][1] - tree.wpos[a][1],
                tree.wpos[old][2] - tree.wpos[a][2],
            ];
            if let Some(obj) = c.as_object_mut() {
                if let Some(shape) = obj.get_mut("shape").and_then(Value::as_object_mut) {
                    for sv in shape.values_mut() {
                        if let Some(v) = sv.as_object_mut() {
                            for field in ["offset", "tail"] {
                                if let Some(oldv) = v.get(field).cloned() {
                                    if let Some(p) = vec3_from_value(&oldv) {
                                        v.insert(
                                            field.to_string(),
                                            json!([p[0] + d[0], p[1] + d[1], p[2] + d[2]]),
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
                obj.insert("node".to_string(), json!(a as u64));
            }
        }
    }
    if log.enabled() && (!remove.is_empty() || !bmap.is_empty()) {
        log.log(
            format!(
                "SpringBone（0.x）：{} 根随关节刚性转动的骨（中间节、链末端的配饰）权重并到关节上（{} 个顶点），0.x 会让组里所有子骨都摆动",
                bmap.len(),
                n_verts
            ),
            None,
        );
    }
    out
}

/// 每个关节的下一节放到 `children[0]`：0.x 按第一个子节点定这一节的方向。
pub fn order_children(nodes: &mut [Value], spring_ext: &Value) {
    let (_, _, nxt) = joint_sets(spring_ext);
    for (a, b) in nxt {
        if a >= nodes.len() {
            continue;
        }
        let Some(obj) = nodes[a].as_object_mut() else {
            continue;
        };
        let Some(ch) = obj.get_mut("children").and_then(Value::as_array_mut) else {
            continue;
        };
        let Some(idx) = ch
            .iter()
            .position(|v| v.as_u64().map(|x| x as usize) == Some(b))
        else {
            continue;
        };
        if idx > 0 {
            let val = ch.remove(idx);
            ch.insert(0, val);
        }
    }
}

fn get_world_pos(
    i: usize,
    nodes: &[Value],
    parent: &HashMap<usize, usize>,
    memo: &mut HashMap<usize, [f64; 3]>,
) -> [f64; 3] {
    if let Some(&p) = memo.get(&i) {
        return p;
    }
    let t = nodes
        .get(i)
        .and_then(|nd| nd.get("translation"))
        .and_then(vec3_from_value)
        .unwrap_or([0.0, 0.0, 0.0]);
    let p = match parent.get(&i) {
        None => t,
        Some(&pi) => {
            let pp = get_world_pos(pi, nodes, parent, memo);
            [pp[0] + t[0], pp[1] + t[1], pp[2] + t[2]]
        }
    };
    memo.insert(i, p);
    p
}

/// 读取 gLTF 节点的世界坐标与父节点表。
///
/// Python 版返回 `(pos 闭包, parent)`；Rust 版直接返回已算好的位置表。
pub fn world(nodes: &[Value]) -> (HashMap<usize, [f64; 3]>, HashMap<usize, usize>) {
    let mut parent: HashMap<usize, usize> = HashMap::new();
    for (i, nd) in nodes.iter().enumerate() {
        if let Some(ch) = nd.get("children").and_then(Value::as_array) {
            for c in ch {
                if let Some(ci) = c.as_u64() {
                    parent.insert(ci as usize, i);
                }
            }
        }
    }
    let mut memo: HashMap<usize, [f64; 3]> = HashMap::new();
    for i in 0..nodes.len() {
        let _ = get_world_pos(i, nodes, &parent, &mut memo);
    }
    (memo, parent)
}

/// 1.0 的碰撞形状 → `[(offset, radius)]`（glTF 局部坐标）。胶囊沿轴线每隔一个半径放一个球。
pub fn spheres(shape: &Value) -> Vec<([f64; 3], f64)> {
    if let Some(s) = shape.get("sphere") {
        let offset = s
            .get("offset")
            .and_then(vec3_from_value)
            .unwrap_or([0.0, 0.0, 0.0]);
        let radius = s.get("radius").and_then(Value::as_f64).unwrap_or(0.0);
        return vec![(offset, radius)];
    }
    let c = &shape["capsule"];
    let a = c
        .get("offset")
        .and_then(vec3_from_value)
        .expect("胶囊碰撞体缺少 offset");
    let b = c
        .get("tail")
        .and_then(vec3_from_value)
        .expect("胶囊碰撞体缺少 tail");
    let r = c.get("radius").and_then(Value::as_f64).unwrap_or(0.0);
    let n = ((dist3(a, b) / r.max(1e-4)).ceil() as i64 + 1).max(2) as usize;
    let mut out = Vec::with_capacity(n);
    let denom = (n - 1) as f64;
    for i in 0..n {
        let fi = i as f64;
        let point = [
            a[0] + (b[0] - a[0]) * fi / denom,
            a[1] + (b[1] - a[1]) * fi / denom,
            a[2] + (b[2] - a[2]) * fi / denom,
        ];
        out.push((point, r));
    }
    out
}

/// glTF → 0.x 的 `{x, y, z}`（Unity 坐标：Z 取反）。
///
/// Python 的 `round(v, 6)` 输出浮点数，`z` 为零时显式归一为 `0.0`（避免 `-0.0`）。
pub fn v3(v: [f64; 3]) -> Value {
    let x = py_round(v[0], 6);
    let y = py_round(v[1], 6);
    let zr = py_round(-v[2], 6);
    let z = if zr == 0.0 { 0.0 } else { zr };
    let mut m = Map::new();
    m.insert("x".to_string(), json!(x));
    m.insert("y".to_string(), json!(y));
    m.insert("z".to_string(), json!(z));
    Value::Object(m)
}

fn median_of(js: &[&Value], key: &str, default: f64) -> f64 {
    let mut vals: Vec<f64> = js
        .iter()
        .map(|j| j.get(key).and_then(Value::as_f64).unwrap_or(default))
        .collect();
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let n = vals.len();
    if n == 0 {
        return f64::NAN;
    }
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        (vals[n / 2 - 1] + vals[n / 2]) / 2.0
    }
}

/// 1.0 的 VRMC_springBone（节点号已是最终的）→ 0.x 的 secondaryAnimation。
///
/// `center`：默认 center（`None` 即输出 `-1`）；`root_node`：center 为 `"root"` 时要替换成
/// 的根节点号（`None` 时退回 `center`）。
pub fn to_secondary(
    spring_ext: &Value,
    nodes: &[Value],
    center: Option<usize>,
    log: &mut Logger,
    root_node: Option<usize>,
) -> Value {
    let (pos, parent) = world(nodes);
    let (sim, _, _) = joint_sets(spring_ext);
    let empty: Vec<Value> = Vec::new();
    let cols: &Vec<Value> = spring_ext
        .get("colliders")
        .and_then(Value::as_array)
        .unwrap_or(&empty);
    let cgs: &Vec<Value> = spring_ext
        .get("colliderGroups")
        .and_then(Value::as_array)
        .unwrap_or(&empty);
    let sph: Vec<Vec<([f64; 3], f64)>> = cols.iter().map(|c| spheres(&c["shape"])).collect();
    let springs: &Vec<Value> = arr(spring_ext, "springs");

    let mut groups: Vec<(usize, Vec<usize>)> = Vec::new();
    let mut group_idx: HashMap<usize, usize> = HashMap::new();
    for (si, sp) in springs.iter().enumerate() {
        let joints = arr(sp, "joints");
        if joints.is_empty() {
            continue;
        }
        let mut t = node_of(&joints[0]["node"]);
        loop {
            match sim_ancestor(|x| parent.get(&x).copied(), &sim, t) {
                Some(a) => t = a,
                None => break,
            }
        }
        if let Some(&gi) = group_idx.get(&t) {
            groups[gi].1.push(si);
        } else {
            let gi = groups.len();
            group_idx.insert(t, gi);
            groups.push((t, vec![si]));
        }
    }

    let mut v0_groups: Vec<Value> = Vec::new();
    let mut v0_key: HashMap<(usize, Option<u64>), usize> = HashMap::new();
    let mut collider_group = |ci: usize, radius: Option<f64>| -> usize {
        let rounded = radius.map(|r| py_round(r, 5));
        let key = (ci, rounded.map(|r| r.to_bits()));
        if let Some(&idx) = v0_key.get(&key) {
            return idx;
        }
        let idx = v0_groups.len();
        v0_key.insert(key, idx);
        let mut colliders: Vec<Value> = Vec::with_capacity(sph[ci].len());
        for &(o, r) in &sph[ci] {
            let rr = rounded.unwrap_or(r);
            let mut cm = Map::new();
            cm.insert("offset".to_string(), v3(o));
            cm.insert("radius".to_string(), json!(py_round(rr, 5)));
            colliders.push(Value::Object(cm));
        }
        let mut gm = Map::new();
        gm.insert("node".to_string(), cols[ci]["node"].clone());
        gm.insert("colliders".to_string(), Value::Array(colliders));
        v0_groups.push(Value::Object(gm));
        idx
    };
    let clearance = |p: [f64; 3], ci: usize| -> f64 {
        let ni = node_of(&cols[ci]["node"]);
        let base = pos[&ni];
        let mut best = f64::INFINITY;
        for &(o, r) in &sph[ci] {
            best = best.min(dist3(p, [base[0] + o[0], base[1] + o[1], base[2] + o[2]]) - r);
        }
        best
    };

    let mut bone_groups: Vec<Value> = Vec::new();
    let mut n_shrunk = 0usize;
    let mut n_dropped = 0usize;
    for &(top, ref sps) in &groups {
        let mut js: Vec<&Value> = Vec::new();
        let mut tips: Vec<[f64; 3]> = Vec::new();
        for &si in sps {
            let sp = &springs[si];
            let joints = arr(sp, "joints");
            for j in &joints[..joints.len() - 1] {
                js.push(j);
            }
            for j in &joints[1..] {
                tips.push(pos[&node_of(&j["node"])]);
            }
        }
        let hit = median_of(&js, "hitRadius", 0.0);
        // 分叉链并进来以后整组只能共用一套碰撞体：按关节数多数决定。
        let mut votes: HashMap<usize, usize> = HashMap::new();
        for &si in sps {
            let sp = &springs[si];
            let mut seen: HashSet<usize> = HashSet::new();
            if let Some(gs) = sp.get("colliderGroups").and_then(Value::as_array) {
                for g in gs {
                    let gi = node_of(g);
                    if let Some(list) = cgs
                        .get(gi)
                        .and_then(|v| v.get("colliders"))
                        .and_then(Value::as_array)
                    {
                        for c in list {
                            if let Some(ci) = c.as_u64() {
                                seen.insert(ci as usize);
                            }
                        }
                    }
                }
            }
            let extra = arr(sp, "joints").len() - 1;
            for ci in seen {
                *votes.entry(ci).or_insert(0) += extra;
            }
        }
        let mut ids: Vec<usize> = Vec::new();
        let mut vote_keys: Vec<usize> = votes.keys().copied().collect();
        vote_keys.sort_unstable();
        for ci in vote_keys {
            if votes[&ci] * 2 < js.len() {
                continue;
            }
            let need = hit / 0.9;
            let mut gap = f64::INFINITY;
            for p in &tips {
                gap = gap.min(clearance(*p, ci));
            }
            if gap >= need {
                ids.push(collider_group(ci, None));
                continue;
            }
            let r0 = sph[ci][0].1;
            let r1 = r0 - (need - gap);
            if r1 >= 0.01f64.max(r0 * 0.4) {
                ids.push(collider_group(ci, Some(r1)));
                n_shrunk += 1;
            } else {
                n_dropped += 1;
            }
        }
        let gd = js[0]
            .get("gravityDir")
            .and_then(vec3_from_value)
            .unwrap_or([0.0, -1.0, 0.0]);
        let top_sp_i = sps
            .iter()
            .copied()
            .find(|&si| {
                arr(&springs[si], "joints")
                    .first()
                    .map(|j| node_of(&j["node"]) == top)
                    .unwrap_or(false)
            })
            .unwrap_or(sps[0]);
        let mut sp_center: Option<&Value> =
            springs[top_sp_i].get("center").filter(|v| !v.is_null());
        if sp_center.is_none() {
            sp_center = None;
            for &si in sps {
                if let Some(obj) = springs[si].as_object() {
                    if obj.contains_key("center") {
                        sp_center = obj.get("center").filter(|v| !v.is_null());
                        break;
                    }
                }
            }
        }
        let grp_center: Option<usize> = match sp_center {
            Some(Value::String(s)) if s == "root" => root_node.or(center),
            Some(Value::Number(n)) if n.as_u64().is_some() => Some(n.as_u64().unwrap() as usize),
            _ => center,
        };
        let center_value = grp_center.map(|n| json!(n as u64)).unwrap_or(json!(-1));
        let comment = {
            let nm = springs[sps[0]]
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("");
            if nm.is_empty() {
                format!("spring{}", bone_groups.len())
            } else {
                nm.to_string()
            }
        };
        let mut bm = Map::new();
        bm.insert("comment".to_string(), json!(comment));
        bm.insert(
            "stiffiness".to_string(),
            json!(py_round(median_of(&js, "stiffness", 1.0), 4)),
        );
        bm.insert(
            "gravityPower".to_string(),
            json!(py_round(median_of(&js, "gravityPower", 0.0), 4)),
        );
        bm.insert("gravityDir".to_string(), v3(gd));
        bm.insert(
            "dragForce".to_string(),
            json!(py_round(median_of(&js, "dragForce", 0.5), 4)),
        );
        bm.insert("center".to_string(), center_value);
        bm.insert("hitRadius".to_string(), json!(py_round(hit, 5)));
        bm.insert("bones".to_string(), json!([top as u64]));
        let mut cg_ids = ids.clone();
        cg_ids.sort_unstable();
        cg_ids.dedup();
        bm.insert(
            "colliderGroups".to_string(),
            Value::Array(cg_ids.into_iter().map(|x| json!(x as u64)).collect()),
        );
        bone_groups.push(Value::Object(bm));
    }
    drop(collider_group);

    if log.enabled() {
        let n_nested = springs.len() - groups.len();
        let n_balls: usize = v0_groups
            .iter()
            .map(|g| {
                g.get("colliders")
                    .and_then(Value::as_array)
                    .map(|a| a.len())
                    .unwrap_or(0)
            })
            .sum();
        let nested = if n_nested > 0 {
            format!("（{} 条分叉链并入上层链的组）", n_nested)
        } else {
            String::new()
        };
        log.log(
            format!(
                "SpringBone（0.x）：{} 条链 → {} 个摆动组{} · 碰撞组 {}（胶囊换成 {} 个球）",
                springs.len(),
                bone_groups.len(),
                nested,
                v0_groups.len(),
                n_balls
            ),
            None,
        );
        if n_shrunk > 0 || n_dropped > 0 {
            log.log(
                format!(
                    "SpringBone（0.x）：每组只有一个碰撞半径，静止时会重叠的碰撞体缩小 {} 处、取消 {} 处",
                    n_shrunk, n_dropped
                ),
                None,
            );
        }
    }
    let mut out = Map::new();
    out.insert("boneGroups".to_string(), Value::Array(bone_groups));
    out.insert("colliderGroups".to_string(), Value::Array(v0_groups));
    Value::Object(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::skeleton::BoneState;
    use vrmify_formats::model::Tail;

    fn bone(name: &str, parent: i32, pos: [f64; 3]) -> Bone {
        Bone {
            name: name.to_string(),
            name_en: String::new(),
            pos: [pos[0] as f32, pos[1] as f32, pos[2] as f32],
            parent,
            layer: 0,
            flag: 0,
            tail_kind: 0,
            tail: Tail::Offset([0.0, 0.0, 0.0]),
            inherit_rot: None,
            inherit_mov: None,
            fixed_axis: None,
            local_axis: None,
            external: None,
            ik: None,
        }
    }

    fn make_tree(bones: &[Bone]) -> NodeTree {
        let parents: Vec<i32> = bones.iter().map(|b| b.parent).collect();
        let order: Vec<usize> = (0..bones.len()).collect();
        let bs = BoneState {
            parents,
            alias: BTreeMap::new(),
            required: Vec::new(),
            human_b: [("hips".to_string(), 0usize)].into_iter().collect(),
            order: order.clone(),
            remap: order,
            ik_follow: BTreeMap::new(),
            full_grant_follow: BTreeMap::new(),
        };
        let bpos: Vec<[f64; 3]> = bones
            .iter()
            .map(|b| [b.pos[0] as f64, b.pos[1] as f64, b.pos[2] as f64])
            .collect();
        NodeTree::new(bones, &bs, &bpos, |p| p)
    }

    #[test]
    fn 胶囊转球串与形状输出() {
        let nodes = vec![
            json!({"name": "root", "translation": [0, 0, 0], "children": [1, 3]}),
            json!({"name": "a", "translation": [0, 1, 0], "children": [2]}),
            json!({"name": "b", "translation": [0, -0.2, 0]}),
            json!({"name": "leg", "translation": [0.1, 0.5, 0]}),
        ];
        let j = json!({
            "stiffness": 1.0, "gravityPower": 0.0,
            "dragForce": 0.4, "hitRadius": 0.05
        });
        let mut j0 = j.clone();
        j0["node"] = json!(1);
        let mut j1 = j.clone();
        j1["node"] = json!(2);
        let ext = json!({
            "springs": [{"name": "s", "joints": [j0, j1], "colliderGroups": [0]}],
            "colliders": [
                {"node": 3, "shape": {"capsule": {
                    "offset": [0, 0, 0.1], "tail": [0, 0.2, 0.1], "radius": 0.05
                }}},
                {"node": 0, "shape": {"sphere": {
                    "offset": [0, 0.8, 0], "radius": 0.08
                }}}
            ],
            "colliderGroups": [{"colliders": [0, 1]}]
        });
        let mut log = Logger::none();
        let sa = to_secondary(&ext, &nodes, Some(0), &mut log, None);
        let caps = sa["colliderGroups"].as_array().unwrap();
        assert_eq!(caps.len(), 1);
        let cap = caps[0]["colliders"].as_array().unwrap();
        assert_eq!(cap.len(), 5);
        let zs: Vec<f64> = cap
            .iter()
            .map(|c| c["offset"]["z"].as_f64().unwrap())
            .collect();
        assert_eq!(zs, vec![-0.1; 5]);
        let ys: Vec<f64> = cap
            .iter()
            .map(|c| c["offset"]["y"].as_f64().unwrap())
            .collect();
        assert_eq!(ys, vec![0.0, 0.05, 0.1, 0.15, 0.2]);
        let grp = &sa["boneGroups"][0];
        assert_eq!(grp["bones"], json!([1]));
        assert_eq!(grp["colliderGroups"], json!([0]));
        assert_eq!(grp["center"], json!(0));
        assert_eq!(grp["stiffiness"], json!(1.0));
        assert_eq!(
            grp["gravityDir"],
            json!({"x": 0.0, "y": -1.0, "z": 0.0})
        );
    }

    #[test]
    fn 折叠刚性随动骨并改挂碰撞体() {
        let bones = vec![
            bone("hips", -1, [0.0, 0.0, 0.0]),
            bone("hairA", 0, [0.0, 1.0, 0.0]),
            bone("rigid", 1, [0.0, 0.9, 0.0]),
            bone("hairB", 2, [0.0, 0.8, 0.0]),
            bone("tail", 3, [0.0, 0.5, 0.0]),
        ];
        let mut tree = make_tree(&bones);
        let vweights: VertexWeights = vec![
            vec![(2usize, 1.0)],
            vec![(0usize, 1.0)],
        ];
        let mut ext = json!({
            "springs": [{"name": "s", "joints": [
                {"node": 1}, {"node": 3}, {"node": 4}
            ]}],
            "colliders": [{"node": 2, "shape": {"sphere": {
                "offset": [0.0, 0.1, 0.0], "radius": 0.1
            }}}],
            "colliderGroups": []
        });
        let out = fold(
            &mut tree,
            &bones,
            &vweights,
            &mut ext,
            &[0],
            &mut Logger::none(),
        );
        assert_eq!(out[0], vec![(1usize, 1.0)]);
        assert_eq!(out[1], vec![(0usize, 1.0)]);
        assert_eq!(tree.parent[3], Some(1));
        assert_eq!(ext["colliders"][0]["node"], json!(1));
        let off = &ext["colliders"][0]["shape"]["sphere"]["offset"];
        assert!(off[0].as_f64().unwrap().abs() < 1e-6);
        assert!((off[1].as_f64().unwrap() - 0.0).abs() < 1e-6);
        assert!(off[2].as_f64().unwrap().abs() < 1e-6);
    }

    #[test]
    fn 下一节排到第一个子节点() {
        let mut nodes = vec![
            json!({"name": "a", "children": [2, 3, 4]}),
            json!({"name": "b"}),
            json!({"name": "c"}),
            json!({"name": "d"}),
            json!({"name": "e"}),
        ];
        let ext = json!({
            "springs": [{"joints": [
                {"node": 0}, {"node": 3}, {"node": 4}
            ]}]
        });
        order_children(&mut nodes, &ext);
        assert_eq!(nodes[0]["children"], json!([3, 2, 4]));
    }
}
