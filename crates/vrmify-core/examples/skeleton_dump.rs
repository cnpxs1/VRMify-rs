//! 仅供开发对照：对给定 PMX 输出 humanoid / skeleton 的移植结果（JSON 数组到 stdout）。
//!
//! 用法（仓库根目录）：
//! `cargo run -q -p vrmify-core --example skeleton_dump -- path1.pmx path2.pmx`
//!
//! 与 `tools/rust_parity/check_skeleton.py` 配合使用，不是运行时的一部分。

use std::collections::{BTreeMap, HashSet};
use std::path::Path;

use serde::Serialize;
use vrmify_core::humanoid;
use vrmify_core::logging::Logger;
use vrmify_core::skeleton;
use vrmify_formats::model::Model;
use vrmify_formats::pmxio;
use vrmify_rules::default_ruleset_ref;

#[derive(Serialize)]
struct ModelDump {
    path: String,
    bone_count: usize,
    weighted: Vec<usize>,
    human_1: BTreeMap<String, usize>,
    human_0: BTreeMap<String, usize>,
    parents: Vec<i32>,
    alias: BTreeMap<usize, usize>,
    human_b: BTreeMap<String, usize>,
    required: Vec<String>,
    order: Vec<usize>,
    remap: Vec<usize>,
    ik_follow: BTreeMap<usize, usize>,
    knee_changed: BTreeMap<usize, usize>,
    full_grant_follow: BTreeMap<usize, usize>,
    parents_after_knee: Vec<i32>,
    order_after_knee: Vec<usize>,
    remap_after_knee: Vec<usize>,
    /// `apply_tpose` 在空顶点表下算出的逐骨 T-pose 全局变换，用于和 Python
    /// `_tpose_globals` 对照（与顶点权重无关）。
    tpose_glob: Option<BTreeMap<usize, ([f64; 9], [f64; 3])>>,
}

#[derive(Serialize)]
#[serde(untagged)]
enum Entry {
    Ok(Box<ModelDump>),
    Err { path: String, error: String },
}

/// 尽量贴近 Python `mesh.vertex_weights(verts, nb, {})` 得到的“有权重骨集合”。
///
/// 只用来给 `prepare_bones` 的 `weighted` 参数提供输入；真实模型都走合法权重分支。
fn weighted_bones(model: &Model) -> HashSet<usize> {
    let nb = model.bones.len();
    let mut out: HashSet<usize> = HashSet::new();
    if nb == 0 {
        return out;
    }
    for v in &model.vertices {
        let wb = &v.wbones;
        let ww = &v.wweights;
        let valid = |b: i32| b >= 0 && (b as usize) < nb;
        match v.wtype {
            0 => {
                let b = wb.first().copied().unwrap_or(-1);
                if valid(b) {
                    out.insert(b as usize);
                } else {
                    out.insert(0);
                }
            }
            1 | 3 => {
                if wb.len() >= 2 && valid(wb[0]) && valid(wb[1]) {
                    let a = wb[0] as usize;
                    let b = wb[1] as usize;
                    let w0 = ww.first().map(|&x| x as f64).unwrap_or(1.0);
                    let wa = if w0 > 0.0 { w0 } else { 0.0 };
                    let mut wb2 = 1.0 - w0;
                    if wb2 <= 0.0 {
                        wb2 = 0.0;
                    }
                    if a == b {
                        out.insert(a);
                    } else if wa + wb2 <= 1e-9 {
                        out.insert(a);
                    } else {
                        if wa > 0.0 {
                            out.insert(a);
                        }
                        if wb2 > 0.0 {
                            out.insert(b);
                        }
                    }
                } else {
                    out.insert(0);
                }
            }
            2 | 4 => {
                if wb.len() >= 4 && ww.len() >= 4 && wb[0..4].iter().all(|&b| valid(b)) {
                    let mut w = [0.0f64; 4];
                    for k in 0..4 {
                        let x = ww[k] as f64;
                        w[k] = if x > 0.0 { x } else { 0.0 };
                    }
                    let sum: f64 = w.iter().sum();
                    if sum <= 1e-9 {
                        out.insert(wb[0] as usize);
                    } else {
                        for k in 0..4 {
                            if w[k] > 0.0 {
                                out.insert(wb[k] as usize);
                            }
                        }
                    }
                } else {
                    out.insert(0);
                }
            }
            _ => {
                out.insert(0);
            }
        }
    }
    out
}

fn dump_model(path: &Path) -> Result<ModelDump, String> {
    let model = pmxio::read_pmx(path).map_err(|e| e.to_string())?;
    let rules = default_ruleset_ref();
    let bones = &model.bones;
    let nb = bones.len();
    let weighted = weighted_bones(&model);
    let empty: BTreeMap<usize, usize> = BTreeMap::new();
    let human_1 = humanoid::map_humanoid(bones, true, &empty, Some(rules));
    let human_0 = humanoid::map_humanoid(bones, false, &empty, Some(rules));
    let mut log = Logger::none();
    let mut bs = skeleton::prepare_bones(bones, true, &mut log, &weighted, Some(rules));
    let parents = bs.parents.clone();
    let alias = bs.alias.clone();
    let human_b = bs.human_b.clone();
    let required = bs.required.clone();
    let order = bs.order.clone();
    let remap = bs.remap.clone();
    let ik_follow = bs.ik_follow.clone();
    let knee_changed =
        skeleton::attach_full_knee_grants(bones, &mut bs, &weighted, &model.rigid_bodies, &mut log);
    let full_grant_follow = bs.full_grant_follow.clone();
    let tpose = skeleton::apply_tpose(
        &[],
        bones,
        &bs,
        &skeleton::VertexWeights::new(),
        true,
        &mut log,
    );
    let tpose_glob = tpose.glob;
    let mut weighted_vec: Vec<usize> = weighted.iter().copied().collect();
    weighted_vec.sort_unstable();
    Ok(ModelDump {
        path: path.to_string_lossy().to_string(),
        bone_count: nb,
        weighted: weighted_vec,
        human_1,
        human_0,
        parents,
        alias,
        human_b,
        required,
        order,
        remap,
        ik_follow,
        knee_changed,
        full_grant_follow,
        parents_after_knee: bs.parents.clone(),
        order_after_knee: bs.order.clone(),
        remap_after_knee: bs.remap.clone(),
        tpose_glob,
    })
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let entries: Vec<Entry> = args
        .iter()
        .map(|arg| {
            let path = Path::new(arg);
            match dump_model(path) {
                Ok(d) => Entry::Ok(Box::new(d)),
                Err(error) => Entry::Err {
                    path: arg.clone(),
                    error,
                },
            }
        })
        .collect();
    serde_json::to_writer(std::io::stdout().lock(), &entries).expect("输出 JSON 失败");
    println!();
}
