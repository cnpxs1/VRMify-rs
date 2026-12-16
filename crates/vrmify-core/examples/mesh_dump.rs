//! 仅供开发对照：对给定 PMX 输出 mesh 权重整理的移植结果（JSON 数组到 stdout）。
//!
//! 用法（仓库根目录）：
//! `cargo run -q -p vrmify-core --example mesh_dump -- path1.pmx path2.pmx`
//!
//! 与 `tools/rust_parity/check_mesh.py` 配合使用，不是运行时的一部分。
//! 导出内容：
//!
//! * `raw_weights`：`mesh.vertex_weights(verts, len(bones), {})`；
//! * `alias`：`prepare_bones` + `attach_full_knee_grants` 之后的付与别名；
//! * `alias_weights`：带别名、复用 raw 作 base 的 `vertex_weights`；
//! * `waist_changes` / `repaired_changes`：`remap_waist_weights`、`repair_face_weights`
//!   相对上一步发生变化的顶点及其完整权重表（未变的顶点不重复导出）；
//! * `mismatches`：`mirror_mismatches(..., min_count=1)` 的全部四元组统计。

use std::collections::{BTreeMap, HashSet};
use std::path::Path;

use serde::Serialize;
use vrmify_core::logging::Logger;
use vrmify_core::mesh;
use vrmify_core::skeleton;
use vrmify_core::skeleton::VertexWeights;
use vrmify_formats::pmxio;
use vrmify_rules::default_ruleset_ref;

#[derive(Serialize)]
struct ModelDump {
    path: String,
    bone_count: usize,
    raw_weights: VertexWeights,
    alias: BTreeMap<usize, usize>,
    alias_weights: VertexWeights,
    waist_changes: Vec<(usize, Vec<(usize, f64)>)>,
    repaired_changes: Vec<(usize, Vec<(usize, f64)>)>,
    /// `(顶点对数, 右侧骨, 右侧部位, 左侧骨, 左侧部位)`，与 Python 返回元组同序。
    mismatches: Vec<(usize, usize, String, usize, String)>,
}

#[derive(Serialize)]
#[serde(untagged)]
enum Entry {
    Ok(Box<ModelDump>),
    Err { path: String, error: String },
}

/// 找出 `new` 相对 `base` 发生变化的顶点，记录新权重表（与 Python oracle 的 `diff_changes` 对应）。
fn diff_changes(base: &VertexWeights, new: &VertexWeights) -> Vec<(usize, Vec<(usize, f64)>)> {
    base.iter()
        .zip(new.iter())
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .map(|(i, (_, b))| (i, b.clone()))
        .collect()
}

fn dump_model(path: &Path) -> Result<ModelDump, String> {
    let model = pmxio::read_pmx(path).map_err(|e| e.to_string())?;
    let bones = &model.bones;
    let nb = bones.len();
    let empty: BTreeMap<usize, usize> = BTreeMap::new();
    let raw_weights = mesh::vertex_weights(&model.vertices, nb, &empty, None);
    let weighted: HashSet<usize> = raw_weights
        .iter()
        .flat_map(|wl| wl.iter().filter(|(_, w)| *w > 0.0).map(|(b, _)| *b))
        .collect();
    let rules = default_ruleset_ref();
    let mut log = Logger::none();
    let mut bs = skeleton::prepare_bones(bones, true, &mut log, &weighted, Some(rules));
    let _ =
        skeleton::attach_full_knee_grants(bones, &mut bs, &weighted, &model.rigid_bodies, &mut log);
    let alias_weights = mesh::vertex_weights(&model.vertices, nb, &bs.alias, Some(&raw_weights));
    let waist_weights = skeleton::remap_waist_weights(bones, &bs, &alias_weights, &mut log);
    let repaired_weights = mesh::repair_face_weights(&model, &bs, &waist_weights, &mut log);
    let mismatches = mesh::mirror_mismatches(
        &model.vertices,
        &raw_weights,
        &repaired_weights,
        &bs.human_b,
        1,
    )
    .into_iter()
    .map(|m| {
        (
            m.pairs,
            m.right_bone,
            m.right_part,
            m.left_bone,
            m.left_part,
        )
    })
    .collect();
    let waist_changes = diff_changes(&alias_weights, &waist_weights);
    let repaired_changes = diff_changes(&waist_weights, &repaired_weights);
    Ok(ModelDump {
        path: path.to_string_lossy().to_string(),
        bone_count: nb,
        raw_weights,
        alias: bs.alias.clone(),
        alias_weights,
        waist_changes,
        repaired_changes,
        mismatches,
    })
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let entries: Vec<Entry> = args
        .iter()
        .map(|arg| {
            let path = Path::new(arg);
            match dump_model(path) {
                Ok(dump) => Entry::Ok(Box::new(dump)),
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
