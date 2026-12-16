//! 仅供开发对照：对给定 PMX 输出材质纯函数与最小 `MaterialBuilder::make` 的结果（JSON 数组到 stdout）。
//!
//! 用法（仓库根目录）：
//! `cargo run -q -p vrmify-core --example materials_dump -- path1.pmx path2.pmx`
//!
//! 与 `tools/rust_parity/check_materials.py` 配合使用，不是运行时的一部分。

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde::Serialize;
use serde_json::Value;
use vrmify_core::logging::Logger;
use vrmify_core::materials::{self, MaterialBuilder, MaterialBuilderOptions, ToonShading};
use vrmify_formats::model::Model;
use vrmify_formats::pmxio;
use vrmify_formats::vrmio::{self, GlbBuilder};

#[derive(Serialize)]
struct PureDump {
    /// `_lin_rgb([0.5, 1.0, 0.0, 0.7])`。
    lin_rgb: Vec<f64>,
    /// `_mmd_color`，输入按 f32 构造（对应 PMX 的单精度字段）。
    mmd_color: [f64; 4],
    /// 共享 toon0 的换算结果。
    toon_shared_0: Option<ToonShading>,
}

#[derive(Serialize)]
struct MakeDump {
    mi: usize,
    material: Value,
    logs: Vec<(Option<String>, String)>,
    alpha_by_uv: usize,
    blend_rank: i32,
    sph_skipped: u32,
    props_0x_len: usize,
}

#[derive(Serialize)]
struct ModelDump {
    path: String,
    m_alpha: Vec<f64>,
    one_sided_layers: BTreeMap<usize, (f64, f64)>,
    dead_alpha0: Vec<usize>,
    pure: PureDump,
    make: Option<MakeDump>,
}

#[derive(Serialize)]
#[serde(untagged)]
enum Entry {
    Ok(Box<ModelDump>),
    Err { path: String, error: String },
}

/// 与 Python `MaterialBuilder._has_tex_path` 一致（没有 `tex_files` 时）。
fn has_tex_path(model: &Model, idx: i32) -> bool {
    if idx < 0 || idx as usize >= model.textures.len() {
        return false;
    }
    !model.textures[idx as usize].trim().is_empty()
}

/// 选一张不涉及贴图加载（不读取图片文件）的材质做最小 `make` 对照，规则与 Python 脚本一致。
fn choose_untextured(model: &Model, dead: &BTreeSet<usize>) -> Option<usize> {
    for (mi, mat) in model.materials.iter().enumerate() {
        if dead.contains(&mi) {
            continue;
        }
        if has_tex_path(model, mat.tex) {
            continue;
        }
        if mat.sph_mode == 2 && has_tex_path(model, mat.sph) {
            continue;
        }
        if mat.toon_flag == 0 && has_tex_path(model, mat.toon) {
            continue;
        }
        return Some(mi);
    }
    None
}

fn dump_pure() -> PureDump {
    let top = [1.0f64; 3];
    let bot = [205.0 / 255.0; 3];
    let mut col: Vec<[f64; 3]> = Vec::with_capacity(32);
    col.extend(std::iter::repeat(top).take(16));
    col.extend(std::iter::repeat(bot).take(16));
    PureDump {
        lin_rgb: materials::lin_rgb(&[0.5, 1.0, 0.0, 0.7]),
        mmd_color: materials::mmd_color([1.0, 0.5, 0.2, 0.7], [0.1, 0.2, 0.3]),
        toon_shared_0: materials::toon_shading(&col),
    }
}

fn dump_model(path: &Path) -> Result<ModelDump, String> {
    let model = pmxio::read_pmx(path).map_err(|e| e.to_string())?;
    let dead = materials::dead_alpha0_materials(&model, &[]);
    let one_sided = materials::one_sided_layers(&model);
    let m_alpha: Vec<f64> = model.materials.iter().map(materials::m_alpha).collect();

    let make = choose_untextured(&model, &dead).map(|mi| {
        let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
        let mut gb = GlbBuilder::new();
        gb.samplers.push(vrmio::default_sampler());
        let mut mb = MaterialBuilder::new(
            &model,
            base_dir,
            &mut gb,
            true,
            &[],
            MaterialBuilderOptions::default(),
        );
        let gi = mb.make(mi, &model.materials[mi]);
        let material = mb.materials[gi as usize].clone();
        let mut logs: Vec<(Option<String>, String)> = Vec::new();
        {
            let mut sink = |msg: &str, tag: Option<&str>| {
                logs.push((tag.map(|s| s.to_string()), msg.to_string()));
            };
            let mut logger = Logger::new(&mut sink);
            mb.log_summary(&mut logger);
        }
        MakeDump {
            mi,
            material,
            logs,
            alpha_by_uv: mb.alpha_by_uv,
            blend_rank: mb.blend_rank,
            sph_skipped: mb.sph_skipped,
            props_0x_len: mb.props_0x.len(),
        }
    });
    Ok(ModelDump {
        path: path.to_string_lossy().to_string(),
        m_alpha,
        one_sided_layers: one_sided,
        dead_alpha0: dead.into_iter().collect(),
        pure: dump_pure(),
        make,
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
