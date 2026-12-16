//! 仅供开发对照：对给定 PMX 输出 `expressions::_flatten_morphs` 的结果（JSON 到 stdout）。
//!
//! 用法（仓库根目录）：
//! `cargo run -q -p vrmify-core --example expressions_dump -- path1.pmx path2.pmx`
//!
//! 与 `tools/rust_parity/check_expressions.py` 配合使用，不是运行时的一部分。
//! 这里不传 weights / human_b / alias（与 Python 用默认参数调用一致：不做调姿骨骼
//! 表情过滤，遇见骨骼表情时才惰性计算裸权重）。

use serde::Serialize;
use vrmify_core::expressions;
use vrmify_formats::pmxio;

#[derive(Serialize)]
struct FlatDump {
    name: String,
    panel: u8,
    /// 顶点号 → 偏移。
    deltas: Vec<(usize, [f32; 3])>,
    /// `(材质号, 运算, 28 个值, 比率)`。
    ops: Vec<(i32, u8, [f32; 28], f64)>,
    /// 顶点号 → UV 偏移。
    uvs: Vec<(usize, [f32; 2])>,
}

#[derive(Serialize)]
struct ModelDump {
    path: String,
    morphs: Vec<FlatDump>,
}

#[derive(Serialize)]
#[serde(untagged)]
enum Entry {
    Ok(Box<ModelDump>),
    Err { path: String, error: String },
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut out: Vec<Entry> = Vec::new();
    for a in args {
        match pmxio::read_pmx(std::path::Path::new(&a)) {
            Ok(model) => {
                let mut panels: Vec<u8> = Vec::new();
                let flat = expressions::_flatten_morphs(
                    &model.morphs,
                    Some(&model),
                    None,
                    None,
                    None,
                    None,
                    Some(&mut panels),
                    None,
                );
                let mut morphs: Vec<FlatDump> = Vec::new();
                for (k, fm) in flat.iter().enumerate() {
                    morphs.push(FlatDump {
                        name: fm.name.clone(),
                        panel: panels.get(k).copied().unwrap_or(4),
                        deltas: fm.deltas.iter().map(|(&v, &d)| (v, d)).collect(),
                        ops: fm
                            .ops
                            .iter()
                            .map(|o| (o.mat, o.op, o.values, o.rate))
                            .collect(),
                        uvs: fm.uvs.iter().map(|(&v, &d)| (v, d)).collect(),
                    });
                }
                out.push(Entry::Ok(Box::new(ModelDump { path: a, morphs })));
            }
            Err(e) => out.push(Entry::Err {
                path: a,
                error: e.to_string(),
            }),
        }
    }
    println!(
        "{}",
        serde_json::to_string(&out).expect("JSON 序列化不应失败")
    );
}
