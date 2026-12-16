//! 仅供开发对照：`tools/rust_parity/check_autophys_checks.py` 调用的探针。
//!
//! 三个子命令：
//! * `needed PMX...`：读取真实 PMX，输出每个文件的 `autophys::needed` 结果；
//! * `report 转储.json`：读取 Python 端按 pmx2vrm 流程算出的 `checks.report` 输入，
//!   输出 Rust 端的 `follow` / `odd_bones` / `report` 结果，供脚本逐项比较。
//! * `synth 转储.json`：读取小型无刚体模型，输出 `autophys::synthesize` 的结果。
//!
//! 转储文件由对照脚本生成，只在开发时使用，不参与正式转换流程。

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use vrmify_core::autophys;
use vrmify_core::checks::{self, OddKind};
use vrmify_core::logging::Logger;
use vrmify_core::skeleton::{BoneState, VertexWeights};
use vrmify_formats::model::{Bone, Model, RigidBody, Tail, Vertex};
use vrmify_formats::pmxio;

#[derive(Deserialize)]
struct DumpBone {
    name: String,
    parent: i32,
    #[serde(default)]
    inherit_rot: Option<(i32, f64)>,
}

#[derive(Deserialize)]
struct DumpState {
    parents: Vec<i32>,
    alias: Vec<(usize, usize)>,
    human_b: Vec<(String, usize)>,
}

#[derive(Deserialize)]
struct DumpCase {
    name: String,
    bones: Vec<DumpBone>,
    bs: DumpState,
    raw_weights: VertexWeights,
    vweights: VertexWeights,
    bpos: Vec<[f64; 3]>,
    vpos: Vec<[f64; 3]>,
    scale: f64,
}

#[derive(Serialize)]
struct OddOut {
    slot: String,
    bone: usize,
    reason: &'static str,
    value: Value,
}

#[derive(Serialize)]
struct CaseOut {
    name: String,
    follow: Vec<FollowOut>,
    odd: Vec<OddOut>,
    logs: Vec<(String, Option<String>)>,
}

#[derive(Deserialize)]
struct SynthBone {
    name: String,
    parent: i32,
    pos: [f32; 3],
    #[serde(default)]
    tail_kind: u8,
    #[serde(default)]
    tail: [f32; 3],
}

#[derive(Deserialize)]
struct SynthVertex {
    pos: [f32; 3],
    #[serde(default)]
    wbones: Vec<i32>,
    #[serde(default)]
    wweights: Vec<f32>,
}

#[derive(Deserialize)]
struct SynthCase {
    name: String,
    bones: Vec<SynthBone>,
    vertices: Vec<SynthVertex>,
    parents: Vec<i32>,
    alias: Vec<(usize, usize)>,
    human_b: Vec<(String, usize)>,
}

#[derive(Serialize)]
struct TailOut {
    tail_kind: u8,
    tail: [f32; 3],
}

#[derive(Serialize)]
struct SynthOut {
    name: String,
    count: (usize, usize),
    rigid_bodies: Vec<RigidBody>,
    tails: Vec<TailOut>,
    logs: Vec<(String, Option<String>)>,
}

#[derive(Serialize)]
struct FollowOut {
    count: usize,
    bone: usize,
    slot: String,
    want: f64,
    got: f64,
}

fn to_bone(d: DumpBone) -> Bone {
    Bone {
        name: d.name,
        name_en: String::new(),
        pos: [0.0; 3],
        parent: d.parent,
        layer: 0,
        flag: 0,
        tail_kind: 0,
        tail: Tail::Offset([0.0; 3]),
        inherit_rot: d.inherit_rot.map(|(src, rate)| (src, rate as f32)),
        inherit_mov: None,
        fixed_axis: None,
        local_axis: None,
        external: None,
        ik: None,
    }
}

fn run_case(d: DumpCase) -> CaseOut {
    let bones: Vec<Bone> = d.bones.into_iter().map(to_bone).collect();
    let n = bones.len();
    let parents = d.bs.parents;
    let alias: BTreeMap<usize, usize> = d.bs.alias.into_iter().collect();
    let human_b: BTreeMap<String, usize> = d.bs.human_b.into_iter().collect();
    let bs = BoneState {
        parents,
        alias,
        required: Vec::new(),
        human_b,
        order: (0..n).collect(),
        remap: (0..n).collect(),
        ik_follow: BTreeMap::new(),
        full_grant_follow: BTreeMap::new(),
    };

    let follow = checks::follow(
        &bones,
        &bs,
        &d.raw_weights,
        &d.vweights,
        checks::DEFAULT_FOLLOW_TOL,
    );
    let height = checks::vpos_height(&d.vpos);
    let odd = checks::odd_bones(
        &bs,
        &d.bpos,
        &d.vpos,
        checks::DEFAULT_FAR,
        checks::DEFAULT_SEG,
        checks::DEFAULT_SIDE,
        Some(height),
    );
    let mut logs: Vec<(String, Option<String>)> = Vec::new();
    {
        let mut sink =
            |msg: &str, tag: Option<&str>| logs.push((msg.to_string(), tag.map(str::to_string)));
        let mut log = Logger::new(&mut sink);
        checks::report(
            &bones,
            &bs,
            &d.raw_weights,
            &d.vweights,
            &d.bpos,
            &d.vpos,
            d.scale,
            &mut log,
        );
    }

    CaseOut {
        name: d.name,
        follow: follow
            .into_iter()
            .map(|(count, bone, slot, want, got)| FollowOut {
                count,
                bone,
                slot,
                want,
                got,
            })
            .collect(),
        odd: odd
            .into_iter()
            .map(|o| {
                let (reason, value) = match o.kind {
                    OddKind::Side(v) => ("side", json!(v)),
                    OddKind::Seg(par, v) => ("seg", json!([par, v])),
                    OddKind::Far(v) => ("far", json!(v)),
                };
                OddOut {
                    slot: o.slot,
                    bone: o.bone,
                    reason,
                    value,
                }
            })
            .collect(),
        logs,
    }
}

fn run_synth_case(d: SynthCase) -> SynthOut {
    let mut model = Model::new(&d.name);
    model.bones = d
        .bones
        .into_iter()
        .map(|b| Bone {
            name: b.name,
            name_en: String::new(),
            pos: b.pos,
            parent: b.parent,
            layer: 0,
            flag: 0,
            tail_kind: b.tail_kind,
            tail: Tail::Offset(b.tail),
            inherit_rot: None,
            inherit_mov: None,
            fixed_axis: None,
            local_axis: None,
            external: None,
            ik: None,
        })
        .collect();
    model.vertices = d
        .vertices
        .into_iter()
        .map(|v| Vertex {
            pos: v.pos,
            normal: [0.0, 0.0, 1.0],
            uv: [0.0, 0.0],
            add_uv: Vec::new(),
            wtype: 0,
            wbones: v.wbones,
            wweights: v.wweights,
            sdef: None,
            edge: 0.0,
        })
        .collect();
    let alias: BTreeMap<usize, usize> = d.alias.into_iter().collect();
    let human_b: BTreeMap<String, usize> = d.human_b.into_iter().collect();
    let mut logs: Vec<(String, Option<String>)> = Vec::new();
    let count = {
        let mut sink =
            |msg: &str, tag: Option<&str>| logs.push((msg.to_string(), tag.map(str::to_string)));
        let mut log = Logger::new(&mut sink);
        autophys::synthesize(&mut model, &d.parents, &alias, &human_b, &mut log, None)
    };
    let tails = model
        .bones
        .iter()
        .map(|b| TailOut {
            tail_kind: b.tail_kind,
            tail: match b.tail {
                Tail::Offset(t) => t,
                Tail::Bone(_) => [0.0; 3],
            },
        })
        .collect();
    SynthOut {
        name: d.name,
        count,
        rigid_bodies: model.rigid_bodies,
        tails,
        logs,
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("needed") => {
            let mut results = Vec::new();
            for p in &args[1..] {
                let model = pmxio::read_pmx(Path::new(p)).expect("读取 PMX 失败");
                results.push(json!({"path": p, "needed": autophys::needed(&model)}));
            }
            println!("{}", Value::Array(results));
        }
        Some("report") => {
            let Some(path) = args.get(1) else {
                panic!("report 需要转储 JSON 路径");
            };
            let text = fs::read_to_string(path).expect("读取转储失败");
            let cases: Vec<DumpCase> = serde_json::from_str(&text).expect("解析转储失败");
            let out: Vec<CaseOut> = cases.into_iter().map(run_case).collect();
            println!("{}", serde_json::to_string(&out).expect("序列化结果失败"));
        }
        Some("synth") => {
            let Some(path) = args.get(1) else {
                panic!("synth 需要转储 JSON 路径");
            };
            let text = fs::read_to_string(path).expect("读取转储失败");
            let cases: Vec<SynthCase> = serde_json::from_str(&text).expect("解析转储失败");
            let out: Vec<SynthOut> = cases.into_iter().map(run_synth_case).collect();
            println!("{}", serde_json::to_string(&out).expect("序列化结果失败"));
        }
        _ => {
            eprintln!(
                "用法：autophys_checks_probe needed PMX... | report 转储.json | synth 转储.json"
            );
            std::process::exit(2);
        }
    }
}
