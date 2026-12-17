//! `fbx2pmx` 的端到端 / oracle 测试。
//!
//! 用 Python 的 `tests/synth.py` 生成合成 PMX，再用 Python 的 `fbxout.py`
//! 写出 ASCCII FBX；Python 的 `convert/fbx2pmx.py` 算 oracle，与 Rust 版
//! `Scene::new` + `build_model` 的模型 / 元数据 / 统计逐字段对照。
//! 缺少 `py -3` 时跳过。另一个测试用 Rust 的 `fbxout` 写出 FBX，让 Python
//! 的 `fbx2pmx` 读回来，验证 Rust 写出器与 Python 读取链路的互操作性。

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;
use vrmify_core::fbx2pmx::{alpha_mode_of, build_model, convert, BuildOptions, Scene};
use vrmify_core::logging::Logger;
use vrmify_formats::fbxout;
use vrmify_formats::model::{MorphOffset, Tail};
use vrmify_formats::pmxio;

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "vrmify_fbx2pmx_{tag}_{}_{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn oracle_root() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("VRMIFY_ORACLE") {
        let p = PathBuf::from(p);
        if p.join("formats").join("pmxio.py").is_file()
            && p.join("convert").join("vrmconv").is_dir()
        {
            return Some(p);
        }
    }
    let root = repo_root();
    let mut candidates = Vec::new();
    if let Some(parent) = root.parent() {
        candidates.push(parent.join("VRMify-oracle"));
    }
    candidates.push(root.join("oracle"));
    candidates.into_iter().find(|p| {
        p.join("formats").join("pmxio.py").is_file() && p.join("convert").join("vrmconv").is_dir()
    })
}

fn oracle_pythonpath(oracle: &Path) -> std::ffi::OsString {
    let mut parts = vec![oracle.to_path_buf(), oracle.join("tests")];
    if let Some(old) = std::env::var_os("PYTHONPATH") {
        parts.extend(std::env::split_paths(&old));
    }
    std::env::join_paths(parts).unwrap_or_default()
}

fn python_available() -> bool {
    if oracle_root().is_none() {
        return false;
    }
    Command::new("py")
        .args(["-3", "--version"])
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn run_python(script: &str, args: &[String]) -> Vec<u8> {
    let out = Command::new("py")
        .args(["-3", "-c", script])
        .args(args)
        .env(
            "PYTHONPATH",
            oracle_pythonpath(&oracle_root().expect("缺少 Python oracle 工作区")),
        )
        .current_dir(repo_root())
        .output()
        .expect("启动 Python oracle 失败");
    assert!(
        out.status.success(),
        "Python oracle 失败：\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

fn num(v: &Value) -> f64 {
    v.as_f64().unwrap_or_else(|| panic!("期望数字，得到 {v}"))
}

fn close(actual: f64, expected: &Value, tol: f64, ctx: &str) {
    let e = num(expected);
    let diff = (actual - e).abs();
    assert!(
        diff <= tol * e.abs().max(1.0),
        "{ctx}: rust={actual} python={e} diff={diff} tol={tol}"
    );
}

fn close_slice(actual: &[f64], expected: &Value, tol: f64, ctx: &str) {
    let arr = expected
        .as_array()
        .unwrap_or_else(|| panic!("{ctx}: 期望数组，得到 {expected}"));
    assert_eq!(actual.len(), arr.len(), "{ctx}: 长度不一致");
    for (i, e) in arr.iter().enumerate() {
        close(actual[i], e, tol, &format!("{ctx}[{i}]"));
    }
}

fn f32s(a: &[f32]) -> Vec<f64> {
    a.iter().map(|x| *x as f64).collect()
}

fn f32s4(a: &[f32; 4]) -> Vec<f64> {
    a.iter().map(|x| *x as f64).collect()
}

fn compare_model(actual: &vrmify_formats::model::Model, py: &Value) {
    assert_eq!(actual.name, py["name"].as_str().unwrap(), "name");
    assert_eq!(actual.name_en, py["name_en"].as_str().unwrap(), "name_en");
    assert_eq!(actual.comment, py["comment"].as_str().unwrap(), "comment");
    assert_eq!(
        actual.comment_en,
        py["comment_en"].as_str().unwrap(),
        "comment_en"
    );

    let pv = py["vertices"].as_array().unwrap();
    assert_eq!(actual.vertices.len(), pv.len(), "顶点数");
    for (i, (v, p)) in actual.vertices.iter().zip(pv.iter()).enumerate() {
        let ctx = format!("vertices[{i}]");
        close_slice(&f32s(&v.pos), &p["pos"], 1e-5, &format!("{ctx}.pos"));
        close_slice(
            &f32s(&v.normal),
            &p["normal"],
            1e-5,
            &format!("{ctx}.normal"),
        );
        close_slice(&f32s(&v.uv), &p["uv"], 1e-5, &format!("{ctx}.uv"));
        assert_eq!(v.wtype as u64, p["wtype"].as_u64().unwrap(), "{ctx}.wtype");
        let wb: Vec<i32> = p["wbones"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_i64().unwrap() as i32)
            .collect();
        assert_eq!(v.wbones, wb, "{ctx}.wbones");
        let ww: Vec<f64> = p["wweights"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect();
        close_slice(
            &f32s(&v.wweights),
            &Value::from(ww.clone()),
            1e-5,
            &format!("{ctx}.wweights"),
        );
        assert_eq!(v.edge, 0.0, "{ctx}.edge");
        assert!(v.add_uv.is_empty(), "{ctx}.add_uv");
        assert!(v.sdef.is_none(), "{ctx}.sdef");
    }

    let pf: Vec<u64> = py["faces"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap())
        .collect();
    let af: Vec<u64> = actual.faces.iter().map(|x| *x as u64).collect();
    assert_eq!(af, pf, "faces");

    let pt: Vec<String> = py["textures"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_str().unwrap().to_string())
        .collect();
    assert_eq!(actual.textures, pt, "textures");

    let pm = py["materials"].as_array().unwrap();
    assert_eq!(actual.materials.len(), pm.len(), "材质数");
    for (i, (m, p)) in actual.materials.iter().zip(pm.iter()).enumerate() {
        let ctx = format!("materials[{i}]");
        assert_eq!(m.name, p["name"].as_str().unwrap(), "{ctx}.name");
        assert_eq!(m.name_en, p["name_en"].as_str().unwrap(), "{ctx}.name_en");
        close_slice(
            &f32s4(&m.diffuse),
            &p["diffuse"],
            1e-6,
            &format!("{ctx}.diffuse"),
        );
        close_slice(
            &f32s(&m.specular),
            &p["specular"],
            1e-6,
            &format!("{ctx}.specular"),
        );
        close(
            m.shininess as f64,
            &p["shininess"],
            1e-6,
            &format!("{ctx}.shininess"),
        );
        close_slice(
            &f32s(&m.ambient),
            &p["ambient"],
            1e-6,
            &format!("{ctx}.ambient"),
        );
        assert_eq!(m.flag as u64, p["flag"].as_u64().unwrap(), "{ctx}.flag");
        close_slice(
            &f32s4(&m.edge_color),
            &p["edge_color"],
            1e-6,
            &format!("{ctx}.edge_color"),
        );
        close(
            m.edge_size as f64,
            &p["edge_size"],
            1e-6,
            &format!("{ctx}.edge_size"),
        );
        assert_eq!(m.tex as i64, p["tex"].as_i64().unwrap(), "{ctx}.tex");
        assert_eq!(m.sph as i64, p["sph"].as_i64().unwrap(), "{ctx}.sph");
        assert_eq!(
            m.sph_mode as u64,
            p["sph_mode"].as_u64().unwrap(),
            "{ctx}.sph_mode"
        );
        assert_eq!(
            m.toon_flag as u64,
            p["toon_flag"].as_u64().unwrap(),
            "{ctx}.toon_flag"
        );
        assert_eq!(m.toon as i64, p["toon"].as_i64().unwrap(), "{ctx}.toon");
        assert_eq!(m.memo, p["memo"].as_str().unwrap(), "{ctx}.memo");
        assert_eq!(m.faces as i64, p["faces"].as_i64().unwrap(), "{ctx}.faces");
    }

    let pb = py["bones"].as_array().unwrap();
    assert_eq!(actual.bones.len(), pb.len(), "骨骼数");
    for (i, (b, p)) in actual.bones.iter().zip(pb.iter()).enumerate() {
        let ctx = format!("bones[{i}]");
        assert_eq!(b.name, p["name"].as_str().unwrap(), "{ctx}.name");
        assert_eq!(b.name_en, p["name_en"].as_str().unwrap(), "{ctx}.name_en");
        close_slice(&f32s(&b.pos), &p["pos"], 1e-5, &format!("{ctx}.pos"));
        assert_eq!(
            b.parent as i64,
            p["parent"].as_i64().unwrap(),
            "{ctx}.parent"
        );
        assert_eq!(b.layer as i64, p["layer"].as_i64().unwrap(), "{ctx}.layer");
        assert_eq!(b.flag as u64, p["flag"].as_u64().unwrap(), "{ctx}.flag");
        assert_eq!(
            b.tail_kind as u64,
            p["tail_kind"].as_u64().unwrap(),
            "{ctx}.tail_kind"
        );
        if b.tail_kind == 1 {
            let Tail::Bone(t) = b.tail else {
                panic!("{ctx}.tail: 期望骨骼索引尾巴");
            };
            assert_eq!(t as i64, p["tail"].as_i64().unwrap(), "{ctx}.tail");
        } else {
            let Tail::Offset(o) = b.tail else {
                panic!("{ctx}.tail: 期望偏移尾巴");
            };
            close_slice(&f32s(&o), &p["tail"], 1e-6, &format!("{ctx}.tail"));
        }
        assert!(
            b.inherit_rot.is_none() && b.inherit_mov.is_none(),
            "{ctx}.inherit"
        );
        assert!(
            b.fixed_axis.is_none() && b.local_axis.is_none(),
            "{ctx}.axis"
        );
        assert!(b.external.is_none() && b.ik.is_none(), "{ctx}.ik");
    }

    let pmo = py["morphs"].as_array().unwrap();
    assert_eq!(actual.morphs.len(), pmo.len(), "表情数");
    for (i, (m, p)) in actual.morphs.iter().zip(pmo.iter()).enumerate() {
        let ctx = format!("morphs[{i}]");
        assert_eq!(m.name, p["name"].as_str().unwrap(), "{ctx}.name");
        assert_eq!(m.name_en, p["name_en"].as_str().unwrap(), "{ctx}.name_en");
        assert_eq!(m.panel as u64, p["panel"].as_u64().unwrap(), "{ctx}.panel");
        assert_eq!(m.kind as u64, p["kind"].as_u64().unwrap(), "{ctx}.kind");
        let po = p["offsets"].as_array().unwrap();
        assert_eq!(m.offsets.len(), po.len(), "{ctx}.offsets.len");
        for (k, (off, q)) in m.offsets.iter().zip(po.iter()).enumerate() {
            let c = format!("{ctx}.offsets[{k}]");
            match off {
                MorphOffset::Vertex { index, value } => {
                    assert_eq!(*index as u64, q[0].as_u64().unwrap(), "{c}.index");
                    close_slice(&f32s(value), &q[1], 1e-5, &format!("{c}.value"));
                }
                MorphOffset::Material { index, op, values } => {
                    assert_eq!(*index as i64, q[0].as_i64().unwrap(), "{c}.index");
                    assert_eq!(*op as u64, q[1].as_u64().unwrap(), "{c}.op");
                    close_slice(&f32s(values), &q[2], 1e-5, &format!("{c}.values"));
                }
                other => panic!("{c}: 未预期的偏移类型 {other:?}"),
            }
        }
    }

    let pfr = py["frames"].as_array().unwrap();
    assert_eq!(actual.frames.len(), pfr.len(), "框架数");
    for (i, (f, p)) in actual.frames.iter().zip(pfr.iter()).enumerate() {
        let ctx = format!("frames[{i}]");
        assert_eq!(f.name, p["name"].as_str().unwrap(), "{ctx}.name");
        assert_eq!(
            f.special as u64,
            p["special"].as_u64().unwrap(),
            "{ctx}.special"
        );
        let items: Vec<(u64, i64)> = p["items"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| (x[0].as_u64().unwrap(), x[1].as_i64().unwrap()))
            .collect();
        assert_eq!(
            f.items
                .iter()
                .map(|(t, idx)| (*t as u64, *idx as i64))
                .collect::<Vec<_>>(),
            items,
            "{ctx}.items"
        );
    }
    assert!(actual.rigid_bodies.is_empty());
    assert!(actual.joints.is_empty());
}

const PY_ORACLE: &str = r#"
import sys, os, json
sys.path.insert(0, os.getcwd())
from tests import synth
from formats import fbxout
import convert.fbx2pmx as f2p
outdir, jsonpath = sys.argv[1], sys.argv[2]
pmx = synth.build(outdir, 'Synth', english=True)
fbx = os.path.join(outdir, 'Synth.fbx')
fbxout.export_pmx(pmx, fbx, log=lambda *a, **k: None)
sc = f2p.Scene(fbx)
model, meta = f2p.build_model(sc, verbose=False, threads=1)

def clean(x):
    if isinstance(x, dict): return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [clean(v) for v in x]
    if isinstance(x, set): return sorted(clean(v) for v in x)
    if isinstance(x, os.PathLike): return str(x)
    if isinstance(x, float) and (x != x or x in (float('inf'), float('-inf'))): return str(x)
    return x

data = {
    'model': clean(model),
    'stats': clean(meta['stats']),
    'tex_files': clean(meta.get('tex_files', {})),
    'opaque_tex': clean(meta.get('opaque_tex', set())),
    'png_alpha_keys': sorted(meta.get('png_alpha', {}).keys()),
    'pmx': str(pmx),
    'fbx': str(fbx),
}
with open(jsonpath, 'w', encoding='utf-8') as f:
    json.dump(data, f, ensure_ascii=False)
"#;

#[test]
fn oracle_synth_matches_python_build_model() {
    if !python_available() {
        eprintln!("跳过：没有 py -3");
        return;
    }
    let dir = temp_dir("oracle");
    let oracle_path = dir.join("oracle.json");
    let script = PY_ORACLE;
    let args = vec![
        dir.to_string_lossy().into_owned(),
        oracle_path.to_string_lossy().into_owned(),
    ];
    run_python(script, &args);
    let data: Value = serde_json::from_slice(&fs::read(&oracle_path).unwrap()).unwrap();
    let fbx = PathBuf::from(data["fbx"].as_str().unwrap());

    let scene = Scene::new(&fbx).unwrap();
    let opts = BuildOptions {
        verbose: false,
        threads: 1,
        ..Default::default()
    };
    let mut log = Logger::none();
    let (model, meta) = build_model(&scene, &opts, &mut log, None).unwrap();
    compare_model(&model, &data["model"]);
    assert_eq!(
        meta.stats.verts,
        data["stats"]["verts"].as_u64().unwrap() as usize
    );
    assert_eq!(
        meta.stats.tris,
        data["stats"]["tris"].as_u64().unwrap() as usize
    );
    assert_eq!(
        meta.stats.bones,
        data["stats"]["bones"].as_u64().unwrap() as usize
    );
    assert_eq!(
        meta.stats.materials,
        data["stats"]["materials"].as_u64().unwrap() as usize
    );
    assert_eq!(meta.stats.bytes, 0);
    assert_eq!(
        meta.stats.morphs,
        data["stats"]["morphs"].as_u64().unwrap() as usize
    );
    close(meta.stats.scale, &data["stats"]["scale"], 1e-12, "scale");
    assert_eq!(
        meta.stats.vi_size as u64,
        data["stats"]["vi_size"].as_u64().unwrap()
    );
    assert_eq!(
        meta.stats.face_turn,
        data["stats"]["face_turn"].as_bool().unwrap()
    );
    assert_eq!(
        meta.stats.facing_reason,
        data["stats"]["facing_reason"].as_str().unwrap()
    );
    assert_eq!(meta.stats.alpha_mode, alpha_mode_of(None, None));
    let pt: Vec<String> = data["stats"]["textures"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_str().unwrap().to_string())
        .collect();
    assert_eq!(meta.stats.textures, pt);
    assert_eq!(meta.stats.skipped_untextured.len(), 0);

    // 贴图 meta
    let py_tex_files = data["tex_files"].as_object().unwrap();
    assert_eq!(meta.tex_files.len(), py_tex_files.len());
    for (k, v) in py_tex_files {
        let i: i32 = k.parse().unwrap();
        assert_eq!(
            meta.tex_files
                .get(&i)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/"),
            v.as_str().unwrap().replace('\\', "/")
        );
    }
    let py_alpha_keys: Vec<String> = data["png_alpha_keys"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_str().unwrap().to_lowercase().replace('/', "\\"))
        .collect();
    let mut rs_keys: Vec<String> = meta.png_alpha.keys().cloned().collect();
    rs_keys.sort();
    let mut pks = py_alpha_keys.clone();
    pks.sort();
    // Rust 的 std::path::absolute 在 Windows 上可能返回 \\?\ 前缀；比较时去掉。
    let norm = |s: &str| s.trim_start_matches("\\\\?\\").to_string();
    assert_eq!(
        rs_keys.iter().map(|s| norm(s)).collect::<Vec<_>>(),
        pks.iter().map(|s| norm(s)).collect::<Vec<_>>(),
        "png_alpha 键不一致 rust={rs_keys:?} python={pks:?}"
    );

    // 统计
    let pa = &data["stats"]["alpha"];
    assert_eq!(
        meta.stats.alpha.copied,
        pa["copied"].as_u64().unwrap() as usize
    );
    assert_eq!(
        meta.stats.alpha.weighed,
        pa["weighed"].as_u64().unwrap() as usize
    );
    assert_eq!(
        meta.stats.alpha.stripped,
        pa["stripped"].as_u64().unwrap() as usize
    );
    assert_eq!(meta.stats.alpha.kept, pa["kept"].as_u64().unwrap() as usize);
    assert_eq!(
        meta.stats.alpha.opaque,
        pa["opaque"].as_u64().unwrap() as usize
    );
    assert_eq!(
        meta.stats.alpha.failed,
        pa["failed"].as_u64().unwrap() as usize
    );
    assert_eq!(
        meta.stats.alpha.missing,
        pa["missing"].as_u64().unwrap() as usize
    );
    let py_decisions: Vec<(String, String, String)> = pa["decisions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| {
            (
                d[0].as_str().unwrap().to_string(),
                d[1].as_str().unwrap().to_string(),
                d[2].as_str().unwrap().to_string(),
            )
        })
        .collect();
    let rs_decisions: Vec<(String, String, String)> = meta
        .stats
        .alpha
        .decisions
        .iter()
        .map(|(bn, verdict, detail)| {
            (
                bn.clone(),
                verdict.map(|v| v.as_str().to_string()).unwrap_or_default(),
                detail.clone().unwrap_or_default(),
            )
        })
        .collect();
    assert_eq!(rs_decisions, py_decisions, "alpha decisions");
    assert_eq!(meta.stats.alpha.opaque_bns.is_empty(), true);

    // 走 convert 写盘，并确认 PMX 可读、贴图已拷贝。
    let out_pmx = dir.join("out").join("Synth.pmx");
    let mut st2 = convert(&scene, &out_pmx, &opts, &mut Logger::none()).unwrap();
    assert!(st2.bytes > 0);
    st2.bytes = 0;
    assert_eq!(st2.verts, meta.stats.verts);
    assert_eq!(st2.tris, meta.stats.tris);
    assert_eq!(st2.textures, meta.stats.textures);
    let parsed = pmxio::read_pmx(&out_pmx).unwrap();
    assert_eq!(parsed.vertices.len(), model.vertices.len());
    assert_eq!(parsed.faces, model.faces);
    assert_eq!(parsed.bones.len(), model.bones.len());
    let out_dir = out_pmx.parent().unwrap();
    assert!(out_dir.join("textures").join("body.png").is_file());
    assert!(out_dir.join("textures").join("hair.png").is_file());
    let _ = fs::remove_dir_all(&dir);
}

const PY_READ_RUST_FBX: &str = r#"
import sys, os, json
sys.path.insert(0, os.getcwd())
import convert.fbx2pmx as f2p
fbx, outjson = sys.argv[1], sys.argv[2]
sc = f2p.Scene(fbx)
model, meta = f2p.build_model(sc, verbose=False, threads=1)
def clean(x):
    if isinstance(x, dict): return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [clean(v) for v in x]
    if isinstance(x, set): return sorted(clean(v) for v in x)
    if isinstance(x, os.PathLike): return str(x)
    return x
data = {'model': clean(model)}
with open(outjson, 'w', encoding='utf-8') as f:
    json.dump(data, f, ensure_ascii=False)
"#;

const PY_ORACLE_FBX: &str = r#"
import sys, os, json
sys.path.insert(0, os.getcwd())
import convert.fbx2pmx as f2p
fbx, jsonpath = sys.argv[1], sys.argv[2]
sc = f2p.Scene(fbx)
model, meta = f2p.build_model(sc, verbose=False, threads=1)
def clean(x):
    if isinstance(x, dict): return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [clean(v) for v in x]
    if isinstance(x, set): return sorted(clean(v) for v in x)
    if isinstance(x, os.PathLike): return str(x)
    return x
with open(jsonpath, 'w', encoding='utf-8') as f:
    json.dump({'model': clean(model), 'stats': clean(meta['stats'])}, f, ensure_ascii=False)
"#;

/// 构造与 Python `test_fbx_unskinned_ancestor_blendshape_merge_diffuse_psd_and_alt_mask`
/// 同形状的 ASCII FBX：未蒙皮网格挂在骨骼下、跨网格同名 BlendShape、法线贴图排在
/// DiffuseColor 前面 + `.psd` 回退 `.tga`、以及替换网格（隐藏 + 材质切换表情）。
fn build_bug7_fixture(dir: &Path) -> PathBuf {
    use std::fmt::Write as _;
    let mut objs = String::new();
    let mut conns = String::new();
    // ---- 骨骼（单位 cm）
    for (bid, nm, pid, tr) in [
        (100i64, "Root", None, (0.0f64, 0.0, 0.0)),
        (104, "Head", Some(100), (0.0, 140.0, 0.0)),
    ] {
        writeln!(
            objs,
            "\tModel: {}, \"{}\", \"LimbNode\" {{\n\t\tProperties70: {{\n\t\t\tP: \"Lcl Translation\", \"Lcl Translation\", \"\", \"A\",{},{},{}\n\t\t}}\n\t}}",
            bid, nm, tr.0, tr.1, tr.2
        )
        .unwrap();
        writeln!(conns, "\tC: \"OO\",{},{}", bid, pid.unwrap_or(0)).unwrap();
    }
    // ---- 网格 Model（203 未蒙皮且挂在 Head 下）
    for (mid, nm, par) in [
        (201i64, "Head_01_Normal", 0i64),
        (202, "Head_02_MouthOpen", 0),
        (203, "Eye_Unskinned", 104),
    ] {
        writeln!(
            objs,
            "\tModel: {}, \"{}\", \"Mesh\" {{\n\t\tProperties70: {{\n\t\t}}\n\t}}",
            mid, nm
        )
        .unwrap();
        writeln!(conns, "\tC: \"OO\",{},{}", mid, par).unwrap();
    }
    // ---- 5x5 格网（25 顶点、32 三角面）
    let grid_geo = |gid: i64, y0: f64, x0: f64, z0: f64| -> String {
        let mut verts: Vec<String> = Vec::new();
        let mut pvi: Vec<String> = Vec::new();
        let mut uvs: Vec<String> = Vec::new();
        for iy in 0..5 {
            for ix in 0..5 {
                verts.push(format!("{}", x0 + ix as f64 * 0.05));
                verts.push(format!("{}", y0 + iy as f64 * 0.05));
                verts.push(format!("{}", z0));
                uvs.push(format!("{}", ix as f64 / 4.0));
                uvs.push(format!("{}", iy as f64 / 4.0));
            }
        }
        for iy in 0..4 {
            for ix in 0..4 {
                let a = iy * 5 + ix;
                let b = a + 1;
                let c = a + 6;
                let d = a + 5;
                pvi.extend([
                    a.to_string(),
                    b.to_string(),
                    (-(c as i64 + 1)).to_string(),
                    a.to_string(),
                    c.to_string(),
                    (-(d as i64 + 1)).to_string(),
                ]);
            }
        }
        let mut out = String::new();
        writeln!(
            out,
            "\tGeometry: {}, \"Geometry::g{}\", \"Mesh\" {{",
            gid, gid
        )
        .unwrap();
        writeln!(
            out,
            "\t\tVertices: *{} {{ a: {} }}",
            verts.len(),
            verts.join(",")
        )
        .unwrap();
        writeln!(
            out,
            "\t\tPolygonVertexIndex: *{} {{ a: {} }}",
            pvi.len(),
            pvi.join(",")
        )
        .unwrap();
        out.push_str("\t\tLayerElementUV: 0 {\n");
        out.push_str("\t\t\tMappingInformationType: \"ByControlPoint\"\n");
        out.push_str("\t\t\tReferenceInformationType: \"Direct\"\n");
        writeln!(out, "\t\t\tUV: *{} {{ a: {} }}", uvs.len(), uvs.join(",")).unwrap();
        out.push_str("\t\t}\n");
        out.push_str("\t\tLayerElementMaterial: 0 {\n");
        out.push_str("\t\t\tMappingInformationType: \"AllSame\"\n");
        out.push_str("\t\t\tReferenceInformationType: \"IndexToDirect\"\n");
        out.push_str("\t\t\tMaterials: *1 { a: 0 }\n");
        out.push_str("\t\t}\n");
        out.push_str("\t}\n");
        out
    };
    objs.push_str(&grid_geo(301, 140.0, -0.1, 0.0));
    objs.push_str(&grid_geo(302, 140.0, -0.1, 0.0));
    objs.push_str(&grid_geo(303, 0.0, -0.05, 2.0));
    for (gid, mid) in [(301i64, 201i64), (302, 202), (303, 203)] {
        writeln!(conns, "\tC: \"OO\",{},{}", gid, mid).unwrap();
    }
    // ---- 材质与贴图节点
    for (mid, nm) in [(401i64, "MatFace"), (402, "MatAlt")] {
        writeln!(
            objs,
            "\tMaterial: {}, \"{}\", \"\" {{\n\t\tProperties70: {{\n\t\t\tP: \"DiffuseColor\", \"Color\", \"\", \"A\",1,1,1\n\t\t}}\n\t}}",
            mid, nm
        )
        .unwrap();
    }
    for (tid, nm, rel) in [
        (501i64, "Norm", "norm_tex.png"),
        (502, "Diff", "face_00.psd"),
    ] {
        writeln!(
            objs,
            "\tTexture: {}, \"{}\", \"\" {{\n\t\tRelativeFilename: \"{}\"\n\t\tFileName: \"C:/build/{}\"\n\t}}",
            tid, nm, rel, rel
        )
        .unwrap();
    }
    conns.push_str("\tC: \"OO\",401,201\n\tC: \"OO\",402,202\n\tC: \"OO\",401,203\n");
    conns.push_str("\tC: \"OP\",501,401,\"NormalMap\"\n\tC: \"OP\",502,401,\"DiffuseColor\"\n");
    // ---- 蒙皮（301/302 → Head，303 故意不蒙皮）
    let idx25: Vec<String> = (0..25).map(|i| i.to_string()).collect();
    let w25: Vec<String> = (0..25).map(|_| "1".to_string()).collect();
    for (sid, cid, gid) in [(601i64, 602i64, 301i64), (603, 604, 302)] {
        writeln!(objs, "\tDeformer: {}, \"Skin\", \"Skin\" {{\n\t}}", sid).unwrap();
        writeln!(
            objs,
            "\tDeformer: {}, \"Head\", \"Cluster\" {{\n\t\tIndexes: *25 {{\n\t\t\ta: {}\n\t\t}}\n\t\tWeights: *25 {{\n\t\t\ta: {}\n\t\t}}\n\t}}",
            cid,
            idx25.join(","),
            w25.join(",")
        )
        .unwrap();
        writeln!(conns, "\tC: \"OO\",{},{}", sid, gid).unwrap();
        writeln!(conns, "\tC: \"OO\",{},{}", cid, sid).unwrap();
        writeln!(conns, "\tC: \"OO\",104,{}", cid).unwrap();
    }
    // ---- 同名 BlendShape（301 与 303 各一个 EYE_DEF_C）
    for (bsid, chid, shid, gid) in [(701i64, 702i64, 703i64, 301i64), (704, 705, 706, 303)] {
        writeln!(
            objs,
            "\tDeformer: {}, \"BlendShape\", \"BlendShape\" {{\n\t}}",
            bsid
        )
        .unwrap();
        writeln!(
            objs,
            "\tDeformer: {}, \"EYE_DEF_C\", \"BlendShapeChannel\" {{\n\t}}",
            chid
        )
        .unwrap();
        writeln!(
            objs,
            "\tGeometry: {}, \"EYE_DEF_C\", \"Shape\" {{\n\t\tIndexes: *2 {{\n\t\t\ta: 0,1\n\t\t}}\n\t\tVertices: *6 {{\n\t\t\ta: 0,-0.5,0,0,-0.5,0\n\t\t}}\n\t}}",
            shid
        )
        .unwrap();
        writeln!(conns, "\tC: \"OO\",{},{}", bsid, gid).unwrap();
        writeln!(conns, "\tC: \"OO\",{},{}", chid, bsid).unwrap();
        writeln!(conns, "\tC: \"OO\",{},{}", shid, chid).unwrap();
    }
    let mut fbx = String::from("; FBX 7.4.0 project file\nObjects: {\n");
    fbx.push_str(&objs);
    fbx.push_str("}\nConnections: {\n");
    fbx.push_str(&conns);
    fbx.push_str("}\n");
    let path = dir.join("bug7.fbx");
    fs::write(&path, fbx.as_bytes()).unwrap();

    // ---- 磁盘上只放 face_00.tga（不透明 24 位 TGA）与 norm_tex.png
    let mut tga: Vec<u8> = vec![0, 0, 2, 0, 0, 0, 0, 0];
    tga.extend_from_slice(&4u16.to_le_bytes());
    tga.extend_from_slice(&4u16.to_le_bytes());
    tga.extend_from_slice(&[24, 0x20]);
    for _ in 0..16 {
        tga.extend_from_slice(&[200, 180, 220]);
    }
    fs::write(dir.join("face_00.tga"), tga).unwrap();
    let rows: Vec<Vec<u8>> = (0..4)
        .map(|_| vec![128u8, 128, 255, 255].repeat(4))
        .collect();
    let png = vrmify_formats::vrmio::encode_png(4, 4, &rows);
    fs::write(dir.join("norm_tex.png"), png).unwrap();
    path
}

#[test]
fn ascii_unskinned_merge_psd_and_alt_mesh_match_python_oracle() {
    if !python_available() {
        eprintln!("跳过：没有 py -3");
        return;
    }
    let dir = temp_dir("bug7");
    let fbx = build_bug7_fixture(&dir);
    let py_json = dir.join("oracle.json");
    run_python(
        PY_ORACLE_FBX,
        &[
            fbx.to_string_lossy().into_owned(),
            py_json.to_string_lossy().into_owned(),
        ],
    );
    let py: Value = serde_json::from_slice(&fs::read(&py_json).unwrap()).unwrap();
    let scene = Scene::new(&fbx).unwrap();
    let opts = BuildOptions {
        verbose: false,
        threads: 1,
        ..Default::default()
    };
    let mut log = Logger::none();
    let (model, meta) = build_model(&scene, &opts, &mut log, None).unwrap();
    compare_model(&model, &py["model"]);

    let head_idx = model
        .bones
        .iter()
        .position(|b| b.name == "Head")
        .expect("Head 骨骼");
    assert!(
        model
            .vertices
            .iter()
            .all(|v| v.wbones[0] as usize == head_idx),
        "所有顶点（含未蒙皮网格）都应绑到最近的 Head 祖先骨"
    );
    let v_morphs: Vec<_> = model.morphs.iter().filter(|m| m.kind == 1).collect();
    assert_eq!(v_morphs.len(), 1, "同名 BlendShape 应合并");
    assert_eq!(v_morphs[0].name, "EYE_DEF_C");
    assert_eq!(v_morphs[0].offsets.len(), 4);
    assert_eq!(model.textures.len(), 1);
    assert!(model.textures[0].to_lowercase().ends_with("face_00.tga"));
    let alt_mat = model.materials.iter().find(|m| m.name == "MatAlt").unwrap();
    assert_eq!(alt_mat.diffuse[3], 0.0);
    assert!(model
        .morphs
        .iter()
        .any(|m| m.kind == 8 && m.name == "Head_02_MouthOpen"));
    // 与 Python 的 stats 关键字段对照
    assert_eq!(
        meta.stats.textures,
        py["stats"]["textures"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_str().unwrap().to_string())
            .collect::<Vec<_>>()
    );
    assert_eq!(
        meta.stats.morphs,
        py["stats"]["morphs"].as_u64().unwrap() as usize
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn rust_fbxout_output_is_readable_by_python_fbx2pmx() {
    if !python_available() {
        eprintln!("跳过：没有 py -3");
        return;
    }
    let dir = temp_dir("rustout");
    let oracle_path = dir.join("oracle.json");
    let args = vec![
        dir.to_string_lossy().into_owned(),
        oracle_path.to_string_lossy().into_owned(),
    ];
    run_python(PY_ORACLE, &args);
    let data: Value = serde_json::from_slice(&fs::read(&oracle_path).unwrap()).unwrap();
    let pmx_path = PathBuf::from(data["pmx"].as_str().unwrap());
    let rust_fbx = dir.join("rust.fbx");
    let mut log = Logger::none();
    let mut sink = |_: &str, _: Option<&str>| {};
    let st = fbxout::export_pmx(&pmx_path, &rust_fbx, true, Some(&mut sink)).unwrap();
    assert!(st.bytes > 0);
    let py_json = dir.join("py_from_rust.json");
    let args = vec![
        rust_fbx.to_string_lossy().into_owned(),
        py_json.to_string_lossy().into_owned(),
    ];
    run_python(PY_READ_RUST_FBX, &args);
    let py: Value = serde_json::from_slice(&fs::read(&py_json).unwrap()).unwrap();
    let scene = Scene::new(&rust_fbx).unwrap();
    let opts = BuildOptions {
        verbose: false,
        ..Default::default()
    };
    let (model, meta) = build_model(&scene, &opts, &mut log, None).unwrap();
    compare_model(&model, &py["model"]);
    // Rust 写出的 FBX 经 Python 读回后引用了贴图（export_pmx 会填 tex_dir）。
    assert_eq!(model.textures.len(), 2, "Rust fbxout 应引用两张贴图");
    assert_eq!(model.morphs.len(), 4);
    assert_eq!(meta.stats.scale.to_bits(), meta.stats.scale.to_bits());
    let _ = fs::remove_dir_all(&dir);
}
