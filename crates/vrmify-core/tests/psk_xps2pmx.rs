//! `psk2pmx` / `xps2pmx` 的端到端测试。
//!
//! 用 Python 的 `tests/_synth_formats.py` 生成合成 `.psk` / `.pskx` / `.xps`
//! （Generic Item 2 与旧版 XNALara），再用 Python 的 `convert/psk2pmx.py`、
//! `convert/xps2pmx.py` 算出 oracle，与 Rust 版的模型 / 元数据逐字段对照
//! （浮点按单精度写回的误差容差）。缺少 `py -3` 时 oracle 组直接跳过。
//!
//! 另外还有一组不依赖 Python 的测试：直接读取 `_synth_formats.py` 生成的
//! 固定二进制片段（内嵌在下方）验证真实的 `convert()` 写盘路径。

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;
use vrmify_core::logging::Logger;
use vrmify_core::psk2pmx::{self, BuildOptions as PskOptions, BuildStats as PskStats};
use vrmify_core::xps2pmx::{self, BuildOptions as XpsOptions, BuildStats as XpsStats};
use vrmify_formats::model::{Model, MorphOffset, Tail};
use vrmify_formats::{pmxio, pskio, xpsio};

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "vrmify_pskxps2pmx_{tag}_{}_{nanos}",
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

fn close_arr(actual: &[f64], expected: &Value, tol: f64, ctx: &str) {
    let a = expected
        .as_array()
        .unwrap_or_else(|| panic!("{ctx}: 期望数组，得到 {expected}"));
    assert_eq!(actual.len(), a.len(), "{ctx}: 长度不一致");
    for (i, e) in a.iter().enumerate() {
        close(actual[i], e, tol, &format!("{ctx}[{i}]"));
    }
}

fn f32s(a: &[f32]) -> Vec<f64> {
    a.iter().map(|x| *x as f64).collect()
}

fn compare_stats_values(
    bytes: usize,
    vertices: usize,
    tris: usize,
    bones: usize,
    materials: usize,
    morphs: usize,
    textures: usize,
    scale: f64,
    py: &Value,
) {
    assert_eq!(bytes as u64, py["bytes"].as_u64().unwrap(), "stats.bytes");
    assert_eq!(
        vertices as u64,
        py["vertices"].as_u64().unwrap(),
        "stats.vertices"
    );
    assert_eq!(tris as u64, py["tris"].as_u64().unwrap(), "stats.tris");
    assert_eq!(bones as u64, py["bones"].as_u64().unwrap(), "stats.bones");
    assert_eq!(
        materials as u64,
        py["materials"].as_u64().unwrap(),
        "stats.materials"
    );
    assert_eq!(
        morphs as u64,
        py["morphs"].as_u64().unwrap(),
        "stats.morphs"
    );
    assert_eq!(
        textures as u64,
        py["textures"].as_u64().unwrap(),
        "stats.textures"
    );
    close(scale, &py["scale"], 1e-12, "stats.scale");
}

/// 把 Rust 的强类型 Model 与 Python `build_model` 的返回 dict（JSON 化后）逐字段比较。
fn compare_model(model: &Model, py: &Value) {
    close(model.version as f64, &py["version"], 1e-9, "version");
    assert_eq!(model.enc as u64, py["enc"].as_u64().unwrap(), "enc");
    assert_eq!(
        model.add_uv as u64,
        py["add_uv"].as_u64().unwrap(),
        "add_uv"
    );
    assert_eq!(model.name, py["name"].as_str().unwrap(), "name");
    assert_eq!(model.name_en, py["name_en"].as_str().unwrap(), "name_en");
    assert_eq!(model.comment, py["comment"].as_str().unwrap(), "comment");
    assert_eq!(
        model.comment_en,
        py["comment_en"].as_str().unwrap(),
        "comment_en"
    );

    let pv = py["vertices"].as_array().unwrap();
    assert_eq!(model.vertices.len(), pv.len(), "顶点数");
    for (i, (v, p)) in model.vertices.iter().zip(pv.iter()).enumerate() {
        let ctx = format!("vertices[{i}]");
        close_arr(&f32s(&v.pos), &p["pos"], 1e-5, &format!("{ctx}.pos"));
        close_arr(
            &f32s(&v.normal),
            &p["normal"],
            1e-5,
            &format!("{ctx}.normal"),
        );
        close_arr(&f32s(&v.uv), &p["uv"], 1e-5, &format!("{ctx}.uv"));
        let pa = p["add_uv"].as_array().unwrap();
        assert_eq!(v.add_uv.len(), pa.len(), "{ctx}.add_uv 长度");
        for (k, a) in v.add_uv.iter().enumerate() {
            close_arr(&f32s(a), &pa[k], 1e-5, &format!("{ctx}.add_uv[{k}]"));
        }
        assert_eq!(v.wtype as u64, p["wtype"].as_u64().unwrap(), "{ctx}.wtype");
        let pb = p["wbones"].as_array().unwrap();
        assert_eq!(v.wbones.len(), pb.len(), "{ctx}.wbones 长度");
        for (k, b) in v.wbones.iter().enumerate() {
            assert_eq!(*b as i64, pb[k].as_i64().unwrap(), "{ctx}.wbones[{k}]");
        }
        let pw = p["wweights"].as_array().unwrap();
        assert_eq!(v.wweights.len(), pw.len(), "{ctx}.wweights 长度");
        for (k, w) in v.wweights.iter().enumerate() {
            close(*w as f64, &pw[k], 1e-5, &format!("{ctx}.wweights[{k}]"));
        }
        assert!(p["sdef"].is_null(), "{ctx}.sdef 应为 null");
        close(v.edge as f64, &p["edge"], 1e-6, &format!("{ctx}.edge"));
    }

    let pf = py["faces"].as_array().unwrap();
    assert_eq!(model.faces.len(), pf.len(), "面索引数");
    for (i, f) in model.faces.iter().enumerate() {
        assert_eq!(*f as u64, pf[i].as_u64().unwrap(), "faces[{i}]");
    }

    let pt = py["textures"].as_array().unwrap();
    assert_eq!(model.textures.len(), pt.len(), "贴图数");
    for (i, t) in model.textures.iter().enumerate() {
        assert_eq!(t, pt[i].as_str().unwrap(), "textures[{i}]");
    }

    let pm = py["materials"].as_array().unwrap();
    assert_eq!(model.materials.len(), pm.len(), "材质数");
    for (i, (m, p)) in model.materials.iter().zip(pm.iter()).enumerate() {
        let ctx = format!("materials[{i}]");
        assert_eq!(m.name, p["name"].as_str().unwrap(), "{ctx}.name");
        assert_eq!(m.name_en, p["name_en"].as_str().unwrap(), "{ctx}.name_en");
        close_arr(
            &f32s(&m.diffuse),
            &p["diffuse"],
            1e-5,
            &format!("{ctx}.diffuse"),
        );
        close_arr(
            &f32s(&m.specular),
            &p["specular"],
            1e-5,
            &format!("{ctx}.specular"),
        );
        close(
            m.shininess as f64,
            &p["shininess"],
            1e-5,
            &format!("{ctx}.shininess"),
        );
        close_arr(
            &f32s(&m.ambient),
            &p["ambient"],
            1e-5,
            &format!("{ctx}.ambient"),
        );
        assert_eq!(m.flag as u64, p["flag"].as_u64().unwrap(), "{ctx}.flag");
        close_arr(
            &f32s(&m.edge_color),
            &p["edge_color"],
            1e-5,
            &format!("{ctx}.edge_color"),
        );
        close(
            m.edge_size as f64,
            &p["edge_size"],
            1e-5,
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
    assert_eq!(model.bones.len(), pb.len(), "骨骼数");
    for (i, (b, p)) in model.bones.iter().zip(pb.iter()).enumerate() {
        let ctx = format!("bones[{i}]");
        assert_eq!(b.name, p["name"].as_str().unwrap(), "{ctx}.name");
        assert_eq!(b.name_en, p["name_en"].as_str().unwrap(), "{ctx}.name_en");
        close_arr(&f32s(&b.pos), &p["pos"], 1e-5, &format!("{ctx}.pos"));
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
        if p["tail_kind"].as_u64().unwrap() == 1 {
            match &b.tail {
                Tail::Bone(idx) => {
                    assert_eq!(*idx as i64, p["tail"].as_i64().unwrap(), "{ctx}.tail")
                }
                other => panic!("{ctx}.tail 应为骨骼索引，得到 {other:?}"),
            }
        } else {
            match &b.tail {
                Tail::Offset(v) => close_arr(&f32s(v), &p["tail"], 1e-5, &format!("{ctx}.tail")),
                other => panic!("{ctx}.tail 应为偏移，得到 {other:?}"),
            }
        }
        for key in [
            "inherit_rot",
            "inherit_mov",
            "fixed_axis",
            "local_axis",
            "external",
        ] {
            assert!(p[key].is_null(), "{ctx}.{key} 应为 null");
        }
        assert!(b.inherit_rot.is_none() && b.inherit_mov.is_none());
        assert!(b.fixed_axis.is_none() && b.local_axis.is_none());
        assert!(b.external.is_none());
        // IK
        if p["ik"].is_null() {
            assert!(b.ik.is_none(), "{ctx}.ik 应为 None");
        } else {
            let ik = b.ik.as_ref().unwrap_or_else(|| panic!("{ctx}.ik 缺失"));
            let pi = &p["ik"];
            assert_eq!(
                ik.target as i64,
                pi["target"].as_i64().unwrap(),
                "{ctx}.ik.target"
            );
            assert_eq!(
                ik.iterations as i64,
                pi["iterations"].as_i64().unwrap(),
                "{ctx}.ik.iterations"
            );
            close(
                ik.limit_angle as f64,
                &pi["limit_angle"],
                1e-5,
                &format!("{ctx}.ik.limit_angle"),
            );
            let pl = pi["links"].as_array().unwrap();
            assert_eq!(ik.links.len(), pl.len(), "{ctx}.ik.links 长度");
            for (k, link) in ik.links.iter().enumerate() {
                assert_eq!(
                    link.bone as i64,
                    pl[k]["bone"].as_i64().unwrap(),
                    "{ctx}.ik.links[{k}].bone"
                );
                assert!(pl[k]["min"].is_null() && pl[k]["max"].is_null());
                assert!(link.min.is_none() && link.max.is_none());
            }
        }
    }

    let pmo = py["morphs"].as_array().unwrap();
    assert_eq!(model.morphs.len(), pmo.len(), "表情数");
    for (i, (m, p)) in model.morphs.iter().zip(pmo.iter()).enumerate() {
        let ctx = format!("morphs[{i}]");
        assert_eq!(m.name, p["name"].as_str().unwrap(), "{ctx}.name");
        assert_eq!(m.name_en, p["name_en"].as_str().unwrap(), "{ctx}.name_en");
        assert_eq!(m.panel as u64, p["panel"].as_u64().unwrap(), "{ctx}.panel");
        assert_eq!(m.kind as u64, p["kind"].as_u64().unwrap(), "{ctx}.kind");
        let po = p["offsets"].as_array().unwrap();
        assert_eq!(m.offsets.len(), po.len(), "{ctx}.offsets 长度");
        for (k, off) in m.offsets.iter().enumerate() {
            match off {
                MorphOffset::Vertex { index, value } => {
                    assert_eq!(
                        *index as u64,
                        po[k][0].as_u64().unwrap(),
                        "{ctx}.offsets[{k}].index"
                    );
                    close_arr(
                        &f32s(value),
                        &po[k][1],
                        1e-5,
                        &format!("{ctx}.offsets[{k}].value"),
                    );
                }
                other => panic!("{ctx}.offsets[{k}] 不是顶点表情：{other:?}"),
            }
        }
    }

    let pfr = py["frames"].as_array().unwrap();
    assert_eq!(model.frames.len(), pfr.len(), "表示枠数");
    for (i, (f, p)) in model.frames.iter().zip(pfr.iter()).enumerate() {
        let ctx = format!("frames[{i}]");
        assert_eq!(f.name, p["name"].as_str().unwrap(), "{ctx}.name");
        assert_eq!(f.name_en, p["name_en"].as_str().unwrap(), "{ctx}.name_en");
        assert_eq!(
            f.special as u64,
            p["special"].as_u64().unwrap(),
            "{ctx}.special"
        );
        let pi = p["items"].as_array().unwrap();
        assert_eq!(f.items.len(), pi.len(), "{ctx}.items 长度");
        for (k, (kind, idx)) in f.items.iter().enumerate() {
            assert_eq!(
                *kind as u64,
                pi[k][0].as_u64().unwrap(),
                "{ctx}.items[{k}].kind"
            );
            assert_eq!(
                *idx as i64,
                pi[k][1].as_i64().unwrap(),
                "{ctx}.items[{k}].index"
            );
        }
    }
}

fn compare_meta_files(meta: &BTreeMap<i32, PathBuf>, py: &Value, ctx: &str) {
    let ptf = py["tex_files"].as_object().unwrap();
    assert_eq!(meta.len(), ptf.len(), "{ctx}.tex_files 数量");
    for (k, v) in meta {
        let pv = ptf
            .get(&k.to_string())
            .unwrap_or_else(|| panic!("{ctx}.tex_files 缺少索引 {k}"));
        let pname = Path::new(pv.as_str().unwrap())
            .file_name()
            .unwrap()
            .to_string_lossy();
        assert_eq!(v.file_name().unwrap().to_string_lossy(), pname);
        assert!(
            v.is_absolute(),
            "{ctx}.tex_files 里应是绝对路径：{}",
            v.display()
        );
    }
}

fn opaque_list(py: &Value) -> Vec<i32> {
    py.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_i64().unwrap() as i32)
        .collect()
}

// --------------------------------------------------------- Python oracle --

const ORACLE: &str = r#"
import json, os, sys
sys.path.insert(0, '.')
sys.path.insert(0, 'tests')
import _synth_formats
from convert import psk2pmx, xps2pmx

work, out_json = sys.argv[1], sys.argv[2]
psk = _synth_formats.write_psk(os.path.join(work, 'psk', 'hero.psk'), with_texture=True, face32=False)
pskx = _synth_formats.write_psk(os.path.join(work, 'pskx', 'hero.pskx'), with_texture=False, face32=True, extra_header=True)
xps = _synth_formats.write_xps(os.path.join(work, 'xps', 'hero.xps'), legacy=False, with_texture=True)
xps_old = _synth_formats.write_xps(os.path.join(work, 'xps_old', 'old.xps'), legacy=True, with_texture=False)

def conv(x):
    if isinstance(x, dict):
        return {str(k): conv(v) for k, v in x.items()}
    if isinstance(x, (set, frozenset)):
        return sorted(conv(v) for v in x)
    if isinstance(x, (list, tuple)):
        return [conv(v) for v in x]
    return x

def snap(m, meta):
    return {'model': conv(m), 'meta': conv(meta)}

res = {}
m, meta = psk2pmx.build_model(psk, log=lambda *a, **k: None)
res['psk_default'] = snap(m, meta)
m, meta = psk2pmx.build_model(
    psk, scale_mode='raw', enable_edge=True, force_double_sided=True,
    textures=False, keep_add_uv=False, remove_alpha=False, flip_winding=False,
    center=False, jp_bones=False, make_ik=False, export_morphs=False,
    name='Custom', log=lambda *a, **k: None)
res['psk_variant'] = snap(m, meta)
m, meta = psk2pmx.build_model(
    psk, scale_mode=0.5, flip_winding=True, log=lambda *a, **k: None)
res['psk_factor_flip'] = snap(m, meta)
m, meta = psk2pmx.build_model(pskx, log=lambda *a, **k: None)
res['pskx_default'] = snap(m, meta)
m, meta = xps2pmx.build_model(xps, log=lambda *a, **k: None)
res['xps_default'] = snap(m, meta)
m, meta = xps2pmx.build_model(xps_old, log=lambda *a, **k: None)
res['xps_old_default'] = snap(m, meta)
m, meta = xps2pmx.build_model(
    xps_old, scale_mode='raw', enable_edge=True, force_double_sided=True,
    textures=False, center=False, jp_bones=False, make_ik=False,
    hide_unused=False, all_double_sided=False, name='Old', log=lambda *a, **k: None)
res['xps_old_variant'] = snap(m, meta)
m, meta = xps2pmx.build_model(xps, scale_mode=2.5, hide_unused=False, log=lambda *a, **k: None)
res['xps_scale_show_unused'] = snap(m, meta)

with open(out_json, 'w', encoding='utf-8') as f:
    json.dump({'paths': {'psk': psk, 'pskx': pskx, 'xps': xps, 'xps_old': xps_old},
               'cases': res}, f)
"#;

fn check_psk_case(model: &Model, meta: &psk2pmx::BuildMeta, py: &Value, ctx: &str) {
    compare_model(model, &py["model"]);
    assert_eq!(
        meta.title,
        py["meta"]["title"].as_str().unwrap(),
        "{ctx}.title"
    );
    compare_meta_files(&meta.tex_files, &py["meta"], ctx);
    assert_eq!(
        meta.opaque_tex.iter().copied().collect::<Vec<_>>(),
        opaque_list(&py["meta"]["opaque_tex"]),
        "{ctx}.opaque_tex"
    );
    let ps = &py["meta"]["stats"];
    compare_stats_values(
        meta.stats.bytes,
        meta.stats.vertices,
        meta.stats.tris,
        meta.stats.bones,
        meta.stats.materials,
        meta.stats.morphs,
        meta.stats.textures,
        meta.stats.scale,
        ps,
    );
}

fn check_xps_case(model: &Model, meta: &xps2pmx::BuildMeta, py: &Value, ctx: &str) {
    compare_model(model, &py["model"]);
    assert_eq!(
        meta.title,
        py["meta"]["title"].as_str().unwrap(),
        "{ctx}.title"
    );
    compare_meta_files(&meta.tex_files, &py["meta"], ctx);
    assert!(meta.opaque_tex.is_empty(), "{ctx}.opaque_tex 应为空");
    let ps = &py["meta"]["stats"];
    compare_stats_values(
        meta.stats.bytes,
        meta.stats.vertices,
        meta.stats.tris,
        meta.stats.bones,
        meta.stats.materials,
        meta.stats.morphs,
        meta.stats.textures,
        meta.stats.scale,
        ps,
    );
}

fn psk_opts_default() -> PskOptions {
    PskOptions::default()
}

fn xps_opts_default() -> XpsOptions {
    XpsOptions::default()
}

#[test]
fn oracle_default_and_variant_models_match_python() {
    if !python_available() {
        eprintln!("跳过：py -3 不可用");
        return;
    }
    let work = temp_dir("oracle");
    let json_path = work.join("oracle.json");
    run_python(
        ORACLE,
        &[
            work.to_string_lossy().into_owned(),
            json_path.to_string_lossy().into_owned(),
        ],
    );
    let data: Value = serde_json::from_str(&fs::read_to_string(&json_path).unwrap()).unwrap();
    let cases = &data["cases"];
    let psk = PathBuf::from(data["paths"]["psk"].as_str().unwrap());
    let pskx = PathBuf::from(data["paths"]["pskx"].as_str().unwrap());
    let xps = PathBuf::from(data["paths"]["xps"].as_str().unwrap());
    let xps_old = PathBuf::from(data["paths"]["xps_old"].as_str().unwrap());

    let mut log = Logger::none();

    // ---- PSK 默认选项（有贴图，带法线、表情、附加 UV 套数为 0）
    let (model, meta) = psk2pmx::build_model(&psk, &psk_opts_default(), &mut log, None).unwrap();
    check_psk_case(&model, &meta, &cases["psk_default"], "psk_default");
    assert_eq!(meta.stats.morphs, 1);
    assert_eq!(meta.stats.textures, 2);
    assert_eq!(meta.stats.bones, 28, "24 源骨 + 左右足 IK + 左右つま先 IK");
    assert_eq!(
        meta.opaque_tex.iter().copied().collect::<Vec<_>>(),
        vec![0, 1]
    );
    assert_eq!(meta.title, "hero");
    assert!(!psk.parent().unwrap().join("textures").exists());

    // ---- PSK 变体：raw / 开边 / 双面 / 不要贴图 / 不要 UV / 保留 alpha / 不变换绕序 / 不居中 / 英文骨名 / 不补 IK / 不导表情
    let variant = PskOptions {
        scale_mode: psk2pmx::ScaleMode::Raw,
        name: Some("Custom".to_string()),
        enable_edge: true,
        force_double_sided: true,
        textures: false,
        keep_add_uv: false,
        remove_alpha: false,
        flip_winding: psk2pmx::FlipWinding::Keep,
        center: false,
        jp_bones: false,
        make_ik: false,
        export_morphs: false,
    };
    let (model, meta) = psk2pmx::build_model(&psk, &variant, &mut log, None).unwrap();
    check_psk_case(&model, &meta, &cases["psk_variant"], "psk_variant");
    assert!(meta.tex_files.is_empty());
    assert!(meta.opaque_tex.is_empty());
    assert!(model.morphs.is_empty());
    assert_eq!(model.bones.len(), 24);
    assert!(model.bones[0].name_en == "Root");

    // ---- PSK 倍率缩放 + 强制反转绕序
    let factor = PskOptions {
        scale_mode: psk2pmx::ScaleMode::Factor(0.5),
        flip_winding: psk2pmx::FlipWinding::Flip,
        ..PskOptions::default()
    };
    let (model, meta) = psk2pmx::build_model(&psk, &factor, &mut log, None).unwrap();
    check_psk_case(&model, &meta, &cases["psk_factor_flip"], "psk_factor_flip");
    assert!((meta.stats.scale - 0.5).abs() < 1e-12);

    // ---- PSKX（FACE3200 + 外层 ACTRHEAD，无贴图）默认选项
    let (model, meta) = psk2pmx::build_model(&pskx, &psk_opts_default(), &mut log, None).unwrap();
    check_psk_case(&model, &meta, &cases["pskx_default"], "pskx_default");
    assert_eq!(meta.stats.textures, 0);
    assert!(meta.tex_files.is_empty());
    assert!(model.bones.iter().any(|b| b.name == "頭"));
    assert!(model
        .materials
        .iter()
        .all(|m| m.toon_flag == 0 && m.toon == -1));
    assert!(model.materials.iter().all(|m| m.flag & 0x10 == 0));
    assert_eq!(model.name_en, "hero");
    // 无贴图模型在源目录同名的 .psk 不存在时不会误报。
    assert!(!model.comment.is_empty());

    // ---- XPS Generic Item 2 默认选项
    let (model, meta) = xps2pmx::build_model(&xps, &xps_opts_default(), &mut log, None).unwrap();
    check_xps_case(&model, &meta, &cases["xps_default"], "xps_default");
    assert_eq!(meta.stats.morphs, 0);
    assert_eq!(model.add_uv, 0);
    assert_eq!(meta.stats.textures, 2);
    assert!(meta.opaque_tex.is_empty());
    assert!(model.bones.iter().any(|b| b.name == "頭"));
    assert!(model.frames.iter().any(|f| f.name == "unused"));
    assert!(model.materials.iter().all(|m| m.flag & 0x01 != 0));
    assert!(!xps.parent().unwrap().join("textures").exists());

    // ---- 旧版 XNALara 默认选项
    let (model, meta) =
        xps2pmx::build_model(&xps_old, &xps_opts_default(), &mut log, None).unwrap();
    check_xps_case(&model, &meta, &cases["xps_old_default"], "xps_old_default");
    assert_eq!(meta.stats.textures, 0);

    // ---- XNALara 变体：raw / 开边 / 强制双面 / 无贴图 / 不居中 / 英文骨名 / 不补 IK / 不隐藏 unused / 关默认双面
    let variant = XpsOptions {
        scale_mode: xps2pmx::ScaleMode::Raw,
        name: Some("Old".to_string()),
        enable_edge: true,
        force_double_sided: true,
        textures: false,
        center: false,
        jp_bones: false,
        make_ik: false,
        hide_unused: false,
        all_double_sided: false,
    };
    let (model, meta) = xps2pmx::build_model(&xps_old, &variant, &mut log, None).unwrap();
    check_xps_case(&model, &meta, &cases["xps_old_variant"], "xps_old_variant");
    assert!(meta.tex_files.is_empty());
    assert_eq!(model.bones.len(), 25);
    assert!(model.frames.iter().all(|f| f.name != "unused"));
    assert!(model.materials.iter().all(|m| m.flag & 0x01 != 0));
    assert_eq!(model.name_en, "old");

    // ---- XPS 倍率缩放 + 不隐藏 unused
    let factor = XpsOptions {
        scale_mode: xps2pmx::ScaleMode::Factor(2.5),
        hide_unused: false,
        ..XpsOptions::default()
    };
    let (model, meta) = xps2pmx::build_model(&xps, &factor, &mut log, None).unwrap();
    check_xps_case(
        &model,
        &meta,
        &cases["xps_scale_show_unused"],
        "xps_scale_show_unused",
    );
    assert!(model.frames.iter().all(|f| f.name != "unused"));
    assert_eq!(
        model
            .frames
            .iter()
            .find(|f| f.name == "Root")
            .unwrap()
            .items
            .len(),
        model.bones.len()
    );
}

#[test]
fn psk_convert_writes_pmx_copies_textures_and_roundtrips() {
    if !python_available() {
        eprintln!("跳过：py -3 不可用");
        return;
    }
    let work = temp_dir("psk_convert");
    let json_path = work.join("oracle.json");
    run_python(
        ORACLE,
        &[
            work.to_string_lossy().into_owned(),
            json_path.to_string_lossy().into_owned(),
        ],
    );
    let data: Value = serde_json::from_str(&fs::read_to_string(&json_path).unwrap()).unwrap();
    let psk = PathBuf::from(data["paths"]["psk"].as_str().unwrap());
    let expected = &data["cases"]["psk_default"];

    let out_pmx = work.join("new_out").join("sub").join("hero.pmx");
    let mut msgs: Vec<(String, Option<String>)> = Vec::new();
    let st: PskStats = {
        let mut sink = |msg: &str, tag: Option<&str>| {
            msgs.push((msg.to_string(), tag.map(str::to_string)));
        };
        let mut log = Logger::new(&mut sink);
        psk2pmx::convert(&psk, &out_pmx, &PskOptions::default(), &mut log).unwrap()
    };
    assert!(out_pmx.is_file());
    assert_eq!(st.bytes as u64, fs::metadata(&out_pmx).unwrap().len());
    let ps = &expected["meta"]["stats"];
    // oracle 的 stats.bytes 来自 build_model（恒为 0）；转换后 Rust 的 bytes 应等于真实文件大小。
    assert_eq!(ps["bytes"].as_u64().unwrap(), 0);
    assert_eq!(st.bytes as u64, fs::metadata(&out_pmx).unwrap().len());
    compare_stats_values(
        0,
        st.vertices,
        st.tris,
        st.bones,
        st.materials,
        st.morphs,
        st.textures,
        st.scale,
        ps,
    );
    assert!(msgs
        .iter()
        .any(|(m, t)| m.starts_with("已写出 hero.pmx") && t.as_deref() == Some("ok")));
    assert!(msgs.iter().any(|(m, _)| m.starts_with("绕序自动判定：")));
    // 输入目录与输出目录同名 .psk 不同名，不应触发锚点冲突提示。
    assert!(!msgs
        .iter()
        .any(|(m, _)| m.starts_with("提示：同一目录下有同名的")));

    let tex_dir = out_pmx.parent().unwrap().join("textures");
    for name in ["M_Body.png", "M_Head.png"] {
        assert!(tex_dir.join(name).is_file(), "缺少拷贝的贴图 {name}");
    }

    // 写盘后的 PMX 能回读，且与内存模型一致。
    let mut log = Logger::none();
    let (model, _meta) = psk2pmx::build_model(
        &psk,
        &PskOptions::default(),
        &mut log,
        Some(work.join("mem").as_path()),
    )
    .unwrap();
    // 给 build_model 传 out_dir 会拷贝贴图，但模型本身不变。
    compare_model(&model, &expected["model"]);
    let back = pmxio::read_pmx(&out_pmx).unwrap();
    assert_eq!(back.name, model.name);
    assert_eq!(back.comment, model.comment);
    assert_eq!(back.add_uv, model.add_uv);
    assert_eq!(back.faces, model.faces);
    assert_eq!(back.textures, model.textures);
    assert_eq!(back.vertices.len(), model.vertices.len());
    assert_eq!(back.bones.len(), model.bones.len());
    assert_eq!(back.morphs.len(), model.morphs.len());
    assert_eq!(back.materials.len(), model.materials.len());
    for (i, (a, b)) in back.vertices.iter().zip(model.vertices.iter()).enumerate() {
        close_arr(
            &a.pos.iter().map(|x| *x as f64).collect::<Vec<_>>(),
            &serde_json::json!(b.pos.map(|x| x as f64)),
            1e-6,
            &format!("roundtrip vertices[{i}].pos"),
        );
        assert_eq!(a.wtype, b.wtype);
        assert_eq!(a.wbones, b.wbones);
        assert_eq!(a.uv, b.uv);
    }
    for (i, (a, b)) in back.bones.iter().zip(model.bones.iter()).enumerate() {
        assert_eq!(a.name, b.name, "roundtrip bones[{i}].name");
        assert_eq!(a.parent, b.parent, "roundtrip bones[{i}].parent");
        assert_eq!(a.pos, b.pos, "roundtrip bones[{i}].pos");
        assert_eq!(a.flag, b.flag, "roundtrip bones[{i}].flag");
    }
    for (i, (a, b)) in back
        .materials
        .iter()
        .zip(model.materials.iter())
        .enumerate()
    {
        assert_eq!(a.name, b.name, "roundtrip materials[{i}]");
        assert_eq!(a.faces, b.faces);
        assert_eq!(a.tex, b.tex);
        assert_eq!(a.flag, b.flag);
    }
}

#[test]
fn xps_convert_writes_pmx_copies_textures_and_roundtrips() {
    if !python_available() {
        eprintln!("跳过：py -3 不可用");
        return;
    }
    let work = temp_dir("xps_convert");
    let json_path = work.join("oracle.json");
    run_python(
        ORACLE,
        &[
            work.to_string_lossy().into_owned(),
            json_path.to_string_lossy().into_owned(),
        ],
    );
    let data: Value = serde_json::from_str(&fs::read_to_string(&json_path).unwrap()).unwrap();
    let xps = PathBuf::from(data["paths"]["xps"].as_str().unwrap());
    let xps_old = PathBuf::from(data["paths"]["xps_old"].as_str().unwrap());
    let expected = &data["cases"]["xps_default"];

    let out_pmx = work.join("xps_new_dir").join("sub").join("hero.pmx");
    let mut msgs: Vec<(String, Option<String>)> = Vec::new();
    let st: XpsStats = {
        let mut sink = |msg: &str, tag: Option<&str>| {
            msgs.push((msg.to_string(), tag.map(str::to_string)));
        };
        let mut log = Logger::new(&mut sink);
        xps2pmx::convert(&xps, &out_pmx, &XpsOptions::default(), &mut log).unwrap()
    };
    assert!(out_pmx.is_file());
    assert_eq!(st.bytes as u64, fs::metadata(&out_pmx).unwrap().len());
    let ps = &expected["meta"]["stats"];
    assert_eq!(ps["bytes"].as_u64().unwrap(), 0);
    compare_stats_values(
        0,
        st.vertices,
        st.tris,
        st.bones,
        st.materials,
        st.morphs,
        st.textures,
        st.scale,
        ps,
    );
    assert!(msgs
        .iter()
        .any(|(m, t)| m.starts_with("已写出 hero.pmx") && t.as_deref() == Some("ok")));
    assert!(msgs
        .iter()
        .any(|(m, t)| t.as_deref() == Some("info") && m.starts_with("足 IK：已补充")));
    let tex_dir = out_pmx.parent().unwrap().join("textures");
    for name in ["body_d.png", "head_d.png"] {
        assert!(tex_dir.join(name).is_file(), "缺少拷贝的贴图 {name}");
    }

    // 旧版 XNALara 无贴图导出到新建目录
    let old_pmx = work.join("old_new_dir").join("old.pmx");
    let mut log = Logger::none();
    let st_old = xps2pmx::convert(&xps_old, &old_pmx, &XpsOptions::default(), &mut log).unwrap();
    assert!(old_pmx.is_file());
    assert_eq!(st_old.textures, 0);
    let back_old = pmxio::read_pmx(&old_pmx).unwrap();
    assert!(back_old.bones.iter().any(|b| b.name == "頭"));
    assert!(back_old.frames.iter().any(|f| f.name == "unused"));
    assert!(!old_pmx
        .parent()
        .unwrap()
        .join("textures")
        .join("body_d.png")
        .exists());

    // Generic2 输出 PMX 回读
    let back = pmxio::read_pmx(&out_pmx).unwrap();
    let (model, _meta) =
        xps2pmx::build_model(&xps, &XpsOptions::default(), &mut Logger::none(), None).unwrap();
    assert_eq!(back.name, model.name);
    assert_eq!(back.comment, model.comment);
    assert_eq!(back.faces, model.faces);
    assert_eq!(back.textures, model.textures);
    assert_eq!(back.add_uv, 0);
    assert_eq!(back.morphs.len(), 0);
    assert_eq!(back.vertices.len(), model.vertices.len());
    assert_eq!(back.bones.len(), model.bones.len());
    assert_eq!(back.materials.len(), model.materials.len());
    assert_eq!(back.frames.len(), model.frames.len());
    for (i, (a, b)) in back.vertices.iter().zip(model.vertices.iter()).enumerate() {
        assert_eq!(a.pos, b.pos, "roundtrip vertices[{i}].pos");
        assert_eq!(a.normal, b.normal, "roundtrip vertices[{i}].normal");
        assert_eq!(a.uv, b.uv, "roundtrip vertices[{i}].uv");
        assert_eq!(a.wtype, b.wtype);
        assert_eq!(a.wbones, b.wbones);
    }
    for (i, (a, b)) in back.bones.iter().zip(model.bones.iter()).enumerate() {
        assert_eq!(a.name, b.name, "roundtrip bones[{i}].name");
        assert_eq!(a.parent, b.parent, "roundtrip bones[{i}].parent");
        assert_eq!(a.pos, b.pos, "roundtrip bones[{i}].pos");
        assert_eq!(a.flag, b.flag, "roundtrip bones[{i}].flag");
        assert_eq!(a.ik.is_some(), b.ik.is_some(), "roundtrip bones[{i}].ik");
    }
}

/// PSK 同名锚点冲突提示（`_warn_anchor_collision`）：输出 `hero.pmx` 同目录有
/// `hero.psk` 时，`convert` 会打一条 `warn` 日志。
#[test]
fn psk_convert_warns_about_same_name_anchor_file() {
    if !python_available() {
        eprintln!("跳过：py -3 不可用");
        return;
    }
    let work = temp_dir("anchor");
    let json_path = work.join("oracle.json");
    run_python(
        ORACLE,
        &[
            work.to_string_lossy().into_owned(),
            json_path.to_string_lossy().into_owned(),
        ],
    );
    let data: Value = serde_json::from_str(&fs::read_to_string(&json_path).unwrap()).unwrap();
    let psk = PathBuf::from(data["paths"]["psk"].as_str().unwrap());
    let out_dir = work.join("same_name");
    fs::create_dir_all(&out_dir).unwrap();
    // 冲突条件：输出 PMX 的同目录下有同名 `.psk`（PmxEditor 会把它当锚点数据）。
    fs::copy(&psk, out_dir.join("hero.psk")).unwrap();
    let out_pmx = out_dir.join("hero.pmx");
    let mut msgs: Vec<(String, Option<String>)> = Vec::new();
    {
        let mut sink = |msg: &str, tag: Option<&str>| {
            msgs.push((msg.to_string(), tag.map(str::to_string)));
        };
        let mut log = Logger::new(&mut sink);
        psk2pmx::convert(&psk, &out_pmx, &PskOptions::default(), &mut log).unwrap();
    }
    assert!(
        msgs.iter().any(|(m, t)| {
            t.as_deref() == Some("warn")
                && m.starts_with("提示：同一目录下有同名的 hero.psk")
                && m.contains("アンカーデータ")
        }),
        "缺少锚点冲突提示：{msgs:?}"
    );
}

/// 不依赖 Python 的最小二进制测试：直接构造一个三角形 PSK 与一个 XPS，走真实
/// `convert()` 写 PMX 路径。这样即使缺少 `py -3`，核心转换路径仍被覆盖。
#[test]
fn rust_built_minimal_psk_and_xps_convert() {
    let work = temp_dir("minimal");
    let psk_path = work.join("min.psk");
    fs::write(&psk_path, minimal_psk_bytes()).unwrap();
    let pmx_path = work.join("out").join("min.pmx");
    let st = psk2pmx::convert(
        &psk_path,
        &pmx_path,
        &PskOptions::default(),
        &mut Logger::none(),
    )
    .unwrap();
    assert!(pmx_path.is_file());
    assert_eq!(st.vertices, 3);
    assert_eq!(st.tris, 1);
    assert_eq!(st.bones, 2);
    assert_eq!(st.textures, 0);
    assert_eq!(st.morphs, 0);
    let m = pmxio::read_pmx(&pmx_path).unwrap();
    let parsed = pskio::read_psk(&psk_path).unwrap();
    assert_eq!(parsed.points.len(), 3);
    assert_eq!(parsed.faces.len(), 1);
    assert_eq!(m.vertices.len(), 3);
    assert_eq!(m.bones[0].name, "全ての親");
    assert_eq!(m.bones[1].name, "頭");
    // 换轴 (x, y, z)_psk -> (x, z, y)_pmx；再归一到 20 高并居中。
    let max_y = m.vertices.iter().map(|v| v.pos[1]).fold(f32::MIN, f32::max);
    let min_y = m.vertices.iter().map(|v| v.pos[1]).fold(f32::MAX, f32::min);
    assert!(max_y > 0.0);
    assert!((max_y - min_y - 20.0).abs() < 1e-3, "归一化后高应为 20");
    assert_eq!(m.morphs.len(), 0);
    assert!(m.materials[0].toon_flag == 0 && m.materials[0].toon == -1);

    let xps_path = work.join("min.xps");
    fs::write(&xps_path, minimal_xps_bytes()).unwrap();
    let xpmx = work.join("out_xps").join("min.pmx");
    let st = xps2pmx::convert(
        &xps_path,
        &xpmx,
        &XpsOptions::default(),
        &mut Logger::none(),
    )
    .unwrap();
    assert!(xpmx.is_file());
    assert_eq!(st.vertices, 3);
    assert_eq!(st.tris, 1);
    assert_eq!(st.bones, 3);
    assert_eq!(st.morphs, 0);
    let xp = xpsio::read_xps(&xps_path).unwrap();
    assert_eq!(xp.meshes.len(), 1);
    let m = pmxio::read_pmx(&xpmx).unwrap();
    assert_eq!(m.vertices.len(), 3);
    assert!(m.bones.iter().any(|b| b.name == "頭"));
    assert!(m.frames.iter().any(|f| f.name == "unused"));
    let max_y = m.vertices.iter().map(|v| v.pos[1]).fold(f32::MIN, f32::max);
    let min_y = m.vertices.iter().map(|v| v.pos[1]).fold(f32::MAX, f32::min);
    assert!((max_y - min_y - 20.0).abs() < 1e-3, "归一化后高应为 20");
}

/// 与 `tests/_synth_formats.py` 同布局的最小 PSK：3 个顶点、1 个三角面、
/// 2 根骨骼（Root → Bip001Head）、1 个材质。
fn minimal_psk_bytes() -> Vec<u8> {
    minimal_psk_custom(true, 0, &[(1.0, 0, 0), (1.0, 1, 0), (1.0, 2, 1)])
}

/// 可配置的最小 PSK：是否带 VTXNORMS、附加 UV 套数、RAWWEIGHTS 列表。
fn minimal_psk_custom(
    with_normals: bool,
    extra_uv_count: usize,
    weights: &[(f32, i32, i32)],
) -> Vec<u8> {
    fn section(name: &str, size: i32, count: i32, body: &[u8]) -> Vec<u8> {
        let mut h = vec![0u8; 20];
        h[..name.len()].copy_from_slice(name.as_bytes());
        h.extend_from_slice(&1999801i32.to_le_bytes());
        h.extend_from_slice(&size.to_le_bytes());
        h.extend_from_slice(&count.to_le_bytes());
        h.extend_from_slice(body);
        h
    }
    let mut out = Vec::new();
    out.extend(section("ACTRHEAD", 0, 0, &[]));
    // PSK 坐标：p_psk = (x_left, -z_front, y_up)。三点构成一个竖直接近的三角形。
    let pts: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 2.0]];
    let mut body = Vec::new();
    for p in pts {
        for x in p {
            body.extend_from_slice(&x.to_le_bytes());
        }
    }
    out.extend(section("PNTS0000", 12, 3, &body));
    let mut body = Vec::new();
    for (i, p) in pts.iter().enumerate() {
        body.extend_from_slice(&(i as u32).to_le_bytes());
        body.extend_from_slice(&(0.5f32).to_le_bytes());
        body.extend_from_slice(&(0.5f32).to_le_bytes());
        body.extend_from_slice(&0u32.to_le_bytes());
        let _ = p;
    }
    out.extend(section("VTXW0000", 16, 3, &body));
    let mut face = Vec::new();
    face.extend_from_slice(&0u16.to_le_bytes());
    face.extend_from_slice(&1u16.to_le_bytes());
    face.extend_from_slice(&2u16.to_le_bytes());
    face.push(0);
    face.push(0);
    face.extend_from_slice(&1i32.to_le_bytes());
    out.extend(section("FACE0000", 12, 1, &face));
    let mut mat = vec![0u8; 64];
    mat[..4].copy_from_slice(b"Body");
    for _ in 0..6 {
        mat.extend_from_slice(&0i32.to_le_bytes());
    }
    out.extend(section("MATT0000", 88, 1, &mat));
    let mut bones = Vec::new();
    for (name, parent, loc) in [
        ("Root", -1i32, [0.0f32, 0.0, 0.0]),
        ("Bip001Head", 0i32, [0.0f32, 0.0, 2.0]),
    ] {
        let mut nm = vec![0u8; 64];
        nm[..name.len()].copy_from_slice(name.as_bytes());
        bones.extend_from_slice(&nm);
        bones.extend_from_slice(&0i32.to_le_bytes()); // flags
        bones.extend_from_slice(&0i32.to_le_bytes()); // children_count
        bones.extend_from_slice(&parent.to_le_bytes());
        for q in [0.0f32, 0.0, 0.0, 1.0] {
            bones.extend_from_slice(&q.to_le_bytes());
        }
        for v in loc {
            bones.extend_from_slice(&v.to_le_bytes());
        }
        for v in [1.0f32, 1.0, 1.0, 1.0] {
            bones.extend_from_slice(&v.to_le_bytes());
        }
    }
    out.extend(section("REFSKELT", 120, 2, &bones));
    let mut w = Vec::new();
    for &(wt, pi, bi) in weights {
        w.extend_from_slice(&wt.to_le_bytes());
        w.extend_from_slice(&pi.to_le_bytes());
        w.extend_from_slice(&bi.to_le_bytes());
    }
    out.extend(section("RAWWEIGHTS", 12, weights.len() as i32, &w));
    if with_normals {
        // 法线：朝 -Y（PSK 的正面方向），换轴后朝 -Z 即 PMX 的正面。
        let mut nrm = Vec::new();
        for _ in 0..3 {
            for v in [0.0f32, -1.0, 0.0] {
                nrm.extend_from_slice(&v.to_le_bytes());
            }
        }
        out.extend(section("VTXNORMS", 12, 3, &nrm));
    }
    // 附加 UV 套：EXTRAUVS0 / EXTRAUVS1 ...，每套 3 个楔子 × 8 字节。
    for k in 0..extra_uv_count {
        let mut uv = Vec::new();
        for wi in 0..3 {
            let u = 0.1 + 0.1 * k as f32 + 0.01 * wi as f32;
            let v = 0.2 + 0.1 * k as f32;
            uv.extend_from_slice(&u.to_le_bytes());
            uv.extend_from_slice(&v.to_le_bytes());
        }
        out.extend(section(&format!("EXTRAUVS{k}"), 8, 3, &uv));
    }
    out
}

fn xps_str(s: &str) -> Vec<u8> {
    let raw = s.as_bytes();
    let mut n = raw.len();
    let mut out = Vec::new();
    loop {
        let b = (n & 0x7F) as u8;
        n >>= 7;
        if n != 0 {
            out.push(b | 0x80);
        } else {
            out.push(b);
            break;
        }
    }
    out.extend_from_slice(raw);
    out
}

/// 最小 XPS（Generic Item 2 v3.15）：3 个顶点、1 个三角面、3 根骨骼
/// （root ground → head neck upper，另有一根 unused helper）。
fn minimal_xps_bytes() -> Vec<u8> {
    minimal_xps_custom(None)
}

/// 可带一张漫反射贴图的同名最小 XPS。
fn minimal_xps_custom(texture: Option<&str>) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&323232u32.to_le_bytes());
    out.extend_from_slice(&3u16.to_le_bytes());
    out.extend_from_slice(&15u16.to_le_bytes());
    out.extend(xps_str("XNAaraL"));
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend(xps_str("tester"));
    out.extend(xps_str("host"));
    out.extend(xps_str("min.xps"));
    out.extend_from_slice(&3u32.to_le_bytes());
    let bones = [
        ("root ground", 0xFFFFu16, [0.0f32, 0.0, 0.0]),
        ("head neck upper", 0u16, [0.0f32, 1.8, 0.0]),
        ("unused helper", 0u16, [0.0f32, 0.0, 0.0]),
    ];
    for (name, parent, pos) in bones {
        out.extend(xps_str(name));
        out.extend_from_slice(&parent.to_le_bytes());
        for x in pos {
            out.extend_from_slice(&x.to_le_bytes());
        }
    }
    out.extend_from_slice(&1u32.to_le_bytes()); // 网格数
    out.extend(xps_str("12_Body_0.25_0_0"));
    out.extend_from_slice(&1u32.to_le_bytes()); // UV 层数
    match texture {
        Some(t) => {
            out.extend_from_slice(&1u32.to_le_bytes()); // 贴图数
            out.extend(xps_str(t));
            out.extend_from_slice(&0u32.to_le_bytes()); // UV 层号
        }
        None => out.extend_from_slice(&0u32.to_le_bytes()),
    }
    out.extend_from_slice(&3u32.to_le_bytes()); // 顶点数
    let pts = [[0.0f32, 0.0, 0.0], [0.1f32, 0.0, 0.0], [0.0f32, 1.8, 0.0]];
    for (i, p) in pts.iter().enumerate() {
        for x in p {
            out.extend_from_slice(&x.to_le_bytes());
        }
        for x in [0.0f32, 0.0, 1.0] {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out.extend_from_slice(&[255, 255, 255, 255]);
        out.extend_from_slice(&0.25f32.to_le_bytes());
        out.extend_from_slice(&0.75f32.to_le_bytes());
        out.extend_from_slice(&4u16.to_le_bytes());
        let bi = i as u16;
        for b in [bi, 0u16, 0, 0] {
            out.extend_from_slice(&b.to_le_bytes());
        }
        for wt in [1.0f32, 0.0, 0.0, 0.0] {
            out.extend_from_slice(&wt.to_le_bytes());
        }
    }
    out.extend_from_slice(&1u32.to_le_bytes()); // 三角面数
    for i in [0u32, 1, 2] {
        out.extend_from_slice(&i.to_le_bytes());
    }
    out
}

/// PSK 的附加 UV：最多保留 4 套，`keep_add_uv=false` 时一套也不写。
#[test]
fn psk_extra_uvs_are_kept_up_to_four() {
    let work = temp_dir("psk_extra_uv");
    let psk = work.join("extra.psk");
    fs::write(
        &psk,
        minimal_psk_custom(true, 5, &[(1.0, 0, 0), (1.0, 1, 0), (1.0, 2, 1)]),
    )
    .unwrap();
    let parsed = pskio::read_psk(&psk).unwrap();
    assert_eq!(parsed.extra_uvs.len(), 5);

    let mut log = Logger::none();
    let (model, _meta) =
        psk2pmx::build_model(&psk, &PskOptions::default(), &mut log, None).unwrap();
    assert_eq!(model.add_uv, 4);
    assert_eq!(model.vertices.len(), 3);
    for (wi, v) in model.vertices.iter().enumerate() {
        assert_eq!(v.add_uv.len(), 4);
        for k in 0..4 {
            let want_u = 0.1 + 0.1 * k as f32 + 0.01 * wi as f32;
            let want_v = 0.2 + 0.1 * k as f32;
            assert!(
                (v.add_uv[k][0] - want_u).abs() < 1e-6,
                "add_uv[{wi}][{k}].u"
            );
            assert!(
                (v.add_uv[k][1] - want_v).abs() < 1e-6,
                "add_uv[{wi}][{k}].v"
            );
            assert_eq!(v.add_uv[k][2], 0.0);
            assert_eq!(v.add_uv[k][3], 0.0);
        }
    }

    let opts = PskOptions {
        keep_add_uv: false,
        ..PskOptions::default()
    };
    let (model, _meta) = psk2pmx::build_model(&psk, &opts, &mut log, None).unwrap();
    assert_eq!(model.add_uv, 0);
    assert!(model.vertices.iter().all(|v| v.add_uv.is_empty()));
}

/// PSK 权重：BDEF1 / BDEF2 / BDEF4、丢第 5 条及以后、无权重回退到第 0 根骨骼。
#[test]
fn psk_weights_are_normalized_and_truncated_to_four() {
    let work = temp_dir("psk_weights");
    let psk = work.join("weights.psk");
    let weights = [
        (0.25f32, 0i32, 0i32),
        (0.75, 0, 1),
        (0.10, 1, 0),
        (0.40, 1, 1),
        (0.20, 1, 0),
        (0.30, 1, 1),
        (0.05, 1, 0),
    ];
    fs::write(&psk, minimal_psk_custom(true, 0, &weights)).unwrap();

    let mut msgs: Vec<(String, Option<String>)> = Vec::new();
    let (model, _meta) = {
        let mut sink = |msg: &str, tag: Option<&str>| {
            msgs.push((msg.to_string(), tag.map(str::to_string)));
        };
        let mut log = Logger::new(&mut sink);
        psk2pmx::build_model(&psk, &PskOptions::default(), &mut log, None).unwrap()
    };
    assert_eq!(model.vertices.len(), 3);
    // 点 0：两根骨骼 → BDEF2，权重只存第一根的。
    let v0 = &model.vertices[0];
    assert_eq!(v0.wtype, 1);
    assert_eq!(v0.wbones, vec![0, 1]);
    assert_eq!(v0.wweights.len(), 1);
    assert!((v0.wweights[0] - 0.25).abs() < 1e-6);
    // 点 1：5 条权重 → 取最大的 4 条归一化为 BDEF4。
    let v1 = &model.vertices[1];
    assert_eq!(v1.wtype, 2);
    assert_eq!(v1.wbones, vec![1, 1, 0, 0]);
    let ww: Vec<f64> = v1.wweights.iter().map(|w| *w as f64).collect();
    for (got, want) in ww.iter().zip([0.4f64, 0.3, 0.2, 0.1]) {
        assert!((*got - want).abs() < 1e-6, "BDEF4 权重 {got} != {want}");
    }
    // 点 2：没有权重 → BDEF1 绑定到第 0 根骨骼。
    let v2 = &model.vertices[2];
    assert_eq!(v2.wtype, 0);
    assert_eq!(v2.wbones, vec![0]);
    assert!(v2.wweights.is_empty());
    assert!(msgs
        .iter()
        .any(|(m, t)| { t.as_deref() == Some("warn") && m.contains("1 个顶点没有权重") }));
    assert!(msgs.iter().any(|(m, t)| {
        t.as_deref() == Some("info") && m.contains("已丢弃 1 条第 5 根及以后")
    }));
}

/// PSK 没有法线时：顶点法线默认 (0,0,1)，`auto` 按反射统一反转绕序。
#[test]
fn psk_without_normals_flips_winding() {
    let work = temp_dir("psk_nonormal");
    let psk = work.join("no_normal.psk");
    fs::write(
        &psk,
        minimal_psk_custom(false, 0, &[(1.0, 0, 0), (1.0, 1, 0), (1.0, 2, 1)]),
    )
    .unwrap();
    let mut msgs: Vec<(String, Option<String>)> = Vec::new();
    let (model, _meta) = {
        let mut sink = |msg: &str, tag: Option<&str>| {
            msgs.push((msg.to_string(), tag.map(str::to_string)));
        };
        let mut log = Logger::new(&mut sink);
        psk2pmx::build_model(&psk, &PskOptions::default(), &mut log, None).unwrap()
    };
    // 输入三角面 (0,1,2) 经反射后默认反转。
    assert_eq!(model.faces, vec![2, 1, 0]);
    assert!(model.vertices.iter().all(|v| v.normal == [0.0, 0.0, 1.0]));
    assert!(msgs
        .iter()
        .any(|(m, t)| { t.as_deref() == Some("info") && m.contains("缺少法线数据") }));

    let opts = PskOptions {
        flip_winding: psk2pmx::FlipWinding::Keep,
        ..PskOptions::default()
    };
    let (model, _meta) = psk2pmx::build_model(&psk, &opts, &mut Logger::none(), None).unwrap();
    assert_eq!(model.faces, vec![0, 1, 2]);
}

/// PSK 贴图按材质名找：`MI_` / `M_` 前缀与 `_D` / `_Diffuse` 等后缀都能命中；
/// `out_dir=None` 只回源路径、有 `out_dir` 才拷贴图。
#[test]
fn psk_texture_aliases_and_out_dir_semantics() {
    let work = temp_dir("psk_tex");
    let src = work.join("src");
    fs::create_dir_all(&src).unwrap();
    fs::write(src.join("Body_Diffuse.png"), b"not-a-real-png").unwrap();
    fs::write(src.join("bar_d.png"), b"not-a-real-png").unwrap();

    let hit = psk2pmx::find_texture(&src, "Body").unwrap();
    assert_eq!(hit.file_name().unwrap(), "Body_Diffuse.png");
    let hit = psk2pmx::find_texture(&src, "MI_Body").unwrap();
    assert_eq!(hit.file_name().unwrap(), "Body_Diffuse.png");
    let hit = psk2pmx::find_texture(&src, "M_Bar").unwrap();
    assert_eq!(hit.file_name().unwrap(), "bar_d.png");
    assert!(psk2pmx::find_texture(&src, "Nothing").is_none());

    let psk = src.join("t.psk");
    fs::write(&psk, minimal_psk_bytes()).unwrap();
    let mut log = Logger::none();
    let out_dir = work.join("out");

    // out_dir=None：不写盘、不拷贝，但返回源贴图路径与 opaque 索引。
    let (model, meta) = psk2pmx::build_model(&psk, &PskOptions::default(), &mut log, None).unwrap();
    assert_eq!(model.textures, vec!["textures/Body_Diffuse.png"]);
    assert_eq!(model.materials[0].tex, 0);
    assert_eq!(meta.tex_files.len(), 1);
    assert_eq!(
        meta.tex_files.get(&0).unwrap().file_name().unwrap(),
        "Body_Diffuse.png"
    );
    assert_eq!(meta.opaque_tex.iter().copied().collect::<Vec<_>>(), vec![0]);
    assert!(!out_dir.exists());

    // out_dir 非空：把贴图拷到 out_dir/textures。
    let (model2, meta2) =
        psk2pmx::build_model(&psk, &PskOptions::default(), &mut log, Some(&out_dir)).unwrap();
    assert_eq!(model2.textures, model.textures);
    assert_eq!(meta2.tex_files.len(), 1);
    assert!(out_dir.join("textures").join("Body_Diffuse.png").is_file());

    // textures=false：不关联贴图。
    let opts = PskOptions {
        textures: false,
        ..PskOptions::default()
    };
    let (model3, meta3) = psk2pmx::build_model(&psk, &opts, &mut log, None).unwrap();
    assert!(model3.textures.is_empty());
    assert_eq!(model3.materials[0].tex, -1);
    assert!(meta3.tex_files.is_empty());
    assert!(meta3.opaque_tex.is_empty());
}

/// XPS 贴图按记录的文件名找：反斜杠路径、大小写不敏感、换扩展名；丢贴图时告警。
#[test]
fn xps_texture_lookup_is_case_insensitive_and_reports_missing() {
    let work = temp_dir("xps_tex");
    let src = work.join("src");
    fs::create_dir_all(src.join("Textures")).unwrap();
    // 扩展名故意与记录里的 `.png` 不同：无论 Windows（大小写不敏感）还是 Linux，
    // 都要走「小写名 + 换扩展名」的回退分支。
    fs::write(src.join("Textures").join("BODY_D.JPG"), b"not-a-real-png").unwrap();
    let xps = src.join("t.xps");
    fs::write(&xps, minimal_xps_custom(Some("textures\\body_d.png"))).unwrap();

    let hit = xps2pmx::find_texture(&src, "textures\\body_d.png").unwrap();
    assert_eq!(hit.file_name().unwrap(), "BODY_D.JPG");

    let out_dir = work.join("out");
    let (model, meta) = xps2pmx::build_model(
        &xps,
        &XpsOptions::default(),
        &mut Logger::none(),
        Some(&out_dir),
    )
    .unwrap();
    assert_eq!(model.textures, vec!["textures/BODY_D.JPG"]);
    assert_eq!(model.materials[0].tex, 0);
    assert_eq!(meta.tex_files.len(), 1);
    assert!(meta.opaque_tex.is_empty());
    assert!(out_dir.join("textures").join("BODY_D.JPG").is_file());

    // out_dir=None 不拷贴图，只回源路径。
    let mem_out = work.join("mem_out");
    let (model2, meta2) =
        xps2pmx::build_model(&xps, &XpsOptions::default(), &mut Logger::none(), None).unwrap();
    assert_eq!(model2.textures, model.textures);
    assert!(meta2.tex_files.contains_key(&0));
    assert!(!mem_out.exists());

    // 找不到贴图：材质 tex=-1、贴图表为空，并打一条 warn。
    let missing_dir = work.join("missing");
    fs::create_dir_all(&missing_dir).unwrap();
    let missing_xps = missing_dir.join("missing.xps");
    fs::write(
        &missing_xps,
        minimal_xps_custom(Some("textures\\not_there_d.png")),
    )
    .unwrap();
    let mut msgs: Vec<(String, Option<String>)> = Vec::new();
    let (model3, meta3) = {
        let mut sink = |msg: &str, tag: Option<&str>| {
            msgs.push((msg.to_string(), tag.map(str::to_string)));
        };
        let mut log = Logger::new(&mut sink);
        xps2pmx::build_model(&missing_xps, &XpsOptions::default(), &mut log, None).unwrap()
    };
    assert!(model3.textures.is_empty());
    assert_eq!(model3.materials[0].tex, -1);
    assert!(meta3.tex_files.is_empty());
    assert!(msgs
        .iter()
        .any(|(m, t)| { t.as_deref() == Some("warn") && m.contains("not_there_d.png") }));
}
