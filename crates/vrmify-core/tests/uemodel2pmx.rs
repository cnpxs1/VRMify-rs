//! `uemodel2pmx` 的端到端测试。
//!
//! 用 Python 的 `tests/_synth_formats.py` 生成合成 `.uemodel`（v9 / v10 / GZIP /
//! ZSTD，整身与部件），再用 Python 的 `convert/uemodel2pmx.py` 算出 oracle，
//! 与 Rust 版的模型 / 元数据 / 对齐结果逐字段对照（浮点按单精度写回的误差容差）。
//! 缺少 `py -3` 时整组用例直接跳过。

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;
use vrmify_core::logging::Logger;
use vrmify_core::uemodel2pmx::{
    bone_alias, bone_tokens, build_model, convert, find_align_offset, morph_panel, norm_bone,
    strip_ns, unique_name, BuildMeta, BuildOptions, BuildStats, FlipWinding, ScaleMode,
};
use vrmify_formats::model::{Model, MorphOffset, Tail};
use vrmify_formats::{pmxio, uemodelio};

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "vrmify_ue2pmx_{tag}_{}_{nanos}",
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

/// 把 Rust 的强类型 Model 与 Python `build_model` 的返回 dict（JSON 化后）逐字段比较。
/// 位置 / 法线 / 权重在 Python 侧是 f64 中间值，Rust 侧是写 PMX 前的 f32，故用 1e-5 容差。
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
            "ik",
        ] {
            assert!(p[key].is_null(), "{ctx}.{key} 应为 null");
        }
        assert!(b.inherit_rot.is_none() && b.inherit_mov.is_none());
        assert!(b.fixed_axis.is_none() && b.local_axis.is_none());
        assert!(b.external.is_none() && b.ik.is_none());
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

fn compare_stats(st: &BuildStats, py: &Value) {
    assert_eq!(
        st.bytes as u64,
        py["bytes"].as_u64().unwrap(),
        "stats.bytes"
    );
    assert_eq!(
        st.vertices as u64,
        py["vertices"].as_u64().unwrap(),
        "stats.vertices"
    );
    assert_eq!(st.tris as u64, py["tris"].as_u64().unwrap(), "stats.tris");
    assert_eq!(
        st.bones as u64,
        py["bones"].as_u64().unwrap(),
        "stats.bones"
    );
    assert_eq!(
        st.materials as u64,
        py["materials"].as_u64().unwrap(),
        "stats.materials"
    );
    assert_eq!(
        st.morphs as u64,
        py["morphs"].as_u64().unwrap(),
        "stats.morphs"
    );
    assert_eq!(
        st.textures as u64,
        py["textures"].as_u64().unwrap(),
        "stats.textures"
    );
    assert_eq!(st.lod as u64, py["lod"].as_u64().unwrap(), "stats.lod");
    close(st.scale, &py["scale"], 1e-12, "stats.scale");
    close(st.height, &py["height"], 1e-9, "stats.height");
    close(st.src_height, &py["src_height"], 1e-9, "stats.src_height");
    close_arr(&st.align_off, &py["align_off"], 1e-9, "stats.align_off");
    assert_eq!(
        st.aligned,
        py["aligned"].as_bool().unwrap(),
        "stats.aligned"
    );
}

fn compare_meta(meta: &BuildMeta, py: &Value) {
    assert_eq!(meta.title, py["title"].as_str().unwrap(), "title");
    compare_stats(&meta.stats, &py["stats"]);
    let ptf = py["tex_files"].as_object().unwrap();
    assert_eq!(meta.tex_files.len(), ptf.len(), "tex_files 数量");
    for (k, v) in &meta.tex_files {
        let pv = ptf
            .get(&k.to_string())
            .unwrap_or_else(|| panic!("tex_files 缺少索引 {k}"));
        let pname = Path::new(pv.as_str().unwrap())
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        assert_eq!(v.file_name().unwrap().to_string_lossy(), pname);
        assert!(v.is_absolute(), "tex_files 里应是绝对路径：{}", v.display());
    }
    let pop = py["opaque_tex"].as_array().unwrap();
    let want: Vec<i32> = pop.iter().map(|x| x.as_i64().unwrap() as i32).collect();
    let got: Vec<i32> = meta.opaque_tex.iter().copied().collect();
    assert_eq!(got, want, "opaque_tex");
}

// --------------------------------------------------------- Python oracle --

const ORACLE_FULL: &str = r#"
import json, os, sys
sys.path.insert(0, '.')
sys.path.insert(0, 'tests')
import _synth_formats
from convert import uemodel2pmx

work, out_json = sys.argv[1], sys.argv[2]
full = _synth_formats.write_uemodel(os.path.join(work, 'ue_full', 'full.uemodel'),
                                    version=10, with_texture=True)
gz = _synth_formats.write_uemodel(os.path.join(work, 'ue_gzip', 'g.uemodel'),
                                  version=10, compress='GZIP', with_texture=False)
zstd = None
try:
    zstd = _synth_formats.write_uemodel(os.path.join(work, 'ue_zstd', 'z.uemodel'),
                                        version=10, compress='ZSTD', with_texture=False)
except ImportError:
    pass
model, meta = uemodel2pmx.build_model(full, log=lambda *a, **k: None)

def conv(x):
    if isinstance(x, dict):
        return {str(k): conv(v) for k, v in x.items()}
    if isinstance(x, (set, frozenset)):
        return sorted(conv(v) for v in x)
    if isinstance(x, (list, tuple)):
        return [conv(v) for v in x]
    return x

with open(out_json, 'w', encoding='utf-8') as f:
    json.dump({'full': full, 'gzip': gz, 'zstd': zstd,
               'model': conv(model), 'meta': conv(meta)}, f)
"#;

const ORACLE_PART: &str = r#"
import json, os, sys
sys.path.insert(0, '.')
sys.path.insert(0, 'tests')
import _synth_formats
from convert import uemodel2pmx
from formats import uemodelio

work, out_json = sys.argv[1], sys.argv[2]
full = _synth_formats.write_uemodel(os.path.join(work, 'ue_full', 'full.uemodel'),
                                    version=10, with_texture=True)
part = _synth_formats.write_uemodel(os.path.join(work, 'ue_part', 'head_part.uemodel'),
                                    version=9, part_only=True, with_texture=False)
mp = uemodelio.read_uemodel(part)
mr = uemodelio.read_uemodel(full)
off, hits, total = uemodel2pmx.find_align_offset(mp, mr, log=lambda *a, **k: None)
model, meta = uemodel2pmx.build_model(part, scale_mode='auto', log=lambda *a, **k: None,
                                      align_to=full)

def conv(x):
    if isinstance(x, dict):
        return {str(k): conv(v) for k, v in x.items()}
    if isinstance(x, (set, frozenset)):
        return sorted(conv(v) for v in x)
    if isinstance(x, (list, tuple)):
        return [conv(v) for v in x]
    return x

with open(out_json, 'w', encoding='utf-8') as f:
    json.dump({'full': full, 'part': part,
               'offset': list(off) if off is not None else None,
               'hits': hits, 'total': total,
               'stats': conv(meta['stats']),
               'max_y': max(v['pos'][1] for v in model['vertices']),
               'vertices': len(model['vertices']), 'tris': len(model['faces']) // 3,
               'bones': len(model['bones']), 'materials': len(model['materials']),
               'morphs': len(model['morphs']), 'textures': len(model['textures']),
               'title': meta['title'], 'model_name': model['name'],
               'bone_names': [b['name'] for b in model['bones']],
               'bone_parents': [b['parent'] for b in model['bones']]}, f)
"#;

#[test]
fn oracle_full_model_matches_python_and_convert_roundtrips() {
    if !python_available() {
        eprintln!("跳过：py -3 不可用");
        return;
    }
    let work = temp_dir("full");
    let json_path = work.join("oracle.json");
    run_python(
        ORACLE_FULL,
        &[
            work.to_string_lossy().into_owned(),
            json_path.to_string_lossy().into_owned(),
        ],
    );
    let data: Value = serde_json::from_str(&fs::read_to_string(&json_path).unwrap()).unwrap();
    let full = PathBuf::from(data["full"].as_str().unwrap());
    let mut log = Logger::none();
    let opts = BuildOptions::default();

    // 1) 内存 build_model（不传 out_dir）：不拷贝贴图，返回源贴图路径。
    let (model, meta) = build_model(&full, &opts, &mut log, None).unwrap();
    compare_model(&model, &data["model"]);
    compare_meta(&meta, &data["meta"]);
    assert_eq!(meta.title, "full");
    assert_eq!(meta.stats.vertices, 136);
    assert_eq!(meta.stats.tris, 204);
    assert_eq!(meta.stats.bones, 24);
    assert_eq!(meta.stats.materials, 2);
    assert_eq!(meta.stats.morphs, 1);
    assert_eq!(meta.stats.textures, 2);
    assert_eq!(
        meta.opaque_tex.iter().copied().collect::<Vec<_>>(),
        vec![0, 1]
    );
    assert_eq!(meta.tex_files.len(), 2);
    assert!(!meta.stats.aligned);
    // out_dir=None 不应在输入目录生成 textures。
    assert!(!full.parent().unwrap().join("textures").exists());

    // 2) convert 写到尚不存在的多级目录：自动建目录、拷贝贴图、写 PMX。
    let out_pmx = work.join("new_out").join("sub").join("hero.pmx");
    let mut msgs: Vec<(String, Option<String>)> = Vec::new();
    let st = {
        let mut sink = |msg: &str, tag: Option<&str>| {
            msgs.push((msg.to_string(), tag.map(str::to_string)));
        };
        let mut log2 = Logger::new(&mut sink);
        convert(&full, &out_pmx, &opts, &mut log2).unwrap()
    };
    assert!(out_pmx.is_file());
    assert_eq!(st.bytes as u64, fs::metadata(&out_pmx).unwrap().len());
    assert_eq!(st.vertices, meta.stats.vertices);
    assert_eq!(st.tris, meta.stats.tris);
    assert_eq!(st.bones, meta.stats.bones);
    assert_eq!(st.materials, meta.stats.materials);
    assert_eq!(st.textures, 2);
    assert!(
        msgs.iter()
            .any(|(m, t)| m.starts_with("已写出 hero.pmx") && t.as_deref() == Some("ok")),
        "缺少成功日志：{msgs:?}"
    );
    assert!(
        msgs.iter().any(|(m, _)| m.starts_with("绕序自动判定：")),
        "缺少绕序日志"
    );
    assert!(
        msgs.iter()
            .any(|(m, t)| t.is_none()
                && m.starts_with("材质：2 个 · 关联到贴图 2 个 · 拷贝贴图 2 张")),
        "缺少材质日志：{msgs:?}"
    );
    let tex_dir = out_pmx.parent().unwrap().join("textures");
    for name in ["T_Body.png", "T_Head.png"] {
        assert!(tex_dir.join(name).is_file(), "缺少拷贝的贴图 {name}");
    }

    // 3) 写盘后的 PMX 能回读，且几何 / 骨骼 / 表情 / 贴图与内存模型一致。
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
            &f32s(&b.pos),
            &serde_json::json!(a.pos.map(|x| x as f64)),
            1e-6,
            &format!("回读 vertices[{i}].pos"),
        );
        close_arr(
            &f32s(&b.normal),
            &serde_json::json!(a.normal.map(|x| x as f64)),
            1e-6,
            &format!("回读 vertices[{i}].normal"),
        );
        assert_eq!(a.wtype, b.wtype, "回读 vertices[{i}].wtype");
        assert_eq!(a.wbones, b.wbones, "回读 vertices[{i}].wbones");
        assert_eq!(
            f32s(&a.wweights),
            f32s(&b.wweights),
            "回读 vertices[{i}].wweights"
        );
    }
    for (i, (a, b)) in back.bones.iter().zip(model.bones.iter()).enumerate() {
        assert_eq!(a.name, b.name, "回读 bones[{i}].name");
        assert_eq!(a.parent, b.parent, "回读 bones[{i}].parent");
        assert_eq!(
            f32s(&a.pos),
            f32s(&b.pos),
            "回读 bones[{i}].pos 应与内存模型逐位一致"
        );
        match (&a.tail, &b.tail) {
            (Tail::Bone(x), Tail::Bone(y)) => assert_eq!(x, y),
            (Tail::Offset(x), Tail::Offset(y)) => assert_eq!(x, y),
            _ => panic!("回读 bones[{i}].tail 形状变化"),
        }
    }
    for (i, (a, b)) in back.morphs.iter().zip(model.morphs.iter()).enumerate() {
        assert_eq!(a.name, b.name, "回读 morphs[{i}].name");
        assert_eq!(a.panel, b.panel, "回读 morphs[{i}].panel");
        assert_eq!(a.offsets.len(), b.offsets.len(), "回读 morphs[{i}] 偏移数");
    }
    for (i, (a, b)) in back
        .materials
        .iter()
        .zip(model.materials.iter())
        .enumerate()
    {
        assert_eq!(a.name, b.name, "回读 materials[{i}].name");
        assert_eq!(a.tex, b.tex, "回读 materials[{i}].tex");
        assert_eq!(a.faces, b.faces, "回读 materials[{i}].faces");
        assert_eq!(a.toon_flag, 0, "回读 toon_flag 应为 0（不使用 toon）");
        assert_eq!(a.toon, -1, "回读 toon 应为 -1（なし）");
    }

    // 4) GZIP / ZSTD 压缩体：没有贴图 JSON 时仍能完整构建，几何与未压缩版一致。
    for key in ["gzip", "zstd"] {
        let Some(path) = data[key].as_str() else {
            continue;
        };
        let (cm, cmeta) = build_model(Path::new(path), &opts, &mut log, None).unwrap();
        assert_eq!(cm.vertices.len(), model.vertices.len(), "{key} 顶点数");
        assert_eq!(cm.faces, model.faces, "{key} 面");
        assert_eq!(cmeta.stats.tris, model.faces.len() / 3);
        assert_eq!(cmeta.stats.bones, 24, "{key} 骨骼数");
        assert_eq!(cmeta.stats.morphs, 1, "{key} 表情数");
        assert_eq!(cmeta.stats.textures, 0, "{key} 无贴图 JSON 时贴图数应为 0");
        assert_eq!(cm.bones.len(), model.bones.len());
        for (a, b) in cm.bones.iter().zip(model.bones.iter()) {
            assert_eq!(a.name, b.name, "{key} 骨名");
            assert_eq!(a.parent, b.parent, "{key} 父索引");
        }
        for (a, b) in cm.vertices.iter().zip(model.vertices.iter()) {
            assert_eq!(a.pos, b.pos, "{key} 顶点位置应与未压缩版一致");
            assert_eq!(a.normal, b.normal, "{key} 法线应一致");
        }
        for (a, b) in cm.morphs.iter().zip(model.morphs.iter()) {
            assert_eq!(a.offsets.len(), b.offsets.len(), "{key} 表情偏移数");
        }
        // 压缩体无贴图时材质没有颜色 JSON：回退成默认纯白。
        assert_eq!(cm.materials.len(), 2);
        assert_eq!(cm.materials[0].diffuse, [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(cm.materials[0].tex, -1);
    }
    let _ = fs::remove_dir_all(&work);
}

#[test]
fn oracle_part_v9_align_to_full_matches_python() {
    if !python_available() {
        eprintln!("跳过：py -3 不可用");
        return;
    }
    let work = temp_dir("part");
    let json_path = work.join("oracle.json");
    run_python(
        ORACLE_PART,
        &[
            work.to_string_lossy().into_owned(),
            json_path.to_string_lossy().into_owned(),
        ],
    );
    let data: Value = serde_json::from_str(&fs::read_to_string(&json_path).unwrap()).unwrap();
    let full = PathBuf::from(data["full"].as_str().unwrap());
    let part = PathBuf::from(data["part"].as_str().unwrap());

    // 1) find_align_offset：合成部件的骨名原样命中参考模型，平移为 0。
    let part_ue = uemodelio::read_uemodel(&part).unwrap();
    let full_ue = uemodelio::read_uemodel(&full).unwrap();
    let mut log = Logger::none();
    let ar = find_align_offset(&part_ue, &full_ue, &mut log);
    let off = ar.offset.expect("合成部件应能对齐");
    let py_off = data["offset"].as_array().unwrap();
    for i in 0..3 {
        close(off[i], &py_off[i], 1e-7, &format!("align offset[{i}]"));
    }
    assert_eq!(ar.hits as u64, data["hits"].as_u64().unwrap());
    assert_eq!(ar.total as u64, data["total"].as_u64().unwrap());
    assert_eq!(ar.hits, 8);
    assert_eq!(ar.total, 8);
    assert_eq!(ar.matched, 8);
    // 参考骨跨度应明显大于（这里已包含在参考里的）部件。
    assert!(uemodelio::bone_spread(&full_ue) > uemodelio::bone_spread(&part_ue) * 0.8);

    // 2) build_model(scale_mode="auto", align_to=full)，不落盘。
    let opts = BuildOptions {
        scale_mode: vrmify_core::uemodel2pmx::ScaleMode::Fixed,
        align_to: Some(full.clone()),
        ..BuildOptions::default()
    };
    let (model, meta) = build_model(&part, &opts, &mut log, None).unwrap();
    compare_stats(&meta.stats, &data["stats"]);
    assert_eq!(
        meta.stats.vertices as u64,
        data["vertices"].as_u64().unwrap()
    );
    assert_eq!(meta.stats.tris as u64, data["tris"].as_u64().unwrap());
    assert_eq!(meta.stats.bones as u64, data["bones"].as_u64().unwrap());
    assert_eq!(
        meta.stats.materials as u64,
        data["materials"].as_u64().unwrap()
    );
    assert_eq!(meta.stats.morphs as u64, data["morphs"].as_u64().unwrap());
    assert_eq!(
        meta.stats.textures as u64,
        data["textures"].as_u64().unwrap()
    );
    assert_eq!(meta.title, data["title"].as_str().unwrap());
    assert_eq!(model.name, data["model_name"].as_str().unwrap());
    let names: Vec<&str> = model.bones.iter().map(|b| b.name.as_str()).collect();
    let py_names: Vec<&str> = data["bone_names"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(names, py_names, "对齐后的骨骼顺序 / 名字");
    let parents: Vec<i64> = model.bones.iter().map(|b| b.parent as i64).collect();
    let py_parents: Vec<i64> = data["bone_parents"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect();
    assert_eq!(parents, py_parents, "对齐后的父索引");
    let max_y = model
        .vertices
        .iter()
        .map(|v| v.pos[1] as f64)
        .fold(f64::NEG_INFINITY, f64::max);
    close(max_y, &data["max_y"], 1e-5, "对齐后最大 y");
    // 与 Python 版本回归用例同口径：按参考包围盒居中后头顶应落在 ~16-21，而不是 0-3。
    assert!(max_y > 12.0, "对齐后头顶过低：{max_y}");
    assert_eq!(meta.stats.textures, 0);
    assert!(model.textures.is_empty());
    assert_eq!(meta.stats.lod, 0);
    assert_eq!(meta.stats.scale, 0.125);

    // 3) convert 到新建目录；读回 PMX 验证头顶高度与无贴图。
    let out_pmx = work.join("part_out_new").join("sub").join("head_part.pmx");
    let st = convert(&part, &out_pmx, &opts, &mut log).unwrap();
    assert!(out_pmx.is_file());
    assert_eq!(st.bytes as u64, fs::metadata(&out_pmx).unwrap().len());
    assert_eq!(st.vertices, model.vertices.len());
    assert_eq!(st.bones, 8);
    let back = pmxio::read_pmx(&out_pmx).unwrap();
    let back_max_y = back
        .vertices
        .iter()
        .map(|v| v.pos[1] as f64)
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(back_max_y > 12.0, "回读 PMX 的头顶过低：{back_max_y}");
    close(back_max_y, &data["max_y"], 1e-4, "回读 PMX 最大 y");
    assert_eq!(back.vertices.len(), model.vertices.len());
    assert_eq!(back.bones.len(), 8);
    assert_eq!(back.materials.len(), 1);
    assert_eq!(back.materials[0].toon_flag, 0);
    assert_eq!(back.materials[0].toon, -1);
    // 部件没有贴图，不应创建 textures 目录。
    assert!(!out_pmx.parent().unwrap().join("textures").exists());
    let _ = fs::remove_dir_all(&work);
}

// ------------------------------------------------ 骨名辅助函数 oracle --

const ORACLE_NAMES: &str = r#"
import json, sys
sys.path.insert(0, '.')
from convert import uemodel2pmx as u
names = json.loads(sys.argv[1])
uniq_used = set()
uniq = [u._uniq(n, uniq_used) for n in json.loads(sys.argv[2])]
print(json.dumps({
    'tokens': [list(u._bone_tokens(n)) for n in names],
    'norm': [u._norm_bone(n) for n in names],
    'alias': [sorted(u._bone_alias(n)) for n in names],
    'strip': [u._strip_ns(n) for n in names],
    'panel': [u._morph_panel(n) for n in names],
    'uniq': uniq,
}))
"#;

#[test]
fn bone_name_helpers_match_python_oracle() {
    if !python_available() {
        eprintln!("跳过：py -3 不可用");
        return;
    }
    let names = [
        "clavicle_l_adjust",
        "spine_01_adjust",
        "Bip001-L-Clavicle",
        "neck_01_adjust",
        "head_adjust",
        "adjust_clavicle_l",
        "Bip001RForearm",
        "Bn_l_hairA_001",
        "l_clavicle",
        "1_head",
        "ns:foo_bar",
        "Foo|Bar",
        "a/b/c",
        "L_Thigh",
        "R_Foot",
        "LeftHand",
        "right_eye",
        "bip01 pelvis",
        "spine1",
        "spine2",
        "Bip001 Spine2",
        "BIP001-L-CLAVICLE",
        "x.1_head",
        "x:1_head",
        "l",
        "r",
        "lf",
        "rt",
        "bone",
        "b_n",
        "Hair_Back_01",
        "Hair_Back_02",
        "Hand_L",
        "hand_r",
        "foo-adjust",
        "adjust-foo",
        "ctrl_Head",
        "head_ctrl",
        "ref_Spine",
        "target_eye",
        "offset_hand",
        "helper_leg",
        "control_neck",
        "thing_control",
        "",
        "BrowDown",
        "eyeBlinkLeft",
        "mouth_a",
        "L_smile",
        "tooth_upper",
        "hitomi_big",
        "mayu_upper",
        "e_smile",
        "kuch_x",
        "other",
        "aa",
    ];
    let uniq_names = ["head", "head", "head", "  ", "", "bone"];
    let out = run_python(
        ORACLE_NAMES,
        &[
            serde_json::to_string(&names.to_vec()).unwrap(),
            serde_json::to_string(&uniq_names).unwrap(),
        ],
    );
    let data: Value = serde_json::from_slice(&out).unwrap();
    for (i, n) in names.iter().enumerate() {
        let want_tokens: Vec<String> = data["tokens"][i]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        assert_eq!(bone_tokens(n), want_tokens, "bone_tokens({n:?})");
        assert_eq!(
            norm_bone(n),
            data["norm"][i].as_str().unwrap(),
            "norm_bone({n:?})"
        );
        assert_eq!(
            strip_ns(n),
            data["strip"][i].as_str().unwrap(),
            "strip_ns({n:?})"
        );
        let mut got = bone_alias(n);
        got.sort();
        let mut want: Vec<String> = data["alias"][i]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        want.sort();
        assert_eq!(got, want, "bone_alias({n:?})");
        assert_eq!(
            morph_panel(n) as u64,
            data["panel"][i].as_u64().unwrap(),
            "morph_panel({n:?})"
        );
    }
    let mut used = HashSet::new();
    for (i, n) in uniq_names.iter().enumerate() {
        assert_eq!(
            unique_name(n, &mut used),
            data["uniq"][i].as_str().unwrap(),
            "unique_name({n:?})"
        );
    }
}

// -------------------------------------------- 手工构造的边界模型（v10） --

fn push_i32(out: &mut Vec<u8>, v: i32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_f32s(out: &mut Vec<u8>, v: &[f32]) {
    for x in v {
        push_f32(out, *x);
    }
}
fn fstr(s: &str) -> Vec<u8> {
    let mut out = Vec::new();
    push_i32(&mut out, s.len() as i32);
    out.extend_from_slice(s.as_bytes());
    out
}
fn chunk10(name: &str, payload: &[u8]) -> Vec<u8> {
    let mut out = fstr(name);
    push_i32(&mut out, payload.len() as i32);
    out.extend_from_slice(payload);
    out
}
fn chunks10(items: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    push_i32(&mut out, items.len() as i32);
    for (name, payload) in items {
        out.extend_from_slice(&chunk10(name, payload));
    }
    out
}

/// 一个刻意包含边界情况的 v10 模型：
/// 重复骨名 / 空骨名 / 自父骨 / 环、5 条权重（截断到 4）、无效骨索引、无权重顶点、
/// 2 套 UV、越界面索引、重复表情名、空表情名、不连续材质段、材质名回退。
fn tricky_uemodel() -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"UEFORMAT");
    out.extend_from_slice(&fstr("UEMODEL"));
    out.push(10);
    out.extend_from_slice(&fstr("Tricky"));
    out.extend_from_slice(&fstr("/Game/Models/Tricky"));
    out.push(0);

    // 顶点。
    let verts: [[f32; 3]; 4] = [
        [0.0, 0.0, 0.0],
        [8.0, 0.0, 0.0],
        [0.0, 0.0, 8.0],
        [0.0, 8.0, 0.0],
    ];
    let mut vp = Vec::new();
    push_i32(&mut vp, verts.len() as i32);
    for v in verts {
        push_f32s(&mut vp, &v);
    }
    // 法线：让绕序自动判定能投出「同向」票。
    let normals: [[f32; 3]; 4] = [
        [0.0, -1.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, -1.0, 0.0],
        [-1.0, 0.0, 0.0],
    ];
    let mut np = Vec::new();
    push_i32(&mut np, normals.len() as i32);
    for n in normals {
        push_f32(&mut np, 1.0);
        push_f32s(&mut np, &n);
    }
    let mut uvp = Vec::new();
    push_i32(&mut uvp, 2);
    for (name, uvs) in [
        ("UV0", [[0.0f32, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
        ("UV1", [[0.5f32, 0.5], [0.6, 0.6], [0.7, 0.7], [0.8, 0.8]]),
    ] {
        uvp.extend_from_slice(&fstr(name));
        push_i32(&mut uvp, 4);
        for uv in uvs {
            push_f32s(&mut uvp, &uv);
        }
    }
    let mut ip = Vec::new();
    let indices: [u32; 9] = [0, 1, 2, 0, 2, 3, 0, 1, 4];
    push_i32(&mut ip, indices.len() as i32);
    for i in indices {
        ip.extend_from_slice(&i.to_le_bytes());
    }
    let mut cp = Vec::new();
    push_i32(&mut cp, 1);
    cp.extend_from_slice(&fstr("COL0"));
    push_i32(&mut cp, 4);
    cp.extend_from_slice(&[255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 9, 8, 7, 6]);
    let mut mp = Vec::new();
    push_i32(&mut mp, 2);
    for (name, path, first, num) in [("", "", 0i32, 1i32), ("MI_X", "/Game/MI_X", 6, 1)] {
        mp.extend_from_slice(&fstr(name));
        mp.extend_from_slice(&fstr(path));
        push_i32(&mut mp, first);
        push_i32(&mut mp, num);
    }
    // 权重：顶点 0 有 5 条，顶点 1 混入无效骨索引，顶点 2 没有，顶点 3 两条。
    let weights: [(u16, i32, f32); 9] = [
        (0, 0, 0.1),
        (1, 0, 0.2),
        (2, 0, 0.3),
        (3, 0, 0.25),
        (4, 0, 0.15),
        (9, 1, 0.5),
        (1, 1, 0.5),
        (0, 3, 0.25),
        (1, 3, 0.75),
    ];
    let mut wp = Vec::new();
    push_i32(&mut wp, weights.len() as i32);
    for (bone, vertex, w) in weights {
        wp.extend_from_slice(&bone.to_le_bytes());
        push_i32(&mut wp, vertex);
        push_f32(&mut wp, w);
    }
    let mut mop = Vec::new();
    let morphs: [(&str, &[(i32, [f32; 3])]); 4] = [
        (
            "eyeBlinkLeft",
            &[
                (0, [0.0, 0.0, -1.0]),
                (1, [0.0, 0.0, 0.0]),
                (99, [1.0, 0.0, 0.0]),
                (3, [0.5, 0.0, 0.0]),
            ],
        ),
        ("eyeBlinkLeft", &[(2, [0.0, 0.25, 0.0])]),
        ("mouth_a", &[(0, [0.125, 0.0, 0.0]), (1, [0.0, 0.0, 0.125])]),
        ("", &[(1, [0.1, 0.0, 0.0])]),
    ];
    push_i32(&mut mop, morphs.len() as i32);
    for (name, deltas) in morphs {
        mop.extend_from_slice(&fstr(name));
        push_i32(&mut mop, deltas.len() as i32);
        for (vertex, pos) in deltas {
            push_f32s(&mut mop, pos);
            push_f32s(&mut mop, &[0.0, 0.0, 0.0]);
            push_i32(&mut mop, *vertex);
        }
    }
    let lod_chunks = chunks10(&[
        ("VERTICES", vp),
        ("NORMALS", np),
        ("TEXCOORDS", uvp),
        ("INDICES", ip),
        ("VERTEXCOLORS", cp),
        ("MATERIALS", mp),
        ("WEIGHTS", wp),
        ("MORPHTARGETS", mop),
    ]);
    let mut lods = Vec::new();
    push_i32(&mut lods, 1);
    lods.extend_from_slice(&fstr("LOD0"));
    lods.extend_from_slice(&lod_chunks);

    let bones: [(&str, i32, [f32; 3]); 7] = [
        ("root", -1, [0.0, 0.0, 0.0]),
        ("dup", 0, [0.0, 0.0, 10.0]),
        ("dup", 0, [0.0, 0.0, 20.0]),
        ("", 1, [0.0, 0.0, 15.0]),
        ("self", 4, [0.0, 0.0, 30.0]),
        ("cycle_a", 6, [5.0, 0.0, 0.0]),
        ("cycle_b", 5, [0.0, 5.0, 0.0]),
    ];
    let mut bp = Vec::new();
    push_i32(&mut bp, bones.len() as i32);
    for (name, parent, pos) in bones {
        bp.extend_from_slice(&fstr(name));
        push_i32(&mut bp, parent);
        push_f32s(&mut bp, &pos);
        push_f32s(&mut bp, &[0.0, 0.0, 0.0, 1.0]);
        push_f32s(&mut bp, &[1.0, 1.0, 1.0]);
    }
    let sk = chunks10(&[("BONES", bp)]);
    out.extend_from_slice(&chunks10(&[("LODS", lods), ("SKELETON", sk)]));
    out
}

const ORACLE_TRICKY: &str = r#"
import json, sys
sys.path.insert(0, '.')
from convert import uemodel2pmx

path, out_json = sys.argv[1], sys.argv[2]
log = lambda *a, **k: None

def conv(x):
    if isinstance(x, dict):
        return {str(k): conv(v) for k, v in x.items()}
    if isinstance(x, (set, frozenset)):
        return sorted(conv(v) for v in x)
    if isinstance(x, (list, tuple)):
        return [conv(v) for v in x]
    return x

m1, meta1 = uemodel2pmx.build_model(path, log=log)
m2, meta2 = uemodel2pmx.build_model(path, log=log, scale_mode='mmd', enable_edge=True,
                                    force_double_sided=True, textures=False,
                                    keep_add_uv=False, flip_winding=True, center=False,
                                    name='AltTitle')
m3, meta3 = uemodel2pmx.build_model(path, log=log, keep_add_uv=False)
with open(out_json, 'w', encoding='utf-8') as f:
    json.dump({'model': conv(m1), 'meta': conv(meta1),
               'alt_model': conv(m2), 'alt_meta': conv(meta2),
               'no_uv_model': conv(m3), 'no_uv_meta': conv(meta3)}, f)
"#;

#[test]
fn oracle_tricky_v10_edge_cases_match_python() {
    if !python_available() {
        eprintln!("跳过：py -3 不可用");
        return;
    }
    let work = temp_dir("tricky");
    let path = work.join("tricky.uemodel");
    fs::write(&path, tricky_uemodel()).unwrap();
    let json_path = work.join("oracle.json");
    run_python(
        ORACLE_TRICKY,
        &[
            path.to_string_lossy().into_owned(),
            json_path.to_string_lossy().into_owned(),
        ],
    );
    let data: Value = serde_json::from_str(&fs::read_to_string(&json_path).unwrap()).unwrap();

    // 1) 默认选项，捕获日志验证权重丢弃提示。
    let mut messages: Vec<(String, Option<String>)> = Vec::new();
    let (model, meta) = {
        let mut sink = |msg: &str, tag: Option<&str>| {
            messages.push((msg.to_string(), tag.map(str::to_string)));
        };
        let mut log = Logger::new(&mut sink);
        build_model(&path, &BuildOptions::default(), &mut log, None).unwrap()
    };
    compare_model(&model, &data["model"]);
    compare_meta(&meta, &data["meta"]);
    assert_eq!(
        model.add_uv, 1,
        "默认 keep_add_uv=true：第二套 UV 写入追加 UV"
    );
    for v in &model.vertices {
        assert_eq!(v.add_uv.len(), 1);
        assert_eq!(v.add_uv[0][2], 0.0);
        assert_eq!(v.add_uv[0][3], 0.0);
    }
    assert_eq!(model.vertices[0].add_uv[0], [0.5, 0.5, 0.0, 0.0]);
    assert_eq!(model.vertices[3].add_uv[0], [0.8, 0.8, 0.0, 0.0]);
    // 顶点 0：5 条权重截断到 4 条并归一化。
    assert_eq!(model.vertices[0].wtype, 2);
    assert_eq!(model.vertices[0].wbones, vec![2, 3, 1, 4]);
    // 截断到 4 条后再按剩余权重之和归一化（0.9）。
    for (got, want) in model.vertices[0]
        .wweights
        .iter()
        .zip([0.3, 0.25, 0.2, 0.15])
    {
        assert!(
            (got - want as f32 / 0.9f32).abs() < 1e-6,
            "wweights 归一化不对：{got} vs {}",
            want as f32 / 0.9f32
        );
    }
    // 顶点 1：无效骨索引被过滤后剩一条，归一化成权重 1。
    assert_eq!(model.vertices[1].wtype, 0);
    assert_eq!(model.vertices[1].wbones, vec![1]);
    assert!(model.vertices[1].wweights.is_empty());
    // 顶点 2：没有权重 → 回退到骨 0、权重 1。
    assert_eq!(model.vertices[2].wtype, 0);
    assert_eq!(model.vertices[2].wbones, vec![0]);
    // 顶点 3：BDEF2 只存第一个权重。
    assert_eq!(model.vertices[3].wtype, 1);
    assert_eq!(model.vertices[3].wbones, vec![0, 1]);
    assert_eq!(model.vertices[3].wweights, vec![0.25]);
    // 面：越界的第 3 个三角形被跳过；自动判定与法线同向、不反转绕序。
    assert_eq!(model.faces, vec![0, 1, 2, 0, 2, 3]);
    assert!(
        messages.iter().any(|(m, t)| t.as_deref() == Some("info")
            && m.starts_with("提示：1 条第 5 及以后的骨骼权重被丢弃")),
        "缺少权重丢弃日志：{messages:?}"
    );
    assert!(messages
        .iter()
        .any(|(m, _)| m.contains("与法线同向 2 面 / 反向 0 面")));
    // 材质：无名 → mat0；不连续段；面数字段是索引数（×3）。
    assert_eq!(model.materials.len(), 2);
    assert_eq!(model.materials[0].name, "mat0");
    assert_eq!(model.materials[0].name_en, "mat0");
    assert_eq!(model.materials[1].name, "MI_X");
    assert_eq!(
        model.materials.iter().map(|m| m.faces).collect::<Vec<_>>(),
        vec![3, 3]
    );
    assert!(messages
        .iter()
        .any(|(m, _)| m.contains("1 个材质的面区间不连续")));
    // 骨质顺序：DFS 根先，自父骨当根，环里漏掉的补到最后；重复名加后缀。
    let names: Vec<&str> = model.bones.iter().map(|b| b.name.as_str()).collect();
    assert_eq!(
        names,
        vec!["root", "dup", "bone", "dup_1", "self", "cycle_a", "cycle_b"]
    );
    let dup1 = model.bones.iter().find(|b| b.name == "dup_1").unwrap();
    assert_eq!(dup1.name_en, "dup");
    assert_eq!(dup1.parent, 0);
    // 源局部位置 (0,0,20) → 换轴 (0,20,0) × 1/8 → 再加默认居中偏移 (-0.5, 0, 0.5)。
    assert_eq!(dup1.pos, [-0.5, 2.5, 0.5]);
    let selfb = model.bones.iter().find(|b| b.name == "self").unwrap();
    assert_eq!(selfb.parent, 4, "自父骨的 parent 指向自己");
    assert_eq!(selfb.tail_kind, 0);
    match selfb.tail {
        Tail::Offset(v) => assert_eq!(v, [0.0, 1.0, 0.0]),
        Tail::Bone(i) => panic!("自父骨尾部应为偏移，得到骨骼 {i}"),
    }
    // 表情：重名加后缀、空名 → bone、无效/零位移被跳过、panel 按原名判定。
    let mnames: Vec<&str> = model.morphs.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(
        mnames,
        vec!["eyeBlinkLeft", "eyeBlinkLeft_1", "mouth_a", "bone"]
    );
    let panels: Vec<u8> = model.morphs.iter().map(|m| m.panel).collect();
    assert_eq!(panels, vec![2, 2, 3, 4]);
    assert_eq!(model.morphs[0].name_en, "eyeBlinkLeft");
    assert_eq!(model.morphs[0].offsets.len(), 2, "零位移与越界顶点被跳过");
    match &model.morphs[0].offsets[0] {
        MorphOffset::Vertex { index, value } => {
            assert_eq!(*index, 0);
            // 位移只换轴 + 缩放（1/8），不加居中平移。
            assert_eq!(*value, [0.0, -0.125, 0.0]);
        }
        other => panic!("期望顶点表情，得到 {other:?}"),
    }
    match &model.morphs[0].offsets[1] {
        MorphOffset::Vertex { index, value } => {
            assert_eq!(*index, 3);
            assert_eq!(*value, [0.5 / 8.0, 0.0, 0.0]);
        }
        other => panic!("期望顶点表情，得到 {other:?}"),
    }
    assert_eq!(model.morphs[3].name_en, "bone");
    assert_eq!(model.morphs[3].offsets.len(), 1);
    // 默认：不开启轮廓线 → strip_edges 把顶点 edge 置 0、材质轮廓线关闭。
    for v in &model.vertices {
        assert_eq!(v.edge, 0.0);
    }
    for m in &model.materials {
        assert_eq!(m.flag & 0x10, 0);
        assert_eq!(m.edge_size, 0.0);
        assert_eq!(m.edge_color[3], 0.0);
        assert_eq!(m.toon_flag, 0);
        assert_eq!(m.toon, -1);
    }

    // 2) mmd 缩放 + 开启轮廓线 + 双面 + 不关联贴图 + 不写追加 UV + 手动翻转 + 不居中 + 自定义标题。
    let alt_opts = BuildOptions {
        scale_mode: ScaleMode::Mmd,
        lod_index: 0,
        name: Some("AltTitle".to_string()),
        enable_edge: true,
        force_double_sided: true,
        textures: false,
        keep_add_uv: false,
        remove_alpha: true,
        flip_winding: FlipWinding::Flip,
        center: false,
        align_to: None,
    };
    let mut log = Logger::none();
    let (alt, alt_meta) = build_model(&path, &alt_opts, &mut log, None).unwrap();
    compare_model(&alt, &data["alt_model"]);
    compare_meta(&alt_meta, &data["alt_meta"]);
    assert_eq!(alt.name, "AltTitle");
    assert_eq!(alt.add_uv, 0);
    assert!(alt.vertices.iter().all(|v| v.edge == 1.0));
    for m in &alt.materials {
        assert_eq!(m.flag & 0x10, 0x10, "开启轮廓线标记");
        assert_eq!(m.flag & 0x01, 0x01, "强制双面");
        assert_eq!(m.edge_size, 1.0);
        assert_eq!(m.edge_color, [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(m.toon_flag, 0);
        assert_eq!(m.toon, -1);
    }
    // 手动翻转绕序：面 (0,1,2)/(0,2,3) 变成 (2,1,0)/(3,2,0)。
    assert_eq!(alt.faces, vec![2, 1, 0, 3, 2, 0]);
    // 源高处（pmx y 最大 = 源 z 最大 = 8cm）→ mmd 归一化到 20 单位，scale = 2.5。
    assert_eq!(alt_meta.stats.scale, 2.5);
    assert_eq!(alt_meta.stats.src_height, 8.0);
    close(
        alt_meta.stats.height,
        &data["alt_meta"]["stats"]["height"],
        1e-9,
        "alt height",
    );
    assert!(!alt_meta.stats.aligned);

    // 3) keep_add_uv=false：不写附加 UV。
    let no_uv_opts = BuildOptions {
        keep_add_uv: false,
        ..BuildOptions::default()
    };
    let (no_uv, no_uv_meta) = build_model(&path, &no_uv_opts, &mut log, None).unwrap();
    compare_model(&no_uv, &data["no_uv_model"]);
    compare_meta(&no_uv_meta, &data["no_uv_meta"]);
    assert_eq!(no_uv.add_uv, 0);
    assert!(no_uv.vertices.iter().all(|v| v.add_uv.is_empty()));

    // 4) 对齐参考不存在：build_model 不失败，仅回退到自身原点。
    let bad_align_opts = BuildOptions {
        align_to: Some(work.join("missing_reference.uemodel")),
        ..BuildOptions::default()
    };
    let mut log2 = Logger::none();
    let (bad_model, bad_meta) = build_model(&path, &bad_align_opts, &mut log2, None).unwrap();
    assert_eq!(bad_model.vertices.len(), model.vertices.len());
    assert!(!bad_meta.stats.aligned);
    assert_eq!(bad_meta.stats.align_off, [0.0, 0.0, 0.0]);
    let _ = fs::remove_dir_all(&work);
}

// ------------------------------------------------------ 纯逻辑：对齐投票 --

fn bone(name: &str, parent: i32, pos: [f32; 3]) -> uemodelio::Bone {
    uemodelio::Bone {
        name: name.to_string(),
        parent,
        pos,
        rot: [0.0, 0.0, 0.0, 1.0],
        scale: [1.0, 1.0, 1.0],
    }
}

fn model_with_bones(bones: Vec<uemodelio::Bone>) -> uemodelio::UEModel {
    let mut m = uemodelio::UEModel::default();
    m.skeleton.bones = bones;
    m
}

#[test]
fn find_align_offset_token_matching_voting_and_guards() {
    // 参考：整身骨架（世界坐标）。部件：名字带 _adjust、位置平移 [10, 20, 30]。
    let reference = model_with_bones(vec![
        bone("Root", -1, [0.0, 0.0, 0.0]),
        bone("Bip001-Spine", 0, [0.0, 0.0, 90.0]),
        bone("Bip001-Spine1", 1, [0.0, 0.0, 10.0]),
        bone("Bip001-L-Clavicle", 2, [5.0, 0.0, 30.0]),
        bone("Bip001-L-UpperArm", 3, [10.0, 0.0, 0.0]),
        bone("Bip001-Head", 2, [0.0, 0.0, 48.0]),
        bone("Bip001-L-Hand", 4, [40.0, 0.0, -30.0]),
    ]);
    let shift = [10.0f32, 20.0, 30.0];
    let shifted = |p: [f32; 3]| [p[0] + shift[0], p[1] + shift[1], p[2] + shift[2]];
    // 部件骨同样带父子层级：局部坐标是「目标世界位置 - 父世界位置」。
    let part = model_with_bones(vec![
        bone("clavicle_l_adjust", -1, shifted([5.0, 0.0, 130.0])),
        bone("upperarm_l_adjust", 0, [10.0, 0.0, 0.0]),
        bone("head_adjust", 0, [-5.0, 0.0, 18.0]),
        bone("hand_l_adjust", 0, [50.0, 0.0, -30.0]),
    ]);
    let mut log = Logger::none();
    let ar = find_align_offset(&part, &reference, &mut log);
    let off = ar.offset.expect("4 根骨一致命中，应可对齐");
    for i in 0..3 {
        assert!(
            (off[i] + shift[i] as f64).abs() < 1e-9,
            "offset[{i}]={} 期望 {}",
            off[i],
            -shift[i]
        );
    }
    assert_eq!(ar.hits, 4);
    assert_eq!(ar.matched, 4);
    assert_eq!(ar.total, 4);

    // 只有 2 根匹配 → 票数不足，返回 None 但 hits/matched/total 仍如实计数。
    let two = model_with_bones(vec![
        bone("clavicle_l_adjust", -1, shifted([5.0, 0.0, 130.0])),
        bone("head_adjust", -1, shifted([0.0, 0.0, 148.0])),
        bone("unrelated_bone", -1, [0.0, 0.0, 0.0]),
    ]);
    let ar2 = find_align_offset(&two, &reference, &mut log);
    assert!(ar2.offset.is_none());
    assert_eq!(ar2.hits, 2);
    assert_eq!(ar2.total, 3);
    assert_eq!(ar2.matched, 2);

    // 完全没有同名/相近骨 → hits 0、total 为部件骨数。
    let none = model_with_bones(vec![
        bone("zzz_qqq", -1, [0.0; 3]),
        bone("www_eee", -1, [1.0, 2.0, 3.0]),
    ]);
    let ar3 = find_align_offset(&none, &reference, &mut log);
    assert!(ar3.offset.is_none());
    assert_eq!(ar3.hits, 0);
    assert_eq!(ar3.total, 2);

    // 重复骨名时参考索引取层级靠上的第一根；token 有歧义时同样取第一根。
    let dup_ref = model_with_bones(vec![
        bone("Bip001-Spine", -1, [0.0, 0.0, 90.0]),
        bone("Bip001-Spine", -1, [50.0, 0.0, 90.0]),
        bone("Bip001-Head", -1, [0.0, 0.0, 148.0]),
        bone("Bip001-L-Hand", -1, [55.0, 0.0, 100.0]),
    ]);
    let dup_part = model_with_bones(vec![
        bone("spine_01_adjust", -1, [0.0, 0.0, 90.0]),
        bone("head_adjust", -1, [0.0, 0.0, 148.0]),
        bone("hand_l_adjust", -1, [55.0, 0.0, 100.0]),
    ]);
    let ar4 = find_align_offset(&dup_part, &dup_ref, &mut log);
    let off4 = ar4.offset.expect("token 匹配应命中上层 spine");
    assert!(off4.iter().all(|x| x.abs() < 1e-9), "offset={off4:?}");
    assert_eq!(ar4.hits, 3);

    // 方向守卫：把部件当参考（参考骨架跨度明显更小）应拒绝对齐。
    let small_ref = model_with_bones(vec![
        bone("clavicle_l_adjust", -1, [5.0, 0.0, 130.0]),
        bone("upperarm_l_adjust", -1, [15.0, 0.0, 130.0]),
        bone("head_adjust", -1, [0.0, 0.0, 148.0]),
    ]);
    let big_part = model_with_bones(vec![
        bone("Bip001-L-Clavicle", -1, [5.0, 0.0, 130.0]),
        bone("Bip001-L-UpperArm", -1, [15.0, 0.0, 130.0]),
        bone("Bip001-Head", -1, [0.0, 0.0, 148.0]),
        bone("Bip001-L-Hand", -1, [55.0, 0.0, 100.0]),
        bone("extra_a", -1, [55.0, 50.0, 40.0]),
    ]);
    let ar5 = find_align_offset(&big_part, &small_ref, &mut log);
    assert!(ar5.offset.is_none(), "参考骨架更挤时应拒绝（方向可能选反）");
    assert_eq!(ar5.total, 5);
}
