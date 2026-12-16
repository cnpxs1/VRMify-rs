//! 材质模块的单元测试（对应 Python `tests/test_materials_mesh.py` 里与材质相关的用例）。

use std::collections::BTreeMap;

use serde_json::Value;
use vrmify_core::flat::{FlatMorph, MaterialOp};
use vrmify_core::logging::Logger;
use vrmify_core::materials::{self, MaterialBuilder, MaterialBuilderOptions};
use vrmify_formats::model::{Bone, Material, Model, Tail, Vertex};
use vrmify_formats::vrmio::{self, GlbBuilder};

fn material(name: &str, alpha: f32, flag: u8, faces: i32) -> Material {
    Material {
        name: name.to_string(),
        name_en: name.to_string(),
        diffuse: [1.0, 1.0, 1.0, alpha],
        specular: [0.0, 0.0, 0.0],
        shininess: 5.0,
        ambient: [0.5, 0.5, 0.5],
        flag,
        edge_color: [0.0, 0.0, 0.0, 1.0],
        edge_size: 0.0,
        tex: -1,
        sph: -1,
        sph_mode: 0,
        toon_flag: 1,
        toon: 10,
        memo: String::new(),
        faces,
    }
}

fn vertex(pos: [f32; 3], normal: [f32; 3], uv: [f32; 2], bones: Vec<i32>) -> Vertex {
    Vertex {
        pos,
        normal,
        uv,
        add_uv: Vec::new(),
        wtype: 0,
        wbones: bones,
        wweights: Vec::new(),
        sdef: None,
        edge: 1.0,
    }
}

fn bone(name: &str, pos: [f32; 3], tail: Tail, tail_kind: u8) -> Bone {
    Bone {
        name: name.to_string(),
        name_en: name.to_string(),
        pos,
        parent: -1,
        layer: 0,
        flag: 0,
        tail_kind,
        tail,
        inherit_rot: None,
        inherit_mov: None,
        fixed_axis: None,
        local_axis: None,
        external: None,
        ik: None,
    }
}

fn op(mat: i32, kind: u8, vals: [f32; 28], rate: f64) -> MaterialOp {
    MaterialOp {
        mat,
        op: kind,
        values: vals,
        rate,
    }
}

#[test]
fn lin_rgb_and_mmd_color_match_python() {
    let lin = materials::lin(0.5);
    assert!((lin - 0.21404114048223255).abs() < 1e-15);
    assert_eq!(materials::lin(0.0), 0.0);
    assert_eq!(materials::lin(-1.0), 0.0);
    assert_eq!(materials::lin(2.0), 1.0);
    assert!((materials::lin(0.04045) - 0.0031308049535603713).abs() < 1e-15);

    let rgb = materials::lin_rgb(&[0.5, 1.0, 0.0, 0.7]);
    assert_eq!(rgb.len(), 4);
    assert!((rgb[0] - 0.21404).abs() < 1e-15);
    assert_eq!(rgb[1], 1.0);
    assert_eq!(rgb[2], 0.0);
    assert_eq!(rgb[3], 0.7);

    let c = materials::mmd_color([1.0, 0.5, 0.2, 0.7], [0.1, 0.2, 0.3]);
    assert!((c[0] - 0.7).abs() < 1e-8);
    assert!((c[1] - 0.5).abs() < 1e-8);
    assert!((c[2] - 0.42).abs() < 1e-7);
    assert!((c[3] - 0.7).abs() < 1e-7);

    let m = material("a", 0.7, 0, 3);
    assert!((materials::m_alpha(&m) - 0.7).abs() < 1e-7);
}

#[test]
fn toon_shading_shared_toon_matches_python() {
    // Python：共享 toon01～06 都是 [亮]*16 + [暗]*16。
    let white = [1.0f64, 1.0, 1.0];
    let gray = [205.0 / 255.0, 205.0 / 255.0, 205.0 / 255.0];
    let mut col = vec![white; 16];
    col.extend(std::iter::repeat(gray).take(16));
    let r = materials::toon_shading(&col).unwrap();
    assert_eq!(r.lit, white);
    for k in 0..3 {
        assert!((r.dark[k] - gray[k]).abs() < 1e-15);
    }
    assert!((r.shift - 0.032258064516129004).abs() < 1e-15);
    assert_eq!(r.toony, 1.0);

    // 从白到黑的 10 级线性渐变：Python 给 shift=0.11111111111111116, toony 同值。
    let col: Vec<[f64; 3]> = (0..10)
        .rev()
        .map(|v| {
            let x = v as f64 / 9.0;
            [x, x, x]
        })
        .collect();
    let r = materials::toon_shading(&col).unwrap();
    assert!((r.shift - 0.11111111111111116).abs() < 1e-15);
    assert!((r.toony - 0.11111111111111116).abs() < 1e-15);

    // 纯色渐变：无阴影。
    let flat = materials::toon_shading(&[[0.4, 0.4, 0.4]; 8]).unwrap();
    assert_eq!(flat.shift, 0.0);
    assert_eq!(flat.toony, 0.9);
    assert_eq!(flat.lit, flat.dark);
    assert!(materials::toon_shading(&[]).is_none());
}

#[test]
fn morph_material_multiply_add_and_rate() {
    let m = material("a", 1.0, 0, 3);
    let mut m2 = m.clone();
    m2.diffuse = [1.0, 0.8, 0.4, 1.0];
    m2.ambient = [0.2, 0.3, 0.4];

    let mut vals = [0.0f32; 28];
    vals[..4].copy_from_slice(&[0.5, 1.0, 1.0, 0.5]);
    vals[8..11].copy_from_slice(&[0.5, 2.0, 1.0]);
    let r = materials::morph_material(&m2, &[op(2, 0, vals, 1.0)], 2).unwrap();
    for (got, want) in r.0.iter().zip([0.5, 0.8, 0.4, 0.5]) {
        assert!((got - want).abs() < 1e-7);
    }
    assert!((r.1[0] - 0.1).abs() < 1e-7);
    assert!((r.1[1] - 0.6).abs() < 1e-7);
    assert!((r.1[2] - 0.4).abs() < 1e-7);

    // 没有作用到这个材质 → None。
    assert!(materials::morph_material(&m2, &[op(1, 0, vals, 1.0)], 2).is_none());
    // -1 作用到所有材质。
    assert!(materials::morph_material(&m2, &[op(-1, 0, vals, 1.0)], 2).is_some());

    // 加算 -0.5 + 比率 0.5：alpha 1.0 → 0.75。
    let mut add = [0.0f32; 28];
    add[3] = -0.5;
    let r = materials::morph_material(&m2, &[op(0, 1, add, 0.5)], 0).unwrap();
    assert!((r.0[3] - 0.75).abs() < 1e-7);

    // 多次操作按顺序累加，并夹到 0..1。
    let mut add2 = [0.0f32; 28];
    add2[0] = 0.5;
    let r = materials::morph_material(
        &m2,
        &[op(0, 1, add2, 1.0), op(0, 1, add2, 1.0)],
        0,
    )
    .unwrap();
    assert_eq!(r.0[0], 1.0);
}

fn flat_with_ops(ops: Vec<MaterialOp>) -> FlatMorph {
    FlatMorph {
        name: "表情".to_string(),
        deltas: BTreeMap::new(),
        ops,
        uvs: BTreeMap::new(),
    }
}

#[test]
fn dead_alpha0_materials_prunes_only_unreachable_hidden() {
    let mut model = Model::new("dead");
    model.materials = vec![
        material("可见", 1.0, 0, 3),
        material("死", 0.0, 0, 3),
        material("可显示", 0.0, 0, 3),
        material("无面", 0.0, 0, 0),
    ];
    // flat 为空：m1、m2 都是死材质。
    let dead = materials::dead_alpha0_materials(&model, &[]);
    assert_eq!(dead.iter().copied().collect::<Vec<_>>(), vec![1, 2]);

    // 加算把 m2 的 alpha 从 0 抬到 1：m2 被保留。
    let mut add = [0.0f32; 28];
    add[3] = 1.0;
    let flat = vec![flat_with_ops(vec![op(2, 1, add, 1.0)])];
    let dead = materials::dead_alpha0_materials(&model, &flat);
    assert_eq!(dead.iter().copied().collect::<Vec<_>>(), vec![1]);

    // 全部有面的材质都是死材质时，至少保留一个，返回空集合。
    let mut model2 = Model::new("all_dead");
    model2.materials = vec![material("a", 0.0, 0, 3), material("b", 0.0, 0, 3)];
    assert!(materials::dead_alpha0_materials(&model2, &[]).is_empty());
}

#[test]
fn inner_mouth_names_match_python() {
    for name in ["口内", "口腔", "口", "teeth", "tongue", "inner_mouth", "口裏"] {
        let m = material(name, 1.0, 0, 3);
        assert!(materials::is_inner_mouth(&m), "{}", name);
    }
    for name in ["顔", "Face", "Hair", "口紅", "袖口"] {
        let m = material(name, 1.0, 0, 3);
        assert!(!materials::is_inner_mouth(&m), "{}", name);
    }
}

fn sphere(
    center: [f64; 3],
    radius: f64,
    bone: i32,
    flip: bool,
    n: usize,
) -> (Vec<Vertex>, Vec<u32>) {
    let mut verts = Vec::new();
    let mut faces = Vec::new();
    for i in 0..=n {
        let th = std::f64::consts::PI * i as f64 / n as f64;
        for j in 0..2 * n {
            let ph = std::f64::consts::PI * j as f64 / n as f64;
            let d = [
                th.sin() * ph.cos(),
                th.cos(),
                th.sin() * ph.sin(),
            ];
            let pos = [
                (center[0] + radius * d[0]) as f32,
                (center[1] + radius * d[1]) as f32,
                (center[2] + radius * d[2]) as f32,
            ];
            let normal = [
                (if flip { -d[0] } else { d[0] }) as f32,
                (if flip { -d[1] } else { d[1] }) as f32,
                (if flip { -d[2] } else { d[2] }) as f32,
            ];
            verts.push(vertex(pos, normal, [0.0, 0.0], vec![bone]));
        }
    }
    for i in 0..n {
        for j in 0..2 * n {
            let a = (i * 2 * n + j) as u32;
            let b = (i * 2 * n + (j + 1) % (2 * n)) as u32;
            let c = a + 2 * n as u32;
            let e = b + 2 * n as u32;
            for tri in [[a, b, c], [b, e, c]] {
                if flip {
                    faces.extend([tri[2], tri[1], tri[0]]);
                } else {
                    faces.extend(tri);
                }
            }
        }
    }
    (verts, faces)
}

#[test]
fn one_sided_layers_detects_outline_shell() {
    let mut model = Model::new("hull");
    model.bones = vec![
        bone("頭", [0.0, 10.0, 0.0], Tail::Offset([0.0, 0.1, 0.0]), 0),
        bone("玉", [5.0, 0.0, 0.0], Tail::Offset([0.0, 0.1, 0.0]), 0),
    ];
    let mut counts = Vec::new();
    for (name, center, radius, bone_idx, flip) in [
        ("顔", [0.0, 10.0, 0.0], 1.0, 0, false),
        ("顔エッジ", [0.0, 10.0, 0.0], 1.02, 0, true),
        ("裏返し", [5.0, 0.0, 0.0], 1.0, 1, true),
    ] {
        let (verts, faces) = sphere(center, radius, bone_idx, flip, 12);
        let count = faces.len() as i32;
        counts.push(count);
        let base = model.vertices.len() as u32;
        model.vertices.extend(verts);
        model.faces.extend(faces.into_iter().map(|x| x + base));
        model.materials.push(material(name, 1.0, 0, count));
    }
    assert_eq!(counts.iter().sum::<i32>() as usize, model.faces.len());
    let layers = materials::one_sided_layers(&model);
    assert_eq!(layers.keys().copied().collect::<Vec<_>>(), vec![1]);
    model.materials[1].flag = 1;
    assert!(materials::one_sided_layers(&model).is_empty());
}

fn sheet(
    z: f64,
    flip: bool,
    nx: usize,
    ny: usize,
    x0: f64,
    y0: f64,
    w: f64,
    h: f64,
) -> (Vec<Vertex>, Vec<u32>) {
    let mut verts = Vec::new();
    let mut faces = Vec::new();
    let nrm = [0.0f32, 0.0, if flip { -1.0 } else { 1.0 }];
    for iy in 0..=ny {
        for ix in 0..=nx {
            let u = ix as f64 / nx as f64;
            let v = iy as f64 / ny as f64;
            verts.push(vertex(
                [(x0 + w * u) as f32, (y0 + h * v) as f32, z as f32],
                nrm,
                [u as f32, v as f32],
                vec![0],
            ));
        }
    }
    for iy in 0..ny {
        for ix in 0..nx {
            let a = (iy * (nx + 1) + ix) as u32;
            let b = a + 1;
            let c = a + (nx + 1) as u32;
            let e = c + 1;
            for tri in [[a, b, c], [b, e, c]] {
                if flip {
                    faces.extend([tri[2], tri[1], tri[0]]);
                } else {
                    faces.extend(tri);
                }
            }
        }
    }
    (verts, faces)
}

fn add_parts(
    model: &mut Model,
    name: &str,
    alpha: f32,
    parts: Vec<(Vec<Vertex>, Vec<u32>)>,
    flag: u8,
) {
    let f0 = model.faces.len() as i32;
    for (verts, faces) in parts {
        let base = model.vertices.len() as u32;
        model.vertices.extend(verts);
        model.faces.extend(faces.into_iter().map(|x| x + base));
    }
    let faces = model.faces.len() as i32 - f0;
    model.materials.push(material(name, alpha, flag, faces));
}

fn build_double_walled_model() -> Model {
    let mut model = Model::new("double_walled");
    model.bones = vec![bone(
        "頭",
        [0.0, 10.0, 0.0],
        Tail::Offset([0.0, 0.1, 0.0]),
        0,
    )];
    add_parts(
        &mut model,
        "身体_锚点",
        1.0,
        vec![sheet(0.0, false, 2, 2, -10.0, 0.0, 1.0, 20.0)],
        0,
    );
    add_parts(
        &mut model,
        "水手服2",
        0.6,
        vec![
            sheet(0.05, false, 6, 6, 0.0, 10.0, 2.0, 2.0),
            sheet(0.0, true, 6, 6, 0.0, 10.0, 2.0, 2.0),
        ],
        1,
    );
    add_parts(
        &mut model,
        "零厚双层",
        0.6,
        vec![
            sheet(0.0, false, 6, 6, 4.0, 10.0, 2.0, 2.0),
            sheet(0.0, true, 6, 6, 4.0, 10.0, 2.0, 2.0),
        ],
        1,
    );
    add_parts(
        &mut model,
        "单层薄纱",
        0.5,
        vec![sheet(0.0, false, 6, 6, 8.0, 10.0, 2.0, 2.0)],
        1,
    );
    add_parts(
        &mut model,
        "面对面褶皱",
        0.5,
        vec![
            sheet(0.0, false, 6, 6, 12.0, 10.0, 2.0, 2.0),
            sheet(0.05, true, 6, 6, 12.0, 10.0, 2.0, 2.0),
        ],
        1,
    );
    add_parts(
        &mut model,
        "皮肤",
        1.0,
        vec![sheet(0.0, false, 6, 6, 16.0, 10.0, 2.0, 2.0)],
        0,
    );
    add_parts(
        &mut model,
        "丝袜",
        0.6,
        vec![sheet(0.02, false, 6, 6, 16.0, 10.0, 2.0, 2.0)],
        1,
    );
    add_parts(
        &mut model,
        "分体_外",
        0.6,
        vec![sheet(0.04, false, 6, 6, 20.0, 10.0, 2.0, 2.0)],
        1,
    );
    add_parts(
        &mut model,
        "分体_内",
        0.6,
        vec![sheet(0.0, true, 6, 6, 20.0, 10.0, 2.0, 2.0)],
        0,
    );
    model
}

fn find_material(materials: &[Value], name: &str) -> usize {
    materials
        .iter()
        .position(|m| m["name"].as_str() == Some(name))
        .unwrap_or_else(|| panic!("找不到材质 {}", name))
}

#[test]
fn double_walled_blend_closes_double_sided() {
    let model = build_double_walled_model();
    for is1 in [true, false] {
        let mut gb = GlbBuilder::new();
        let mut mb = MaterialBuilder::new(
            &model,
            ".",
            &mut gb,
            is1,
            &[],
            MaterialBuilderOptions::default(),
        );
        for i in 0..model.materials.len() {
            mb.make(i, &model.materials[i]);
        }
        mb.finalize();
        let mats = &mb.materials;
        for name in ["水手服2", "零厚双层", "分体_外"] {
            let gi = find_material(mats, name);
            assert_eq!(mats[gi]["doubleSided"].as_bool(), Some(false), "{}", name);
        }
        for name in ["单层薄纱", "面对面褶皱", "丝袜"] {
            let gi = find_material(mats, name);
            assert_eq!(mats[gi]["doubleSided"].as_bool(), Some(true), "{}", name);
        }
        if !is1 {
            let gi = find_material(mats, "水手服2");
            assert_eq!(
                mb.props_0x[gi]["floatProperties"]["_CullMode"].as_f64(),
                Some(2.0)
            );
            let gi = find_material(mats, "单层薄纱");
            assert_eq!(
                mb.props_0x[gi]["floatProperties"]["_CullMode"].as_f64(),
                Some(0.0)
            );
        }
        let mut logs: Vec<String> = Vec::new();
        {
            let mut sink = |msg: &str, _tag: Option<&str>| logs.push(msg.to_string());
            let mut logger = Logger::new(&mut sink);
            mb.log_summary(&mut logger);
        }
        assert!(logs.iter().any(|s| s.contains("水手服2")), "{:?}", logs);
    }

    let mut model = build_double_walled_model();
    for m in &mut model.materials {
        m.flag = 0;
    }
    let mut gb = GlbBuilder::new();
    let opts = MaterialBuilderOptions {
        force_double_sided: true,
        ..Default::default()
    };
    let mut mb = MaterialBuilder::new(&model, ".", &mut gb, true, &[], opts);
    for i in 0..model.materials.len() {
        mb.make(i, &model.materials[i]);
    }
    mb.finalize();
    for name in ["水手服2", "零厚双层", "分体_外", "分体_内"] {
        let gi = find_material(&mb.materials, name);
        assert_eq!(
            mb.materials[gi]["doubleSided"].as_bool(),
            Some(false),
            "{}",
            name
        );
    }
    for name in ["单层薄纱", "面对面褶皱", "丝袜"] {
        let gi = find_material(&mb.materials, name);
        assert_eq!(
            mb.materials[gi]["doubleSided"].as_bool(),
            Some(true),
            "{}",
            name
        );
    }
}

#[test]
fn double_walled_blend_caps_radius_on_tall_model() {
    let mut model = Model::new("tall");
    add_parts(
        &mut model,
        "tall_anchor",
        1.0,
        vec![sheet(0.0, false, 2, 2, -50.0, 0.0, 2.0, 200.0)],
        0,
    );
    add_parts(
        &mut model,
        "wide_gap",
        1.0,
        vec![
            sheet(1.3, false, 4, 4, 0.0, 10.0, 2.0, 2.0),
            sheet(0.0, true, 4, 4, 0.0, 10.0, 2.0, 2.0),
        ],
        0,
    );
    add_parts(
        &mut model,
        "thin_double",
        1.0,
        vec![
            sheet(0.5, false, 4, 4, 10.0, 10.0, 2.0, 2.0),
            sheet(0.0, true, 4, 4, 10.0, 10.0, 2.0, 2.0),
        ],
        0,
    );
    let capped = materials::double_walled_blend(&model, &[1, 2], None, Some(0.01));
    assert!(!capped.contains_key(&1));
    assert!(capped.contains_key(&2));
    let uncapped = materials::double_walled_blend(&model, &[1, 2], None, None);
    assert!(uncapped.contains_key(&1));
    assert!(uncapped.contains_key(&2));
}

#[test]
fn only_covered_uv_area_counts() {
    let dir = std::env::temp_dir().join(format!(
        "vrmify_core_materials_alpha_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut rgba = Vec::with_capacity(64 * 64 * 4);
    for _y in 0..64 {
        for x in 0..64 {
            let a: u8 = if x < 32 {
                255
            } else if x < 48 {
                128
            } else {
                0
            };
            rgba.extend_from_slice(&[200, 120, 90, a]);
        }
    }
    let png = vrmio::png_from_rgba(64, 64, &rgba);
    std::fs::write(dir.join("atlas.png"), &png).unwrap();

    let quad = |u0: f32, u1: f32| -> Vec<Vertex> {
        [
            (u0, 0.1),
            (u1, 0.1),
            (u1, 0.9),
            (u0, 0.9),
        ]
        .iter()
        .map(|&(u, v)| vertex([0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [u, v], vec![]))
        .collect()
    };
    let mut model = Model::new("uv_alpha");
    model.vertices = [
        quad(0.05, 0.45),
        quad(0.55, 0.70),
        quad(0.80, 0.95),
    ]
    .concat();
    for q in 0..3u32 {
        let b = 4 * q;
        model
            .faces
            .extend([b, b + 1, b + 2, b, b + 2, b + 3]);
    }
    model.materials = ["body", "veil", "emote"]
        .iter()
        .map(|name| {
            let mut m = material(name, 1.0, 0, 6);
            m.tex = 0;
            m
        })
        .collect();
    model.textures = vec!["atlas.png".to_string()];
    let cards = model.materials.clone();
    let mut gb = GlbBuilder::new();
    let mut mb = MaterialBuilder::new(
        &model,
        &dir,
        &mut gb,
        true,
        &[],
        MaterialBuilderOptions::default(),
    );
    mb.resolve_tex(0);
    let mut modes = Vec::new();
    for (i, m) in cards.iter().enumerate() {
        modes.push(mb.alpha_mode(i, m));
    }
    assert_eq!(modes, vec!["OPAQUE", "BLEND", "BLEND"]);
    assert_eq!(mb.alpha_by_uv, 1);
    drop(mb);
    let _ = std::fs::remove_dir_all(&dir);
}
