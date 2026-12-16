//! 表情展开 / 命名识别 / 组合预设 / 骨骼烘焙 / 视线拆场 / 补充表情的单元测试。
//!
//! 主要用例移植自 `tests/test_expressions.py`，合成模型用最小化的内存 `Model`
//! 代替 PMX 文件读写；另补了一部分 Python 测试没有直接覆盖的纯函数用例。

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use serde_json::Value;
use vrmify_core::expressions::{self, BuildExpressionsOptions, Lookup};
use vrmify_core::flat::{FlatMorph, MaterialOp};
use vrmify_core::logging::Logger;
use vrmify_core::materials::{MaterialBuilder, MaterialBuilderOptions};
use vrmify_core::mesh::Prim;
use vrmify_core::morphbake::{self, BoneBaker, Deltas};
use vrmify_formats::model::{Bone, Material, Model, Morph, MorphOffset, Tail, Vertex};
use vrmify_formats::vrmio::GlbBuilder;

fn bone(name: &str, parent: i32, pos: [f32; 3]) -> Bone {
    Bone {
        name: name.to_string(),
        name_en: String::new(),
        pos,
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

fn vertex(pos: [f32; 3]) -> Vertex {
    Vertex {
        pos,
        normal: [0.0, 0.0, 1.0],
        uv: [0.0, 0.0],
        add_uv: Vec::new(),
        wtype: 0,
        wbones: Vec::new(),
        wweights: Vec::new(),
        sdef: None,
        edge: 0.0,
    }
}

fn material(name: &str, faces: i32) -> Material {
    Material {
        name: name.to_string(),
        name_en: String::new(),
        diffuse: [1.0, 1.0, 1.0, 1.0],
        specular: [0.0, 0.0, 0.0],
        shininess: 0.0,
        ambient: [0.0, 0.0, 0.0],
        flag: 0,
        edge_color: [0.0, 0.0, 0.0, 1.0],
        edge_size: 0.0,
        tex: -1,
        sph: -1,
        sph_mode: 0,
        toon_flag: 0,
        toon: -1,
        memo: String::new(),
        faces,
    }
}

fn morph(name: &str, panel: u8, kind: u8, offsets: Vec<MorphOffset>) -> Morph {
    Morph {
        name: name.to_string(),
        name_en: name.to_string(),
        panel,
        kind,
        offsets,
    }
}

fn v_offset(index: u32, value: [f32; 3]) -> MorphOffset {
    MorphOffset::Vertex { index, value }
}

fn bone_offset(index: i32, translation: [f32; 3], rotation: [f32; 4]) -> MorphOffset {
    MorphOffset::Bone {
        index,
        translation,
        rotation,
    }
}

// ---------------------------------------------------------------- 命名识别 --

#[test]
fn key_normalizes_width_case_prefix_and_side_suffix() {
    assert_eq!(expressions::_key("ｷﾘｯ"), "キリッ");
    assert_eq!(expressions::_key("キリッ"), "キリッ");
    assert_eq!(expressions::_key("にこり２"), "にこり2");
    assert_eq!(expressions::_key("にこり2"), "にこり2");
    assert_eq!(expressions::_key("blendShape.eyeBlink_L"), "eyeblinkleft");
    assert_eq!(expressions::_key("vrc.v_aa"), "vaa");
    assert_eq!(expressions::_key("EyeBlink_R"), "eyeblinkright");
    assert_eq!(expressions::_key("左眨眼"), "左眨眼");
    assert_eq!(expressions::_key(" ∧ "), "∧");
    assert_eq!(expressions::key("ｷﾘｯ"), "キリッ");
}

#[test]
fn preset_en_matches_python_cases() {
    let cases_1 = [
        ("MTH_A", Some("aa")),
        ("Fcl_MTH_E", Some("ee")),
        ("vrc.v_oh", Some("oh")),
        ("EYE_DEF_C", Some("blink")),
        ("Fcl_EYE_Close_L", Some("blinkLeft")),
        ("Blink_R", Some("blinkRight")),
        ("Fcl_ALL_Joy", Some("happy")),
        ("Head_02_MouthOpen", Some("aa")),
        ("happy", Some("happy")),
    ];
    for (name, want) in cases_1 {
        assert_eq!(
            expressions::_preset_en(name, true).as_deref(),
            want,
            "{name}"
        );
    }
    assert_eq!(
        expressions::_preset_en("Fcl_ALL_Joy", false).as_deref(),
        Some("joy")
    );
    assert_eq!(
        expressions::_preset_en("vrc.blink_left", false).as_deref(),
        Some("blink_l")
    );
    for name in [
        "MTH_SMILE1",
        "Fcl_BRW_Angry",
        "Key 1",
        "eye_a",
        "Basis",
        "EYE_SMILE1",
    ] {
        assert_eq!(expressions::_preset_en(name, true), None, "{name}");
    }
    assert_eq!(
        expressions::_preset_en("look_left", true).as_deref(),
        Some("lookLeft")
    );
    assert_eq!(
        expressions::_preset_en("look_left", false).as_deref(),
        Some("lookleft")
    );
}

#[test]
fn en_words_and_part_lookup() {
    assert_eq!(
        expressions::_en_words("Fcl_BRW_Angry"),
        vec!["fcl", "brw", "angry"]
    );
    assert_eq!(
        expressions::_en_words("Mouth_Smile1"),
        vec!["mouth", "smile"]
    );
    // Python 文档字符串约定 eyeSmileLeft → [eye, smile, left]（Python 源里那行的
    // 替换串被控制字符破坏，实际运行结果不同；这里按文档约定）。
    assert_eq!(
        expressions::_en_words("eyeSmileLeft"),
        vec!["eye", "smile", "left"]
    );
    let lk = Lookup::new([
        "Fcl_BRW_Angry",
        "Fcl_EYE_Joy",
        "Mouth_Laugh1",
        "Mouth_Smile1",
        "Eye_Smile_L",
        "Fcl_ALL_Sorrow",
    ]);
    assert_eq!(
        expressions::_en_part(&lk, "angry", 1).as_deref(),
        Some("Fcl_BRW_Angry")
    );
    assert_eq!(
        expressions::_en_part(&lk, "happy", 2).as_deref(),
        Some("Fcl_EYE_Joy")
    );
    assert_eq!(
        expressions::_en_part(&lk, "happy", 3).as_deref(),
        Some("Mouth_Smile1")
    );
    assert_eq!(expressions::_en_part(&lk, "sad", 1), None);
}

#[test]
fn lookup_variants_and_arkit_pairs() {
    let lk = expressions::Lookup::new([
        "怒りA",
        "キリッ",
        "eyeBlink_L",
        "EyeBlink_R",
        "上L",
        "にこり２",
    ]);
    assert_eq!(lk.get("怒り", None).as_deref(), Some("怒りA"));
    assert_eq!(lk.get("ｷﾘｯ", None).as_deref(), Some("キリッ"));
    assert_eq!(lk.get("にこり2", None).as_deref(), Some("にこり２"));
    assert_eq!(
        lk.all(&["eyeBlinkLeft", "eyeBlinkRight"], None),
        Some(vec!["eyeBlink_L".to_string(), "EyeBlink_R".to_string()])
    );
    assert_eq!(lk.get("上", None), None);
    assert_eq!(lk.all(&["eyeBlinkLeft", "eyeWideRight"], None), None);
    // 后缀 A 只在模型里没有不带后缀的名字时才认
    let keys: HashSet<String> = ["怒り", "あ"].iter().map(|s| s.to_string()).collect();
    assert_eq!(
        expressions::_table_preset("怒り", true, &keys, None, None, None).as_deref(),
        Some("angry")
    );
    assert_eq!(
        expressions::_table_preset("怒りA", true, &keys, None, None, None),
        None
    );
    let keys_only_a: HashSet<String> = ["あ".to_string()].into_iter().collect();
    assert_eq!(
        expressions::_table_preset("怒りA", true, &keys_only_a, None, None, None).as_deref(),
        Some("angry")
    );
    let keys2: HashSet<String> = ["怒り", "怒りA"].iter().map(|s| s.to_string()).collect();
    assert_eq!(
        expressions::_table_preset("怒りA", true, &keys2, None, None, None),
        None
    );
    // 中文名走 cn 表，0.x 下转成预设名；surprised 在 0.x 里不是预设
    assert_eq!(
        expressions::_table_preset("啊2", true, &HashSet::new(), None, None, None).as_deref(),
        Some("aa")
    );
    assert_eq!(
        expressions::_table_preset("惊讶", false, &HashSet::new(), None, None, None),
        None
    );
}

#[test]
fn wink_rank_and_side_from_vertex_positions() {
    for n in [
        "まばたきL",
        "まばたきR",
        "まばたき_L",
        "瞬き右",
        "blink_L",
        "eyeBlinkLeft",
        "左眨眼",
    ] {
        assert_eq!(expressions::_wink_rank(n), Some(0), "{n}");
    }
    for n in ["まばたき", "瞬き", "まばたきLR"] {
        assert_eq!(expressions::_wink_rank(n), None, "{n}");
    }
    assert_eq!(expressions::_wink_rank("ウィンク"), Some(1));
    assert_eq!(expressions::_wink_rank("ウィンク２"), Some(2));

    // 角色左边是 +X；权重 90% 以上在一侧才算单眼
    let vertices: Vec<Vertex> = vec![
        vertex([0.5, 0.0, -0.2]),
        vertex([0.4, 0.0, -0.2]),
        vertex([-0.5, 0.0, -0.2]),
        vertex([-0.4, 0.0, -0.2]),
    ];
    let flat = vec![
        FlatMorph::new(
            "ウィンク２".to_string(),
            BTreeMap::from([(0usize, [0.0, -0.01, 0.0]), (1, [0.0, -0.01, 0.0])]),
            vec![],
            BTreeMap::new(),
        ),
        FlatMorph::new(
            "ウィンク".to_string(),
            BTreeMap::from([(2usize, [0.0, -0.02, 0.0])]),
            vec![],
            BTreeMap::new(),
        ),
        FlatMorph::new(
            "ウィンク右".to_string(),
            BTreeMap::from([(0usize, [0.0, -0.02, 0.0]), (2usize, [0.0, 1e-5, 0.0])]),
            vec![],
            BTreeMap::new(),
        ),
        FlatMorph::new(
            "ウィンク".to_string(),
            BTreeMap::from([(0usize, [0.0, -0.02, 0.0]), (2usize, [0.0, -0.02, 0.0])]),
            vec![],
            BTreeMap::new(),
        ),
    ];
    // 优先级：无后缀（rank 0）> ウィンク（rank 1）> ウィンク２（rank 2）。
    // 左边的 rank 1 是「ウィンク右」（下标 2），右边的 rank 1 是「ウィンク」（下标 1），
    // 所以「ウィンク２」（下标 0）虽然左边也符合，却排不上 blinkLeft。
    let presets = expressions::_wink_presets_by_index(&flat, &vertices, true);
    assert_eq!(presets.get(&2).map(String::as_str), Some("blinkLeft"));
    assert_eq!(presets.get(&1).map(String::as_str), Some("blinkRight"));
    assert_eq!(presets.get(&0), None);
    let by_name = expressions::wink_presets(&flat, &vertices, true);
    assert_eq!(
        by_name.get("ウィンク右").map(String::as_str),
        Some("blinkLeft")
    );
    assert_eq!(
        by_name.get("ウィンク").map(String::as_str),
        Some("blinkRight")
    );
    let presets0 = expressions::_wink_presets_by_index(&flat, &vertices, false);
    assert_eq!(presets0.get(&2).map(String::as_str), Some("blink_l"));
    assert_eq!(presets0.get(&1).map(String::as_str), Some("blink_r"));
}

#[test]
fn combo_recipes_arkit_combinations() {
    let names = [
        "browDownLeft",
        "browDownRight",
        "eyeSquintLeft",
        "eyeSquintRight",
        "mouthFrownLeft",
        "mouthFrownRight",
        "browInnerUp",
    ];
    let mut deltas: BTreeMap<String, Deltas> = BTreeMap::new();
    for (k, n) in names.iter().enumerate() {
        deltas.insert(n.to_string(), BTreeMap::from([(k, [0.0f32, 0.1, 0.0])]));
    }
    let panel: HashMap<String, Option<u8>> = HashMap::new();
    let r = expressions::combo_recipes(&deltas, &panel, None, None);
    assert_eq!(
        r["angry"],
        vec![
            ("browDownLeft".to_string(), 0.5, 1),
            ("browDownRight".to_string(), 0.5, 1),
            ("eyeSquintLeft".to_string(), 0.3, 2),
            ("eyeSquintRight".to_string(), 0.3, 2),
            ("mouthFrownLeft".to_string(), 0.4, 3),
            ("mouthFrownRight".to_string(), 0.4, 3),
        ]
    );
    let sad: Vec<&str> = r["sad"].iter().map(|(n, _, _)| n.as_str()).collect();
    assert_eq!(
        sad,
        vec!["browInnerUp", "mouthFrownLeft", "mouthFrownRight"]
    );

    // 覆盖判定：幅度一半以上、八成以上顶点重合才算包含
    let big: Deltas = BTreeMap::from([(0usize, [0.0f32, 0.2, 0.0])]);
    let small: Deltas = BTreeMap::from([(0usize, [0.0f32, 0.05, 0.0])]);
    assert!(expressions::_covers(&big, &small));
    assert!(!expressions::_covers(&small, &big));
    let other: Deltas = BTreeMap::from([(1usize, [0.0f32, 0.1, 0.0])]);
    assert!(!expressions::_covers(&big, &other));
}

// ---------------------------------------------------------------- 眼球 / 烘焙 --

fn eye_model() -> Model {
    let mut m = Model::new("eyes");
    m.bones.push(bone("root", -1, [0.0, 0.0, 0.0]));
    m.bones.push(bone("左目", 0, [0.03, 0.0, -0.02]));
    m.bones.push(bone("右目", 0, [-0.03, 0.0, -0.02]));
    for (eye_i, cx) in [(1usize, 0.03f32), (2usize, -0.03f32)] {
        for xi in 0..4 {
            for zi in 0..4 {
                let dx = -0.01 + 0.02 * (xi as f32) / 3.0;
                let dz = -0.03 + 0.025 * (zi as f32) / 3.0;
                let mut v = vertex([cx + dx, 0.0, -0.02 + dz]);
                v.wbones = vec![eye_i as i32];
                v.wweights = vec![1.0];
                m.vertices.push(v);
            }
        }
    }
    m
}

fn eye_weights() -> Vec<Vec<(usize, f64)>> {
    let mut w = vec![vec![(1usize, 1.0f64)]; 16];
    w.extend(vec![vec![(2usize, 1.0f64)]; 16]);
    w
}

#[test]
fn eye_look_range_from_eye_geometry() {
    let m = eye_model();
    let parents = [-1, 0, 0];
    let (look, note) = morphbake::eye_look_range(
        &m,
        &vec![Vec::new(); m.vertices.len()],
        &parents,
        [Some(1), Some(2)],
    );
    assert!(look.is_none());
    assert!(note.unwrap_or_default().contains("10°"));

    let whole = vec![vec![(1usize, 1.0f64)]; m.vertices.len()];
    let (look, note) = morphbake::eye_look_range(&m, &whole, &parents, [Some(1), Some(2)]);
    assert!(look.is_none());
    assert!(note.unwrap_or_default().contains("不像一只眼睛"));

    let (look, note) = morphbake::eye_look_range(&m, &eye_weights(), &parents, [Some(1), Some(2)]);
    let look = look.expect("眼球几何应能算出视角");
    let note = note.unwrap_or_default();
    let h = look["lookLeft"].as_f64().unwrap();
    assert!((8.0..=20.0).contains(&h), "{h}");
    assert_ne!(h, 10.0);
    assert_eq!(look["lookRight"].as_f64().unwrap(), h);
    assert!((look["lookDown"].as_f64().unwrap() - h * 0.7).abs() < 0.011);
    assert!((look["lookUp"].as_f64().unwrap() - h * 0.5).abs() < 0.011);
    assert!(note.contains("按眼球结构计算"));

    let deg = morphbake::gaze_deg_from_value(Some(&look));
    assert_eq!(deg["lookLeft"], h);
    assert_eq!(deg["lookUp"], look["lookUp"].as_f64().unwrap());
}

#[test]
fn gaze_offsets_split_and_weights_reconstruct_direct_bake() {
    let m = eye_model();
    let mut deg: morphbake::GazeDegrees = BTreeMap::new();
    deg.insert("lookLeft".to_string(), 40.0);
    deg.insert("lookRight".to_string(), 40.0);
    deg.insert("lookUp".to_string(), 30.0);
    deg.insert("lookDown".to_string(), 30.0);
    let extras = morphbake::gaze_offsets(Some(1), Some(2), Some(&deg));
    assert_eq!(
        extras.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(),
        vec!["lookLeft", "lookRight", "lookUp", "lookDown"]
    );
    for (_, offs) in &extras {
        assert_eq!(offs.len(), 2);
        assert_eq!(offs[0].0, 1);
        assert_eq!(offs[1].0, 2);
    }

    let mut baker = BoneBaker::new(&m, None);
    let mut flat: Vec<FlatMorph> = extras
        .iter()
        .map(|(name, offs)| {
            FlatMorph::new(name.clone(), baker.deltas(offs), vec![], BTreeMap::new())
        })
        .collect();
    let names: HashSet<String> = extras.iter().map(|(n, _)| n.clone()).collect();
    let split = morphbake::split_gaze(&mut flat, &names);
    assert_eq!(
        split.get("lookDown"),
        Some(&(
            "lookDown".to_string(),
            "lookUpDown_depth".to_string(),
            "v".to_string()
        ))
    );
    assert_eq!(flat.len(), 6);
    assert_eq!(flat[4].name, "lookLeftRight_depth");
    assert_eq!(flat[5].name, "lookUpDown_depth");
    // lookRight 换成取负的横向场
    for (&v, d) in &flat[0].deltas {
        let r = flat[1].deltas.get(&v).copied().unwrap_or([0.0; 3]);
        assert!((d[0] + r[0]).abs() < 1e-7 && (d[1] + r[1]).abs() < 1e-7);
    }

    let field: HashMap<String, BTreeMap<usize, [f32; 3]>> = flat
        .iter()
        .map(|f| (f.name.clone(), f.deltas.clone()))
        .collect();
    for (p, d0) in [("lookLeft", 13.0), ("lookDown", 7.5), ("lookRight", 40.0)] {
        let (tan, depth, axis) = split.get(p).expect("该预设应已拆场");
        let (wt, wd) = morphbake::gaze_weights(d0, axis);
        let mut ddeg: morphbake::GazeDegrees = BTreeMap::new();
        for k in ["lookLeft", "lookRight", "lookUp", "lookDown"] {
            ddeg.insert(k.to_string(), d0);
        }
        let again = morphbake::gaze_offsets(Some(1), Some(2), Some(&ddeg));
        let offs = &again.iter().find(|(n, _)| n == p).unwrap().1;
        let direct = baker.deltas(offs);
        for (v, d) in &direct {
            let t = field[tan].get(v).copied().unwrap_or([0.0; 3]);
            let z = field[depth].get(v).copied().unwrap_or([0.0; 3]);
            for k in 0..3 {
                let got = t[k] as f64 * wt + z[k] as f64 * wd;
                assert!(
                    (got - d[k] as f64).abs() < 1e-5,
                    "{p} v{v} k{k}: {got} vs {}",
                    d[k]
                );
            }
        }
    }
    let (wt, wd) = morphbake::gaze_weights(40.0, "h");
    assert!((wt - 1.0).abs() < 1e-9 && (wd - 1.0).abs() < 1e-9);
    let (wt0, wd0) = morphbake::gaze_weights(0.0, "v");
    assert_eq!((wt0, wd0), (0.0, 0.0));
    assert_eq!(
        morphbake::gaze_weights(100.0, "v"),
        morphbake::gaze_weights(30.0, "v")
    );
}

#[test]
fn bone_baker_rotation_and_inherited_rotation() {
    let mut m = Model::new("baker");
    m.bones.push(bone("root", -1, [0.0, 0.0, 0.0]));
    m.bones.push(bone("b1", 0, [1.0, 0.0, 0.0]));
    let mut b2 = bone("b2", 0, [0.0, 1.0, 0.0]);
    b2.inherit_rot = Some((1, 0.5));
    m.bones.push(b2);
    let mut v0 = vertex([2.0, 0.0, 0.0]);
    v0.wbones = vec![1];
    v0.wweights = vec![1.0];
    let mut v1 = vertex([0.0, 3.0, 0.0]);
    v1.wbones = vec![2];
    v1.wweights = vec![1.0];
    m.vertices.push(v0);
    m.vertices.push(v1);
    let weights = vec![vec![(1usize, 1.0f64)], vec![(2usize, 1.0f64)]];
    let mut baker = BoneBaker::new(&m, Some(&weights));
    let s = std::f64::consts::FRAC_1_SQRT_2;
    let q = [0.0, 0.0, s, s];
    let d = baker.deltas(&[(1, [0.0, 0.0, 0.0], q)]);
    let a = d[&0];
    assert!((a[0] + 1.0).abs() < 1e-5 && (a[1] - 1.0).abs() < 1e-5 && a[2].abs() < 1e-5);

    let d2 = baker.deltas(&[(1, [0.0, 0.0, 0.0], q)]);
    let b = d2[&1];
    // 骨 2 的付与率 0.5：90° × 0.5 = 45°
    let half = std::f64::consts::FRAC_PI_4;
    let exp_x = -(2.0 * half.sin());
    let exp_y = 1.0 + 2.0 * half.cos() - 3.0;
    assert!((b[0] as f64 - exp_x).abs() < 1e-5 && (b[1] as f64 - exp_y).abs() < 1e-5);

    // 只有平移的骨骼表情：顶点整体平移
    let d3 = baker.deltas(&[(1, [0.25, -0.5, 0.1], [0.0, 0.0, 0.0, 1.0])]);
    let p0 = d3[&0];
    assert!((p0[0] - 0.25).abs() < 1e-6 && (p0[1] + 0.5).abs() < 1e-6);
    // 无效骨号被跳过
    assert!(baker
        .deltas(&[(-1, [1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])])
        .is_empty());
}

#[test]
fn is_pose_bone_morph_skips_only_torso_and_limb_gestures() {
    let mut human_b: BTreeMap<String, usize> = BTreeMap::new();
    human_b.insert("leftUpperArm".to_string(), 1);
    human_b.insert("leftEye".to_string(), 2);
    let q = [0.0f32, 0.0, 0.2588, 0.9659];
    let mo = morph(
        "T-Pose",
        4,
        2,
        vec![
            bone_offset(1, [0.0; 3], q),
            bone_offset(2, [0.0; 3], [0.0, 0.0, 0.0, 1.0]),
        ],
    );
    assert!(morphbake::is_pose_bone_morph(&mo, &human_b, None));
    let all_zero = morph(
        "zero",
        4,
        2,
        vec![bone_offset(1, [0.0; 3], [0.0, 0.0, 0.0, 1.0])],
    );
    assert!(!morphbake::is_pose_bone_morph(&all_zero, &human_b, None));
    let eye_morph = morph("eye", 4, 2, vec![bone_offset(2, [0.0; 3], q)]);
    assert!(!morphbake::is_pose_bone_morph(&eye_morph, &human_b, None));
    let brow_morph = morph("brow", 1, 2, vec![bone_offset(1, [0.0; 3], q)]);
    assert!(!morphbake::is_pose_bone_morph(&brow_morph, &human_b, None));
}

// ---------------------------------------------------------------- UV / 展开 --

#[test]
fn uv_binds_fits_scale_offset_and_flags_non_affine() {
    let mut m = Model::new("uv");
    m.materials.push(material("面", 3));
    m.faces = vec![0, 1, 2];
    let uvs = [[0.0f32, 0.0], [1.0, 0.0], [0.0, 1.0]];
    for uv in uvs {
        let mut v = vertex([0.0; 3]);
        v.uv = uv;
        m.vertices.push(v);
    }
    let mut delta: BTreeMap<usize, [f32; 2]> = BTreeMap::new();
    for (i, uv) in uvs.iter().enumerate() {
        let nu = uv[0] * 0.5 + 0.25 + uv[1] * 0.0;
        let nv = uv[1] * 2.0 - 0.1; // 纯 v 缩放 + 偏移；u 是缩放 + 偏移
        delta.insert(i, [nu - uv[0], nv - uv[1]]);
    }
    let (binds, bad) = morphbake::uv_binds(&m, &delta, None, 2e-3);
    assert_eq!(bad, 0);
    assert_eq!(binds.len(), 1);
    assert_eq!(binds[0].mat, 0);
    assert!((binds[0].scale[0] - 0.5).abs() < 1e-6);
    assert!((binds[0].offset[0] - 0.25).abs() < 1e-6);
    assert!((binds[0].scale[1] - 2.0).abs() < 1e-6);
    assert!((binds[0].offset[1] + 0.1).abs() < 1e-6);

    // 只动一个顶点的 UV：不是整材质的仿射变换
    let mut bad_delta: BTreeMap<usize, [f32; 2]> = BTreeMap::new();
    bad_delta.insert(0, [0.3, 0.7]);
    let (binds2, bad2) = morphbake::uv_binds(&m, &bad_delta, None, 2e-3);
    assert!(binds2.is_empty());
    assert_eq!(bad2, 1);

    // 没有位移：什么都不产生
    let (binds3, bad3) = morphbake::uv_binds(&m, &BTreeMap::new(), None, 2e-3);
    assert!(binds3.is_empty() && bad3 == 0);
}

#[test]
fn flatten_morphs_expands_groups_and_appends_extra_bone() {
    let mut m = Model::new("flat");
    m.bones.push(bone("root", -1, [0.0, 0.0, 0.0]));
    for i in 0..4 {
        let mut v = vertex([i as f32, 0.0, 0.0]);
        v.wbones = vec![0];
        v.wweights = vec![1.0];
        m.vertices.push(v);
    }
    let zero28 = [0.0f32; 28];
    let morphs = vec![
        morph(
            "v1",
            4,
            1,
            vec![v_offset(0, [0.1, 0.0, 0.0]), v_offset(1, [0.0, 0.0, 0.0])],
        ),
        morph(
            "g",
            4,
            0,
            vec![MorphOffset::Group {
                index: 0,
                value: 0.5,
            }],
        ),
        morph(
            "mat",
            4,
            8,
            vec![MorphOffset::Material {
                index: 0,
                op: 0,
                values: zero28,
            }],
        ),
        morph(
            "uv",
            3,
            3,
            vec![MorphOffset::Uv {
                index: 2,
                value: [0.25, -0.125, 0.0, 0.0],
            }],
        ),
        morph(
            "bone",
            4,
            2,
            vec![bone_offset(0, [0.1, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])],
        ),
        morph("flip", 4, 9, vec![]),
        morph("empty", 4, 1, vec![v_offset(3, [0.0, 0.0, 0.0])]),
        morph(
            "self",
            4,
            0,
            vec![MorphOffset::Group {
                index: 7,
                value: 1.0,
            }],
        ),
        morph(
            "g2",
            4,
            0,
            vec![MorphOffset::Group {
                index: 1,
                value: 2.0,
            }],
        ),
    ];
    let weights: Vec<Vec<(usize, f64)>> = vec![vec![(0usize, 1.0f64)]; 4];
    let extra = vec![(
        "看".to_string(),
        vec![(0i32, [0.2, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0])],
    )];
    let mut panels: Vec<u8> = Vec::new();
    let flat = expressions::_flatten_morphs(
        &morphs,
        Some(&m),
        Some(&extra),
        Some(&weights),
        None,
        None,
        Some(&mut panels),
        None,
    );
    let names: Vec<&str> = flat.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(names, vec!["v1", "g", "mat", "uv", "bone", "g2", "看"]);
    assert_eq!(panels, vec![4, 4, 4, 3, 4, 4, 4]);
    assert_eq!(flat[0].deltas[&0], [0.1, 0.0, 0.0]);
    assert_eq!(flat[0].deltas.len(), 1);
    assert!((flat[1].deltas[&0][0] - 0.05).abs() < 1e-6);
    assert_eq!(flat[2].ops.len(), 1);
    assert_eq!(flat[2].ops[0].mat, 0);
    assert_eq!(flat[2].ops[0].rate, 1.0);
    assert_eq!(flat[3].uvs[&2], [0.25, -0.125]);
    assert_eq!(flat[4].deltas.len(), 4);
    assert!((flat[4].deltas[&0][0] - 0.1).abs() < 1e-5);
    assert!((flat[5].deltas[&0][0] - 0.1).abs() < 1e-5);
    assert_eq!(flat[6].deltas.len(), 4);
    assert!((flat[6].deltas[&3][0] - 0.2).abs() < 1e-5);
}

#[test]
fn flatten_morphs_skips_pose_bone_morphs_but_keeps_eye_bone() {
    let mut m = Model::new("pose");
    m.bones.push(bone("左腕", -1, [0.0, 0.0, 0.0]));
    m.bones.push(bone("左目", 0, [0.1, 0.0, 0.0]));
    let mut v0 = vertex([0.2, 0.0, 0.0]);
    v0.wbones = vec![0];
    v0.wweights = vec![1.0];
    let mut v1 = vertex([0.3, 0.0, 0.0]);
    v1.wbones = vec![1];
    v1.wweights = vec![1.0];
    m.vertices.push(v0);
    m.vertices.push(v1);
    let q = [0.0f32, 0.0, 0.2588, 0.9659];
    let morphs = vec![
        morph("T-Pose", 4, 2, vec![bone_offset(0, [0.0; 3], q)]),
        morph("左目回転", 4, 2, vec![bone_offset(1, [0.0; 3], q)]),
        morph("T-Pose眉", 1, 2, vec![bone_offset(0, [0.0; 3], q)]),
    ];
    let weights = vec![vec![(0usize, 1.0f64)], vec![(1usize, 1.0f64)]];
    let mut human_b: BTreeMap<String, usize> = BTreeMap::new();
    human_b.insert("leftUpperArm".to_string(), 0);
    human_b.insert("leftEye".to_string(), 1);
    let alias = BTreeMap::new();
    let mut logger = Logger::none();
    let flat = expressions::_flatten_morphs(
        &morphs,
        Some(&m),
        None,
        Some(&weights),
        Some(&human_b),
        Some(&alias),
        None,
        Some(&mut logger),
    );
    let names: Vec<&str> = flat.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(names, vec!["左目回転", "T-Pose眉"]);
}

// ---------------------------------------------------------------- 补充表情 --

#[test]
fn highlight_material_names() {
    let mut m = Model::new("hl");
    for name in [
        "目光",
        "ハイライト",
        "MI_Eye hi",
        "eye hi1",
        "MI_Eye1+hi2",
        "eye+hi",
        "目hl",
        "hi",
        "hi+",
        "Eyes+",
    ] {
        m.materials.push(material(name, 3));
    }
    assert_eq!(
        expressions::_highlight_materials(&m, None, None),
        (0..10).collect::<Vec<_>>()
    );
    let mut m2 = Model::new("hl2");
    for name in ["髪高光", "目", "白目", "hip", "Chihiro", "shirt"] {
        m2.materials.push(material(name, 3));
    }
    assert_eq!(
        expressions::_highlight_materials(&m2, None, None),
        Vec::<usize>::new()
    );
}

#[test]
fn add_extras_highlight_and_tongue() {
    let mut m = Model::new("extras");
    m.materials.push(material("目光", 3));
    m.materials.push(material("体", 3));
    m.faces = vec![0, 1, 2, 3, 4, 5];
    let pts = [
        [0.0f32, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [5.0, 5.0, 5.0],
        [6.0, 5.0, 5.0],
        [5.0, 6.0, 5.0],
    ];
    for p in pts {
        m.vertices.push(vertex(p));
    }
    m.morphs
        .push(morph("ぺろっ", 3, 1, vec![v_offset(0, [0.0, -0.1, 0.0])]));
    let mut log = Logger::none();
    let added = expressions::add_extras(&mut m, &mut log, None, None);
    assert_eq!(added, vec!["hideHighlight", "tongue"]);
    let hl = m.morphs.iter().find(|x| x.name == "hideHighlight").unwrap();
    assert_eq!(hl.kind, 1);
    assert_eq!(hl.panel, 4);
    assert_eq!(hl.offsets.len(), 3);
    for off in &hl.offsets {
        let MorphOffset::Vertex { index, value } = off else {
            panic!("hideHighlight 应是顶点表情");
        };
        let p = pts[*index as usize];
        let centroid = [1.0 / 3.0, 1.0 / 3.0, 0.0];
        for k in 0..3 {
            let end = p[k] + value[k];
            assert!((end - centroid[k]).abs() < 1e-5, "end={end}");
        }
    }
    let tongue = m.morphs.iter().find(|x| x.name == "tongue").unwrap();
    assert_eq!(tongue.kind, 0);
    let src_idx = m.morphs.iter().position(|x| x.name == "ぺろっ").unwrap();
    assert_eq!(tongue.offsets.len(), 1);
    assert!(matches!(
        &tongue.offsets[0],
        MorphOffset::Group { index, value }
            if *index == src_idx as i32 && (*value - 1.0).abs() < 1e-9
    ));
    let added2 = expressions::add_extras(&mut m, &mut log, None, None);
    assert!(added2.is_empty());
}

#[test]
fn add_extras_prefers_existing_hl_morphs_and_dedupes_identical() {
    let mut m = Model::new("hl_off");
    m.materials.push(material("eye", 3));
    m.faces = vec![0, 1, 2];
    for p in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
        m.vertices.push(vertex(p));
    }
    let zero = [0.0f32; 28];
    let mat_off = |name: &str| {
        morph(
            name,
            4,
            8,
            vec![MorphOffset::Material {
                index: 0,
                op: 0,
                values: zero,
            }],
        )
    };
    m.morphs.extend([
        mat_off("eye hi1 off"),
        mat_off("eye hi2 off"),
        mat_off("eye hi off"),
        mat_off("eye hi off"),
        mat_off("eye hi change"),
    ]);
    let mut log = Logger::none();
    let added = expressions::add_extras(&mut m, &mut log, None, None);
    assert_eq!(added, vec!["hideHighlight"]);
    let hl = m.morphs.iter().find(|x| x.name == "hideHighlight").unwrap();
    assert_eq!(hl.kind, 0);
    let targets: Vec<&str> = hl
        .offsets
        .iter()
        .map(|o| match o {
            MorphOffset::Group { index, .. } => m.morphs[*index as usize].name.as_str(),
            _ => panic!("应是组表情"),
        })
        .collect();
    // 同名同偏移的重复项只引用一次；不同名的照常保留
    assert!(targets.contains(&"eye hi1 off"));
    assert!(targets.contains(&"eye hi2 off"));
    assert_eq!(targets.iter().filter(|n| **n == "eye hi off").count(), 1);
    assert!(!targets.contains(&"eye hi change"));
}

// ---------------------------------------------------------- build_expressions --

fn build_model() -> Model {
    let mut m = Model::new("build");
    m.materials.push(Material {
        name: "顔".to_string(),
        name_en: "face".to_string(),
        diffuse: [1.0, 0.5, 0.5, 1.0],
        specular: [0.0; 3],
        shininess: 0.0,
        ambient: [0.0; 3],
        flag: 0,
        edge_color: [0.0, 0.0, 0.0, 1.0],
        edge_size: 0.0,
        tex: -1,
        sph: -1,
        sph_mode: 0,
        toon_flag: 0,
        toon: -1,
        memo: String::new(),
        faces: 3,
    });
    m.faces = vec![0, 1, 2];
    let uvs = [[0.0f32, 0.0], [1.0, 0.0], [0.0, 1.0]];
    for (i, uv) in uvs.iter().enumerate() {
        let mut v = vertex([i as f32 * 0.1, 0.0, 0.0]);
        v.uv = *uv;
        m.vertices.push(v);
    }
    m
}

fn build_flat() -> Vec<FlatMorph> {
    let mut vals = [0.0f32; 28];
    vals[0] = 0.5;
    vals[1] = 0.5;
    vals[2] = 0.5;
    vals[3] = 0.5;
    vec![
        FlatMorph::new(
            "あ",
            BTreeMap::from([(0usize, [0.0f32, 0.1, 0.0])]),
            vec![],
            BTreeMap::new(),
        ),
        FlatMorph::new(
            "まばたき",
            BTreeMap::from([(1usize, [0.0f32, 0.05, 0.0])]),
            vec![],
            BTreeMap::new(),
        ),
        FlatMorph::new(
            "笑い",
            BTreeMap::from([(2usize, [0.0f32, 0.02, 0.0])]),
            vec![],
            BTreeMap::new(),
        ),
        FlatMorph::new(
            "ほげ",
            BTreeMap::from([(2usize, [0.01f32, 0.0, 0.0])]),
            vec![],
            BTreeMap::new(),
        ),
        FlatMorph::new(
            "色変",
            BTreeMap::new(),
            vec![MaterialOp {
                mat: 0,
                op: 0,
                values: vals,
                rate: 1.0,
            }],
            BTreeMap::new(),
        ),
        FlatMorph::new(
            "怒マーク",
            BTreeMap::new(),
            vec![],
            BTreeMap::from([
                (0usize, [0.0f32, 0.5]),
                (1usize, [0.0f32, 0.5]),
                (2usize, [0.0f32, 0.5]),
            ]),
        ),
    ]
}

fn sample_prim(gi: i32) -> Prim {
    Prim {
        local: BTreeMap::from([(0usize, 0usize), (1, 1), (2, 2)]),
        local_vertices: vec![0, 1, 2],
        vcount: 3,
        mat: gi,
        ..Default::default()
    }
}

#[test]
fn build_expressions_vrm1_materials_uv_and_sparse_targets() {
    let model = build_model();
    let flat = build_flat();
    let dir = std::env::temp_dir();
    let mut gb = GlbBuilder::new();
    let mut mats = MaterialBuilder::new(
        &model,
        dir.as_path(),
        &mut gb,
        true,
        &flat,
        MaterialBuilderOptions::default(),
    );
    let gi = mats.make(0, &model.materials[0]);
    assert!(gi >= 0);
    let mut mat_gidx: BTreeMap<usize, i32> = BTreeMap::new();
    mat_gidx.insert(0, gi);
    let mut prims = vec![sample_prim(gi)];
    let mut logger = Logger::none();
    let expr = expressions::build_expressions(
        &flat,
        &mut prims,
        &mut mats,
        &mat_gidx,
        |p: [f64; 3]| p,
        None,
        true,
        true,
        &mut logger,
        BuildExpressionsOptions::default(),
    );
    let names: Vec<&str> = expr["target_names"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(names, vec!["あ", "まばたき", "笑い", "ほげ"]);
    let preset = expr["preset"].as_object().unwrap();
    let custom = expr["custom"].as_object().unwrap();
    assert_eq!(preset["aa"]["morphTargetBinds"][0]["index"], 0);
    assert_eq!(preset["aa"]["extras"]["source"], "あ");
    assert_eq!(preset["blink"]["morphTargetBinds"][0]["index"], 1);
    assert_eq!(preset["happy"]["morphTargetBinds"][0]["index"], 2);
    assert!(preset.get("happy").unwrap().get("overrideBlink").is_none());
    assert_eq!(custom["ほげ"]["morphTargetBinds"][0]["index"], 3);
    // 自定义表情不写 extras.source（与 Python 一致；只有预设才记来源）
    assert!(custom["ほげ"].get("extras").is_none());

    let mcb = custom["色変"]["materialColorBinds"].as_array().unwrap();
    let types: Vec<&str> = mcb.iter().map(|b| b["type"].as_str().unwrap()).collect();
    assert_eq!(types, vec!["color", "shadeColor"]);
    for b in mcb {
        assert_eq!(b["material"], gi as u64);
        assert_eq!(b["targetValue"].as_array().unwrap().len(), 4);
    }
    assert!(custom["色変"].get("morphTargetBinds").is_none());
    let ttb = custom["怒マーク"]["textureTransformBinds"]
        .as_array()
        .unwrap();
    assert_eq!(ttb.len(), 1);
    assert_eq!(ttb[0]["material"], gi as u64);
    assert_eq!(ttb[0]["scale"], serde_json::json!([1.0, 1.0]));
    assert_eq!(ttb[0]["offset"], serde_json::json!([0.0, 0.5]));
    assert!(custom["怒マーク"].get("morphTargetBinds").is_none());

    // 每个 target 只写进动得到它的 primitive（这里只有一个，因此四个都在 tmap 里）
    assert_eq!(prims[0].tmap.len(), 4);
    for key in 0..4usize {
        let acc = prims[0].tmap[&key];
        assert!(mats.gb.accessors[acc].get("sparse").is_some());
        assert_eq!(mats.gb.accessors[acc]["count"], 3);
    }
    // 默认日志静默，不抛错
    assert_eq!(expr["blend_groups"], serde_json::json!([]));
}

#[test]
fn build_expressions_vrm0_dense_and_material_values() {
    let model = build_model();
    let flat = vec![
        FlatMorph::new(
            "あ",
            BTreeMap::from([(0usize, [0.0f32, 0.1, 0.0])]),
            vec![],
            BTreeMap::new(),
        ),
        FlatMorph::new(
            "笑い",
            BTreeMap::from([(1usize, [0.0f32, 0.05, 0.0])]),
            vec![],
            BTreeMap::new(),
        ),
        FlatMorph::new(
            "色変",
            BTreeMap::new(),
            vec![MaterialOp {
                mat: 0,
                op: 0,
                values: {
                    let mut v = [0.0f32; 28];
                    v[0] = 0.5;
                    v[1] = 0.5;
                    v[2] = 0.5;
                    v[3] = 0.5;
                    v
                },
                rate: 1.0,
            }],
            BTreeMap::new(),
        ),
    ];
    let dir = std::env::temp_dir();
    let mut gb = GlbBuilder::new();
    let mut mats = MaterialBuilder::new(
        &model,
        dir.as_path(),
        &mut gb,
        false,
        &flat,
        MaterialBuilderOptions::default(),
    );
    let gi = mats.make(0, &model.materials[0]);
    let mut mat_gidx: BTreeMap<usize, i32> = BTreeMap::new();
    mat_gidx.insert(0, gi);
    let mut prims = vec![sample_prim(gi)];
    let mut logger = Logger::none();
    let expr = expressions::build_expressions(
        &flat,
        &mut prims,
        &mut mats,
        &mat_gidx,
        |p: [f64; 3]| [p[0], p[1], -p[2]],
        None,
        false,
        false,
        &mut logger,
        BuildExpressionsOptions::default(),
    );
    assert_eq!(expr["preset"], serde_json::json!({}));
    assert_eq!(expr["custom"], serde_json::json!({}));
    let groups = expr["blend_groups"].as_array().unwrap();
    let by_name: HashMap<&str, &Value> = groups
        .iter()
        .map(|g| (g["name"].as_str().unwrap(), g))
        .collect();
    assert_eq!(by_name["あ"]["presetName"], "a");
    assert_eq!(by_name["あ"]["binds"][0]["weight"], 100);
    assert_eq!(by_name["あ"]["binds"][0]["index"], 0);
    assert_eq!(by_name["笑い"]["presetName"], "joy");
    let mat_values = by_name["色変"]["materialValues"].as_array().unwrap();
    let props: Vec<&str> = mat_values
        .iter()
        .map(|v| v["propertyName"].as_str().unwrap())
        .collect();
    assert_eq!(props, vec!["_Color", "_ShadeColor"]);
    assert_eq!(mat_values[0]["materialName"], "顔");
    assert_eq!(mat_values[0]["targetValue"].as_array().unwrap().len(), 4);
    assert_eq!(mat_values[1]["targetValue"].as_array().unwrap().len(), 4);
    assert!(by_name["色変"]["binds"].as_array().unwrap().is_empty());

    // 密集存储：target accessor 不是稀疏的，且 z 方向偏移按 xf 翻轴
    for key in 0..2usize {
        let acc = prims[0].tmap[&key];
        assert!(mats.gb.accessors[acc].get("sparse").is_none());
        assert_eq!(mats.gb.accessors[acc]["count"], 3);
    }
}

#[test]
fn build_expressions_hidden_depth_field_only_creates_target() {
    let model = build_model();
    let flat = vec![
        FlatMorph::new(
            "lookLeft",
            BTreeMap::from([(0usize, [0.05f32, 0.0, 0.0])]),
            vec![],
            BTreeMap::new(),
        ),
        FlatMorph::new(
            "lookLeftRight_depth",
            BTreeMap::from([(1usize, [0.0f32, 0.02, 0.0])]),
            vec![],
            BTreeMap::new(),
        ),
    ];
    let dir = std::env::temp_dir();
    let mut gb = GlbBuilder::new();
    let mut mats = MaterialBuilder::new(
        &model,
        dir.as_path(),
        &mut gb,
        true,
        &flat,
        MaterialBuilderOptions::default(),
    );
    let gi = mats.make(0, &model.materials[0]);
    let mut mat_gidx: BTreeMap<usize, i32> = BTreeMap::new();
    mat_gidx.insert(0, gi);
    let mut prims = vec![sample_prim(gi)];
    let hidden: HashSet<String> = ["lookLeftRight_depth".to_string()].into_iter().collect();
    let mut logger = Logger::none();
    let expr = expressions::build_expressions(
        &flat,
        &mut prims,
        &mut mats,
        &mat_gidx,
        |p: [f64; 3]| p,
        None,
        true,
        true,
        &mut logger,
        BuildExpressionsOptions {
            hidden: &hidden,
            ..Default::default()
        },
    );
    let names: Vec<&str> = expr["target_names"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    // lookLeft 是预设（自带 target），深度场只做 target、不出现在 custom/preset
    assert_eq!(names, vec!["lookLeft", "lookLeftRight_depth"]);
    assert!(expr["custom"].get("lookLeftRight_depth").is_none());
    assert!(expr["preset"].get("lookLeft").is_some());
    assert!(expr["preset"].get("lookLeftRight_depth").is_none());
    let bset: BTreeSet<usize> = prims[0].tmap.keys().copied().collect();
    assert_eq!(bset, BTreeSet::from([0usize, 1]));
}
