//! `autophys` / `checks` 移植的单元测试：用小型手工模型验证判定、阈值和日志文案。

use std::collections::BTreeMap;

use vrmify_core::autophys::{needed, synthesize};
use vrmify_core::checks::{
    follow, odd_bones, report, vpos_height, OddBone, OddKind, DEFAULT_FOLLOW_TOL, MIN_VERTS,
};
use vrmify_core::logging::Logger;
use vrmify_core::skeleton::{BoneState, VertexWeights};
use vrmify_formats::model::{Bone, Model, RigidBody, Tail, Vertex};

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

fn vertex(pos: [f32; 3], wbones: Vec<i32>, wweights: Vec<f32>) -> Vertex {
    Vertex {
        pos,
        normal: [0.0, 0.0, 1.0],
        uv: [0.0, 0.0],
        add_uv: Vec::new(),
        wtype: 0,
        wbones,
        wweights,
        sdef: None,
        edge: 0.0,
    }
}

fn rigid_body(mode: u8) -> RigidBody {
    RigidBody {
        name: String::new(),
        name_en: String::new(),
        bone: 0,
        group: 0,
        mask: 0,
        shape: 0,
        size: [0.0; 3],
        pos: [0.0; 3],
        rot: [0.0; 3],
        mass: 1.0,
        move_damp: 0.5,
        rot_damp: 0.5,
        repulsion: 0.0,
        friction: 0.5,
        mode,
    }
}

fn bone_state(parents: Vec<i32>, human_b: BTreeMap<String, usize>) -> BoneState {
    let n = parents.len();
    BoneState {
        parents,
        alias: BTreeMap::new(),
        required: Vec::new(),
        human_b,
        order: (0..n).collect(),
        remap: (0..n).collect(),
        ik_follow: BTreeMap::new(),
        full_grant_follow: BTreeMap::new(),
    }
}

fn close(actual: f32, expected: f64) -> bool {
    (actual as f64 - expected).abs() <= 1e-6
}

fn root_body() -> RigidBody {
    rigid_body(0)
}

#[test]
fn needed_只把动态刚体算作已有物理() {
    let mut model = Model::new("空模型");
    assert!(needed(&model), "没有刚体时应需要自动补物理");
    model.rigid_bodies.push(root_body());
    assert!(needed(&model), "只有 mode 0 碰撞体仍应需要自动补物理");
    model.rigid_bodies.push(rigid_body(1));
    assert!(!needed(&model), "有 mode 1 摆动刚体时不应再补");
    model.rigid_bodies.clear();
    model.rigid_bodies.push(rigid_body(2));
    assert!(!needed(&model), "有 mode 2 刚体时也不应再补");
}

/// 小型完整骨架：只有左侧肢体，外加两根头发骨和一根裙摆骨。
fn synth_fixture() -> (Model, BTreeMap<String, usize>) {
    let mut model = Model::new("自动物理");
    model.bones = vec![
        bone("下半身", -1, [0.0, 0.9, 0.0]),
        bone("上半身", 0, [0.0, 1.0, 0.0]),
        bone("上半身2", 1, [0.0, 1.1, 0.0]),
        bone("頭", 2, [0.0, 1.2, 0.0]),
        bone("左腕", 2, [0.1, 1.3, 0.0]),
        bone("左ひじ", 4, [0.3, 1.3, 0.0]),
        bone("左手首", 5, [0.5, 1.3, 0.0]),
        bone("左足", 0, [0.1, 0.9, 0.0]),
        bone("左ひざ", 7, [0.1, 0.5, 0.0]),
        bone("左足首", 8, [0.1, 0.1, 0.0]),
        bone("hair_1", 3, [0.0, 1.3, 0.0]),
        bone("hair_2", 10, [0.0, 0.8, 0.0]),
        bone("skirt_1", 0, [0.0, 0.85, 0.0]),
    ];
    // 顶点 Y 跨度 0→1，身高 H = 1；hair_2 的最远顶点在 (0.3, 1.0, 0)。
    model.vertices = vec![
        vertex([0.3, 1.0, 0.0], vec![11], Vec::new()),
        vertex([0.0, 0.8, 0.0], vec![11], Vec::new()),
        vertex([0.0, 0.0, 0.0], vec![10], Vec::new()),
    ];
    let mut human_b = BTreeMap::new();
    for (slot, i) in [
        ("hips", 0usize),
        ("spine", 1),
        ("upperChest", 2),
        ("head", 3),
        ("leftUpperArm", 4),
        ("leftLowerArm", 5),
        ("leftHand", 6),
        ("leftUpperLeg", 7),
        ("leftLowerLeg", 8),
        ("leftFoot", 9),
    ] {
        human_b.insert(slot.to_string(), i);
    }
    (model, human_b)
}

#[test]
fn synthesize_按名字补摆动骨与身体碰撞体() {
    let (mut model, human_b) = synth_fixture();
    let parents: Vec<i32> = model.bones.iter().map(|b| b.parent).collect();
    let alias = BTreeMap::new();
    let mut messages: Vec<(String, Option<String>)> = Vec::new();
    let (n_swing, n_col) = {
        let mut sink = |msg: &str, tag: Option<&str>| {
            messages.push((msg.to_string(), tag.map(str::to_string)))
        };
        let mut log = Logger::new(&mut sink);
        synthesize(&mut model, &parents, &alias, &human_b, &mut log, None)
    };
    assert_eq!((n_swing, n_col), (3, 8));
    assert_eq!(messages.len(), 1);
    assert_eq!(
        messages[0].0,
        "物理：模型不含物理刚体，已按骨骼名和骨架结构自动添加 3 根摆动骨（头发、裙摆、袖子、飘带等）和 8 个身体碰撞体"
    );
    assert_eq!(messages[0].1, None);

    assert_eq!(model.rigid_bodies.len(), 11);
    let rbs = &model.rigid_bodies;
    // 前三根：摆动刚体。
    for (rb, (name, bone, radius)) in rbs[..3].iter().zip([
        ("auto_hair_1", 10i32, 0.012f64),
        ("auto_hair_2", 11, 0.012),
        ("auto_skirt_1", 12, 0.02),
    ]) {
        assert_eq!(rb.name, name);
        assert_eq!(rb.name_en, name);
        assert_eq!(rb.bone, bone);
        assert_eq!(rb.mode, 1);
        assert_eq!(rb.group, 1);
        assert_eq!(rb.shape, 0);
        assert_eq!(rb.mask, 0xFFFF);
        assert!(close(rb.size[0], radius));
        assert_eq!(rb.size[1], 0.0);
        assert_eq!(rb.size[2], 0.0);
        assert_eq!(rb.mass, 1.0);
        assert_eq!(rb.move_damp, 0.5);
        assert_eq!(rb.rot_damp, 0.5);
        assert_eq!(rb.repulsion, 0.0);
        assert_eq!(rb.friction, 0.5);
    }
    assert!(close(rbs[0].pos[1], 1.3));

    // 头部、躯干碰撞球。
    assert_eq!(rbs[3].name, "auto_col_head");
    assert_eq!(rbs[3].bone, 3);
    assert_eq!(rbs[3].mode, 0);
    assert_eq!(rbs[3].group, 0);
    assert_eq!(rbs[3].shape, 0);
    assert!(close(rbs[3].size[0], 0.055));
    assert!(close(rbs[3].pos[1], 1.245));
    for (idx, (name, bone, radius)) in rbs[4..7].iter().zip([
        ("auto_col_upperChest", 2i32, 0.065f64),
        ("auto_col_spine", 1, 0.06),
        ("auto_col_hips", 0, 0.06),
    ]) {
        assert_eq!(idx.name, name);
        assert_eq!(idx.bone, bone);
        assert_eq!(idx.mode, 0);
        assert_eq!(idx.shape, 0);
        assert!(close(idx.size[0], radius));
    }
    assert_eq!(rbs[4].pos, [0.0, 1.1, 0.0]);

    // 上臂胶囊：从 (0.1,1.3) 到 (0.3,1.3)，沿 +X，旋转 rz=-π/2。
    let ua = &rbs[7];
    assert_eq!(ua.name, "auto_col_leftUpperArm");
    assert_eq!(ua.bone, 4);
    assert_eq!(ua.shape, 2);
    assert!(close(ua.size[0], 0.028));
    assert!(close(ua.size[1], 0.144));
    assert!(close(ua.pos[0], 0.2));
    assert!(close(ua.pos[1], 1.3));
    assert!(close(ua.rot[0], 0.0));
    assert!(close(ua.rot[2], -std::f64::consts::FRAC_PI_2));

    let la = &rbs[8];
    assert_eq!(la.name, "auto_col_leftLowerArm");
    assert_eq!(la.bone, 5);
    assert!(close(la.size[0], 0.028));
    assert!(close(la.size[1], 0.144));
    assert!(close(la.pos[0], 0.4));

    // 大腿 / 小腿胶囊向下，旋转 rx=π。
    let ul = &rbs[9];
    assert_eq!(ul.name, "auto_col_leftUpperLeg");
    assert_eq!(ul.bone, 7);
    assert_eq!(ul.shape, 2);
    assert!(close(ul.size[0], 0.04));
    assert!(close(ul.size[1], 0.32));
    assert!(close(ul.pos[1], 0.7));
    assert!(close(ul.rot[0], std::f64::consts::PI));

    let ll = &rbs[10];
    assert_eq!(ll.name, "auto_col_leftLowerLeg");
    assert_eq!(ll.bone, 8);
    assert!(close(ll.size[0], 0.03));
    assert!(close(ll.size[1], 0.34));
    assert!(close(ll.pos[1], 0.3));
    assert!(close(ll.rot[0], std::f64::consts::PI));

    // 只有没有子骨的 hair_2 被估了 tail：(最远点 - 骨位置) * 0.9。
    assert_eq!(model.bones[11].tail_kind, 0);
    match model.bones[11].tail {
        Tail::Offset(off) => {
            assert!(close(off[0], 0.27));
            assert!(close(off[1], 0.18));
            assert!(close(off[2], 0.0));
        }
        _ => panic!("hair_2 的 tail 应写成偏移"),
    }
    // hair_1 有动态子骨，不是链尾；skirt_1 没有带权重的顶点，tail 不动。
    assert!(matches!(model.bones[10].tail, Tail::Offset(ref t) if t == &[0.0, 0.0, 0.0]));
    assert!(matches!(model.bones[12].tail, Tail::Offset(ref t) if t == &[0.0, 0.0, 0.0]));

    // 补过物理之后不再需要补。
    assert!(!needed(&model));
}

#[test]
fn synthesize_没有名字像头发的骨时按头部结构识别() {
    let mut model = Model::new("结构识别");
    model.bones = vec![
        bone("頭", -1, [0.0, 1.2, 0.0]),
        bone("H01_Front", 0, [0.0, 1.3, 0.0]),
        bone("H01_Eye", 0, [0.0, 1.25, 0.0]),
        bone("twist_1", 0, [0.0, 1.4, 0.0]),
    ];
    model.vertices = vec![
        vertex([0.0, 0.0, 0.0], Vec::new(), Vec::new()),
        vertex([0.0, 1.0, 0.0], Vec::new(), Vec::new()),
    ];
    let mut human_b = BTreeMap::new();
    human_b.insert("head".to_string(), 0usize);
    let parents = vec![-1, 0, 0, 0];
    let alias = BTreeMap::new();
    let mut log = Logger::none();
    let (n_swing, n_col) = synthesize(&mut model, &parents, &alias, &human_b, &mut log, None);
    assert_eq!((n_swing, n_col), (1, 1));
    let names: Vec<&str> = model
        .rigid_bodies
        .iter()
        .map(|rb| rb.name.as_str())
        .collect();
    assert_eq!(names, ["auto_H01_Front", "auto_col_head"]);

    // 结构识别骨进了 alias（被并入付与親）时不补摆动骨。
    let (mut model, human_b) = synth_fixture();
    let parents: Vec<i32> = model.bones.iter().map(|b| b.parent).collect();
    let mut alias = BTreeMap::new();
    alias.insert(10usize, 3usize);
    alias.insert(11usize, 3usize);
    alias.insert(12usize, 0usize);
    let mut messages: Vec<String> = Vec::new();
    let (n_swing, n_col) = {
        let mut sink = |msg: &str, _tag: Option<&str>| messages.push(msg.to_string());
        let mut log = Logger::new(&mut sink);
        synthesize(&mut model, &parents, &alias, &human_b, &mut log, None)
    };
    assert_eq!((n_swing, n_col), (0, 8));
    assert!(messages.is_empty(), "没有摆动骨时不应写自动物理日志");
    assert_eq!(model.rigid_bodies.len(), 8);
}

fn follow_fixture(
    count: usize,
    raw_weight: f64,
) -> (Vec<Bone>, BoneState, VertexWeights, VertexWeights) {
    let bones = vec![
        bone("親", -1, [0.0, 0.0, 0.0]),
        bone("左腕", 0, [0.1, 1.0, 0.0]),
        bone("左腕先", 1, [0.2, 1.0, 0.0]),
    ];
    let mut human_b = BTreeMap::new();
    human_b.insert("leftUpperArm".to_string(), 1usize);
    human_b.insert("leftLowerArm".to_string(), 2usize);
    // 人为把左腕先改挂到根上，制造 VRM 里少了 leftUpperArm 祖先的差异。
    let bs = bone_state(vec![-1, 0, 0], human_b);
    let raw_wl = vec![(2usize, raw_weight), (1usize, 1.0 - raw_weight)];
    let weights: VertexWeights = vec![raw_wl; count];
    (bones, bs, weights.clone(), weights)
}

#[test]
fn follow_按顶点数和容差筛选并保留原始父骨链语义() {
    let (bones, bs, raw, vweights) = follow_fixture(20, 1.0);
    let got = follow(&bones, &bs, &raw, &vweights, DEFAULT_FOLLOW_TOL);
    assert_eq!(got.len(), 1);
    let (count, bone_idx, slot, want, got_ratio) = &got[0];
    assert_eq!(*count, 20);
    assert_eq!(*bone_idx, 2);
    assert_eq!(slot, "leftUpperArm");
    assert!((*want - 1.0).abs() < 1e-12);
    assert_eq!(*got_ratio, 0.0);

    // 顶点数阈值：19 < MIN_VERTS(20) 不报。
    let (bones, bs, raw, vweights) = follow_fixture(MIN_VERTS - 1, 1.0);
    assert!(follow(&bones, &bs, &raw, &vweights, DEFAULT_FOLLOW_TOL).is_empty());

    // 容差是 >=：差恰好等于 tol 仍报，略大于 tol 不报。
    let (bones, bs, raw, vweights) = follow_fixture(20, 1.0);
    assert_eq!(follow(&bones, &bs, &raw, &vweights, 1.0).len(), 1);
    assert!(follow(&bones, &bs, &raw, &vweights, 1.0001).is_empty());
}

#[test]
fn checks_report_跟随告警文案与百分比取整() {
    let (bones, bs, raw, vweights) = follow_fixture(20, 1.0);
    let mut messages: Vec<(String, Option<String>)> = Vec::new();
    {
        let mut sink = |msg: &str, tag: Option<&str>| {
            messages.push((msg.to_string(), tag.map(str::to_string)))
        };
        let mut log = Logger::new(&mut sink);
        report(&bones, &bs, &raw, &vweights, &[], &[], 1.0, &mut log);
    }
    assert_eq!(messages.len(), 1);
    assert_eq!(
        messages[0].0,
        "自检：20 个顶点主要挂在 左腕先 上，MMD 里跟着 leftUpperArm 转 100%，VRM 里只跟 0%，动作时这部分会变形"
    );
    assert_eq!(messages[0].1.as_deref(), Some("warn"));

    // 0.875/0.125 让 VRM 跟随率正好是 12.5%，Python round 取偶应写 12%。
    let (bones, bs, raw, vweights) = follow_fixture(20, 0.875);
    let results = follow(&bones, &bs, &raw, &vweights, DEFAULT_FOLLOW_TOL);
    assert_eq!(results.len(), 1);
    assert!((results[0].4 - 0.125).abs() < 1e-12);
    let mut messages: Vec<(String, Option<String>)> = Vec::new();
    {
        let mut sink = |msg: &str, tag: Option<&str>| {
            messages.push((msg.to_string(), tag.map(str::to_string)))
        };
        let mut log = Logger::new(&mut sink);
        report(&bones, &bs, &raw, &vweights, &[], &[], 1.0, &mut log);
    }
    assert_eq!(messages.len(), 1);
    assert!(
        messages[0].0.contains("VRM 里只跟 12%，"),
        "{}",
        messages[0].0
    );
}

#[test]
fn odd_bones_左右侧与父骨距离阈值() {
    let human_b = BTreeMap::from([("leftUpperArm".to_string(), 0usize)]);
    let bs = bone_state(vec![-1], human_b);
    let bpos = vec![[-0.1, 0.5, 0.0]];
    let vpos = vec![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let got = odd_bones(&bs, &bpos, &vpos, 0.1, 0.35, 0.02, None);
    assert_eq!(
        got,
        vec![OddBone {
            slot: "leftUpperArm".to_string(),
            bone: 0,
            kind: OddKind::Side(0.1),
        }]
    );

    // 恰好等于 side 阈值（p[0] = -0.02）不算；网格要覆盖骨骼位置以免报 far。
    let bpos = vec![[-0.02, 0.5, 0.0]];
    let vpos = vec![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [-0.02, 0.5, 0.0]];
    let got = odd_bones(&bs, &bpos, &vpos, 0.1, 0.35, 0.02, None);
    assert!(got.is_empty(), "等于阈值不算在身体另一侧：{got:?}");

    // 左前臂离左上臂 0.5 > 0.35，报 seg；左上臂本身被网格覆盖不报。
    let human_b = BTreeMap::from([
        ("leftUpperArm".to_string(), 0usize),
        ("leftLowerArm".to_string(), 1usize),
    ]);
    let bs = bone_state(vec![-1, 0], human_b);
    let bpos = vec![[0.1, 0.5, 0.0], [0.1, 1.0, 0.0]];
    let vpos = vec![
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.1, 0.5, 0.0],
        [0.1, 1.0, 0.0],
    ];
    let got = odd_bones(&bs, &bpos, &vpos, 0.1, 0.35, 0.02, None);
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].slot, "leftLowerArm");
    assert_eq!(got[0].bone, 1);
    assert_eq!(got[0].kind, OddKind::Seg("leftUpperArm".to_string(), 0.5));

    // 距离恰好等于 seg 阈值 0.35 不报。
    let bpos = vec![[0.1, 0.5, 0.0], [0.1, 0.85, 0.0]];
    let vpos = vec![
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.1, 0.5, 0.0],
        [0.1, 0.85, 0.0],
    ];
    let got = odd_bones(&bs, &bpos, &vpos, 0.1, 0.35, 0.02, None);
    assert!(got.is_empty(), "等于阈值不算离父骨太远：{got:?}");
}

#[test]
fn odd_bones_网格哈希初筛与精确复核以及身高下限() {
    let human_b = BTreeMap::from([
        ("leftLowerArm".to_string(), 0usize),
        ("leftHand".to_string(), 1usize),
    ]);
    let bs = bone_state(vec![-1, 0], human_b);
    let bpos = vec![[0.1, 0.5, 0.0], [0.1, 0.8, 0.0]];
    // 粗采样只取第 0 个顶点，前臂靠精确复核在包围盒内找到网格；手在 (0.1,0.8) 附近没有任何顶点。
    let vpos = vec![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.1, 0.5, 0.0]];
    let got = odd_bones(&bs, &bpos, &vpos, 0.1, 0.35, 0.02, None);
    assert_eq!(
        got,
        vec![OddBone {
            slot: "leftHand".to_string(),
            bone: 1,
            kind: OddKind::Far(0.1),
        }]
    );

    assert_eq!(vpos_height(&[]), 0.0);
    assert_eq!(vpos_height(&[[0.0, 0.0, 0.0], [0.0, 2.0, 0.0]]), 2.0);
    // 身高不大于 1e-6 时整项检查跳过；空 vpos / 空 humanoid 也直接返回。
    assert!(odd_bones(&bs, &bpos, &vpos, 0.1, 0.35, 0.02, Some(1e-6)).is_empty());
    assert!(odd_bones(&bs, &bpos, &[], 0.1, 0.35, 0.02, None).is_empty());
    let empty_bs = bone_state(vec![-1], BTreeMap::new());
    assert!(odd_bones(&empty_bs, &[[0.0; 3]], &vpos, 0.1, 0.35, 0.02, None).is_empty());
}

#[test]
fn checks_report_三类错骨告警文案() {
    let human_b = BTreeMap::from([
        ("leftUpperArm".to_string(), 0usize),
        ("leftLowerArm".to_string(), 1usize),
        ("rightHand".to_string(), 2usize),
    ]);
    let bs = bone_state(vec![-1, 0, 1], human_b);
    let bones = vec![
        bone("左臂A", -1, [0.1, 0.5, 0.0]),
        bone("左臂B", 0, [0.1, 1.0, 0.0]),
        bone("右手", 1, [0.5, 0.8, 0.0]),
    ];
    let bpos = vec![[0.1, 0.5, 0.0], [0.1, 1.0, 0.0], [0.5, 0.8, 0.0]];
    let vpos = vec![
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.1, 0.5, 0.0],
        [0.1, 1.0, 0.0],
    ];
    let empty: VertexWeights = Vec::new();
    let mut messages: Vec<(String, Option<String>)> = Vec::new();
    {
        let mut sink = |msg: &str, tag: Option<&str>| {
            messages.push((msg.to_string(), tag.map(str::to_string)))
        };
        let mut log = Logger::new(&mut sink);
        // 高度 1，scale=1 → cm = 100；左前臂距离 0.5 → 50 cm。
        report(&bones, &bs, &empty, &empty, &bpos, &vpos, 1.0, &mut log);
    }
    assert_eq!(
        messages,
        vec![
            (
                "自检：humanoid 骨 leftLowerArm（左臂B）离 leftUpperArm 有 50 cm，可能对应错了骨骼，动作时这部分会被拉开"
                    .to_string(),
                Some("warn".to_string()),
            ),
            (
                "自检：humanoid 骨 rightHand（右手）在身体的另一侧，可能对应错了骨骼，动作时这部分会被拉开"
                    .to_string(),
                Some("warn".to_string()),
            ),
        ]
    );

    // far 分支：左手离网格超过 0.1 × 身高 → 10 cm。
    let human_b = BTreeMap::from([
        ("leftLowerArm".to_string(), 0usize),
        ("leftHand".to_string(), 1usize),
    ]);
    let bs = bone_state(vec![-1, 0], human_b);
    let bones = vec![
        bone("左前臂", -1, [0.1, 0.5, 0.0]),
        bone("左手", 0, [0.1, 0.8, 0.0]),
    ];
    let bpos = vec![[0.1, 0.5, 0.0], [0.1, 0.8, 0.0]];
    let vpos = vec![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.1, 0.5, 0.0]];
    let mut messages: Vec<(String, Option<String>)> = Vec::new();
    {
        let mut sink = |msg: &str, tag: Option<&str>| {
            messages.push((msg.to_string(), tag.map(str::to_string)))
        };
        let mut log = Logger::new(&mut sink);
        report(&bones, &bs, &empty, &empty, &bpos, &vpos, 1.0, &mut log);
    }
    assert_eq!(
        messages,
        vec![(
            "自检：humanoid 骨 leftHand（左手）离网格超过 10 cm，可能对应错了骨骼，动作时这部分会被拉开"
                .to_string(),
            Some("warn".to_string()),
        )]
    );
}
