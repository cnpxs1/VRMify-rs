//! humanoid / skeleton 移植的单元测试，主要移植自 `tests/test_skeleton.py`。

use std::collections::{BTreeMap, BTreeSet, HashSet};

use vrmify_core::humanoid::{self, EnBone};
use vrmify_core::logging::Logger;
use vrmify_core::skeleton::{self, BoneState, NodeTree, Vec3View, VertexWeights};
use vrmify_formats::model::{Bone, Ik, IkLink, Model, Morph, MorphOffset, RigidBody, Tail, Vertex};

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

fn grant_bone(name: &str, parent: i32, pos: [f32; 3], grant: Option<i32>) -> Bone {
    let mut b = bone(name, parent, pos);
    if let Some(g) = grant {
        b.inherit_rot = Some((g, 1.0));
    }
    b
}

fn vertex(pos: [f32; 3], normal: [f32; 3]) -> Vertex {
    Vertex {
        pos,
        normal,
        uv: [0.0, 0.0],
        add_uv: Vec::new(),
        wtype: 0,
        wbones: Vec::new(),
        wweights: Vec::new(),
        sdef: None,
        edge: 0.0,
    }
}

fn rigid_body(bone_index: i32, mode: u8) -> RigidBody {
    RigidBody {
        name: String::new(),
        name_en: String::new(),
        bone: bone_index,
        group: 0,
        mask: 0,
        shape: 0,
        size: [0.0; 3],
        pos: [0.0; 3],
        rot: [0.0; 3],
        mass: 1.0,
        move_damp: 0.0,
        rot_damp: 0.0,
        repulsion: 0.0,
        friction: 0.0,
        mode,
    }
}

fn ik_link(bone_index: i32) -> IkLink {
    IkLink {
        bone: bone_index,
        min: None,
        max: None,
    }
}

fn ik(target: i32, links: &[i32]) -> Ik {
    Ik {
        target,
        iterations: 0,
        limit_angle: 0.0,
        links: links.iter().map(|&b| ik_link(b)).collect(),
    }
}

fn human(pairs: &[(&str, usize)]) -> BTreeMap<String, usize> {
    pairs.iter().map(|&(k, v)| (k.to_string(), v)).collect()
}

fn state(
    parents: Vec<i32>,
    alias: BTreeMap<usize, usize>,
    human_b: BTreeMap<String, usize>,
) -> BoneState {
    let (order, remap) = humanoid::topo_bones(&parents);
    BoneState {
        parents,
        alias,
        required: Vec::new(),
        human_b,
        order,
        remap,
        ik_follow: BTreeMap::new(),
        full_grant_follow: BTreeMap::new(),
    }
}

#[test]
fn en_bone_conventions_and_not_humanoid() {
    let cases: &[(&str, EnBone)] = &[
        ("Character1_Hips", EnBone::Slot("hips".into())),
        ("Character1_Spine1", EnBone::Slot("chest".into())),
        ("Character1_LeftUpLeg", EnBone::Slot("leftUpperLeg".into())),
        ("Character1_LeftLeg", EnBone::Slot("leftLowerLeg".into())),
        ("Chr_RightForeArm", EnBone::Slot("rightLowerArm".into())),
        ("mixamorig:LeftHand", EnBone::Slot("leftHand".into())),
        ("J_Bip_C_UpperChest", EnBone::Slot("upperChest".into())),
        ("J_Bip_L_UpperArm", EnBone::Slot("leftUpperArm".into())),
        ("thigh.L", EnBone::Slot("leftUpperLeg".into())),
        ("Bip001 R Calf", EnBone::Slot("rightLowerLeg".into())),
        ("Bip001 Pelvis", EnBone::Slot("hips".into())),
        ("Eye_R", EnBone::Slot("rightEye".into())),
        (
            "Character1_LeftHandThumb1",
            EnBone::Finger {
                side: "left".into(),
                finger: "Thumb".into(),
                segment: 0,
            },
        ),
        (
            "Character1_RightHandIndex3",
            EnBone::Finger {
                side: "right".into(),
                finger: "Index".into(),
                segment: 3,
            },
        ),
    ];
    for (name, want) in cases {
        assert_eq!(
            humanoid::en_bone(name, false, None).as_ref(),
            Some(want),
            "{name}"
        );
    }
    for name in [
        "J_L_HairTail_00",
        "skirt_L_01",
        "Pai_L",
        "J_Mune_root_00",
        "Root",
        "H02_L",
        "Character1_RightHandPinky4",
        "J_L_Sode_A00",
    ] {
        assert_eq!(humanoid::en_bone(name, false, None), None, "{name}");
    }
}

#[test]
fn en_bone_unity_finger_names_and_thumb_metacarpal() {
    let f = |name: &str, thumb_mc: bool| humanoid::en_bone(name, thumb_mc, None);
    assert_eq!(
        f("Index Proximal.L", false),
        Some(EnBone::Finger {
            side: "left".into(),
            finger: "Index".into(),
            segment: 1
        })
    );
    assert_eq!(
        f("Little Distal.R", false),
        Some(EnBone::Finger {
            side: "right".into(),
            finger: "Little".into(),
            segment: 3
        })
    );
    assert_eq!(
        f("Thumb Proximal.L", false),
        Some(EnBone::Finger {
            side: "left".into(),
            finger: "Thumb".into(),
            segment: 0
        })
    );
    assert_eq!(
        f("Thumb Intermediate.L", false),
        Some(EnBone::Finger {
            side: "left".into(),
            finger: "Thumb".into(),
            segment: 1
        })
    );
    assert_eq!(
        f("J_Bip_L_ThumbProximal", true),
        Some(EnBone::Finger {
            side: "left".into(),
            finger: "Thumb".into(),
            segment: 1
        })
    );
    assert_eq!(
        f("J_Bip_L_ThumbMetacarpal", true),
        Some(EnBone::Finger {
            side: "left".into(),
            finger: "Thumb".into(),
            segment: 0
        })
    );
}

#[test]
fn mmd_names_win_over_english_and_unity_fingers_map() {
    let bones = vec![bone("下半身", -1, [0.0; 3]), bone("Hips", -1, [0.0; 3])];
    let hm = humanoid::map_humanoid(&bones, true, &BTreeMap::new(), None);
    assert_eq!(hm.get("hips"), Some(&0));

    let ctrl_bones = vec![
        {
            let mut b = bone("左肩調整", -1, [0.0; 3]);
            b.name_en = "L_Shoulder".into();
            b
        },
        bone("上半身3", -1, [0.0; 3]),
        {
            let mut b = bone("左肩", -1, [0.0; 3]);
            b.name_en = "L_Shoulder".into();
            b
        },
        {
            let mut b = bone("右肩調整", -1, [0.0; 3]);
            b.name_en = "R_Shoulder".into();
            b
        },
    ];
    let hm = humanoid::map_humanoid(&ctrl_bones, true, &BTreeMap::new(), None);
    assert_eq!(hm.get("leftShoulder"), Some(&2));
    assert_eq!(hm.get("rightShoulder"), Some(&3));
}

#[test]
fn leg_without_upleg_and_unity_finger_slots() {
    let names = ["Hips", "Spine", "Leg_L", "Knee_L", "Foot_L"];
    let bones: Vec<Bone> = names
        .iter()
        .map(|n| {
            let mut b = bone(n, -1, [0.0; 3]);
            b.name_en = n.to_string();
            b
        })
        .collect();
    let hm = humanoid::map_humanoid(&bones, true, &BTreeMap::new(), None);
    assert_eq!(hm.get("leftUpperLeg"), Some(&2));
    assert_eq!(hm.get("leftLowerLeg"), Some(&3));

    let mut names: Vec<String> = ["Hips", "Spine", "Chest", "Neck", "Head"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    names.extend(
        ["Upper_arm.L", "Lower_arm.L", "Hand.L"]
            .iter()
            .map(|s| s.to_string()),
    );
    for f in ["Thumb", "Index", "Middle", "Ring", "Little"] {
        for s in ["Proximal", "Intermediate", "Distal"] {
            names.push(format!("{f} {s}.L"));
        }
    }
    let bones: Vec<Bone> = names
        .iter()
        .map(|n| {
            let mut b = bone(n, -1, [0.0; 3]);
            b.name_en = n.clone();
            b
        })
        .collect();
    let hm = humanoid::map_humanoid(&bones, true, &BTreeMap::new(), None);
    assert_eq!(names[hm["leftThumbMetacarpal"]], "Thumb Proximal.L");
    assert_eq!(names[hm["leftThumbDistal"]], "Thumb Distal.L");
    assert_eq!(names[hm["leftIndexProximal"]], "Index Proximal.L");
    assert_eq!(names[hm["leftLittleDistal"]], "Little Distal.L");
}

#[test]
fn ue_xps_clavicle_hip_spine_and_common_ancestor_hips() {
    struct B(&'static str, i32);
    let defs = [
        B("センター", -1),
        B("Spine1", 0),
        B("Spine2", 1),
        B("Spine3", 2),
        B("Spine4", 3),
        B("Neck", 4),
        B("Head", 5),
        B("L_Clavicle", 4),
        B("L_Shoulder", 7),
        B("R_Clavicle", 4),
        B("R_Shoulder", 9),
        B("L_Hip", 0),
        B("R_Hip", 0),
    ];
    let bones: Vec<Bone> = defs.iter().map(|B(n, p)| bone(n, *p, [0.0; 3])).collect();
    let hm = humanoid::map_humanoid(&bones, true, &BTreeMap::new(), None);
    assert_eq!(hm.get("hips"), Some(&0));
    assert_eq!(hm.get("spine"), Some(&1));
    assert_eq!(hm.get("chest"), Some(&3));
    assert_eq!(hm.get("upperChest"), Some(&4));
    assert_eq!(hm.get("leftShoulder"), Some(&7));
    assert_eq!(hm.get("leftUpperArm"), Some(&8));
    assert_eq!(hm.get("rightShoulder"), Some(&9));
    assert_eq!(hm.get("rightUpperArm"), Some(&10));
    assert_eq!(hm.get("leftUpperLeg"), Some(&11));
    assert_eq!(hm.get("rightUpperLeg"), Some(&12));

    let two_spine = [("Hips", -1, 0), ("Spine1", 0, 1), ("Spine2", 1, 2)];
    let bones: Vec<Bone> = two_spine
        .iter()
        .map(|&(n, p, _)| bone(n, p, [0.0; 3]))
        .collect();
    let h2 = humanoid::map_humanoid(&bones, true, &BTreeMap::new(), None);
    assert_eq!(h2.get("spine"), Some(&1));
    assert_eq!(h2.get("chest"), Some(&2));
    assert!(!h2.contains_key("upperChest"));
}

fn leg_fixture(ankle_d_offset: f32) -> Vec<Bone> {
    let b = grant_bone;
    vec![
        bone("腰", -1, [0.0, 10.0, 0.0]),
        bone("左足", 0, [1.0, 10.0, 0.0]),
        bone("左ひざ", 1, [1.0, 6.0, 0.0]),
        bone("左足首", 2, [1.0, 1.0, 0.0]),
        b("左足D", 0, [1.0, 10.0, 0.0], Some(1)),
        b("左ひざD", 4, [1.0, 6.0, 0.0], Some(2)),
        b("左足首D", 5, [1.0, 1.0, ankle_d_offset], Some(3)),
        bone("左足先EX", 6, [1.0, 0.3, -0.8]),
        bone("左つま先", 3, [1.0, 0.2, -1.2]),
        bone("両目", 0, [0.0, 15.0, -1.0]),
        b("左目", 0, [0.3, 15.0, -0.2], Some(9)),
    ]
}

#[test]
fn append_aliases_leg_and_eye_slots() {
    for (off, merged) in [(0.0f32, true), (0.3, true), (2.0, true), (3.0, false)] {
        let bones = leg_fixture(off);
        let parents = humanoid::clean_parents(&bones);
        let alias = humanoid::append_aliases(&bones, &parents, 0.01, 0.5, None);
        assert_eq!(alias.get(&4), Some(&1), "off={off}");
        assert_eq!(alias.get(&5), Some(&2), "off={off}");
        assert_eq!(
            alias.get(&6),
            if merged { Some(&3) } else { None },
            "off={off}"
        );
        assert!(!alias.contains_key(&10), "off={off}");
    }

    let b = grant_bone;
    let bones = vec![
        b("下半身", -1, [0.0, 11.0, 0.0], None),
        b("腰キャンセル左", 0, [1.1, 10.0, -0.4], None),
        b("左足", 1, [1.0, 10.0, 0.0], None),
        b("左ひざ", 2, [1.0, 6.0, 0.0], None),
        b("左足D", 1, [1.1, 10.0, -0.4], Some(2)),
    ];
    let parents = humanoid::clean_parents(&bones);
    let alias = humanoid::append_aliases(&bones, &parents, 0.01, 0.5, None);
    assert_eq!(alias.get(&4), Some(&2));

    let mut bones2 = vec![
        b("全ての親", -1, [0.0, 0.0, 0.0], None),
        b("下半身", 0, [0.0, 11.0, 0.0], None),
        b("腰キャンセル左", 1, [1.0, 10.0, 0.0], None),
        b("左足", 2, [1.0, 10.0, 0.0], None),
        b("左ひざ", 3, [1.0, 6.0, 0.0], None),
        b("左足D", 1, [1.1, 10.0, -0.4], Some(3)),
        b("剣", 0, [1.3, 10.0, -0.4], Some(3)),
    ];
    bones2[2].inherit_rot = Some((1, -1.0));
    let parents = humanoid::clean_parents(&bones2);
    let alias2 = humanoid::append_aliases(&bones2, &parents, 0.01, 0.5, None);
    assert_eq!(alias2.get(&5), Some(&3));
    assert!(!alias2.contains_key(&6));
}

#[test]
fn pick_toes_prefers_ex_and_drops_weighted_tip() {
    let bones = leg_fixture(0.3);
    let parents = humanoid::clean_parents(&bones);
    let alias = humanoid::append_aliases(&bones, &parents, 0.01, 0.5, None);
    let mut hm = human(&[("leftToes", 8)]);
    humanoid::pick_toes(&bones, &mut hm, &alias, &HashSet::new());
    assert_eq!(hm.get("leftToes"), Some(&7));

    let no_ex: Vec<Bone> = bones
        .iter()
        .map(|b| {
            let mut x = b.clone();
            if x.name == "左足先EX" {
                x.name = "左足先".into();
            }
            x
        })
        .collect();
    let mut hm = human(&[("leftToes", 8)]);
    humanoid::pick_toes(&no_ex, &mut hm, &alias, &HashSet::new());
    assert_eq!(hm.get("leftToes"), Some(&8));
    let weighted: HashSet<usize> = [8].into_iter().collect();
    humanoid::pick_toes(&no_ex, &mut hm, &alias, &weighted);
    assert!(!hm.contains_key("leftToes"));
}

#[test]
fn alias_preserves_eye_humanoid_slot_and_rejects_shared_dst() {
    let b = grant_bone;
    let bones = vec![
        b("頭", -1, [0.0, 15.0, 0.0], None),
        b("左目lim", 0, [0.3, 15.0, -0.2], None),
        b("右目lim", 0, [-0.3, 15.0, -0.2], None),
        b("左目", 0, [0.3, 15.0, -0.2], Some(1)),
        b("右目", 0, [-0.3, 15.0, -0.2], Some(2)),
    ];
    let parents = humanoid::clean_parents(&bones);
    let alias = humanoid::append_aliases(&bones, &parents, 0.01, 0.5, None);
    let expected: BTreeMap<usize, usize> = [(3, 1), (4, 2)].into_iter().collect();
    assert_eq!(alias, expected);
    let hm = humanoid::map_humanoid(&bones, true, &alias, None);
    assert_eq!(hm.get("leftEye"), Some(&1));
    assert_eq!(hm.get("rightEye"), Some(&2));

    let bad_bones = vec![
        b("頭", -1, [0.0, 15.0, 0.0], None),
        b("両目", 0, [0.0, 15.0, -0.2], None),
        b("左目", 0, [0.0, 15.0, -0.2], Some(1)),
        b("右目", 0, [0.0, 15.0, -0.2], Some(1)),
    ];
    let bad_alias = humanoid::append_aliases(
        &bad_bones,
        &humanoid::clean_parents(&bad_bones),
        0.01,
        0.5,
        None,
    );
    let bad_hm = humanoid::map_humanoid(&bad_bones, true, &bad_alias, None);
    assert!(!bad_hm.contains_key("leftEye"));
    assert!(!bad_hm.contains_key("rightEye"));
}

#[test]
fn split_partial_rig_and_cascade() {
    let b = grant_bone;
    let mut bones = vec![
        b("下半身", -1, [0.0, 11.0, 0.0], None),
        b("左足", 0, [1.0, 10.0, 0.0], None),
        b("左ひざ", 1, [1.0, 6.0, 0.0], None),
        b("左足首", 2, [1.0, 1.0, 0.0], None),
        b("左ひざ補助", 1, [1.0, 6.0, -0.5], Some(2)),
    ];
    bones[4].inherit_rot = Some((2, 0.5));
    let bs = state(
        vec![-1, 0, 1, 2, 1],
        BTreeMap::new(),
        human(&[
            ("hips", 0),
            ("leftUpperLeg", 1),
            ("leftLowerLeg", 2),
            ("leftFoot", 3),
        ]),
    );
    let mut w: VertexWeights = vec![vec![(4, 1.0)]; 30];
    w.extend(vec![vec![(4, 0.6), (1, 0.4)]; 10]);
    w.push(vec![(2, 1.0)]);
    let rbs: Vec<RigidBody> = Vec::new();
    let mut log = Logger::none();
    let out = skeleton::split_partial(&bones, &bs, &w, &rbs, &mut log);
    assert_eq!(out[0], vec![(2, 0.5), (4, 0.5)]);
    assert_eq!(out[30], vec![(1, 0.4), (2, 0.3), (4, 0.3)]);
    assert_eq!(out[40], vec![(2, 1.0)]);

    let rbs_phys = vec![rigid_body(4, 1)];
    let out_phys = skeleton::split_partial(&bones, &bs, &w, &rbs_phys, &mut log);
    assert_eq!(out_phys, w);

    bones[4].inherit_rot = Some((2, -0.5));
    let out_neg = skeleton::split_partial(&bones, &bs, &w, &rbs, &mut log);
    assert_eq!(out_neg, w);

    bones[4].inherit_rot = Some((2, 1.0));
    let out_full = skeleton::split_partial(&bones, &bs, &w, &rbs, &mut log);
    assert_eq!(out_full[0], vec![(2, 1.0)]);

    bones[4].pos = [1.0, 6.0, -6.0];
    let out_far = skeleton::split_partial(&bones, &bs, &w, &rbs, &mut log);
    assert_eq!(out_far, w);

    // 串联 0.5 + 0.5 的级联分配与回退。
    let mut cbones = vec![
        b("下半身", -1, [0.0, 10.0, 0.0], None),
        b("左足", 0, [1.0, 10.0, 0.0], None),
        b("左ひざ", 1, [1.0, 6.0, 0.0], None),
        b("左足首", 2, [1.0, 1.0, 0.0], None),
        b("左ひざ補助", 1, [1.0, 6.0, -0.3], Some(2)),
        b("左すね補助", 4, [1.0, 5.5, -0.3], Some(2)),
    ];
    cbones[4].inherit_rot = Some((2, 0.5));
    cbones[5].inherit_rot = Some((2, 0.5));
    let cbs = state(
        vec![-1, 0, 1, 2, 1, 4],
        BTreeMap::new(),
        human(&[
            ("hips", 0),
            ("leftUpperLeg", 1),
            ("leftLowerLeg", 2),
            ("leftFoot", 3),
        ]),
    );
    let cw: VertexWeights = vec![vec![(5, 1.0)], vec![(4, 1.0)], vec![(2, 1.0)]];
    let co = skeleton::split_partial(&cbones, &cbs, &cw, &[], &mut log);
    assert_eq!(co[0], vec![(2, 1.0)]);
    assert_eq!(co[1], vec![(2, 0.5), (4, 0.5)]);
}

#[test]
fn attach_full_knee_grants_gates_and_reparent() {
    fn fixture() -> (Vec<Bone>, BoneState, HashSet<usize>, Vec<RigidBody>) {
        let defs = [
            ("下半身", -1, [0.0f32, 1.0, 0.0]),
            ("左足", 0, [0.1, 1.0, 0.0]),
            ("左ひざ", 1, [0.1, 0.6, 0.0]),
            ("左足首", 2, [0.1, 0.1, 0.0]),
            ("左ひざD", 1, [0.1, 0.6, 0.0]),
            ("左ひざD1", 1, [0.1, 0.62, 0.0]),
            ("左ひざD2", 5, [0.1, 0.59, 0.0]),
            ("shoe_ribbon", 6, [0.1, 0.15, 0.0]),
            ("kneecap", 5, [0.1, 0.63, 0.0]),
        ];
        let mut bones: Vec<Bone> = defs.iter().map(|&(n, p, pos)| bone(n, p, pos)).collect();
        bones[4].inherit_rot = Some((2, 1.0));
        bones[5].inherit_rot = Some((4, 0.55));
        bones[6].inherit_rot = Some((4, 0.45));
        let parents: Vec<i32> = bones.iter().map(|b| b.parent).collect();
        let mut bs = state(
            parents,
            [(4usize, 2usize)].into_iter().collect(),
            human(&[
                ("hips", 0),
                ("leftUpperLeg", 1),
                ("leftLowerLeg", 2),
                ("leftFoot", 3),
            ]),
        );
        bs.ik_follow = BTreeMap::new();
        let weighted: HashSet<usize> = [5, 6, 7, 8].into_iter().collect();
        (bones, bs, weighted, vec![rigid_body(7, 1)])
    }
    let (bones, mut bs, weighted, rbs) = fixture();
    let mut logs: Vec<String> = Vec::new();
    let changed = {
        let mut sink = |m: &str, _t: Option<&str>| logs.push(m.to_string());
        let mut log = Logger::new(&mut sink);
        skeleton::attach_full_knee_grants(&bones, &mut bs, &weighted, &rbs, &mut log)
    };
    assert_eq!(changed, [(6usize, 2usize)].into_iter().collect());
    assert_eq!(bs.parents[6], 2);
    assert_eq!(bs.parents[5], 1);
    assert_eq!(bs.parents[7], 6);
    assert!(!logs.is_empty());

    let cases = [
        "sum",
        "distant",
        "translation",
        "physical_self",
        "no_physics",
        "wrong_target",
        "humanoid_child",
        "unweighted",
    ];
    for case in cases {
        let (mut bones, mut bs, mut weighted, mut rbs) = fixture();
        match case {
            "sum" => bones[6].inherit_rot = Some((4, 0.35)),
            "distant" => bones[6].pos = [0.1, 0.3, 0.0],
            "translation" => bones[5].inherit_mov = Some((2, 0.55)),
            "physical_self" => rbs.push(rigid_body(6, 1)),
            "no_physics" => rbs.clear(),
            "wrong_target" => {
                bones[5].inherit_rot = Some((3, 0.55));
                bones[6].inherit_rot = Some((3, 0.45));
            }
            "humanoid_child" => bs.parents[3] = 6,
            "unweighted" => {
                weighted.remove(&6);
            }
            _ => unreachable!(),
        }
        let mut log = Logger::none();
        let ch = skeleton::attach_full_knee_grants(&bones, &mut bs, &weighted, &rbs, &mut log);
        assert!(ch.is_empty(), "{case}");
    }
}

#[test]
fn waist_skirt_reparent_and_weight_remap() {
    let b = grant_bone;
    let bones = vec![
        b("全ての親", -1, [0.0, 0.0, 0.0], None),
        b("腰", 0, [0.0, 10.0, 0.0], None),
        b("裙子含胯", 1, [0.0, 9.8, 0.0], None),
        b("下半身", 2, [0.0, 9.5, 0.0], None),
        b("上半身", 1, [0.0, 11.0, 0.0], None),
        b("スカート前1", 1, [0.0, 9.2, -0.5], None),
        b("アクセサリ", 1, [0.0, 9.8, 0.5], None),
    ];
    let weighted: HashSet<usize> = [1, 3, 5].into_iter().collect();
    let mut log = Logger::none();
    let bs = skeleton::prepare_bones(&bones, true, &mut log, &weighted, None);
    assert_eq!(bs.parents[5], 3);
    assert_eq!(bs.parents[6], 1);
    assert_eq!(bs.parents[2], 1);

    let w: VertexWeights = vec![vec![(1, 0.6), (3, 0.4)], vec![(1, 1.0)], vec![(5, 1.0)]];
    let mut logs: Vec<String> = Vec::new();
    let w2 = {
        let mut sink = |m: &str, _t: Option<&str>| logs.push(m.to_string());
        let mut log = Logger::new(&mut sink);
        skeleton::remap_waist_weights(&bones, &bs, &w, &mut log)
    };
    assert_eq!(w2[0], vec![(3, 1.0)]);
    assert_eq!(w2[1], vec![(3, 1.0)]);
    assert_eq!(w2[2], vec![(5, 1.0)]);
    assert_eq!(w[0], vec![(1, 0.6), (3, 0.4)]);
    assert!(!logs.is_empty());
}

#[test]
fn weighted_foot_ik_alias_and_limb_ik_helpers() {
    let b = grant_bone;
    let mut bones = vec![
        b("下半身", -1, [0.0, 10.0, 0.0], None),
        b("左足", 0, [1.0, 10.0, 0.0], None),
        b("左ひざ", 1, [1.0, 6.0, 0.0], None),
        b("左足首", 2, [1.0, 1.0, 0.0], None),
        {
            let mut x = b("左足ＩＫ", 0, [1.0, 1.0, 0.0], None);
            x.ik = Some(ik(3, &[2, 1]));
            x
        },
        b("靴飾り", 4, [1.0, 0.5, -0.5], None),
        b("上半身", 0, [0.0, 12.0, 0.0], None),
        b("左肩", 6, [1.0, 14.0, 0.0], None),
        b("左腕", 7, [2.0, 14.0, 0.0], None),
        b("左ひじ", 8, [4.0, 14.0, 0.0], None),
        b("左腕IK補助", 7, [2.0, 14.0, 0.0], None),
        b("左腕IK補助先", 10, [4.0, 14.0, 0.0], None),
        {
            let mut x = b("左腕IK目標", 8, [4.0, 14.0, 0.0], None);
            x.ik = Some(ik(11, &[10]));
            x
        },
        {
            let mut x = b("左袖補助", 7, [2.5, 14.0, 0.0], None);
            x.inherit_rot = Some((10, 0.5));
            x
        },
    ];
    // 保持与 Python 一致：这些骨原本都没有 inherit_rot，除了最后一个。
    for i in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] {
        if i != 12 {
            bones[i].inherit_rot = None;
        }
    }
    let weighted: HashSet<usize> = [1, 2, 3, 4, 8, 10, 13].into_iter().collect();
    let mut log = Logger::none();
    let bs = skeleton::prepare_bones(&bones, true, &mut log, &weighted, None);
    assert_eq!(bs.alias.get(&4), Some(&3));
    assert_eq!(bs.parents[5], 3);
    assert_eq!(bs.parents[10], 8);
    assert_eq!(bs.ik_follow.get(&10), Some(&8));
    let w: VertexWeights = vec![vec![(13, 1.0)]];
    let out = skeleton::split_partial(&bones, &bs, &w, &[], &mut log);
    assert_eq!(out[0], vec![(8, 0.5), (13, 0.5)]);
}

#[test]
fn coincident_arm_control_chain_preserves_humanoid_and_tposes_arms() {
    let b = grant_bone;
    for (side, sign) in [("左", 1.0f32), ("右", -1.0f32)] {
        let bones = vec![
            b("上半身", -1, [0.0, 12.0, 0.0], None),
            b(&format!("{side}肩"), 0, [sign, 15.0, 0.0], None),
            b(&format!("{side}腕f"), 1, [2.0 * sign, 15.0, 0.0], None),
            b(&format!("{side}ひじf"), 2, [4.0 * sign, 13.0, 0.0], None),
            b(&format!("{side}腕"), 1, [2.0 * sign, 15.0, 0.0], Some(2)),
            b(&format!("{side}ひじ"), 4, [4.0 * sign, 13.0, 0.0], Some(3)),
            b(&format!("{side}手首"), 5, [6.0 * sign, 11.0, 0.0], None),
        ];
        let weighted: HashSet<usize> = [4, 5, 6].into_iter().collect();
        let mut log = Logger::none();
        let bs = skeleton::prepare_bones(&bones, true, &mut log, &weighted, None);
        let prefix = if sign == 1.0 { "left" } else { "right" };
        assert_eq!(bs.human_b.get(&format!("{prefix}UpperArm")), Some(&4));
        assert_eq!(bs.human_b.get(&format!("{prefix}LowerArm")), Some(&5));
        assert!(!bs.alias.contains_key(&4));
        assert!(!bs.alias.contains_key(&5));
        let res = skeleton::apply_tpose(&[], &bones, &bs, &VertexWeights::new(), true, &mut log);
        for i in [4usize, 5, 6] {
            assert!((res.bpos[i][1] - 15.0).abs() < 1e-4);
        }
        assert!(res.vpos.is_empty());
        // 有 T-pose 变换时 Python 也会建一个长度 0 的 vmat 列表（不是 None）。
        assert_eq!(res.vmat, Some(Vec::new()));
    }

    let mut en_bones = vec![
        b("Spine", -1, [0.0, 12.0, 0.0], None),
        b("LeftArm_FK", 0, [2.0, 15.0, 0.0], None),
        b("LeftArm", 0, [2.0, 15.0, 0.0], Some(1)),
    ];
    en_bones[2].inherit_rot = Some((1, 1.0));
    let weighted: HashSet<usize> = [2].into_iter().collect();
    let mut log = Logger::none();
    let bs_en = skeleton::prepare_bones(&en_bones, true, &mut log, &weighted, None);
    assert_eq!(bs_en.human_b.get("leftUpperArm"), Some(&2));
    assert!(!bs_en.alias.contains_key(&2));
}

#[test]
fn lower_hips_guard_and_fix_facing() {
    let names = ["hips", "spine", "leftUpperLeg", "rightUpperLeg"];
    let bones: Vec<Bone> = names.iter().map(|n| bone(n, -1, [0.0; 3])).collect();
    let bs = state(
        vec![-1, 0, 0, 0],
        BTreeMap::new(),
        human(&[
            ("hips", 0),
            ("spine", 1),
            ("leftUpperLeg", 2),
            ("rightUpperLeg", 3),
        ]),
    );
    let hm = human(&[
        ("hips", 0),
        ("spine", 1),
        ("leftUpperLeg", 2),
        ("rightUpperLeg", 3),
    ]);
    let deltas = [
        ([0.0, 1.00, 0.0], [0.0, 1.05, 0.0]),
        ([0.0, 1.048, 0.0], [0.0, 1.05, 0.0]),
    ];
    for (idx, (hips_y, spine_y)) in deltas.iter().enumerate() {
        let bpos = vec![*hips_y, *spine_y, [0.1, 0.85, 0.0], [-0.1, 0.85, 0.0]];
        let mut tree = NodeTree::new(&bones, &bs, &bpos, |p| p);
        let mut log = Logger::none();
        tree.lower_hips(&hm, &mut log);
        if idx == 0 {
            assert!((tree.wpos[0][1] - 1.0).abs() < 1e-6);
        } else {
            assert!((tree.wpos[0][1] - (0.85 + 0.43 * 0.20)).abs() < 1e-6);
        }
    }

    // fix_facing：正朝前返回 0；侧着 / 背对按 90° 倍数转回；带刚体不动。
    let base_bones = vec![
        bone("左腕", -1, [1.0, 15.0, 0.0]),
        bone("右腕", -1, [-1.0, 15.0, 0.0]),
    ];
    let base_verts = vec![vertex([1.0, 2.0, 3.0], [0.0, 1.0, 0.0])];
    let make_model = |q: Option<i32>| {
        let mut m = Model::new("朝向");
        let mut b = base_bones.clone();
        let mut vs = base_verts.clone();
        if let Some(q) = q {
            let t = -(q as f64) * std::f64::consts::PI / 2.0;
            let c = t.cos().round() as f32;
            let s = t.sin().round() as f32;
            let rot =
                |v: [f32; 3]| -> [f32; 3] { [v[0] * c + v[2] * s, v[1], -v[0] * s + v[2] * c] };
            for bone in &mut b {
                bone.pos = rot(bone.pos);
            }
            for v in &mut vs {
                v.pos = rot(v.pos);
                v.normal = rot(v.normal);
            }
        }
        m.bones = b;
        m.vertices = vs;
        m.morphs.push(Morph {
            name: "顶点".into(),
            name_en: String::new(),
            panel: 0,
            kind: 1,
            offsets: vec![MorphOffset::Vertex {
                index: 0,
                value: [0.5, 0.0, 0.0],
            }],
        });
        if let Some(q) = q {
            let t = -(q as f64) * std::f64::consts::PI / 2.0;
            let c = t.cos().round() as f32;
            let s = t.sin().round() as f32;
            for off in &mut m.morphs[0].offsets {
                if let MorphOffset::Vertex { value, .. } = off {
                    *value = [
                        value[0] * c + value[2] * s,
                        value[1],
                        -value[0] * s + value[2] * c,
                    ];
                }
            }
        }
        m
    };
    let mut log = Logger::none();
    let mut front = make_model(None);
    assert_eq!(skeleton::fix_facing(&mut front, &mut log, None), 0);
    for (q, want_deg) in [(1i32, 90), (2, 180), (3, 270)] {
        let mut m = make_model(Some(q));
        let mut logs: Vec<String> = Vec::new();
        let deg = {
            let mut sink = |msg: &str, _t: Option<&str>| logs.push(msg.to_string());
            let mut log = Logger::new(&mut sink);
            skeleton::fix_facing(&mut m, &mut log, None)
        };
        assert_eq!(deg, want_deg, "q={q}");
        assert!(!logs.is_empty());
        for (a, b) in m.vertices.iter().zip(base_verts.iter()) {
            for k in 0..3 {
                assert!((a.pos[k] - b.pos[k]).abs() < 1e-4);
                assert!((a.normal[k] - b.normal[k]).abs() < 1e-4);
            }
        }
        for (a, b) in m.bones.iter().zip(base_bones.iter()) {
            for k in 0..3 {
                assert!((a.pos[k] - b.pos[k]).abs() < 1e-4);
            }
        }
        if let MorphOffset::Vertex { value, .. } = &m.morphs[0].offsets[0] {
            assert!((value[0] - 0.5).abs() < 1e-4);
            assert!(value[2].abs() < 1e-4);
        }
    }
    let mut with_rb = make_model(Some(1));
    with_rb.rigid_bodies.push(rigid_body(0, 1));
    assert_eq!(skeleton::fix_facing(&mut with_rb, &mut log, None), 0);
}

#[test]
fn node_tree_prune_add_lower_hips_and_gltf_nodes() {
    let bones = vec![
        bone("root", -1, [0.0; 3]),
        bone("mid", 0, [0.0; 3]),
        bone("leaf", 1, [0.0; 3]),
        bone("other", 0, [0.0; 3]),
    ];
    let bs = state(vec![-1, 0, 1, 0], BTreeMap::new(), BTreeMap::new());
    let bpos = vec![
        [0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 2.0, 0.0],
        [1.0, 0.0, 0.0],
    ];
    let mut tree = NodeTree::new(&bones, &bs, &bpos, |p| p);
    // 拓扑序按（深度, 原索引）：root(0) → mid(1) → other(3) → leaf(2)。
    assert_eq!(tree.names, vec!["root", "mid", "other", "leaf"]);
    assert_eq!(tree.parent, vec![None, Some(0), Some(0), Some(1)]);
    assert_eq!(tree.bone_node(2), Some(3));
    assert_eq!(tree.bone_node(99), None);
    assert_eq!(tree.node_pos(2), [1.0, 0.0, 0.0]);
    assert_eq!(tree.node_pos(3), [0.0, 2.0, 0.0]);
    let idx = tree.add_node("leaf", Some(0), [2.0, 0.0, 0.0]);
    assert_eq!(tree.names[idx], "leaf_2");
    assert!(idx > 3);
    tree.set_parent(idx, Some(2));
    assert_eq!(tree.parent[idx], Some(2));

    let mut tree2 = NodeTree::new(&bones, &bs, &bpos, |p| p);
    let new = tree2.prune([3usize].into_iter(), false);
    assert_eq!(new.len(), 3);
    assert_eq!(tree2.names, vec!["root", "mid", "leaf"]);
    assert_eq!(tree2.bone_node(2), Some(2));

    let mut tree3 = NodeTree::new(&bones, &bs, &bpos, |p| p);
    let new3 = tree3.prune([3usize].into_iter(), true);
    assert_eq!(new3.len(), 1);
    assert_eq!(tree3.names, vec!["leaf"]);
    assert_eq!(tree3.parent, vec![None]);
    assert_eq!(tree3.bone_node(2), Some(0));
    assert_eq!(tree3.bone_node(0), None);
    let (nodes, top) = tree3.gltf_nodes();
    assert_eq!(top, vec![0]);
    assert_eq!(nodes[0].translation, [0.0, 2.0, 0.0]);
    assert_eq!(nodes[0].children, None);

    let tree4 = NodeTree::new(&bones, &bs, &bpos, |p| p);
    let (nodes, top) = tree4.gltf_nodes();
    assert_eq!(top, vec![0]);
    assert_eq!(nodes[3].translation, [0.0, 1.0, 0.0]);
    assert_eq!(nodes[0].children, Some(vec![1, 2]));

    let view = Vec3View::from_f32(&[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
    assert_eq!(view.len(), 2);
    assert_eq!(view[1], [4.0, 5.0, 6.0]);
    assert_eq!(view.iter().count(), 2);

    let _ = (
        BTreeSet::<u8>::new(),
        humanoid::REQUIRED_1_0.len(),
        skeleton::Vec3View::new(vec![]),
    );
}
