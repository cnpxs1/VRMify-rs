//! PMX → VRM 主流程，移植自 `convert/pmx2vrm.py` 的 `convert()` 函数。
//!
//! 各阶段算法都在 `vrmconv` 对应的 Rust 模块里，这里只负责按 Python 版的顺序
//! 串起来：读模型 → 规则 → 骨架/T-pose → 物理 → 网格/材质 → 表情 → glTF →
//! VRM 扩展 → 写出 VRM 文件。

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};
use vrmify_formats::imgio::AlphaStats;
use vrmify_formats::model::Model;
use vrmify_formats::pmxio;
use vrmify_formats::vrmio::{self, GlbBuilder};
use vrmify_rules::RuleSet;

use crate::logging::Logger;
use crate::{
    autophys, checks, expressions, materials, mesh, morphbake, skeleton, springbone, springbone_v0,
    vrm_ext,
};

/// 缩放方式。Python 版接受 `"auto"`、`"mmd"`、`None`、`""` 或具体数字。
#[derive(Clone, Debug, PartialEq)]
pub enum ScaleMode {
    /// 按模型高度归一到 1.6 m。
    Auto,
    /// 显式倍率。
    Factor(f64),
}

impl Default for ScaleMode {
    fn default() -> Self {
        ScaleMode::Auto
    }
}

impl ScaleMode {
    /// 从 Python 风格的取值解析（字符串或数字）。
    pub fn from_value(v: Option<&Value>) -> Self {
        match v {
            None | Some(Value::Null) => ScaleMode::Auto,
            Some(Value::Number(n)) => n.as_f64().map(ScaleMode::Factor).unwrap_or(ScaleMode::Auto),
            Some(Value::String(s)) => {
                if s.is_empty() || s == "auto" || s == "mmd" {
                    ScaleMode::Auto
                } else {
                    s.parse::<f64>()
                        .map(ScaleMode::Factor)
                        .unwrap_or(ScaleMode::Auto)
                }
            }
            _ => ScaleMode::Auto,
        }
    }
}

/// `convert()` 的选项，对应 Python 函数的关键字参数及其默认值。
#[derive(Clone, Debug)]
pub struct ConvertOptions {
    /// "1.0"（默认）或 "0.x"/"0x"。
    pub spec: String,
    pub scale_mode: ScaleMode,
    /// "auto"（默认）/ "y180"（视同 auto）/ "none"（调试用，不做手性反射）。
    pub rotate: String,
    /// `None` = 自动判定缠绕顺序；`Some(true/false)` = 强制。
    pub reverse_winding: Option<bool>,
    /// VRM 元数据（title/author/version/...）。
    pub meta: Value,
    /// `None` = 全部；`Some(0)` = 不导出；`Some(n)` = 只取前 n 个。
    pub max_morphs: Option<usize>,
    pub force_double_sided: bool,
    pub tpose: bool,
    pub outline: bool,
    pub sparse_morphs: bool,
    pub spring: bool,
    pub spring_skirt: bool,
    pub spring_stiffness: f64,
    pub spring_gravity: Option<f64>,
    pub spring_gravity_skirt: Option<f64>,
    pub spring_center: bool,
    /// 旧版扁平物理选项（`spring_opts` 字典）。
    pub spring_opts: Option<Map<String, Value>>,
    pub tex_max: u32,
    pub tex_jpeg: bool,
    pub auto_spring: bool,
    pub gaze: bool,
    pub combo_expr: bool,
    pub extra_expr: bool,
    pub collapse_bones: bool,
    pub threads: usize,
    /// 规则 spec（JSON 值：字符串/数组/对象），`None` = 只用内置规则。
    pub rules: Option<Value>,
}

impl Default for ConvertOptions {
    fn default() -> Self {
        ConvertOptions {
            spec: "1.0".to_string(),
            scale_mode: ScaleMode::Auto,
            rotate: "auto".to_string(),
            reverse_winding: None,
            meta: json!({}),
            max_morphs: None,
            force_double_sided: false,
            tpose: true,
            outline: false,
            sparse_morphs: true,
            spring: true,
            spring_skirt: true,
            spring_stiffness: 1.0,
            spring_gravity: None,
            spring_gravity_skirt: None,
            spring_center: true,
            spring_opts: None,
            tex_max: 0,
            tex_jpeg: false,
            auto_spring: true,
            gaze: true,
            combo_expr: true,
            extra_expr: true,
            collapse_bones: true,
            threads: 4,
            rules: None,
        }
    }
}

/// 调用方已经算好的输入（对应 Python `convert()` 的 `model` / `raw_weights` /
/// `tex_alpha` / `tex_files` / `opaque_tex` 参数）。
#[derive(Default)]
pub struct ConvertInputs {
    pub model: Option<Model>,
    pub raw_weights: Option<skeleton::VertexWeights>,
    pub tex_alpha: Option<HashMap<String, Option<AlphaStats>>>,
    pub tex_files: Option<HashMap<i32, PathBuf>>,
    pub opaque_tex: Option<BTreeSet<i32>>,
}

/// 转换统计，对应 Python `convert()` 的返回 dict。
#[derive(Clone, Debug, Default)]
pub struct ConvertStats {
    pub nodes: usize,
    pub primitives: usize,
    pub meshes: usize,
    pub morphs: usize,
    pub bytes: usize,
    pub scale: f64,
    pub vertices: usize,
}

#[derive(Debug, thiserror::Error)]
pub enum ConvertError {
    #[error("{0}")]
    Message(String),
    #[error("PMX 读取失败：{0}")]
    Pmx(#[from] pmxio::PmxError),
    #[error("文件读写失败：{0}")]
    Io(#[from] std::io::Error),
    #[error("VRM 写出失败：{0}")]
    VrmIo(#[from] vrmio::VrmIoError),
}

type Result<T> = std::result::Result<T, ConvertError>;

/// PMX → VRM 入口。
pub fn convert(
    pmx_path: &Path,
    vrm_path: &Path,
    opts: &ConvertOptions,
    log: &mut Logger,
) -> Result<ConvertStats> {
    convert_with_inputs(pmx_path, vrm_path, opts, log, ConvertInputs::default())
}

/// 带预读输入（模型、权重、贴图统计）的 PMX → VRM 入口。
pub fn convert_with_inputs(
    pmx_path: &Path,
    vrm_path: &Path,
    opts: &ConvertOptions,
    log: &mut Logger,
    inputs: ConvertInputs,
) -> Result<ConvertStats> {
    let ConvertInputs {
        model,
        raw_weights,
        tex_alpha,
        tex_files,
        opaque_tex,
    } = inputs;
    // 设环境变量 VRMIFY_PROFILE=1 时在 stderr 打出各阶段的毫秒耗时（开发/PROFILE 用）。
    let profile = std::env::var_os("VRMIFY_PROFILE").is_some();
    let mut mark_t = std::time::Instant::now();
    macro_rules! mark {
        ($name:expr) => {
            if profile {
                let _now = std::time::Instant::now();
                eprintln!(
                    "PROFILE\t{}\t{:.3}",
                    $name,
                    _now.duration_since(mark_t).as_secs_f64() * 1000.0
                );
                mark_t = _now;
            }
        };
    }

    if let Some(parent) = vrm_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let mut model = match model {
        Some(m) => m,
        None => pmxio::read_pmx(pmx_path)?,
    };
    mark!("read_pmx");

    // ---- 规则：与 Python 相同，解析时可用到模型特征（when）与文件名
    let path_str = pmx_path.to_str().map(|s| s.to_string());
    let rs: RuleSet = {
        let mut rule_log = |msg: &str, tag: Option<&str>| log.log(msg, tag);
        vrmify_rules::resolve(
            opts.rules.as_ref(),
            Some(&model),
            path_str.as_deref(),
            Some(&mut rule_log),
        )
    };

    skeleton::fix_facing(&mut model, log, Some(&rs));

    let is1 = opts.spec.starts_with('1');
    let verts = &model.vertices;
    let faces = &model.faces;

    // ---- 缩放
    let scale = match &opts.scale_mode {
        ScaleMode::Factor(f) => *f,
        ScaleMode::Auto => {
            let nvert = verts.len();
            let mut used: HashSet<usize> = HashSet::new();
            for &f in faces {
                let i = f as usize;
                if i < nvert {
                    used.insert(i);
                }
            }
            let mut ymin = f64::INFINITY;
            let mut ymax = f64::NEG_INFINITY;
            let use_used = !used.is_empty() && used.len() < nvert;
            for (i, v) in verts.iter().enumerate() {
                if use_used && !used.contains(&i) {
                    continue;
                }
                let y = v.pos[1] as f64;
                if y < ymin {
                    ymin = y;
                }
                if y > ymax {
                    ymax = y;
                }
            }
            let height = if ymin.is_finite() && ymax.is_finite() {
                ymax - ymin
            } else {
                0.0
            };
            if height > 1e-6 {
                1.6 / height
            } else {
                0.08
            }
        }
    };

    // ---- 手性修正
    let rotate_auto = opts.rotate.is_empty() || opts.rotate == "auto" || opts.rotate == "y180";
    let (mx, mz) = if rotate_auto {
        if is1 {
            (1.0f64, -1.0f64)
        } else {
            (-1.0f64, 1.0f64)
        }
    } else {
        (1.0, 1.0)
    };
    let xf =
        move |p: [f64; 3]| -> [f64; 3] { [p[0] * mx * scale, p[1] * scale, p[2] * mz * scale] };
    let xf_dir = move |p: [f64; 3]| -> [f64; 3] { [p[0] * mx, p[1], p[2] * mz] };

    log.log(
        format!(
            "PMX：顶点 {} · 三角面 {} · 骨骼 {} · 材质 {} · 表情 {}",
            model.vertices.len(),
            model.faces.len() / 3,
            model.bones.len(),
            model.materials.len(),
            model.morphs.len()
        ),
        None,
    );
    if let Some((n, text)) = &model.trailing {
        log.log(
            format!(
                "PMX：文件末尾附加了 {} 字节不属于模型的数据（{}），已忽略",
                n,
                text.as_deref()
                    .filter(|s| !s.is_empty())
                    .unwrap_or("空白填充")
            ),
            None,
        );
    }

    // ---- 骨骼预处理
    mark!("rules+fix_facing+setup");
    let raw_weights = match raw_weights {
        Some(w) => w,
        None => mesh::vertex_weights(&model.vertices, model.bones.len(), &BTreeMap::new(), None),
    };
    let weighted: HashSet<usize> = raw_weights
        .iter()
        .flat_map(|wl| wl.iter())
        .filter(|(_, w)| *w > 0.0)
        .map(|(b, _)| *b)
        .collect();

    let mut bs = skeleton::prepare_bones(&model.bones, is1, log, &weighted, Some(&rs));
    skeleton::attach_full_knee_grants(&model.bones, &mut bs, &weighted, &model.rigid_bodies, log);
    let mut vweights = mesh::vertex_weights(
        &model.vertices,
        model.bones.len(),
        &bs.alias,
        Some(&raw_weights),
    );
    vweights = skeleton::remap_waist_weights(&model.bones, &bs, &vweights, log);
    vweights = mesh::repair_face_weights(&model, &bs, &vweights, log);
    for mm in mesh::mirror_mismatches(&model.vertices, &raw_weights, &vweights, &bs.human_b, 20) {
        log.log(
            format!(
                "权重：左右对称的 {} 对顶点，右侧主要绑在 {}（{}），左侧却绑在 {}（{}），动作时这部分会变形。可能是模型的权重错误，建议在 PmxEditor 中检查",
                mm.pairs,
                model.bones[mm.right_bone].name,
                mesh::limb_part(&mm.right_part),
                model.bones[mm.left_bone].name,
                mesh::limb_part(&mm.left_part)
            ),
            Some("warn"),
        );
    }
    mark!("weights_skeleton");
    let tp = skeleton::apply_tpose(
        &model.vertices,
        &model.bones,
        &bs,
        &vweights,
        opts.tpose,
        log,
    );

    // ---- 缠绕顺序：必须用手性修正后的数据投票
    let reverse_winding = match opts.reverse_winding {
        Some(v) => v,
        None => {
            let (flip, ag, dis) =
                pmxio::detect_winding(&tp.vpos, &tp.vnrm, &model.faces, 4000, [mx, 1.0, mz], scale);
            log.log(
                format!(
                    "绕序自动判定（手性修正后）：与法线同向 {} 面 / 反向 {} 面 → {}",
                    ag,
                    dis,
                    if flip { "需要反转" } else { "保持不变" }
                ),
                None,
            );
            flip
        }
    };
    log.log(
        format!(
            "缩放：{:.5}（MMD 单位 → 米）· 手性修正：{} · 绕序：{}",
            scale,
            if (mx, mz) != (1.0, 1.0) {
                if is1 {
                    "Z 轴取反"
                } else {
                    "X 轴取反"
                }
            } else {
                "无"
            },
            if reverse_winding {
                "反转"
            } else {
                "保持不变"
            }
        ),
        None,
    );

    mark!("apply_tpose+winding");
    // ---- 骨骼 → glTF 节点
    let mut tree = skeleton::NodeTree::new(&model.bones, &bs, &tp.bpos, xf);
    let roots: Vec<String> = if is1 {
        Vec::new()
    } else {
        let mut out = Vec::new();
        for s in ["left", "right"] {
            if bs.human_b.contains_key(&format!("{s}ThumbIntermediate"))
                && !bs.human_b.contains_key(&format!("{s}ThumbProximal"))
            {
                out.push(format!("{s}ThumbProximal"));
            }
        }
        out
    };
    let mut human = tree.humanoid(
        &bs.human_b,
        &bs.required,
        skeleton::unit_vector(is1),
        log,
        &roots,
    );
    tree.lower_hips(&human, log);
    mark!("node_tree+humanoid");

    // ---- 自动物理、按比例付与骨拆权重、检查
    if opts.spring && opts.auto_spring && autophys::needed(&model) {
        autophys::synthesize(
            &mut model,
            &bs.parents,
            &bs.alias,
            &bs.human_b,
            log,
            Some(&rs),
        );
    }
    mark!("autophys");
    vweights = skeleton::split_partial(&model.bones, &bs, &vweights, &model.rigid_bodies, log);
    checks::report(
        &model.bones,
        &bs,
        &raw_weights,
        &vweights,
        &tp.bpos,
        &tp.vpos,
        scale,
        log,
    );
    mark!("split_partial+checks");

    let spring_transform = springbone::SpringTransform { scale, mx, mz };
    let mut spring_ext: Option<Value> = None;
    if opts.spring {
        let cfg = springbone::SpringConfig::from_rules(
            Some(&rs),
            &springbone::SpringConfigOptions {
                include_lower: opts.spring_skirt,
                stiffness_mul: opts.spring_stiffness,
                gravity: opts.spring_gravity,
                gravity_lower: opts.spring_gravity_skirt,
                spring_opts: opts.spring_opts.clone(),
            },
        );
        spring_ext = springbone::build_springs(
            &model,
            &bs.parents,
            &bs.alias,
            &bs.human_b,
            tp.glob.as_ref(),
            &tp.bpos,
            scale,
            &spring_transform,
            &cfg,
            &mut tree,
            true,
            Some((&tp.vnrm, &vweights)),
            log,
        );
    }
    if spring_ext.is_some() && !is1 {
        let keep: Vec<usize> = human.values().copied().collect();
        vweights = springbone_v0::fold(
            &mut tree,
            &model.bones,
            &vweights,
            spring_ext.as_mut().unwrap(),
            &keep,
            log,
        );
    }
    mark!("springbone");
    human = prune_nodes(
        &mut tree,
        &model.bones,
        &vweights,
        &human,
        &mut spring_ext,
        opts.collapse_bones,
        log,
    );
    let (tree_nodes, top_nodes) = tree.gltf_nodes();
    let mut nodes: Vec<Value> = tree_nodes
        .iter()
        .map(|n| serde_json::to_value(n).expect("GltfNode 序列化"))
        .collect();
    if spring_ext.is_some() && !is1 {
        springbone_v0::order_children(&mut nodes, spring_ext.as_ref().unwrap());
    }
    mark!("prune+nodes");

    // ---- 视线转角
    let eyes = [
        bs.human_b.get("leftEye").copied(),
        bs.human_b.get("rightEye").copied(),
    ];
    let (look, note) = if eyes.iter().any(|e| e.is_some()) {
        morphbake::eye_look_range(&model, &vweights, &bs.parents, eyes)
    } else {
        (None, None)
    };
    if let Some(lk) = &look {
        let f = |k: &str| lk.get(k).and_then(Value::as_f64).unwrap_or(10.0);
        log.log(
            format!(
                "视线：左右 {:.1}° · 下 {:.1}° · 上 {:.1}°（{}）",
                f("lookLeft"),
                f("lookDown"),
                f("lookUp"),
                note.as_deref().unwrap_or("")
            ),
            None,
        );
    } else if let Some(note) = &note {
        log.log(format!("视线：{note}"), Some("warn"));
    }
    mark!("eye_look_range");

    // ---- 表情材料准备
    let mut gb = GlbBuilder::new();
    gb.samplers.push(vrmio::default_sampler());
    let gaze_extra = gaze_extras(
        &model,
        &bs.human_b,
        opts.gaze,
        opts.extra_expr && opts.max_morphs != Some(0),
        log,
        look.as_ref(),
        &rs,
    );
    if opts.extra_expr && opts.max_morphs != Some(0) {
        expressions::add_extras(&mut model, log, None, Some(&rs));
    }
    let mut flat_panels: Vec<u8> = Vec::new();
    let mut flat = expressions::_flatten_morphs(
        &model.morphs,
        Some(&model),
        Some(&gaze_extra),
        Some(&raw_weights),
        Some(&bs.human_b),
        Some(&bs.alias),
        Some(&mut flat_panels),
        Some(log),
    );
    let gaze_names: HashSet<String> = gaze_extra.iter().map(|(n, _)| n.clone()).collect();
    let gaze_split = morphbake::split_gaze(&mut flat, &gaze_names);
    while flat_panels.len() < flat.len() {
        flat_panels.push(4);
    }
    if let Some(m) = opts.max_morphs {
        if m < flat.len() {
            flat.truncate(m);
            flat_panels.truncate(m);
        }
    }
    mark!("gaze+flatten_morphs");

    // ---- 材质构建（持有 gb 的可变借用，用完 drop 后才能直接再用 gb）
    let base_dir = std::path::absolute(pmx_path)
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."));
    let mut tex_opt = vrmify_formats::imgio::TextureOptimizer::new(opts.tex_max, opts.tex_jpeg);
    let mut mats = materials::MaterialBuilder::new(
        &model,
        base_dir,
        &mut gb,
        is1,
        &flat,
        materials::MaterialBuilderOptions {
            outline: opts.outline,
            force_double_sided: opts.force_double_sided,
            scale: Some(scale),
            ignore_global_alpha_morph: None,
            prune_dead_alpha0: None,
            rules: Some(&rs),
            known_alpha: tex_alpha.unwrap_or_default(),
            tex_files: tex_files.unwrap_or_default(),
            opaque_tex: opaque_tex.unwrap_or_default(),
            tex_opt: Some(&mut tex_opt),
        },
    );
    mark!("material_builder_new");
    mats.prefetch(opts.threads);
    mark!("tex_prefetch");
    let joint_bones: Vec<usize> = (0..model.bones.len())
        .filter(|&i| tree.bone_node(i).is_some())
        .collect();
    let joint_slot: HashMap<usize, usize> = joint_bones
        .iter()
        .enumerate()
        .map(|(k, &b)| (b, k))
        .collect();
    let dead: HashSet<usize> = mats.dead_mats.iter().copied().collect();
    let (mut prims, mat_gidx) = mesh::build_primitives(
        &model,
        xf,
        xf_dir,
        &tp.vpos,
        &tp.vnrm,
        &vweights,
        reverse_winding,
        |mi, mat| mats.make(mi, mat),
        Some(&dead),
        Some(&joint_slot),
    );
    mark!("build_primitives");
    mats.finalize();
    log.log(format!("网格：按材质分为 {} 个部分", prims.len()), None);
    mats.log_summary(log);
    if prims.is_empty() {
        return Err(ConvertError::Message("此 PMX 没有可用的面数据".to_string()));
    }
    mark!("finalize+summary");
    mesh::write_accessors(mats.gb, &mut prims, true);
    mark!("write_accessors");

    // ---- 表情 → morph target + VRM expression
    let hidden: HashSet<String> = gaze_split.values().map(|v| v.1.clone()).collect();
    let mut expr = expressions::build_expressions(
        &flat,
        &mut prims,
        &mut mats,
        &mat_gidx,
        xf,
        tp.vmat.as_deref(),
        is1,
        opts.sparse_morphs,
        log,
        expressions::BuildExpressionsOptions {
            combo: opts.combo_expr,
            hidden: &hidden,
            flat_panels: Some(&flat_panels),
            rules: Some(&rs),
        },
    );
    mark!("build_expressions");
    gaze_binds(&mut expr, &gaze_split, look.as_ref(), is1);
    let target_names: Vec<String> = expr
        .get("target_names")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();

    // ---- 按表情分网格
    let groups = mesh::group_meshes(&prims, target_names.len());
    let body_name = if model.name.is_empty() {
        "body"
    } else {
        model.name.as_str()
    };
    let (gltf_meshes, where_) = mesh::build_meshes(
        mats.gb,
        &mut prims,
        &groups,
        &target_names,
        body_name,
        opts.sparse_morphs,
        !is1,
    );
    mark!("build_meshes");
    if gltf_meshes.len() > 1 {
        let parts: Vec<String> = gltf_meshes
            .iter()
            .map(|m| {
                format!(
                    "{}：{} 个表情",
                    m.get("name").and_then(Value::as_str).unwrap_or(""),
                    m.get("extras")
                        .and_then(|e| e.get("targetNames"))
                        .and_then(Value::as_array)
                        .map(|a| a.len())
                        .unwrap_or(0)
                )
            })
            .collect();
        log.log(
            format!(
                "网格：按表情分为 {} 个（{}）",
                gltf_meshes.len(),
                parts.join("、")
            ),
            None,
        );
    }

    // ---- inverseBindMatrices
    let mut inv: Vec<f64> = Vec::with_capacity(joint_bones.len() * 16);
    for &i in &joint_bones {
        if let Some(node) = tree.bone_node(i) {
            let p = tree.node_pos(node);
            inv.extend_from_slice(&[
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -p[0], -p[1], -p[2],
                1.0,
            ]);
        }
    }
    if inv.is_empty() {
        inv = vec![
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
    }
    let ibm = mats
        .gb
        .add_accessor(&inv, vrmio::FLOAT, "MAT4", Option::<u32>::None, false, None);

    // ---- 网格节点、根节点
    let mut taken: HashSet<String> = nodes
        .iter()
        .filter_map(|n| n.get("name").and_then(Value::as_str).map(str::to_string))
        .collect();
    let mut mesh_nodes: Vec<usize> = Vec::with_capacity(gltf_meshes.len());
    for (k, m) in gltf_meshes.iter().enumerate() {
        mesh_nodes.push(nodes.len());
        let base_name = if gltf_meshes.len() == 1 {
            "mesh"
        } else {
            m.get("name").and_then(Value::as_str).unwrap_or("mesh")
        };
        let nm = expressions::uniq_name(base_name, &taken);
        taken.insert(nm.clone());
        nodes.push(json!({"name": nm, "mesh": k, "skin": 0}));
    }
    let root_index = nodes.len();
    let mut root_children = top_nodes.clone();
    root_children.extend(mesh_nodes.iter().copied());
    nodes.push(json!({"name": "root", "children": root_children}));
    let mut joints: Vec<usize> = joint_bones
        .iter()
        .filter_map(|&i| tree.bone_node(i))
        .collect();
    if joints.is_empty() {
        joints = vec![0];
    }
    mark!("ibm+nodes");

    // ---- 表情绑定里的全局 morph 序号 → 各网格内序号
    mesh::remap_binds(&mut expr, &where_, &mesh_nodes, is1);

    // 先取出材质输出，再释放 mats 对 gb 的借用
    let materials_json = mats.materials.clone();
    let props_0x = mats.props_0x.clone();
    drop(mats);

    // ---- VRM 扩展
    let meta = if opts.meta.is_object() {
        opts.meta.clone()
    } else {
        json!({})
    };
    let title = meta
        .get("title")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| {
            if model.name.is_empty() {
                "PMX Model".to_string()
            } else {
                model.name.clone()
            }
        });
    let extension = if is1 {
        let mut vrm = vrm_ext::build_vrm1(&meta, &title, &human, &mesh_nodes, &expr, look.as_ref());
        let _ = &mut vrm;
        if let Some(se) = spring_ext.as_mut() {
            if let Some(springs) = se.get_mut("springs").and_then(Value::as_array_mut) {
                for sp in springs {
                    if let Some(obj) = sp.as_object_mut() {
                        if obj.get("center").and_then(Value::as_str) == Some("root") {
                            obj.insert("center".to_string(), json!(root_index));
                        } else if opts.spring_center && !obj.contains_key("center") {
                            obj.insert("center".to_string(), json!(root_index));
                        }
                    }
                }
            }
        }
        let mut extensions_used = vec![json!("VRMC_vrm"), json!("VRMC_materials_mtoon")];
        let mut extensions = Map::new();
        extensions.insert("VRMC_vrm".to_string(), vrm);
        if let Some(se) = &spring_ext {
            extensions_used.push(json!("VRMC_springBone"));
            extensions.insert("VRMC_springBone".to_string(), se.clone());
        }
        (Value::Array(extensions_used), Value::Object(extensions))
    } else {
        let secondary = spring_ext.as_ref().map(|se| {
            springbone_v0::to_secondary(
                se,
                &nodes,
                if opts.spring_center {
                    Some(root_index)
                } else {
                    None
                },
                log,
                Some(root_index),
            )
        });
        let vrm = vrm_ext::build_vrm0(
            &meta,
            &title,
            &human,
            &expr,
            &Value::Array(props_0x),
            look.as_ref(),
            gltf_meshes.len(),
            secondary.as_ref(),
        );
        let mut extensions = Map::new();
        extensions.insert("VRM".to_string(), vrm);
        (Value::Array(vec![json!("VRM")]), Value::Object(extensions))
    };
    mark!("vrm_extension");

    // ---- 组装 glTF
    let has_images = !gb.images.is_empty();
    let mut gltf = json!({
        "asset": {"version": "2.0", "generator": "VRMify"},
        "scene": 0,
        "scenes": [{"nodes": [root_index]}],
        "nodes": nodes,
        "meshes": gltf_meshes,
        "skins": [{"joints": joints, "inverseBindMatrices": ibm, "skeleton": root_index}],
        "materials": materials_json,
        "accessors": std::mem::take(&mut gb.accessors),
        "bufferViews": std::mem::take(&mut gb.buffer_views),
        "buffers": [{"byteLength": gb.bin_length()}],
    });
    if has_images {
        gltf["images"] = Value::Array(std::mem::take(&mut gb.images));
        gltf["textures"] = Value::Array(std::mem::take(&mut gb.textures));
        gltf["samplers"] = Value::Array(std::mem::take(&mut gb.samplers));
    }
    gltf["extensionsUsed"] = extension.0;
    gltf["extensions"] = extension.1;
    mark!("gltf_assemble");

    let size = vrmio::write_glb(&gltf, &gb, vrm_path)?;
    mark!("write_glb");
    let n_expr = if is1 {
        expr.get("preset")
            .and_then(Value::as_object)
            .map(|m| m.len())
            .unwrap_or(0)
            + expr
                .get("custom")
                .and_then(Value::as_object)
                .map(|m| m.len())
                .unwrap_or(0)
    } else {
        expr.get("blend_groups")
            .and_then(Value::as_array)
            .map(|a| a.len())
            .unwrap_or(0)
    };
    log.log(
        format!(
            "已写出 {}（{:.2} MB）· 节点 {} · morph target {} · 表情 {}",
            vrm_path
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default(),
            size as f64 / 1048576.0,
            nodes_len(&gltf),
            target_names.len(),
            n_expr
        ),
        Some("ok"),
    );
    let vertices: usize = prims.iter().map(|p| p.vcount).sum();
    mark!("finalize_stats");
    let _ = mark_t;
    Ok(ConvertStats {
        nodes: nodes_len(&gltf),
        primitives: prims.len(),
        meshes: gltf_meshes.len(),
        morphs: target_names.len(),
        bytes: size,
        scale,
        vertices,
    })
}

fn nodes_len(gltf: &Value) -> usize {
    gltf.get("nodes")
        .and_then(Value::as_array)
        .map(|a| a.len())
        .unwrap_or(0)
}

/// 对应 Python `pmx2vrm._gaze`：要补的视线表情 → `[(名字, 骨骼表情 offsets)]`。
fn gaze_extras(
    model: &Model,
    human_b: &BTreeMap<String, usize>,
    enabled: bool,
    _extra_allowed: bool,
    log: &mut Logger,
    look: Option<&Value>,
    rules: &RuleSet,
) -> Vec<(String, Vec<morphbake::BoneOffset>)> {
    if !enabled || !human_b.contains_key("leftEye") || !human_b.contains_key("rightEye") {
        return Vec::new();
    }
    let tkey = expressions::table_key(true, Some(rules));
    let ckey = expressions::cn_key(Some(rules));
    let empty_keys: HashSet<String> = HashSet::new();
    let mut have: HashSet<String> = HashSet::new();
    for mo in &model.morphs {
        let p = expressions::_table_preset(
            &mo.name,
            true,
            &empty_keys,
            Some(&tkey),
            Some(&ckey),
            Some(rules),
        )
        .or_else(|| expressions::_preset_en(&mo.name, true));
        if let Some(p) = p {
            have.insert(p);
        }
    }
    let mut deg = morphbake::gaze_deg_from_value(look);
    for (a, b, axis) in morphbake::GAZE_PAIRS {
        if !have.contains(a) && !have.contains(b) {
            let m = morphbake::gaze_max(axis);
            deg.insert(a.to_string(), m);
            deg.insert(b.to_string(), m);
        }
    }
    let out: Vec<_> = morphbake::gaze_offsets(
        human_b.get("leftEye").copied(),
        human_b.get("rightEye").copied(),
        Some(&deg),
    )
    .into_iter()
    .filter(|(n, _)| !have.contains(n))
    .collect();
    if !out.is_empty() {
        log.log(
            format!(
                "表情：补充视线表情 {}（由转动眼骨烘焙，lookAt 仍使用骨骼）",
                out.iter()
                    .map(|(n, _)| n.as_str())
                    .collect::<Vec<_>>()
                    .join(" / ")
            ),
            None,
        );
    }
    out
}

/// 对应 Python `pmx2vrm._gaze_binds`：拆过的视线表情的 morph 绑定改到横向场 + 深度场。
fn gaze_binds(
    expr: &mut Value,
    split: &BTreeMap<String, (String, String, String)>,
    look: Option<&Value>,
    is1: bool,
) {
    if split.is_empty() {
        return;
    }
    let names: Vec<String> = expr
        .get("target_names")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    let deg = morphbake::gaze_deg_from_value(look);
    for (p, (tan, depth, axis)) in split {
        let d = deg.get(p).copied().unwrap_or(10.0);
        let (wt, wd) = morphbake::gaze_weights(d, axis);
        let Some(idx_tan) = names.iter().rposition(|n| n == tan) else {
            continue;
        };
        let Some(idx_depth) = names.iter().rposition(|n| n == depth) else {
            continue;
        };
        let slots = [(idx_tan, wt), (idx_depth, wd)];
        if is1 {
            if let Some(obj) = expr.get_mut("preset").and_then(|v| v.get_mut(p)) {
                let source_ok = obj
                    .get("extras")
                    .and_then(|e| e.get("source"))
                    .and_then(Value::as_str)
                    == Some(p.as_str());
                if source_ok {
                    let binds: Vec<Value> = slots
                        .iter()
                        .map(|(i, w)| json!({"node": 0, "index": i, "weight": w}))
                        .collect();
                    obj["morphTargetBinds"] = Value::Array(binds);
                }
            }
        } else if let Some(groups) = expr.get_mut("blend_groups").and_then(Value::as_array_mut) {
            for gr in groups {
                let is_match = gr.get("name").and_then(Value::as_str) == Some(p.as_str())
                    && gr.get("presetName").and_then(Value::as_str)
                        == Some(p.to_lowercase().as_str());
                if is_match {
                    let binds: Vec<Value> = slots
                        .iter()
                        .map(|(i, w)| {
                            json!({"mesh": 0, "index": i, "weight": materials::round_digits(w * 100.0, 4)})
                        })
                        .collect();
                    gr["binds"] = Value::Array(binds);
                }
            }
        }
    }
}

/// 对应 Python `pmx2vrm._prune_nodes`：去掉不起作用的节点并重映射 humanoid 与
/// spring 扩展里的节点号。
fn prune_nodes(
    tree: &mut skeleton::NodeTree,
    bones: &[vrmify_formats::model::Bone],
    vweights: &skeleton::VertexWeights,
    human: &BTreeMap<String, usize>,
    spring_ext: &mut Option<Value>,
    collapse: bool,
    log: &mut Logger,
) -> BTreeMap<String, usize> {
    if bones.is_empty() {
        return human.clone();
    }
    let mut core: HashSet<usize> = human.values().copied().collect();
    let mut used_bones: HashSet<usize> = HashSet::new();
    for wl in vweights {
        for (b, w) in wl {
            if *w > 0.0 {
                used_bones.insert(*b);
            }
        }
    }
    for b in &used_bones {
        if let Some(n) = tree.bone_node(*b) {
            core.insert(n);
        }
    }
    if let Some(se) = spring_ext.as_ref() {
        if let Some(springs) = se.get("springs").and_then(Value::as_array) {
            for sp in springs {
                if let Some(joints) = sp.get("joints").and_then(Value::as_array) {
                    for j in joints {
                        if let Some(n) = j.get("node").and_then(Value::as_u64) {
                            core.insert(n as usize);
                        }
                    }
                }
                if let Some(c) = sp.get("center").and_then(Value::as_u64) {
                    core.insert(c as usize);
                }
            }
        }
        if let Some(cols) = se.get("colliders").and_then(Value::as_array) {
            for c in cols {
                if let Some(n) = c.get("node").and_then(Value::as_u64) {
                    core.insert(n as usize);
                }
            }
        }
    }
    let before = tree.names.len();
    let new = tree.prune(core, collapse);
    if let Some(se) = spring_ext.as_mut() {
        if let Some(springs) = se.get_mut("springs").and_then(Value::as_array_mut) {
            for sp in springs {
                if let Some(joints) = sp.get_mut("joints").and_then(Value::as_array_mut) {
                    for j in joints {
                        if let Some(n) = j.get("node").and_then(Value::as_u64) {
                            if let Some(&nn) = new.get(&(n as usize)) {
                                j["node"] = json!(nn);
                            }
                        }
                    }
                }
                if let Some(c) = sp.get("center").and_then(Value::as_u64) {
                    if let Some(&nn) = new.get(&(c as usize)) {
                        sp["center"] = json!(nn);
                    }
                }
            }
        }
        if let Some(cols) = se.get_mut("colliders").and_then(Value::as_array_mut) {
            for c in cols {
                if let Some(n) = c.get("node").and_then(Value::as_u64) {
                    if let Some(&nn) = new.get(&(n as usize)) {
                        c["node"] = json!(nn);
                    }
                }
            }
        }
    }
    if before > tree.names.len() {
        log.log(
            format!(
                "骨骼：已去掉 {} 个不起作用的节点（{}），保留 {} 个",
                before - tree.names.len(),
                if collapse {
                    "无权重且不属于 humanoid、物理的骨，包括中间的控制骨"
                } else {
                    "IK、末端骨、已合并的付与骨等无权重且不属于 humanoid、物理的骨"
                },
                tree.names.len()
            ),
            None,
        );
    }
    human
        .iter()
        .filter_map(|(k, v)| new.get(v).map(|&n| (k.clone(), n)))
        .collect()
}
