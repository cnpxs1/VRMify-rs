//! 原始 PMX 忠实预览 GLB 构建器（直通几何、原始骨骼树、材质与顶点表情，不做 VRM 二次修正）。
//! 移植自 `convert/pmx_preview.py`，供「只转 PMX」与原样 PMX 检视使用。

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};
use vrmify_formats::model::{Model, Morph, MorphOffset};
use vrmify_formats::pmxio;
use vrmify_formats::vrmio::{self, GlbBuilder};

use crate::expressions;
use crate::logging::Logger;
use crate::materials::{self, MaterialBuilder, MaterialBuilderOptions};
use crate::mesh;

/// 一 MMD 单位对应多少米（预览固定按此缩放）。
pub const MMD_TO_METER: f64 = 0.08;
const HEAD_NAMES: [&str; 4] = ["頭", "head", "bip01 head", "mixamorig:head"];

#[derive(Clone, Debug, Default)]
pub struct PreviewStats {
    pub nodes: usize,
    pub primitives: usize,
    pub meshes: usize,
    pub bones: usize,
    pub ik_bones: usize,
    pub morphs: usize,
    pub bytes: usize,
    pub height_units: f64,
}

#[derive(Debug, thiserror::Error)]
pub enum PreviewError {
    #[error("{0}")]
    Message(String),
    #[error("PMX 读取失败：{0}")]
    Pmx(#[from] pmxio::PmxError),
    #[error("文件读写失败：{0}")]
    Io(#[from] std::io::Error),
    #[error("GLB 写出失败：{0}")]
    VrmIo(#[from] vrmio::VrmIoError),
}

type Result<T> = std::result::Result<T, PreviewError>;

/// 可选参数；默认等价于 Python `build_glb` 的默认值。
#[derive(Clone, Debug)]
pub struct PreviewOptions {
    pub threads: usize,
    pub scale: f64,
    pub sparse_morphs: bool,
    pub tex_files: Option<HashMap<i32, PathBuf>>,
    pub opaque_tex: Option<BTreeSet<i32>>,
}

impl Default for PreviewOptions {
    fn default() -> Self {
        PreviewOptions {
            threads: 1,
            scale: MMD_TO_METER,
            sparse_morphs: true,
            tex_files: None,
            opaque_tex: None,
        }
    }
}

/// 返回每根 PMX 骨骼的安全父索引（越界、自环或循环引用时回退到 -1 根节点）。
fn safe_parents(bones: &[vrmify_formats::model::Bone]) -> Vec<i32> {
    let nb = bones.len();
    let mut parents = Vec::with_capacity(nb);
    for (i, b) in bones.iter().enumerate() {
        let p = b.parent;
        parents.push(if p >= 0 && (p as usize) < nb && p as usize != i {
            p
        } else {
            -1
        });
    }
    for i in 0..nb {
        let mut seen: HashSet<i32> = HashSet::new();
        seen.insert(i as i32);
        let mut cur = parents[i];
        while cur >= 0 {
            if seen.contains(&cur) {
                parents[i] = -1;
                break;
            }
            seen.insert(cur);
            cur = parents[cur as usize];
        }
    }
    parents
}

fn expand_vertex_morph(
    idx: usize,
    morphs: &[Morph],
    cache: &mut HashMap<usize, BTreeMap<usize, [f64; 3]>>,
    stack: &mut HashSet<usize>,
) -> BTreeMap<usize, [f64; 3]> {
    if let Some(d) = cache.get(&idx) {
        return d.clone();
    }
    if idx >= morphs.len() || stack.contains(&idx) {
        return BTreeMap::new();
    }
    let mo = &morphs[idx];
    let mut d: BTreeMap<usize, [f64; 3]> = BTreeMap::new();
    match mo.kind {
        1 => {
            for off in &mo.offsets {
                if let MorphOffset::Vertex { index, value } = off {
                    let (dx, dy, dz) = (value[0] as f64, value[1] as f64, value[2] as f64);
                    if dx != 0.0 || dy != 0.0 || dz != 0.0 {
                        let e = d.entry(*index as usize).or_insert([0.0; 3]);
                        e[0] += dx;
                        e[1] += dy;
                        e[2] += dz;
                    }
                }
            }
        }
        0 => {
            stack.insert(idx);
            for off in &mo.offsets {
                if let MorphOffset::Group { index, value: rate } = off {
                    let rate = *rate as f64;
                    if rate == 0.0 || *index < 0 {
                        continue;
                    }
                    let sd = expand_vertex_morph(*index as usize, morphs, cache, stack);
                    for (vi, v) in sd {
                        let e = d.entry(vi).or_insert([0.0; 3]);
                        e[0] += v[0] * rate;
                        e[1] += v[1] * rate;
                        e[2] += v[2] * rate;
                    }
                }
            }
            stack.remove(&idx);
        }
        _ => {}
    }
    cache.insert(idx, d.clone());
    d
}

/// 提取所有含顶点偏移的 PMX 表情（顶点表情 kind=1 与组合表情 kind=0 递归展开）。
pub fn collect_vertex_morphs(morphs: &[Morph]) -> Vec<(String, BTreeMap<usize, [f64; 3]>)> {
    let mut cache: HashMap<usize, BTreeMap<usize, [f64; 3]>> = HashMap::new();
    let mut out = Vec::new();
    for (i, mo) in morphs.iter().enumerate() {
        if mo.kind != 0 && mo.kind != 1 {
            continue;
        }
        let mut stack = HashSet::new();
        let d = expand_vertex_morph(i, morphs, &mut cache, &mut stack);
        if !d.is_empty() {
            let name = if mo.name.is_empty() {
                format!("morph_{i}")
            } else {
                mo.name.clone()
            };
            out.push((name, d));
        }
    }
    out
}

/// 计算参与渲染顶点的 PMX 原始高度（MMD 单位）。
fn height_mmd_units(verts: &[vrmify_formats::model::Vertex], faces: &[u32]) -> f64 {
    let nvert = verts.len();
    if nvert == 0 {
        return 0.0;
    }
    let used: HashSet<usize> = faces
        .iter()
        .filter(|&&i| (i as usize) < nvert)
        .map(|&i| i as usize)
        .collect();
    let mut ymin = f64::INFINITY;
    let mut ymax = f64::NEG_INFINITY;
    let iter_used = !used.is_empty() && used.len() < nvert;
    for (i, v) in verts.iter().enumerate() {
        if iter_used && !used.contains(&i) {
            continue;
        }
        let y = v.pos[1] as f64;
        ymin = ymin.min(y);
        ymax = ymax.max(y);
    }
    if ymin.is_finite() && ymax.is_finite() {
        ymax - ymin
    } else {
        0.0
    }
}

/// 生成原始 PMX 的忠实预览 GLB。`model` 已有时可以直接传入以省一次读取。
pub fn build_glb(
    pmx_path: Option<&Path>,
    glb_path: &Path,
    model: Option<&Model>,
    base_dir: Option<&Path>,
    log: &mut Logger,
    opts: &PreviewOptions,
) -> Result<PreviewStats> {
    // 设 VRMIFY_PROFILE=1 时在 stderr 打出各阶段毫秒耗时（开发/性能分析用）。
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
    if let Some(parent) = glb_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let owned: Model;
    let model: &Model = match model {
        Some(m) => m,
        None => {
            let p = pmx_path.ok_or_else(|| PreviewError::Message("缺少 PMX 路径".into()))?;
            owned = pmxio::read_pmx(p)?;
            &owned
        }
    };
    mark!("read_pmx");
    let base_dir_buf: PathBuf = match base_dir {
        Some(p) => p.to_path_buf(),
        None => pmx_path
            .and_then(|p| std::path::absolute(p).ok())
            .and_then(|p| p.parent().map(Path::to_path_buf))
            .unwrap_or_else(|| PathBuf::from(".")),
    };

    let verts = &model.vertices;
    let faces = &model.faces;
    let bones = &model.bones;
    let nvert = verts.len();
    let nb = bones.len();
    let height_units = height_mmd_units(verts, faces);

    let scale = opts.scale;
    let (sx, sy, sz) = (scale, scale, -scale);
    let xf = move |p: [f64; 3]| -> [f64; 3] { [p[0] * sx, p[1] * sy, p[2] * sz] };
    let xf_dir = move |p: [f64; 3]| -> [f64; 3] { [p[0], p[1], -p[2]] };

    let vpos: Vec<[f64; 3]> = verts
        .iter()
        .map(|v| [v.pos[0] as f64, v.pos[1] as f64, v.pos[2] as f64])
        .collect();
    let vnrm: Vec<[f64; 3]> = verts
        .iter()
        .map(|v| [v.normal[0] as f64, v.normal[1] as f64, v.normal[2] as f64])
        .collect();

    // 原始骨骼权重（不做付与合并/别名替换）；无骨静态道具走无 skin 导出
    let vweights: Vec<Vec<(usize, f64)>> = if nb > 0 {
        mesh::vertex_weights(verts, nb, &BTreeMap::new(), None)
    } else {
        vec![vec![(0usize, 1.0)]; nvert]
    };
    let joint_slot: HashMap<usize, usize> = if nb > 0 {
        (0..nb).map(|i| (i, i)).collect()
    } else {
        [(0usize, 0usize)].into_iter().collect()
    };
    mark!("setup_weights");

    let mut gb = GlbBuilder::new();
    gb.samplers.push(vrmio::default_sampler());
    let mut mats = MaterialBuilder::new(
        model,
        &base_dir_buf,
        &mut gb,
        true,
        &[],
        MaterialBuilderOptions {
            outline: true,
            force_double_sided: false,
            scale: Some(scale),
            ignore_global_alpha_morph: Some(true),
            prune_dead_alpha0: Some(false),
            rules: None,
            known_alpha: HashMap::new(),
            tex_files: opts.tex_files.clone().unwrap_or_default(),
            opaque_tex: opts.opaque_tex.clone().unwrap_or_default(),
            tex_opt: None,
        },
    );
    mark!("material_builder_new");
    mats.prefetch(opts.threads);
    mark!("tex_prefetch");
    let (mut prims, _mat_gidx) = mesh::build_primitives(
        model,
        xf,
        xf_dir,
        &vpos,
        &vnrm,
        &vweights,
        true,
        |mi, mat| mats.make(mi, mat),
        None,
        Some(&joint_slot),
    );
    mark!("build_primitives");
    if prims.is_empty() {
        return Err(PreviewError::Message("此 PMX 没有可用的面数据".to_string()));
    }
    mats.log_summary(log);
    mesh::write_accessors(mats.gb, &mut prims, true);
    mark!("write_accessors");

    // 顶点表情（直通为 glTF morph targets）
    let vmorphs = collect_vertex_morphs(&model.morphs);
    let mut target_names: Vec<String> = Vec::new();
    if !vmorphs.is_empty() && nvert > 0 {
        let mut v_prim: Vec<i32> = vec![-1; nvert];
        let mut v_loc: Vec<usize> = vec![0; nvert];
        let mut v_extra: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
        for (pi, pr) in prims.iter().enumerate() {
            for (&vi, &j) in &pr.local {
                if v_prim[vi] == -1 {
                    v_prim[vi] = pi as i32;
                    v_loc[vi] = j;
                } else {
                    v_extra.entry(vi).or_default().push((pi, j));
                }
            }
        }
        let has_extra = !v_extra.is_empty();
        let mut used_names: HashSet<String> = HashSet::new();
        for (mname, deltas) in &vmorphs {
            let mut hits: BTreeMap<usize, Vec<(usize, [f64; 3])>> = BTreeMap::new();
            for (vi, d) in deltas {
                if *vi >= nvert {
                    continue;
                }
                let pi = v_prim[*vi];
                if pi == -1 {
                    continue;
                }
                let td = [d[0] * sx, d[1] * sy, d[2] * sz];
                hits.entry(pi as usize).or_default().push((v_loc[*vi], td));
                if has_extra {
                    if let Some(extras) = v_extra.get(vi) {
                        for &(pi2, j2) in extras {
                            hits.entry(pi2).or_default().push((j2, td));
                        }
                    }
                }
            }
            if hits.is_empty() {
                continue;
            }
            let slot = target_names.len();
            for (pi, mut items) in hits {
                let acc = if opts.sparse_morphs {
                    items.sort_by(|a, b| a.0.cmp(&b.0));
                    let idxs: Vec<u32> = items.iter().map(|(j, _)| *j as u32).collect();
                    let mut vals: Vec<f64> = Vec::with_capacity(items.len() * 3);
                    for (_, td) in &items {
                        vals.extend_from_slice(td);
                    }
                    mats.gb
                        .add_sparse_accessor(prims[pi].vcount, &idxs, &vals, "VEC3")
                } else {
                    let mut arr = vec![0.0f64; prims[pi].vcount * 3];
                    for (j, td) in &items {
                        arr[j * 3..j * 3 + 3].copy_from_slice(td);
                    }
                    mats.gb
                        .add_accessor(&arr, vrmio::FLOAT, "VEC3", Some(34962u32), true, None)
                };
                prims[pi].tmap.insert(slot, acc);
            }
            let nm = expressions::uniq_name(mname, &used_names);
            used_names.insert(nm.clone());
            target_names.push(nm);
        }
    }
    mark!("vertex_morphs");

    let groups = mesh::group_meshes(&prims, target_names.len());
    let mesh_name = if model.name.is_empty() {
        "pmx".to_string()
    } else {
        model.name.clone()
    };
    let (gltf_meshes, _where) = mesh::build_meshes(
        mats.gb,
        &mut prims,
        &groups,
        &target_names,
        &mesh_name,
        opts.sparse_morphs,
        false,
    );
    mark!("build_meshes");
    let mut gltf_meshes = gltf_meshes;
    if nb == 0 {
        // 无骨静态道具：去掉 JOINTS_0 / WEIGHTS_0 两个属性
        for m in &mut gltf_meshes {
            if let Some(prims_arr) = m.get_mut("primitives").and_then(Value::as_array_mut) {
                for p in prims_arr {
                    if let Some(attrs) = p.get_mut("attributes").and_then(Value::as_object_mut) {
                        attrs.remove("JOINTS_0");
                        attrs.remove("WEIGHTS_0");
                    }
                }
            }
        }
    }

    // 原始骨骼节点树
    let parents = safe_parents(bones);
    let bpos: Vec<[f64; 3]> = bones
        .iter()
        .map(|b| xf([b.pos[0] as f64, b.pos[1] as f64, b.pos[2] as f64]))
        .collect();
    let mut children_of: Vec<Vec<usize>> = vec![Vec::new(); nb];
    let mut top_bones: Vec<usize> = Vec::new();
    for (i, &p) in parents.iter().enumerate() {
        if p >= 0 {
            children_of[p as usize].push(i);
        } else {
            top_bones.push(i);
        }
    }
    let mut nodes: Vec<Value> = Vec::with_capacity(nb + gltf_meshes.len() + 1);
    let mut ik_nodes: Vec<usize> = Vec::new();
    let mut head_node: Option<usize> = None;
    for (i, b) in bones.iter().enumerate() {
        let nm = if b.name.is_empty() {
            format!("bone{i}")
        } else {
            b.name.clone()
        };
        if b.flag & 0x0020 != 0 {
            ik_nodes.push(i);
        }
        if head_node.is_none() {
            let nlow = nm.trim().to_lowercase();
            let elow = b.name_en.trim().to_lowercase();
            if HEAD_NAMES.contains(&nlow.as_str()) || HEAD_NAMES.contains(&elow.as_str()) {
                head_node = Some(i);
            }
        }
        let p = parents[i];
        let tr = if p >= 0 {
            let q = bpos[p as usize];
            [bpos[i][0] - q[0], bpos[i][1] - q[1], bpos[i][2] - q[2]]
        } else {
            bpos[i]
        };
        let mut node = Map::new();
        node.insert("name".into(), Value::String(nm));
        if tr.iter().any(|x| x.abs() > 1e-7) {
            node.insert("translation".into(), json!(tr));
        }
        if !children_of[i].is_empty() {
            node.insert("children".into(), json!(children_of[i]));
        }
        nodes.push(Value::Object(node));
    }
    let mut taken: HashSet<String> = nodes
        .iter()
        .filter_map(|n| n.get("name").and_then(Value::as_str).map(str::to_string))
        .collect();
    let mut mesh_nodes: Vec<usize> = Vec::new();
    for (k, m) in gltf_meshes.iter().enumerate() {
        let base_name = if gltf_meshes.len() == 1 {
            "mesh"
        } else {
            m.get("name").and_then(Value::as_str).unwrap_or("mesh")
        };
        let nm = expressions::uniq_name(base_name, &taken);
        taken.insert(nm.clone());
        let idx = nodes.len();
        mesh_nodes.push(idx);
        let mut nd = Map::new();
        nd.insert("name".into(), Value::String(nm));
        nd.insert("mesh".into(), json!(k));
        if nb > 0 {
            nd.insert("skin".into(), json!(0));
        }
        nodes.push(Value::Object(nd));
    }
    let root_index = nodes.len();
    let mut root_children = top_bones.clone();
    root_children.extend(mesh_nodes.iter().copied());
    nodes.push(json!({"name": "root", "children": root_children}));
    mark!("nodes");

    let pmx_meta = json!({
        "name": if model.name.is_empty() {
            pmx_path
                .and_then(|p| p.file_stem())
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "PMX".to_string())
        } else { model.name.clone() },
        "scale": scale,
        "heightUnits": materials::round_digits(height_units, 3),
        "ikBones": ik_nodes,
        "headNode": head_node,
        "rigidBodies": model.rigid_bodies.len(),
        "joints": model.joints.len(),
        "totalMorphs": model.morphs.len(),
    });

    let materials_json = mats.materials.clone();
    // 逆绑定矩阵：与 Python 相同，写进 gb
    let ibm = if nb > 0 {
        let mut inv: Vec<f64> = Vec::with_capacity(nb * 16);
        for p in &bpos {
            inv.extend_from_slice(&[
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -p[0], -p[1], -p[2],
                1.0,
            ]);
        }
        Some(
            mats.gb
                .add_accessor(&inv, vrmio::FLOAT, "MAT4", Option::<u32>::None, false, None),
        )
    } else {
        None
    };
    let has_images = !mats.gb.images.is_empty();
    drop(mats);
    mark!("ibm+clone_materials");

    let mut gltf = Map::new();
    gltf.insert(
        "asset".into(),
        json!({"version": "2.0", "generator": "VRMify-PMX", "extras": {"pmx": pmx_meta}}),
    );
    gltf.insert("scene".into(), json!(0));
    gltf.insert("scenes".into(), json!([{"nodes": [root_index]}]));
    gltf.insert("nodes".into(), Value::Array(nodes));
    gltf.insert("meshes".into(), Value::Array(gltf_meshes));
    gltf.insert("materials".into(), Value::Array(materials_json));
    gltf.insert(
        "accessors".into(),
        Value::Array(std::mem::take(&mut gb.accessors)),
    );
    gltf.insert(
        "bufferViews".into(),
        Value::Array(std::mem::take(&mut gb.buffer_views)),
    );
    gltf.insert("buffers".into(), json!([{"byteLength": gb.bin_length()}]));
    gltf.insert("extensionsUsed".into(), json!(["VRMC_materials_mtoon"]));
    if let Some(ibm) = ibm {
        gltf.insert(
            "skins".into(),
            json!([{"joints": (0..nb).collect::<Vec<_>>(), "inverseBindMatrices": ibm, "skeleton": root_index}]),
        );
    }
    if has_images {
        gltf.insert(
            "images".into(),
            Value::Array(std::mem::take(&mut gb.images)),
        );
        gltf.insert(
            "textures".into(),
            Value::Array(std::mem::take(&mut gb.textures)),
        );
        gltf.insert(
            "samplers".into(),
            Value::Array(std::mem::take(&mut gb.samplers)),
        );
    }
    let gltf = Value::Object(gltf);
    let size = vrmio::write_glb(&gltf, &gb, glb_path)?;
    mark!("write_glb");
    let node_count = gltf["nodes"].as_array().map(|a| a.len()).unwrap_or(0);
    log.log(
        format!(
            "PMX 预览：{:.2} MB · 顶点 {} · 三角面 {} · 骨骼 {}（IK {}）· 材质 {} · 表情 {}",
            size as f64 / 1048576.0,
            prims.iter().map(|p| p.vcount).sum::<usize>(),
            faces.len() / 3,
            nb,
            ik_nodes.len(),
            model.materials.len(),
            target_names.len()
        ),
        Some("ok"),
    );
    mark!("finalize");
    let _ = mark_t;
    Ok(PreviewStats {
        nodes: node_count,
        primitives: prims.len(),
        meshes: gltf["meshes"].as_array().map(|a| a.len()).unwrap_or(0),
        bones: nb,
        ik_bones: ik_nodes.len(),
        morphs: target_names.len(),
        bytes: size,
        height_units,
    })
}
