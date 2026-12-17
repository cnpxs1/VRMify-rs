//! vrmio 的往返、稀疏 accessor 与 Python oracle 对照测试。
//!
//! 测试里的路径从仓库根目录动态定位；缺少 `.docs` 参照模型或 `py -3` 时相应测试直接跳过。

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};
use vrmify_formats::vrmio::*;

/// 返回仓库根目录（由当前 crate 的清单目录向上两级）。
fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

/// 生成本次测试专用的临时目录。
fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir =
        std::env::temp_dir().join(format!("vrmify_vrmio_{tag}_{}_{nanos}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    dir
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

/// 判断 `py -3` 是否可运行（不可用则跳过依赖 Python oracle 的测试）。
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

/// 从字节切片读一个小端 u32（测试内断言文件头用）。
fn le_u32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

#[test]
fn glb_roundtrip_normal_and_sparse_accessors() {
    let mut gb = GlbBuilder::new();
    let pos: [f32; 9] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    let a_pos = gb.add_accessor_simple(&pos, FLOAT, "VEC3", 34962u32);
    let joints: [u16; 8] = [0, 0, 1, 0, 2, 0, 0, 0];
    let a_joints = gb.add_accessor_simple(&joints, UNSIGNED_SHORT, "VEC4", 34962u32);
    let indices: [u32; 3] = [0, 1, 2];
    let a_idx = gb.add_accessor_no_minmax(&indices, UNSIGNED_INT, "SCALAR", 34963u32);
    let a_sparse = gb.add_sparse_accessor(
        3usize,
        &[0u32, 2u32][..],
        &[0.5f64, 0.0, 0.0, 0.0, 1.0, -2.0][..],
        "VEC3",
    );
    let a_zero = gb.add_zero_sparse_accessor(2, "VEC3");
    let img = gb.add_image(b"not-a-real-png".as_slice(), "image/png");
    let tex = gb.add_texture(img);
    assert_eq!(img, 0);
    assert_eq!(tex, 0);

    // 普通 accessor：计数、极值、target、JSON 数字类型（u16 极值是整数，浮点极值是浮点数）。
    assert_eq!(gb.accessors[a_pos]["count"], json!(3));
    assert_eq!(gb.accessors[a_pos]["bufferView"], json!(0));
    assert_eq!(gb.accessors[a_pos]["min"], json!([0.0, 0.0, 0.0]));
    assert_eq!(gb.accessors[a_pos]["max"], json!([1.0, 1.0, 0.0]));
    assert_eq!(gb.buffer_views[0]["target"], json!(34962));
    assert_eq!(gb.accessors[a_joints]["min"], json!([0, 0, 0, 0]));
    assert_eq!(gb.accessors[a_joints]["max"], json!([2, 0, 1, 0]));
    assert!(gb.accessors[a_idx].get("min").is_none());
    assert!(gb.accessors[a_idx].get("max").is_none());
    assert_eq!(gb.buffer_views[a_idx as usize]["target"], json!(34963));

    // 稀疏 accessor：极值按「含隐式 0」的全集计算，全零项仍写 1 个元素。
    assert_eq!(gb.accessors[a_sparse]["count"], json!(3));
    assert_eq!(gb.accessors[a_sparse]["min"], json!([0.0, 0.0, -2.0]));
    assert_eq!(gb.accessors[a_sparse]["max"], json!([0.5, 1.0, 0.0]));
    assert_eq!(gb.accessors[a_sparse]["sparse"]["count"], json!(2));
    assert_eq!(
        gb.accessors[a_sparse]["sparse"]["indices"]["componentType"],
        json!(UNSIGNED_INT)
    );
    assert_eq!(
        gb.accessors[a_sparse]["sparse"]["values"]["bufferView"],
        json!(4)
    );
    assert_eq!(gb.accessors[a_zero]["sparse"]["count"], json!(1));
    assert_eq!(gb.accessors[a_zero]["min"], json!([0.0, 0.0, 0.0]));
    assert_eq!(gb.accessors[a_zero]["max"], json!([0.0, 0.0, 0.0]));
    // 文本键顺序应与 Python dict 的插入顺序一致（serde_json 的 preserve_order）。
    assert_eq!(
        serde_json::to_string(&gb.accessors[a_sparse]).unwrap(),
        r#"{"componentType":5126,"count":3,"type":"VEC3","min":[0.0,0.0,-2.0],"max":[0.5,1.0,0.0],"sparse":{"count":2,"indices":{"bufferView":3,"componentType":5125},"values":{"bufferView":4}}}"#
    );
    assert_eq!(gb.images[0]["mimeType"], json!("image/png"));
    assert_eq!(
        serde_json::to_string(&gb.textures[0]).unwrap(),
        r#"{"sampler":0,"source":0}"#
    );
    assert_eq!(
        serde_json::to_string(&gb.buffer_views[0]).unwrap(),
        r#"{"buffer":0,"byteOffset":0,"byteLength":36,"target":34962}"#
    );

    let gltf = json!({
        "asset": {"version": "2.0", "generator": "VRMify测试"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [
            {"name": "根", "translation": [1.0, 2.0, 3.0], "children": [1]},
            {"name": "子", "matrix": [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0, 4.0, 5.0, 6.0, 1.0
            ]}
        ],
        "accessors": gb.accessors.clone(),
        "bufferViews": gb.buffer_views.clone(),
        "buffers": [{"byteLength": gb.bin_length()}],
        "images": gb.images.clone(),
        "textures": gb.textures.clone(),
        "samplers": [default_sampler()],
    });

    let dir = temp_dir("roundtrip");
    let path = dir.join("test.glb");
    let total = write_glb(&gltf, &gb, &path).unwrap();
    let bytes = fs::read(&path).unwrap();
    assert_eq!(total, bytes.len());
    assert_eq!(le_u32(&bytes[0..4]), GLB_MAGIC);
    assert_eq!(le_u32(&bytes[4..8]), 2);
    assert_eq!(le_u32(&bytes[8..12]) as usize, total);
    let jlen = le_u32(&bytes[12..16]) as usize;
    assert_eq!(le_u32(&bytes[16..20]), CHUNK_JSON);
    assert_eq!(jlen % 4, 0);
    let json_text = std::str::from_utf8(&bytes[20..20 + jlen]).unwrap();
    // 紧凑输出、不转义非 ASCII、末尾补空格到 4 字节。
    assert_eq!(json_text.trim_end(), serde_json::to_string(&gltf).unwrap());
    assert!(json_text.contains("根"));
    assert!(json_text.contains("VRMify测试"));
    assert!(!json_text.contains("\\u6839"));
    assert!(!json_text.contains(": "));
    let bin_off = 20 + jlen;
    let bin_chunk_len = le_u32(&bytes[bin_off..bin_off + 4]) as usize;
    assert_eq!(le_u32(&bytes[bin_off + 4..bin_off + 8]), CHUNK_BIN);
    let raw_bin = gb.bin();
    assert_eq!(raw_bin.len(), gb.bin_length());
    let mut expected_bin = raw_bin.clone();
    expected_bin.resize(expected_bin.len().div_ceil(4) * 4, 0);
    assert_eq!(bin_chunk_len, expected_bin.len());
    assert_eq!(&bytes[bin_off + 8..], &expected_bin[..]);

    // write_glb 后 read_glb_json / read_glb 都应得到同一份 JSON。
    assert_eq!(read_glb_json(&path).unwrap(), gltf);
    let (json2, bin2) = read_glb(&path).unwrap();
    assert_eq!(json2, gltf);
    assert_eq!(bin2, expected_bin);

    // 普通 accessor 的读出值（f64 无损回转，带类型的便捷函数同理）。
    let expected_pos: Vec<f64> = pos.iter().map(|&v| v as f64).collect();
    assert_eq!(read_accessor(&json2, &bin2, a_pos).unwrap(), expected_pos);
    assert_eq!(
        read_accessor_f32(&json2, &bin2, a_pos).unwrap(),
        pos.to_vec()
    );
    let expected_joints: Vec<f64> = joints.iter().map(|&v| v as f64).collect();
    assert_eq!(
        read_accessor(&json2, &bin2, a_joints).unwrap(),
        expected_joints
    );
    assert_eq!(
        read_accessor_u16(&json2, &bin2, a_joints).unwrap(),
        joints.to_vec()
    );
    assert_eq!(
        read_accessor(&json2, &bin2, a_idx).unwrap(),
        vec![0.0, 1.0, 2.0]
    );
    assert_eq!(
        read_accessor_u32(&json2, &bin2, a_idx).unwrap(),
        indices.to_vec()
    );

    // 稀疏 accessor：没列出的顶点是 0。
    assert_eq!(
        read_accessor(&json2, &bin2, a_sparse).unwrap(),
        vec![0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -2.0]
    );
    assert_eq!(read_accessor(&json2, &bin2, a_zero).unwrap(), vec![0.0; 6]);

    // 节点世界矩阵：子节点在根平移 (1,2,3) 之上再平移 (4,5,6)。
    let worlds = node_world_matrices(&json2);
    assert_eq!(worlds.len(), 2);
    assert_eq!(world_translation(&worlds[0]), (1.0, 2.0, 3.0));
    assert_eq!(world_translation(&worlds[1]), (5.0, 7.0, 9.0));
    assert_eq!(&worlds[1][12..16], &[5.0, 7.0, 9.0, 1.0]);

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn glb_without_bin_chunk_roundtrips() {
    let gltf = json!({"asset": {"version": "2.0"}, "nodes": []});
    let dir = temp_dir("empty");
    let path = dir.join("empty.glb");
    let empty: &[u8] = &[];
    let total = write_glb(&gltf, empty, &path).unwrap();
    let bytes = fs::read(&path).unwrap();
    assert_eq!(bytes.len(), total);
    let jlen = le_u32(&bytes[12..16]) as usize;
    // BIN 为空时只写一个 JSON chunk：12 字节头 + 8 字节 chunk 头 + JSON。
    assert_eq!(total, 20 + jlen);
    let (json2, bin2) = read_glb(&path).unwrap();
    assert_eq!(json2, gltf);
    assert!(bin2.is_empty());
    assert_eq!(read_glb_json(&path).unwrap(), gltf);
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn invalid_glb_reports_format_errors() {
    let dir = temp_dir("bad");
    let bad = dir.join("bad.glb");
    fs::write(&bad, b"not glb").unwrap();
    let err = read_glb(&bad).unwrap_err();
    assert!(format!("{err}").contains("不是 GLB/VRM 文件"));
    let err = read_glb_json(&bad).unwrap_err();
    assert!(format!("{err}").contains("不是 GLB/VRM 文件"));

    // 只有 BIN chunk、没有 JSON chunk 的 GLB。
    let no_json = dir.join("no_json.glb");
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&GLB_MAGIC.to_le_bytes());
    bytes.extend_from_slice(&2u32.to_le_bytes());
    bytes.extend_from_slice(&24u32.to_le_bytes());
    bytes.extend_from_slice(&4u32.to_le_bytes());
    bytes.extend_from_slice(&CHUNK_BIN.to_le_bytes());
    bytes.extend_from_slice(&[0u8; 4]);
    fs::write(&no_json, &bytes).unwrap();
    let err = read_glb_json(&no_json).unwrap_err();
    assert!(format!("{err}").contains("GLB 里没有 JSON chunk"));
    let err = read_glb(&no_json).unwrap_err();
    assert!(format!("{err}").contains("GLB 里没有 JSON chunk"));
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn builder_accessors_match_python_oracle() {
    if !python_available() {
        eprintln!("跳过：py -3 不可用");
        return;
    }
    let root = repo_root();
    let dir = temp_dir("oracle");
    let py_glb = dir.join("py.glb");
    let rust_glb = dir.join("rust.glb");
    let sidecar = dir.join("expect.json");

    let script = r#"
import json, sys
from formats import vrmio

out_glb, out_json = sys.argv[1], sys.argv[2]
gb = vrmio.GLBBuilder()
gb.samplers.append(vrmio.default_sampler())
vals = [0.1, -0.2, 0.3, 1.0, 2.0, -3.5, 0.0, 0.0, 0.0]
lo = [min(vals[0::3]), min(vals[1::3]), min(vals[2::3])]
hi = [max(vals[0::3]), max(vals[1::3]), max(vals[2::3])]
g = {}
g["pos"] = gb.add_accessor(vals, vrmio.FLOAT, "VEC3", 34962, bounds=(lo, hi))
g["joints"] = gb.add_accessor([0, 65535, 1, 2], vrmio.UNSIGNED_SHORT, "VEC4", 34962)
g["indices"] = gb.add_accessor([0, 1, 2, 2, 3, 0], vrmio.UNSIGNED_INT, "SCALAR", 34963, minmax=False)
g["ibm"] = gb.add_accessor([1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0], vrmio.FLOAT, "MAT4", minmax=False)
g["sparse"] = gb.add_sparse_accessor(5, [1, 3], [0.5, -1.0, 2.0, -0.25, 4.0, 0.0], "VEC3")
g["zero"] = gb.add_sparse_accessor(2, [], [], "VEC3")
img = gb.add_image(b"not-a-real-png", "image/png")
gb.add_texture(img)
gltf = {
    "asset": {"version": "2.0", "generator": "VRMify"},
    "accessors": gb.accessors,
    "bufferViews": gb.bufferViews,
    "buffers": [{"byteLength": gb.bin_length}],
    "images": gb.images,
    "textures": gb.textures,
    "samplers": gb.samplers,
}
vrmio.write_glb(gltf, gb._chunks, out_glb)
nodes = [
    {"name": "child", "translation": [0.5, -1.5, 2.0],
     "rotation": [0.0, 0.3826834323650898, 0.0, 0.9238795325112867],
     "scale": [1.0, 2.0, 0.5]},
    {"name": "root", "translation": [3.0, 4.0, -5.0],
     "rotation": [0.0, 0.0, 0.13052619222005157, 0.9914448613738104],
     "scale": [2.0, 2.0, 2.0], "children": [0, 2]},
    {"name": "matrix", "children": [3],
     "matrix": [0.5, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 1.0, 2.0, 3.0, 1.0]},
    {"name": "leaf", "translation": [0.25, 0.5, -0.75],
     "rotation": [0.0, 0.7071067811865475, 0.0, 0.7071067811865476],
     "scale": [1.0, 1.0, 1.0]},
]
with open(out_json, "w", encoding="utf-8") as f:
    json.dump({
        "gltf": gltf,
        "indices": g,
        "values": [vrmio.read_accessor(gltf, gb.bin, i) for i in range(len(gb.accessors))],
        "sampler": vrmio.default_sampler(),
        "nodes": nodes,
        "worlds": vrmio.node_world_matrices({"nodes": nodes}),
    }, f, ensure_ascii=False)
"#;
    let output = Command::new("py")
        .args(["-3", "-c", script])
        .arg(&py_glb)
        .arg(&sidecar)
        .env(
            "PYTHONPATH",
            oracle_pythonpath(&oracle_root().expect("缺少 Python oracle 工作区")),
        )
        .current_dir(&root)
        .output()
        .expect("启动 Python oracle 失败");
    assert!(
        output.status.success(),
        "Python oracle 执行失败：\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    // 用 Rust 构造与 Python 脚本完全相同的数据。
    let mut gb = GlbBuilder::new();
    gb.samplers.push(default_sampler());
    let vals: [f64; 9] = [0.1, -0.2, 0.3, 1.0, 2.0, -3.5, 0.0, 0.0, 0.0];
    let lo = [
        vals[0].min(vals[3]).min(vals[6]),
        vals[1].min(vals[4]).min(vals[7]),
        vals[2].min(vals[5]).min(vals[8]),
    ];
    let hi = [
        vals[0].max(vals[3]).max(vals[6]),
        vals[1].max(vals[4]).max(vals[7]),
        vals[2].max(vals[5]).max(vals[8]),
    ];
    let a_pos = gb.add_accessor(
        &vals,
        FLOAT,
        "VEC3",
        34962u32,
        true,
        Some((&lo[..], &hi[..])),
    );
    let a_joints = gb.add_accessor(
        &[0u32, 65535, 1, 2],
        UNSIGNED_SHORT,
        "VEC4",
        34962u32,
        true,
        None,
    );
    let a_indices = gb.add_accessor(
        &[0u32, 1, 2, 2, 3, 0],
        UNSIGNED_INT,
        "SCALAR",
        34963u32,
        false,
        None,
    );
    let ibm: [f64; 16] = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let a_ibm = gb.add_accessor(&ibm, FLOAT, "MAT4", None::<u32>, false, None);
    let a_sparse = gb.add_sparse_accessor(
        5usize,
        &[1u32, 3u32][..],
        &[0.5f64, -1.0, 2.0, -0.25, 4.0, 0.0][..],
        "VEC3",
    );
    let a_zero = gb.add_zero_sparse_accessor(2, "VEC3");
    let img = gb.add_image(b"not-a-real-png".as_slice(), "image/png");
    let a_tex = gb.add_texture(img);
    let gltf = json!({
        "asset": {"version": "2.0", "generator": "VRMify"},
        "accessors": gb.accessors.clone(),
        "bufferViews": gb.buffer_views.clone(),
        "buffers": [{"byteLength": gb.bin_length()}],
        "images": gb.images.clone(),
        "textures": gb.textures.clone(),
        "samplers": gb.samplers.clone(),
    });
    let total = write_glb(&gltf, &gb, &rust_glb).unwrap();
    assert_eq!(total, fs::metadata(&rust_glb).unwrap().len() as usize);

    let expect: Value = serde_json::from_slice(&fs::read(&sidecar).unwrap()).unwrap();
    assert_eq!(
        gltf, expect["gltf"],
        "Rust 构造的 glTF JSON 与 Python 不一致"
    );
    assert_eq!(default_sampler(), expect["sampler"]);
    let gi = &expect["indices"];
    assert_eq!(gi["pos"], json!(a_pos));
    assert_eq!(gi["joints"], json!(a_joints));
    assert_eq!(gi["indices"], json!(a_indices));
    assert_eq!(gi["ibm"], json!(a_ibm));
    assert_eq!(gi["sparse"], json!(a_sparse));
    assert_eq!(gi["zero"], json!(a_zero));
    // 所有数值、字段顺序、JSON/BIN 填充都与 Python 写出的 GLB 完全一致。
    let rust_bytes = fs::read(&rust_glb).unwrap();
    let py_bytes = fs::read(&py_glb).unwrap();
    assert_eq!(
        rust_bytes, py_bytes,
        "Rust write_glb 写出的完整 GLB 字节应与 Python 一致"
    );

    // Rust 读取 Python 写出的 GLB，每个 accessor 的密集值与 Python 自身读回的一致。
    let (py_gltf, py_bin) = read_glb(&py_glb).unwrap();
    assert_eq!(py_gltf, gltf);
    let values = expect["values"].as_array().unwrap();
    assert_eq!(values.len(), gb.accessors.len());
    for (i, expected) in values.iter().enumerate() {
        let exp: Vec<f64> = expected
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        let got = read_accessor(&py_gltf, &py_bin, i).unwrap();
        assert_eq!(got, exp, "accessor {i} 的读取结果与 Python 不一致");
    }
    assert!(a_tex < gb.textures.len());

    // 世界矩阵（含 TRS 四元数与 matrix 节点、乱序的父子层级）与 Python 逐项一致。
    let nodes: Value = expect["nodes"].clone();
    let worlds = node_world_matrices(&json!({"nodes": nodes}));
    let expected_worlds = expect["worlds"].as_array().unwrap();
    assert_eq!(worlds.len(), expected_worlds.len());
    for (i, expected) in expected_worlds.iter().enumerate() {
        let exp: Vec<f64> = expected
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap())
            .collect();
        assert_eq!(
            worlds[i].to_vec(),
            exp,
            "node {i} 的世界矩阵与 Python 不一致"
        );
    }

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn baseline_glb_json_matches_python_oracle() {
    let root = repo_root();
    let baseline = root.join(".docs").join("baseline").join("少女.vrm");
    if !baseline.is_file() {
        eprintln!("跳过：缺少 .docs/baseline/少女.vrm");
        return;
    }
    if !python_available() {
        eprintln!("跳过：py -3 不可用");
        return;
    }

    // read_glb_json 应能在不加载 BIN 的情况下解析参照模型的 JSON。
    let g = read_glb_json(&baseline).expect("read_glb_json 读取参照模型失败");
    for key in [
        "accessors",
        "bufferViews",
        "nodes",
        "meshes",
        "materials",
        "images",
        "textures",
        "samplers",
    ] {
        assert!(
            g.get(key).and_then(Value::as_array).is_some(),
            "参照模型缺少数组 {key}"
        );
    }

    let dir = temp_dir("baseline");
    let rust_json = dir.join("rust.json");
    fs::write(&rust_json, serde_json::to_vec(&g).unwrap()).unwrap();
    let script = r#"
import json, sys
from formats import vrmio

g = vrmio.read_glb_json(sys.argv[1])
with open(sys.argv[2], "r", encoding="utf-8") as f:
    r = json.load(f)
if g != r:
    print("DIFFERENT")
    sys.exit(1)
print("EQUAL")
print(json.dumps({k: len(v) for k, v in g.items() if isinstance(v, list)}, ensure_ascii=False, sort_keys=True))
"#;
    let output = Command::new("py")
        .args(["-3", "-c", script])
        .arg(&baseline)
        .arg(&rust_json)
        .env(
            "PYTHONPATH",
            oracle_pythonpath(&oracle_root().expect("缺少 Python oracle 工作区")),
        )
        .current_dir(&root)
        .output()
        .expect("启动 Python oracle 失败");
    assert!(
        output.status.success(),
        "Python oracle 报告基线 JSON 不等价：\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.lines().next() == Some("EQUAL"),
        "基线 JSON 未通过 Python 等价检查：{stdout}"
    );

    let (g2, bin2) = read_glb(&baseline).expect("read_glb 读取参照模型失败");
    assert_eq!(g, g2);
    let declared = g["buffers"][0]["byteLength"].as_u64().unwrap() as usize;
    // BIN chunk 包含末尾对齐填充，长度应等于 byteLength 向上取整到 4 字节。
    assert_eq!(bin2.len(), declared.div_ceil(4) * 4);

    fs::remove_dir_all(&dir).unwrap();
}
