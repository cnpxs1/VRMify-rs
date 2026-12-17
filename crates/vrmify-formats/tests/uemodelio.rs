//! `uemodelio` 的集成测试：Rust 侧手写的最小 `.uemodel` 样本（v9 / v10 / 压缩）
//! 覆盖二进制布局，另用 Python `tests/_synth_formats.py` 生成合成人形模型做交叉验证。
//! 需要 `py -3` 的用例在缺少 Python 时跳过。

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use vrmify_formats::uemodelio::{
    self, parse_uemodel, Bone, UEModel, VERSION_LATEST, V_ATTR_RESTRUCTURE,
};

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir =
        std::env::temp_dir().join(format!("vrmify_ueio_{tag}_{}_{nanos}", std::process::id()));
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

fn run_python(script: &str, args: &[std::ffi::OsString]) -> Vec<u8> {
    let out = Command::new("py")
        .args(["-3", "-c", script])
        .args(args)
        .env(
            "PYTHONPATH",
            oracle_pythonpath(&oracle_root().expect("缺少 Python oracle 工作区")),
        )
        .current_dir(repo_root())
        .output()
        .expect("启动 Python 失败");
    assert!(
        out.status.success(),
        "Python 失败：\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

// ---------------------------------------------------------------- 手写样本 --

fn push_i32(out: &mut Vec<u8>, v: i32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn push_u32(out: &mut Vec<u8>, v: u32) {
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

/// v10 分块：Name + ByteSize + 负载。
fn chunk10(name: &str, payload: &[u8]) -> Vec<u8> {
    let mut out = fstr(name);
    push_i32(&mut out, payload.len() as i32);
    out.extend_from_slice(payload);
    out
}

/// v10 分块序列：Count + Count 个分块。
fn chunks10(items: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    push_i32(&mut out, items.len() as i32);
    for (name, payload) in items {
        out.extend_from_slice(&chunk10(name, payload));
    }
    out
}

/// v9 分块：Name + ArraySize + ByteSize + 负载。
fn chunk9(name: &str, arr: i32, payload: &[u8]) -> Vec<u8> {
    let mut out = fstr(name);
    push_i32(&mut out, arr);
    push_i32(&mut out, payload.len() as i32);
    out.extend_from_slice(payload);
    out
}

const V10_VERTS: [[f32; 3]; 4] = [
    [1.0, 2.0, 3.0],
    [4.0, 5.0, 6.0],
    [-1.0, 0.5, 2.5],
    [0.0, 0.0, 0.0],
];
const V10_NORMALS: [[f32; 3]; 4] = [
    [0.0, 0.0, 1.0],
    [0.0, 1.0, 0.0],
    [1.0, 0.0, 0.0],
    [0.0, 0.0, -1.0],
];
const V10_BINORMALS: [f32; 4] = [1.0, -1.0, 1.0, -1.0];
const V10_TANGENTS: [[f32; 3]; 4] = [
    [1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.0, 1.0, 0.0],
    [1.0, 1.0, 0.0],
];
const V10_INDICES: [u32; 6] = [0, 1, 2, 2, 3, 0];

/// 构造 v10 的主体（不含头部），供未压缩 / 各种压缩变体复用。
fn v10_body() -> Vec<u8> {
    let mut verts = Vec::new();
    push_i32(&mut verts, V10_VERTS.len() as i32);
    for v in V10_VERTS {
        push_f32s(&mut verts, &v);
    }
    let mut normals = Vec::new();
    push_i32(&mut normals, V10_NORMALS.len() as i32);
    for (i, n) in V10_NORMALS.iter().enumerate() {
        push_f32(&mut normals, V10_BINORMALS[i]);
        push_f32s(&mut normals, n);
    }
    let mut tangents = Vec::new();
    push_i32(&mut tangents, V10_TANGENTS.len() as i32);
    for t in V10_TANGENTS {
        push_f32s(&mut tangents, &t);
    }
    let mut uvs = Vec::new();
    push_i32(&mut uvs, 2);
    uvs.extend_from_slice(&fstr("UV0"));
    push_i32(&mut uvs, 4);
    for (u, v) in [(0.1f32, 0.2f32), (0.3, 0.4), (0.5, 0.6), (0.7, 0.8)] {
        push_f32s(&mut uvs, &[u, v]);
    }
    // 第二套 UV 名字为空串，读取端应回退成 UV1。
    uvs.extend_from_slice(&fstr(""));
    push_i32(&mut uvs, 4);
    for (u, v) in [(0.9f32, 0.1f32), (0.8, 0.2), (0.7, 0.3), (0.6, 0.4)] {
        push_f32s(&mut uvs, &[u, v]);
    }
    let mut indices = Vec::new();
    push_i32(&mut indices, V10_INDICES.len() as i32);
    for i in V10_INDICES {
        push_u32(&mut indices, i);
    }
    let mut colors = Vec::new();
    push_i32(&mut colors, 2);
    {
        colors.extend_from_slice(&fstr("COL0"));
        push_i32(&mut colors, 4);
        for px in [
            [255u8, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 0, 255, 255],
            [255, 255, 255, 128],
        ] {
            colors.extend_from_slice(&px);
        }
        colors.extend_from_slice(&fstr("COL1"));
        push_i32(&mut colors, 4);
        for _ in 0..4 {
            colors.extend_from_slice(&[1, 2, 3, 4]);
        }
    }
    let mut mats = Vec::new();
    push_i32(&mut mats, 1);
    mats.extend_from_slice(&fstr("MI_Test"));
    mats.extend_from_slice(&fstr("/Game/Materials/MI_Test"));
    push_i32(&mut mats, 0);
    push_i32(&mut mats, 2);
    let mut weights = Vec::new();
    push_i32(&mut weights, 5);
    for (bone, vertex, w) in [
        (0u16, 0i32, 0.6f32),
        (1, 0, 0.4),
        (0, 1, 1.0),
        (2, 2, 0.25),
        (2, 3, 0.75),
    ] {
        weights.extend_from_slice(&bone.to_le_bytes());
        push_i32(&mut weights, vertex);
        push_f32(&mut weights, w);
    }
    let mut morphs = Vec::new();
    push_i32(&mut morphs, 2);
    morphs.extend_from_slice(&fstr("eyeBlinkLeft"));
    push_i32(&mut morphs, 2);
    push_f32s(&mut morphs, &[0.0, 0.0, -1.5]);
    push_f32s(&mut morphs, &[0.0, 0.0, 0.0]);
    push_i32(&mut morphs, 0);
    push_f32s(&mut morphs, &[0.25, 0.0, 0.0]);
    push_f32s(&mut morphs, &[0.0, 0.0, 1.0]);
    push_i32(&mut morphs, 3);
    morphs.extend_from_slice(&fstr("empty"));
    push_i32(&mut morphs, 0);

    let lod_chunks = chunks10(&[
        ("VERTICES", verts),
        ("NORMALS", normals),
        ("TANGENTS", tangents),
        ("TEXCOORDS", uvs),
        ("INDICES", indices),
        ("VERTEXCOLORS", colors),
        ("MATERIALS", mats),
        ("WEIGHTS", weights),
        ("MORPHTARGETS", morphs),
        ("UNKNOWN_LOD", vec![8, 7, 6, 5, 4]),
    ]);
    let mut lods = Vec::new();
    push_i32(&mut lods, 1);
    lods.extend_from_slice(&fstr("LOD0"));
    lods.extend_from_slice(&lod_chunks);

    let mut bones = Vec::new();
    push_i32(&mut bones, 3);
    for (name, parent, pos, rot, scale) in [
        (
            "root",
            -1i32,
            [0.0f32, 0.0, 0.0],
            [0.0f32, 0.0, 0.0, 1.0],
            [1.0f32, 2.0, 3.0],
        ),
        (
            "spine",
            0,
            [0.0, 0.0, 100.0],
            [0.0, 0.0, 0.70710677, 0.70710677],
            [1.0, 1.0, 1.0],
        ),
        (
            "orphan",
            99,
            [5.0, 6.0, 7.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.5, 0.5, 0.5],
        ),
    ] {
        bones.extend_from_slice(&fstr(name));
        push_i32(&mut bones, parent);
        push_f32s(&mut bones, &pos);
        push_f32s(&mut bones, &rot);
        push_f32s(&mut bones, &scale);
    }
    let mut sockets = Vec::new();
    push_i32(&mut sockets, 1);
    sockets.extend_from_slice(&fstr("Socket_A"));
    sockets.extend_from_slice(&fstr("root"));
    push_f32s(&mut sockets, &[1.0, 2.0, 3.0]);
    push_f32s(&mut sockets, &[0.0, 0.0, 0.0, 1.0]);
    push_f32s(&mut sockets, &[1.0, 1.0, 1.0]);
    let mut vb = Vec::new();
    push_i32(&mut vb, 1);
    vb.extend_from_slice(&fstr("A"));
    vb.extend_from_slice(&fstr("B"));
    vb.extend_from_slice(&fstr("C"));
    let sk = chunks10(&[
        ("METADATA", fstr("/Game/Skel/SK_Test")),
        ("BONES", bones),
        ("SOCKETS", sockets),
        ("VIRTUALBONES", vb),
    ]);
    let mut collision = Vec::new();
    push_i32(&mut collision, 1);
    collision.extend_from_slice(&fstr("col"));
    push_i32(&mut collision, 3);
    for p in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
        push_f32s(&mut collision, &p);
    }
    push_i32(&mut collision, 3);
    for i in [0u32, 1, 2] {
        push_u32(&mut collision, i);
    }
    chunks10(&[
        ("LODS", lods),
        ("SKELETON", sk),
        ("COLLISION", collision),
        ("UNKNOWN_TOP", vec![9, 9, 9]),
    ])
}

fn v10_header(_name_bytes: &[u8], version: u8) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"UEFORMAT");
    out.extend_from_slice(&fstr("UEMODEL"));
    out.push(version);
    out.extend_from_slice(&fstr("TestModel"));
    out.extend_from_slice(&fstr("/Game/Models/Test"));
    out
}

fn v10_raw() -> Vec<u8> {
    let mut out = v10_header(b"", 10);
    out.push(0);
    out.extend_from_slice(&v10_body());
    out
}

fn v10_compressed(fmt: &str, payload: &[u8], uncompressed: i32, size_field: i32) -> Vec<u8> {
    let mut out = v10_header(b"", 10);
    out.push(1);
    out.extend_from_slice(&fstr(fmt));
    push_i32(&mut out, uncompressed);
    push_i32(&mut out, size_field);
    out.extend_from_slice(payload);
    out
}

#[test]
fn v10_full_layout_roundtrip() {
    let m = parse_uemodel(&v10_raw()).unwrap();
    assert_eq!(m.identifier, "UEMODEL");
    assert_eq!(m.version, 10);
    assert_eq!(m.name, "TestModel");
    assert_eq!(m.path, "/Game/Models/Test");
    assert!(!m.compressed);
    assert_eq!(m.lods.len(), 1);
    let lod = &m.lods[0];
    assert_eq!(lod.name, "LOD0");
    assert_eq!(lod.vertices, V10_VERTS);
    assert_eq!(lod.normals, V10_NORMALS);
    assert_eq!(lod.binormals, V10_BINORMALS);
    assert_eq!(lod.tangents, V10_TANGENTS);
    assert_eq!(lod.uvs.len(), 2);
    assert_eq!(lod.uvs[0].name, "UV0");
    assert_eq!(lod.uvs[1].name, "UV1");
    assert_eq!(lod.uvs[0].uvs[0], [0.1, 0.2]);
    assert_eq!(lod.uvs[1].uvs[3], [0.6, 0.4]);
    assert_eq!(lod.indices, V10_INDICES);
    assert_eq!(lod.colors.len(), 2);
    assert_eq!(lod.colors[0].name, "COL0");
    assert_eq!(lod.colors[0].data[0], [255, 0, 0, 255]);
    assert_eq!(lod.colors[0].data[3], [255, 255, 255, 128]);
    assert_eq!(lod.colors[1].name, "COL1");
    assert_eq!(lod.colors[1].data[0], [1, 2, 3, 4]);
    assert_eq!(lod.materials.len(), 1);
    assert_eq!(lod.materials[0].name, "MI_Test");
    assert_eq!(lod.materials[0].path, "/Game/Materials/MI_Test");
    assert_eq!(lod.materials[0].first_index, 0);
    assert_eq!(lod.materials[0].num_faces, 2);
    assert_eq!(lod.materials[0].first_face(), 0);
    assert_eq!(lod.weights.len(), 5);
    assert_eq!(lod.weights[0].bone, 0);
    assert_eq!(lod.weights[0].vertex, 0);
    assert_eq!(lod.weights[0].weight, 0.6);
    assert_eq!(lod.weights[3].bone, 2);
    assert_eq!(lod.morphs.len(), 2);
    assert_eq!(lod.morphs[0].name, "eyeBlinkLeft");
    assert_eq!(lod.morphs[0].deltas.len(), 2);
    assert_eq!(lod.morphs[0].deltas[0].pos, [0.0, 0.0, -1.5]);
    assert_eq!(lod.morphs[0].deltas[0].normal, [0.0, 0.0, 0.0]);
    assert_eq!(lod.morphs[0].deltas[0].vertex, 0);
    assert_eq!(lod.morphs[0].deltas[1].vertex, 3);
    assert_eq!(lod.morphs[1].name, "empty");
    assert!(lod.morphs[1].deltas.is_empty());
    let st = lod.stats();
    assert_eq!(st.verts, 4);
    assert_eq!(st.tris, 2);
    assert_eq!(st.mats, 1);
    assert_eq!(st.weights, 5);
    assert_eq!(st.morphs, 2);
    assert_eq!(st.uvsets, 2);

    assert_eq!(m.skeleton.path, "/Game/Skel/SK_Test");
    assert_eq!(m.skeleton.bones.len(), 3);
    assert_eq!(m.skeleton.bones[0].name, "root");
    assert_eq!(m.skeleton.bones[0].parent, -1);
    assert_eq!(m.skeleton.bones[0].scale, [1.0, 2.0, 3.0]);
    assert_eq!(m.skeleton.bones[1].name, "spine");
    assert_eq!(m.skeleton.bones[1].parent, 0);
    assert_eq!(m.skeleton.bones[1].pos, [0.0, 0.0, 100.0]);
    assert_eq!(m.skeleton.bones[2].parent, 99);
    assert_eq!(m.skeleton.sockets.len(), 1);
    assert_eq!(m.skeleton.sockets[0].name, "Socket_A");
    assert_eq!(m.skeleton.sockets[0].bone, "root");
    assert_eq!(m.skeleton.sockets[0].pos, [1.0, 2.0, 3.0]);
    assert_eq!(
        m.skeleton.virtual_bones,
        vec![("A".to_string(), "B".to_string(), "C".to_string())]
    );
    assert_eq!(m.collisions.len(), 1);
    assert_eq!(m.collisions[0].name, "col");
    assert_eq!(m.collisions[0].vertices.len(), 3);
    assert_eq!(m.collisions[0].indices, vec![0, 1, 2]);
    let mst = m.stats();
    assert_eq!(mst.version, 10);
    assert_eq!(mst.lods, 1);
    assert_eq!(mst.bones, 3);
    assert_eq!(mst.sockets, 1);
    assert_eq!(mst.collisions, 1);
    assert!(mst.skinned);
}

#[test]
fn v10_compression_gzip_zstd_and_errors() {
    let body = v10_body();
    let body_len = body.len() as i32;

    // GZIP：非零 CompressedSize。
    let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    std::io::Write::write_all(&mut enc, &body).unwrap();
    let gz = enc.finish().unwrap();
    let raw = v10_compressed("GZIP", &gz, body_len, gz.len() as i32);
    let m = parse_uemodel(&raw).unwrap();
    assert!(m.compressed);
    assert_eq!(m.lods[0].vertices, V10_VERTS);
    assert_eq!(m.skeleton.bones.len(), 3);
    // 小写 compressionFormat 也要认（Python 里先 upper()）。
    let raw_lower = v10_compressed("gzip", &gz, body_len, gz.len() as i32);
    assert_eq!(
        parse_uemodel(&raw_lower).unwrap().lods[0].indices,
        V10_INDICES
    );
    // GZIPSTREAM + CompressedSize <= 0：吃掉剩余字节。
    let raw_stream = v10_compressed("GZIPSTREAM", &gz, body_len, 0);
    assert_eq!(
        parse_uemodel(&raw_stream).unwrap().lods[0].vertices,
        V10_VERTS
    );

    // ZSTD。
    let zs = zstd::stream::encode_all(body.as_slice(), 3).unwrap();
    let raw_z = v10_compressed("ZSTD", &zs, body_len, zs.len() as i32);
    let mz = parse_uemodel(&raw_z).unwrap();
    assert!(mz.compressed);
    assert_eq!(mz.lods[0].vertices, V10_VERTS);
    assert_eq!(mz.lods[0].morphs[0].name, "eyeBlinkLeft");
    // 帧内原始大小字段未知（UncompressedSize=0）也走同一路径。
    let raw_z0 = v10_compressed("ZSTD", &zs, 0, zs.len() as i32);
    assert_eq!(parse_uemodel(&raw_z0).unwrap().lods[0].indices, V10_INDICES);

    // 不支持的压缩格式。
    let err =
        parse_uemodel(&v10_compressed("LZ4", &body, body_len, body.len() as i32)).unwrap_err();
    assert!(format!("{err}").contains("不支持的压缩格式"), "{err}");
    // 损坏的压缩数据。
    let err = parse_uemodel(&v10_compressed("GZIP", b"not-gzip", body_len, 8)).unwrap_err();
    assert!(format!("{err}").contains("GZIP 解压失败"), "{err}");
    let err = parse_uemodel(&v10_compressed("ZSTD", b"not-zstd", 0, 8)).unwrap_err();
    assert!(format!("{err}").contains("ZSTD 解压失败"), "{err}");
}

#[test]
fn v9_legacy_layout_without_scale_and_bones_fallback() {
    let mut verts = Vec::new();
    for v in [[1.0f32, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]] {
        push_f32s(&mut verts, &v);
    }
    let mut normals = Vec::new();
    for n in [[0.0f32, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]] {
        push_f32s(&mut normals, &[1.0, n[0], n[1], n[2]]);
    }
    let mut uvs = Vec::new();
    push_i32(&mut uvs, 3);
    for uv in [[0.1f32, 0.2], [0.3, 0.4], [0.5, 0.6]] {
        push_f32s(&mut uvs, &uv);
    }
    let mut indices = Vec::new();
    for i in [0u32, 1, 2] {
        push_u32(&mut indices, i);
    }
    let mut colors = Vec::new();
    colors.extend_from_slice(&fstr("COL0"));
    push_i32(&mut colors, 3);
    colors.extend_from_slice(&[10, 20, 30, 255, 40, 50, 60, 255, 70, 80, 90, 255]);
    let mut mats = Vec::new();
    mats.extend_from_slice(&fstr("MI_Body"));
    mats.extend_from_slice(&fstr("/Game/MI_Body"));
    push_i32(&mut mats, 0);
    push_i32(&mut mats, 1);
    let mut weights = Vec::new();
    for (b, v, w) in [(-1i16, 0i32, 0.5f32), (1, 0, 0.5), (1, 2, 1.0)] {
        weights.extend_from_slice(&b.to_le_bytes());
        push_i32(&mut weights, v);
        push_f32(&mut weights, w);
    }
    let mut morphs = Vec::new();
    morphs.extend_from_slice(&fstr("blink"));
    push_i32(&mut morphs, 1);
    push_f32s(&mut morphs, &[0.0, 0.0, -1.0]);
    push_f32s(&mut morphs, &[0.0, 0.0, 0.0]);
    push_i32(&mut morphs, 1);
    let lod_chunks = {
        let mut o = Vec::new();
        o.extend_from_slice(&chunk9("VERTICES", 3, &verts));
        o.extend_from_slice(&chunk9("NORMALS", 3, &normals));
        o.extend_from_slice(&chunk9("TEXCOORDS", 1, &uvs));
        o.extend_from_slice(&chunk9("INDICES", 3, &indices));
        o.extend_from_slice(&chunk9("VERTEXCOLORS", 1, &colors));
        o.extend_from_slice(&chunk9("MATERIALS", 1, &mats));
        o.extend_from_slice(&chunk9("WEIGHTS", 3, &weights));
        o.extend_from_slice(&chunk9("MORPHTARGETS", 1, &morphs));
        o.extend_from_slice(&chunk9("FUTURE", 0, &[1, 2, 3, 4]));
        o
    };
    let mut lod_entry = fstr("LOD0");
    push_i32(&mut lod_entry, lod_chunks.len() as i32);
    lod_entry.extend_from_slice(&lod_chunks);

    let mut bones = Vec::new();
    for (name, parent, pos, rot) in [
        ("root", -1i32, [0.0f32, 0.0, 0.0], [0.0f32, 0.0, 0.0, 1.0]),
        ("spine", 0, [0.0, 0.0, 90.0], [0.0, 0.0, 0.0, 1.0]),
    ] {
        bones.extend_from_slice(&fstr(name));
        push_i32(&mut bones, parent);
        push_f32s(&mut bones, &pos);
        push_f32s(&mut bones, &rot);
    }
    let sk = {
        let mut o = Vec::new();
        o.extend_from_slice(&chunk9("METADATA", 0, &fstr("/Game/Skel/SK_Legacy")));
        o.extend_from_slice(&chunk9("BONES", 2, &bones));
        o
    };
    let mut collision = Vec::new();
    collision.extend_from_slice(&fstr("col"));
    push_i32(&mut collision, 2);
    push_f32s(&mut collision, &[0.0, 0.0, 0.0]);
    push_f32s(&mut collision, &[1.0, 0.0, 0.0]);
    push_i32(&mut collision, 0);
    let mut body = Vec::new();
    body.extend_from_slice(&chunk9("LODS", 1, &lod_entry));
    body.extend_from_slice(&chunk9("SKELETON", 0, &sk));
    body.extend_from_slice(&chunk9("COLLISION", 1, &collision));

    let mut raw = Vec::new();
    raw.extend_from_slice(b"UEFORMAT");
    raw.extend_from_slice(&fstr("UEMODEL"));
    raw.push(9);
    raw.extend_from_slice(&fstr("Legacy"));
    raw.push(0);
    raw.extend_from_slice(&body);

    let m = parse_uemodel(&raw).unwrap();
    assert_eq!(m.version, 9);
    assert_eq!(m.name, "Legacy");
    assert_eq!(m.path, "");
    assert_eq!(m.lods.len(), 1);
    let lod = &m.lods[0];
    assert_eq!(lod.name, "LOD0");
    assert_eq!(lod.vertices.len(), 3);
    assert_eq!(lod.vertices[2], [7.0, 8.0, 9.0]);
    assert_eq!(lod.normals.len(), 3);
    assert_eq!(lod.binormals, vec![1.0, 1.0, 1.0]);
    assert_eq!(lod.uvs.len(), 1);
    assert_eq!(lod.uvs[0].name, "UV0");
    assert_eq!(lod.uvs[0].uvs[1], [0.3, 0.4]);
    assert_eq!(lod.indices, vec![0, 1, 2]);
    assert_eq!(lod.colors.len(), 1);
    assert_eq!(lod.colors[0].name, "COL0");
    assert_eq!(lod.colors[0].data[1], [40, 50, 60, 255]);
    assert_eq!(lod.materials[0].name, "MI_Body");
    assert_eq!(lod.materials[0].path, "/Game/MI_Body");
    assert_eq!(lod.weights.len(), 3);
    // v9 的骨索引是 i16，负数（-1）要按符号扩展读成 -1。
    assert_eq!(lod.weights[0].bone, -1);
    assert_eq!(lod.weights[1].bone, 1);
    assert_eq!(lod.morphs.len(), 1);
    assert_eq!(lod.morphs[0].name, "blink");
    assert_eq!(lod.morphs[0].deltas[0].vertex, 1);
    assert_eq!(m.skeleton.path, "/Game/Skel/SK_Legacy");
    assert_eq!(m.skeleton.bones.len(), 2);
    assert_eq!(m.skeleton.bones[1].pos, [0.0, 0.0, 90.0]);
    // v9 没有 scale，保留默认值。
    assert_eq!(m.skeleton.bones[0].scale, [1.0, 1.0, 1.0]);
    assert_eq!(m.collisions.len(), 1);
    assert_eq!(m.collisions[0].vertices.len(), 2);
    assert_eq!(m.collisions[0].indices.len(), 0);
}

#[test]
fn version_zero_is_repaired_to_one() {
    // 最小的 legacy 文件：一个 LOD，只含 VERTICES 与带 binormalSign 的 NORMALS。
    let mut verts = Vec::new();
    for v in [[1.0f32, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]] {
        push_f32s(&mut verts, &v);
    }
    let mut normals = Vec::new();
    for n in [[0.0f32, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]] {
        push_f32s(&mut normals, &[-1.0, n[0], n[1], n[2]]);
    }
    let mut lod_chunks = Vec::new();
    lod_chunks.extend_from_slice(&chunk9("VERTICES", 3, &verts));
    lod_chunks.extend_from_slice(&chunk9("NORMALS", 3, &normals));
    let mut lod_entry = fstr("LOD0");
    push_i32(&mut lod_entry, lod_chunks.len() as i32);
    lod_entry.extend_from_slice(&lod_chunks);
    let body = chunk9("LODS", 1, &lod_entry);
    let mut raw = Vec::new();
    raw.extend_from_slice(b"UEFORMAT");
    raw.extend_from_slice(&fstr("UEMODEL"));
    raw.push(0);
    raw.extend_from_slice(&fstr("Zero"));
    raw.push(0);
    raw.extend_from_slice(&body);
    let m = parse_uemodel(&raw).unwrap();
    assert_eq!(m.version, 0);
    assert_eq!(m.lods.len(), 1);
    assert_eq!(m.lods[0].vertices.len(), 3);
    assert_eq!(m.lods[0].normals.len(), 3);
    assert_eq!(m.lods[0].binormals, vec![-1.0, -1.0, -1.0]);
    assert_eq!(vrmify_formats::uemodelio::repair_version(m.version), 1);
    assert!(m.version < V_ATTR_RESTRUCTURE);
}

#[test]
fn header_errors_and_empty_model() {
    // 非法魔数。
    let err = parse_uemodel(b"BADMAGIC\0\0\0\0\0\0\0\0").unwrap_err();
    assert!(format!("{err}").contains("魔数不是 UEFORMAT"));
    // 尾部多字节 → 解析失步。
    let mut extra = v10_raw();
    extra.extend_from_slice(&[0, 1]);
    let err = parse_uemodel(&extra).unwrap_err();
    assert!(format!("{err}").contains("解析失步"), "{err}");
    // 版本超前。
    let mut ahead = Vec::new();
    ahead.extend_from_slice(b"UEFORMAT");
    ahead.extend_from_slice(&fstr("UEMODEL"));
    ahead.push(VERSION_LATEST + 1);
    ahead.extend_from_slice(&fstr("x"));
    ahead.extend_from_slice(&fstr("/Game/x"));
    ahead.push(0);
    let err = parse_uemodel(&ahead).unwrap_err();
    assert!(format!("{err}").contains("高于本库支持"), "{err}");
    // Identifier 不是模型。
    let mut wrong = Vec::new();
    wrong.extend_from_slice(b"UEFORMAT");
    wrong.extend_from_slice(&fstr("UEANIM"));
    wrong.push(10);
    wrong.extend_from_slice(&fstr("x"));
    wrong.extend_from_slice(&fstr("/Game/x"));
    wrong.push(0);
    let err = parse_uemodel(&wrong).unwrap_err();
    assert!(format!("{err}").contains("不是模型文件"), "{err}");
    // 合法但没有分块：空模型可以解析。
    let mut empty = Vec::new();
    empty.extend_from_slice(b"UEFORMAT");
    empty.extend_from_slice(&fstr("UEMODEL"));
    empty.push(10);
    empty.extend_from_slice(&fstr("Empty"));
    empty.extend_from_slice(&fstr("/Game/Empty"));
    empty.push(0);
    push_i32(&mut empty, 0);
    let m = parse_uemodel(&empty).unwrap();
    assert_eq!(m.name, "Empty");
    assert_eq!(m.lods.len(), 0);
    assert!(!m.stats().skinned);
    // 截断在分块头 / 负载里也要报错，而不是静默成功。
    let raw = v10_raw();
    let err = parse_uemodel(&raw[..raw.len() - 3]).unwrap_err();
    let _ = err;
}

#[test]
fn fstrings_strip_trailing_nul_and_replace_invalid_utf8() {
    let mut raw = Vec::new();
    raw.extend_from_slice(b"UEFORMAT");
    raw.extend_from_slice(&fstr("UEMODEL"));
    raw.push(10);
    // 名称带尾随 NUL；路径带非法 UTF-8。
    let mut name = Vec::new();
    push_i32(&mut name, 6);
    name.extend_from_slice(b"Name\0\0");
    raw.extend_from_slice(&name);
    let mut path = Vec::new();
    push_i32(&mut path, 2);
    path.extend_from_slice(&[0xFF, b'x']);
    raw.extend_from_slice(&path);
    raw.push(0);
    push_i32(&mut raw, 0);
    let m = parse_uemodel(&raw).unwrap();
    assert_eq!(m.name, "Name");
    assert!(m.path.contains('\u{FFFD}'));
    // 负长度的 FString 当空串。
    let mut raw2 = Vec::new();
    raw2.extend_from_slice(b"UEFORMAT");
    push_i32(&mut raw2, -1);
    raw2.push(10);
    raw2.extend_from_slice(&fstr("N"));
    raw2.extend_from_slice(&fstr("/P"));
    raw2.push(0);
    push_i32(&mut raw2, 0);
    let m2 = parse_uemodel(&raw2).unwrap();
    assert_eq!(m2.identifier, "");
    let _ = UEModel::default();
    let _ = Bone::default();
    let _ = uemodelio::V_LOD_RESTRUCTURE;
}

// ------------------------------------------------------- Python 合成样本 --

const SYNTH_SCRIPT: &str = r#"
import json, os, sys
sys.path.insert(0, '.')
sys.path.insert(0, 'tests')
import _synth_formats
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
cases = [(10, None), (9, None), (10, 'GZIP')]
try:
    import zstandard  # noqa: F401
    cases.append((10, 'ZSTD'))
except ImportError:
    pass
names = []
for ver, comp in cases:
    nm = 'm_v%d_%s.uemodel' % (ver, comp or 'raw')
    _synth_formats.write_uemodel(os.path.join(out, nm), version=ver, compress=comp, with_texture=False)
    names.append([ver, comp, nm])
print(json.dumps(names))
"#;

#[test]
fn python_synth_uemodel_variants_parse() {
    if !python_available() {
        eprintln!("跳过：py -3 不可用");
        return;
    }
    let dir = temp_dir("synth");
    let out = run_python(SYNTH_SCRIPT, &[dir.as_os_str().to_os_string()]);
    let cases: serde_json::Value = serde_json::from_slice(&out).unwrap();
    let cases = cases.as_array().unwrap();
    assert!(cases.len() >= 3, "至少应有 v10/v9/GZIP 三个样本");
    for case in cases {
        let ver = case[0].as_u64().unwrap() as u8;
        let comp = case[1].as_str();
        let nm = case[2].as_str().unwrap();
        let path = dir.join(nm);
        let m = uemodelio::read_uemodel(&path).unwrap();
        assert_eq!(m.version, ver, "{nm}");
        assert_eq!(m.compressed, comp.is_some(), "{nm}");
        assert_eq!(m.identifier, "UEMODEL");
        assert_eq!(m.name, nm.trim_end_matches(".uemodel"), "{nm}");
        assert_eq!(m.lods.len(), 1, "{nm}");
        assert_eq!(m.skeleton.bones.len(), 24, "{nm}");
        assert_eq!(m.skeleton.sockets.len(), 0);
        let lod = &m.lods[0];
        assert_eq!(lod.vertices.len(), 17 * 8, "{nm}");
        assert_eq!(lod.normals.len(), lod.vertices.len(), "{nm}");
        assert_eq!(lod.binormals.len(), lod.vertices.len(), "{nm}");
        assert_eq!(lod.indices.len() % 3, 0);
        assert!(!lod.indices.is_empty());
        assert_eq!(lod.uvs.len(), 1, "{nm}");
        assert_eq!(lod.uvs[0].name, "UV0");
        assert_eq!(lod.materials.len(), 2, "{nm}");
        assert_eq!(lod.materials[0].name, "MI_Body");
        assert_eq!(lod.materials[1].name, "MI_Head");
        assert_eq!(lod.weights.len(), lod.vertices.len(), "{nm}");
        assert_eq!(lod.morphs.len(), 1, "{nm}");
        assert_eq!(lod.morphs[0].name, "eyeBlinkLeft");
        assert_eq!(lod.morphs[0].deltas.len(), 2);
        assert!(!lod.colors.is_empty());
        assert_eq!(m.skeleton.path, "/Game/Skel/SK_Synth");
        assert!(uemodelio::bone_spread(&m) > 100.0, "{nm}");
        // 未压缩文件的末尾消费检查：在后面加 2 字节必须失败。
        // （压缩体只检查解压后的字节流，头部压缩数据之后多出的字节与 Python 一样被忽略。）
        if comp.is_none() {
            let mut bytes = fs::read(&path).unwrap();
            bytes.extend_from_slice(&[0, 1]);
            assert!(parse_uemodel(&bytes).is_err(), "{nm}：尾部多余字节应报错");
        }
        // 解析结果与 v10/v9 的语法一致：morph delta 是位移而不是绝对坐标。
        let delta = lod.morphs[0].deltas[0].pos;
        assert!(delta.iter().all(|x| x.abs() < 10.0), "{nm} delta={delta:?}");
    }
    // 非法魔数和损坏输入的独立样本。
    let mut bad = b"BADMAGIC".to_vec();
    bad.extend_from_slice(&[0u8; 16]);
    assert!(parse_uemodel(&bad).is_err());
    let _ = fs::remove_dir_all(&dir);
}
