//! `pipeline` / `parallel` / `archive` 的端到端集成测试。
//!
//! 输入模型与 zip / tar / 加密 zip 用 Python 的 `tests/synth.py`、
//! `tests/_synth_formats.py`、`tests/_helpers.py` 生成（缺少 `py -3` 时直接跳过）。
//! 转换结果由 Rust 的 `pipeline::convert_file` 生成，再用 `vrmio::read_glb` /
//! `pmxio::read_pmx` 读回验证目录、扩展与选项映射。

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};
use vrmify_core::logging::Logger;
use vrmify_core::pipeline::{self, PipelineError};
use vrmify_formats::archive;
use vrmify_formats::pmxio;
use vrmify_formats::vrmio;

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
        .expect("启动 Python 生成合成数据失败");
    assert!(
        out.status.success(),
        "Python 生成合成数据失败：\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    out.stdout
}

struct TestDir {
    path: PathBuf,
}

impl TestDir {
    fn new(tag: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "vrmify_pipeline_test_{tag}_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&path).unwrap();
        TestDir { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

const FIXTURE_SCRIPT: &str = r##"
import io
import os
import struct
import sys
import tarfile
import zipfile
import zlib

from tests import _synth_formats, synth
from tests._helpers import make_encrypted_zip
from formats import fbxout, pmxio

root = sys.argv[1]
os.makedirs(root, exist_ok=True)

# ---- 默认 PMX 与各输入格式的最小合成模型 ----
pmx_dir = os.path.join(root, "pmx_src")
pmx = synth.build(pmx_dir, "合成モデル")

ue_dir = os.path.join(root, "ue")
full_ue = _synth_formats.write_uemodel(
    os.path.join(ue_dir, "hero.uemodel"), version=10, with_texture=True
)
_synth_formats.write_uemodel(
    os.path.join(root, "ue_part", "head_part.uemodel"),
    version=9, part_only=True, with_texture=False,
)
psk = _synth_formats.write_psk(
    os.path.join(root, "psk", "hero.psk"), with_texture=True, face32=False
)
xps = _synth_formats.write_xps(
    os.path.join(root, "xps", "hero.xps"), legacy=False, with_texture=True
)

# ---- 道具 / 只有服装的变体，用来测「只转换人物」 ----
def variant(out, outfit):
    m = pmxio.read_pmx(pmx)
    names = [b["name"] for b in m["bones"]]
    if outfit:
        head = {names.index("頭")}
        for i, b in enumerate(m["bones"]):
            if b["parent"] in head or names[i].startswith("髪"):
                head.add(i)
        spine = names.index("上半身")
        for v in m["vertices"]:
            if set(v["wbones"]) & head:
                v.update(wtype=0, wbones=[spine], wweights=[])
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pmxio.write_pmx(m, out)
    return out

variant(os.path.join(root, "variant_src", "Outfit.pmx"), True)

prop = os.path.join(root, "prop_src", "剑.pmx")
os.makedirs(os.path.dirname(prop), exist_ok=True)
m = pmxio.new_model("剑")
m["bones"].append({
    "name": "センター", "name_en": "center", "pos": (0, 0, 0),
    "parent": -1, "layer": 0, "flag": 0x001F, "tail": -1,
})
m["faces"] = synth._box(m, (0, 1, 0), 0.7, 0)
m["materials"] = [synth._material("剣", -1, len(m["faces"]))]
pmxio.write_pmx(m, prop)

def pack_entries(src, prefix="包"):
    out = []
    for d, _, files in os.walk(src):
        for fn in files:
            p = os.path.join(d, fn)
            rel = os.path.relpath(p, src).replace(os.sep, "/")
            out.append((p, prefix + "/" + rel))
    return out

entries = pack_entries(pmx_dir)

# ---- 普通 zip、带道具的 zip、嵌套 zip ----
with zipfile.ZipFile(os.path.join(root, "pack.zip"), "w", zipfile.ZIP_DEFLATED) as zf:
    for p, arc in entries:
        zf.write(p, arc)

with zipfile.ZipFile(os.path.join(root, "with_prop.zip"), "w", zipfile.ZIP_DEFLATED) as zf:
    for p, arc in entries:
        zf.write(p, arc)
    zf.write(prop, "包/剑.pmx")

# ---- tar.gz（含 ../evil.txt 穿越条目）、tar.bz2、嵌套 zip ----
tar_gz = os.path.join(root, "pack.tar.gz")
with tarfile.open(tar_gz, "w:gz") as tf:
    for p, arc in entries:
        tf.add(p, arc)
    evil = tarfile.TarInfo("../evil.txt")
    data = b"evil"
    evil.size = len(data)
    tf.addfile(evil, io.BytesIO(data))

with tarfile.open(os.path.join(root, "pack.tar.bz2"), "w:bz2") as tf:
    for p, arc in entries:
        tf.add(p, arc)

with zipfile.ZipFile(os.path.join(root, "nested.zip"), "w") as zf:
    zf.write(tar_gz, "inner.tar.gz")

# ---- FBX 与只含一个 FBX 的 unitypackage（检验 pipeline 的 FBX 分支） ----
# FBX 的骨名用英文（和 Python 测试一样走 synth.build(english=True)），人形映射才认得出。
fbx = os.path.join(root, "fbx_src", "体.fbx")
fbx_model = synth.build(os.path.join(root, "fbx_src"), "体", english=True)
fbxout.export_pmx(fbx_model, fbx, log=lambda *a, **k: None)

pkg = os.path.join(root, "Body.unitypackage")
with tarfile.open(pkg, "w:gz") as tf:
    guid = "%032x" % 1
    tf.add(fbx, guid + "/asset")
    info = tarfile.TarInfo(guid + "/pathname")
    data = "Assets/Model/体.fbx".encode("utf-8")
    info.size = len(data)
    tf.addfile(info, io.BytesIO(data))

# ---- 真 ZipCrypto 加密 zip（只有 PMX 字节，没有贴图也能转换） ----
with open(pmx, "rb") as f:
    pmx_bytes = f.read()
make_encrypted_zip(os.path.join(root, "locked.zip"), {"m/a.pmx": pmx_bytes}, "vrm123")

# ---- 带 Info-ZIP Unicode Path 扩展字段的 zip ----
def raw_zip(path, entries):
    local_parts, cd_parts = [], []
    offset = 0
    for idx, (u_name, raw_name, payload) in enumerate(entries):
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        extra = b""
        if u_name is not None:
            u_bytes = u_name.encode("utf-8")
            body = struct.pack("<BL", 1, zlib.crc32(raw_name) & 0xFFFFFFFF) + u_bytes
            extra = struct.pack("<HH", 0x7075, len(body)) + body
        lfh = struct.pack(
            "<IHHHHHIIIHH", 0x04034B50, 20, 0, 0, 0, 0,
            crc, len(payload), len(payload), len(raw_name), len(extra),
        ) + raw_name + extra
        local_parts.append(lfh + payload)
        cdh = struct.pack(
            "<IHHHHHHIIIHHHHHII", 0x02014B50, 20, 20, 0, 0, 0, 0,
            crc, len(payload), len(payload), len(raw_name), len(extra),
            0, 0, 0, 0, offset,
        ) + raw_name + extra
        cd_parts.append(cdh)
        offset += len(lfh) + len(payload)
    cd = b"".join(cd_parts)
    eocd = struct.pack(
        "<IHHHHIIH", 0x06054B50, 0, 0, len(entries), len(entries),
        len(cd), offset, 0,
    )
    with open(path, "wb") as f:
        f.write(b"".join(local_parts) + cd + eocd)

raw_zip(os.path.join(root, "u7075.zip"), [
    ("模型/莱亚_祈星.txt", "模型/莱亚_祈星.txt".encode("gbk"), b"hello"),
    ("café/测试.txt", "cafe/测试.txt".encode("gbk"), b"world"),
    (None, "普通/legacy_旧包.txt".encode("gbk"), b"old"),
])

raw_zip(os.path.join(root, "cp932_5c.zip"), [
    (None, r"表情\表.pmx".encode("cp932"), b"pmx1"),
    (None, "ソ.txt".encode("cp932"), b"txt1"),
    (None, "能力/能.txt".encode("cp932"), b"txt2"),
])
"##;

fn fixture() -> &'static PathBuf {
    static FIXTURE: OnceLock<PathBuf> = OnceLock::new();
    FIXTURE.get_or_init(|| {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "vrmify_pipeline_fixture_{}_{}",
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&root).unwrap();
        run_python(FIXTURE_SCRIPT, &[root.to_string_lossy().into_owned()]);
        root
    })
}

fn require_python() -> bool {
    if python_available() {
        true
    } else {
        eprintln!("跳过：找不到 py -3，无法生成合成输入");
        false
    }
}

fn convert(
    path: &Path,
    opts: Option<&Value>,
    out_dir: &Path,
    edits: Option<&Value>,
    password: Option<&str>,
) -> (
    Result<Vec<PathBuf>, PipelineError>,
    Vec<(String, Option<String>)>,
) {
    let mut logs: Vec<(String, Option<String>)> = Vec::new();
    let result = {
        let mut sink = |msg: &str, tag: Option<&str>| {
            logs.push((msg.to_string(), tag.map(str::to_string)));
        };
        let mut log = Logger::new(&mut sink);
        pipeline::convert_file(path, opts, &mut log, Some(out_dir), edits, password, None)
    };
    (result, logs)
}

fn glb_json(path: &Path) -> Value {
    vrmio::read_glb(path).unwrap().0
}

fn basename(p: &Path) -> String {
    p.file_name().unwrap().to_string_lossy().into_owned()
}

#[test]
fn pmx_to_vrm_10_and_0x_output_dir_and_meta() {
    if !require_python() {
        return;
    }
    let root = fixture();
    let pmx_dir = root.join("pmx_src");
    let pmx = pmx_dir.join("合成モデル.pmx");
    let tmp = TestDir::new("vrm_spec");

    let out1 = tmp.path().join("v1");
    let (res, logs) = convert(&pmx, None, &out1, None, None);
    let outs = res.unwrap_or_else(|e| panic!("PMX→VRM 1.0 失败：{e}\n{logs:?}"));
    assert_eq!(outs.len(), 1, "FBX 输出数量不对；日志：{logs:?}");
    assert_eq!(basename(&outs[0]), "合成モデル.vrm");
    let entries: Vec<String> = fs::read_dir(&out1)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(entries, vec!["合成モデル.vrm".to_string()]);
    let g = glb_json(&outs[0]);
    assert!(g["extensions"]["VRMC_vrm"].is_object());
    assert_eq!(
        g["extensions"]["VRMC_vrm"]["meta"]["name"],
        json!("合成モデル")
    );
    assert_eq!(
        g["extensions"]["VRMC_vrm"]["meta"]["authors"],
        json!(["unknown"])
    );
    // 默认输出目录规则：旁边 + 名字_日期_序号 子目录
    let beside = tmp.path().join("beside_src");
    fs::create_dir_all(&beside).unwrap();
    let copied = beside.join("合成モデル.pmx");
    fs::copy(&pmx, &copied).unwrap();
    let opts = pipeline::merged(None);
    let d1 = pipeline::output_dir(&copied, &opts).unwrap();
    let d2 = pipeline::output_dir(&copied, &opts).unwrap();
    assert!(d1.is_dir());
    assert_ne!(d1, d2);
    assert!(d1
        .file_name()
        .unwrap()
        .to_string_lossy()
        .starts_with("合成モデル_"));
    let folder = tmp.path().join("folder_out");
    let folder_opts = pipeline::merged(Some(&json!({
        "output": {"mode": "folder", "folder": folder, "subfolder": false}
    })));
    assert_eq!(pipeline::output_dir(&copied, &folder_opts).unwrap(), folder);
    let app_dir = tmp.path().join("app_out");
    let app_opts = pipeline::merged(Some(&json!({
        "output": {"mode": "app", "app_folder": app_dir, "subfolder": false}
    })));
    assert_eq!(pipeline::output_dir(&copied, &app_opts).unwrap(), app_dir);

    // VRM 0.x + 元数据
    let out0 = tmp.path().join("v0");
    let opts0 = json!({"vrm": {"spec": "0.x"}, "meta": {"author": "someone"}});
    let (res, logs) = convert(&pmx, Some(&opts0), &out0, None, None);
    let outs0 = res.unwrap_or_else(|e| panic!("PMX→VRM 0.x 失败：{e}\n{logs:?}"));
    assert_eq!(outs0.len(), 1);
    let g0 = glb_json(&outs0[0]);
    assert!(g0["extensions"]["VRM"].is_object());
    assert!(g0["extensions"].get("VRMC_vrm").is_none());
    assert_eq!(
        g0["extensions"]["VRM"]["meta"]["title"],
        json!("合成モデル")
    );
    assert_eq!(g0["extensions"]["VRM"]["meta"]["author"], json!("someone"));
}

#[test]
fn uemodel_psk_xps_to_vrm_and_target_pmx() {
    if !require_python() {
        return;
    }
    let root = fixture();
    let tmp = TestDir::new("formats");
    for (name, rel) in [
        ("uemodel", "ue/hero.uemodel"),
        ("psk", "psk/hero.psk"),
        ("xps", "xps/hero.xps"),
    ] {
        let src = root.join(rel);
        let out_vrm = tmp.path().join(format!("{name}_vrm"));
        let (res, logs) = convert(&src, None, &out_vrm, None, None);
        let outs = res.unwrap_or_else(|e| panic!("{name}→VRM 失败：{e}\n{logs:?}"));
        assert_eq!(outs.len(), 1, "{name}");
        assert_eq!(basename(&outs[0]), "hero.vrm", "{name}");
        let g = glb_json(&outs[0]);
        assert!(
            g["extensions"]["VRMC_vrm"].is_object(),
            "{name} 输出不是 VRM 1.0"
        );
        assert!(
            g.get("images")
                .and_then(Value::as_array)
                .map(|a| !a.is_empty())
                .unwrap_or(false),
            "{name} 的贴图没有内嵌进 VRM"
        );

        let out_pmx = tmp.path().join(format!("{name}_pmx"));
        let opts = json!({"target": "pmx"});
        let (res, logs) = convert(&src, Some(&opts), &out_pmx, None, None);
        let outs_p = res.unwrap_or_else(|e| panic!("{name}→PMX 失败：{e}\n{logs:?}"));
        assert_eq!(outs_p.len(), 1, "{name}");
        assert_eq!(basename(&outs_p[0]), "hero.pmx", "{name}");
        assert!(outs_p[0].is_file());
        let model = pmxio::read_pmx(&outs_p[0]).unwrap();
        assert!(
            !model.vertices.is_empty() && !model.faces.is_empty(),
            "{name}"
        );
    }

    // uemodel 的 align_ref 选项应映射到 BuildOptions.align_to。
    let part = root.join("ue_part/head_part.uemodel");
    let full = root.join("ue/hero.uemodel");
    let out_align = tmp.path().join("ue_align");
    let opts = json!({"target": "pmx", "uemodel": {"align_ref": full}});
    let (res, logs) = convert(&part, Some(&opts), &out_align, None, None);
    let outs = res.unwrap_or_else(|e| panic!("uemodel 对齐失败：{e}\n{logs:?}"));
    let model = pmxio::read_pmx(&outs[0]).unwrap();
    let max_y = model
        .vertices
        .iter()
        .map(|v| v.pos[1])
        .fold(f32::MIN, f32::max);
    assert!(
        max_y > 12.0,
        "对齐到整身后头顶高度应在 12 以上，实际 {max_y}"
    );
}

#[test]
fn zip_tar_nested_edits_and_options() {
    if !require_python() {
        return;
    }
    let root = fixture();
    let tmp = TestDir::new("archives");

    let out_zip = tmp.path().join("zip_out");
    let (res, logs) = convert(&root.join("pack.zip"), None, &out_zip, None, None);
    let outs = res.unwrap_or_else(|e| panic!("zip 转换失败：{e}\n{logs:?}"));
    assert_eq!(outs.len(), 1);
    assert_eq!(basename(&outs[0]), "合成モデル.vrm");
    assert!(outs[0].is_file());

    // edits 套用 + meta 作者
    let out_ed = tmp.path().join("zip_edits");
    let opts = json!({"meta": {"author": "someone"}});
    let edits = json!({"title": "zip 模型"});
    let (res, logs) = convert(
        &root.join("pack.zip"),
        Some(&opts),
        &out_ed,
        Some(&edits),
        None,
    );
    let outs_ed = res.unwrap_or_else(|e| panic!("zip+edits 失败：{e}\n{logs:?}"));
    let g = glb_json(&outs_ed[0]);
    assert_eq!(
        g["extensions"]["VRMC_vrm"]["meta"]["name"],
        json!("zip 模型")
    );
    assert_eq!(
        g["extensions"]["VRMC_vrm"]["meta"]["authors"],
        json!(["someone"])
    );

    // tar.gz 穿越条目不写到外面
    let out_tar = tmp.path().join("tar_out");
    let (res, logs) = convert(&root.join("pack.tar.gz"), None, &out_tar, None, None);
    let outs_t = res.unwrap_or_else(|e| panic!("tar.gz 转换失败：{e}\n{logs:?}"));
    assert_eq!(outs_t.len(), 1);
    assert!(
        !tmp.path().join("evil.txt").exists(),
        "tar 里的 ../evil.txt 不应跑出解压目录"
    );

    // zip 里套 tar.gz：再解一层
    let out_nested = tmp.path().join("nested_out");
    let (res, logs) = convert(&root.join("nested.zip"), None, &out_nested, None, None);
    let outs_n = res.unwrap_or_else(|e| panic!("嵌套压缩包失败：{e}\n{logs:?}"));
    assert_eq!(outs_n.len(), 1);
    assert_eq!(basename(&outs_n[0]), "合成モデル.vrm");

    // tar.bz2 需要外部 bsdtar；没有工具的环境跳过这一小段。
    if archive::tools(false).bsdtar.is_some() {
        let out_bz = tmp.path().join("tar_bz_out");
        let (res, logs) = convert(&root.join("pack.tar.bz2"), None, &out_bz, None, None);
        let outs_bz = res.unwrap_or_else(|e| panic!("tar.bz2 转换失败：{e}\n{logs:?}"));
        assert_eq!(outs_bz.len(), 1);
    }

    // ZipCrypto 密码：未提供 / 错误 / 正确
    let locked = root.join("locked.zip");
    let out_locked = tmp.path().join("locked_out");
    let (res, _) = convert(&locked, None, &out_locked, None, None);
    assert_eq!(
        res.unwrap_err().password_wrong(),
        Some(false),
        "未提供密码应返回 wrong=false"
    );
    let (res, _) = convert(&locked, None, &out_locked, None, Some("wrong"));
    assert_eq!(
        res.unwrap_err().password_wrong(),
        Some(true),
        "错误密码应返回 wrong=true"
    );
    let (res, logs) = convert(&locked, None, &out_locked, None, Some("vrm123"));
    let outs_locked = res.unwrap_or_else(|e| panic!("正确密码解压失败：{e}\n{logs:?}"));
    assert_eq!(outs_locked.len(), 1);
    assert!(outs_locked[0].is_file());
}

#[test]
fn zip_filename_encoding_candidates_and_extraction() {
    if !require_python() {
        return;
    }
    let root = fixture();
    let tmp = TestDir::new("zip_names");

    let u7075 = root.join("u7075.zip");
    let members = archive::zip_members(&u7075).unwrap();
    let names: Vec<String> = members.iter().map(|m| m.info.name.clone()).collect();
    assert_eq!(
        names,
        vec![
            "模型/莱亚_祈星.txt".to_string(),
            "café/测试.txt".to_string(),
            "普通/legacy_旧包.txt".to_string()
        ]
    );
    let out1 = tmp.path().join("u7075_out");
    let n = archive::extract_zip(&u7075, &out1, None, None).unwrap();
    assert_eq!(n, 3);
    for rel in [
        "模型/莱亚_祈星.txt",
        "café/测试.txt",
        "普通/legacy_旧包.txt",
    ] {
        assert!(out1.join(rel).is_file(), "缺少解出的文件 {rel}");
    }

    let cp932 = root.join("cp932_5c.zip");
    let members = archive::zip_members(&cp932).unwrap();
    let names: Vec<String> = members.iter().map(|m| m.info.name.clone()).collect();
    assert_eq!(
        names,
        vec![
            "表情/表.pmx".to_string(),
            "ソ.txt".to_string(),
            "能力/能.txt".to_string()
        ]
    );
    let out2 = tmp.path().join("cp932_out");
    let n = archive::extract_zip(&cp932, &out2, None, None).unwrap();
    assert_eq!(n, 3);
    assert_eq!(fs::read(out2.join("表情/表.pmx")).unwrap(), b"pmx1");
    assert_eq!(fs::read(out2.join("ソ.txt")).unwrap(), b"txt1");
    assert_eq!(fs::read(out2.join("能力/能.txt")).unwrap(), b"txt2");
}

#[test]
fn avatar_only_skips_props_and_outfits() {
    if !require_python() {
        return;
    }
    let root = fixture();
    let tmp = TestDir::new("avatar");
    let pmx = root.join("pmx_src/合成モデル.pmx");
    let model = pmxio::read_pmx(&pmx).unwrap();
    assert_eq!(
        pipeline::not_an_avatar(&model, None, None, Some(&pmx)),
        None
    );

    let prop = root.join("prop_src/剑.pmx");
    let prop_model = pmxio::read_pmx(&prop).unwrap();
    let why = pipeline::not_an_avatar(&prop_model, None, None, Some(&prop)).unwrap();
    assert!(why.contains("道具"), "道具原因不符：{why}");
    let outfit = root.join("variant_src/Outfit.pmx");
    let outfit_model = pmxio::read_pmx(&outfit).unwrap();
    let why = pipeline::not_an_avatar(&outfit_model, None, None, Some(&outfit)).unwrap();
    assert!(why.contains("头部"), "服装原因不符：{why}");

    let out_skip = tmp.path().join("prop_skip");
    let (res, logs) = convert(&prop, None, &out_skip, None, None);
    assert_eq!(res.unwrap(), Vec::<PathBuf>::new());
    assert!(
        logs.iter()
            .any(|(m, t)| t.as_deref() == Some("warn") && m.contains("跳过") && m.contains("剑")),
        "跳过非人物应记 warn 日志：{logs:?}"
    );
    let out_all = tmp.path().join("prop_all");
    let opts = json!({"vrm": {"avatar_only": false}});
    let (res, logs) = convert(&prop, Some(&opts), &out_all, None, None);
    let outs = res.unwrap_or_else(|e| panic!("关闭只转换人物后应能转换：{e}\n{logs:?}"));
    assert_eq!(outs.len(), 1);
    assert!(outs[0].is_file());

    // 一个包里有角色和道具：默认只输出角色，关闭过滤后两个都输出。
    let zip = root.join("with_prop.zip");
    let out_zip = tmp.path().join("zip_avatar");
    let (res, logs) = convert(&zip, None, &out_zip, None, None);
    let outs = res.unwrap_or_else(|e| panic!("包转换失败：{e}\n{logs:?}"));
    assert_eq!(outs.len(), 1, "默认应只输出人物：{outs:?}");
    assert_eq!(basename(&outs[0]), "合成モデル.vrm");
    let out_zip_all = tmp.path().join("zip_avatar_all");
    let (res, logs) = convert(&zip, Some(&opts), &out_zip_all, None, None);
    let outs = res.unwrap_or_else(|e| panic!("包关闭过滤失败：{e}\n{logs:?}"));
    let names: HashSet<String> = outs.iter().map(|p| basename(p)).collect();
    assert_eq!(
        names,
        HashSet::from(["合成モデル.vrm".to_string(), "剑.vrm".to_string()]),
        "包内两个模型都应输出：{logs:?}"
    );
}

#[test]
fn fbx_and_unitypackage_pipeline() {
    if !require_python() {
        return;
    }
    let root = fixture();
    let tmp = TestDir::new("fbx");
    let fbx = root.join("fbx_src/体.fbx");

    let out_vrm = tmp.path().join("fbx_vrm");
    let (res, logs) = convert(&fbx, None, &out_vrm, None, None);
    let outs = res.unwrap_or_else(|e| panic!("FBX→VRM 失败：{e}\n{logs:?}"));
    assert_eq!(outs.len(), 1, "FBX 输出数量不对；日志：{logs:?}");
    assert_eq!(basename(&outs[0]), "体.vrm");
    let g = glb_json(&outs[0]);
    assert!(g["extensions"]["VRMC_vrm"].is_object());

    let out_pmx = tmp.path().join("fbx_pmx");
    let opts = json!({"target": "pmx"});
    let (res, logs) = convert(&fbx, Some(&opts), &out_pmx, None, None);
    let outs_p = res.unwrap_or_else(|e| panic!("FBX→PMX 失败：{e}\n{logs:?}"));
    assert_eq!(outs_p.len(), 1);
    assert_eq!(basename(&outs_p[0]), "体.pmx");
    assert!(pmxio::read_pmx(&outs_p[0]).unwrap().faces.len() > 0);

    let out_up = tmp.path().join("up_vrm");
    let (res, logs) = convert(&root.join("Body.unitypackage"), None, &out_up, None, None);
    let outs_up = res.unwrap_or_else(|e| panic!("unitypackage→VRM 失败：{e}\n{logs:?}"));
    assert_eq!(outs_up.len(), 1);
    assert_eq!(basename(&outs_up[0]), "体.vrm");
}
