//! imgio / vrmio 图片编解码与 Python oracle 的对照测试。
//!
//! 依赖 `.docs/extracted` 贴图或 `py -3`（Pillow）的测试在缺少环境时直接跳过。

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use image::GenericImageView;
use serde_json::Value;
use vrmify_formats::{imgio, vrmio};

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
        std::env::temp_dir().join(format!("vrmify_imgio_{tag}_{}_{nanos}", std::process::id()));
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

/// 判断 `py -3` 是否可运行。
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

/// 在仓库根目录运行一段 Python 脚本并返回标准输出；失败时附带 stderr 报错。
fn run_python(script: &str, args: &[OsString]) -> Vec<u8> {
    let root = repo_root();
    let output = Command::new("py")
        .args(["-3", "-c", script])
        .args(args)
        .env(
            "PYTHONPATH",
            oracle_pythonpath(&oracle_root().expect("缺少 Python oracle 工作区")),
        )
        .current_dir(&root)
        .output()
        .expect("启动 Python oracle 失败");
    assert!(
        output.status.success(),
        "Python oracle 失败：\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    output.stdout
}

/// 递归收集目录下所有文件名，返回排序后的「文件名 → 完整路径」表。
fn collect_files(dir: &Path) -> BTreeMap<String, PathBuf> {
    fn walk(dir: &Path, out: &mut BTreeMap<String, PathBuf>) {
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                walk(&path, out);
            } else if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                out.entry(name.to_string())
                    .and_modify(|p| {
                        if path.to_string_lossy() < p.to_string_lossy() {
                            *p = path.clone();
                        }
                    })
                    .or_insert(path);
            }
        }
    }
    let mut out = BTreeMap::new();
    walk(dir, &mut out);
    out
}

/// 把图片字节解码成 RGBA 原始像素（测试侧只用 `image` crate，不依赖被测函数）。
fn decode_rgba_with_image(data: &[u8]) -> (u32, u32, Vec<u8>) {
    // 统一先经过被测 decode_image：它把 BMP / TGA / DDS（包括 image 本身不认的
    // 24 位带 alpha 位 TGA、未压缩 DDS）转成 PNG，保证测试侧解码口径与 Python 一致。
    let normalized = vrmify_formats::vrmio::decode_image(data).unwrap_or_else(|| data.to_vec());
    let img = image::load_from_memory(&normalized).expect("image 无法解码测试侧归一化后的图片");
    let (w, h) = img.dimensions();
    (w, h, img.to_rgba8().into_raw())
}

/// 读取 Python oracle 写出的 RGBA 原始像素。
fn read_rgba(path: &Path) -> Vec<u8> {
    fs::read(path).unwrap_or_else(|e| panic!("读取 oracle 像素失败 {}：{e}", path.display()))
}

/// Python oracle 的 docs 脚本：对每张贴图写出解码后的像素与统计。
const DOCS_ORACLE: &str = r#"
import io, json, os, sys
sys.path.insert(0, '.')
from formats import imgio, vrmio
from PIL import Image

outdir = sys.argv[1]
files = sys.argv[2:]
res = []
for idx, path in enumerate(files):
    data = open(path, 'rb').read()
    entry = {'name': os.path.basename(path)}
    dec = vrmio.decode_image(data)
    entry['decode_image_none'] = dec is None
    if dec is not None:
        im = Image.open(io.BytesIO(dec)).convert('RGBA')
        entry['dec_size'] = list(im.size)
        open(os.path.join(outdir, '%d.dec.rgba' % idx), 'wb').write(im.tobytes())
    stats = vrmio.png_alpha_stats(data)
    entry['stats'] = None if stats is None else list(stats)
    got, png = imgio.load_alpha(path)
    if got is None:
        entry['alpha_got'] = None
    else:
        w, h, alpha = got
        entry['alpha_got'] = [w, h, alpha is not None]
        if alpha is not None:
            open(os.path.join(outdir, '%d.alpha.bin' % idx), 'wb').write(alpha)
    entry['load_alpha_png'] = 'notimpl' if png is NotImplemented else (None if png is None else list(png))
    img = vrmio.decode_rgba(data)
    if img is None:
        entry['decode_rgba'] = None
    else:
        w, h, rows = img
        entry['decode_rgba'] = [w, h]
        flat = bytes(v for row in rows for px in row for v in px)
        open(os.path.join(outdir, '%d.rgba.bin' % idx), 'wb').write(flat)
    if data[:8] == b'\x89PNG\r\n\x1a\n':
        pure = imgio.decode_png_rgba_bytes(data)
        entry['pure_png'] = None if pure is None else list(pure[:2])
        if pure is not None:
            open(os.path.join(outdir, '%d.pure.rgba' % idx), 'wb').write(pure[2])
    def pure_entry(key, fn):
        try:
            out = fn(data)
        except Exception:
            out = None
        if out is None:
            entry[key] = None
            return
        im = Image.open(io.BytesIO(out)).convert('RGBA')
        entry[key] = list(im.size)
        open(os.path.join(outdir, '%d.%s.rgba' % (idx, key)), 'wb').write(im.tobytes())
    if data[:2] == b'BM':
        pure_entry('pure_bmp', vrmio._decode_bmp)
    if len(data) > 18 and data[2] in (2, 3, 10, 11) and data[1] in (0, 1):
        pure_entry('pure_tga', vrmio._decode_tga)
    if data[:4] == b'DDS ':
        pure_entry('pure_dds', vrmio._decode_dds)
    lt = vrmio.load_texture(path)
    entry['load_texture_mime'] = lt[1]
    if lt[0] is not None:
        im = Image.open(io.BytesIO(lt[0])).convert('RGBA')
        open(os.path.join(outdir, '%d.lt.rgba' % idx), 'wb').write(im.tobytes())
    work = os.path.join(outdir, 'work%d' % idx)
    os.makedirs(work, exist_ok=True)
    ext = os.path.splitext(path)[1]
    dst = os.path.join(work, 'stripped' + ext)
    r = imgio.strip_alpha(path, dst)
    entry['strip_alpha'] = r if isinstance(r, str) else None
    if isinstance(r, str) and os.path.isfile(dst):
        im = Image.open(dst).convert('RGBA')
        open(os.path.join(outdir, '%d.strip.rgba' % idx), 'wb').write(im.tobytes())
    dst2 = os.path.join(work, 'pure_strip' + ext)
    r2 = imgio.strip_alpha_pure(path, dst2)
    entry['strip_alpha_pure'] = r2 if isinstance(r2, str) else None
    if isinstance(r2, str) and os.path.isfile(dst2):
        try:
            im = Image.open(dst2).convert('RGBA')
        except Exception as e:
            sys.stderr.write('strip_alpha_pure output unreadable: %s (%r)\n' % (path, e))
            raise
        open(os.path.join(outdir, '%d.pure_strip.rgba' % idx), 'wb').write(im.tobytes())
    mime = 'image/png' if data[:8] == b'\x89PNG\r\n\x1a\n' else ('image/jpeg' if data[:3] == b'\xff\xd8\xff' else 'application/octet-stream')
    data2, mime2 = imgio.strip_alpha_bytes(data, mime)
    entry['strip_bytes_mime'] = mime2
    entry['strip_bytes_changed'] = data2 != data
    entry['strip_bytes_png'] = data2[:8] == b'\x89PNG\r\n\x1a\n'
    if data2[:8] == b'\x89PNG\r\n\x1a\n':
        im = Image.open(io.BytesIO(data2)).convert('RGBA')
        open(os.path.join(outdir, '%d.strip_bytes.rgba' % idx), 'wb').write(im.tobytes())
    res.append(entry)
json.dump(res, open(os.path.join(outdir, 'result.json'), 'w', encoding='utf-8'), ensure_ascii=True)
"#;

#[test]
fn docs_assets_match_python_oracle() {
    let root = repo_root();
    let extracted = root.join(".docs").join("extracted");
    if !extracted.is_dir() {
        eprintln!("跳过：缺少 .docs/extracted");
        return;
    }
    if !python_available() {
        eprintln!("跳过：py -3 不可用");
        return;
    }
    let files = collect_files(&extracted);
    let mut assets: Vec<(&str, PathBuf)> = Vec::new();
    for name in [
        "bq.png",
        "mc1.png",
        "gold.png",
        "hair.bmp",
        "ah1.bmp",
        "颜赤.tga",
    ] {
        match files.get(name) {
            Some(path) => assets.push((name, path.clone())),
            None => eprintln!("跳过缺失的参照贴图：{name}"),
        }
    }
    assert!(
        assets.iter().any(|(n, _)| *n == "bq.png") && assets.iter().any(|(n, _)| *n == "颜赤.tga"),
        "参照贴图缺少透明 PNG 或 TGA，无法覆盖主要路径"
    );

    let dir = temp_dir("docs");
    let mut args: Vec<OsString> = vec![dir.clone().into_os_string()];
    args.extend(assets.iter().map(|(_, p)| p.clone().into_os_string()));
    run_python(DOCS_ORACLE, &args);
    let result: Value =
        serde_json::from_slice(&fs::read(dir.join("result.json")).unwrap()).unwrap();
    let result = result.as_array().unwrap();
    assert_eq!(result.len(), assets.len());

    for (idx, ((name, path), entry)) in assets.iter().zip(result.iter()).enumerate() {
        check_asset_against_oracle(idx, name, path, &dir, entry);
        check_pure_decoders_against_oracle(idx, name, path, &dir, entry);
    }
    fs::remove_dir_all(&dir).unwrap();
}

/// 用 Python oracle 的 JSON 条目核对一张贴图的全部公开图片 API。
fn check_asset_against_oracle(idx: usize, name: &str, path: &Path, dir: &Path, entry: &Value) {
    let data = fs::read(path).unwrap();
    let e = |key: &str| &entry[key];
    let ctx = |what: &str| format!("{name} 的 {what}");
    // decode_image：PNG 透传、BMP / TGA 输出 PNG，像素应与 Python 一致。
    let dec = vrmio::decode_image(&data);
    assert_eq!(
        dec.is_none(),
        e("decode_image_none").as_bool().unwrap(),
        "{}",
        ctx("decode_image 是否成功")
    );
    if let Some(dec) = dec {
        let (w, h, rgba) = decode_rgba_with_image(&dec);
        let exp_size = e("dec_size").as_array().unwrap();
        assert_eq!(
            w,
            exp_size[0].as_u64().unwrap() as u32,
            "{}",
            ctx("decode_image 宽度")
        );
        assert_eq!(
            h,
            exp_size[1].as_u64().unwrap() as u32,
            "{}",
            ctx("decode_image 高度")
        );
        assert_eq!(
            rgba,
            read_rgba(&dir.join(format!("{idx}.dec.rgba"))),
            "{}",
            ctx("decode_image 像素")
        );
    }

    // PNG alpha 统计（Pillow 分支与纯分支在普通 8 位图上应一致）。
    let stats = vrmio::png_alpha_stats(&data);
    let exp_stats = match e("stats").as_array() {
        Some(v) => Some((
            v[0].as_u64().unwrap(),
            v[1].as_u64().unwrap(),
            v[2].as_u64().unwrap(),
        )),
        None => None,
    };
    assert_eq!(stats, exp_stats, "{}", ctx("png_alpha_stats"));

    // load_alpha：alpha 字节与 PNG 统计状态。
    let loaded = imgio::load_alpha(path);
    match e("alpha_got").as_array() {
        None => assert!(loaded.got.is_none(), "{}", ctx("load_alpha 应失败")),
        Some(v) => {
            let info = loaded.got.as_ref().expect("load_alpha 应成功");
            assert_eq!(
                info.width,
                v[0].as_u64().unwrap() as u32,
                "{}",
                ctx("load_alpha 宽")
            );
            assert_eq!(
                info.height,
                v[1].as_u64().unwrap() as u32,
                "{}",
                ctx("load_alpha 高")
            );
            assert_eq!(
                info.alpha.is_some(),
                v[2].as_bool().unwrap(),
                "{}",
                ctx("load_alpha alpha 是否存在")
            );
            if let Some(alpha) = &info.alpha {
                assert_eq!(
                    alpha,
                    &read_rgba(&dir.join(format!("{idx}.alpha.bin"))),
                    "{}",
                    ctx("load_alpha alpha 字节")
                );
            }
        }
    }
    let exp_png = e("load_alpha_png");
    match &loaded.png {
        imgio::PngAlpha::NotComputed => {
            assert_eq!(exp_png, "notimpl", "{}", ctx("load_alpha PNG 状态"))
        }
        imgio::PngAlpha::NoAlpha => assert!(exp_png.is_null(), "{}", ctx("load_alpha PNG 状态")),
        imgio::PngAlpha::Stats(st) => {
            let v = exp_png.as_array().expect("oracle 应给出统计三元组");
            assert_eq!(
                *st,
                (
                    v[0].as_u64().unwrap(),
                    v[1].as_u64().unwrap(),
                    v[2].as_u64().unwrap()
                ),
                "{}",
                ctx("load_alpha PNG 统计")
            );
        }
    }

    // decode_rgba：行列表展平后与 Python 的 RGBA 完全一致。
    let rgba = vrmio::decode_rgba(&data, vrmio::DEFAULT_MAX_PIXELS);
    match e("decode_rgba").as_array() {
        None => assert!(rgba.is_none(), "{}", ctx("decode_rgba 应失败")),
        Some(v) => {
            let (w, h, rows) = rgba.expect("decode_rgba 应成功");
            assert_eq!(
                w,
                v[0].as_u64().unwrap() as u32,
                "{}",
                ctx("decode_rgba 宽")
            );
            assert_eq!(
                h,
                v[1].as_u64().unwrap() as u32,
                "{}",
                ctx("decode_rgba 高")
            );
            assert_eq!(rows.len(), h as usize, "{}", ctx("decode_rgba 行数"));
            let flat: Vec<u8> = rows.iter().flatten().flat_map(|p| *p).collect();
            assert_eq!(
                flat,
                read_rgba(&dir.join(format!("{idx}.rgba.bin"))),
                "{}",
                ctx("decode_rgba 像素")
            );
        }
    }

    // 纯 PNG 解码（8 位非隔行）。
    if name.ends_with(".png") {
        let pure = imgio::decode_png_rgba_bytes(&data);
        match e("pure_png").as_array() {
            None => assert!(pure.is_none(), "{}", ctx("纯 PNG 解码应返回 None")),
            Some(v) => {
                let (w, h, pix) = pure.expect("纯 PNG 解码应成功");
                assert_eq!(
                    (w, h),
                    (v[0].as_u64().unwrap() as u32, v[1].as_u64().unwrap() as u32),
                    "{}",
                    ctx("纯 PNG 尺寸")
                );
                assert_eq!(
                    pix,
                    read_rgba(&dir.join(format!("{idx}.pure.rgba"))),
                    "{}",
                    ctx("纯 PNG 像素")
                );
            }
        }
    }

    // load_texture：mime 与像素。
    let (lt_data, lt_mime) = vrmio::load_texture(path);
    assert_eq!(
        lt_mime.map(str::to_string),
        e("load_texture_mime").as_str().map(str::to_string),
        "{}",
        ctx("load_texture mime")
    );
    let (w, h, rgba) = decode_rgba_with_image(&lt_data.expect("load_texture 应有数据"));
    let _ = (w, h);
    assert_eq!(
        rgba,
        read_rgba(&dir.join(format!("{idx}.lt.rgba"))),
        "{}",
        ctx("load_texture 像素")
    );

    // strip_alpha 与 strip_alpha_pure：状态与输出像素都应一致。
    let work = dir.join(format!("work_rust_{idx}"));
    fs::create_dir_all(&work).unwrap();
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
    let dst = work.join(format!("stripped.{ext}"));
    let r = imgio::strip_alpha(path, &dst);
    assert_eq!(
        r.as_str(),
        e("strip_alpha").as_str(),
        "{}",
        ctx("strip_alpha 状态")
    );
    // 原样拷贝（no_alpha）的输出文件与输入相同：BMP32 这类 Pillow 不认 alpha 的
    // 格式拷贝后仍保留第 4 字节，不能用 Pillow 再解码后比较 alpha。
    let copied = r.is_ok() && fs::read(&dst).unwrap() == data;
    if r.is_ok() && !copied {
        let (_, _, rgba) = decode_rgba_with_image(&fs::read(&dst).unwrap());
        assert_stripped_pixels_match(
            &rgba,
            &read_rgba(&dir.join(format!("{idx}.strip.rgba"))),
            &ctx("strip_alpha 像素"),
        );
    }
    let dst2 = work.join(format!("pure_strip.{ext}"));
    let r2 = imgio::strip_alpha_pure(path, &dst2);
    assert_eq!(
        r2.as_str(),
        e("strip_alpha_pure").as_str(),
        "{}",
        ctx("strip_alpha_pure 状态")
    );
    let copied2 = r2.is_ok() && fs::read(&dst2).unwrap() == data;
    if r2.is_ok() && !copied2 {
        let (_, _, rgba) = decode_rgba_with_image(&fs::read(&dst2).unwrap());
        assert_stripped_pixels_match(
            &rgba,
            &read_rgba(&dir.join(format!("{idx}.pure_strip.rgba"))),
            &ctx("strip_alpha_pure 像素"),
        );
    }

    // strip_alpha_bytes：mime、是否改动、PNG 输出像素。
    let mime_in = if data.starts_with(&imgio::PNG_MAGIC) {
        "image/png"
    } else if data.starts_with(&[0xFF, 0xD8, 0xFF]) {
        "image/jpeg"
    } else {
        "application/octet-stream"
    };
    let (out, mime_out) = imgio::strip_alpha_bytes(&data, mime_in);
    assert_eq!(
        mime_out,
        e("strip_bytes_mime").as_str().unwrap(),
        "{}",
        ctx("strip_alpha_bytes mime")
    );
    assert_eq!(
        out != data,
        e("strip_bytes_changed").as_bool().unwrap(),
        "{}",
        ctx("strip_alpha_bytes 是否改动")
    );
    assert_eq!(
        out.starts_with(&imgio::PNG_MAGIC),
        e("strip_bytes_png").as_bool().unwrap(),
        "{}",
        ctx("strip_alpha_bytes 是否 PNG")
    );
    if out.starts_with(&imgio::PNG_MAGIC) {
        let (_, _, rgba) = decode_rgba_with_image(&out);
        let expected = read_rgba(&dir.join(format!("{idx}.strip_bytes.rgba")));
        if out == data {
            // 本来就没有 alpha（例如灰度 / 真彩 PNG 的 tRNS 色键）：原样返回，
            // 像素（含 Pillow 保留的色键透明度）应与原图一致。
            assert_eq!(rgba, expected, "{}", ctx("strip_alpha_bytes 原样像素"));
        } else {
            assert_stripped_pixels_match(&rgba, &expected, &ctx("strip_alpha_bytes 像素"));
        }
    }
}

/// 去 alpha 的输出必须完全不透明，RGB 与 Python oracle 的输出逐字节一致。
///
/// Pillow 分支对带 tRNS 的调色板 PNG 执行 `convert("RGB").save("PNG")` 时会保留
/// 颜色键透明度，而纯 Python 分支不保留；Rust 统一按「真正去掉 alpha」处理，
/// 所以这里只比较 RGB，并断言 alpha 全为 255。
fn assert_stripped_pixels_match(got: &[u8], expected: &[u8], ctx: &str) {
    assert_eq!(got.len(), expected.len(), "{ctx} 长度不同");
    for (i, (g, e)) in got
        .chunks_exact(4)
        .zip(expected.chunks_exact(4))
        .enumerate()
    {
        assert_eq!(g[3], 255, "{ctx} 第 {i} 个像素仍未去 alpha");
        assert_eq!(&g[..3], &e[..3], "{ctx} 第 {i} 个像素 RGB 不同");
    }
}

/// 核对纯标准库的 BMP / TGA / DDS 解码与 Python 对应私有函数的结果。
fn check_pure_decoders_against_oracle(
    idx: usize,
    name: &str,
    path: &Path,
    dir: &Path,
    entry: &Value,
) {
    let data = fs::read(path).unwrap();
    let data_dir = dir;
    let check = |key: &str, got: Option<Vec<u8>>, what: &str| match entry
        .get(key)
        .and_then(Value::as_array)
    {
        None => assert!(got.is_none(), "{name} 的 {what} 应返回 None"),
        Some(size) => {
            let out = got.unwrap_or_else(|| panic!("{name} 的 {what} 不应返回 None"));
            let png = if out.starts_with(&imgio::PNG_MAGIC) {
                out
            } else {
                vrmio::decode_image(&out).expect("纯解码器应输出 PNG")
            };
            let (w, h, rgba) = decode_rgba_with_image(&png);
            assert_eq!(w, size[0].as_u64().unwrap() as u32, "{name} 的 {what} 宽度");
            assert_eq!(h, size[1].as_u64().unwrap() as u32, "{name} 的 {what} 高度");
            let exp = read_rgba(&data_dir.join(format!("{idx}.{key}.rgba")));
            if rgba != exp {
                let diff = rgba.iter().zip(exp.iter()).filter(|(a, b)| a != b).count();
                panic!("{name} 的 {what} 像素不同：{diff} 字节");
            }
        }
    };
    if data.starts_with(b"BM") {
        check("pure_bmp", vrmio::decode_bmp_pure(&data), "decode_bmp_pure");
    }
    if data.len() > 18 && matches!(data[2], 2 | 3 | 10 | 11) && matches!(data[1], 0 | 1) {
        check("pure_tga", vrmio::decode_tga_pure(&data), "decode_tga_pure");
    }
    if data.starts_with(b"DDS ") {
        check("pure_dds", vrmio::decode_dds_pure(&data), "decode_dds_pure");
    }
}

/// 生成合成贴图（PNG 各颜色类型 / 滤镜、BMP、TGA、DDS），再用 Python oracle 处理。
const SYNTHETIC_GENERATOR: &str = r#"
import io, json, os, struct, sys, zlib
sys.path.insert(0, '.')
from formats import imgio, vrmio
from PIL import Image

out = sys.argv[1]
names = []
def add(name, data):
    open(os.path.join(out, name), 'wb').write(data)
    names.append(name)

def rgba_rows(w, h, fn):
    rows = []
    for y in range(h):
        row = bytearray()
        for x in range(w):
            r, g, b, a = fn(x, y)
            row += bytes((r & 255, g & 255, b & 255, a & 255))
        rows.append(bytes(row))
    return rows

add('rgba_pyencode.png', vrmio.encode_png(64, 64, rgba_rows(64, 64, lambda x, y: (x * 3, y * 5, 200, [255, 0, 128, 50][(x // 8 + y // 8) % 4]))))
add('rgba_opaque.png', vrmio.encode_png(33, 17, rgba_rows(33, 17, lambda x, y: (x * 7, y * 11, (x + y) * 5, 255))))

src = Image.frombytes('RGBA', (37, 23), bytes((i * 17 + 3) % 256 for i in range(37 * 23 * 4)))
for name, im in (
    ('pil_rgba.png', src),
    ('pil_rgb.png', src.convert('RGB')),
    ('pil_l.png', src.convert('L')),
    ('pil_la.png', src.convert('LA')),
):
    p = os.path.join(out, name)
    im.save(p)
    names.append(name)
p = src.convert('P')
p.save(os.path.join(out, 'pil_p.png'))
names.append('pil_p.png')
p2 = p.copy()
p2.save(os.path.join(out, 'pil_p_trns.png'), transparency=0)
names.append('pil_p_trns.png')
src.convert('RGB').save(os.path.join(out, 'pil_rgb_trns.png'), transparency=(10, 20, 30))
names.append('pil_rgb_trns.png')
gray0 = src.convert('L').getpixel((0, 0))
src.convert('L').save(os.path.join(out, 'pil_l_trns.png'), transparency=gray0)
names.append('pil_l_trns.png')

def filter_row(prev, row, bpp, f):
    o = bytearray()
    for i, v in enumerate(row):
        a = row[i - bpp] if i >= bpp else 0
        b = prev[i] if prev is not None else 0
        c = prev[i - bpp] if prev is not None and i >= bpp else 0
        if f == 0:
            p = v
        elif f == 1:
            p = v - a
        elif f == 2:
            p = v - b
        elif f == 3:
            p = v - ((a + b) >> 1)
        else:
            pa = abs(b - c)
            pb = abs(a - c)
            pc = abs(a + b - 2 * c)
            pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
            p = v - pr
        o.append(p & 255)
    return bytes(o)

def encode_filtered_png(w, h, rows, color_type, ftypes):
    ch = {0: 1, 2: 3, 4: 2, 6: 4}[color_type]
    raw = bytearray()
    prev = None
    for y in range(h):
        f = ftypes[y % len(ftypes)]
        raw.append(f)
        raw += filter_row(prev, rows[y], ch, f)
        prev = rows[y]
    outb = bytearray(imgio.PNG_MAGIC)
    outb += imgio.png_chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, color_type, 0, 0, 0))
    outb += imgio.png_chunk(b'IDAT', zlib.compress(bytes(raw), 6))
    outb += imgio.png_chunk(b'IEND', b'')
    return bytes(outb)

rows = rgba_rows(17, 13, lambda x, y: (x * 13, y * 19, (x + y) * 7, [0, 255, 128, 42, 200][(x + y) % 5]))
add('filtered_rgba.png', encode_filtered_png(17, 13, rows, 6, [1, 2, 3, 4]))
gray_rows = [bytes((x * 9 + y * 7) % 256 for x in range(11)) for y in range(9)]
add('filtered_gray.png', encode_filtered_png(11, 9, gray_rows, 0, [2, 3, 4, 1]))

def make_bmp(w, h, enc, top_down):
    bpp = len(enc(0, 0))
    stride = ((w * bpp * 8 + 31) // 32) * 4
    rows = []
    for y in range(h):
        row = bytearray()
        for x in range(w):
            row += enc(x, y)
        row += b'\0' * (stride - len(row))
        rows.append(bytes(row))
    if not top_down:
        rows.reverse()
    px = b''.join(rows)
    hdr = struct.pack('<IiiHHIIiiII', 40, w, -h if top_down else h, 1, bpp * 8, 0, len(px), 0, 0, 0, 0)
    return b'BM' + struct.pack('<IHHI', 14 + len(hdr) + len(px), 0, 0, 14 + len(hdr)) + hdr + px

enc24 = lambda x, y: bytes(((x * 7 + y) % 256, (y * 11) % 256, (x * 3 + y * 5) % 256))
enc32 = lambda x, y: bytes(((x * 7 + y) % 256, (40 + y) % 256, (200 + x) % 256, (x * 13 + y * 7) % 256))
add('bmp24_bottom.bmp', make_bmp(13, 7, enc24, False))
add('bmp24_top.bmp', make_bmp(13, 7, enc24, True))
add('bmp32_bottom.bmp', make_bmp(13, 7, enc32, False))
add('bmp32_top.bmp', make_bmp(13, 7, enc32, True))

w, h = 13, 7
px = bytearray()
for y in range(h):
    for x in range(w):
        px += enc32(x, y)
hdr = struct.pack('<IiiHHIIiiII', 40, w, h, 1, 32, 3, len(px), 0, 0, 0, 0)
masks = struct.pack('<4I', 0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000)
off = 14 + len(hdr) + len(masks)
add('bmp32_bitfields.bmp', b'BM' + struct.pack('<IHHI', off + len(px), 0, 0, off) + hdr + masks + bytes(px))

im = Image.new('P', (19, 11))
im.putpalette(bytes(v for i in range(256) for v in (i, (i * 3) % 256, (i * 5) % 256)))
im.putdata([(x + y * 19) % 256 for y in range(11) for x in range(19)])
im.save(os.path.join(out, 'pil_p.bmp'))
names.append('pil_p.bmp')
src.convert('L').save(os.path.join(out, 'pil_l.bmp'))
names.append('pil_l.bmp')

def tga_uncompressed(w, h, depth, top, enc, img_type=2, id_bytes=b''):
    bpp = depth // 8
    rows = [b''.join(enc(x, y) for x in range(w)) for y in range(h)]
    order = rows if top else list(reversed(rows))
    hdr = bytearray(18)
    hdr[0] = len(id_bytes)
    hdr[2] = img_type
    struct.pack_into('<HH', hdr, 12, w, h)
    hdr[16] = depth
    hdr[17] = (0x20 if top else 0) | (0x08 if (img_type == 2 and depth == 32) else 0)
    return bytes(hdr) + id_bytes + b''.join(order)

def rle_packets(pixels, bpp):
    outb = bytearray()
    i = 0
    n = len(pixels)
    while i < n:
        j = i + 1
        while j < n and j - i < 128 and pixels[j] == pixels[i]:
            j += 1
        run = j - i
        if run >= 2:
            outb.append(0x80 | (run - 1))
            outb += pixels[i]
            i = j
        else:
            start = i
            i += 1
            while i < n and i - start < 128:
                if i + 1 < n and pixels[i] == pixels[i + 1]:
                    break
                i += 1
            cnt = i - start
            outb.append(cnt - 1)
            for k in range(start, i):
                outb += pixels[k]
    return bytes(outb)

def tga_rle(w, h, depth, top, enc, id_bytes=b''):
    rows = [[enc(x, y) for x in range(w)] for y in range(h)]
    order = rows if top else list(reversed(rows))
    pixels = [p for row in order for p in row]
    hdr = bytearray(18)
    hdr[0] = len(id_bytes)
    hdr[2] = 10
    struct.pack_into('<HH', hdr, 12, w, h)
    hdr[16] = depth
    hdr[17] = (0x20 if top else 0) | (0x08 if depth == 32 else 0)
    return bytes(hdr) + id_bytes + rle_packets(pixels, depth // 8)

enc_tga32 = lambda x, y: bytes(((x // 2 * 30) % 256, (y * 17) % 256, 80, 255 if (x + y) % 3 else 128))
enc_tga24 = lambda x, y: bytes(((x // 2 * 20 + y) % 256, (y * 9) % 256, (x * 14) % 256))
add('tga32_bottom.tga', tga_uncompressed(15, 9, 32, False, enc_tga32))
add('tga32_top.tga', tga_uncompressed(15, 9, 32, True, enc_tga32, id_bytes=b'abc'))
add('tga24_bottom.tga', tga_uncompressed(15, 9, 24, False, enc_tga24))
add('tga24_top.tga', tga_uncompressed(15, 9, 24, True, enc_tga24, id_bytes=b'xyz'))
add('tga32_rle_top.tga', tga_rle(15, 9, 32, True, enc_tga32))
add('tga24_rle_bottom.tga', tga_rle(15, 9, 24, False, enc_tga24, id_bytes=b'id'))

def tga_gray(w, h, top, rle):
    rows = [bytes((x * 9 + y * 5) % 256 for x in range(w)) for y in range(h)]
    order = rows if top else list(reversed(rows))
    hdr = bytearray(18)
    hdr[2] = 11 if rle else 3
    struct.pack_into('<HH', hdr, 12, w, h)
    hdr[16] = 8
    hdr[17] = 0x20 if top else 0
    if not rle:
        return bytes(hdr) + b''.join(order)
    pixels = [bytes([v]) for row in order for v in row]
    return bytes(hdr) + rle_packets(pixels, 1)

add('tga_gray.tga', tga_gray(11, 7, True, False))
add('tga_gray_rle.tga', tga_gray(11, 7, False, True))

def tga16(w, h, top):
    rows = []
    for y in range(h):
        row = bytearray()
        for x in range(w):
            b = (x * 5 + y) % 32
            g = (x + y * 7) % 32
            r = (x * 3 + y * 3) % 32
            a = (x + y) % 2
            v = b | (g << 5) | (r << 10) | (a << 15)
            row += v.to_bytes(2, 'little')
        rows.append(bytes(row))
    if not top:
        rows.reverse()
    hdr = bytearray(18)
    hdr[2] = 2
    struct.pack_into('<HH', hdr, 12, w, h)
    hdr[16] = 16
    hdr[17] = 0x20 if top else 0
    return bytes(hdr) + b''.join(rows)

add('tga16_top.tga', tga16(11, 7, True))

def tga16_gray(w, h, top):
    rows = []
    for y in range(h):
        row = bytearray()
        for x in range(w):
            l = (x * 17 + y * 11) % 256
            a = (x * 13 + y * 29) % 256
            row += bytes((l, a))
        rows.append(bytes(row))
    if not top:
        rows.reverse()
    hdr = bytearray(18)
    hdr[2] = 3
    struct.pack_into('<HH', hdr, 12, w, h)
    hdr[16] = 16
    hdr[17] = (0x20 if top else 0) | 0x08
    return bytes(hdr) + b''.join(rows)

add('tga16_gray.tga', tga16_gray(11, 7, True))

def dds_file(w, h, fourcc, rgb_bits, masks, data):
    hdr = bytearray(128)
    hdr[:4] = b'DDS '
    struct.pack_into('<I', hdr, 4, 124)
    struct.pack_into('<I', hdr, 8, 0x00081007)
    struct.pack_into('<I', hdr, 12, h)
    struct.pack_into('<I', hdr, 16, w)
    struct.pack_into('<I', hdr, 20, len(data))
    struct.pack_into('<I', hdr, 28, 1)
    struct.pack_into('<I', hdr, 76, 32)
    if fourcc != b'\0\0\0\0':
        pfflags = 0x4
    else:
        pfflags = 0x40 | (0x1 if masks[3] else 0)
    struct.pack_into('<I', hdr, 80, pfflags)
    hdr[84:88] = fourcc
    struct.pack_into('<I', hdr, 88, rgb_bits)
    struct.pack_into('<4I', hdr, 92, *masks)
    struct.pack_into('<I', hdr, 108, 0x1000)
    return bytes(hdr) + data

def dxt1_block(c0, c1, idxs):
    bits = sum((idxs[i] & 3) << (2 * i) for i in range(16))
    return struct.pack('<HHI', c0, c1, bits)

def dxt3_block(alpha_nibbles, c0, c1, idxs):
    ab = bytearray(8)
    for i, n in enumerate(alpha_nibbles):
        ab[i // 2] |= (n & 15) << (4 * (i % 2))
    bits = sum((idxs[i] & 3) << (2 * i) for i in range(16))
    return bytes(ab) + struct.pack('<HHI', c0, c1, bits)

def dxt5_block(a0, a1, aidxs, c0, c1, idxs):
    abits = sum((aidxs[i] & 7) << (3 * i) for i in range(16))
    bits = sum((idxs[i] & 3) << (2 * i) for i in range(16))
    return bytes((a0, a1)) + abits.to_bytes(6, 'little') + struct.pack('<HHI', c0, c1, bits)

idxs_a = [(i * 3) % 4 for i in range(16)]
idxs_b = [(i * 5) % 4 for i in range(16)]
idxs_t = [(i * 7) % 4 for i in range(16)]
idxs_r = [(i + i // 4) % 4 for i in range(16)]
dxt1_8x8 = (
    dxt1_block(0xF800, 0x001F, idxs_a)
    + dxt1_block(0x07E0, 0x001F, idxs_b)
    + dxt1_block(0x0000, 0xFFFF, idxs_t)
    + dxt1_block(0x001F, 0xF800, idxs_r)
)
add('dds_dxt1_8x8.dds', dds_file(8, 8, b'DXT1', 0, (0, 0, 0, 0), dxt1_8x8))
add('dds_dxt1_clip.dds', dds_file(5, 3, b'DXT1', 0, (0, 0, 0, 0), dxt1_block(0xF800, 0x001F, idxs_a) * 2))
add('dds_dxt3_clip.dds', dds_file(5, 3, b'DXT3', 0, (0, 0, 0, 0), dxt3_block([(i * 3) & 15 for i in range(16)], 0xF800, 0x001F, idxs_b) * 2))
dxt5_hi = dxt5_block(200, 50, [(i * 3) % 8 for i in range(16)], 0x07E0, 0x001F, idxs_b)
dxt5_lo = dxt5_block(20, 220, [(i * 5) % 8 for i in range(16)], 0xF800, 0x001F, idxs_a)
dxt5_8x8 = dxt5_hi + dxt5_lo + dxt5_lo + dxt5_hi
add('dds_dxt5_8x8.dds', dds_file(8, 8, b'DXT5', 0, (0, 0, 0, 0), dxt5_8x8))

bgra = bytearray()
for i in range(6):
    bgra += bytes(((i * 17) % 256, (i * 31) % 256, (i * 47) % 256, (i * 67) % 256))
add('dds_bgra32.dds', dds_file(3, 2, b'\0\0\0\0', 32, (0xFF0000, 0xFF00, 0xFF, 0xFF000000), bytes(bgra)))
bgr = bytearray()
for i in range(15):
    bgr += bytes(((i * 13) % 256, (i * 29) % 256, (i * 43) % 256))
add('dds_bgr24.dds', dds_file(5, 3, b'\0\0\0\0', 24, (0xFF0000, 0xFF00, 0xFF, 0), bytes(bgr)))
bitf = bytearray()
for i in range(12):
    v = ((i * 17) % 1024) << 20 | ((i * 31) % 1024) << 10 | ((i * 47) % 1024)
    bitf += v.to_bytes(4, 'little')
add('dds_bitfield.dds', dds_file(4, 3, b'\0\0\0\0', 32, (0x3FF00000, 0x000FFC00, 0x000003FF, 0), bytes(bitf)))

json.dump(names, sys.stdout, ensure_ascii=True)
"#;

#[test]
fn synthetic_images_match_python_oracle() {
    if !python_available() {
        eprintln!("跳过：py -3 不可用");
        return;
    }
    let dir = temp_dir("synthetic");
    let stdout = run_python(SYNTHETIC_GENERATOR, &[OsString::from(dir.as_os_str())]);
    let names: Vec<String> = serde_json::from_slice(&stdout).unwrap();
    assert!(names.len() > 20, "合成样本数量过少");
    let mut args: Vec<OsString> = vec![dir.clone().into_os_string()];
    for name in &names {
        args.push(dir.join(name).into_os_string());
    }
    run_python(DOCS_ORACLE, &args);
    let result: Value =
        serde_json::from_slice(&fs::read(dir.join("result.json")).unwrap()).unwrap();
    let result = result.as_array().unwrap();
    assert_eq!(result.len(), names.len());
    for (idx, (name, entry)) in names.iter().zip(result.iter()).enumerate() {
        let path = dir.join(name);
        check_asset_against_oracle(idx, name, &path, &dir, entry);
        check_pure_decoders_against_oracle(idx, name, &path, &dir, entry);
    }
    fs::remove_dir_all(&dir).unwrap();
}

/// 测试 PNG 编码往返（Python oracle 解码 Rust 写出的 PNG）。
const PNG_ENCODE_ORACLE: &str = r#"
import io, json, os, sys
sys.path.insert(0, '.')
from formats import imgio, vrmio
from PIL import Image
raw = open(sys.argv[1], 'rb').read()
out = sys.argv[2]
pure = imgio.decode_png_rgba_bytes(raw)
im = Image.open(io.BytesIO(raw)).convert('RGBA')
stats = vrmio.png_alpha_stats(raw)
entry = {
    'pure': None if pure is None else list(pure[:2]),
    'pil': list(im.size),
    'stats': None if stats is None else list(stats),
    'mode': Image.open(io.BytesIO(raw)).mode,
}
open(out, 'wb').write(im.tobytes())
json.dump(entry, sys.stdout, ensure_ascii=True)
"#;

#[test]
fn png_encode_roundtrip_matches_python_oracle() {
    let w = 23u32;
    let h = 17u32;
    let mut rows: Vec<Vec<u8>> = Vec::new();
    for y in 0..h {
        let mut row = Vec::with_capacity((w * 4) as usize);
        for x in 0..w {
            let a = [0u8, 255, 128, 42, 200, 10, 245][((x + y * 2) % 7) as usize];
            row.extend_from_slice(&[(x * 11) as u8, (y * 13) as u8, ((x + y) * 7) as u8, a]);
        }
        rows.push(row);
    }
    let png = vrmio::encode_png(w, h, &rows);
    let expected: Vec<u8> = rows.iter().flatten().copied().collect();
    assert!(png.starts_with(&imgio::PNG_MAGIC));
    let (dw, dh, decoded) = imgio::decode_png_rgba_bytes(&png).expect("纯 PNG 解码应成功");
    assert_eq!((dw, dh), (w, h));
    assert_eq!(decoded, expected);
    let img = image::load_from_memory(&png).unwrap().to_rgba8();
    assert_eq!((img.width(), img.height()), (w, h));
    assert_eq!(img.into_raw(), expected);
    assert_eq!(vrmio::png_from_rgba(w, h, &expected), png);
    // RGB 版本：像素与 alpha 全 255 的 RGBA 一致。
    let row_refs: Vec<&[u8]> = rows.iter().map(|r| r.as_slice()).collect();
    assert_eq!(vrmio::encode_png(w, h, &row_refs), png);
    let mut rgb_rows: Vec<Vec<u8>> = Vec::new();
    for r in &rows {
        let mut rr = Vec::new();
        for px in r.chunks_exact(4) {
            rr.extend_from_slice(&px[..3]);
        }
        rgb_rows.push(rr);
    }
    let rgb_png = vrmio::encode_png_rgb(w, h, &rgb_rows);
    let (_, _, rgb_as_rgba) = imgio::decode_png_rgba_bytes(&rgb_png).unwrap();
    assert_eq!(rgb_as_rgba.len(), expected.len());
    for (rgba, rgb) in rgb_as_rgba.chunks_exact(4).zip(expected.chunks_exact(4)) {
        assert_eq!(&rgba[..3], &rgb[..3]);
        assert_eq!(rgba[3], 255);
    }

    if !python_available() {
        eprintln!("跳过 Python 编码 oracle：py -3 不可用");
        return;
    }
    let dir = temp_dir("encode");
    let png_path = dir.join("encoded.png");
    let raw_path = dir.join("oracle.rgba");
    fs::write(&png_path, &png).unwrap();
    let stdout = run_python(
        PNG_ENCODE_ORACLE,
        &[png_path.into_os_string(), raw_path.clone().into_os_string()],
    );
    let entry: Value = serde_json::from_slice(&stdout).unwrap();
    assert_eq!(entry["mode"], "RGBA");
    let size = entry["pil"].as_array().unwrap();
    assert_eq!(
        (
            size[0].as_u64().unwrap() as u32,
            size[1].as_u64().unwrap() as u32
        ),
        (w, h)
    );
    let pure = entry["pure"].as_array().unwrap();
    assert_eq!(
        (
            pure[0].as_u64().unwrap() as u32,
            pure[1].as_u64().unwrap() as u32
        ),
        (w, h)
    );
    assert_eq!(fs::read(&raw_path).unwrap(), expected);
    let stats = entry["stats"].as_array().unwrap();
    let (n, t, m) = vrmio::png_alpha_stats(&png).unwrap();
    assert_eq!(
        (n, t, m),
        (
            stats[0].as_u64().unwrap(),
            stats[1].as_u64().unwrap(),
            stats[2].as_u64().unwrap()
        )
    );
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn png_chunk_unfilter_and_file_helpers() {
    // IEND 空 chunk 是固定的 PNG 尾部 12 字节。
    assert_eq!(
        imgio::png_chunk(b"IEND", &[]),
        vec![0, 0, 0, 0, b'I', b'E', b'N', b'D', 0xAE, 0x42, 0x60, 0x82]
    );
    let chunk = imgio::png_chunk(b"tEXt", b"hello");
    assert_eq!(&chunk[..4], &[0, 0, 0, 5]);
    assert_eq!(&chunk[4..8], b"tEXt");
    assert_eq!(&chunk[8..13], b"hello");

    // filter 1..4 的还原结果应与原行一致（逐带 bpp 的合成行，含回绕）。
    let width = 9usize;
    let bpp = 4usize;
    let prev: Vec<u8> = (0..width * bpp).map(|i| (i * 17 + 5) as u8).collect();
    let src: Vec<u8> = (0..width * bpp).map(|i| (i * 29 + 11) as u8).collect();
    let filters: Vec<Box<dyn Fn(&[u8], &[u8], usize) -> Vec<u8>>> = vec![
        Box::new(|row, _, _| row.to_vec()),
        Box::new(|row, _, bpp| {
            let mut out = vec![0u8; row.len()];
            for i in 0..row.len() {
                out[i] = row[i].wrapping_sub(if i >= bpp { row[i - bpp] } else { 0 });
            }
            out
        }),
        Box::new(|row, prev, _| {
            row.iter()
                .zip(prev)
                .map(|(a, b)| a.wrapping_sub(*b))
                .collect()
        }),
        Box::new(|row, prev, bpp| {
            let mut out = vec![0u8; row.len()];
            for i in 0..row.len() {
                let a = if i >= bpp { row[i - bpp] as u32 } else { 0 };
                out[i] = row[i].wrapping_sub(((a + prev[i] as u32) >> 1) as u8);
            }
            out
        }),
        Box::new(|row, prev, bpp| {
            let mut out = vec![0u8; row.len()];
            for i in 0..row.len() {
                let a = if i >= bpp { row[i - bpp] as i32 } else { 0 };
                let b = prev[i] as i32;
                let c = if i >= bpp { prev[i - bpp] as i32 } else { 0 };
                let pa = (b - c).abs();
                let pb = (a - c).abs();
                let pc = (a + b - 2 * c).abs();
                let pr = if pa <= pb && pa <= pc {
                    a
                } else if pb <= pc {
                    b
                } else {
                    c
                };
                out[i] = row[i].wrapping_sub(pr as u8);
            }
            out
        }),
    ];
    for (f, encode) in filters.iter().enumerate() {
        let mut line = encode(&src, &prev, bpp);
        imgio::png_unfilter(f as u8, &mut line, &prev, bpp);
        assert_eq!(line, src, "filter {f} 还原结果不同");
    }

    // save_image 按魔数选择扩展名。
    let dir = temp_dir("helpers");
    let p = vrmio::save_image(&[0u8; 4], dir.join("plain.bin")).unwrap();
    assert_eq!(p, dir.join("plain.bin"));
    let mut png_magic = imgio::PNG_MAGIC.to_vec();
    png_magic.push(0);
    let p = vrmio::save_image(&png_magic, dir.join("x.tga")).unwrap();
    assert_eq!(p, dir.join("x.png"));
    let p = vrmio::save_image(&[0xFF, 0xD8, 0xFF, 0], dir.join("x.png")).unwrap();
    assert_eq!(p, dir.join("x.jpg"));
    let mut webp = b"RIFFxxxxWEBP".to_vec();
    webp.push(0);
    let p = vrmio::save_image(&webp, dir.join("x.png")).unwrap();
    assert_eq!(p, dir.join("x.webp"));
    let p = vrmio::save_image(b"\xabKTX 20", dir.join("x.bin")).unwrap();
    assert_eq!(p, dir.join("x.ktx2"));
    assert!(dir.join("x.png").is_file());

    // copy_texture / strip_alpha_bytes 的基本分支。
    let w = 3u32;
    let h = 2u32;
    let rows = vec![
        vec![1u8, 2, 3, 0, 4, 5, 6, 128, 7, 8, 9, 255],
        vec![10u8, 11, 12, 64, 13, 14, 15, 255, 16, 17, 18, 250],
    ];
    let src_png = vrmio::encode_png(w, h, &rows);
    let src_path = dir.join("src.png");
    fs::write(&src_path, &src_png).unwrap();
    let copied = dir.join("copied.png");
    assert_eq!(
        imgio::copy_texture(&src_path, &copied, false).unwrap(),
        "copied"
    );
    assert_eq!(fs::read(&copied).unwrap(), src_png);
    let stripped = dir.join("stripped.png");
    assert_eq!(
        imgio::copy_texture(&src_path, &stripped, true).unwrap(),
        "stripped"
    );
    let (_, _, out) = imgio::decode_png_rgba(&stripped).unwrap();
    assert!(out.chunks_exact(4).all(|p| p[3] == 255));
    assert_eq!(&out[..3], &[1, 2, 3]);

    let (same, mime) = imgio::strip_alpha_bytes(&src_png, "image/jpeg");
    assert_eq!(
        (same.as_slice(), mime.as_str()),
        (src_png.as_slice(), "image/jpeg")
    );
    let (empty, mime) = imgio::strip_alpha_bytes(&[], "image/png");
    assert!(empty.is_empty() && mime == "image/png");
    let (jpg, mime) = vrmio::load_texture(dir.join("missing.png"));
    assert!(jpg.is_none() && mime.is_none());
    let too_big = vrmio::decode_rgba(&src_png, 5);
    assert!(too_big.is_none(), "超过 max_pixels 应返回 None");
    let ok = vrmio::decode_rgba(&src_png, 6).unwrap();
    assert_eq!((ok.0, ok.1), (w, h));
    assert_eq!(ok.2.len(), h as usize);
    assert_eq!(ok.2[0][0], [1, 2, 3, 0]);
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn texture_optimizer_resize_and_jpeg() {
    let w = 16u32;
    let h = 8u32;
    let mut rows: Vec<Vec<u8>> = Vec::new();
    for y in 0..h {
        let mut row = Vec::new();
        for x in 0..w {
            let n = (x * 31 + y * 47) % 251;
            row.extend_from_slice(&[n as u8, (n * 3 % 256) as u8, (n * 7 % 256) as u8, 255]);
        }
        rows.push(row);
    }
    let opaque_png = vrmio::encode_png(w, h, &rows);
    // 不缩放时若 JPEG 更大则原样返回；缩放时强制重新编码，结果应更小且尺寸受限。
    let mut opt = imgio::TextureOptimizer::new(8, false);
    assert!(opt.active());
    let out = opt.account(&opaque_png, opt.process(&opaque_png, "image/png"));
    assert_eq!(out.1, "image/png");
    let (nw, nh, _) = {
        let im = image::load_from_memory(&out.0).unwrap().to_rgba8();
        (im.width(), im.height(), ())
    };
    assert_eq!((nw, nh), (8, 4));
    assert_eq!(opt.changed, 1);
    assert_eq!(opt.before, opaque_png.len() as u64);
    assert_eq!(opt.after, out.0.len() as u64);
    assert!(opt.summary().unwrap().contains("最大边长 8"));

    // 透明贴图即使启用 jpeg 也保留 alpha，不转 JPEG。
    let mut alpha_rows = rows.clone();
    for (i, row) in alpha_rows.iter_mut().enumerate() {
        for (j, px) in row.chunks_exact_mut(4).enumerate() {
            if (i + j) % 3 == 0 {
                px[3] = 0;
            }
        }
    }
    let alpha_png = vrmio::encode_png(w, h, &alpha_rows);
    let mut opt_alpha = imgio::TextureOptimizer::new(8, true);
    let out_a = opt_alpha.account(&alpha_png, opt_alpha.process(&alpha_png, "image/png"));
    assert_eq!(out_a.1, "image/png");
    let im_a = image::load_from_memory(&out_a.0).unwrap().to_rgba8();
    assert_eq!((im_a.width(), im_a.height()), (8, 4));
    assert!(im_a.pixels().any(|p| p[3] < 255), "透明通道应保留");

    // 大一点的不透明图开 jpeg 后应变成 JPEG（或至少大小不会变大）。
    let mut big_rows: Vec<Vec<u8>> = Vec::new();
    let mut state = 0x1234_5678u32;
    for y in 0..64u32 {
        let mut row = Vec::new();
        for _x in 0..64u32 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            row.extend_from_slice(&[
                (state >> 24) as u8,
                (state >> 16) as u8,
                (state >> 8) as u8,
                255,
            ]);
        }
        let _ = y;
        big_rows.push(row);
    }
    let big_png = vrmio::encode_png(64, 64, &big_rows);
    let mut opt_jpeg = imgio::TextureOptimizer::new(0, true);
    let out_j = opt_jpeg.account(&big_png, opt_jpeg.process(&big_png, "image/png"));
    assert_eq!(out_j.1, "image/jpeg");
    assert!(out_j.0.starts_with(&[0xFF, 0xD8, 0xFF]));
    assert!(out_j.0.len() < big_png.len());
    assert!(opt_jpeg.summary().unwrap().contains("不透明转 JPEG"));
    // 反向：JPEG 输入在缩放且不透明时仍输出 JPEG。
    let jpeg_in = imgio::encode_jpeg_rgb(
        64,
        64,
        &big_rows
            .iter()
            .flatten()
            .copied()
            .collect::<Vec<u8>>()
            .chunks_exact(4)
            .flat_map(|p| [p[0], p[1], p[2]])
            .collect::<Vec<u8>>(),
        90,
    )
    .unwrap();
    let opt_j = imgio::TextureOptimizer::new(32, false);
    let out_j2 = opt_j.process(&jpeg_in, "image/jpeg");
    assert_eq!(out_j2.1, "image/jpeg");
    let j2 = image::load_from_memory(&out_j2.0).unwrap();
    assert_eq!((j2.width(), j2.height()), (32, 32));
}

/// TextureFinder 的 Python oracle 脚本。
const FINDER_ORACLE: &str = r#"
import json, os, sys
sys.path.insert(0, '.')
from formats import vrmio
root = sys.argv[1]
queries = json.loads(sys.argv[2])
finder = vrmio.TextureFinder(root)
out = []
for rel in queries:
    p, how = finder.find(rel)
    out.append([rel, None if p is None else os.path.relpath(p, root).replace('\\', '/'), how])
json.dump(out, sys.stdout, ensure_ascii=True)
"#;

#[test]
fn texture_finder_matches_python_oracle() {
    let dir = temp_dir("finder");
    for rel in [
        "tex/Body.PNG",
        "other/sub/body.png",
        "deep/face.tga",
        "x/a/eye.png",
        "y/eye.png",
    ] {
        let p = dir.join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, b"").unwrap();
    }
    let queries = vec![
        "tex\\Body.PNG",
        "C:\\Users\\作者\\Desktop\\tex\\body.png",
        "face.png",
        "a/eye.png",
        "eye.png",
        "missing.png",
        "tex/body.TGA",
        "Body.PNG",
        "deep/face.dds",
        "C:/Users/作者/Desktop/tex/body.png",
        "tex/body.png",
    ];
    let finder = vrmio::TextureFinder::new(&dir);
    if !python_available() {
        eprintln!("跳过 Python finder oracle：py -3 不可用");
        return;
    }
    let queries_json = serde_json::to_string(&queries).unwrap();
    let stdout = run_python(
        FINDER_ORACLE,
        &[dir.clone().into_os_string(), OsString::from(queries_json)],
    );
    let expected: Vec<(String, Option<String>, Option<String>)> =
        serde_json::from_slice(&stdout).unwrap();
    assert_eq!(expected.len(), queries.len());
    for (rel, exp_path, exp_how) in &expected {
        let (got_path, got_how) = finder.find(rel);
        let got_rel = got_path.map(|p| {
            p.strip_prefix(&dir)
                .unwrap_or(&p)
                .to_string_lossy()
                .replace('\\', "/")
        });
        assert_eq!(&got_rel, exp_path, "find({rel:?}) 路径不同");
        assert_eq!(
            got_how.map(str::to_string),
            *exp_how,
            "find({rel:?}) how 不同"
        );
    }
    // 空路径 / 只有空白返回 (None, None)。
    assert_eq!(finder.find("   "), (None, None));

    // 懒索引建立后可在多线程里同时 find。
    let shared = Arc::new(finder);
    let mut handles = Vec::new();
    for _ in 0..4 {
        let f = Arc::clone(&shared);
        let root = dir.clone();
        handles.push(std::thread::spawn(move || {
            let (p, how) = f.find("face.png");
            assert_eq!(how, Some("moved"));
            assert_eq!(p.unwrap(), root.join("deep").join("face.tga"));
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    // 深度限制：只允许 max_depth=0 时不会进入子目录索引，只能按文件名回退根目录。
    let shallow = vrmio::TextureFinder::with_limits(&dir, 20000, 0);
    assert_eq!(shallow.find("face.png"), (None, None));
    fs::remove_dir_all(&dir).unwrap();
}

/// 生成一张 JPEG 并让 Python 解码成 RGBA。
const JPEG_ORACLE: &str = r#"
import io, json, os, sys
sys.path.insert(0, '.')
from formats import vrmio
from PIL import Image

mode = sys.argv[1]
path = sys.argv[2]
if mode == 'gen':
    w, h = 37, 23
    im = Image.new('RGB', (w, h))
    im.putdata([((x * 13 + y * 7) % 256, (x * 5 + y * 17) % 256, (x * 3 + y * 11) % 256) for y in range(h) for x in range(w)])
    im.save(path, 'JPEG', quality=90, subsampling=0)
else:
    raw = open(path, 'rb').read()
    img = vrmio.decode_rgba(raw)
    w, h, rows = img
    open(sys.argv[3], 'wb').write(bytes(v for row in rows for px in row for v in px))
    json.dump([w, h], sys.stdout)
"#;

#[test]
fn jpeg_passthrough_and_decode_rgba_tolerance() {
    let dir = temp_dir("jpeg");
    let jpg_path = dir.join("sample.jpg");
    if python_available() {
        run_python(
            JPEG_ORACLE,
            &[OsString::from("gen"), jpg_path.clone().into_os_string()],
        );
    } else {
        // 没有 Python/Pillow 时用纯 Rust 编码一张 JPEG 继续测。
        let mut rgb = Vec::new();
        for y in 0..23u32 {
            for x in 0..37u32 {
                rgb.extend_from_slice(&[
                    ((x * 13 + y * 7) % 256) as u8,
                    ((x * 5 + y * 17) % 256) as u8,
                    ((x * 3 + y * 11) % 256) as u8,
                ]);
            }
        }
        fs::write(&jpg_path, imgio::encode_jpeg_rgb(37, 23, &rgb, 90).unwrap()).unwrap();
    }
    let data = fs::read(&jpg_path).unwrap();
    assert!(data.starts_with(&[0xFF, 0xD8, 0xFF]));
    // decode_image / load_texture 对 JPEG 直接透传。
    assert_eq!(vrmio::decode_image(&data).unwrap(), data);
    let (lt, mime) = vrmio::load_texture(&jpg_path);
    assert_eq!(lt.unwrap(), data);
    assert_eq!(mime, Some("image/jpeg"));
    // load_alpha 对 JPEG 返回像素尺寸、没有 alpha，PNG 统计未计算。
    let loaded = imgio::load_alpha(&jpg_path);
    let info = loaded.got.unwrap();
    assert_eq!((info.width, info.height), (37, 23));
    assert!(info.alpha.is_none());
    assert_eq!(loaded.png, imgio::PngAlpha::NotComputed);
    // strip_alpha 对 JPEG 视为无 alpha，原样拷贝；内存版按 mime 直接返回。
    let dst = dir.join("copy.jpg");
    assert_eq!(
        imgio::strip_alpha(&jpg_path, &dst),
        imgio::StripAlphaResult::NoAlpha
    );
    assert_eq!(fs::read(&dst).unwrap(), data);
    let (same, mime) = imgio::strip_alpha_bytes(&data, "image/jpeg");
    assert_eq!(
        (same.as_slice(), mime.as_str()),
        (data.as_slice(), "image/jpeg")
    );

    let (w, h, rows) = vrmio::decode_rgba(&data, vrmio::DEFAULT_MAX_PIXELS).unwrap();
    assert_eq!((w, h), (37, 23));
    let got: Vec<u8> = rows.iter().flatten().flat_map(|p| *p).collect();
    if python_available() {
        let raw_path = dir.join("oracle.rgba");
        let stdout = run_python(
            JPEG_ORACLE,
            &[
                OsString::from("decode"),
                jpg_path.clone().into_os_string(),
                raw_path.clone().into_os_string(),
            ],
        );
        let size: Vec<u32> = serde_json::from_slice(&stdout).unwrap();
        assert_eq!((size[0], size[1]), (w, h));
        let expected = fs::read(&raw_path).unwrap();
        assert_eq!(expected.len(), got.len());
        // Pillow（libjpeg）与 image（zune-jpeg）的 JPEG IDCT / 颜色舍入可能差几级；
        // 这里记录差异，要求平均误差很小、单通道最大误差受控（不做逐字节相等）。
        let mut sum = 0u64;
        let mut max_diff = 0u8;
        for (a, b) in got.iter().zip(expected.iter()) {
            let d = a.abs_diff(*b);
            sum += d as u64;
            max_diff = max_diff.max(d);
        }
        let mean = sum as f64 / got.len() as f64;
        eprintln!("JPEG 解码对照：平均绝对误差 {mean:.3}，最大误差 {max_diff}");
        assert!(mean < 2.0, "JPEG 平均误差过大：{mean}");
        assert!(max_diff <= 24, "JPEG 单通道最大误差过大：{max_diff}");
    }
    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn malformed_images_fail_gracefully() {
    // 截断的 PNG 仍按 decode_image 的透传规则返回原字节，纯解码与统计返回 None。
    let mut truncated_png = imgio::PNG_MAGIC.to_vec();
    truncated_png.extend_from_slice(&[0u8; 16]);
    assert_eq!(vrmio::decode_image(&truncated_png).unwrap(), truncated_png);
    assert!(imgio::decode_png_rgba_bytes(&truncated_png).is_none());
    assert!(vrmio::png_alpha_stats(&truncated_png).is_none());
    assert!(vrmio::decode_rgba(&truncated_png, vrmio::DEFAULT_MAX_PIXELS).is_none());

    // 超大尺寸的 BMP / TGA / DDS 文件头配极小数据：不能 panic，也不能巨量分配。
    let mut bad_bmp = vec![0u8; 54];
    bad_bmp[..2].copy_from_slice(b"BM");
    bad_bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
    bad_bmp[14..18].copy_from_slice(&40u32.to_le_bytes());
    bad_bmp[18..22].copy_from_slice(&i32::MAX.to_le_bytes());
    bad_bmp[22..26].copy_from_slice(&i32::MAX.to_le_bytes());
    bad_bmp[28..30].copy_from_slice(&32u16.to_le_bytes());
    assert!(vrmio::decode_bmp_pure(&bad_bmp).is_none());
    assert!(vrmio::decode_image(&bad_bmp).is_none());
    assert!(vrmio::decode_rgba(&bad_bmp, vrmio::DEFAULT_MAX_PIXELS).is_none());

    let mut bad_tga = vec![0u8; 18];
    bad_tga[2] = 10;
    bad_tga[12..14].copy_from_slice(&u16::MAX.to_le_bytes());
    bad_tga[14..16].copy_from_slice(&u16::MAX.to_le_bytes());
    bad_tga[16] = 32;
    assert!(vrmio::decode_tga_pure(&bad_tga).is_none());
    assert!(vrmio::decode_image(&bad_tga).is_none());
    assert!(vrmio::decode_rgba(&bad_tga, vrmio::DEFAULT_MAX_PIXELS).is_none());

    let mut bad_dds = vec![0u8; 128];
    bad_dds[..4].copy_from_slice(b"DDS ");
    bad_dds[12..16].copy_from_slice(&16384u32.to_le_bytes());
    bad_dds[16..20].copy_from_slice(&16384u32.to_le_bytes());
    bad_dds[84..88].copy_from_slice(b"DXT1");
    assert!(vrmio::decode_dds_pure(&bad_dds).is_none());
    assert!(vrmio::decode_image(&bad_dds).is_none());
    assert!(vrmio::decode_rgba(&bad_dds, vrmio::DEFAULT_MAX_PIXELS).is_none());

    assert!(vrmio::decode_image(&[]).is_none());
    assert!(vrmio::decode_rgba(&[], vrmio::DEFAULT_MAX_PIXELS).is_none());
    assert!(vrmio::decode_image(b"not an image").is_none());
    let dir = temp_dir("malformed");
    let bad_path = dir.join("bad.png");
    fs::write(&bad_path, &truncated_png).unwrap();
    let loaded = imgio::load_alpha(&bad_path);
    assert!(loaded.got.is_none());
    assert_eq!(loaded.png, imgio::PngAlpha::NotComputed);
    let dst = dir.join("out.png");
    assert_eq!(
        imgio::strip_alpha(&bad_path, &dst),
        imgio::StripAlphaResult::Failed
    );
    assert_eq!(
        imgio::strip_alpha_pure(&bad_path, &dst),
        imgio::StripAlphaResult::NoAlpha
    );
    fs::remove_dir_all(&dir).unwrap();
}
