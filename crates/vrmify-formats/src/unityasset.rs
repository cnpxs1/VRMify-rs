//! Unity 工程 / 解开的 unitypackage 里的材质 → 底色贴图。
//!
//! 移植自 `formats/unityasset.py`。Unity 导出的 FBX 常常不带贴图文件名，贴图
//! 是在 Unity 的材质（`.mat`，YAML 文本）里按 GUID 指定的；GUID 又写在贴图旁边
//! 的 `.meta` 里。本模块把两边对起来：材质名 → 贴图路径。
//!
//! 新旧两种 `.mat` 序列化格式（Unity 5+ 与 Unity 4.x）都认；二进制序列化的
//! `.mat` 跳过。Python 版用正则实现的几处文本匹配在这里用手写扫描实现，行为
//! 保持一致。

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

/// 作为贴图识别的图片扩展名（小写）。
pub const IMAGE_EXT: [&str; 9] = [
    ".png", ".tga", ".jpg", ".jpeg", ".bmp", ".dds", ".psd", ".tif", ".tiff",
];

/// 当底色用的槽位，按优先级从高到低。
pub const MAIN_SLOTS: [&str; 11] = [
    "_maintex",
    "_main_texture",
    "_basemap",
    "_basecolormap",
    "_basetexture",
    "_albedo",
    "_albedomap",
    "_diffuse",
    "_diffusemap",
    "_colortex",
    "_tex",
];

/// 名字里带这些词的一般不是底色贴图。
pub const NOT_MAIN: [&str; 19] = [
    "normal",
    "bump",
    "spec",
    "metal",
    "rough",
    "occlusion",
    "emission",
    "emissive",
    "mask",
    "matcap",
    "sphere",
    "ramp",
    "shade",
    "outline",
    "rim",
    "detail",
    "parallax",
    "height",
    "noise",
];

/// `IMAGE_EXT` 里是否有这个文件名后缀（大小写不敏感）。
pub fn has_image_ext(name: &str) -> bool {
    let low = name.to_lowercase();
    IMAGE_EXT.iter().any(|e| low.ends_with(e))
}

fn abs_path(p: &Path) -> PathBuf {
    std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf())
}

/// Python `os.path.normcase` 的近似实现（Windows 下小写并把 `/` 换成 `\`）。
fn normcase_string(s: &str) -> String {
    if cfg!(windows) {
        s.replace('/', "\\").to_lowercase()
    } else {
        s.to_string()
    }
}

/// Unity 资源的根：往上找 `Assets` 文件夹；没有（解开的 unitypackage 去掉了
/// `Assets/`）时，只要上一层还像 Unity 资源文件夹（有 `.meta` 文件）就继续往
/// 上，最后至少往上两层。对应 Python `find_root`。
pub fn find_root(start: impl AsRef<Path>) -> PathBuf {
    const MAX_UP: usize = 8;
    let start_abs = abs_path(start.as_ref());
    let mut d = start_abs.clone();
    for _ in 0..MAX_UP {
        if d.file_name()
            .map(|s| s.to_string_lossy().to_lowercase() == "assets")
            .unwrap_or(false)
        {
            return d;
        }
        match d.parent() {
            Some(p) if p != d.as_path() => d = p.to_path_buf(),
            _ => break,
        }
    }
    d = start_abs;
    for k in 0..MAX_UP {
        let parent = match d.parent() {
            Some(p) if p != d.as_path() => p.to_path_buf(),
            _ => break,
        };
        let unityish = fs::read_dir(&parent)
            .map(|rd| {
                rd.flatten().any(|ent| {
                    ent.file_name()
                        .to_string_lossy()
                        .to_lowercase()
                        .ends_with(".meta")
                })
            })
            .unwrap_or(false);
        if !unityish && k >= 2 {
            break;
        }
        d = parent;
    }
    d
}

/// 排除的目录名（小写）。
fn excluded_dir(name: &str) -> bool {
    matches!(
        name.to_lowercase().as_str(),
        "library" | "temp" | "obj" | ".git" | "node_modules"
    )
}

fn walk_into(
    dir: &Path,
    limit: usize,
    count: &mut usize,
    out: &mut Vec<(PathBuf, String)>,
) -> bool {
    let rd = match fs::read_dir(dir) {
        Ok(r) => r,
        Err(_) => return false,
    };
    let mut dirs: Vec<PathBuf> = Vec::new();
    for ent in rd.flatten() {
        let path = ent.path();
        let name = ent.file_name().to_string_lossy().into_owned();
        let is_dir = ent.file_type().map(|t| t.is_dir()).unwrap_or(false);
        if is_dir {
            if !excluded_dir(&name) {
                dirs.push(path);
            }
            continue;
        }
        *count += 1;
        if *count > limit {
            return true;
        }
        out.push((dir.to_path_buf(), name));
    }
    for sub in dirs {
        if walk_into(&sub, limit, count, out) {
            return true;
        }
    }
    false
}

/// 目录遍历（与 Python `_walk` 一样跳过 Library / Temp / obj 等目录，并有文件
/// 数量上限）。
fn walk_files(root: &Path, limit: usize) -> Vec<(PathBuf, String)> {
    let mut out = Vec::new();
    let mut count = 0usize;
    walk_into(root, limit, &mut count, &mut out);
    out
}

/// 在文本里找 `guid:` 后面的 32 位十六进制 GUID（小写）。对应 `_GUID` 正则。
fn find_guid(text: &str) -> Option<String> {
    let mut from = 0usize;
    while let Some(rel) = text[from..].find("guid:") {
        let after_colon = from + rel + 5;
        let rest = &text[after_colon..];
        let mut skip = 0usize;
        for ch in rest.chars() {
            if ch.is_whitespace() {
                skip += ch.len_utf8();
            } else {
                break;
            }
        }
        let after = &rest[skip..];
        let hex: String = after.chars().take(32).collect();
        if hex.len() == 32 && hex.chars().all(|c| c.is_ascii_hexdigit()) {
            return Some(hex.to_ascii_lowercase());
        }
        from = after_colon;
        if from >= text.len() {
            break;
        }
    }
    None
}

/// 返回 `[A-Za-z_][\w]*` 前缀的长度（字节数），没有返回 0。
fn ident_prefix_len(s: &str) -> usize {
    let mut it = s.char_indices();
    let Some((_, c0)) = it.next() else {
        return 0;
    };
    if !(c0.is_ascii_alphabetic() || c0 == '_') {
        return 0;
    }
    let mut len = c0.len_utf8();
    for (i, c) in it {
        if c.is_alphanumeric() || c == '_' {
            len = i + c.len_utf8();
        } else {
            break;
        }
    }
    len
}

/// `m_TexEnvs:` 块里的槽位标记 → [(槽位名, guid)]，按出现顺序。
///
/// 对应 Python `_slots` 的正则扫描：Unity 5+ 的 `- _MainTex:` 与 Unity 4 的
/// `name: _MainTex` 两种写法都收集。
pub fn slots(text: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let Some(i) = text.find("m_TexEnvs:") else {
        return out;
    };
    let mut end = text.len();
    for key in ["m_Floats:", "m_Ints:", "m_Colors:"] {
        if let Some(off) = text[i..].find(key) {
            let j = i + off;
            if j > 0 && j < end {
                end = j;
            }
        }
    }
    let block = &text[i..end];
    let mut marks: Vec<(usize, String)> = Vec::new();
    let mut off = 0usize;
    for line in block.split_inclusive('\n') {
        let raw = line.trim_end_matches(['\r', '\n']);
        let t = raw.trim();
        if let Some(rest) = t.strip_prefix('-') {
            let rest = rest.trim_start();
            if let Some(colon) = rest.find(':') {
                let name = &rest[..colon];
                let after = &rest[colon + 1..];
                if !name.is_empty()
                    && ident_prefix_len(name) == name.len()
                    && after.trim().is_empty()
                {
                    marks.push((off, name.to_string()));
                }
            }
        }
        if let Some(rest) = t.strip_prefix("name:") {
            let rest = rest.trim_start();
            let nlen = ident_prefix_len(rest);
            if nlen > 0 {
                let name = &rest[..nlen];
                let after = &rest[nlen..];
                if after.trim().is_empty() {
                    marks.push((off, name.to_string()));
                }
            }
        }
        off += line.len();
    }
    marks.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    for k in 0..marks.len() {
        let pos = marks[k].0;
        let seg_end = if k + 1 < marks.len() {
            marks[k + 1].0
        } else {
            block.len()
        };
        if pos > seg_end || seg_end > block.len() {
            continue;
        }
        let seg = &block[pos..seg_end];
        if let Some(g) = texture_guid_in(seg) {
            out.push((marks[k].1.clone(), g));
        }
    }
    out
}

/// 在一个槽位片段里找 `m_Texture:\s*\{[^}]*\}` 并抽出其中的 GUID。
fn texture_guid_in(seg: &str) -> Option<String> {
    let mut from = 0usize;
    while let Some(rel) = seg[from..].find("m_Texture:") {
        let start = from + rel;
        let after = &seg[start + 10..];
        let mut skip = 0usize;
        for ch in after.chars() {
            if ch.is_whitespace() {
                skip += ch.len_utf8();
            } else {
                break;
            }
        }
        let rest = &after[skip..];
        if let Some(inner) = rest.strip_prefix('{') {
            if let Some(close) = inner.find('}') {
                let group = &rest[..1 + close + 1];
                if let Some(g) = find_guid(group) {
                    return Some(g);
                }
            }
        }
        from = start + 10;
        if from >= seg.len() {
            break;
        }
    }
    None
}

/// 按优先级从槽位里选底色贴图的 GUID（对应 Python `_main_guid`）。
pub fn main_guid(slots: &[(String, String)]) -> Option<String> {
    if slots.is_empty() {
        return None;
    }
    let mut by: HashMap<String, String> = HashMap::new();
    for (n, g) in slots {
        by.insert(n.to_lowercase(), g.clone());
    }
    for s in MAIN_SLOTS {
        if let Some(g) = by.get(s) {
            return Some(g.clone());
        }
    }
    for (n, g) in slots {
        let low = n.to_lowercase();
        if !NOT_MAIN.iter().any(|k| low.contains(k)) {
            return Some(g.clone());
        }
    }
    None
}

/// 取 `.mat` 文本里的 `m_Name:` 值（对应 `_NAME` 正则）。
fn find_m_name(text: &str) -> Option<String> {
    for line in text.split('\n') {
        let t = line.trim_start();
        if let Some(rest) = t.strip_prefix("m_Name:") {
            let v = rest.trim();
            return Some(v.trim_matches('"').to_string());
        }
    }
    None
}

fn path_stem(p: &Path) -> String {
    p.file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn rank_of_chain(mat_path: &Path, chain: &[String]) -> usize {
    let abs = abs_path(mat_path);
    let md = normcase_string(
        &abs.parent()
            .unwrap_or_else(|| Path::new(""))
            .to_string_lossy(),
    );
    for (k, a) in chain.iter().enumerate() {
        if md == *a || md == normcase_string(&Path::new(a).join("materials").to_string_lossy()) {
            return k;
        }
    }
    1000
}

/// 扫描 Unity 资源：返回 `{材质名: 底色贴图绝对路径}`。
///
/// `start` 是 FBX 所在文件夹。找不到 Unity 资源时返回空表。限制扫描的文件数
/// 与 Python 版默认一致（50000）。
pub fn material_textures(start: impl AsRef<Path>) -> HashMap<String, PathBuf> {
    material_textures_with_limit(start, 50000)
}

/// 与 [`material_textures`] 相同，但可以指定扫描文件数上限。
pub fn material_textures_with_limit(
    start: impl AsRef<Path>,
    limit: usize,
) -> HashMap<String, PathBuf> {
    let start = start.as_ref();
    let root = find_root(start);
    let mut guid_path: HashMap<String, PathBuf> = HashMap::new();
    let mut mats: Vec<PathBuf> = Vec::new();
    for (d, f) in walk_files(&root, limit) {
        let low = f.to_lowercase();
        if low.ends_with(".meta") {
            let asset = &f[..f.len() - 5];
            if has_image_ext(asset) {
                let meta_path = d.join(&f);
                let data = match fs::read(&meta_path) {
                    Ok(b) => b,
                    Err(_) => continue,
                };
                let upto = data.len().min(2000);
                let text = String::from_utf8_lossy(&data[..upto]);
                if let Some(g) = find_guid(&text) {
                    let asset_path = d.join(asset);
                    if asset_path.is_file() {
                        guid_path.insert(g, asset_path);
                    }
                }
            }
        } else if low.ends_with(".mat") {
            mats.push(d.join(&f));
        }
    }
    if mats.is_empty() || guid_path.is_empty() {
        return HashMap::new();
    }
    // 同名材质可能有好几份：按 Unity 导入 FBX 时的查找顺序（Recursive-Up）挑。
    let start_abs = abs_path(start);
    let mut chain: Vec<String> = Vec::new();
    let mut cur = PathBuf::from(normcase_string(&start_abs.to_string_lossy()));
    loop {
        chain.push(cur.to_string_lossy().into_owned());
        let base_low = cur
            .file_name()
            .map(|s| s.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        let is_root = match cur.parent() {
            Some(p) => p == cur.as_path(),
            None => true,
        };
        if base_low == "assets" || is_root {
            break;
        }
        cur = cur.parent().unwrap().to_path_buf();
    }

    let mut best: HashMap<String, (usize, PathBuf)> = HashMap::new();
    for p in &mats {
        let raw = match fs::read(p) {
            Ok(b) => b,
            Err(_) => continue,
        };
        let raw = &raw[..raw.len().min(200000)];
        if !raw.starts_with(b"%YAML") {
            continue; // 二进制序列化的材质
        }
        let text = String::from_utf8_lossy(raw);
        let stem = path_stem(p);
        let name = find_m_name(&text).unwrap_or_else(|| stem.clone());
        let Some(g) = main_guid(&slots(&text)) else {
            continue;
        };
        let Some(gp) = guid_path.get(&g) else {
            continue;
        };
        let r = rank_of_chain(p, &chain);
        for key in [name, stem] {
            match best.get(&key) {
                Some((br, _)) if *br <= r => {}
                _ => {
                    best.insert(key, (r, gp.clone()));
                }
            }
        }
    }
    best.into_iter().map(|(k, (_, v))| (k, v)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "vrmify_rs_unityasset_{}_{}",
            tag,
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    const MAT_U5: &str = "%YAML 1.1\nMaterial:\n  m_Name: mat_Body\n  m_SavedProperties:\n    m_TexEnvs:\n    - _BumpMap:\n        m_Texture: {fileID: 2800000, guid: bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb, type: 3}\n    - _MainTex:\n        m_Texture: {fileID: 2800000, guid: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa, type: 3}\n    m_Floats: []\n";
    const MAT_U4: &str = "%YAML 1.1\nMaterial:\n  m_Name: mat_Hair\n  m_SavedProperties:\n    m_TexEnvs:\n      data:\n        first:\n          name: _MainTex\n        second:\n          m_Texture: {fileID: 0}\n      data:\n        first:\n          name: _Main_Texture\n        second:\n          m_Texture: {fileID: 2800000, guid: cccccccccccccccccccccccccccccccc, type: 3}\n    m_Floats:\n      data:\n        first:\n          name: _Cutoff\n";

    #[test]
    fn slots_and_main_guid_match_python() {
        let s = slots(MAT_U5);
        assert_eq!(s.len(), 2);
        assert_eq!(main_guid(&s).unwrap(), "a".repeat(32));
        let s4 = slots(MAT_U4);
        assert_eq!(s4.len(), 1);
        assert_eq!(main_guid(&s4).unwrap(), "c".repeat(32));
    }

    #[test]
    fn lookup_and_root_match_python_test() {
        let tmp = temp_dir("lookup");
        let a = tmp.join("Assets");
        for sub in [
            "Chara/Models",
            "Chara/Materials",
            "Chara/Textures",
            "Other/Materials",
        ] {
            fs::create_dir_all(a.join(sub)).unwrap();
        }
        let tex = |name: &str, guid: &str| {
            let p = a.join("Chara/Textures").join(name);
            fs::write(&p, b"x").unwrap();
            fs::write(
                a.join("Chara/Textures").join(format!("{name}.meta")),
                format!("fileFormatVersion: 2\nguid: {guid}\n"),
            )
            .unwrap();
        };
        tex("tex_body.tga", &"a".repeat(32));
        tex("tex_hair.png", &"c".repeat(32));
        fs::write(a.join("Chara/Materials/mat_Body.mat"), MAT_U5).unwrap();
        fs::write(a.join("Chara/Materials/mat_Hair.mat"), MAT_U4).unwrap();
        // 另一个同名材质（其他文件夹）应排在同一条查找链之后。
        fs::write(
            a.join("Other/Materials/mat_Body.mat"),
            MAT_U5.replace(&"a".repeat(32), &"d".repeat(32)),
        )
        .unwrap();
        let models = a.join("Chara/Models");
        let m = material_textures(&models);
        assert_eq!(
            m.get("mat_Body").and_then(|p| p.file_name()).unwrap(),
            "tex_body.tga"
        );
        assert_eq!(
            m.get("mat_Hair").and_then(|p| p.file_name()).unwrap(),
            "tex_hair.png"
        );
        assert_eq!(find_root(&models).file_name().unwrap(), "Assets");
        let _ = fs::remove_dir_all(&tmp);
    }
}
