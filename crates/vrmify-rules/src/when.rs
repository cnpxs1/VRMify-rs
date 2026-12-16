//! 规则条件指纹 `when` 的匹配。
//!
//! 只读取模型里与命名/注释相关的字段：
//!
//! * `Model.name`、`Model.name_en`、`Model.comment`、`Model.comment_en`；
//! * `Model.bones[*].name/name_en`；
//! * `Model.materials[*].name/name_en`；
//! * `Model.morphs[*].name/name_en`。
//!
//! 与 Python `matches_when` 一致，不读取顶点、权重、刚体等其他字段。
//! 所有正则都按忽略大小写匹配，`*_re` 为任意位置搜索，`*_all` 要求模型
//! 名称集合（原始名与英文名去首尾空白后小写）包含列出的每一项。
//! 可选的 `path` 仅用其文件名部分匹配 `file_re`。

use std::collections::HashSet;

use serde_json::Value;
use vrmify_formats::model::Model;

use crate::pattern::Pattern;
use crate::util::py_truthy;

/// 判定条件指纹 `when` 是否匹配当前模型（全部指定条件按 AND 组合）。
///
/// `when` 为 `None`、`null` 或空对象时总是返回 `true`。`model` 为 `None`
/// 对应 Python 中模型字典为假值的情形：此时只有 `file_re` 可以单独决定
/// 是否命中；若还设置了任何依赖模型的键则返回 `false`。
pub fn matches_when(when: Option<&Value>, model: Option<&Model>, path: Option<&str>) -> bool {
    let Some(when) = when else {
        return true;
    };
    let Some(wmap) = when.as_object() else {
        // 与 Python 的 `if not when: return True` 对齐：非对象且为假值视为无条件。
        return !py_truthy(when);
    };
    if wmap.is_empty() {
        return true;
    }

    // ---- file_re 先判定：它只依赖路径，不需要模型。
    if let Some(v) = wmap.get("file_re") {
        if py_truthy(v) {
            let Some(path) = path else {
                return false;
            };
            if path.is_empty() {
                return false;
            }
            let Some(pat) = compile_truthy_ci(v) else {
                return false;
            };
            if !pat.search(&basename_of_path(path)) {
                return false;
            }
        }
    }

    let Some(model) = model else {
        // Python: 模型为假值时，只要没有依赖模型的非空条件就通过。
        const MODEL_KEYS: [&str; 7] = [
            "bone_re",
            "mat_re",
            "morph_re",
            "comment_re",
            "name_re",
            "mat_all",
            "bone_all",
        ];
        return !MODEL_KEYS
            .iter()
            .any(|k| wmap.get(*k).map(py_truthy).unwrap_or(false));
    };

    if let Some(v) = wmap.get("bone_re") {
        if py_truthy(v) {
            let Some(pat) = compile_truthy_ci(v) else {
                return false;
            };
            let hit = model
                .bones
                .iter()
                .any(|b| pat.search(&b.name) || pat.search(&b.name_en));
            if !hit {
                return false;
            }
        }
    }

    if let Some(v) = wmap.get("bone_all") {
        if py_truthy(v) {
            let Some(required) = v.as_array() else {
                return false;
            };
            if required.is_empty() {
                // 空列表在 Python 中是假值，不会进入该分支；这里仅为防御。
            } else {
                let mut have: HashSet<String> = HashSet::new();
                for b in &model.bones {
                    for name in [&b.name, &b.name_en] {
                        let s = name.trim().to_lowercase();
                        if !s.is_empty() {
                            have.insert(s);
                        }
                    }
                }
                let ok = required.iter().all(|x| {
                    x.as_str()
                        .map(|s| have.contains(&s.trim().to_lowercase()))
                        .unwrap_or(false)
                });
                if !ok {
                    return false;
                }
            }
        }
    }

    if let Some(v) = wmap.get("mat_re") {
        if py_truthy(v) {
            let Some(pat) = compile_truthy_ci(v) else {
                return false;
            };
            let hit = model
                .materials
                .iter()
                .any(|m| pat.search(&m.name) || pat.search(&m.name_en));
            if !hit {
                return false;
            }
        }
    }

    if let Some(v) = wmap.get("mat_all") {
        if py_truthy(v) {
            let Some(required) = v.as_array() else {
                return false;
            };
            let mut have: HashSet<String> = HashSet::new();
            for m in &model.materials {
                for name in [&m.name, &m.name_en] {
                    let s = name.trim().to_lowercase();
                    if !s.is_empty() {
                        have.insert(s);
                    }
                }
            }
            let ok = required.iter().all(|x| {
                x.as_str()
                    .map(|s| have.contains(&s.trim().to_lowercase()))
                    .unwrap_or(false)
            });
            if !ok {
                return false;
            }
        }
    }

    if let Some(v) = wmap.get("morph_re") {
        if py_truthy(v) {
            let Some(pat) = compile_truthy_ci(v) else {
                return false;
            };
            let hit = model
                .morphs
                .iter()
                .any(|m| pat.search(&m.name) || pat.search(&m.name_en));
            if !hit {
                return false;
            }
        }
    }

    if let Some(v) = wmap.get("comment_re") {
        if py_truthy(v) {
            let Some(pat) = compile_truthy_ci(v) else {
                return false;
            };
            let text = format!("{}\n{}", model.comment, model.comment_en);
            if !pat.search(&text) {
                return false;
            }
        }
    }

    if let Some(v) = wmap.get("name_re") {
        if py_truthy(v) {
            let Some(pat) = compile_truthy_ci(v) else {
                return false;
            };
            let text = format!("{}\n{}", model.name, model.name_en);
            if !pat.search(&text) {
                return false;
            }
        }
    }

    true
}

/// 对应 `when.get(k)`: 存在且为真值时才编译；不存在、`null`、空串返回 `None`。
fn compile_truthy_ci(v: &Value) -> Option<Pattern> {
    if !py_truthy(v) {
        return None;
    }
    let source = v.as_str()?;
    // 非法正则直接视为不匹配（校验通过的规则层不会走到这里）。
    Pattern::compile_ci(source).ok()
}

/// 只取路径的文件名部分；同时兼容 `/` 与 `\` 分隔符。
pub(crate) fn basename_of_path(path: &str) -> String {
    match path.rfind(['/', '\\']) {
        Some(idx) => path[idx + 1..].to_string(),
        None => path.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use vrmify_formats::model::{Bone, Material, Model, Morph, Tail};

    fn material(name: &str, name_en: &str) -> Material {
        Material {
            name: name.to_string(),
            name_en: name_en.to_string(),
            diffuse: [0.0; 4],
            specular: [0.0; 3],
            shininess: 0.0,
            ambient: [0.0; 3],
            flag: 0,
            edge_color: [0.0; 4],
            edge_size: 0.0,
            tex: -1,
            sph: -1,
            sph_mode: 0,
            toon_flag: 0,
            toon: -1,
            memo: String::new(),
            faces: 0,
        }
    }

    fn bone(name: &str, name_en: &str) -> Bone {
        Bone {
            name: name.to_string(),
            name_en: name_en.to_string(),
            pos: [0.0; 3],
            parent: -1,
            layer: 0,
            flag: 0,
            tail_kind: 0,
            tail: Tail::Offset([0.0; 3]),
            inherit_rot: None,
            inherit_mov: None,
            fixed_axis: None,
            local_axis: None,
            external: None,
            ik: None,
        }
    }

    fn morph(name: &str, name_en: &str) -> Morph {
        Morph {
            name: name.to_string(),
            name_en: name_en.to_string(),
            panel: 0,
            kind: 0,
            offsets: Vec::new(),
        }
    }

    fn sample_model() -> Model {
        let mut m = Model::new("模型");
        m.name_en = "Hero model".to_string();
        m.comment = "测试注释".to_string();
        m.comment_en = "sample comment".to_string();
        m.bones = vec![bone("センター", "Center"), bone("左袖_0", "LeftSleeve")];
        m.materials = vec![material("Face", ""), material("髪", "Hair_EN")];
        m.morphs = vec![morph("まばたき", "Blink"), morph("あ", "A")];
        m
    }

    #[test]
    fn 无条件_when_总是匹配() {
        let m = sample_model();
        assert!(matches_when(None, None, None));
        assert!(matches_when(Some(&json!(null)), None, None));
        assert!(matches_when(Some(&json!({})), Some(&m), None));
        assert!(matches_when(Some(&json!({})), None, None));
    }

    #[test]
    fn 各正则条件按_and_组合() {
        let m = sample_model();
        let when = json!({
            "bone_re": "左袖",
            "mat_re": "(?i)hair_en",
            "morph_re": "^blink$",
            "comment_re": "sample\\s+comment",
            "name_re": "hero\\s+model",
        });
        assert!(matches_when(Some(&when), Some(&m), None));
        let mut miss = when.clone();
        miss["morph_re"] = json!("なまえ");
        assert!(!matches_when(Some(&miss), Some(&m), None));
    }

    #[test]
    fn 大小写不敏感且搜索任意位置() {
        let m = sample_model();
        let when = json!({"bone_re": "sleeve", "mat_re": "hair_en", "morph_re": "BLINK"});
        assert!(matches_when(Some(&when), Some(&m), None));
        let miss = json!({"bone_re": "^sleeve$"});
        assert!(!matches_when(Some(&miss), Some(&m), None));
    }

    #[test]
    fn mat_all_bone_all_trim_小写并含英文名() {
        let m = sample_model();
        let when = json!({
            "mat_all": ["face", " HAIR_EN "],
            "bone_all": ["左袖_0", "center", "LEFTSLEEVE"],
        });
        assert!(matches_when(Some(&when), Some(&m), None));
        let miss = json!({"mat_all": ["face", "missing"]});
        assert!(!matches_when(Some(&miss), Some(&m), None));
        let miss_b = json!({"bone_all": ["左袖_0", "missing"]});
        assert!(!matches_when(Some(&miss_b), Some(&m), None));
    }

    #[test]
    fn file_re_只看文件名部分() {
        let m = sample_model();
        let when = json!({"file_re": r"^hero_v\d+\.pmx$", "mat_re": "face"});
        assert!(matches_when(
            Some(&when),
            Some(&m),
            Some(r"C:\models\Hero_v2.pmx")
        ));
        assert!(matches_when(
            Some(&when),
            Some(&m),
            Some("dir/sub/Hero_v9.PMX")
        ));
        assert!(!matches_when(Some(&when), Some(&m), None));
        assert!(!matches_when(
            Some(&when),
            Some(&m),
            Some(r"C:\hero_v2\other.pmx")
        ));
        // 文件名匹配但模型条件不满足。
        let miss = json!({"file_re": "hero", "mat_re": "none"});
        assert!(!matches_when(Some(&miss), Some(&m), Some("Hero_v2.pmx")));
    }

    #[test]
    fn 无模型时仅_file_re_可独立决定结果() {
        let only_file = json!({"file_re": "hero"});
        assert!(matches_when(Some(&only_file), None, Some("hero.pmx")));
        assert!(!matches_when(Some(&only_file), None, Some("other.pmx")));
        let with_model = json!({"file_re": "hero", "bone_re": "x"});
        assert!(!matches_when(Some(&with_model), None, Some("hero.pmx")));
        let bone_only = json!({"bone_re": "x"});
        assert!(!matches_when(Some(&bone_only), None, Some("hero.pmx")));
    }

    #[test]
    fn basename_兼容两种分隔符() {
        assert_eq!(basename_of_path(r"C:\a\b\hero.pmx"), "hero.pmx");
        assert_eq!(basename_of_path("/a/b/hero.pmx"), "hero.pmx");
        assert_eq!(basename_of_path("hero.pmx"), "hero.pmx");
        assert_eq!(basename_of_path("dir/"), "");
    }
}
