//! 转换日志的英文翻译表（对应 Python `convert/logtext.py`）。
//!
//! 日志仍按中文生成，界面为英文时用这里把已知句式翻成英文；查不到时返回 `None`，
//! 界面照常显示中文。模板由 `tools/gen_logtext_templates.py` 从原版生成。

use std::collections::HashMap;
use std::sync::OnceLock;

use regex::Regex;

mod templates {
    include!("logtext_templates.rs");
}

struct Prepared {
    fixed: HashMap<&'static str, &'static str>,
    rules: Vec<(Regex, &'static str)>,
    error: Regex,
    prefix: Regex,
}

static PREPARED: OnceLock<Prepared> = OnceLock::new();

fn has_cjk(s: &str) -> bool {
    s.chars().any(|c| {
        matches!(
            c as u32,
            0x3000..=0x303F | 0x3040..=0x30FF | 0x4E00..=0x9FFF | 0xFF00..=0xFFEF
        )
    })
}

fn placeholder_re() -> Regex {
    Regex::new(r"%(?:\([^)]*\))?[-+ #0]*\d*(?:\.\d+)?[dsfrgx]|%%").unwrap()
}

fn compile_template(zh: &str, ph: &Regex) -> Regex {
    let mut out = String::from(r"(?s)\A");
    let mut pos = 0usize;
    for m in ph.find_iter(zh) {
        out.push_str(&regex::escape(&zh[pos..m.start()]));
        let g = m.as_str();
        if g == "%%" {
            out.push_str("%");
        } else {
            match g.chars().last().unwrap_or('s') {
                'd' => out.push_str(r"(-?\d+)"),
                'f' | 'g' => out.push_str(r"(-?[\d.]+(?:e[-+]?\d+)?|nan|inf)"),
                _ => out.push_str(r"(.*?)"),
            }
        }
        pos = m.end();
    }
    out.push_str(&regex::escape(&zh[pos..]));
    out.push_str(r"\z");
    Regex::new(&out).unwrap()
}

fn prepared() -> &'static Prepared {
    PREPARED.get_or_init(|| {
        let ph = placeholder_re();
        let mut fixed: HashMap<&'static str, &'static str> = HashMap::new();
        let mut dynamic: Vec<(usize, &'static str, &'static str)> = Vec::new();
        for &(zh, en) in templates::TEMPLATES {
            if ph.is_match(zh) {
                let fixed_len = ph.replace_all(zh, "").chars().count();
                dynamic.push((fixed_len, zh, en));
            } else {
                fixed.insert(zh.trim(), en);
            }
        }
        // 固定文字多的规则先试，和 Python 的排序一致；同长按模板表原顺序（稳定排序）。
        dynamic.sort_by_key(|r| std::cmp::Reverse(r.0));
        let rules = dynamic
            .into_iter()
            .map(|(_, zh, en)| (compile_template(zh, &ph), en))
            .collect();
        Prepared {
            fixed,
            rules,
            error: Regex::new(r"(?s)\A([A-Za-z_][\w.]*(?:Error|Exception|Warning)): (.*)\z")
                .unwrap(),
            prefix: Regex::new(r"(?s)\A((?:\[[^\]\n]*\] )*)").unwrap(),
        }
    })
}

fn fill_english(template: &str, args: &[String]) -> String {
    let chars: Vec<char> = template.chars().collect();
    let mut out = String::with_capacity(template.len());
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == '{' {
            let mut j = i + 1;
            while j < chars.len() && chars[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + 1 && j < chars.len() && chars[j] == '}' {
                let index: usize = chars[i + 1..j]
                    .iter()
                    .collect::<String>()
                    .parse()
                    .unwrap_or(usize::MAX);
                if let Some(v) = args.get(index) {
                    out.push_str(v);
                    i = j + 1;
                    continue;
                }
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn translate(s: &str) -> Option<String> {
    let p = prepared();
    if let Some(en) = p.fixed.get(s) {
        return Some((*en).to_string());
    }
    for (rx, en) in &p.rules {
        if let Some(caps) = rx.captures(s) {
            let mut args: Vec<String> = Vec::new();
            for i in 1..caps.len() {
                let g = caps.get(i).map_or("", |m| m.as_str());
                args.push(translate_arg(g));
            }
            return Some(fill_english(en, &args));
        }
    }
    None
}

/// 翻译模板参数：程序生成的中文小词也翻译，模型名等没有对照的原样保留。
fn translate_arg(s: &str) -> String {
    if s.is_empty() || !has_cjk(s) {
        return s.to_string();
    }
    if let Some(en) = prepared().fixed.get(s) {
        return (*en).to_string();
    }
    for (sep, out) in [("；", "; "), ("、", ", ")] {
        if s.contains(sep) {
            let parts: Vec<&str> = s.split(sep).collect();
            if let Some(whole) = translate(s) {
                if !parts.iter().any(|p| has_cjk(p) && translate(p).is_some()) {
                    return whole;
                }
            }
            return parts
                .iter()
                .map(|p| translate_arg(p))
                .collect::<Vec<_>>()
                .join(out);
        }
    }
    if let Some(t) = translate(s) {
        return t;
    }
    if let Some(caps) = prepared().error.captures(s) {
        if let Some(inner) = translate(&caps[2]) {
            return format!("{}: {}", &caps[1], inner);
        }
    }
    s.to_string()
}

/// 一条日志的英文；开头的若干 `[前缀] ` 保留，`[预览] ` 译为 `[Preview] `。
///
/// 没有中文或没有对应模板的返回 `None`（界面照常显示中文原文）。
pub fn to_en(msg: &str) -> Option<String> {
    if msg.is_empty() || !has_cjk(msg) {
        return None;
    }
    let p = prepared();
    let caps = p.prefix.captures(msg)?;
    let matched = caps.get(0).map_or(0, |m| m.end());
    let prefix = caps.get(1).map_or("", |m| m.as_str());
    let body = msg[matched..].trim();
    let prefix_en = prefix.replace("[预览] ", "[Preview] ");
    if body.contains('\n') {
        return None;
    }
    if !has_cjk(body) {
        return if prefix_en != prefix {
            Some(format!("{prefix_en}{body}"))
        } else {
            None
        };
    }
    let mut t = translate(body);
    if t.is_none() {
        if let Some(e) = p.error.captures(body) {
            if let Some(inner) = translate(&e[2]) {
                t = Some(format!("{}: {}", &e[1], inner));
            }
        }
    }
    if let Some(t) = t {
        return Some(format!("{prefix_en}{t}"));
    }
    if prefix_en != prefix {
        return Some(format!("{prefix_en}{body}"));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn 常见句式能翻译() {
        assert_eq!(
            to_en("开始转换（2 个文件）").as_deref(),
            Some("Starting conversion (2 files)")
        );
        assert_eq!(
            to_en("[预览] 已写出 少女.vrm（1.20 MB）").as_deref(),
            Some("[Preview] Wrote 少女.vrm（1.20 MB）")
        );
        assert_eq!(to_en("no Chinese"), None);
    }

    #[test]
    fn 参数与后缀标点或异常前缀也能翻译() {
        assert_eq!(
            to_en("已写出 out.vrm（1.20 MB）· 节点 10 · morph target 2 · 表情 3").as_deref(),
            Some("Wrote out.vrm (1.20 MB) · 10 nodes · 2 morph targets · 3 expressions")
        );
        assert_eq!(
            to_en("[预览] PMX 预览：1.00 MB · 顶点 10 · 三角面 5 · 骨骼 2（IK 1）· 材质 1 · 表情 0")
                .as_deref(),
            Some("[Preview] PMX preview: 1.00 MB · 10 vertices · 5 triangles · 2 bones (1 IK) · 1 materials · 0 morphs")
        );
        assert_eq!(
            to_en("ValueError: 不是 VRM 文件").as_deref(),
            Some("ValueError: Not a VRM file")
        );
        assert_eq!(
            to_en("调整写入 a.vrm 失败：x").as_deref(),
            Some("Writing the Tune edits to a.vrm failed: x")
        );
        assert_eq!(
            to_en("跳过 弓.pmx：不是人形，可能是道具（如需转换，请在「转换」页关闭「只转换人物」）").as_deref(),
            Some("Skipped 弓.pmx: 不是人形，可能是道具 (to convert it anyway, turn off \"Characters only\" on the Convert tab)")
        );
    }
}
