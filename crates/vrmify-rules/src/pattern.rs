//! Python `re` 兼容的正则封装。
//!
//! 内置规则的 `classify`、`autophys` 等正则使用了前后瞻与作用域内联标志
//! （如 `(?-i:...)`），标准 `regex` crate 不支持这些语法，因此这里统一用
//! `fancy-regex`（回溯引擎）编译和匹配，尽量贴近 Python `re.search` 的语义。
//! 另外补上 Python 3.11+ 对“全局内联标志只能出现在表达式最开头”的校验，
//! 否则 `(?i)` 出现在中间时底层引擎会接受，而 Python oracle 会报错。

use std::fmt;
use std::ops::Range;
use std::sync::Arc;

use fancy_regex::Regex;

/// 正则编译错误（保留底层错误文本）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegexError(pub String);

impl fmt::Display for RegexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for RegexError {}

/// 已编译的正则；`Clone` 只克隆内部 `Arc`，可在 `RuleSet` 中低成本共享。
#[derive(Clone)]
pub struct Pattern {
    source: String,
    re: Arc<Regex>,
}

impl fmt::Debug for Pattern {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Pattern").field(&self.source).finish()
    }
}

impl fmt::Display for Pattern {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.source)
    }
}

impl Pattern {
    /// 以区分大小写的方式编译（对应 Python `re.compile(pattern)`）。
    pub fn compile(source: &str) -> Result<Self, RegexError> {
        Self::compile_with(source, false)
    }

    /// 以忽略大小写的方式编译（对应 Python `re.compile(pattern, re.I)`）。
    pub fn compile_ci(source: &str) -> Result<Self, RegexError> {
        Self::compile_with(source, true)
    }

    fn compile_with(source: &str, case_insensitive: bool) -> Result<Self, RegexError> {
        check_python_global_flags(source).map_err(RegexError)?;
        let mut builder = fancy_regex::RegexBuilder::new(source);
        builder.case_insensitive(case_insensitive);
        let re = builder.build().map_err(|e| RegexError(e.to_string()))?;
        Ok(Pattern {
            source: source.to_string(),
            re: Arc::new(re),
        })
    }

    /// 永不匹配的正则，对应 Python 里的 `re.compile("(?!)")`。
    pub fn never() -> Self {
        Self::compile("(?!)").expect("内置的永不匹配正则应当可以编译")
    }

    /// 原始正则文本（Python 中 `pat.pattern`）。
    pub fn source(&self) -> &str {
        &self.source
    }

    /// 原始正则文本的别名，便于按“字符串视图”访问。
    pub fn as_str(&self) -> &str {
        &self.source
    }

    /// 是否在文本中任意位置命中（对应 Python `pat.search(text) is not None`）。
    ///
    /// 回溯引擎运行时超限等错误按“不匹配”处理，避免转换流程因单条规则崩溃。
    pub fn is_match(&self, text: &str) -> bool {
        self.re.is_match(text).unwrap_or(false)
    }

    /// [`Pattern::is_match`] 的别名，贴合 Python `search` 命名。
    pub fn search(&self, text: &str) -> bool {
        self.is_match(text)
    }

    /// 返回第一个命中的字节区间（对应 Python `pat.search(text).span()`）。
    pub fn find(&self, text: &str) -> Option<Range<usize>> {
        self.re.find(text).ok().flatten().map(|m| m.range())
    }
}

/// Python 3.11+ 校验：无冒号的全局内联标志 `(?i)` 只能出现在表达式最开头，
/// 但允许连续多个（如 `(?i)(?m)abc`）。
///
/// 返回 `Err` 时文本与 Python 报错同义；返回 `Ok` 后仍由 `fancy-regex`
/// 做其余语法校验。
fn check_python_global_flags(pattern: &str) -> Result<(), String> {
    let bytes = pattern.as_bytes();
    let mut i = 0usize;
    // 是否仍处于“允许全局内联标志”的最开头前缀。
    let mut at_start = true;
    // 字符类状态：class_can_close 表示当前位置的 `]` 是否真的结束字符类。
    let mut in_class = false;
    let mut class_can_close = false;

    while i < bytes.len() {
        let c = bytes[i];

        if in_class {
            if c == b'\\' {
                // 字符类里的转义字符按字面，跳过下一个字符。
                i += 1 + utf8_char_len(bytes.get(i + 1).copied().unwrap_or(0));
                class_can_close = true;
                continue;
            }
            if c == b']' && class_can_close {
                in_class = false;
                i += 1;
                continue;
            }
            // `]` 作为字符类首字符时是字面量；`^` 之后紧跟的 `]` 也一样。
            if !(c == b'^' && !class_can_close) {
                class_can_close = true;
            }
            i += 1;
            continue;
        }

        if c == b'\\' {
            let next = bytes.get(i + 1).copied().unwrap_or(0);
            i += 1 + utf8_char_len(next);
            at_start = false;
            continue;
        }
        if c == b'[' {
            in_class = true;
            class_can_close = false;
            at_start = false;
            i += 1;
            continue;
        }
        if c == b'(' && bytes.get(i + 1) == Some(&b'?') {
            let j = i + 2;
            let mut k = j;
            while k < bytes.len() && (bytes[k].is_ascii_alphabetic() || bytes[k] == b'-') {
                k += 1;
            }
            if k > j && bytes.get(k) == Some(&b')') {
                let flags = &pattern[j..k];
                let valid = flags
                    .chars()
                    .all(|ch| matches!(ch, 'a' | 'i' | 'L' | 'm' | 's' | 'u' | 'x' | '-'));
                if valid {
                    if flags.contains('-') {
                        // 负向全局标志（`(?-i)`）在 Python 中同样要求写成 `(?-i:...)`。
                        return Err(format!("missing : at position {}", i + 2 + flags.len()));
                    }
                    if !at_start {
                        return Err(format!(
                            "global flags not at the start of the expression at position {i}"
                        ));
                    }
                    if flags.contains('L') {
                        return Err("cannot use LOCALE flag with a str pattern".to_string());
                    }
                    // 允许在最开头连续出现多个全局标志组。
                    i = k + 1;
                    continue;
                }
            }
            // 其它 `(?...)` 结构（命名组、环视、条件、作用域标志等）继续扫描。
            at_start = false;
            i += 2;
            continue;
        }

        if !c.is_ascii() {
            i += utf8_char_len(c);
        } else {
            i += 1;
        }
        at_start = false;
    }
    Ok(())
}

/// 按 UTF-8 首字节推断字符的字节长度；非法字节按 1 处理以避免死循环。
fn utf8_char_len(first: u8) -> usize {
    if first < 0x80 {
        1
    } else if first & 0xE0 == 0xC0 {
        2
    } else if first & 0xF0 == 0xE0 {
        3
    } else if first & 0xF8 == 0xF0 {
        4
    } else {
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn 内置正则语法都能编译() {
        let patterns = [
            "eye[ _]?hi(?![a-z])",
            "(?:(?:(?<![a-zA-Z])|(?-i:(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])))(?:tails?|capes?|wings?)(?-i:(?![a-z]))|尾)",
            "^(?:character\\d*|chr)(?=[a-z])",
            "(?i:abc)",
        ];
        for p in patterns {
            Pattern::compile_ci(p).unwrap_or_else(|e| panic!("{p} 应能编译：{e}"));
        }
    }

    #[test]
    fn 匹配语义接近_python_search() {
        let p = Pattern::compile_ci(r"eye[ _]?hi(?![a-z])").unwrap();
        assert!(p.search("EyeHi"));
        assert!(p.search("xx eye_hi yy"));
        assert!(!p.search("eyehigh"));
        let lookbehind = Pattern::compile_ci(r"(?<![a-zA-Z])tails?(?-i:(?![a-z]))").unwrap();
        assert!(lookbehind.search("tails"));
        assert!(!lookbehind.search("mytails"));
        assert!(!lookbehind.search("tailsx"));
    }

    #[test]
    fn 全局内联标志位置按_python_规则校验() {
        assert!(Pattern::compile("(?i)abc").is_ok());
        assert!(Pattern::compile("(?i)(?m)abc").is_ok());
        assert!(Pattern::compile("(?i:abc)").is_ok());
        assert!(Pattern::compile("(?-i:abc)").is_ok());
        assert!(Pattern::compile("a(?i)b").is_err());
        assert!(Pattern::compile("^(?:(?i)bad)(?=[a-z])").is_err());
        assert!(Pattern::compile_ci("(?m)a(?i)b").is_err());
        // 转义或字符类里的字面文本不应误判。
        assert!(Pattern::compile(r"\(\?i\)abc").is_ok());
        assert!(Pattern::compile(r"[(?i)]abc").is_ok());
    }

    #[test]
    fn 明显非法正则返回错误() {
        assert!(Pattern::compile("[unclosed").is_err());
        assert!(Pattern::compile("(bad").is_err());
        assert!(Pattern::compile_ci("[oops").is_err());
    }
}
