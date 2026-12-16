//! 声明式 JSON 转换规则（移植自 `convert/rules/`）。

// 规则移植尚未完成；内置 default.json 直接编译进二进制，
// 保证最终可执行文件自包含。
pub const DEFAULT_RULES_JSON: &str = include_str!("default.json");
