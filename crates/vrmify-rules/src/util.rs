//! 模拟 Python 真值、数值转换、字符串化和相等比较的小工具。
//!
//! 规则 JSON 经 `serde_json::Value` 解析后，类型比 Python 更严格：
//! `1` 与 `1.0` 不相等、`true` 不是数字。为了让合并去重与 `RuleSet`
//! 编译期的容错转换尽量贴近 Python 原版，这里集中实现这些差异。

use serde_json::Value;

/// Python 真值语义：`None`、`False`、`0`、空字符串/数组/对象为假。
pub(crate) fn py_truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map(|f| f != 0.0).unwrap_or(true),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// 是否为 Python 的 `int`（JSON 整数，不含布尔值）。
pub(crate) fn is_py_int(v: &Value) -> bool {
    match v {
        Value::Number(n) => n.is_i64() || n.is_u64(),
        _ => false,
    }
}

/// 是否为 Python 的 `int` 或 `float`（不含布尔值）。
pub(crate) fn is_py_number(v: &Value) -> bool {
    match v {
        Value::Number(_) => true,
        _ => false,
    }
}

/// 取 Python 的 `int/float` 数值（布尔值不算数字，符合 `isinstance(x,(int,float)) and not bool`）。
pub(crate) fn py_number(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        _ => None,
    }
}

/// 模拟 Python `float(x)`：数字、布尔值、可解析的字符串。
pub(crate) fn py_float(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        Value::String(s) => s.trim().parse::<f64>().ok(),
        _ => None,
    }
}

/// 模拟 Python `int(x)`：整数、截断的浮点、布尔值、可解析的整数字符串。
pub(crate) fn py_int(v: &Value) -> Option<i64> {
    match v {
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Some(i)
            } else if let Some(u) = n.as_u64() {
                i64::try_from(u).ok()
            } else {
                n.as_f64().map(|f| f.trunc() as i64)
            }
        }
        Value::Bool(b) => Some(if *b { 1 } else { 0 }),
        Value::String(s) => s.trim().parse::<i64>().ok(),
        _ => None,
    }
}

/// 模拟 Python `str(x)` 对常见 JSON 值的输出。
pub(crate) fn py_str(v: &Value) -> String {
    match v {
        Value::Null => "None".to_string(),
        Value::Bool(b) => (if *b { "True" } else { "False" }).to_string(),
        Value::Number(n) => py_number_repr(n),
        Value::String(s) => s.clone(),
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

/// 模拟 Python `repr(x)`，主要用于 `version=%r` 错误消息。
pub(crate) fn py_repr(v: &Value) -> String {
    match v {
        Value::Null => "None".to_string(),
        Value::Bool(b) => (if *b { "True" } else { "False" }).to_string(),
        Value::Number(n) => py_number_repr(n),
        Value::String(s) => py_str_repr(s),
        Value::Array(items) => {
            let inner: Vec<String> = items.iter().map(py_repr).collect();
            format!("[{}]", inner.join(", "))
        }
        Value::Object(map) => {
            let inner: Vec<String> = map
                .iter()
                .map(|(k, v)| format!("{}: {}", py_str_repr(k), py_repr(v)))
                .collect();
            format!("{{{}}}", inner.join(", "))
        }
    }
}

fn py_number_repr(n: &serde_json::Number) -> String {
    n.to_string()
}

fn py_str_repr(s: &str) -> String {
    // Python 的 repr 规则较复杂；错误消息里只要求可读，这里覆盖常见转义。
    let escaped = s.replace('\\', "\\\\").replace('\'', "\\'");
    format!("'{escaped}'")
}

/// Python 风格的相等比较：数字与布尔值按数值相等，数组/对象递归比较。
pub(crate) fn py_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Null, Value::Null) => true,
        (Value::Bool(_), _) | (_, Value::Bool(_)) => {
            match (as_py_float_for_eq(a), as_py_float_for_eq(b)) {
                (Some(x), Some(y)) => x == y,
                _ => false,
            }
        }
        (Value::Number(_), Value::Number(_)) => {
            match (as_py_float_for_eq(a), as_py_float_for_eq(b)) {
                (Some(x), Some(y)) => x == y,
                _ => false,
            }
        }
        (Value::String(x), Value::String(y)) => x == y,
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y.iter()).all(|(i, j)| py_eq(i, j))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len()
                && x.iter()
                    .all(|(k, v)| y.get(k).map(|w| py_eq(v, w)).unwrap_or(false))
        }
        _ => false,
    }
}

fn as_py_float_for_eq(v: &Value) -> Option<f64> {
    match v {
        Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        Value::Number(n) => n.as_f64(),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn 真值与数值转换模拟_python() {
        assert!(!py_truthy(&json!(null)));
        assert!(!py_truthy(&json!(false)));
        assert!(!py_truthy(&json!(0)));
        assert!(!py_truthy(&json!("")));
        assert!(!py_truthy(&json!([])));
        assert!(!py_truthy(&json!({})));
        assert!(py_truthy(&json!("0")));
        assert!(py_truthy(&json!([null])));
        assert_eq!(py_float(&json!(true)), Some(1.0));
        assert_eq!(py_float(&json!("0.5")), Some(0.5));
        assert_eq!(py_float(&json!("x")), None);
        assert_eq!(py_int(&json!(1.9)), Some(1));
        assert_eq!(py_int(&json!(true)), Some(1));
        assert_eq!(py_int(&json!("2")), Some(2));
        assert_eq!(py_str(&json!(null)), "None");
        assert_eq!(py_str(&json!(true)), "True");
        assert_eq!(py_repr(&json!("1")), "'1'");
        assert_eq!(py_repr(&json!(99)), "99");
    }

    #[test]
    fn 跨类型数值相等符合_python_语义() {
        assert!(py_eq(&json!(1), &json!(1.0)));
        assert!(py_eq(&json!(true), &json!(1)));
        assert!(!py_eq(&json!("1"), &json!(1)));
        assert!(py_eq(&json!(["x", 1]), &json!(["x", 1.0])));
        assert!(py_eq(&json!({"a": [1, false]}), &json!({"a": [1.0, 0]})));
        assert!(!py_eq(&json!([1]), &json!([1, 2])));
    }
}
