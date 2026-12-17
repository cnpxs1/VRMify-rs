//! # vrmify-rules：声明式 JSON 转换规则引擎（Rust 移植）
//!
//! 本 crate 是 Python `convert/rules/__init__.py` 的完整 Rust 移植，覆盖三层
//! 规则加载、增量合并、结构校验、条件指纹匹配、编译后只读视图与内容指纹。
//! 所有行为都以 Python 版为准，默认规则 [`DEFAULT_RULES_JSON`] 直接随二进制
//! 编译（`include_str!`），不依赖运行时文件。
//!
//! ## 三层加载
//!
//! 1. 内置基础规则：`src/default.json`（[`default_raw`] 返回深拷贝，
//!    [`default_ruleset`] 返回已编译快照的克隆，[`default_ruleset_ref`] 返回缓存引用）；
//! 2. 用户规则目录：`<数据目录>/rules/*.json`，按文件名排序叠在内置之上，
//!    可用 `disabled` 文件名黑名单停用（[`scan_dir`] / [`RuleBundle::from_dir`]）；
//! 3. 显式规则 spec：[`RuleBundle::from_spec`] 接受字符串路径/目录、
//!    字符串数组，或对象 `{"dir": ..., "disabled": [...], "extra": [...]}`。
//!
//! ```rust
//! use serde_json::json;
//! use vrmify_rules::{
//!     default_raw, default_ruleset, matches_when, merge_data, validate_overlay,
//!     RuleBundle, RuleSet,
//! };
//!
//! // 内置规则合法且可编译。
//! let raw = default_raw();
//! assert!(validate_overlay(&raw).is_empty());
//! let defaults = default_ruleset();
//! assert!(defaults.prune_dead_alpha0);
//!
//! // 增量补丁：null 删除开放词典键，列表补丁支持 append/prepend/remove。
//! let patch = json!({
//!     "version": 1,
//!     "bones": {"mmd_to_vrm": {"测试头": "head", "左肘": null}},
//!     "expressions": {"extras": {"hide_highlight_exact_mats": {"append": ["custom_hi"]}}},
//!     "physics": {"policies": {"hair": {"drag": 0.75}}},
//! });
//! assert!(validate_overlay(&patch).is_empty());
//! let merged = merge_data(&raw, &patch);
//! assert_eq!(merged["physics"]["policies"]["hair"]["drag"], 0.75);
//! let rs = RuleSet::new(merged);
//! assert_eq!(
//!     rs.get_path("physics.policies.hair.drag").and_then(|v| v.as_f64()),
//!     Some(0.75)
//! );
//!
//! // 条件指纹：when 里全部指定条件按 AND 组合。
//! let when = json!({"bone_re": "SpecialBone", "mat_re": "SpecialMat"});
//! assert!(matches_when(Some(&when), None, None) == false);
//!
//! // 从 spec 加载：字符串/数组/对象，或 None 仅用内置规则。
//! let bundle = RuleBundle::from_spec(Some(&json!({"disabled": []})));
//! let rs = bundle.resolve(None, None, None);
//! assert!(rs.applied.is_empty());
//! ```
//!
//! ## 合并语义（增量补丁）
//!
//! * 开放词典（骨名映射、表情映射、combos、classify、autophys 等）递归合并；
//!   值为 `null` 时删除对应键（顶层 `version/name/description/when` 元信息
//!   永远不参与合并）。
//! * 定型结构体可空字段保留 `null` 表示显式关闭：
//!   `materials.outline_width_mm`、`physics.policies.*.omega_max`，以及
//!   `physics.guards` 的 8 个可空护栏（`max_osc_hz`、`hit_len_ratio`、
//!   `short_skirt_len`、`short_skirt_omega_max`、`short_skirt_hit_ratio`、
//!   `gravity_rest_budget`、`narrow_joint_deg`、`long_chain_joints`）。
//! * 列表：直接写数组表示整表替换；写 `{"append": [...], "prepend": [...],
//!   "remove": [...]}` 做增量编辑。删除最先执行，`prepend` 去重并提到最前，
//!   `append` 只追加尚不存在的项；比较按 Python 相等语义（`1 == 1.0`）。
//!
//! 入口：[`validate_overlay`]、[`merge_data`]、[`merge_list`]、[`is_list_patch`]。
//!
//! ## 条件指纹 `when`
//!
//! `when` 支持 `bone_re` / `mat_re` / `morph_re` / `comment_re` / `name_re` /
//! `file_re` / `mat_all` / `bone_all`，全部条件按 AND 组合。正则忽略大小写
//! 并在文本中任意位置搜索；`*_all` 要求模型的名称集合（`name` 与 `name_en`
//! 去首尾空白后小写）包含全部列出的名称。实现见 [`matches_when`]。
//!
//! `matches_when` 只读取 `vrmify_formats::model::Model` 的：
//! `name`、`name_en`、`comment`、`comment_en`，以及 `bones` / `materials` /
//! `morphs` 每项的 `name` 与 `name_en`；不读取顶点、权重、刚体等字段。
//!
//! ## 读取解析结果
//!
//! [`RuleSet`] 的公开字段名与 Python `RuleSet` 一一对应，类型如下：
//!
//! | 字段 | Rust 类型 | 说明 |
//! |---|---|---|
//! | `data` | `serde_json::Value` | 合并后的完整规则 JSON |
//! | `applied` | `Vec<String>` | 实际套用的自定义规则文件名 |
//! | `mmd_to_vrm` / `alt_to_vrm` / `en_bones` / `en_limbs` / `en_fingers` | `BTreeMap<String, String>` | 骨名映射 |
//! | `en_prefix_re` | [`Pattern`] | 英文骨名前缀正则 |
//! | `bone_reparent` | `Vec<BoneReparent>` | 每项含 `match_re: Pattern`、`exclude: Option<Pattern>`、`to: String` |
//! | `preset_1_0` / `preset_0_x` / `preset_cn` | `BTreeMap<String, String>` | 表情预设映射 |
//! | `combos` | `BTreeMap<String, Vec<(u8, Vec<(ComboCandidate, f64)>)>>` | 规范化组合表情 |
//! | `hl_off_re` / `hl_mat_re` / `hl_hi_re` / `hl_eye_re` / `hl_not_re` | [`Pattern`] | 高光相关正则 |
//! | `hl_exact_mats` | `HashSet<String>` | 严格隐藏高光材质集合（小写去空白） |
//! | `tongue` | `Vec<String>` | 吐舌表情名 |
//! | `prune_dead_alpha0` / `ignore_global_alpha_morph` / `outline_skip_transparent` | `bool` | 材质开关 |
//! | `outline_width_mm` | `Option<f64>` | 全局描边宽度（毫米） |
//! | `mat_overrides` | `Vec<MatOverride>` | 每项含 `match_re`、`exclude` 与若干 `Option` 覆写字段 |
//! | `phys_classify` | `BTreeMap<String, Pattern>` | 物理分类正则 |
//! | `phys_policies` / `phys_guards` | `serde_json::Value` | 原始策略/护栏参数 |
//! | `phys_chain_overrides` | `Vec<ChainOverride>` | 每项含 `match_re`、`exclude` 与各 `Option` 覆写字段 |
//! | `auto_swing_re` / `auto_never_re` / `auto_face_re` / `auto_hair_re` / `auto_skirt_re` | [`Pattern`] | 自动物理正则 |
//!
//! [`Pattern`] 提供 `source()` / `as_str()`（原始正则文本）、`is_match(text)` /
//! `search(text)`（任意位置搜索，对应 Python `pat.search`）与 `find(text)`。
//! 另可用 [`RuleSet::get_path`] 按点分路径读取原始 JSON：
//!
//! ```rust
//! use vrmify_rules::default_ruleset;
//!
//! let rs = default_ruleset();
//! // 读取原始 JSON 路径（数组用十进制下标）：
//! assert_eq!(
//!     rs.get_path("physics.policies.hair.drag").and_then(|v| v.as_f64()),
//!     Some(0.64)
//! );
//! // 常用类型访问同样保留 Python 字段名：
//! assert_eq!(rs.mmd_to_vrm.get("頭"), Some(&"head".to_string()));
//! assert!(rs.phys_classify.contains_key("skirt"));
//! ```
//!
//! ## 规则束、目录与指纹
//!
//! * [`RuleBundle::from_spec`]、[`RuleBundle::from_path`]、[`RuleBundle::from_dir`]
//!   构造规则束；[`RuleBundle::resolve`] / [`RuleBundle::resolve_for_model`]
//!   按模型与路径求出最终 [`RuleSet`]；
//! * [`read_overlay_file`] 读取并校验单个规则文件，[`scan_dir`] 扫描目录，
//!   [`compute_sig`] 计算与 Python 完全一致的 MD5 前 12 位指纹；
//! * [`ensure_rules_dir`] 确保目录存在并在空白时写入 `example.json.disabled`；
//! * [`resolve`] 为统一入口：`None` 直接返回默认规则。
//!
//! 日志回调为 `Option<&mut dyn FnMut(&str, Option<&str>)>`：第一个参数是消息，
//! 第二个参数是级别（`Some("warn")` 对应 Python 的 `"warn"`，`None` 对应普通日志）。
//!
//! ## 与 Python 的少量实现差异
//!
//! * 正则使用 `fancy-regex` 回溯引擎（支持内置规则用到的前后瞻与作用域标志），
//!   并额外校验 Python 3.11+ 的全局内联标志位置规则；不支持的极少数 Python
//!   `re` 扩展语法可能报不同错误文本；
//! * `BTreeMap` 字段是有序映射，只保留字符串值（校验会拦截非法类型，原始
//!   JSON 仍在 `data` 中）；
//! * JSON 解析使用 `serde_json`，错误文本与 Python `json` 不完全逐字相同，
//!   但同为可读的解析错误。

#![forbid(unsafe_code)]

mod bundle;
mod constants;
mod merge;
mod pattern;
mod ruleset;
mod util;
mod validate;
mod when;

pub use bundle::{
    compute_sig, ensure_rules_dir, read_overlay_file, resolve, scan_dir, RuleBundle, RuleEntry,
    RuleLog,
};
pub use constants::*;
pub use merge::{is_list_patch, is_nullable_record_field, merge_data, merge_list};
pub use pattern::{Pattern, RegexError};
pub use ruleset::{
    default_raw, default_ruleset, default_ruleset_ref, BoneReparent, ChainOverride, ComboCandidate,
    MatOverride, RuleSet, RulesError,
};
pub use validate::validate_overlay;
pub use when::matches_when;

/// 内置 default.json 的原文（随二进制打包，运行时零外部文件依赖）。
pub const DEFAULT_RULES_JSON: &str = include_str!("default.json");
