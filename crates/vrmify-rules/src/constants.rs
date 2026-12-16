//! 规则格式的常量、键集合、数值区间与示例文件内容。
//!
//! 所有集合顺序都按 Python `sorted(...)` 的结果排列，保证错误消息稳定，
//! 也便于与 Python oracle 逐条对照。Python 原版里遍历 frozenset 的地方原本
//! 就没有确定顺序，这里统一取字典序。

/// 当前支持的规则格式版本号。
pub const SUPPORTED_VERSION: i64 = 1;

/// 顶层允许的键。
pub const TOP_KEYS: &[&str] = &[
    "version",
    "name",
    "description",
    "when",
    "bones",
    "expressions",
    "materials",
    "physics",
];

/// 合并时跳过的元信息键（只在顶层生效）。
pub const META_KEYS: &[&str] = &["version", "name", "description", "when"];

/// 可以写入 RuleEntry `sections` 的四个段名，顺序即 Python 的元组顺序。
pub const SECTION_KEYS: &[&str] = &["bones", "expressions", "materials", "physics"];

/// `when` 中按正则匹配的键。
pub const WHEN_RE_KEYS: &[&str] = &[
    "bone_re",
    "mat_re",
    "morph_re",
    "comment_re",
    "name_re",
    "file_re",
];

/// `when` 中按全量名称集合匹配的键。
pub const WHEN_ALL_KEYS: &[&str] = &["mat_all", "bone_all"];

/// `when` 允许的全部键。
pub const WHEN_KEYS: &[&str] = &[
    "bone_re",
    "mat_re",
    "morph_re",
    "comment_re",
    "name_re",
    "file_re",
    "mat_all",
    "bone_all",
];

/// `bones` 下值为“名称 → 字符串/null”映射的键。
pub const BONE_MAP_KEYS: &[&str] = &[
    "alt_to_vrm",
    "en_bones",
    "en_fingers",
    "en_limbs",
    "mmd_to_vrm",
];

/// `bones` 允许的全部键。
pub const BONE_KEYS: &[&str] = &[
    "mmd_to_vrm",
    "alt_to_vrm",
    "en_bones",
    "en_limbs",
    "en_fingers",
    "en_prefixes",
    "reparent",
];

/// `bones.reparent` 单个条目允许的键（字典序即错误消息的顺序）。
pub const REPARENT_KEYS: &[&str] = &["exclude", "match", "to"];

/// `expressions` 下值为“名称 → 字符串/null”映射的键。
pub const EXPR_MAP_KEYS: &[&str] = &["preset_0_x", "preset_1_0", "preset_cn"];

/// `expressions` 允许的全部键。
pub const EXPR_KEYS: &[&str] = &["preset_0_x", "preset_1_0", "preset_cn", "combos", "extras"];

/// 组合表情支持的预设名（已排序）。
pub const COMBO_PRESETS: &[&str] = &["angry", "happy", "relaxed", "sad", "surprised"];

/// `expressions.extras` 下的正则键。
pub const EXPR_EXTRA_RE_KEYS: &[&str] = &[
    "hide_highlight_eye_re",
    "hide_highlight_hi_re",
    "hide_highlight_mat_re",
    "hide_highlight_morph_re",
    "hide_highlight_not_re",
];

/// `expressions.extras` 下的列表键。
pub const EXPR_EXTRA_LIST_KEYS: &[&str] = &["hide_highlight_exact_mats", "tongue"];

/// `expressions.extras` 允许的全部键。
pub const EXPR_EXTRA_KEYS: &[&str] = &[
    "hide_highlight_exact_mats",
    "hide_highlight_eye_re",
    "hide_highlight_hi_re",
    "hide_highlight_mat_re",
    "hide_highlight_morph_re",
    "hide_highlight_not_re",
    "tongue",
];

/// `materials` 下的布尔键。
pub const MAT_BOOL_KEYS: &[&str] = &[
    "ignore_global_alpha_morph",
    "outline_skip_transparent",
    "prune_dead_alpha0",
];

/// `materials` 允许的全部键。
pub const MAT_KEYS: &[&str] = &[
    "prune_dead_alpha0",
    "ignore_global_alpha_morph",
    "outline_skip_transparent",
    "outline_width_mm",
    "overrides",
];

/// 材质 `alpha_mode` 的合法取值。
pub const MAT_ALPHA_MODES: &[&str] = &["BLEND", "MASK", "OPAQUE"];

/// `materials.overrides` 单个条目允许的键（已排序）。
pub const MAT_OV_KEYS: &[&str] = &[
    "alpha_mode",
    "double_sided",
    "exclude",
    "match",
    "outline",
    "outline_color",
    "outline_width_mm",
    "shade_scale",
    "shade_shift",
    "shade_toony",
];

/// `physics` 允许的全部键。
pub const PHYS_KEYS: &[&str] = &[
    "classify",
    "policies",
    "guards",
    "autophys",
    "chain_overrides",
];

/// `physics.classify` 允许的键。
pub const CLASSIFY_KEYS: &[&str] = &[
    "bust",
    "ribbon",
    "skirt",
    "sleeve",
    "soft_tissue",
    "tail_cape",
];

/// 物理策略/链分类的合法类别（已排序）。
pub const POLICY_KINDS: &[&str] = &["arm", "bust", "hair", "leg", "ribbon", "skirt", "tail_cape"];

/// 碰撞体角色桶（已排序）。
pub const COLLIDER_ROLE_BUCKETS: &[&str] = &["arm", "foot", "hand", "head", "leg", "torso"];

/// `physics.chain_overrides` 的数值键，顺序与 Python 元组一致。
pub const CHAIN_OV_NUM_KEYS: &[&str] = &["omega", "drag", "gravity", "hit_max"];

/// `physics.chain_overrides` 单个条目允许的键（已排序）。
pub const CHAIN_OV_KEYS: &[&str] = &[
    "center",
    "collide",
    "drag",
    "enabled",
    "exclude",
    "exclude_collider_roles",
    "gravity",
    "hit_max",
    "kind",
    "match",
    "omega",
    "pin_roots",
];

/// `physics.autophys` 允许的全部键。
pub const AUTOPHYS_KEYS: &[&str] = &["face_re", "hair_re", "never_re", "skirt_re", "swing_re"];

/// 面板名或数字字符串 → 面板编号。顺序即 Python `PANEL_NUM` 的语义。
pub const PANEL_NAMES: &[(&str, u8)] = &[
    ("brow", 1),
    ("eye", 2),
    ("mouth", 3),
    ("1", 1),
    ("2", 2),
    ("3", 3),
];

/// `_normalize_combos` 的遍历顺序（Python 硬编码的元组）。
pub const PANEL_ORDER: &[&str] = &["brow", "eye", "mouth", "1", "2", "3"];

/// 面板名 → 面板编号；非法面板返回 `None`。
pub fn panel_num(name: &str) -> Option<u8> {
    PANEL_NAMES
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, v)| *v)
}

/// `physics.policies.*` 的数值区间：`(键, 下限, 上限, 是否允许 null)`。
pub const POLICY_NUM_RANGES: &[(&str, f64, f64, bool)] = &[
    ("omega", 0.0, 20.0, false),
    ("drag", 0.0, 0.999, false),
    ("gravity", 0.0, 5.0, false),
    ("seg_min", 0.001, 2.0, false),
    ("hit_min", 0.0, 1.0, false),
    ("hit_max", 0.001, 1.0, false),
    ("min_len", 0.0, 2.0, false),
    ("stiff_min", 0.0, 50.0, false),
    ("stiff_max", 0.01, 100.0, false),
    ("omega_max", 0.05, 20.0, true),
];

/// `physics.policies.*` 允许的数值/布尔键（由数值区间推导）。
pub fn is_policy_key(key: &str) -> bool {
    key == "collide" || policy_num_range(key).is_some()
}

/// 查询 `physics.policies.*` 某个数值键的区间。
pub fn policy_num_range(key: &str) -> Option<(f64, f64, bool)> {
    POLICY_NUM_RANGES
        .iter()
        .find(|(k, _, _, _)| *k == key)
        .map(|(_, lo, hi, allow_none)| (*lo, *hi, *allow_none))
}

/// `physics.guards.*` 的数值区间：
/// `(键, 下限, 上限, 是否允许 null, 是否必须为整数)`。
pub const GUARD_NUM_RANGES: &[(&str, f64, f64, bool, bool)] = &[
    // 60fps 归一化 Verlet 方程的振荡频率渐近线为 15 Hz（cos(2πf/60)=0），合法上限取 14.5 Hz。
    ("max_osc_hz", 0.5, 14.5, true, false),
    ("hit_len_ratio", 0.1, 2.0, true, false),
    ("short_skirt_len", 0.0, 0.5, true, false),
    ("short_skirt_omega", 0.0, 20.0, false, false),
    ("short_skirt_drag", 0.0, 0.999, false, false),
    ("short_skirt_omega_max", 0.05, 20.0, true, false),
    ("short_skirt_hit_ratio", 0.1, 2.0, true, false),
    ("gravity_rest_budget", 0.0, 0.5, true, false),
    ("bust_max_len", 0.01, 1.0, false, false),
    ("bust_max_bones", 1.0, 20.0, false, true),
    ("narrow_joint_deg", 0.0, 90.0, true, false),
    ("narrow_joint_max_bones", 1.0, 20.0, false, true),
    ("narrow_joint_drag", 0.0, 0.999, false, false),
    ("long_chain_joints", 2.0, 100.0, true, true),
    ("long_chain_drag", 0.0, 0.999, false, false),
    ("leg_proxy_max", 0.0, 5.0, false, false),
];

/// `physics.guards.*` 的布尔键（已排序）。
pub const GUARD_BOOL_KEYS: &[&str] = &[
    "hair_arm_collide",
    "leg_proxy",
    "prune_unreachable_colliders",
    "shrink_leg_col",
];

/// 查询 `physics.guards.*` 某个数值键的区间信息。
pub fn guard_num_range(key: &str) -> Option<(f64, f64, bool, bool)> {
    GUARD_NUM_RANGES
        .iter()
        .find(|(k, _, _, _, _)| *k == key)
        .map(|(_, lo, hi, allow_none, must_int)| (*lo, *hi, *allow_none, *must_int))
}

/// `physics.guards` 允许的全部键（数值键 + 布尔键 + `shrink_leg_col_kinds`）。
pub fn is_guard_key(key: &str) -> bool {
    guard_num_range(key).is_some()
        || GUARD_BOOL_KEYS.contains(&key)
        || key == "shrink_leg_col_kinds"
}

/// 空规则目录中自动写入的示例文件名。
pub const EXAMPLE_FILENAME: &str = "example.json.disabled";

/// 写入空规则目录的示例模板；与 Python `EXAMPLE_CONTENT` 逐字一致。
pub const EXAMPLE_CONTENT: &str = r#"{
  "version": 1,
  "name": "自定义规则示例（改名为 .json 即生效）",
  "description": "本文件以 .disabled 结尾默认不生效；复制并改名为 my_rules.json 后在规则管理中点击「重新加载」即可生效。",
  "when": null,
  "expressions": {
    "combos": {
      "sad": {
        "eye": {
          "prepend": [["示例哭眼", 0.6]]
        }
      }
    },
    "extras": {
      "hide_highlight_exact_mats": {
        "append": ["my_eye_hi"]
      }
    }
  },
  "physics": {
    "policies": {
      "hair": {
        "drag": 0.65
      }
    }
  }
}
"#;
