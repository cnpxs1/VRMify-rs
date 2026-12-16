//! 表情展开后的中间结构（对应 Python `expressions._flatten_morphs` 的返回值）。
//!
//! Python 版把每个表情整理成四元组
//! `(名字, {顶点: (dx, dy, dz)}, [(材质号, 运算, 28 值, 比率)], {顶点: (du, dv)})`；
//! 这里的 [`FlatMorph`] 与之逐项对应。表情阶段（expressions）和材质阶段
//! （materials）都会读取它：材质阶段只看 [`FlatMorph::ops`] 来判断材质表情
//! 能否改变 alpha 或颜色，表情阶段还要用顶点 / UV 偏移生成 morph target 和
//! 贴图变换绑定。
//!
//! ## 与 Python 的少量差异
//!
//! * 顶点偏移与 UV 偏移使用 `BTreeMap<usize, _>`：查找与遍历的语义不变，但
//!   遍历顺序按顶点号升序，而不是 Python `dict` 的插入顺序。偏移量按顶点号
//!   写入 target，顺序不影响结果；如果后续某个算法依赖插入顺序，需要在这里
//!   改成有序列表。
//! * 材质表情的 28 个值用固定的 `[f32; 28]` 保存，与 PMX 文件里的单精度一致。
//! * 比率 `rate` 用 `f64`（对应 Python float），乘算 / 加算按 f64 计算。

use std::collections::BTreeMap;

/// 一条作用在材质上的材质表情操作项（对应 Python 元组
/// `(材质号, 运算, 28 个值, 比率)`）。
///
/// * `mat`：PMX 材质序号；`-1` 表示作用到全部材质。
/// * `op`：0 = 乘算（基础 × 值），1 = 加算（基础 + 值）。
/// * `values`：PMX 材质表情的 28 个值，`[0..4]` 是漫反射 RGBA，`[8..11]` 是环境色。
/// * `rate`：组表情展开时的累计比率；直接材质表情为 1.0。
#[derive(Clone, Debug, PartialEq)]
pub struct MaterialOp {
    /// PMX 材质序号；`-1` 表示所有材质。
    pub mat: i32,
    /// 运算：0 乘算、1 加算。
    pub op: u8,
    /// 材质表情的 28 个值。
    pub values: [f32; 28],
    /// 组表情的插值比率（权重）。
    pub rate: f64,
}

/// 展开后的一个表情：顶点偏移、材质操作和 UV 偏移（对应 Python
/// `_flatten_morphs` 列表里的一个四元组）。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FlatMorph {
    /// 表情名（PMX 表情名）。
    pub name: String,
    /// 顶点号 → 顶点偏移 `(dx, dy, dz)`（已烘焙骨骼表情与组表情）。
    pub deltas: BTreeMap<usize, [f32; 3]>,
    /// 材质表情操作项（组表情已按比率展开）。
    pub ops: Vec<MaterialOp>,
    /// 顶点号 → UV 偏移 `(du, dv)`。
    pub uvs: BTreeMap<usize, [f32; 2]>,
}

impl FlatMorph {
    /// 按 Python 四元组的顺序构造一个展开表情。
    pub fn new(
        name: impl Into<String>,
        deltas: BTreeMap<usize, [f32; 3]>,
        ops: Vec<MaterialOp>,
        uvs: BTreeMap<usize, [f32; 2]>,
    ) -> Self {
        FlatMorph {
            name: name.into(),
            deltas,
            ops,
            uvs,
        }
    }

    /// 三项都为空时，`_flatten_morphs` 不会把这个表情放进列表。
    pub fn is_empty(&self) -> bool {
        self.deltas.is_empty() && self.ops.is_empty() && self.uvs.is_empty()
    }
}
