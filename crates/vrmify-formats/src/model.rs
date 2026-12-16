//! PMX 的规范内存模型。
//!
//! 字段名刻意与 `formats.pmxio.read_pmx` 返回的 Python dict 保持一致，
//! 便于把移植后的算法与原版逐行对照。

use serde::{Deserialize, Serialize};

pub type V2 = [f32; 2];
pub type V3 = [f32; 3];
pub type V4 = [f32; 4];

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Vertex {
    pub pos: V3,
    pub normal: V3,
    pub uv: V2,
    pub add_uv: Vec<V4>,
    /// 0 BDEF1、1 BDEF2、2 BDEF4、3 SDEF、4 QDEF
    pub wtype: u8,
    pub wbones: Vec<i32>,
    /// BDEF1 没有权重列表（隐式权重为 1）；其它类型每根骨骼一个权重。
    pub wweights: Vec<f32>,
    pub sdef: Option<[V3; 3]>,
    pub edge: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Material {
    pub name: String,
    pub name_en: String,
    pub diffuse: V4,
    pub specular: V3,
    pub shininess: f32,
    pub ambient: V3,
    pub flag: u8,
    pub edge_color: V4,
    pub edge_size: f32,
    pub tex: i32,
    pub sph: i32,
    pub sph_mode: u8,
    pub toon_flag: u8,
    pub toon: i32,
    pub memo: String,
    pub faces: i32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum Tail {
    Bone(i32),
    Offset(V3),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct IkLink {
    pub bone: i32,
    pub min: Option<V3>,
    pub max: Option<V3>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Ik {
    pub target: i32,
    pub iterations: i32,
    pub limit_angle: f32,
    pub links: Vec<IkLink>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Bone {
    pub name: String,
    pub name_en: String,
    pub pos: V3,
    pub parent: i32,
    pub layer: i32,
    pub flag: u16,
    /// tail_kind = 1 表示 tail 是骨骼索引，0 表示 tail 是坐标位置。
    pub tail_kind: u8,
    pub tail: Tail,
    pub inherit_rot: Option<(i32, f32)>,
    pub inherit_mov: Option<(i32, f32)>,
    pub fixed_axis: Option<V3>,
    pub local_axis: Option<(V3, V3)>,
    pub external: Option<i32>,
    pub ik: Option<Ik>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum MorphOffset {
    /// kind 1：顶点表情；index 是无符号顶点索引
    Vertex { index: u32, value: V3 },
    /// kind 3..=7（UV / 追加 UV）；index 是无符号顶点索引
    Uv { index: u32, value: V4 },
    /// kind 0：组
    Group { index: i32, value: f32 },
    /// kind 2：骨骼姿势表情
    Bone {
        index: i32,
        translation: V3,
        rotation: V4,
    },
    /// kind 8：材质表情，28 个 float
    Material {
        index: i32,
        op: u8,
        values: [f32; 28],
    },
    /// kind 9：翻转
    Flip { index: i32, value: f32 },
    /// kind 10：冲击
    Impulse {
        index: i32,
        local: u8,
        velocity: V3,
        torque: V3,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Morph {
    pub name: String,
    pub name_en: String,
    pub panel: u8,
    pub kind: u8,
    pub offsets: Vec<MorphOffset>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Frame {
    pub name: String,
    pub name_en: String,
    pub special: u8,
    pub items: Vec<(u8, i32)>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RigidBody {
    pub name: String,
    pub name_en: String,
    pub bone: i32,
    pub group: u8,
    pub mask: u16,
    pub shape: u8,
    pub size: V3,
    pub pos: V3,
    pub rot: V3,
    pub mass: f32,
    pub move_damp: f32,
    pub rot_damp: f32,
    pub repulsion: f32,
    pub friction: f32,
    pub mode: u8,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Joint {
    pub name: String,
    pub name_en: String,
    pub r#type: u8,
    pub rb_a: i32,
    pub rb_b: i32,
    pub pos: V3,
    pub rot: V3,
    pub move_min: V3,
    pub move_max: V3,
    pub rot_min: V3,
    pub rot_max: V3,
    pub spring_move: V3,
    pub spring_rot: V3,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Model {
    pub version: f32,
    /// 0 = UTF-16LE，1 = UTF-8
    pub enc: u8,
    pub add_uv: u8,
    /// [顶点, 纹理, 材质, 骨骼, 表情, 刚体] 的索引宽度
    pub sizes: [u8; 6],
    pub name: String,
    pub name_en: String,
    pub comment: String,
    pub comment_en: String,
    pub vertices: Vec<Vertex>,
    /// 展平的三角形索引列表。
    pub faces: Vec<u32>,
    pub textures: Vec<String>,
    pub materials: Vec<Material>,
    pub bones: Vec<Bone>,
    pub morphs: Vec<Morph>,
    pub frames: Vec<Frame>,
    pub rigid_bodies: Vec<RigidBody>,
    pub joints: Vec<Joint>,
    #[serde(default)]
    pub soft_bodies: Option<i32>,
    /// PMX 结构之后被识别为尾部文字或全零填充的字节：(字节数, 文字)。
    /// `None` 表示文件恰好结束。
    #[serde(default)]
    pub trailing: Option<(usize, Option<String>)>,
    #[serde(default)]
    pub consumed: usize,
    #[serde(default)]
    pub filesize: usize,
}

impl Model {
    pub fn new(name: &str) -> Self {
        Model {
            version: 2.0,
            enc: 0,
            add_uv: 0,
            sizes: [1, 1, 1, 1, 1, 1],
            name: name.to_string(),
            name_en: name.to_string(),
            comment: String::new(),
            comment_en: String::new(),
            vertices: Vec::new(),
            faces: Vec::new(),
            textures: Vec::new(),
            materials: Vec::new(),
            bones: Vec::new(),
            morphs: Vec::new(),
            frames: Vec::new(),
            rigid_bodies: Vec::new(),
            joints: Vec::new(),
            soft_bodies: None,
            trailing: None,
            consumed: 0,
            filesize: 0,
        }
    }
}
