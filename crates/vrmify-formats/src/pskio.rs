//! PSK / PSKX（Unreal ActorX）读取器。
//!
//! 纯 Rust 实现，不需要 Blender / UE / FBX SDK。移植自 `formats/pskio.py`。
//! 二进制布局以 DarklightGames/io_scene_psk_psa 的 psk_psa_py 为准，并由本项目
//! 实测的样本文件（含 FACE3200 / VERTEXCOLOR / MRPHINFO / MRPHDATA 等扩展块）
//! 逐字段复核过。
//!
//! # 文件结构
//!
//! 整份文件是「块（section）」的线性序列，每个块头 32 字节：
//!
//! ```text
//! struct Section { char name[20]; int32 type_flags; int32 data_size;
//!                  int32 data_count; }
//! ```
//!
//! 紧接 `data_size * data_count` 字节的数据。块名与记录布局如下
//! （offset 都是相对记录开头）：
//!
//! | 块名 | 记录 | 布局 |
//! | --- | --- | --- |
//! | `PNTS0000` | Vector3 | 12 字节 x,y,z，顶点（绑定姿势，物体空间） |
//! | `VTXW0000` | Wedge16 / Wedge32 | `uint32 point_index; float u, v; uint32 material_index`（16 字节）；老式 12 字节为 `uint16 point_index; float u, v` |
//! | `FACE0000` | Face16 | `uint16 i[3]; uint8 mat; uint8 aux; int32 smoothing` |
//! | `FACE3200` | Face32 | `uint32 i[3]; uint8 mat; uint8 aux; int32 smoothing`（紧凑排列） |
//! | `MATT0000` | Material | `char name[64]; int32 ×6` |
//! | `REFSKELT` | Bone | `char name[64]; int32 flags; int32 children_count; int32 parent_index; Quat rotation(x,y,z,w); Vector3 location; float length; Vector3 size` |
//! | `RAWWEIGHTS` | Weight | `float weight; int32 point_index; int32 bone_index` |
//! | `VTXNORMS` | Vector3 | 12 字节顶点法线 |
//! | `VERTEXCOLOR` | Color | 4 字节 r,g,b,a |
//! | `EXTRAUVS*` | Vector2 | 8 字节附加 UV（pskx，可有多套） |
//! | `MRPHINFO` | MorphInfo | `char name[64]; int32 vertex_count` |
//! | `MRPHDATA` | MorphData | `Vector3 position_delta; Vector3 tangent_z_delta; int32 point_index` |
//!
//! 两个实测坑（都已处理）：
//!
//! 1. 部分游戏导出的文件在真正的 PSK 数据前面多写了 32 字节外层头（又是一个
//!    `ACTRHEAD`，`type_flags` 位置放的是版本号 20220723）。按块序列顺序读即可
//!    自然跳过：外层 `ACTRHEAD` 的 `data_count=0`，读完就落到第二个
//!    `ACTRHEAD` 上。
//! 2. 四元数要取共轭（`(x,y,z,w)` → 取 `(x,y,z)` 的负号）后才是引擎常用右手系下
//!    的旋转；不共轭的话骨骼世界坐标会整条链歪出去（实测头骨能偏 30 多个单位）。

use std::path::Path;

/// 一根 PSK 骨骼。
///
/// `rotation` / `location` 都是**相对父骨骼**的局部值；四元数顺序为
/// `(x, y, z, w)`。`parent_index` 为负数（或越界）时视为根骨骼。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PskBone {
    pub name: String,
    pub flags: i32,
    pub children_count: i32,
    pub parent_index: i32,
    /// 四元数 `(x, y, z, w)`。
    pub rotation: [f32; 4],
    /// 相对父骨骼的位移 `(x, y, z)`。
    pub location: [f32; 3],
    pub length: f32,
    /// 骨骼包围盒尺寸 `(x, y, z)`。
    pub size: [f32; 3],
}

/// 一个 PSK 材质（`MATT0000` 记录）。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PskMaterial {
    pub name: String,
    pub texture_index: i32,
    pub poly_flags: i32,
    pub aux_material: i32,
    pub aux_flags: i32,
    pub lod_bias: i32,
    pub lod_style: i32,
}

/// 一个表情目标：名字 + 顶点位移列表 `(point_index, (dx, dy, dz))`。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PskMorph {
    pub name: String,
    pub offsets: Vec<(i32, [f32; 3])>,
}

/// 一个楔子（顶点在某个材质 / UV 下的副本）。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PskWedge {
    /// 指向 `Psk::points` 的下标（16 位老格式读入后是 0..=65535）。
    pub point_index: u32,
    pub u: f32,
    pub v: f32,
    pub material_index: u32,
}

/// 一个三角面：三个楔子下标 + 材质下标。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PskFace {
    pub indices: [u32; 3],
    pub material_index: u32,
}

/// 一条骨骼权重：`(weight, point_index, bone_index)`。
///
/// 权重是按**顶点（point）**索引的，不是按楔子索引的。
pub type PskWeight = (f32, i32, i32);

/// 一份解析后的 PSK / PSKX 数据。
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Psk {
    /// 顶点（绑定姿势，物体空间）。
    pub points: Vec<[f32; 3]>,
    /// 楔子：每个楔子对应一个 PMX 顶点（UV / 材质分流都在楔子上）。
    pub wedges: Vec<PskWedge>,
    /// 三角面。
    pub faces: Vec<PskFace>,
    pub materials: Vec<PskMaterial>,
    pub bones: Vec<PskBone>,
    /// 骨骼权重（按 point 索引）。
    pub weights: Vec<PskWeight>,
    pub normals: Vec<[f32; 3]>,
    pub colors: Vec<[u8; 4]>,
    /// 额外 UV 套：`extra_uvs[套][楔子下标]`。
    pub extra_uvs: Vec<Vec<(f32, f32)>>,
    pub morphs: Vec<PskMorph>,
    /// 索引用的是 `FACE3200`（32 位）还是 `FACE0000`（16 位）。
    pub face32: bool,
}

impl Psk {
    /// 是否带顶点法线。
    pub fn has_normals(&self) -> bool {
        !self.normals.is_empty()
    }

    /// 是否带表情。
    pub fn has_morphs(&self) -> bool {
        !self.morphs.is_empty()
    }
}

/// 四元数 `(x, y, z, w)` → 3×3 旋转矩阵（行主序，列向量约定 `v' = M · v`）。
///
/// 与 `bone_world` / `_mvec` / `_mmul` 一致，别写成转置。校验：绕 Z 轴 +90° 的
/// 四元数 `(0, 0, 0.7071, 0.7071)` 应把 `(1, 0, 0)` 变成 `(0, 1, 0)`。
pub fn quat_to_matrix(q: [f64; 4]) -> [f64; 9] {
    let (x, y, z, w) = (q[0], q[1], q[2], q[3]);
    [
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y - z * w),
        2.0 * (x * z + y * w),
        2.0 * (x * y + z * w),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z - x * w),
        2.0 * (x * z - y * w),
        2.0 * (y * z + x * w),
        1.0 - 2.0 * (x * x + y * y),
    ]
}

/// 3×3 行主序矩阵乘法。
fn mmul(a: &[f64; 9], b: &[f64; 9]) -> [f64; 9] {
    let mut out = [0.0f64; 9];
    for r in 0..3 {
        for c in 0..3 {
            let mut s = 0.0;
            for k in 0..3 {
                s += a[r * 3 + k] * b[k * 3 + c];
            }
            out[r * 3 + c] = s;
        }
    }
    out
}

/// 3×3 矩阵乘列向量：`M · v`。
fn mvec(m: &[f64; 9], v: &[f64; 3]) -> [f64; 3] {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

/// 取共轭后的局部旋转矩阵：`(x, y, z, w)` → 用 `(-x, -y, -z, w)` 计算。
fn local_rotation(b: &PskBone) -> [f64; 9] {
    let q = b.rotation;
    quat_to_matrix([-(q[0] as f64), -(q[1] as f64), -(q[2] as f64), q[3] as f64])
}

fn local_position(b: &PskBone) -> [f64; 3] {
    [
        b.location[0] as f64,
        b.location[1] as f64,
        b.location[2] as f64,
    ]
}

fn calc_bone(
    bones: &[PskBone],
    wrot: &mut [Option<[f64; 9]>],
    wpos: &mut [Option<[f64; 3]>],
    state: &mut [u8],
    i: usize,
    depth: usize,
) {
    if state[i] == 2 || depth > 512 {
        return;
    }
    if state[i] == 1 {
        // 环：把这个节点当成根，别死循环。
        wrot[i] = Some(local_rotation(&bones[i]));
        wpos[i] = Some(local_position(&bones[i]));
        state[i] = 2;
        return;
    }
    state[i] = 1;
    let b = &bones[i];
    let r = local_rotation(b);
    let p = b.parent_index;
    let n = bones.len() as i32;
    if p < 0 || p >= n || p as usize == i {
        wrot[i] = Some(r);
        wpos[i] = Some(local_position(b));
    } else {
        let p = p as usize;
        calc_bone(bones, wrot, wpos, state, p, depth + 1);
        match (wrot[p], wpos[p]) {
            (Some(pr), Some(pt)) => {
                wrot[i] = Some(mmul(&pr, &r));
                let t = mvec(&pr, &local_position(b));
                wpos[i] = Some([pt[0] + t[0], pt[1] + t[1], pt[2] + t[2]]);
            }
            _ => {
                wrot[i] = Some(r);
                wpos[i] = Some(local_position(b));
            }
        }
    }
    state[i] = 2;
}

/// 算每根骨骼的世界（物体空间）旋转矩阵与位置。
///
/// PSK 的 `rotation` / `location` 都是**相对父骨骼**的局部值，世界值沿父链累乘。
/// 四元数先取共轭再转成矩阵（见模块文档第 2 点）。
///
/// 返回 `(world_rot, world_pos)`，都按骨骼下标索引；世界旋转是行主序 3×3 矩阵。
/// 父索引越界或自指时按根骨骼处理；遇到环时把环上先访问到的节点当成根。
pub fn bone_world(psk: &Psk) -> (Vec<[f64; 9]>, Vec<[f64; 3]>) {
    let bones = &psk.bones;
    let n = bones.len();
    let mut wrot: Vec<Option<[f64; 9]>> = vec![None; n];
    let mut wpos: Vec<Option<[f64; 3]>> = vec![None; n];
    let mut state = vec![0u8; n]; // 0 未算 / 1 计算中 / 2 已完成

    for i in 0..n {
        calc_bone(bones, &mut wrot, &mut wpos, &mut state, i, 0);
    }
    let mut out_rot = Vec::with_capacity(n);
    let mut out_pos = Vec::with_capacity(n);
    for i in 0..n {
        if wrot[i].is_none() {
            wrot[i] = Some(local_rotation(&bones[i]));
        }
        if wpos[i].is_none() {
            wpos[i] = Some(local_position(&bones[i]));
        }
        out_rot.push(wrot[i].unwrap());
        out_pos.push(wpos[i].unwrap());
    }
    (out_rot, out_pos)
}

// ------------------------------------------------------------------ 读取 ---

#[inline]
fn u16le(d: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([d[o], d[o + 1]])
}

#[inline]
fn u32le(d: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}

#[inline]
fn i32le(d: &[u8], o: usize) -> i32 {
    i32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}

#[inline]
fn f32le(d: &[u8], o: usize) -> f32 {
    f32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}

#[inline]
fn v3f(d: &[u8], o: usize) -> [f32; 3] {
    [f32le(d, o), f32le(d, o + 4), f32le(d, o + 8)]
}

/// 与 Python `_cstr` 等价：按 NUL 截断，再按 ASCII 解码；非 ASCII 字节逐个替换成 U+FFFD。
fn cstr_ascii(raw: &[u8]) -> String {
    let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    raw[..end]
        .iter()
        .map(|&b| if b < 0x80 { b as char } else { '\u{FFFD}' })
        .collect()
}

/// 读 .psk / .pskx 文件，返回 [`Psk`]。
///
/// 读取失败只有 IO 错误；块头不可信时按 Python 版的做法就地停止（返回已读到的部分）。
pub fn read_psk(path: impl AsRef<Path>) -> std::io::Result<Psk> {
    let data = std::fs::read(path)?;
    Ok(read_psk_bytes(&data))
}

/// 从内存字节读 .psk / .pskx，返回 [`Psk`]。
pub fn read_psk_bytes(data: &[u8]) -> Psk {
    let mut psk = Psk::default();
    let mut off = 0usize;
    let total = data.len();
    let mut morph_infos: Vec<(String, i32)> = Vec::new();
    let mut morph_raw: Vec<([f32; 3], [f32; 3], i32)> = Vec::new();

    while off + 32 <= total {
        let raw20 = &data[off..off + 20];
        let name: &[u8] = match raw20.iter().position(|&b| b == 0) {
            Some(i) => &raw20[..i],
            None => raw20,
        };
        if name.is_empty() || !name.iter().all(|&c| c > 32 && c < 127) {
            break; // 不是块头了（尾部填充 / 未知数据）
        }
        let _flags = i32le(data, off + 20);
        let dsize = i32le(data, off + 24);
        let dcount = i32le(data, off + 28);
        let body = off + 32;
        // 注意：ACTRHEAD 这类「空块」的 data_size/data_count 都是 0，不能因此
        // 判为块头不可信就中断，否则一上来就什么都读不到。
        if dsize < 0 || dcount < 0 {
            break;
        }
        let nbytes = dsize as i64 * dcount as i64;
        if body as i64 + nbytes > total as i64 {
            break; // 块头不可信，停在这里
        }
        let nm = std::str::from_utf8(name).unwrap_or("");
        let ds = dsize as usize;
        let dc = dcount as usize;

        if nm == "PNTS0000" && dsize >= 12 {
            psk.points = (0..dc).map(|i| v3f(data, body + i * ds)).collect();
        } else if nm == "VTXW0000" {
            if dsize >= 16 {
                psk.wedges = (0..dc)
                    .map(|i| {
                        let o = body + i * ds;
                        PskWedge {
                            point_index: u32le(data, o),
                            u: f32le(data, o + 4),
                            v: f32le(data, o + 8),
                            material_index: u32le(data, o + 12),
                        }
                    })
                    .collect();
            } else if dsize >= 12 {
                // 老式 16 位 point_index
                psk.wedges.reserve(dc);
                for i in 0..dc {
                    let o = body + i * ds;
                    psk.wedges.push(PskWedge {
                        point_index: u16le(data, o) as u32,
                        u: f32le(data, o + 4),
                        v: f32le(data, o + 8),
                        material_index: 0,
                    });
                }
            }
        } else if nm == "FACE0000" && dsize >= 12 {
            for i in 0..dc {
                let o = body + i * ds;
                psk.faces.push(PskFace {
                    indices: [
                        u16le(data, o) as u32,
                        u16le(data, o + 2) as u32,
                        u16le(data, o + 4) as u32,
                    ],
                    material_index: data[o + 6] as u32,
                });
            }
            psk.face32 = false;
        } else if nm == "FACE3200" && dsize >= 18 {
            for i in 0..dc {
                let o = body + i * ds;
                psk.faces.push(PskFace {
                    indices: [u32le(data, o), u32le(data, o + 4), u32le(data, o + 8)],
                    material_index: data[o + 12] as u32,
                });
            }
            psk.face32 = true;
        } else if nm == "MATT0000" && dsize >= 88 {
            for i in 0..dc {
                let o = body + i * ds;
                psk.materials.push(PskMaterial {
                    name: cstr_ascii(&data[o..o + 64]),
                    texture_index: i32le(data, o + 64),
                    poly_flags: i32le(data, o + 68),
                    aux_material: i32le(data, o + 72),
                    aux_flags: i32le(data, o + 76),
                    lod_bias: i32le(data, o + 80),
                    lod_style: i32le(data, o + 84),
                });
            }
        } else if nm == "REFSKELT" && dsize >= 120 {
            for i in 0..dc {
                let o = body + i * ds;
                psk.bones.push(PskBone {
                    name: cstr_ascii(&data[o..o + 64]),
                    flags: i32le(data, o + 64),
                    children_count: i32le(data, o + 68),
                    parent_index: i32le(data, o + 72),
                    rotation: [
                        f32le(data, o + 76),
                        f32le(data, o + 80),
                        f32le(data, o + 84),
                        f32le(data, o + 88),
                    ],
                    location: v3f(data, o + 92),
                    length: f32le(data, o + 104),
                    size: v3f(data, o + 108),
                });
            }
        } else if nm == "RAWWEIGHTS" && dsize >= 12 {
            psk.weights = (0..dc)
                .map(|i| {
                    let o = body + i * ds;
                    (f32le(data, o), i32le(data, o + 4), i32le(data, o + 8))
                })
                .collect();
        } else if nm == "VTXNORMS" && dsize >= 12 {
            psk.normals = (0..dc).map(|i| v3f(data, body + i * ds)).collect();
        } else if nm == "VERTEXCOLOR" && dsize >= 4 {
            psk.colors = (0..dc)
                .map(|i| {
                    let o = body + i * ds;
                    [data[o], data[o + 1], data[o + 2], data[o + 3]]
                })
                .collect();
        } else if nm == "MRPHINFO" && dsize >= 68 {
            for i in 0..dc {
                let o = body + i * ds;
                morph_infos.push((cstr_ascii(&data[o..o + 64]), i32le(data, o + 64)));
            }
        } else if nm == "MRPHDATA" && dsize >= 28 {
            for i in 0..dc {
                let o = body + i * ds;
                morph_raw.push((v3f(data, o), v3f(data, o + 12), i32le(data, o + 24)));
            }
        } else if nm.starts_with("EXTRAUVS") && dsize >= 8 {
            let mut layer: Vec<(f32, f32)> = Vec::with_capacity(dc);
            for i in 0..dc {
                let o = body + i * ds;
                layer.push((f32le(data, o), f32le(data, o + 4)));
            }
            psk.extra_uvs.push(layer);
        }
        // 其余块（含 ACTRHEAD）直接按大小跳过。
        off = body + nbytes as usize;
    }

    // 16 位 point_index 的老工具会把高 16 位写成垃圾；点数还装得下 16 位时
    // 统一截掉高位（与 psk_psa_py 的 read_psk 同口径）。
    if !psk.points.is_empty() && psk.points.len() <= 65536 {
        for w in &mut psk.wedges {
            w.point_index &= 0xFFFF;
        }
    }

    // MRPHDATA 是按 MRPHINFO 的顺序连续排布的：第 i 个表情吃前 vertex_count 条。
    if !morph_infos.is_empty() && !morph_raw.is_empty() {
        let mut pos = 0usize;
        for (name, cnt) in &morph_infos {
            let take = (*cnt).max(0) as usize;
            let end = pos.saturating_add(take).min(morph_raw.len());
            let chunk = if pos < end {
                &morph_raw[pos..end]
            } else {
                &[][..]
            };
            pos += take;
            let offs: Vec<(i32, [f32; 3])> = chunk
                .iter()
                .filter(|(d, _tz, _pi)| {
                    (d[0] as f64).abs() + (d[1] as f64).abs() + (d[2] as f64).abs() > 1e-9
                })
                .map(|(d, _tz, pi)| (*pi, *d))
                .collect();
            if !offs.is_empty() {
                psk.morphs.push(PskMorph {
                    name: name.clone(),
                    offsets: offs,
                });
            }
        }
        if pos < morph_raw.len() {
            // 名字数和数据条数对不上，兜底塞成一个。
            let rest: Vec<(i32, [f32; 3])> = morph_raw[pos..]
                .iter()
                .filter(|(d, _tz, _pi)| {
                    (d[0] as f64).abs() + (d[1] as f64).abs() + (d[2] as f64).abs() > 1e-9
                })
                .map(|(d, _tz, pi)| (*pi, *d))
                .collect();
            if !rest.is_empty() {
                psk.morphs.push(PskMorph {
                    name: "morph_rest".to_string(),
                    offsets: rest,
                });
            }
        }
    }
    psk
}

#[cfg(test)]
mod tests {
    use super::*;

    fn section(name: &str, dsize: i32, dcount: i32, body: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(32 + body.len());
        let mut nm = [0u8; 20];
        let b = name.as_bytes();
        nm[..b.len()].copy_from_slice(b);
        out.extend_from_slice(&nm);
        out.extend_from_slice(&1_999_801i32.to_le_bytes());
        out.extend_from_slice(&dsize.to_le_bytes());
        out.extend_from_slice(&dcount.to_le_bytes());
        out.extend_from_slice(body);
        out
    }

    fn push_f32(out: &mut Vec<u8>, v: f32) {
        out.extend_from_slice(&v.to_le_bytes());
    }

    fn push_i32(out: &mut Vec<u8>, v: i32) {
        out.extend_from_slice(&v.to_le_bytes());
    }

    fn push_u32(out: &mut Vec<u8>, v: u32) {
        out.extend_from_slice(&v.to_le_bytes());
    }

    fn cstr64(s: &str) -> [u8; 64] {
        let mut b = [0u8; 64];
        let n = s.len().min(64);
        b[..n].copy_from_slice(&s.as_bytes()[..n]);
        b
    }

    /// 合成一份最小 PSK：2 个顶点、3 个楔子、1 个三角面、1 个材质、2 根骨骼、
    /// 1 条权重、1 套附加 UV、1 个表情。`face32` 控制面块，`extra_header` 加外层头。
    fn synth_psk(face32: bool, extra_header: bool) -> Vec<u8> {
        let mut buf = Vec::new();
        if extra_header {
            buf.extend(section("ACTRHEAD", 0, 0, &[]));
        }
        buf.extend(section("ACTRHEAD", 0, 0, &[]));

        let mut body = Vec::new();
        for p in [[0.0f32, 0.0, 0.0], [1.0, 2.0, 3.0]] {
            for x in p {
                push_f32(&mut body, x);
            }
        }
        buf.extend(section("PNTS0000", 12, 2, &body));

        // 楔子：第 0 个指向顶点 1（故意带上高 16 位垃圾，读取后应被截掉），第 1/2 个指向顶点 0。
        let mut body = Vec::new();
        for (pi, u, v, mi) in [
            (0x0001_0001u32, 0.25f32, 0.5f32, 0u32),
            (0, 0.75, 1.0, 0),
            (0, 0.125, 0.375, 0),
        ] {
            push_u32(&mut body, pi);
            push_f32(&mut body, u);
            push_f32(&mut body, v);
            push_u32(&mut body, mi);
        }
        buf.extend(section("VTXW0000", 16, 3, &body));

        let mut body = Vec::new();
        if face32 {
            for i in [0u32, 1, 2] {
                push_u32(&mut body, i);
            }
            body.push(0);
            body.push(0);
            push_i32(&mut body, 1);
            buf.extend(section("FACE3200", 18, 1, &body));
        } else {
            for i in [0u16, 1, 2] {
                body.extend_from_slice(&i.to_le_bytes());
            }
            body.push(0);
            body.push(0);
            push_i32(&mut body, 1);
            buf.extend(section("FACE0000", 12, 1, &body));
        }

        let mut body = Vec::new();
        body.extend_from_slice(&cstr64("M_Body"));
        for v in [7i32, 1, 2, 3, 4, 5] {
            push_i32(&mut body, v);
        }
        buf.extend(section("MATT0000", 88, 1, &body));

        // 骨骼：根在原点；子骨骼相对根平移 (1, 2, 3)，旋转是绕 Z +90° 的共轭。
        let mut body = Vec::new();
        body.extend_from_slice(&cstr64("Root"));
        for v in [11i32, 1, -1] {
            push_i32(&mut body, v);
        }
        for v in [0.0f32, 0.0, 0.0, 1.0] {
            push_f32(&mut body, v);
        }
        for v in [1.0f32, 2.0, 3.0] {
            push_f32(&mut body, v);
        }
        push_f32(&mut body, 1.0);
        for v in [1.0f32, 1.0, 1.0] {
            push_f32(&mut body, v);
        }
        body.extend_from_slice(&cstr64("Child"));
        for v in [22i32, 0, 0] {
            push_i32(&mut body, v);
        }
        // 共轭后的 +90° Z 旋转：(0, 0, -0.7071068, 0.7071068)
        for v in [0.0f32, 0.0, -0.707_106_8, 0.707_106_8] {
            push_f32(&mut body, v);
        }
        for v in [4.0f32, 0.0, 0.0] {
            push_f32(&mut body, v);
        }
        push_f32(&mut body, 2.0);
        for v in [2.0f32, 2.0, 2.0] {
            push_f32(&mut body, v);
        }
        buf.extend(section("REFSKELT", 120, 2, &body));

        let mut body = Vec::new();
        push_f32(&mut body, 0.75);
        push_i32(&mut body, 1);
        push_i32(&mut body, 1);
        buf.extend(section("RAWWEIGHTS", 12, 1, &body));

        let mut body = Vec::new();
        for n in [[0.0f32, 0.0, 1.0], [0.0, 1.0, 0.0]] {
            for x in n {
                push_f32(&mut body, x);
            }
        }
        buf.extend(section("VTXNORMS", 12, 2, &body));

        buf.extend(section(
            "VERTEXCOLOR",
            4,
            2,
            &[10, 20, 30, 40, 50, 60, 70, 80],
        ));

        let mut body = Vec::new();
        for (u, v) in [(0.1f32, 0.2f32), (0.3, 0.4), (0.5, 0.6)] {
            push_f32(&mut body, u);
            push_f32(&mut body, v);
        }
        buf.extend(section("EXTRAUVS0", 8, 3, &body));

        // 两个表情：blink 有 2 条（其中 1 条位移为 0，应被过滤），多余的一条归入 morph_rest。
        let mut body = Vec::new();
        body.extend_from_slice(&cstr64("blink"));
        push_i32(&mut body, 2);
        buf.extend(section("MRPHINFO", 68, 1, &body));

        let mut body = Vec::new();
        for (d, tz, pi) in [
            ([0.0f32, 0.0, -1.5], [0.0f32, 0.0, 0.0], 1i32),
            ([0.0f32, 0.0, 0.0], [0.1f32, 0.2, 0.3], 0i32),
            ([0.5f32, -0.25, 0.0], [0.0f32, 0.0, 0.0], 0i32),
        ] {
            for x in d {
                push_f32(&mut body, x);
            }
            for x in tz {
                push_f32(&mut body, x);
            }
            push_i32(&mut body, pi);
        }
        buf.extend(section("MRPHDATA", 28, 3, &body));
        buf
    }

    #[test]
    fn face16_full_parse() {
        let data = synth_psk(false, true);
        let m = read_psk_bytes(&data);
        assert!(!m.face32);
        assert_eq!(m.points, vec![[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]]);
        assert_eq!(m.wedges.len(), 3);
        // 高 16 位垃圾被截掉
        assert_eq!(m.wedges[0].point_index, 1);
        assert_eq!(m.wedges[0].u, 0.25);
        assert_eq!(m.wedges[0].material_index, 0);
        assert_eq!(m.wedges[2].point_index, 0);
        assert_eq!(m.faces.len(), 1);
        assert_eq!(m.faces[0].indices, [0, 1, 2]);
        assert_eq!(m.faces[0].material_index, 0);
        assert_eq!(m.materials.len(), 1);
        assert_eq!(m.materials[0].name, "M_Body");
        assert_eq!(
            (
                m.materials[0].texture_index,
                m.materials[0].poly_flags,
                m.materials[0].aux_material,
                m.materials[0].aux_flags,
                m.materials[0].lod_bias,
                m.materials[0].lod_style
            ),
            (7, 1, 2, 3, 4, 5)
        );
        assert_eq!(m.bones.len(), 2);
        assert_eq!(m.bones[0].name, "Root");
        assert_eq!(m.bones[0].flags, 11);
        assert_eq!(m.bones[0].children_count, 1);
        assert_eq!(m.bones[0].parent_index, -1);
        assert_eq!(m.bones[0].location, [1.0, 2.0, 3.0]);
        assert_eq!(m.bones[0].length, 1.0);
        assert_eq!(m.bones[0].size, [1.0, 1.0, 1.0]);
        assert_eq!(m.bones[1].parent_index, 0);
        assert_eq!(m.bones[1].length, 2.0);
        assert_eq!(m.bones[1].size, [2.0, 2.0, 2.0]);
        assert_eq!(m.weights, vec![(0.75, 1, 1)]);
        assert_eq!(m.normals.len(), 2);
        assert!(m.has_normals());
        assert_eq!(m.colors.len(), 2);
        assert_eq!(m.colors[1], [50, 60, 70, 80]);
        assert_eq!(m.extra_uvs.len(), 1);
        assert_eq!(m.extra_uvs[0][2], (0.5, 0.6));
        assert!(m.has_morphs());
        assert_eq!(m.morphs.len(), 2);
        assert_eq!(m.morphs[0].name, "blink");
        // 零位移被过滤，剩下 1 条
        assert_eq!(m.morphs[0].offsets, vec![(1, [0.0, 0.0, -1.5])]);
        assert_eq!(m.morphs[1].name, "morph_rest");
        assert_eq!(m.morphs[1].offsets, vec![(0, [0.5, -0.25, 0.0])]);
    }

    #[test]
    fn face32_and_wedge16_variants() {
        let mut data = synth_psk(true, false);
        let m = read_psk_bytes(&data);
        assert!(m.face32);
        assert_eq!(m.faces[0].indices, [0, 1, 2]);

        // 只保留头部 + 一个 12 字节老式楔子块：point_index 是 uint16、材质恒为 0
        data = Vec::new();
        data.extend(section("ACTRHEAD", 0, 0, &[]));
        let mut body = Vec::new();
        for p in [[0.0f32, 0.0, 0.0], [1.0, 2.0, 3.0]] {
            for x in p {
                push_f32(&mut body, x);
            }
        }
        data.extend(section("PNTS0000", 12, 2, &body));
        let mut body = Vec::new();
        body.extend_from_slice(&1u16.to_le_bytes());
        body.extend_from_slice(&[0, 0]); // 12 字节记录：point_index 后面有 2 字节对齐填充
        push_f32(&mut body, 0.5);
        push_f32(&mut body, 0.25);
        data.extend(section("VTXW0000", 12, 1, &body));
        let m = read_psk_bytes(&data);
        assert_eq!(m.wedges.len(), 1);
        assert_eq!(m.wedges[0].point_index, 1);
        assert_eq!(m.wedges[0].material_index, 0);
        assert_eq!(m.wedges[0].u, 0.5);
        assert_eq!(m.wedges[0].v, 0.25);
    }

    #[test]
    fn stops_at_garbage_header_and_ignores_tail() {
        let mut data = synth_psk(false, false);
        data.extend_from_slice(&[0u8; 16]);
        let m = read_psk_bytes(&data);
        assert_eq!(m.points.len(), 2);

        // 截断的文件：块头声明的数据超出文件，读完前面的块就停
        let cut = data.len() - 40;
        let m = read_psk_bytes(&data[..cut]);
        assert!(m.points.len() >= 2);

        // 小于一个块头
        assert_eq!(read_psk_bytes(b"junk").points.len(), 0);
    }

    #[test]
    fn quat_to_matrix_rotates_by_90_about_z() {
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let m = quat_to_matrix([0.0, 0.0, s, s]);
        let v = mvec(&m, &[1.0, 0.0, 0.0]);
        assert!((v[0]).abs() < 1e-12);
        assert!((v[1] - 1.0).abs() < 1e-12);
        assert!(v[2].abs() < 1e-12);
    }

    #[test]
    fn bone_world_matches_chain() {
        let data = synth_psk(false, false);
        let m = read_psk_bytes(&data);
        let (_rot, pos) = bone_world(&m);
        assert_eq!(m.bones.len(), 2);
        assert_eq!(pos[0], [1.0, 2.0, 3.0]);
        // PSK 的局部平移用父骨骼旋转（这里是单位阵）：(1,2,3) + (4,0,0) = (5,2,3)。
        // 子骨骼自己的旋转只影响它的子骨骼与 wrot[1]。
        assert!((pos[1][0] - 5.0).abs() < 1e-5);
        assert!((pos[1][1] - 2.0).abs() < 1e-5);
        assert!((pos[1][2] - 3.0).abs() < 1e-5);
    }

    #[test]
    fn bone_world_cycle_and_invalid_parent_do_not_hang() {
        let mut m = Psk::default();
        m.bones.push(PskBone {
            name: "a".into(),
            parent_index: 1,
            rotation: [0.0, 0.0, 0.0, 1.0],
            location: [1.0, 0.0, 0.0],
            ..Default::default()
        });
        m.bones.push(PskBone {
            name: "b".into(),
            parent_index: 0,
            rotation: [0.0, 0.0, 0.0, 1.0],
            location: [0.0, 1.0, 0.0],
            ..Default::default()
        });
        m.bones.push(PskBone {
            name: "c".into(),
            parent_index: 99,
            rotation: [0.0, 0.0, 0.0, 1.0],
            location: [5.0, 0.0, 0.0],
            ..Default::default()
        });
        let (_rot, pos) = bone_world(&m);
        assert_eq!(pos.len(), 3);
        // 环中被先展开的 b 以 a 为根：b 世界 = (1,1,0)
        assert_eq!(pos[1], [1.0, 1.0, 0.0]);
        // 越界父索引按根骨骼处理
        assert_eq!(pos[2], [5.0, 0.0, 0.0]);
    }

    #[test]
    fn cstr_stops_at_nul_and_replaces_non_ascii() {
        let raw = b"abc\0def";
        assert_eq!(cstr_ascii(raw), "abc");
        assert_eq!(cstr_ascii(b"ab\xff"), "ab\u{FFFD}");
    }
}
