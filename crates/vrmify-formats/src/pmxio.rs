//! PMX 读取器 —— 移植自 `formats/pmxio.py` 的读取路径。
//!
//! Python 版有 compact 顶点表快速路径；本移植始终构造直白的
//! `Vec<Vertex>`，算法能观察到的值完全相同。

use crate::model::*;

#[derive(Debug, thiserror::Error)]
pub enum PmxError {
    #[error("{0}")]
    Format(String),
    #[error("读取失败：{0}")]
    Io(#[from] std::io::Error),
}

type Result<T> = std::result::Result<T, PmxError>;

const ENC_UTF16: u8 = 0;

fn is_text_char(c: char) -> bool {
    let o = c as u32;
    o == 0x09
        || o == 0x0A
        || o == 0x0D
        || (0x20..=0x7E).contains(&o)
        || (0xA0..=0xFF).contains(&o)
        || (0x2000..=0x206F).contains(&o)
        || (0x2100..=0x214F).contains(&o)
        || (0x2500..=0x26FF).contains(&o)
        || (0x3000..=0x30FF).contains(&o)
        || (0x4E00..=0x9FFF).contains(&o)
        || (0xAC00..=0xD7A3).contains(&o)
        || (0xFF01..=0xFF60).contains(&o)
        || (0xFF65..=0xFF9F).contains(&o)
}

fn utf16_looks_text(s: &str) -> bool {
    if s.chars().count() < 4
        || s.contains('\0')
        || !s
            .chars()
            .all(|c| c.is_ascii_graphic() || !c.is_control() || "\r\n\t".contains(c))
    {
        return false;
    }
    let n = s.chars().count();
    let good = s.chars().filter(|c| is_text_char(*c)).count();
    if (n < 12 && good < n) || (good as f64 / n as f64) < 0.9 {
        return false;
    }
    let has_hangul = s.chars().any(|c| ('\u{AC00}'..='\u{D7A3}').contains(&c));
    let has_kana = s.chars().any(|c| ('\u{3040}'..='\u{30FF}').contains(&c));
    if has_hangul && has_kana {
        return false;
    }
    let has_cjk = s.chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c));
    let has_ascii_or_punct = s.chars().any(|c| {
        let o = c as u32;
        o < 0x100 || (0x2000..=0x303F).contains(&o) || (0xFF01..=0xFF60).contains(&o)
    });
    if has_hangul && has_cjk && !has_ascii_or_punct {
        return false;
    }
    true
}

fn decode_utf16le(bytes: &[u8]) -> String {
    let mut units: Vec<u16> = Vec::with_capacity(bytes.len() / 2 + 1);
    let mut it = bytes.chunks_exact(2);
    for b in &mut it {
        units.push(u16::from_le_bytes([b[0], b[1]]));
    }
    let mut s = String::from_utf16_lossy(&units);
    if !it.remainder().is_empty() {
        s.push('\u{FFFD}');
    }
    s
}

fn trailing_text(extra: &[u8]) -> Option<String> {
    if extra.iter().all(|b| *b == 0) {
        return Some(String::new());
    }
    // UTF-8：去掉首尾 NUL/空白/换行，要求内部无 NUL 且全部可打印
    if let Ok(s) = std::str::from_utf8(extra) {
        let s =
            s.trim_matches(|c: char| c == '\0' || c == ' ' || c == '\r' || c == '\n' || c == '\t');
        if s.chars().count() >= 4
            && !s.contains('\0')
            && s.chars().all(|c| !c.is_control() || "\r\n\t".contains(c))
        {
            return Some(s.chars().take(80).collect());
        }
    }
    if extra.len() % 2 == 0 {
        let raw = if extra.starts_with(&[0xFF, 0xFE]) {
            &extra[2..]
        } else {
            extra
        };
        let s = decode_utf16le(raw);
        let s =
            s.trim_matches(|c: char| c == '\0' || c == ' ' || c == '\r' || c == '\n' || c == '\t');
        if utf16_looks_text(s) {
            return Some(s.chars().take(80).collect());
        }
    }
    None
}

struct Reader<'a> {
    d: &'a [u8],
    p: usize,
    enc: u8,
    sec: String,
}

impl<'a> Reader<'a> {
    fn new(d: &'a [u8]) -> Self {
        Reader {
            d,
            p: 0,
            enc: 1,
            sec: "头部".to_string(),
        }
    }

    #[inline]
    fn need(&self, n: usize, what: &str) -> Result<()> {
        if self.p + n > self.d.len() {
            return Err(PmxError::Format(format!(
                "PMX 解析错位（段落：{}）：读取「{}」时越过文件末尾（偏移 {} / 文件 {} 字节）",
                self.sec,
                what,
                self.p,
                self.d.len()
            )));
        }
        Ok(())
    }

    #[inline]
    fn i32(&mut self, what: &str) -> Result<i32> {
        self.need(4, what)?;
        let v = i32::from_le_bytes(self.d[self.p..self.p + 4].try_into().unwrap());
        self.p += 4;
        Ok(v)
    }

    #[inline]
    fn u8(&mut self, what: &str) -> Result<u8> {
        self.need(1, what)?;
        let v = self.d[self.p];
        self.p += 1;
        Ok(v)
    }

    #[inline]
    fn u16(&mut self, what: &str) -> Result<u16> {
        self.need(2, what)?;
        let v = u16::from_le_bytes(self.d[self.p..self.p + 2].try_into().unwrap());
        self.p += 2;
        Ok(v)
    }

    #[inline]
    fn f32(&mut self, what: &str) -> Result<f32> {
        self.need(4, what)?;
        let v = f32::from_le_bytes(self.d[self.p..self.p + 4].try_into().unwrap());
        self.p += 4;
        Ok(v)
    }

    fn text(&mut self, what: &str) -> Result<String> {
        let n = self.i32(what)?;
        if n < 0 || self.p + n as usize > self.d.len() {
            return Err(PmxError::Format(format!(
                "PMX 解析错位（段落：{}）：「{}」长度 {} 超出文件剩余字节（偏移 {} / {}）",
                self.sec,
                what,
                n,
                self.p,
                self.d.len()
            )));
        }
        let bytes = &self.d[self.p..self.p + n as usize];
        self.p += n as usize;
        if self.enc == ENC_UTF16 {
            Ok(decode_utf16le(bytes))
        } else {
            Ok(String::from_utf8_lossy(bytes).into_owned())
        }
    }

    #[inline]
    fn idx(&mut self, size: u8, signed: bool, what: &str) -> Result<i32> {
        self.need(size as usize, what)?;
        let v = match (size, signed) {
            (1, true) => self.d[self.p] as i8 as i32,
            (1, false) => self.d[self.p] as i32,
            (2, true) => i16::from_le_bytes(self.d[self.p..self.p + 2].try_into().unwrap()) as i32,
            (2, false) => u16::from_le_bytes(self.d[self.p..self.p + 2].try_into().unwrap()) as i32,
            _ => {
                let x = i32::from_le_bytes(self.d[self.p..self.p + 4].try_into().unwrap());
                if signed {
                    x
                } else {
                    x as u32 as i32
                }
            }
        };
        self.p += size as usize;
        Ok(v)
    }

    fn v2(&mut self, what: &str) -> Result<V2> {
        Ok([self.f32(what)?, self.f32(what)?])
    }
    fn v3(&mut self, what: &str) -> Result<V3> {
        Ok([self.f32(what)?, self.f32(what)?, self.f32(what)?])
    }
    fn v4(&mut self, what: &str) -> Result<V4> {
        Ok([
            self.f32(what)?,
            self.f32(what)?,
            self.f32(what)?,
            self.f32(what)?,
        ])
    }
}

/// 把 PMX 文件读成规范模型。
pub fn read_pmx(path: &std::path::Path) -> Result<Model> {
    let d = std::fs::read(path)?;
    read_pmx_bytes(&d)
}

pub fn read_pmx_bytes(d: &[u8]) -> Result<Model> {
    if d.len() < 9 || &d[..4] != b"PMX " {
        return Err(PmxError::Format("不是 PMX 文件".to_string()));
    }
    let version = f32::from_le_bytes(d[4..8].try_into().unwrap());
    let mut r = Reader::new(d);
    r.p = 8;
    let gc = r.u8("header")? as usize;
    let mut g: Vec<u8> = Vec::with_capacity(8);
    for _ in 0..gc {
        g.push(r.u8("header")?);
    }
    while g.len() < 8 {
        g.push(1);
    }
    let enc = g[0];
    let add_uv = g[1];
    let sizes = [g[2], g[3], g[4], g[5], g[6], g[7]];
    let [vi, ti, mi, bi, moi, ri] = sizes;
    r.enc = enc;
    let mut m = Model::new("");
    m.version = version;
    m.enc = enc;
    m.add_uv = add_uv;
    m.sizes = sizes;
    m.name = r.text("name")?;
    m.name_en = r.text("name_en")?;
    m.comment = r.text("comment")?;
    m.comment_en = r.text("comment_en")?;

    // ---- 顶点
    r.sec = "顶点".to_string();
    let nvert = r.i32("vertex count")?;
    if nvert < 0 {
        return Err(PmxError::Format("顶点数为负".to_string()));
    }
    let mut verts: Vec<Vertex> = Vec::with_capacity(nvert as usize);
    for vi_ in 0..nvert {
        r.sec = format!("顶点[{}]", vi_);
        let pos = r.v3("vertex")?;
        let normal = r.v3("vertex")?;
        let uv = r.v2("vertex")?;
        let mut add = Vec::with_capacity(add_uv as usize);
        for _ in 0..add_uv {
            add.push(r.v4("add uv")?);
        }
        let wt = r.u8("weight type")?;
        let mut wbones: Vec<i32> = Vec::new();
        let mut wweights: Vec<f32> = Vec::new();
        let mut sdef: Option<[V3; 3]> = None;
        match wt {
            0 => {
                wbones.push(r.idx(bi, true, "bone")?);
            }
            1 => {
                wbones.push(r.idx(bi, true, "bone")?);
                wbones.push(r.idx(bi, true, "bone")?);
                wweights.push(r.f32("weight")?);
            }
            2 | 4 => {
                for _ in 0..4 {
                    wbones.push(r.idx(bi, true, "bone")?);
                }
                for _ in 0..4 {
                    wweights.push(r.f32("weight")?);
                }
            }
            3 => {
                wbones.push(r.idx(bi, true, "bone")?);
                wbones.push(r.idx(bi, true, "bone")?);
                wweights.push(r.f32("weight")?);
                let c = r.v3("sdef")?;
                let r0 = r.v3("sdef")?;
                let r1 = r.v3("sdef")?;
                sdef = Some([c, r0, r1]);
            }
            other => {
                return Err(PmxError::Format(format!(
                    "未知的 PMX 顶点权重类型 {}（顶点 {}）",
                    other, vi_
                )));
            }
        }
        let edge = r.f32("edge")?;
        verts.push(Vertex {
            pos,
            normal,
            uv,
            add_uv: add,
            wtype: wt,
            wbones,
            wweights,
            sdef,
            edge,
        });
    }
    m.vertices = verts;

    // ---- 面
    r.sec = "面".to_string();
    let nface = r.i32("face count")?;
    if nface < 0 {
        return Err(PmxError::Format("面数为负".to_string()));
    }
    r.need(nface as usize * vi as usize, "faces")?;
    let mut faces: Vec<u32> = Vec::with_capacity(nface as usize);
    for _ in 0..nface {
        let v = match vi {
            1 => r.d[r.p] as u32,
            2 => u16::from_le_bytes(r.d[r.p..r.p + 2].try_into().unwrap()) as u32,
            _ => u32::from_le_bytes(r.d[r.p..r.p + 4].try_into().unwrap()),
        };
        r.p += vi as usize;
        faces.push(v);
    }
    m.faces = faces;

    // ---- 贴图
    r.sec = "贴图".to_string();
    let ntex = r.i32("texture count")?;
    for _ in 0..ntex.max(0) {
        m.textures.push(r.text("texture")?);
    }

    // ---- 材质
    r.sec = "材质".to_string();
    let nmat = r.i32("material count")?;
    for mi_ in 0..nmat.max(0) {
        r.sec = format!("材质[{}]", mi_);
        let name = r.text("material.name")?;
        let name_en = r.text("material.name_en")?;
        let diffuse = r.v4("material.diffuse")?;
        let specular = r.v3("material.specular")?;
        let shininess = r.f32("material.shininess")?;
        let ambient = r.v3("material.ambient")?;
        let flag = r.u8("material.flag")?;
        let edge_color = r.v4("material.edge_color")?;
        let edge_size = r.f32("material.edge_size")?;
        let tex = r.idx(ti, true, "material.tex")?;
        let sph = r.idx(ti, true, "material.sph")?;
        let sph_mode = r.u8("material.sph_mode")?;
        let toon_flag = r.u8("material.toon_flag")?;
        let toon = if toon_flag == 0 {
            r.idx(ti, true, "material.toon")?
        } else {
            r.u8("material.toon")? as i32
        };
        let memo = r.text("material.memo")?;
        let faces = r.i32("material.faces")?;
        m.materials.push(Material {
            name,
            name_en,
            diffuse,
            specular,
            shininess,
            ambient,
            flag,
            edge_color,
            edge_size,
            tex,
            sph,
            sph_mode,
            toon_flag,
            toon,
            memo,
            faces,
        });
    }

    // ---- 骨骼
    r.sec = "骨骼".to_string();
    let nbone = r.i32("bone count")?;
    for bi_ in 0..nbone.max(0) {
        r.sec = format!("骨骼[{}]", bi_);
        let name = r.text("bone.name")?;
        let name_en = r.text("bone.name_en")?;
        let pos = r.v3("bone.pos")?;
        let parent = r.idx(bi, true, "bone.parent")?;
        let layer = r.i32("bone.layer")?;
        let flag = r.u16("bone.flag")?;
        let tail_kind = if flag & 0x0001 != 0 { 1 } else { 0 };
        let tail = if flag & 0x0001 != 0 {
            Tail::Bone(r.idx(bi, true, "bone.tail")?)
        } else {
            Tail::Offset(r.v3("bone.tail")?)
        };
        let mut inherit_rot = None;
        let mut inherit_mov = None;
        let mut fixed_axis = None;
        let mut local_axis = None;
        let mut external = None;
        let mut ik = None;
        if flag & 0x0100 != 0 || flag & 0x0200 != 0 {
            let gparent = r.idx(bi, true, "bone.grant_parent")?;
            let grate = r.f32("bone.grant_rate")?;
            if flag & 0x0100 != 0 {
                inherit_rot = Some((gparent, grate));
            }
            if flag & 0x0200 != 0 {
                inherit_mov = Some((gparent, grate));
            }
        }
        if flag & 0x0400 != 0 {
            fixed_axis = Some(r.v3("bone.fixed_axis")?);
        }
        if flag & 0x0800 != 0 {
            let x = r.v3("bone.local_axis")?;
            let z = r.v3("bone.local_axis")?;
            local_axis = Some((x, z));
        }
        if flag & 0x2000 != 0 {
            external = Some(r.i32("bone.external")?);
        }
        if flag & 0x0020 != 0 {
            let target = r.idx(bi, true, "ik.target")?;
            let iterations = r.i32("ik.iterations")?;
            let limit_angle = r.f32("ik.limit_angle")?;
            let nlinks = r.i32("ik.link_count")?;
            let mut links = Vec::with_capacity(nlinks.max(0) as usize);
            for _ in 0..nlinks.max(0) {
                let bone = r.idx(bi, true, "ik.link_bone")?;
                let has = r.u8("ik.link_limit")?;
                if has != 0 {
                    links.push(IkLink {
                        bone,
                        min: Some(r.v3("ik.link_min")?),
                        max: Some(r.v3("ik.link_max")?),
                    });
                } else {
                    links.push(IkLink {
                        bone,
                        min: None,
                        max: None,
                    });
                }
            }
            ik = Some(Ik {
                target,
                iterations,
                limit_angle,
                links,
            });
        }
        m.bones.push(Bone {
            name,
            name_en,
            pos,
            parent,
            layer,
            flag,
            tail_kind,
            tail,
            inherit_rot,
            inherit_mov,
            fixed_axis,
            local_axis,
            external,
            ik,
        });
    }

    // ---- 表情
    r.sec = "表情".to_string();
    let nmorph = r.i32("morph count")?;
    for mo_ in 0..nmorph.max(0) {
        r.sec = format!("表情[{}]", mo_);
        let name = r.text("morph.name")?;
        let name_en = r.text("morph.name_en")?;
        let panel = r.u8("morph.panel")?;
        let kind = r.u8("morph.kind")?;
        let n = r.i32("morph.count")?;
        let mut offsets: Vec<MorphOffset> = Vec::new();
        let mut rest = n;
        match kind {
            1 => {
                for _ in 0..n.max(0) {
                    let index = r.idx(vi, false, "morph.vertex_index")? as u32;
                    let value = r.v3("morph.vertex_offset")?;
                    offsets.push(MorphOffset::Vertex { index, value });
                }
                rest = 0;
            }
            3 | 4 | 5 | 6 | 7 => {
                for _ in 0..n.max(0) {
                    let index = r.idx(vi, false, "morph.uv_index")? as u32;
                    let value = r.v4("morph.uv_offset")?;
                    offsets.push(MorphOffset::Uv { index, value });
                }
                rest = 0;
            }
            _ => {}
        }
        for _ in 0..rest.max(0) {
            match kind {
                2 => {
                    let index = r.idx(bi, true, "morph.bone_index")?;
                    let translation = r.v3("morph.bone_translation")?;
                    let rotation = r.v4("morph.bone_rotation")?;
                    offsets.push(MorphOffset::Bone {
                        index,
                        translation,
                        rotation,
                    });
                }
                8 => {
                    let index = r.idx(mi, true, "morph.material_index")?;
                    let op = r.u8("morph.material_op")?;
                    let mut values = [0.0f32; 28];
                    for v in &mut values {
                        *v = r.f32("morph.material_value")?;
                    }
                    offsets.push(MorphOffset::Material { index, op, values });
                }
                0 => {
                    let index = r.idx(moi, true, "morph.group_index")?;
                    let value = r.f32("morph.group_weight")?;
                    offsets.push(MorphOffset::Group { index, value });
                }
                9 => {
                    let index = r.idx(moi, true, "morph.flip_index")?;
                    let value = r.f32("morph.flip_weight")?;
                    offsets.push(MorphOffset::Flip { index, value });
                }
                10 => {
                    let index = r.idx(ri, true, "morph.impulse_index")?;
                    let local = r.u8("morph.impulse_local")?;
                    let velocity = r.v3("morph.impulse_velocity")?;
                    let torque = r.v3("morph.impulse_torque")?;
                    offsets.push(MorphOffset::Impulse {
                        index,
                        local,
                        velocity,
                        torque,
                    });
                }
                other => {
                    return Err(PmxError::Format(format!(
                        "未知的 PMX 表情类型 {}（表情 {}）",
                        other, name
                    )));
                }
            }
        }
        m.morphs.push(Morph {
            name,
            name_en,
            panel,
            kind,
            offsets,
        });
    }

    // ---- 表示枠
    r.sec = "表示枠".to_string();
    let nframe = r.i32("frame count")?;
    for fr_ in 0..nframe.max(0) {
        r.sec = format!("表示枠[{}]", fr_);
        let name = r.text("frame.name")?;
        let name_en = r.text("frame.name_en")?;
        let special = r.u8("frame.special")?;
        let nitems = r.i32("frame.item_count")?;
        let mut items = Vec::with_capacity(nitems.max(0) as usize);
        for _ in 0..nitems.max(0) {
            let t = r.u8("frame.item_type")?;
            let idx = if t == 0 {
                r.idx(bi, true, "frame.item_bone")?
            } else {
                r.idx(moi, true, "frame.item_morph")?
            };
            items.push((t, idx));
        }
        m.frames.push(Frame {
            name,
            name_en,
            special,
            items,
        });
    }

    // ---- 刚体
    r.sec = "刚体".to_string();
    let nrb = r.i32("rigid body count")?;
    for rb_ in 0..nrb.max(0) {
        r.sec = format!("刚体[{}]", rb_);
        let name = r.text("rigid.name")?;
        let name_en = r.text("rigid.name_en")?;
        let bone = r.idx(bi, true, "rigid.bone")?;
        let group = r.u8("rigid.group")?;
        let mask = r.u16("rigid.mask")?;
        let shape = r.u8("rigid.shape")?;
        let size = r.v3("rigid.size")?;
        let pos = r.v3("rigid.pos")?;
        let rot = r.v3("rigid.rot")?;
        let mass = r.f32("rigid.mass")?;
        let move_damp = r.f32("rigid.move_damp")?;
        let rot_damp = r.f32("rigid.rot_damp")?;
        let repulsion = r.f32("rigid.repulsion")?;
        let friction = r.f32("rigid.friction")?;
        let mode = r.u8("rigid.mode")?;
        m.rigid_bodies.push(RigidBody {
            name,
            name_en,
            bone,
            group,
            mask,
            shape,
            size,
            pos,
            rot,
            mass,
            move_damp,
            rot_damp,
            repulsion,
            friction,
            mode,
        });
    }

    // ---- 关节
    r.sec = "关节".to_string();
    let njt = r.i32("joint count")?;
    for jt_ in 0..njt.max(0) {
        r.sec = format!("关节[{}]", jt_);
        let name = r.text("joint.name")?;
        let name_en = r.text("joint.name_en")?;
        let ty = r.u8("joint.type")?;
        let rb_a = r.idx(ri, true, "joint.rb_a")?;
        let rb_b = r.idx(ri, true, "joint.rb_b")?;
        let pos = r.v3("joint.pos")?;
        let rot = r.v3("joint.rot")?;
        let move_min = r.v3("joint.move_min")?;
        let move_max = r.v3("joint.move_max")?;
        let rot_min = r.v3("joint.rot_min")?;
        let rot_max = r.v3("joint.rot_max")?;
        let spring_move = r.v3("joint.spring_move")?;
        let spring_rot = r.v3("joint.spring_rot")?;
        m.joints.push(Joint {
            name,
            name_en,
            r#type: ty,
            rb_a,
            rb_b,
            pos,
            rot,
            move_min,
            move_max,
            rot_min,
            rot_max,
            spring_move,
            spring_rot,
        });
    }

    m.consumed = r.p;
    m.filesize = d.len();

    // PMX 2.1 的 SoftBody 段
    if version > 2.05 {
        if r.p == d.len() {
            m.soft_bodies = Some(0);
        } else {
            let nsoft = r.i32("softbody count")?;
            m.soft_bodies = Some(nsoft);
            m.consumed = r.p;
            if nsoft != 0 {
                return Err(PmxError::Format(format!(
                    "该模型是 PMX 2.1 且含 {} 个 SoftBody，本转换器暂不支持 SoftBody。",
                    nsoft
                )));
            }
        }
    }

    if m.consumed != m.filesize {
        let extra = &d[m.consumed..];
        match trailing_text(extra) {
            Some(text) => m.trailing = Some((extra.len(), Some(text))),
            None => {
                return Err(PmxError::Format(format!(
                    "PMX 解析后仍有 {} 字节未读完（已读 {} / 共 {}），说明某一段的结构与写入程序不一致，请反馈此模型文件。",
                    m.filesize - m.consumed,
                    m.consumed,
                    m.filesize
                )));
            }
        }
    }
    Ok(m)
}

/// 只读模型名和贴图列表的轻量路径（用于 zip 文件名编码纠正），
/// 对应 Python 的 `pmxio.read_pmx_textures`。
pub fn read_pmx_textures(d: &[u8]) -> Result<(String, Vec<String>)> {
    if d.len() < 9 || &d[..4] != b"PMX " {
        return Err(PmxError::Format("不是 PMX 文件".to_string()));
    }
    let mut r = Reader::new(d);
    r.p = 8;
    let gc = r.u8("header")? as usize;
    let mut g: Vec<u8> = Vec::with_capacity(8);
    for _ in 0..gc {
        g.push(r.u8("header")?);
    }
    while g.len() < 8 {
        g.push(1);
    }
    r.enc = g[0];
    let add_uv = g[1];
    let vi = g[2];
    let bi = g[5];
    let name = r.text("name")?;
    r.text("name_en")?;
    r.text("comment")?;
    r.text("comment_en")?;

    r.sec = "顶点".to_string();
    let nvert = r.i32("vertex count")?;
    if nvert < 0 {
        return Err(PmxError::Format("顶点数为负".to_string()));
    }
    let head_size = (8 + 4 * add_uv as usize) * 4;
    let s0 = head_size + 1 + bi as usize + 4;
    let s1 = head_size + 1 + 2 * bi as usize + 8;
    let s2 = head_size + 1 + 4 * bi as usize + 20;
    let s3 = head_size + 1 + 2 * bi as usize + 44;
    let steps = [s0, s1, s2, s3, s2];
    let mut p = r.p;
    for _ in 0..nvert {
        let wp = p + head_size;
        if wp >= d.len() {
            return Err(PmxError::Format("读取 vertex 时越过文件末尾".to_string()));
        }
        let wt = d[wp] as usize;
        p += if wt < 5 { steps[wt] } else { s0 };
    }
    if p > d.len() {
        return Err(PmxError::Format("vertex 越过文件末尾".to_string()));
    }
    r.p = p;
    r.sec = "面".to_string();
    let nface = r.i32("face count")?;
    if nface < 0 {
        return Err(PmxError::Format("面数为负".to_string()));
    }
    r.need(nface as usize * vi as usize, "faces")?;
    r.p += nface as usize * vi as usize;
    r.sec = "贴图".to_string();
    let ntex = r.i32("texture count")?;
    let mut textures = Vec::with_capacity(ntex.max(0) as usize);
    for _ in 0..ntex.max(0) {
        textures.push(r.text("texture")?);
    }
    Ok((name, textures))
}

/// 用几何面法线与顶点法线投票判断缠绕方向，
/// 移植自 `pmxio.detect_winding`。
pub fn detect_winding(
    positions: &[[f64; 3]],
    normals: &[[f64; 3]],
    faces: &[u32],
    sample: usize,
    axis_sign: [f64; 3],
    scale: f64,
) -> (bool, i32, i32) {
    let n_tri = faces.len() / 3;
    let n_pos = positions.len();
    if n_tri == 0 || normals.len() < n_pos {
        return (false, 0, 0);
    }
    let step = if n_tri <= sample {
        1
    } else {
        (n_tri + sample - 1) / sample
    };
    let [sx, sy, sz] = axis_sign;
    let (px, py, pz) = (sx * scale, sy * scale, sz * scale);
    let use_xf = px != 1.0 || py != 1.0 || pz != 1.0 || sx != 1.0 || sy != 1.0 || sz != 1.0;
    let mut agree = 0i32;
    let mut disagree = 0i32;
    let mut t = 0usize;
    while t < n_tri {
        let i3 = t * 3;
        let (a, b, c) = (
            faces[i3] as usize,
            faces[i3 + 1] as usize,
            faces[i3 + 2] as usize,
        );
        if a >= n_pos || b >= n_pos || c >= n_pos {
            t += step;
            continue;
        }
        let (pa, pb, pc) = (positions[a], positions[b], positions[c]);
        let (pax, pay, paz, e1x, e1y, e1z, e2x, e2y, e2z) = if use_xf {
            (
                pa[0] * px,
                pa[1] * py,
                pa[2] * pz,
                pb[0] * px - pa[0] * px,
                pb[1] * py - pa[1] * py,
                pb[2] * pz - pa[2] * pz,
                pc[0] * px - pa[0] * px,
                pc[1] * py - pa[1] * py,
                pc[2] * pz - pa[2] * pz,
            )
        } else {
            (
                pa[0],
                pa[1],
                pa[2],
                pb[0] - pa[0],
                pb[1] - pa[1],
                pb[2] - pa[2],
                pc[0] - pa[0],
                pc[1] - pa[1],
                pc[2] - pa[2],
            )
        };
        let _ = (pax, pay, paz);
        let gnx = e1y * e2z - e1z * e2y;
        let gny = e1z * e2x - e1x * e2z;
        let gnz = e1x * e2y - e1y * e2x;
        if gnx.abs() + gny.abs() + gnz.abs() < 1e-12 {
            t += step;
            continue;
        }
        let (na, nb, nc) = (normals[a], normals[b], normals[c]);
        let (vnx, vny, vnz) = if use_xf {
            (
                (na[0] + nb[0] + nc[0]) * sx,
                (na[1] + nb[1] + nc[1]) * sy,
                (na[2] + nb[2] + nc[2]) * sz,
            )
        } else {
            (
                na[0] + nb[0] + nc[0],
                na[1] + nb[1] + nc[1],
                na[2] + nb[2] + nc[2],
            )
        };
        let d = gnx * vnx + gny * vny + gnz * vnz;
        if d > 0.0 {
            agree += 1;
        } else if d < 0.0 {
            disagree += 1;
        }
        t += step;
    }
    if agree + disagree == 0 {
        return (false, 0, 0);
    }
    (disagree > agree, agree, disagree)
}

// ---------------------------------------------------------------- 写出 -- //

/// 按数量挑索引字节宽度（与 Python 的 `_isize` 一致）。
fn isize_width(count: usize, signed: bool) -> u8 {
    if signed {
        if count <= 127 {
            1
        } else if count <= 32767 {
            2
        } else {
            4
        }
    } else if count <= 255 {
        1
    } else if count <= 65535 {
        2
    } else {
        4
    }
}

struct Writer {
    buf: Vec<u8>,
}

impl Writer {
    fn new() -> Self {
        Writer { buf: Vec::new() }
    }
    #[inline]
    fn i32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    #[inline]
    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }
    #[inline]
    fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    #[inline]
    fn f32(&mut self, v: f32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn text(&mut self, s: &str, enc: u8) {
        if enc == 0 {
            let units: Vec<u16> = s.encode_utf16().collect();
            self.i32((units.len() * 2) as i32);
            for u in units {
                self.buf.extend_from_slice(&u.to_le_bytes());
            }
        } else {
            let b = s.as_bytes();
            self.i32(b.len() as i32);
            self.buf.extend_from_slice(b);
        }
    }
    #[inline]
    fn idx(&mut self, v: i32, size: u8, signed: bool) {
        match (size, signed) {
            (1, true) => self.u8(v as i8 as u8),
            (1, false) => self.u8(v as u8),
            (2, true) => self.buf.extend_from_slice(&(v as i16).to_le_bytes()),
            (2, false) => self.buf.extend_from_slice(&(v as u16).to_le_bytes()),
            _ => self.buf.extend_from_slice(&v.to_le_bytes()),
        }
    }
    fn vec3(&mut self, v: &[f32; 3]) {
        for x in v {
            self.f32(*x);
        }
    }
}

/// 把模型写成 PMX 字节（UTF-16LE 或 UTF-8，编码取 `model.enc`）。
///
/// 索引宽度按 Python 版的规则重新计算后再写。注意：冲击表情（kind 10）
/// 按 PMX 规范写出 local 字节；Python 写出侧漏了该字节（与其读取侧不一致），
/// 这里属于有意修正。
pub fn write_pmx_bytes(m: &Model) -> Vec<u8> {
    let verts = &m.vertices;
    let faces = &m.faces;
    let mats = &m.materials;
    let bones = &m.bones;
    let morphs = &m.morphs;

    let nv = verts.len();
    let vi = isize_width(nv + 1, false);
    let ti = isize_width(m.textures.len() + 1, true);
    let mi = isize_width(mats.len() + 1, true);
    let bi = isize_width(bones.len() + 1, true);
    let moi = isize_width(morphs.len() + 1, true);
    let ri = isize_width(m.rigid_bodies.len().max(1) + 1, true);

    let enc = m.enc;
    let add_uv = m.add_uv;
    let mut w = Writer::new();
    w.buf.extend_from_slice(b"PMX ");
    w.f32(m.version);
    w.u8(8);
    for b in [enc, add_uv, vi, ti, mi, bi, moi, ri] {
        w.u8(b);
    }
    w.text(&m.name, enc);
    w.text(&m.name_en, enc);
    w.text(&m.comment, enc);
    w.text(&m.comment_en, enc);

    // ---- 顶点
    w.i32(nv as i32);
    for v in verts {
        w.vec3(&v.pos);
        w.vec3(&v.normal);
        w.f32(v.uv[0]);
        w.f32(v.uv[1]);
        if add_uv > 0 {
            for k in 0..add_uv as usize {
                let a = v.add_uv.get(k).copied().unwrap_or([0.0; 4]);
                for x in a {
                    w.f32(x);
                }
            }
        }
        let bs = &v.wbones;
        let ws = &v.wweights;
        let b0 = if !bs.is_empty() && bs[0] >= 0 {
            bs[0]
        } else {
            0
        };
        let b1 = if bs.len() > 1 && bs[1] >= 0 { bs[1] } else { 0 };
        let b2 = if bs.len() > 2 && bs[2] >= 0 { bs[2] } else { 0 };
        let b3 = if bs.len() > 3 && bs[3] >= 0 { bs[3] } else { 0 };
        let g = |i: usize| ws.get(i).copied().unwrap_or(0.0);
        match v.wtype {
            0 => {
                w.u8(0);
                w.idx(b0, bi, true);
                w.f32(v.edge);
            }
            1 => {
                w.u8(1);
                w.idx(b0, bi, true);
                w.idx(b1, bi, true);
                w.f32(g(0));
                w.f32(v.edge);
            }
            2 | 4 => {
                w.u8(v.wtype);
                for b in [b0, b1, b2, b3] {
                    w.idx(b, bi, true);
                }
                for i in 0..4 {
                    w.f32(g(i));
                }
                w.f32(v.edge);
            }
            3 => {
                w.u8(3);
                w.idx(b0, bi, true);
                w.idx(b1, bi, true);
                w.f32(g(0));
                let sd = v.sdef.unwrap_or([[0.0; 3]; 3]);
                for part in sd {
                    for x in part {
                        w.f32(x);
                    }
                }
                w.f32(v.edge);
            }
            other => {
                w.u8(other);
                w.idx(b0, bi, true);
                w.f32(v.edge);
            }
        }
    }

    // ---- 面
    w.i32(faces.len() as i32);
    for &f in faces {
        match vi {
            1 => w.u8(f as u8),
            2 => w.u16(f as u16),
            _ => w.buf.extend_from_slice(&f.to_le_bytes()),
        }
    }

    // ---- 贴图
    w.i32(m.textures.len() as i32);
    for t in &m.textures {
        w.text(t, enc);
    }

    // ---- 材质
    w.i32(mats.len() as i32);
    for mm in mats {
        w.text(&mm.name, enc);
        w.text(&mm.name_en, enc);
        for x in mm.diffuse {
            w.f32(x);
        }
        for x in mm.specular {
            w.f32(x);
        }
        w.f32(mm.shininess);
        for x in mm.ambient {
            w.f32(x);
        }
        w.u8(mm.flag);
        for x in mm.edge_color {
            w.f32(x);
        }
        w.f32(mm.edge_size);
        w.idx(mm.tex, ti, true);
        w.idx(mm.sph, ti, true);
        w.u8(mm.sph_mode);
        w.u8(mm.toon_flag);
        if mm.toon_flag == 0 {
            w.idx(mm.toon, ti, true);
        } else {
            w.u8(mm.toon as u8);
        }
        w.text(&mm.memo, enc);
        w.i32(mm.faces);
    }

    // ---- 骨骼
    w.i32(bones.len() as i32);
    for b in bones {
        w.text(&b.name, enc);
        w.text(&b.name_en, enc);
        w.vec3(&b.pos);
        w.idx(b.parent, bi, true);
        w.i32(b.layer);
        let flag = b.flag;
        w.u16(flag);
        if flag & 0x0001 != 0 {
            match b.tail {
                Tail::Bone(i) => w.idx(i, bi, true),
                Tail::Offset(_) => w.idx(0, bi, true),
            }
        } else {
            match b.tail {
                Tail::Offset(v) => w.vec3(&v),
                Tail::Bone(_) => w.vec3(&[0.0, 0.0, 0.0]),
            }
        }
        if flag & 0x0100 != 0 || flag & 0x0200 != 0 {
            let (gp, gr) = if flag & 0x0100 != 0 {
                b.inherit_rot.unwrap_or((0, 0.0))
            } else {
                b.inherit_mov.unwrap_or((0, 0.0))
            };
            w.idx(gp, bi, true);
            w.f32(gr);
        }
        if flag & 0x0400 != 0 {
            w.vec3(&b.fixed_axis.unwrap_or([0.0; 3]));
        }
        if flag & 0x0800 != 0 {
            let (x, z) = b.local_axis.unwrap_or(([0.0; 3], [0.0; 3]));
            w.vec3(&x);
            w.vec3(&z);
        }
        if flag & 0x2000 != 0 {
            w.i32(b.external.unwrap_or(0));
        }
        if flag & 0x0020 != 0 {
            if let Some(ik) = &b.ik {
                w.idx(ik.target, bi, true);
                w.i32(ik.iterations);
                w.f32(ik.limit_angle);
                w.i32(ik.links.len() as i32);
                for lk in &ik.links {
                    w.idx(lk.bone, bi, true);
                    match (lk.min, lk.max) {
                        (Some(mn), Some(mx)) => {
                            w.u8(1);
                            w.vec3(&mn);
                            w.vec3(&mx);
                        }
                        _ => w.u8(0),
                    }
                }
            }
        }
    }

    // ---- 表情
    w.i32(morphs.len() as i32);
    for mo in morphs {
        w.text(&mo.name, enc);
        w.text(&mo.name_en, enc);
        w.u8(mo.panel);
        w.u8(mo.kind);
        w.i32(mo.offsets.len() as i32);
        match mo.kind {
            1 => {
                for o in &mo.offsets {
                    if let MorphOffset::Vertex { index, value } = o {
                        w.idx(*index as i32, vi, false);
                        w.vec3(value);
                    }
                }
            }
            3 | 4 | 5 | 6 | 7 => {
                for o in &mo.offsets {
                    if let MorphOffset::Uv { index, value } = o {
                        w.idx(*index as i32, vi, false);
                        for x in *value {
                            w.f32(x);
                        }
                    }
                }
            }
            2 => {
                for o in &mo.offsets {
                    if let MorphOffset::Bone {
                        index,
                        translation,
                        rotation,
                    } = o
                    {
                        w.idx(*index, bi, true);
                        w.vec3(translation);
                        for x in *rotation {
                            w.f32(x);
                        }
                    }
                }
            }
            8 => {
                for o in &mo.offsets {
                    if let MorphOffset::Material { index, op, values } = o {
                        w.idx(*index, mi, true);
                        w.u8(*op);
                        for x in values {
                            w.f32(*x);
                        }
                    }
                }
            }
            0 | 9 => {
                for o in &mo.offsets {
                    match o {
                        MorphOffset::Group { index, value }
                        | MorphOffset::Flip { index, value } => {
                            w.idx(*index, moi, true);
                            w.f32(*value);
                        }
                        _ => {}
                    }
                }
            }
            10 => {
                for o in &mo.offsets {
                    if let MorphOffset::Impulse {
                        index,
                        local,
                        velocity,
                        torque,
                    } = o
                    {
                        w.idx(*index, ri, true);
                        w.u8(*local);
                        w.vec3(velocity);
                        w.vec3(torque);
                    }
                }
            }
            _ => {}
        }
    }

    // ---- 表示枠
    w.i32(m.frames.len() as i32);
    for fr in &m.frames {
        w.text(&fr.name, enc);
        w.text(&fr.name_en, enc);
        w.u8(fr.special);
        w.i32(fr.items.len() as i32);
        for &(t, i) in &fr.items {
            w.u8(t);
            w.idx(i, if t == 0 { bi } else { moi }, true);
        }
    }

    // ---- 刚体
    w.i32(m.rigid_bodies.len() as i32);
    for rb in &m.rigid_bodies {
        w.text(&rb.name, enc);
        w.text(&rb.name_en, enc);
        w.idx(rb.bone, bi, true);
        w.u8(rb.group);
        w.u16(rb.mask);
        w.u8(rb.shape);
        w.vec3(&rb.size);
        w.vec3(&rb.pos);
        w.vec3(&rb.rot);
        w.f32(rb.mass);
        w.f32(rb.move_damp);
        w.f32(rb.rot_damp);
        w.f32(rb.repulsion);
        w.f32(rb.friction);
        w.u8(rb.mode);
    }

    // ---- 关节
    w.i32(m.joints.len() as i32);
    for j in &m.joints {
        w.text(&j.name, enc);
        w.text(&j.name_en, enc);
        w.u8(j.r#type);
        w.idx(j.rb_a, ri, true);
        w.idx(j.rb_b, ri, true);
        w.vec3(&j.pos);
        w.vec3(&j.rot);
        w.vec3(&j.move_min);
        w.vec3(&j.move_max);
        w.vec3(&j.rot_min);
        w.vec3(&j.rot_max);
        w.vec3(&j.spring_move);
        w.vec3(&j.spring_rot);
    }

    // PMX 2.1 必须写 SoftBody 计数；本转换器不支持 SoftBody，恒写 0。
    if m.version > 2.05 {
        w.i32(0);
    }
    w.buf
}

/// 把模型写成 PMX 文件，返回写入的字节数。
pub fn write_pmx(m: &Model, path: &std::path::Path) -> Result<usize> {
    let b = write_pmx_bytes(m);
    std::fs::write(path, &b)?;
    Ok(b.len())
}
