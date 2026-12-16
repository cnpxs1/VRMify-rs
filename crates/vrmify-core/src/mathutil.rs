//! 3x3 矩阵小工具（行主序），1:1 移植自 `convert/vrmconv/mathutil.py`。

pub const I3: [f64; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

pub fn m3mul(a: &[f64; 9], b: &[f64; 9]) -> [f64; 9] {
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

pub fn m3vec(m: &[f64; 9], v: &[f64; 3]) -> [f64; 3] {
    [
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    ]
}

pub fn m3_transpose(m: &[f64; 9]) -> [f64; 9] {
    [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]]
}

pub fn axis_angle(axis: &[f64; 3], ang: f64) -> [f64; 9] {
    let (x, y, z) = (axis[0], axis[1], axis[2]);
    let (c, s) = (ang.cos(), ang.sin());
    let t = 1.0 - c;
    [
        t * x * x + c,
        t * x * y - s * z,
        t * x * z + s * y,
        t * x * y + s * z,
        t * y * y + c,
        t * y * z - s * x,
        t * x * z - s * y,
        t * y * z + s * x,
        t * z * z + c,
    ]
}

pub fn to_axis_angle(m: &[f64; 9]) -> ([f64; 3], f64) {
    let ang = (((m[0] + m[4] + m[8] - 1.0) * 0.5).clamp(-1.0, 1.0)).acos();
    if ang < 1e-9 {
        return ([1.0, 0.0, 0.0], 0.0);
    }
    let ax = [m[7] - m[5], m[2] - m[6], m[3] - m[1]];
    let ln = (ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]).sqrt();
    if ln < 1e-9 {
        // 180°：取对角线元素最大的那一列
        let mut k = 0usize;
        let mut best = m[0];
        for i in 1..3 {
            if m[i * 4] > best {
                best = m[i * 4];
                k = i;
            }
        }
        let mut col = [0.0f64; 3];
        for i in 0..3 {
            col[i] = m[i * 3 + k] + if i == k { 1.0 } else { 0.0 };
        }
        let mut ln = (col[0] * col[0] + col[1] * col[1] + col[2] * col[2]).sqrt();
        if ln == 0.0 {
            ln = 1.0;
        }
        return ([col[0] / ln, col[1] / ln, col[2] / ln], ang);
    }
    ([ax[0] / ln, ax[1] / ln, ax[2] / ln], ang)
}

/// 把方向 `d` 转到方向 `t` 的最小旋转，返回 (矩阵, 角度)。
pub fn align(d: &[f64; 3], t: &[f64; 3]) -> ([f64; 9], f64) {
    let ld = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    let lt = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
    if ld < 1e-9 || lt < 1e-9 {
        return (I3, 0.0);
    }
    let d = [d[0] / ld, d[1] / ld, d[2] / ld];
    let t = [t[0] / lt, t[1] / lt, t[2] / lt];
    let ax = [
        d[1] * t[2] - d[2] * t[1],
        d[2] * t[0] - d[0] * t[2],
        d[0] * t[1] - d[1] * t[0],
    ];
    let s = (ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]).sqrt();
    let ang = s.atan2(d[0] * t[0] + d[1] * t[1] + d[2] * t[2]);
    if s < 1e-9 {
        return (I3, 0.0);
    }
    (axis_angle(&[ax[0] / s, ax[1] / s, ax[2] / s], ang), ang)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_roundtrip() {
        let (axis, ang) = to_axis_angle(&I3);
        assert_eq!(axis, [1.0, 0.0, 0.0]);
        assert_eq!(ang, 0.0);
    }

    #[test]
    fn axis_angle_matches_matrix() {
        let m = axis_angle(&[0.0, 0.0, 1.0], std::f64::consts::FRAC_PI_2);
        let v = m3vec(&m, &[1.0, 0.0, 0.0]);
        assert!((v[0]).abs() < 1e-12);
        assert!((v[1] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn align_rotates_vector() {
        let (m, ang) = align(&[1.0, 0.0, 0.0], &[0.0, 1.0, 0.0]);
        assert!((ang - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
        let v = m3vec(&m, &[1.0, 0.0, 0.0]);
        assert!((v[1] - 1.0).abs() < 1e-12);
    }
}
