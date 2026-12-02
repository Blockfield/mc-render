//! 3D math primitives: vectors, axis-aligned bounding boxes, and 3x4 affine transforms.

#[derive(Debug, Clone, Copy, Default)]
pub struct Vec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Vec3 {
    #[inline]
    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    #[inline]
    pub fn normalized(self) -> Self {
        let len = (self.x * self.x + self.y * self.y + self.z * self.z).sqrt();
        if len < 1e-12 {
            Self::new(0.0, 1.0, 0.0)
        } else {
            let inv = 1.0 / len;
            Self::new(self.x * inv, self.y * inv, self.z * inv)
        }
    }

    #[inline]
    pub fn dot(self, other: Self) -> f64 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Aabb {
    pub min_x: f64,
    pub min_y: f64,
    pub min_z: f64,
    pub max_x: f64,
    pub max_y: f64,
    pub max_z: f64,
}

impl Aabb {
    pub const UNIT: Self = Self {
        min_x: 0.0,
        min_y: 0.0,
        min_z: 0.0,
        max_x: 1.0,
        max_y: 1.0,
        max_z: 1.0,
    };

    #[inline]
    pub const fn new(
        min_x: f64,
        min_y: f64,
        min_z: f64,
        max_x: f64,
        max_y: f64,
        max_z: f64,
    ) -> Self {
        Self {
            min_x,
            min_y,
            min_z,
            max_x,
            max_y,
            max_z,
        }
    }

    #[inline]
    pub fn union(self, other: Self) -> Self {
        Self {
            min_x: self.min_x.min(other.min_x),
            min_y: self.min_y.min(other.min_y),
            min_z: self.min_z.min(other.min_z),
            max_x: self.max_x.max(other.max_x),
            max_y: self.max_y.max(other.max_y),
            max_z: self.max_z.max(other.max_z),
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn hit_ray(
        &self,
        ox: f64,
        oy: f64,
        oz: f64,
        inv_x: f64,
        inv_y: f64,
        inv_z: f64,
        t_min: f64,
        t_max: f64,
    ) -> bool {
        let tx1 = (self.min_x - ox) * inv_x;
        let tx2 = (self.max_x - ox) * inv_x;
        let tmin = t_min.max(tx1.min(tx2));
        let tmax = t_max.min(tx1.max(tx2));
        if tmax < tmin {
            return false;
        }
        let ty1 = (self.min_y - oy) * inv_y;
        let ty2 = (self.max_y - oy) * inv_y;
        let tmin = tmin.max(ty1.min(ty2));
        let tmax = tmax.min(ty1.max(ty2));
        if tmax < tmin {
            return false;
        }
        let tz1 = (self.min_z - oz) * inv_z;
        let tz2 = (self.max_z - oz) * inv_z;
        let tmin = tmin.max(tz1.min(tz2));
        let tmax = tmax.min(tz1.max(tz2));
        tmax >= tmin && tmax >= t_min
    }

    #[inline]
    pub fn transform(&self, m: &Affine3x4) -> Self {
        let xs = [self.min_x, self.max_x];
        let ys = [self.min_y, self.max_y];
        let zs = [self.min_z, self.max_z];
        let mut out = Self::new(
            f64::INFINITY,
            f64::INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
        );
        for &x in &xs {
            for &y in &ys {
                for &z in &zs {
                    let (px, py, pz) = m.apply_point(x, y, z);
                    out.min_x = out.min_x.min(px);
                    out.max_x = out.max_x.max(px);
                    out.min_y = out.min_y.min(py);
                    out.max_y = out.max_y.max(py);
                    out.min_z = out.min_z.min(pz);
                    out.max_z = out.max_z.max(pz);
                }
            }
        }
        out
    }
}

/// Row-major 3x4 affine matrix: `[m00, m01, m02, tx, m10, m11, m12, ty, m20, m21, m22, tz]`.
#[derive(Debug, Clone, Copy)]
pub struct Affine3x4(pub [f64; 12]);

impl Affine3x4 {
    pub const IDENTITY: Self = Self([
        1.0, 0.0, 0.0, 0.0, //
        0.0, 1.0, 0.0, 0.0, //
        0.0, 0.0, 1.0, 0.0,
    ]);

    #[inline]
    pub const fn translation(tx: f64, ty: f64, tz: f64) -> Self {
        Self([
            1.0, 0.0, 0.0, tx, //
            0.0, 1.0, 0.0, ty, //
            0.0, 0.0, 1.0, tz,
        ])
    }

    #[inline]
    pub const fn scale(sx: f64, sy: f64, sz: f64) -> Self {
        Self([
            sx, 0.0, 0.0, 0.0, //
            0.0, sy, 0.0, 0.0, //
            0.0, 0.0, sz, 0.0,
        ])
    }

    #[inline]
    pub fn mul(&self, b: &Self) -> Self {
        let a = &self.0;
        let b = &b.0;
        let mut c = [0.0; 12];
        for r in 0..3 {
            let ar = r * 4;
            for col in 0..3 {
                c[ar + col] = a[ar] * b[col] + a[ar + 1] * b[4 + col] + a[ar + 2] * b[8 + col];
            }
            c[ar + 3] = a[ar] * b[3] + a[ar + 1] * b[7] + a[ar + 2] * b[11] + a[ar + 3];
        }
        Self(c)
    }

    #[inline]
    pub fn apply_point(&self, x: f64, y: f64, z: f64) -> (f64, f64, f64) {
        let m = &self.0;
        (
            m[0] * x + m[1] * y + m[2] * z + m[3],
            m[4] * x + m[5] * y + m[6] * z + m[7],
            m[8] * x + m[9] * y + m[10] * z + m[11],
        )
    }

    #[inline]
    pub fn apply_dir(&self, dx: f64, dy: f64, dz: f64) -> (f64, f64, f64) {
        let m = &self.0;
        (
            m[0] * dx + m[1] * dy + m[2] * dz,
            m[4] * dx + m[5] * dy + m[6] * dz,
            m[8] * dx + m[9] * dy + m[10] * dz,
        )
    }

    pub fn invert(&self) -> Option<Self> {
        let m = &self.0;
        let (a, b, c) = (m[0], m[1], m[2]);
        let (d, e, f) = (m[4], m[5], m[6]);
        let (g, h, i) = (m[8], m[9], m[10]);
        let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
        if det.abs() < 1e-9 {
            return None;
        }
        let inv_det = 1.0 / det;
        let mut out = [0.0; 12];
        out[0] = (e * i - f * h) * inv_det;
        out[1] = (c * h - b * i) * inv_det;
        out[2] = (b * f - c * e) * inv_det;
        out[4] = (f * g - d * i) * inv_det;
        out[5] = (a * i - c * g) * inv_det;
        out[6] = (c * d - a * f) * inv_det;
        out[8] = (d * h - e * g) * inv_det;
        out[9] = (b * g - a * h) * inv_det;
        out[10] = (a * e - b * d) * inv_det;
        let (tx, ty, tz) = (m[3], m[7], m[11]);
        out[3] = -(out[0] * tx + out[1] * ty + out[2] * tz);
        out[7] = -(out[4] * tx + out[5] * ty + out[6] * tz);
        out[11] = -(out[8] * tx + out[9] * ty + out[10] * tz);
        Some(Self(out))
    }

    /// Normal matrix for transforming local normals to world normals:
    /// inverse-transpose of the linear 3x3 submatrix.
    #[inline]
    pub fn normal_matrix_from_inverse(inv: &Self) -> Mat3 {
        let m = &inv.0;
        Mat3([
            m[0], m[4], m[8], //
            m[1], m[5], m[9], //
            m[2], m[6], m[10],
        ])
    }

    /// Pure rotation linear 3x3 (valid when matrix has uniform or unit scale).
    #[inline]
    pub fn linear_mat3(&self) -> Mat3 {
        let m = &self.0;
        Mat3([
            m[0], m[1], m[2], //
            m[4], m[5], m[6], //
            m[8], m[9], m[10],
        ])
    }

    pub fn from_quat(x: f64, y: f64, z: f64, w: f64) -> Self {
        let len = (x * x + y * y + z * z + w * w).sqrt();
        if len < 1e-6 {
            return Self::IDENTITY;
        }
        let (x, y, z, w) = (x / len, y / len, z / len, w / len);
        Self([
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - z * w),
            2.0 * (x * z + y * w),
            0.0,
            2.0 * (x * y + z * w),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - x * w),
            0.0,
            2.0 * (x * z - y * w),
            2.0 * (y * z + x * w),
            1.0 - 2.0 * (x * x + y * y),
            0.0,
        ])
    }

    pub fn from_axis_angle(ax: f64, ay: f64, az: f64, angle_rad: f64) -> Self {
        let len = (ax * ax + ay * ay + az * az).sqrt();
        if len < 1e-9 || angle_rad.abs() < 1e-9 {
            return Self::IDENTITY;
        }
        let half = angle_rad * 0.5;
        let s = half.sin() / len;
        Self::from_quat(ax * s, ay * s, az * s, half.cos())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Mat3(pub [f64; 9]);

impl Mat3 {
    #[inline]
    pub fn apply_normal(&self, nx: f64, ny: f64, nz: f64) -> (f64, f64, f64) {
        let m = &self.0;
        let x = m[0] * nx + m[1] * ny + m[2] * nz;
        let y = m[3] * nx + m[4] * ny + m[5] * nz;
        let z = m[6] * nx + m[7] * ny + m[8] * nz;
        let len = (x * x + y * y + z * z).sqrt();
        if len < 1e-12 {
            (0.0, 1.0, 0.0)
        } else {
            (x / len, y / len, z / len)
        }
    }
}

#[inline]
pub fn safe_inv(d: f64) -> f64 {
    if d.abs() < 1e-9 {
        if d < 0.0 { -1e9 } else { 1e9 }
    } else {
        1.0 / d
    }
}

#[inline]
pub fn floor_div16(v: i32) -> i32 {
    v.div_euclid(16)
}
