//! Camera models in f64: the projection the generator observes with and the
//! reference cost scores by. The arael model (`model.rs`) and the Ceres runner
//! (`cpp/ceres_ba_synth.cpp`) implement the same formulas on their own; the
//! benchmark's initial-cost check holds them to these.
//!
//! A camera's parameters are 12 values: `fx, fy, cx, cy` and up to 8 extra
//! parameters in COLMAP's order for the model. Coordinates are COLMAP's: the
//! camera looks down +z, x to the right, y down.

/// The camera models, with their number in the problem file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Model {
    /// No distortion.
    Pinhole = 0,
    /// OpenCV radial-tangential: `k1, k2, p1, p2`.
    OpenCv = 1,
    /// OpenCV fisheye (equidistant, Kannala-Brandt): `k1, k2, k3, k4`.
    OpenCvFisheye = 2,
    /// COLMAP's thin-prism fisheye: `k1, k2, p1, p2, k3, k4, sx1, sy1`.
    ThinPrismFisheye = 3,
}

impl Model {
    pub fn from_u32(v: u32) -> Model {
        match v {
            0 => Model::Pinhole,
            1 => Model::OpenCv,
            2 => Model::OpenCvFisheye,
            3 => Model::ThinPrismFisheye,
            _ => panic!("unknown camera model {v}"),
        }
    }

    /// The extra parameters the model has.
    pub fn extras(self) -> usize {
        match self {
            Model::Pinhole => 0,
            Model::OpenCv | Model::OpenCvFisheye => 4,
            Model::ThinPrismFisheye => 8,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Model::Pinhole => "pinhole",
            Model::OpenCv => "opencv",
            Model::OpenCvFisheye => "opencv-fisheye",
            Model::ThinPrismFisheye => "thin-prism-fisheye",
        }
    }
}

/// A camera's intrinsics: the model, the image size and the 12 parameters.
#[derive(Clone, Debug)]
pub struct Intrinsics {
    pub model: Model,
    pub width: u32,
    pub height: u32,
    /// `fx, fy, cx, cy, e0 .. e7`.
    pub params: [f64; 12],
}

impl Intrinsics {
    /// The parameters a solve refines: the focal lengths and the model's
    /// extra parameters; the principal point is held, as COLMAP holds it.
    pub fn refined(&self) -> Vec<usize> {
        let mut r = vec![0, 1];
        r.extend(4..4 + self.model.extras());
        r
    }

    /// The pixel of a camera-frame point, or `None` behind the camera.
    pub fn project(&self, p: [f64; 3]) -> Option<[f64; 2]> {
        if p[2] <= 0.0 {
            return None;
        }
        let d = distort(self.model, &self.params, [p[0] / p[2], p[1] / p[2]]);
        let k = &self.params;
        Some([k[0] * d[0] + k[2], k[1] * d[1] + k[3]])
    }
}

/// The equidistant fisheye image of a normalized point: scaled by
/// `atan(r) / r`, the point itself where `r` is 0.
fn fisheye_normal(n: [f64; 2]) -> [f64; 2] {
    let r = (n[0] * n[0] + n[1] * n[1]).sqrt();
    let s = if r > f64::EPSILON { r.atan() / r } else { 1.0 };
    [n[0] * s, n[1] * s]
}

/// The distorted normalized point of the normalized point `n`.
pub fn distort(model: Model, k: &[f64; 12], n: [f64; 2]) -> [f64; 2] {
    let e = &k[4..];
    match model {
        Model::Pinhole => n,
        Model::OpenCv => {
            let (u, v) = (n[0], n[1]);
            let (u2, v2, uv) = (u * u, v * v, u * v);
            let r2 = u2 + v2;
            let radial = e[0] * r2 + e[1] * r2 * r2;
            [u + u * radial + 2.0 * e[2] * uv + e[3] * (r2 + 2.0 * u2),
             v + v * radial + 2.0 * e[3] * uv + e[2] * (r2 + 2.0 * v2)]
        }
        Model::OpenCvFisheye => {
            let m = fisheye_normal(n);
            let t2 = m[0] * m[0] + m[1] * m[1];
            let s = 1.0 + t2 * (e[0] + t2 * (e[1] + t2 * (e[2] + t2 * e[3])));
            [m[0] * s, m[1] * s]
        }
        Model::ThinPrismFisheye => {
            let m = fisheye_normal(n);
            let (u, v) = (m[0], m[1]);
            let (u2, v2, uv) = (u * u, v * v, u * v);
            let r2 = u2 + v2;
            let radial = r2 * (e[0] + r2 * (e[1] + r2 * (e[4] + r2 * e[5])));
            [u + u * radial + 2.0 * e[2] * uv + e[3] * (r2 + 2.0 * u2) + e[6] * r2,
             v + v * radial + 2.0 * e[3] * uv + e[2] * (r2 + 2.0 * v2) + e[7] * r2]
        }
    }
}

/// A rotation as a unit quaternion `(w, x, y, z)`, to its matrix (rows).
pub fn quat_matrix(q: [f64; 4]) -> [[f64; 3]; 3] {
    let [w, x, y, z] = q;
    [[1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
     [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
     [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)]]
}

/// `r * p + t`.
pub fn transform(r: &[[f64; 3]; 3], t: [f64; 3], p: [f64; 3]) -> [f64; 3] {
    [r[0][0] * p[0] + r[0][1] * p[1] + r[0][2] * p[2] + t[0],
     r[1][0] * p[0] + r[1][1] * p[1] + r[1][2] * p[2] + t[1],
     r[2][0] * p[0] + r[2][1] * p[1] + r[2][2] * p[2] + t[2]]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Without distortion the projection is the pinhole one, and every
    /// distortion model is the identity at zero parameters except the fisheye
    /// angle.
    #[test]
    fn zero_distortion_is_the_pinhole_or_the_fisheye_angle() {
        let mut k = [0.0; 12];
        k[..4].copy_from_slice(&[500.0, 510.0, 320.0, 240.0]);
        let p = [0.3, -0.2, 2.0];
        let pin = Intrinsics { model: Model::Pinhole, width: 640, height: 480, params: k };
        assert_eq!(pin.project(p), Some([500.0 * 0.15 + 320.0, 510.0 * -0.1 + 240.0]));
        let cv = Intrinsics { model: Model::OpenCv, ..pin.clone() };
        assert_eq!(cv.project(p), pin.project(p));
        let n = [0.15, -0.1];
        let r: f64 = (0.15f64 * 0.15 + 0.01).sqrt();
        let f = distort(Model::OpenCvFisheye, &k, n);
        assert!((f[0] - 0.15 * r.atan() / r).abs() < 1e-15);
        assert_eq!(distort(Model::ThinPrismFisheye, &k, n), f);
        assert_eq!(pin.project([0.0, 0.0, -1.0]), None);
    }

    /// The quaternion's matrix rotates as the quaternion does.
    #[test]
    fn the_quaternion_matrix_is_a_rotation() {
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let r = quat_matrix([h, 0.0, 0.0, h]); // 90 degrees about z
        let p = transform(&r, [0.0; 3], [1.0, 0.0, 0.0]);
        assert!((p[0]).abs() < 1e-15 && (p[1] - 1.0).abs() < 1e-15 && p[2].abs() < 1e-15);
    }
}
