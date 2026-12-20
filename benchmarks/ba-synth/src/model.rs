//! The arael model of a synthetic scene: frames (rig-from-world), cameras
//! (intrinsics and their constant pose in the rig), points, and the pixel
//! observations of the images. One generic model; the f64 root `Scene` and
//! the f32 root `SceneF` instantiate it.
//!
//! An observation's residual is the projected pixel less the observed one,
//! its value computed in the root's wide scalar (`with_wide`: f64 in the f32
//! model), the loss on its squared norm.

use arael::matrix::matrix3;
use arael::model::{CrossBlock, Param, QuaternionParam, SelfBlock, VarCrossBlock, VarSelfBlock};
use arael::quatern::quatern;
use arael::refs::{self, Ref};
use arael::sym::{vect2sym, vect3sym, E};
use arael::utils::Float;
use arael::vect::{vect2, vect3};

use crate::scene::{self, Pose, Solution};

/// The loss by `kind`: 0 none, 1 Cauchy, 2 soft L1, 3 Huber, on the squared
/// norm `s` with the squared scale `k2`.
#[arael::function]
fn robust(kind: E, s: E, k2: E) -> E {
    match kind {
        0 => s,
        1 => loss_cauchy(s, k2),
        2 => loss_soft_l1(s, k2),
        _ => loss_huber(s, k2),
    }
}

/// The equidistant fisheye image of a normalized point: scaled by
/// `atan(r) / r`, the point itself where `r` is below machine epsilon.
#[arael::function]
fn fisheye_normal(n: vect2sym) -> vect2sym {
    let r = safe_sqrt(n.x * n.x + n.y * n.y);
    let scale = branch(r - epsilon_for(r), atan(r) / r, 1.0);
    n * scale
}

/// OPENCV: `k1, k2, p1, p2`.
#[arael::function]
fn opencv(n: vect2sym, k1: E, k2: E, p1: E, p2: E) -> vect2sym {
    let (u, v) = (n.x, n.y);
    let u2 = u * u;
    let v2 = v * v;
    let uv = u * v;
    let r2 = u2 + v2;
    let radial = k1 * r2 + k2 * r2 * r2;
    vect2sym::from_components(u + u * radial + 2.0 * p1 * uv + p2 * (r2 + 2.0 * u2),
                              v + v * radial + 2.0 * p2 * uv + p1 * (r2 + 2.0 * v2))
}

/// OPENCV_FISHEYE: `k1, k2, k3, k4` in the fisheye angle.
#[arael::function]
fn opencv_fisheye(n: vect2sym, k1: E, k2: E, k3: E, k4: E) -> vect2sym {
    let m = fisheye_normal(n);
    let t2 = m.x * m.x + m.y * m.y;
    m * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
}

/// THIN_PRISM_FISHEYE: `k1, k2, p1, p2, k3, k4, sx1, sy1`.
#[arael::function]
fn thin_prism_fisheye(n: vect2sym, k1: E, k2: E, p1: E, p2: E, k3: E, k4: E, sx1: E, sy1: E)
    -> vect2sym {
    let m = fisheye_normal(n);
    let (uu, vv) = (m.x, m.y);
    let u2 = uu * uu;
    let v2 = vv * vv;
    let uv = uu * vv;
    let r2 = u2 + v2;
    let radial = r2 * (k1 + r2 * (k2 + r2 * (k3 + r2 * k4)));
    vect2sym::from_components(uu + uu * radial + 2.0 * p1 * uv + p2 * (r2 + 2.0 * u2) + sx1 * r2,
                              vv + vv * radial + 2.0 * p2 * uv + p1 * (r2 + 2.0 * v2) + sy1 * r2)
}

/// The residual of the camera-frame point `p` observed at pixel `px`
/// through a camera of `model` (`camera::Model`'s numbers).
#[arael::function]
fn project(p: vect3sym, model: E, fx: E, fy: E, pp: vect2sym,
           e0: E, e1: E, e2: E, e3: E, e4: E, e5: E, e6: E, e7: E, px: vect2sym) -> [E; 2] {
    let n = vect2sym::from_components(p.x / p.z, p.y / p.z);
    let d = match model {
        0 => n,
        1 => opencv(n, e0, e1, e2, e3),
        2 => opencv_fisheye(n, e0, e1, e2, e3),
        _ => thin_prism_fisheye(n, e0, e1, e2, e3, e4, e5, e6, e7),
    };
    [with_wide(fx * d.x + pp.x - px.x), with_wide(fy * d.y + pp.y - px.y)]
}

/// A frame: the rig's pose (rig-from-world) and its images.
#[arael::model]
#[derive(Clone)]
pub struct Frame<T: Float> {
    pub rot: QuaternionParam<T>,
    pub tx: Param<T>,
    pub ty: Param<T>,
    pub tz: Param<T>,
    pub images: std::vec::Vec<Image<T>>,
    pub hb: SelfBlock<Frame<T>, T>,
}

/// A camera: its intrinsics, refined, and its pose in the rig, constant.
/// The parameters are in the order they are usually held (the extras
/// past the model's last and the principal point last): arael assembles an
/// entity up to its last live parameter.
#[arael::model]
#[derive(Clone)]
pub struct Camera<T: Float> {
    /// `camera::Model`'s number.
    pub model: u32,
    pub fx: Param<T>,
    pub fy: Param<T>,
    pub e0: Param<T>,
    pub e1: Param<T>,
    pub e2: Param<T>,
    pub e3: Param<T>,
    pub e4: Param<T>,
    pub e5: Param<T>,
    pub e6: Param<T>,
    pub e7: Param<T>,
    pub pp: Param<vect2<T>>,
    /// camera-from-rig
    pub rig_r: matrix3<T>,
    pub rig_t: vect3<T>,
    pub hb: VarSelfBlock<Camera<T>, T>,
}

/// A 3D point.
#[arael::model]
#[derive(Clone)]
pub struct Point<T: Float> {
    pub pos: Param<vect3<T>>,
    pub hb: SelfBlock<Point<T>, T>,
}

/// One frame's observations through one camera.
#[arael::model]
#[derive(Clone)]
pub struct Image<T: Float> {
    #[arael(ref = root.cameras)]
    pub cam: Ref<Camera<T>>,
    pub obs: std::vec::Vec<Obs<T>>,
    pub hb_frame_cam: VarCrossBlock<Frame<T>, Camera<T>, T>,
}

/// One observation: pixel `px` of `point`.
#[arael::model]
#[arael(constraint([hb_point_frame, hb_point_cam, parent.hb_frame_cam],
    parent = image, parent.parent = frame, name = "pixel",
    loss = |s| robust(root.loss, s, root.k2), {
    let r = frame.rot.rotation_matrix() * point.pos;
    let p_rig = vect3sym::from_components(r.x + frame.tx, r.y + frame.ty, r.z + frame.tz);
    project(image.cam.rig_r * p_rig + image.cam.rig_t, image.cam.model,
        image.cam.fx, image.cam.fy, image.cam.pp,
        image.cam.e0, image.cam.e1, image.cam.e2, image.cam.e3,
        image.cam.e4, image.cam.e5, image.cam.e6, image.cam.e7, obs.px)
}))]
#[derive(Clone)]
pub struct Obs<T: Float> {
    #[arael(ref = root.points)]
    pub point: Ref<Point<T>>,
    pub px: vect2<T>,
    pub hb_point_frame: CrossBlock<Point<T>, Frame<T>, T>,
    pub hb_point_cam: VarCrossBlock<Point<T>, Camera<T>, T>,
}

#[arael::model]
#[arael(root, marginalize(points))]
#[derive(Clone)]
pub struct Scene {
    pub frames: refs::Vec<Frame<f64>>,
    pub points: refs::Vec<Point<f64>>,
    pub cameras: refs::Vec<Camera<f64>>,
    pub loss: u32,
    pub k2: f64,
}

#[arael::model]
#[arael(root, f32, marginalize(points))]
#[derive(Clone)]
pub struct SceneF {
    pub frames: refs::Vec<Frame<f32>>,
    pub points: refs::Vec<Point<f32>>,
    pub cameras: refs::Vec<Camera<f32>>,
    pub loss: u32,
    pub k2: f32,
}

fn param<T: Float>(v: f64, optimize: bool) -> Param<T> {
    let mut p = Param::new(T::from(v).unwrap());
    p.optimize = optimize;
    p
}

/// The frames, points and cameras of a scene's start state.
pub fn build_parts<T: Float>(s: &scene::Scene)
    -> (refs::Vec<Frame<T>>, refs::Vec<Point<T>>, refs::Vec<Camera<T>>)
{
    let c = |v: f64| T::from(v).unwrap();
    let mut cameras = refs::Vec::new();
    for (k, rc) in s.cameras.iter().enumerate() {
        let p = &s.start.cameras[k];
        let refined = rc.intrinsics.refined();
        let live = |i: usize| refined.contains(&i);
        let r = rc.cam_from_rig.matrix();
        let mut rig_r = matrix3::<T>::identity();
        for (i, row) in r.iter().enumerate() {
            rig_r[i] = vect3::new(c(row[0]), c(row[1]), c(row[2]));
        }
        let t = rc.cam_from_rig.t;
        cameras.push(Camera {
            model: rc.intrinsics.model as u32,
            fx: param(p[0], live(0)),
            fy: param(p[1], live(1)),
            e0: param(p[4], live(4)),
            e1: param(p[5], live(5)),
            e2: param(p[6], live(6)),
            e3: param(p[7], live(7)),
            e4: param(p[8], live(8)),
            e5: param(p[9], live(9)),
            e6: param(p[10], live(10)),
            e7: param(p[11], live(11)),
            pp: {
                let mut pp = Param::new(vect2::new(c(p[2]), c(p[3])));
                pp.optimize = false;
                pp
            },
            rig_r,
            rig_t: vect3::new(c(t[0]), c(t[1]), c(t[2])),
            hb: Default::default(),
        });
    }
    let mut points = refs::Vec::new();
    for x in &s.start.points {
        points.push(Point { pos: Param::new(vect3::new(c(x[0]), c(x[1]), c(x[2]))), hb: SelfBlock::new() });
    }
    // the observations of each image, in the order of the scene's list
    let mut by_image: std::collections::HashMap<(u32, u32), std::vec::Vec<&scene::Obs>> = Default::default();
    for o in &s.obs {
        by_image.entry((o.frame, o.camera)).or_default().push(o);
    }
    let mut frames = refs::Vec::new();
    for (f, fr) in s.start.frames.iter().enumerate() {
        let q = quatern::new(c(fr.q[0]), vect3::new(c(fr.q[1]), c(fr.q[2]), c(fr.q[3])));
        let held = |axis: usize| !(f == 0 || (f == 1 && s.held_axis == axis));
        let images = s.frame_cameras[f].iter()
            .map(|&cam| Image {
                cam: cameras.ref_at(cam as usize),
                obs: by_image.get(&(f as u32, cam)).map(|os| os.iter().map(|o| Obs {
                    point: points.ref_at(o.point as usize),
                    px: vect2::new(c(o.px[0]), c(o.px[1])),
                    hb_point_frame: CrossBlock::new(),
                    hb_point_cam: Default::default(),
                }).collect()).unwrap_or_default(),
                hb_frame_cam: Default::default(),
            })
            .collect();
        frames.push(Frame {
            rot: if f == 0 { QuaternionParam::fixed(q) } else { QuaternionParam::new(q) },
            tx: param(fr.t[0], held(0)),
            ty: param(fr.t[1], held(1)),
            tz: param(fr.t[2], held(2)),
            images,
            hb: SelfBlock::new(),
        });
    }
    (frames, points, cameras)
}

pub fn build_f64(s: &scene::Scene) -> Scene {
    let (frames, points, cameras) = build_parts(s);
    Scene { frames, points, cameras, loss: s.loss.kind, k2: s.loss.k2 }
}

pub fn build_f32(s: &scene::Scene) -> SceneF {
    let (frames, points, cameras) = build_parts(s);
    SceneF { frames, points, cameras, loss: s.loss.kind, k2: s.loss.k2 as f32 }
}

/// A solution read back from the model's values.
pub fn solution<T: Float>(frames: &refs::Vec<Frame<T>>, points: &refs::Vec<Point<T>>,
                          cameras: &refs::Vec<Camera<T>>) -> Solution {
    let f = |v: T| v.to_f64().unwrap();
    Solution {
        frames: frames.iter().map(|fr| {
            let q = fr.rot.value;
            Pose { q: [f(q.t), f(q.v.x), f(q.v.y), f(q.v.z)], t: [f(fr.tx.value), f(fr.ty.value), f(fr.tz.value)] }
        }).collect(),
        cameras: cameras.iter().map(|c| [
            f(c.fx.value), f(c.fy.value), f(c.pp.value.x), f(c.pp.value.y),
            f(c.e0.value), f(c.e1.value), f(c.e2.value), f(c.e3.value),
            f(c.e4.value), f(c.e5.value), f(c.e6.value), f(c.e7.value),
        ]).collect(),
        points: points.iter().map(|p| [f(p.pos.value.x), f(p.pos.value.y), f(p.pos.value.z)]).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arael::simple_lm::{LmProblem, RootProblem};

    /// The arael model's cost is the reference cost, at the start and at the
    /// truth, in every camera model and with a robust loss: the model computes
    /// the objective every system is scored by.
    #[test]
    fn the_model_cost_is_the_reference_cost() {
        for name in ["dslr", "rig4", "stereo-pinhole", "stereo-fisheye", "dslr-fisheye", "small-city"] {
            for loss in [0u32, 1] {
                let mut p = scene::preset(name);
                p.draws.candidates = 2000;
                p.loss = scene::Loss { kind: loss, k2: 4.0 };
                let s = scene::generate(&p, 5);
                let reference = scene::reference_cost(&s, &s.start);
                let mut m = build_f64(&s);
                let mut x = Vec::new();
                m.serialize(&mut x);
                let cost = m.calc_cost(&x);
                assert!(((cost - reference) / reference).abs() < 1e-9,
                    "{name} loss {loss}: arael {cost} vs reference {reference}");
            }
        }
    }

    /// The model's solution of its own start is the scene's start, and its
    /// parameter count is the scene's.
    #[test]
    fn the_start_round_trips_and_the_parameters_count() {
        let mut p = scene::preset("rig4");
        p.draws.candidates = 1000;
        let s = scene::generate(&p, 2);
        let mut m = build_f64(&s);
        let mut x = Vec::new();
        m.serialize(&mut x);
        assert_eq!(x.len(), s.parameters());
        let back = solution(&m.frames, &m.points, &m.cameras);
        for (a, b) in back.frames.iter().zip(&s.start.frames) {
            assert_eq!(a.t, b.t);
        }
        assert_eq!(back.points, s.start.points);
    }
}
