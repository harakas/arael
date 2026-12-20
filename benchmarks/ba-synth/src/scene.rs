//! The synthetic scenes: presets, the generator, the statistics the presets
//! are fitted by, the reference cost and the accuracy against the truth.
//!
//! A scene is a box room (walls, floor, ceiling as the preset says) with
//! points on its surfaces, and frames spaced along a path inside it. A frame
//! is a rig pose; its images are one per rig camera (`Rig` presets) or one
//! through the camera of its group (`Shared` presets, the rig a single camera
//! at the rig's origin). A point is observed by an image when it lies in
//! front of the camera within the depth limits, inside the image, at an angle
//! to its surface below the limit, and a draw keeps it (the detection rate);
//! points with fewer than two observations are dropped.
//!
//! The start state is the truth perturbed: frame rotations and centres,
//! points, focal lengths and distortion. Frame 0 and one translation
//! coordinate of frame 1 are held at their true values (the gauge), so a
//! solution is compared with the truth directly.

use crate::camera::{quat_matrix, transform, Intrinsics, Model};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, Normal};

/// A rigid transform: `x_out = R(q) x_in + t`, `q` a unit quaternion
/// `(w, x, y, z)`.
#[derive(Clone, Copy, Debug)]
pub struct Pose {
    pub q: [f64; 4],
    pub t: [f64; 3],
}

impl Pose {
    pub fn matrix(&self) -> [[f64; 3]; 3] {
        quat_matrix(self.q)
    }

    pub fn apply(&self, p: [f64; 3]) -> [f64; 3] {
        transform(&self.matrix(), self.t, p)
    }

    /// The centre: `-R^T t`.
    pub fn center(&self) -> [f64; 3] {
        let r = self.matrix();
        let t = self.t;
        [-(r[0][0] * t[0] + r[1][0] * t[1] + r[2][0] * t[2]),
         -(r[0][1] * t[0] + r[1][1] * t[1] + r[2][1] * t[2]),
         -(r[0][2] * t[0] + r[1][2] * t[1] + r[2][2] * t[2])]
    }

    /// The pose of a camera at `c` with rows `right, down, forward` of `r`.
    fn from_rows(r: [[f64; 3]; 3], c: [f64; 3]) -> Pose {
        let q = quat_of(&r);
        let rr = quat_matrix(q);
        let t = transform(&rr, [0.0; 3], c);
        Pose { q, t: [-t[0], -t[1], -t[2]] }
    }
}

/// The unit quaternion `(w, x, y, z)`, `w >= 0`, of a rotation matrix.
pub fn quat_of(r: &[[f64; 3]; 3]) -> [f64; 4] {
    let tr = r[0][0] + r[1][1] + r[2][2];
    let q = if tr > 0.0 {
        let s = (tr + 1.0).sqrt() * 2.0;
        [0.25 * s, (r[2][1] - r[1][2]) / s, (r[0][2] - r[2][0]) / s, (r[1][0] - r[0][1]) / s]
    } else if r[0][0] > r[1][1] && r[0][0] > r[2][2] {
        let s = (1.0 + r[0][0] - r[1][1] - r[2][2]).sqrt() * 2.0;
        [(r[2][1] - r[1][2]) / s, 0.25 * s, (r[0][1] + r[1][0]) / s, (r[0][2] + r[2][0]) / s]
    } else if r[1][1] > r[2][2] {
        let s = (1.0 + r[1][1] - r[0][0] - r[2][2]).sqrt() * 2.0;
        [(r[0][2] - r[2][0]) / s, (r[0][1] + r[1][0]) / s, 0.25 * s, (r[1][2] + r[2][1]) / s]
    } else {
        let s = (1.0 + r[2][2] - r[0][0] - r[1][1]).sqrt() * 2.0;
        [(r[1][0] - r[0][1]) / s, (r[0][2] + r[2][0]) / s, (r[1][2] + r[2][1]) / s, 0.25 * s]
    };
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    let s = if q[0] < 0.0 { -1.0 / n } else { 1.0 / n };
    [q[0] * s, q[1] * s, q[2] * s, q[3] * s]
}

/// `a * b` of quaternions `(w, x, y, z)`.
fn quat_mul(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
     a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
     a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
     a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
fn norm(a: [f64; 3]) -> f64 { dot(a, a).sqrt() }
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn unit(a: [f64; 3]) -> [f64; 3] { let n = norm(a); [a[0] / n, a[1] / n, a[2] / n] }

/// A camera of the rig: its intrinsics and its pose in the rig
/// (camera-from-rig).
#[derive(Clone, Debug)]
pub struct RigCamera {
    pub intrinsics: Intrinsics,
    pub cam_from_rig: Pose,
}

/// One observation: the pixel of `point` in the image of `camera` at
/// `frame`.
#[derive(Clone, Copy, Debug)]
pub struct Obs {
    pub frame: u32,
    pub camera: u32,
    pub point: u32,
    pub px: [f64; 2],
}

/// The robust loss on an observation's squared residual norm `s`, with the
/// squared scale `k2`: 0 none, 1 Cauchy, 2 soft L1, 3 Huber.
#[derive(Clone, Copy, Debug)]
pub struct Loss {
    pub kind: u32,
    pub k2: f64,
}

impl Loss {
    pub fn rho(&self, s: f64) -> f64 {
        let k2 = self.k2;
        match self.kind {
            0 => s,
            1 => k2 * (s / k2).ln_1p(),
            2 => 2.0 * s / ((1.0 + s / k2).sqrt() + 1.0),
            3 => if s <= k2 { s } else { 2.0 * (k2 * s).sqrt() - k2 },
            k => panic!("unknown loss {k}"),
        }
    }

    pub fn name(&self) -> String {
        match self.kind {
            0 => "none".into(),
            1 => format!("Cauchy, scale {} px", self.k2.sqrt()),
            2 => format!("soft L1, scale {} px", self.k2.sqrt()),
            3 => format!("Huber, scale {} px", self.k2.sqrt()),
            k => format!("loss {k}"),
        }
    }
}

/// The parameters of a solution: the frames (rig-from-world), the cameras'
/// 12 parameters and the points.
#[derive(Clone)]
pub struct Solution {
    pub frames: Vec<Pose>,
    pub cameras: Vec<[f64; 12]>,
    pub points: Vec<[f64; 3]>,
}

/// A generated problem: the start state, the observations, the gauge, the
/// loss and the truth.
pub struct Scene {
    pub name: String,
    /// The cameras with their start intrinsics.
    pub cameras: Vec<RigCamera>,
    /// Which cameras a frame's images are taken through: `frame_cameras[f]`.
    pub frame_cameras: Vec<Vec<u32>>,
    pub start: Solution,
    pub obs: Vec<Obs>,
    /// The translation coordinate of frame 1 held at its true value.
    pub held_axis: usize,
    pub loss: Loss,
    pub truth: Solution,
}

impl Scene {
    /// The images: one per frame and camera of the frame.
    pub fn images(&self) -> usize {
        self.frame_cameras.iter().map(|c| c.len()).sum()
    }

    pub fn residuals(&self) -> usize {
        2 * self.obs.len()
    }

    /// The parameters a solve moves: frames (6, frame 0 none, frame 1 five),
    /// the cameras' refined ones and the points.
    pub fn parameters(&self) -> usize {
        let frames = 6 * self.start.frames.len() - 7;
        let cams: usize = self.cameras.iter().map(|c| c.intrinsics.refined().len()).sum();
        frames + cams + 3 * self.start.points.len()
    }
}

/// The geometry of a preset: the room, the path, the frames' orientation.
#[derive(Clone, Debug)]
pub struct Layout {
    /// The room's size along x, y, z (m), walls at 0 and the size.
    pub room: [f64; 3],
    /// Which surfaces carry points: walls x=0, x=Lx, y=0, y=Ly, floor, ceiling.
    pub surfaces: [bool; 6],
    /// The path's waypoints (x, y) at `height`; closed when `closed`. The
    /// frames go round it `laps` times: a capture that passes a place again
    /// sees its points again, which makes the long tracks.
    pub waypoints: Vec<[f64; 2]>,
    pub closed: bool,
    pub laps: usize,
    pub height: f64,
    /// Random offset of each frame's position from the path (m).
    pub pos_jitter: f64,
    /// The rig's heading relative to the path's direction (deg), cycled over
    /// runs of `look_run` frames, plus a random jitter.
    pub look_yaws: Vec<f64>,
    pub look_run: usize,
    pub yaw_jitter: f64,
    /// The rig's pitch (deg, positive up), plus a random jitter.
    pub pitch: f64,
    pub pitch_jitter: f64,
    /// When set, the rig faces this point (plus the yaw offsets and the
    /// jitters) instead of the path's direction: a capture around an object.
    pub look_at: Option<[f64; 3]>,
    /// A box in the room (min and max corners) whose top and sides carry
    /// `object_share` of the points.
    pub object: Option<[[f64; 3]; 2]>,
    pub object_share: f64,
}

/// What the generator draws besides the geometry.
#[derive(Clone, Debug)]
pub struct Draws {
    /// Candidate points on the surfaces, before those seen fewer than twice
    /// are dropped.
    pub candidates: usize,
    /// The depth range a point is observed in (m).
    pub min_depth: f64,
    pub max_depth: f64,
    /// The largest angle between the viewing ray and the surface normal (deg).
    pub max_angle: f64,
    /// The share of visible points an image observes, scaled per point by
    /// `u^point_skew` and per image by `u^image_skew` (`u` uniform in 0..1):
    /// real points differ in how well they are detected, real images in how
    /// much texture they see. 0 is no spread.
    pub detect: f64,
    pub point_skew: f64,
    pub image_skew: f64,
    /// Pixels kept clear of the image border.
    pub margin: f64,
    /// The pixel noise's standard deviation, per axis.
    pub noise_px: f64,
    /// The share of observations replaced by a uniform pixel.
    pub outliers: f64,
}

/// How the start state departs from the truth.
#[derive(Clone, Debug)]
pub struct Perturb {
    /// Frame rotation (deg) and centre (m), standard deviations.
    pub rot_deg: f64,
    pub center: f64,
    /// Point position (m).
    pub point: f64,
    /// Focal length, relative.
    pub focal: f64,
    /// Distortion parameters, relative.
    pub distortion: f64,
}

/// The statistics of a real reconstruction a preset is fitted to
/// (ETH3D's, measured with measure.py; see the README).
#[derive(Clone, Copy, Debug)]
pub struct Targets {
    pub source: &'static str,
    pub images: usize,
    pub points: usize,
    pub observations: usize,
    pub track_mean: f64,
    pub track_median: f64,
    pub track_p99: f64,
    pub covis_mean: f64,
    pub depth_median: f64,
}

/// Shared cameras (`Shared`: each frame one image through its group's
/// camera) or a rig (`Rig`: each frame an image per camera).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Shared,
    Rig,
}

/// A preset: everything a scene is generated from.
#[derive(Clone, Debug)]
pub struct Preset {
    pub name: &'static str,
    pub kind: Kind,
    pub about: &'static str,
    /// `Shared`: the group cameras (frame f uses camera `f * len / frames`);
    /// `Rig`: the rig's cameras.
    pub cameras: Vec<RigCamera>,
    pub frames: usize,
    pub layout: Layout,
    pub draws: Draws,
    pub perturb: Perturb,
    pub loss: Loss,
    pub targets: Option<Targets>,
    /// arael's first damping and Ceres's first trust-region radius.
    pub lambda0: f64,
    pub ceres_radius0: f64,
}

fn intr(model: Model, w: u32, h: u32, f: [f64; 2], c: [f64; 2], e: &[f64]) -> Intrinsics {
    let mut params = [0.0; 12];
    params[0] = f[0];
    params[1] = f[1];
    params[2] = c[0];
    params[3] = c[1];
    params[4..4 + e.len()].copy_from_slice(e);
    Intrinsics { model, width: w, height: h, params }
}

/// A camera in the rig at `pos` (rig coordinates: x right, y down, z
/// forward), turned by `yaw` degrees about the rig's down axis.
fn rig_camera(intrinsics: Intrinsics, pos: [f64; 3], yaw: f64) -> RigCamera {
    let (s, c) = yaw.to_radians().sin_cos();
    // camera-from-rig: the rig rotated by -yaw about y
    let r = [[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]];
    let rp = transform(&r, [0.0; 3], pos);
    RigCamera { intrinsics, cam_from_rig: Pose { q: quat_of(&r), t: [-rp[0], -rp[1], -rp[2]] } }
}

fn at_origin(intrinsics: Intrinsics) -> RigCamera {
    RigCamera { intrinsics, cam_from_rig: Pose { q: [1.0, 0.0, 0.0, 0.0], t: [0.0; 3] } }
}

/// The presets. Sizes and statistics follow the ETH3D reconstructions in
/// the README's table; calibrations are EuRoC's, TUM-VI's and ETH3D's.
pub fn presets() -> Vec<Preset> {
    let dslr_pinhole = |f: f64| intr(Model::Pinhole, 6208, 4135, [f, f + 0.2], [3116.6, 2062.6], &[]);
    let eth3d_rig = intr(Model::Pinhole, 938, 512, [527.7, 525.7], [480.6, 304.9], &[]);
    let thin_prism = |f: f64| intr(Model::ThinPrismFisheye, 6048, 4032, [f, f - 1.4], [3041.3, 2014.1],
        &[0.21, 0.211, -0.0004, 0.0011, -0.158, 0.407, -0.0003, 0.0009]);
    let euroc = intr(Model::OpenCv, 752, 480, [458.654, 457.296], [367.215, 248.375],
        &[-0.28340811, 0.07395907, 0.00019359, 1.76187114e-05]);
    let tumvi = intr(Model::OpenCvFisheye, 512, 512, [190.978, 190.973], [254.932, 256.897],
        &[0.0034823894, 0.0007150348, -0.0020532361, 0.0002029367]);
    let none = Loss { kind: 0, k2: 1.0 };
    let dslr_perturb = Perturb { rot_deg: 0.3, center: 0.05, point: 0.03, focal: 0.01, distortion: 0.1 };
    let video_perturb = Perturb { rot_deg: 0.3, center: 0.01, point: 0.02, focal: 0.01, distortion: 0.1 };
    vec![
        Preset {
            name: "dslr",
            kind: Kind::Shared,
            about: "one pinhole DSLR camera shared by 68 images inside a hall (ETH3D exhibition_hall)",
            cameras: vec![at_origin(dslr_pinhole(3408.4))],
            frames: 68,
            layout: Layout {
                room: [13.0, 13.0, 6.0],
                surfaces: [true, true, true, true, true, false],
                waypoints: vec![[5.0, 5.0], [9.0, 5.0], [9.0, 9.0], [5.0, 9.0]],
                closed: true,
                laps: 1,
                height: 1.6,
                pos_jitter: 0.1,
                look_yaws: vec![90.0, -90.0],
                look_run: 4,
                yaw_jitter: 20.0,
                pitch: -5.0,
                pitch_jitter: 8.0,
                look_at: None,
                object: None,
                object_share: 0.0,
            },
            draws: Draws { candidates: 100_000, min_depth: 1.0, max_depth: 14.0, max_angle: 75.0,
                           detect: 0.75, point_skew: 2.5, image_skew: 0.0,
                           margin: 10.0, noise_px: 0.83, outliers: 0.0 },
            perturb: dslr_perturb.clone(),
            loss: none,
            targets: Some(Targets { source: "ETH3D exhibition_hall", images: 68, points: 43278,
                observations: 200859, track_mean: 4.64, track_median: 4.0, track_p99: 13.0,
                covis_mean: 28.2, depth_median: 7.42 }),
            lambda0: 1e-4,
            ceres_radius0: 1e4,
        },
        Preset {
            name: "rig4",
            kind: Kind::Rig,
            about: "a rig of 4 pinhole cameras, 165 frames over a close surface (ETH3D terrains)",
            cameras: vec![
                rig_camera(eth3d_rig.clone(), [-0.03, -0.03, 0.0], -20.0),
                rig_camera(eth3d_rig.clone(), [0.03, -0.03, 0.0], -20.0),
                rig_camera(eth3d_rig.clone(), [-0.03, 0.03, 0.0], 20.0),
                rig_camera(eth3d_rig.clone(), [0.03, 0.03, 0.0], 20.0),
            ],
            frames: 165,
            layout: Layout {
                room: [6.0, 6.0, 3.0],
                surfaces: [true, true, true, true, true, false],
                // an orbit along the edge of a sandbox, looking in and down
                waypoints: vec![[4.7, 3.0], [4.2, 4.2], [3.0, 4.7], [1.8, 4.2],
                                [1.3, 3.0], [1.8, 1.8], [3.0, 1.3], [4.2, 1.8]],
                closed: true,
                laps: 1,
                height: 0.9,
                pos_jitter: 0.005,
                look_yaws: vec![90.0],
                look_run: 1,
                yaw_jitter: 8.0,
                pitch: -40.0,
                pitch_jitter: 4.0,
                look_at: None,
                object: Some([[1.8, 1.8, 0.0], [4.2, 4.2, 0.3]]),
                object_share: 0.7,
            },
            draws: Draws { candidates: 300_000, min_depth: 0.3, max_depth: 2.5, max_angle: 80.0,
                           detect: 1.0, point_skew: 10.0, image_skew: 6.0,
                           margin: 5.0, noise_px: 0.70, outliers: 0.0 },
            perturb: video_perturb.clone(),
            loss: none,
            targets: Some(Targets { source: "ETH3D terrains (rig)", images: 660, points: 49283,
                observations: 810638, track_mean: 16.45, track_median: 5.0, track_p99: 158.0,
                covis_mean: 105.8, depth_median: 1.25 }),
            lambda0: 1e-4,
            ceres_radius0: 1e4,
        },
        Preset {
            name: "stereo-pinhole",
            kind: Kind::Rig,
            about: "EuRoC's stereo pair (OpenCV radial-tangential, 11 cm) on 300 frames through a hall",
            cameras: vec![
                rig_camera(euroc.clone(), [-0.055, 0.0, 0.0], 0.0),
                rig_camera(euroc.clone(), [0.055, 0.0, 0.0], 0.0),
            ],
            frames: 300,
            layout: Layout {
                room: [20.0, 14.0, 8.0],
                surfaces: [true, true, true, true, true, true],
                waypoints: vec![[5.0, 5.0], [15.0, 5.0], [15.0, 9.0], [5.0, 9.0]],
                closed: true,
                laps: 1,
                height: 2.0,
                pos_jitter: 0.02,
                look_yaws: vec![0.0],
                look_run: 1,
                yaw_jitter: 5.0,
                pitch: 0.0,
                pitch_jitter: 5.0,
                look_at: None,
                object: None,
                object_share: 0.0,
            },
            draws: Draws { candidates: 60_000, min_depth: 0.5, max_depth: 15.0, max_angle: 80.0,
                           detect: 0.9, point_skew: 4.0, image_skew: 1.0,
                           margin: 5.0, noise_px: 0.5, outliers: 0.0 },
            perturb: video_perturb.clone(),
            loss: none,
            targets: None,
            lambda0: 1e-4,
            ceres_radius0: 1e4,
        },
        Preset {
            name: "stereo-fisheye",
            kind: Kind::Rig,
            about: "TUM-VI's stereo fisheye pair (equidistant, 10.1 cm) on 300 frames in a room",
            cameras: vec![
                rig_camera(tumvi.clone(), [-0.0505, 0.0, 0.0], 0.0),
                rig_camera(tumvi.clone(), [0.0505, 0.0, 0.0], 0.0),
            ],
            frames: 300,
            layout: Layout {
                room: [7.0, 6.0, 3.0],
                surfaces: [true, true, true, true, true, true],
                waypoints: vec![[2.0, 2.0], [5.0, 2.0], [5.0, 4.0], [2.0, 4.0]],
                closed: true,
                laps: 1,
                height: 1.5,
                pos_jitter: 0.02,
                look_yaws: vec![0.0],
                look_run: 1,
                yaw_jitter: 10.0,
                pitch: 0.0,
                pitch_jitter: 8.0,
                look_at: None,
                object: None,
                object_share: 0.0,
            },
            draws: Draws { candidates: 40_000, min_depth: 0.3, max_depth: 8.0, max_angle: 80.0,
                           detect: 0.9, point_skew: 4.0, image_skew: 1.0,
                           margin: 5.0, noise_px: 0.4, outliers: 0.0 },
            perturb: video_perturb.clone(),
            loss: none,
            targets: None,
            lambda0: 1e-4,
            ceres_radius0: 1e4,
        },
        Preset {
            name: "dslr-fisheye",
            kind: Kind::Shared,
            about: "four thin-prism fisheye DSLR cameras, groups of a 38-image walk (ETH3D courtyard, distorted)",
            cameras: vec![
                at_origin(thin_prism(3411.4)),
                at_origin(thin_prism(3398.0)),
                at_origin(thin_prism(3425.0)),
                at_origin(thin_prism(3405.0)),
            ],
            frames: 38,
            layout: Layout {
                room: [21.0, 21.0, 12.0],
                surfaces: [true, true, true, true, true, false],
                waypoints: vec![[8.0, 8.0], [16.0, 8.0], [16.0, 16.0], [8.0, 16.0]],
                closed: true,
                laps: 1,
                height: 1.6,
                pos_jitter: 0.3,
                look_yaws: vec![90.0, -90.0],
                look_run: 3,
                yaw_jitter: 20.0,
                pitch: 5.0,
                pitch_jitter: 8.0,
                look_at: None,
                object: None,
                object_share: 0.0,
            },
            draws: Draws { candidates: 110_000, min_depth: 2.0, max_depth: 25.0, max_angle: 75.0,
                           detect: 0.9, point_skew: 2.5, image_skew: 0.0,
                           margin: 20.0, noise_px: 0.65, outliers: 0.0 },
            perturb: dslr_perturb.clone(),
            loss: none,
            targets: Some(Targets { source: "ETH3D courtyard (distorted)", images: 38, points: 33487,
                observations: 138821, track_mean: 4.15, track_median: 3.0, track_p99: 16.0,
                covis_mean: 19.6, depth_median: 12.44 }),
            lambda0: 1e-4,
            ceres_radius0: 1e4,
        },
    ]
}

/// The preset named `name`.
pub fn preset(name: &str) -> Preset {
    presets().into_iter().find(|p| p.name == name)
        .unwrap_or_else(|| panic!("unknown preset {name}; presets: {}",
            presets().iter().map(|p| p.name).collect::<Vec<_>>().join(", ")))
}

/// Positions along the path at equal arc length, and the path's direction
/// there.
fn path_samples(l: &Layout, n: usize) -> Vec<([f64; 2], [f64; 2])> {
    let mut pts: Vec<[f64; 2]> = Vec::new();
    for lap in 0..l.laps.max(1) {
        // an open path goes back along itself on every other lap
        if !l.closed && lap % 2 == 1 {
            pts.extend(l.waypoints.iter().rev().skip(1));
        } else if lap > 0 && !l.closed {
            pts.extend(l.waypoints.iter().skip(1));
        } else {
            pts.extend(l.waypoints.iter());
        }
    }
    if l.closed {
        pts.push(pts[0]);
    }
    let seg: Vec<f64> = pts.windows(2).map(|w| ((w[1][0] - w[0][0]).powi(2) + (w[1][1] - w[0][1]).powi(2)).sqrt()).collect();
    let total: f64 = seg.iter().sum();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        // closed: n frames over the loop; open: from end to end
        let s = if l.closed { total * i as f64 / n as f64 } else { total * i as f64 / (n - 1).max(1) as f64 };
        let mut acc = 0.0;
        let mut k = 0;
        while k + 1 < seg.len() && acc + seg[k] < s {
            acc += seg[k];
            k += 1;
        }
        let a = pts[k];
        let b = pts[k + 1];
        let u = ((s - acc) / seg[k]).clamp(0.0, 1.0);
        let d = [(b[0] - a[0]) / seg[k], (b[1] - a[1]) / seg[k]];
        out.push(([a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1])], d));
    }
    out
}

/// The rig poses (rig-from-world) of the frames.
fn frames(l: &Layout, n: usize, rng: &mut StdRng) -> Vec<Pose> {
    let gauss = Normal::new(0.0, 1.0).unwrap();
    let mut out = Vec::with_capacity(n);
    for (i, (p, d)) in path_samples(l, n).into_iter().enumerate() {
        let yaw = l.look_yaws[(i / l.look_run.max(1)) % l.look_yaws.len()] + l.yaw_jitter * gauss.sample(rng);
        let c = [p[0] + l.pos_jitter * gauss.sample(rng),
                 p[1] + l.pos_jitter * gauss.sample(rng),
                 l.height + l.pos_jitter * gauss.sample(rng)];
        // the base heading and pitch: along the path, or toward the target
        let (base, base_pitch) = match l.look_at {
            Some(t) => {
                let v = sub(t, c);
                (v[1].atan2(v[0]), v[2].atan2((v[0] * v[0] + v[1] * v[1]).sqrt()).to_degrees())
            }
            None => (d[1].atan2(d[0]), 0.0),
        };
        let pitch = base_pitch + l.pitch + l.pitch_jitter * gauss.sample(rng);
        let heading = base + yaw.to_radians();
        let (sp, cp) = pitch.to_radians().sin_cos();
        let fwd = [cp * heading.cos(), cp * heading.sin(), sp];
        let up = [0.0, 0.0, 1.0];
        let right = unit(cross(fwd, up));
        let down = cross(fwd, right);
        out.push(Pose::from_rows([right, down, fwd], c));
    }
    out
}

/// A point on the room's surfaces drawn by area, and its inward normal; or,
/// for `object_share` of the points, on the object's top and sides with the
/// outward normal.
fn surface_point(l: &Layout, rng: &mut StdRng) -> ([f64; 3], [f64; 3]) {
    if let Some([lo, hi]) = l.object {
        if rng.random::<f64>() < l.object_share {
            let s = sub(hi, lo);
            // top, x-, x+, y-, y+
            let areas = [s[0] * s[1], s[1] * s[2], s[1] * s[2], s[0] * s[2], s[0] * s[2]];
            let mut pick = rng.random::<f64>() * areas.iter().sum::<f64>();
            let mut k = 0;
            while k < 4 && pick >= areas[k] {
                pick -= areas[k];
                k += 1;
            }
            let (u, v) = (rng.random::<f64>(), rng.random::<f64>());
            return match k {
                0 => ([lo[0] + u * s[0], lo[1] + v * s[1], hi[2]], [0.0, 0.0, 1.0]),
                1 => ([lo[0], lo[1] + u * s[1], lo[2] + v * s[2]], [-1.0, 0.0, 0.0]),
                2 => ([hi[0], lo[1] + u * s[1], lo[2] + v * s[2]], [1.0, 0.0, 0.0]),
                3 => ([lo[0] + u * s[0], lo[1], lo[2] + v * s[2]], [0.0, -1.0, 0.0]),
                _ => ([lo[0] + u * s[0], hi[1], lo[2] + v * s[2]], [0.0, 1.0, 0.0]),
            };
        }
    }
    let [lx, ly, lz] = l.room;
    let areas = [ly * lz, ly * lz, lx * lz, lx * lz, lx * ly, lx * ly];
    let total: f64 = areas.iter().zip(l.surfaces).filter(|(_, on)| *on).map(|(a, _)| a).sum();
    let mut pick = rng.random::<f64>() * total;
    let mut s = 0;
    for k in 0..6 {
        if !l.surfaces[k] {
            continue;
        }
        s = k;
        if pick < areas[k] {
            break;
        }
        pick -= areas[k];
    }
    let (u, v) = (rng.random::<f64>(), rng.random::<f64>());
    match s {
        0 => ([0.0, u * ly, v * lz], [1.0, 0.0, 0.0]),
        1 => ([lx, u * ly, v * lz], [-1.0, 0.0, 0.0]),
        2 => ([u * lx, 0.0, v * lz], [0.0, 1.0, 0.0]),
        3 => ([u * lx, ly, v * lz], [0.0, -1.0, 0.0]),
        4 => ([u * lx, v * ly, 0.0], [0.0, 0.0, 1.0]),
        _ => ([u * lx, v * ly, lz], [0.0, 0.0, -1.0]),
    }
}

/// A small random rotation of `deg` standard deviation, as a quaternion.
fn small_rotation(deg: f64, rng: &mut StdRng) -> [f64; 4] {
    let g = Normal::new(0.0, deg.to_radians()).unwrap();
    let w = [g.sample(rng), g.sample(rng), g.sample(rng)];
    let a = norm(w);
    if a == 0.0 {
        return [1.0, 0.0, 0.0, 0.0];
    }
    let (s, c) = (a / 2.0).sin_cos();
    [c, s * w[0] / a, s * w[1] / a, s * w[2] / a]
}

/// Generate the scene of `preset` from `seed`.
pub fn generate(p: &Preset, seed: u64) -> Scene {
    let mut rng = StdRng::seed_from_u64(seed);
    let gauss = Normal::new(0.0, 1.0).unwrap();
    let truth_frames = frames(&p.layout, p.frames, &mut rng);
    // The cameras of each frame.
    let frame_cameras: Vec<Vec<u32>> = (0..p.frames)
        .map(|f| match p.kind {
            Kind::Rig => (0..p.cameras.len() as u32).collect(),
            Kind::Shared => vec![(f * p.cameras.len() / p.frames) as u32],
        })
        .collect();
    // The world-to-camera transforms of every image.
    let images: Vec<(u32, u32, [[f64; 3]; 3], [f64; 3], [f64; 3])> = frame_cameras.iter().enumerate()
        .flat_map(|(f, cams)| {
            let fr = &truth_frames[f];
            cams.iter().map(move |&c| (f as u32, c, fr))
        })
        .map(|(f, c, fr)| {
            let rc = p.cameras[c as usize].cam_from_rig;
            // cam_from_world = cam_from_rig * rig_from_world
            let r = mat_mul(&rc.matrix(), &fr.matrix());
            let t = transform(&rc.matrix(), rc.t, fr.t);
            let center = Pose { q: quat_of(&r), t }.center();
            (f, c, r, t, center)
        })
        .collect();

    let d = &p.draws;
    let cos_max = d.max_angle.to_radians().cos();
    let noise = Normal::new(0.0, d.noise_px).unwrap();
    let texture: Vec<f64> = (0..images.len()).map(|_| rng.random::<f64>().powf(d.image_skew)).collect();
    let mut points = Vec::new();
    let mut obs = Vec::new();
    for _ in 0..d.candidates {
        let (x, n) = surface_point(&p.layout, &mut rng);
        let strength = d.detect * rng.random::<f64>().powf(d.point_skew);
        let mut seen = Vec::new();
        for (i, &(f, c, ref r, t, center)) in images.iter().enumerate() {
            let pc = transform(r, t, x);
            let depth = pc[2];
            if depth < d.min_depth || depth > d.max_depth {
                continue;
            }
            // the ray from the camera to the point against the inward normal
            let ray = unit(sub(x, center));
            if -dot(ray, n) < cos_max {
                continue;
            }
            let cam = &p.cameras[c as usize].intrinsics;
            let Some(px) = cam.project(pc) else { continue };
            let m = d.margin;
            if px[0] < m || px[1] < m || px[0] > cam.width as f64 - m || px[1] > cam.height as f64 - m {
                continue;
            }
            if rng.random::<f64>() >= strength * texture[i] {
                continue;
            }
            seen.push((f, c, px));
        }
        if seen.len() < 2 {
            continue;
        }
        let id = points.len() as u32;
        points.push(x);
        for (f, c, px) in seen {
            let cam = &p.cameras[c as usize].intrinsics;
            let px = if rng.random::<f64>() < d.outliers {
                [rng.random::<f64>() * cam.width as f64, rng.random::<f64>() * cam.height as f64]
            } else {
                [px[0] + noise.sample(&mut rng), px[1] + noise.sample(&mut rng)]
            };
            obs.push(Obs { frame: f, camera: c, point: id, px });
        }
    }

    // The gauge: frame 0 and the coordinate of frame 1's translation that
    // scales most with the distance from frame 0.
    let c0 = truth_frames[0].center();
    let c1 = truth_frames[1].center();
    let d01 = transform(&truth_frames[1].matrix(), [0.0; 3], sub(c1, c0));
    let held_axis = (0..3).max_by(|&a, &b| d01[a].abs().total_cmp(&d01[b].abs())).unwrap();

    // The start state.
    let pt = &p.perturb;
    let mut start_frames = truth_frames.clone();
    for (f, fr) in start_frames.iter_mut().enumerate().skip(1) {
        let q = quat_mul(small_rotation(pt.rot_deg, &mut rng), fr.q);
        let c = fr.center();
        let c = [c[0] + pt.center * gauss.sample(&mut rng),
                 c[1] + pt.center * gauss.sample(&mut rng),
                 c[2] + pt.center * gauss.sample(&mut rng)];
        let r = quat_matrix(q);
        let rc = transform(&r, [0.0; 3], c);
        let mut t = [-rc[0], -rc[1], -rc[2]];
        if f == 1 {
            t[held_axis] = truth_frames[1].t[held_axis];
        }
        *fr = Pose { q, t };
    }
    let start_points: Vec<[f64; 3]> = points.iter()
        .map(|x| [x[0] + pt.point * gauss.sample(&mut rng),
                  x[1] + pt.point * gauss.sample(&mut rng),
                  x[2] + pt.point * gauss.sample(&mut rng)])
        .collect();
    let mut start_cameras = p.cameras.clone();
    for c in &mut start_cameras {
        let k = &mut c.intrinsics.params;
        k[0] *= 1.0 + pt.focal * gauss.sample(&mut rng);
        k[1] *= 1.0 + pt.focal * gauss.sample(&mut rng);
        for e in k[4..].iter_mut() {
            *e *= 1.0 + pt.distortion * gauss.sample(&mut rng);
        }
    }

    let truth = Solution {
        frames: truth_frames,
        cameras: p.cameras.iter().map(|c| c.intrinsics.params).collect(),
        points,
    };
    let start = Solution {
        frames: start_frames,
        cameras: start_cameras.iter().map(|c| c.intrinsics.params).collect(),
        points: start_points,
    };
    Scene {
        name: p.name.to_string(),
        cameras: start_cameras,
        frame_cameras,
        start,
        obs,
        held_axis,
        loss: p.loss,
        truth,
    }
}

fn mat_mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut m = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    m
}

/// The residual of one observation under a solution.
fn residual(scene: &Scene, s: &Solution, o: &Obs) -> [f64; 2] {
    let rig = &scene.cameras[o.camera as usize];
    let pr = s.frames[o.frame as usize].apply(s.points[o.point as usize]);
    let pc = rig.cam_from_rig.apply(pr);
    let mut cam = rig.intrinsics.clone();
    cam.params = s.cameras[o.camera as usize];
    let n = [pc[0] / pc[2], pc[1] / pc[2]];
    let dd = crate::camera::distort(cam.model, &cam.params, n);
    let k = &cam.params;
    [k[0] * dd[0] + k[2] - o.px[0], k[1] * dd[1] + k[3] - o.px[1]]
}

/// The cost every system is scored by: the sum over the observations of the
/// loss of the squared residual norm (no 1/2, as arael's cost; Ceres's is
/// half of it).
pub fn reference_cost(scene: &Scene, s: &Solution) -> f64 {
    scene.obs.iter().map(|o| {
        let r = residual(scene, s, o);
        scene.loss.rho(r[0] * r[0] + r[1] * r[1])
    }).sum()
}

/// The reprojection errors (px) of a solution, sorted.
pub fn reprojection_errors(scene: &Scene, s: &Solution) -> Vec<f64> {
    let mut e: Vec<f64> = scene.obs.iter().map(|o| {
        let r = residual(scene, s, o);
        (r[0] * r[0] + r[1] * r[1]).sqrt()
    }).collect();
    e.sort_by(|a, b| a.total_cmp(b));
    e
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    let i = ((sorted.len() - 1) as f64 * q / 100.0).round() as usize;
    sorted[i]
}

/// How far a solution is from the truth: the frame centres' RMS distance (m),
/// the frame rotations' RMS angle (deg) and the focal lengths' mean relative
/// error.
pub fn accuracy(scene: &Scene, s: &Solution) -> (f64, f64, f64) {
    let n = s.frames.len() as f64;
    let center = (s.frames.iter().zip(&scene.truth.frames)
        .map(|(a, b)| { let d = norm(sub(a.center(), b.center())); d * d }).sum::<f64>() / n).sqrt();
    let rot = (s.frames.iter().zip(&scene.truth.frames)
        .map(|(a, b)| {
            let qa = a.q;
            let qb = b.q;
            let c = (qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3]).abs().min(1.0);
            let ang = 2.0 * c.acos().to_degrees();
            ang * ang
        }).sum::<f64>() / n).sqrt();
    let focal = s.cameras.iter().zip(&scene.truth.cameras)
        .map(|(a, b)| ((a[0] - b[0]) / b[0]).abs() + ((a[1] - b[1]) / b[1]).abs())
        .sum::<f64>() / (2.0 * s.cameras.len() as f64);
    (center, rot, focal)
}

/// The RMS distance between two solutions' frame centres over the RMS
/// spread of `a`'s centres about their mean: a figure without units, as the
/// scenes run from a metre to tens of metres. The gauge is held, so no
/// alignment.
pub fn center_distance(a: &Solution, b: &Solution) -> f64 {
    let n = a.frames.len() as f64;
    let ca: Vec<[f64; 3]> = a.frames.iter().map(|f| f.center()).collect();
    let mean = ca.iter().fold([0.0; 3], |m, c| [m[0] + c[0] / n, m[1] + c[1] / n, m[2] + c[2] / n]);
    let spread = (ca.iter().map(|c| { let d = norm(sub(*c, mean)); d * d }).sum::<f64>() / n).sqrt();
    let rms = (ca.iter().zip(&b.frames)
        .map(|(x, y)| { let d = norm(sub(*x, y.center())); d * d }).sum::<f64>() / n).sqrt();
    rms / spread
}

/// The statistics of a scene's truth, the measures of the targets.
#[derive(Debug)]
pub struct Stats {
    pub images: usize,
    pub points: usize,
    pub observations: usize,
    pub obs_per_image_median: f64,
    pub obs_per_image_p90: f64,
    pub track_mean: f64,
    pub track_median: f64,
    pub track_p90: f64,
    pub track_p99: f64,
    pub track_max: usize,
    pub track_two: f64,
    pub covis_mean: f64,
    pub covis_max: usize,
    pub reprojection_mean: f64,
    pub depth_median: f64,
    pub spacing_median: f64,
}

pub fn stats(scene: &Scene) -> Stats {
    // images as (frame, camera) pairs, numbered in frame order
    let mut image_of = std::collections::HashMap::new();
    for (f, cams) in scene.frame_cameras.iter().enumerate() {
        for &c in cams {
            let id = image_of.len();
            image_of.insert((f as u32, c), id);
        }
    }
    let n_img = image_of.len();
    let mut per_image = vec![0usize; n_img];
    let mut tracks: Vec<Vec<usize>> = vec![Vec::new(); scene.truth.points.len()];
    let mut depth = Vec::new();
    for (k, o) in scene.obs.iter().enumerate() {
        let i = image_of[&(o.frame, o.camera)];
        per_image[i] += 1;
        tracks[o.point as usize].push(i);
        if k % 7 == 0 {
            let rig = &scene.cameras[o.camera as usize];
            let pr = scene.truth.frames[o.frame as usize].apply(scene.truth.points[o.point as usize]);
            depth.push(norm(rig.cam_from_rig.apply(pr)));
        }
    }
    let mut lens: Vec<f64> = tracks.iter().map(|t| t.len() as f64).collect();
    lens.sort_by(|a, b| a.total_cmp(b));
    let mut pi: Vec<f64> = per_image.iter().map(|&n| n as f64).collect();
    pi.sort_by(|a, b| a.total_cmp(b));
    depth.sort_by(|a, b| a.total_cmp(b));
    // co-visibility: images sharing at least 15 points with an image
    let covis: Vec<usize> = if n_img <= 4000 {
        let mut shared = vec![0u32; n_img * n_img];
        for t in &tracks {
            for &a in t {
                for &b in t {
                    if a != b {
                        shared[a * n_img + b] += 1;
                    }
                }
            }
        }
        (0..n_img).map(|a| shared[a * n_img..(a + 1) * n_img].iter().filter(|&&n| n >= 15).count()).collect()
    } else {
        Vec::new()
    };
    let centers: Vec<[f64; 3]> = scene.truth.frames.iter().map(|f| f.center()).collect();
    let mut nearest: Vec<f64> = centers.iter().enumerate().map(|(i, a)| {
        centers.iter().enumerate().filter(|(j, _)| *j != i).map(|(_, b)| norm(sub(*a, *b)))
            .fold(f64::INFINITY, f64::min)
    }).collect();
    nearest.sort_by(|a, b| a.total_cmp(b));
    let errs = reprojection_errors(scene, &scene.truth);
    Stats {
        images: n_img,
        points: scene.truth.points.len(),
        observations: scene.obs.len(),
        obs_per_image_median: percentile(&pi, 50.0),
        obs_per_image_p90: percentile(&pi, 90.0),
        track_mean: lens.iter().sum::<f64>() / lens.len().max(1) as f64,
        track_median: percentile(&lens, 50.0),
        track_p90: percentile(&lens, 90.0),
        track_p99: percentile(&lens, 99.0),
        track_max: lens.last().copied().unwrap_or(0.0) as usize,
        track_two: lens.iter().filter(|&&l| l == 2.0).count() as f64 / lens.len().max(1) as f64,
        covis_mean: if covis.is_empty() { f64::NAN } else { covis.iter().sum::<usize>() as f64 / covis.len() as f64 },
        covis_max: covis.iter().copied().max().unwrap_or(0),
        reprojection_mean: errs.iter().sum::<f64>() / errs.len().max(1) as f64,
        depth_median: percentile(&depth, 50.0),
        spacing_median: percentile(&nearest, 50.0),
    }
}

impl Stats {
    /// The statistics, against the targets when the preset has them.
    pub fn report(&self, targets: Option<&Targets>) -> String {
        let t = |f: &dyn Fn(&Targets) -> f64| match targets {
            Some(tg) => format!(" (target {})", fmt_num(f(tg))),
            None => String::new(),
        };
        let mut s = String::new();
        s += &format!("  images {}{}, points {}{}, observations {}{}\n",
            self.images, t(&|tg| tg.images as f64),
            self.points, t(&|tg| tg.points as f64),
            self.observations, t(&|tg| tg.observations as f64));
        s += &format!("  observations an image: median {:.0} p90 {:.0}\n",
            self.obs_per_image_median, self.obs_per_image_p90);
        s += &format!("  track length: mean {:.2}{} median {:.0}{} p90 {:.0} p99 {:.0}{} longest {}; share of 2 {:.2}\n",
            self.track_mean, t(&|tg| tg.track_mean),
            self.track_median, t(&|tg| tg.track_median),
            self.track_p90, self.track_p99, t(&|tg| tg.track_p99),
            self.track_max, self.track_two);
        s += &format!("  co-visible images (>= 15 shared points): mean {:.1}{} max {}\n",
            self.covis_mean, t(&|tg| tg.covis_mean), self.covis_max);
        s += &format!("  reprojection error of the truth: mean {:.3} px; depth median {:.2} m{}; frame spacing median {:.3} m (depth / spacing {:.0})",
            self.reprojection_mean, self.depth_median, t(&|tg| tg.depth_median),
            self.spacing_median, self.depth_median / self.spacing_median);
        s
    }
}

fn fmt_num(v: f64) -> String {
    if v.fract() == 0.0 { format!("{v:.0}") } else { format!("{v}") }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A preset's scene is the same from the same seed, and the truth's cost
    /// is the noise's (about 2 sigma^2 per observation).
    #[test]
    fn a_seed_gives_the_same_scene_and_the_truth_costs_the_noise() {
        let mut p = preset("dslr");
        p.draws.candidates = 3000;
        let a = generate(&p, 7);
        let b = generate(&p, 7);
        assert_eq!(a.obs.len(), b.obs.len());
        assert!(a.obs.iter().zip(&b.obs).all(|(x, y)| x.px == y.px && x.point == y.point));
        let s2 = p.draws.noise_px * p.draws.noise_px;
        let per_obs = reference_cost(&a, &a.truth) / a.obs.len() as f64;
        assert!((per_obs / (2.0 * s2) - 1.0).abs() < 0.1, "{per_obs} vs {}", 2.0 * s2);
        assert!(reference_cost(&a, &a.start) > 10.0 * reference_cost(&a, &a.truth));
    }

    /// The start state holds the gauge: frame 0 and frame 1's held
    /// coordinate are the truth's.
    #[test]
    fn the_start_holds_the_gauge() {
        let mut p = preset("rig4");
        p.draws.candidates = 2000;
        let s = generate(&p, 3);
        assert_eq!(s.start.frames[0].q, s.truth.frames[0].q);
        assert_eq!(s.start.frames[0].t, s.truth.frames[0].t);
        assert_eq!(s.start.frames[1].t[s.held_axis], s.truth.frames[1].t[s.held_axis]);
        assert_ne!(s.start.frames[1].q, s.truth.frames[1].q);
    }

    /// quat_of inverts quat_matrix.
    #[test]
    fn quat_of_inverts_the_matrix() {
        let mut rng = StdRng::seed_from_u64(1);
        for _ in 0..50 {
            let q = small_rotation(60.0, &mut rng);
            let back = quat_of(&quat_matrix(q));
            let s = if q[0] < 0.0 { -1.0 } else { 1.0 };
            for k in 0..4 {
                assert!((back[k] - s * q[k]).abs() < 1e-12, "{q:?} {back:?}");
            }
        }
    }
}
