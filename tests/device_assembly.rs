//! The device assembly (feature `gpu-cuda`, `gpu-hip`, `gpu-metal` or
//! `gpu-cpu`): a root whose constraints all have a device form assembles
//! its gradient, Hessian tiles and cost on the GPU to what the CPU assembly
//! gives against the same pattern.
#![cfg(any(feature = "gpu-cuda", feature = "gpu-hip", feature = "gpu-cpu", gpu_metal))]

use arael::df32;
use arael::angle::AngleParam;
use arael::model::{CrossBlock, MixedEulerAngleParam, Param, QuaternionParam, SelfBlock, SimpleEulerAngleParam, VarSelfBlock};
use arael::refs::{self, Ref};
use arael::simple_lm::{GpuDevice, GpuReport, GpuWork, LmProblem, LmProblemInternals, RootProblem};
use arael::utils::Float;
use arael::vect::{vect2, vect3};

/// The bundle-adjustment camera of benchmarks/bal: translation, rotation,
/// (f, k1, k2), and the depth under which an observation is dropped.
#[arael::model]
#[derive(Clone)]
pub struct Camera<T: Float> {
    pub t: Param<vect3<T>>,
    pub ea: MixedEulerAngleParam<T>,
    pub intr: Param<vect3<T>>,
    pub zdrop: T,
    pub hb: SelfBlock<Camera<T>, T>,
}

#[arael::model]
#[derive(Clone)]
pub struct Point<T: Float> {
    pub pos: Param<vect3<T>>,
    pub hb: SelfBlock<Point<T>, T>,
}

#[arael::model]
#[arael(constraint(hb, {
    let pc = cam.ea.rotation_matrix() * pt.pos + cam.t;
    let keep = -pc.z - cam.zdrop;
    let px = -pc.x / pc.z;
    let py = -pc.y / pc.z;
    let r2 = px * px + py * py;
    let d = 1.0 + r2 * (cam.intr.y + cam.intr.z * r2);
    [branch(keep, with_wide(cam.intr.x * d * px - obs.xy.x), 0.0),
     branch(keep, with_wide(cam.intr.x * d * py - obs.xy.y), 0.0)]
}))]
#[derive(Clone)]
pub struct Obs<T: Float> {
    #[arael(ref = root.cameras)]
    pub cam: Ref<Camera<T>>,
    #[arael(ref = root.points)]
    pub pt: Ref<Point<T>>,
    pub xy: vect2<T>,
    pub hb: CrossBlock<Camera<T>, Point<T>, T>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct Scene {
    pub cameras: refs::Vec<Camera<f64>>,
    pub points: refs::Vec<Point<f64>>,
    pub observations: std::vec::Vec<Obs<f64>>,
}

#[arael::model]
// The cost summed in f64: the solver compares costs, and f32 sums leave
// differences of rounding noise that can stop a solve short of its optimum.
#[arael(root, f32, cost_f64)]
#[derive(Clone)]
pub struct SceneF {
    pub cameras: refs::Vec<Camera<f32>>,
    pub points: refs::Vec<Point<f32>>,
    pub observations: std::vec::Vec<Obs<f32>>,
}

/// The camera with its rotation's state in df32, for an f32 root with
/// `wide = df32` (the macro takes one type parameter per entity, so a
/// concrete copy).
#[arael::model]
#[derive(Clone)]
pub struct CameraW {
    pub t: Param<vect3<f32>>,
    pub ea: MixedEulerAngleParam<f32, df32>,
    pub intr: Param<vect3<f32>>,
    pub zdrop: f32,
    pub hb: SelfBlock<CameraW, f32>,
}

#[arael::model]
#[arael(constraint(hb, {
    let pc = cam.ea.rotation_matrix() * pt.pos + cam.t;
    let keep = -pc.z - cam.zdrop;
    let px = -pc.x / pc.z;
    let py = -pc.y / pc.z;
    let r2 = px * px + py * py;
    let d = 1.0 + r2 * (cam.intr.y + cam.intr.z * r2);
    [branch(keep, with_wide(cam.intr.x * d * px - obsw.xy.x), 0.0),
     branch(keep, with_wide(cam.intr.x * d * py - obsw.xy.y), 0.0)]
}))]
#[derive(Clone)]
pub struct ObsW {
    #[arael(ref = root.cameras)]
    pub cam: Ref<CameraW>,
    #[arael(ref = root.points)]
    pub pt: Ref<Point<f32>>,
    pub xy: vect2<f32>,
    pub hb: CrossBlock<CameraW, Point<f32>, f32>,
}

#[arael::model]
#[arael(root, f32, wide = df32)]
#[derive(Clone)]
pub struct SceneW {
    pub cameras: refs::Vec<CameraW>,
    pub points: refs::Vec<Point<f32>>,
    pub observations: std::vec::Vec<ObsW>,
}

/// A point held near the origin.
#[arael::model]
#[arael(constraint(hb, { [priorpoint.pos.x - 1.0, priorpoint.pos.y, priorpoint.pos.z] }))]
#[derive(Clone)]
pub struct PriorPoint {
    pub pos: Param<vect3<f64>>,
    pub hb: SelfBlock<PriorPoint>,
}

/// Two points a unit apart, a `coo` constraint, which has no device form
/// yet.
#[arael::model]
#[arael(constraint(coo, { [b.pos.x - a.pos.x - 1.0] }))]
#[derive(Clone)]
pub struct Apart {
    #[arael(ref = root.points)]
    pub a: Ref<PriorPoint>,
    #[arael(ref = root.points)]
    pub b: Ref<PriorPoint>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct Priors {
    pub points: refs::Vec<PriorPoint>,
    pub aparts: std::vec::Vec<Apart>,
}

/// A scene's cameras, points and observations.
type Parts<T> = (refs::Vec<Camera<T>>, refs::Vec<Point<T>>, std::vec::Vec<Obs<T>>);

struct Lcg(u64);
impl Lcg {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    }
}

/// Six cameras looking down -z at forty points about five units away,
/// each point seen by three or four cameras; camera 2's intrinsics fixed,
/// camera 4's observations dropped by its depth guard.
fn scene<T: Float>() -> Parts<T> {
    let mut rng = Lcg(7);
    let c = |v: f64| T::from(v).unwrap();
    let mut cameras = refs::Vec::new();
    for k in 0..6 {
        let ea = arael::vect::vect3d::new(0.1 * rng.uniform(), 0.1 * rng.uniform(), 0.3 * rng.uniform());
        let intr = vect3::new(c(500.0 + 10.0 * k as f64), c(0.01 * rng.uniform()), c(0.001 * rng.uniform()));
        cameras.push(Camera {
            t: Param::new(vect3::new(c(rng.uniform()), c(rng.uniform()), c(0.2 * rng.uniform()))),
            ea: MixedEulerAngleParam::new(ea),
            intr: if k == 2 { Param::fixed(intr) } else { Param::new(intr) },
            zdrop: c(if k == 4 { 1e30 } else { -1e30 }),
            hb: SelfBlock::new(),
        });
    }
    let mut points = refs::Vec::new();
    for _ in 0..40 {
        points.push(Point { pos: Param::new(vect3::new(c(2.0 * rng.uniform()), c(2.0 * rng.uniform()), c(-5.0 + rng.uniform()))), hb: SelfBlock::new() });
    }
    let mut observations = std::vec::Vec::new();
    for p in 0..40 {
        for j in 0..(3 + p % 2) {
            let cam = (p + 2 * j) % 6;
            observations.push(Obs {
                cam: cameras.ref_at(cam),
                pt: points.ref_at(p),
                xy: vect2::new(c(40.0 * rng.uniform()), c(40.0 * rng.uniform())),
                hb: CrossBlock::new(),
            });
        }
    }
    (cameras, points, observations)
}

/// The parameters, moved off the serialized point so the rotations' steps
/// are not zero.
fn perturbed<T: Float>(x: &[T]) -> Vec<T> {
    x.iter().enumerate().map(|(i, &v)| v + T::from(1e-3 * ((i % 7) as f64 - 3.0)).unwrap()).collect()
}

/// A scene whose observations are the projections of true cameras and
/// points plus half a pixel of noise, the points and translations then
/// moved off the truth: what a solve starts from.
fn consistent_scene<T: Float>() -> Parts<T> {
    consistent_scene_of(6, 60, 11)
}

/// [`consistent_scene`] with `nc` cameras and `np` points, from `seed`.
fn consistent_scene_of<T: Float>(nc: usize, np: usize, seed: u64) -> Parts<T> {
    consistent_scene_seen(nc, np, |pi| 3 + pi % 2, seed)
}

/// [`consistent_scene_of`] with point `p` seen by `seen(p)` cameras, every
/// second one in turn (`nc` odd for more than half of them).
fn consistent_scene_seen<T: Float>(nc: usize, np: usize, seen: impl Fn(usize) -> usize, seed: u64) -> Parts<T> {
    let mut rng = Lcg(seed);
    let c = |v: f64| T::from(v).unwrap();
    let mut cams = Vec::new();
    for k in 0..nc {
        let ea = arael::vect::vect3d::new(0.05 * rng.uniform(), 0.05 * rng.uniform(), 0.2 * rng.uniform());
        let t = arael::vect::vect3d::new(0.5 * rng.uniform(), 0.5 * rng.uniform(), 0.1 * rng.uniform());
        cams.push((ea, t, 500.0 + 10.0 * k as f64, 0.01 * rng.uniform(), 0.001 * rng.uniform()));
    }
    let pts: Vec<arael::vect::vect3d> = (0..np).map(|_| arael::vect::vect3d::new(2.0 * rng.uniform(), 2.0 * rng.uniform(), -5.0 + rng.uniform())).collect();
    let mut cameras = refs::Vec::new();
    for &(ea, t, f, k1, k2) in &cams {
        let moved = t + arael::vect::vect3d::new(0.01 * rng.uniform(), 0.01 * rng.uniform(), 0.01 * rng.uniform());
        cameras.push(Camera {
            t: Param::new(vect3::new(c(moved.x), c(moved.y), c(moved.z))),
            ea: MixedEulerAngleParam::new(ea),
            intr: Param::new(vect3::new(c(f), c(k1), c(k2))),
            zdrop: c(-1e30),
            hb: SelfBlock::new(),
        });
    }
    let mut points = refs::Vec::new();
    for p in &pts {
        let q = *p + arael::vect::vect3d::new(0.02 * rng.uniform(), 0.02 * rng.uniform(), 0.02 * rng.uniform());
        points.push(Point { pos: Param::new(vect3::new(c(q.x), c(q.y), c(q.z))), hb: SelfBlock::new() });
    }
    let mut observations = std::vec::Vec::new();
    for (pi, p) in pts.iter().enumerate() {
        for j in 0..seen(pi) {
            let ci = (pi + 2 * j) % nc;
            let (ea, t, f, k1, k2) = cams[ci];
            let pc = arael::matrix::matrix3d::rotation_from_euler_angles(ea) * *p + t;
            let (px, py) = (-pc.x / pc.z, -pc.y / pc.z);
            let r2 = px * px + py * py;
            let d = 1.0 + r2 * (k1 + k2 * r2);
            observations.push(Obs {
                cam: cameras.ref_at(ci),
                pt: points.ref_at(pi),
                xy: vect2::new(c(f * d * px + 0.5 * rng.uniform()), c(f * d * py + 0.5 * rng.uniform())),
                hb: CrossBlock::new(),
            });
        }
    }
    (cameras, points, observations)
}

/// The GPU runtimes compiled in that solve an f64 model as written, on
/// device 0, in both wide scalars. Metal, without f64, solves the f32 twins
/// ([`f32_devices`]).
fn devices() -> Vec<GpuDevice> {
    #[allow(unused_mut)]
    let mut v = Vec::new();
    #[cfg(feature = "gpu-cuda")]
    v.extend([GpuDevice::cuda(0), GpuDevice::cuda(0).with_wide(arael::simple_lm::GpuWide::Df32)]);
    #[cfg(feature = "gpu-hip")]
    v.extend([GpuDevice::hip(0), GpuDevice::hip(0).with_wide(arael::simple_lm::GpuWide::Df32)]);
    #[cfg(feature = "gpu-cpu")]
    v.extend([GpuDevice::cpu(), GpuDevice::cpu().with_wide(arael::simple_lm::GpuWide::Df32)]);
    v
}

/// Every GPU runtime compiled in, for f32 models: [`devices`] and Metal (in
/// df32 alone).
fn f32_devices() -> Vec<GpuDevice> {
    #[allow(unused_mut)]
    let mut v = devices();
    #[cfg(gpu_metal)]
    v.push(GpuDevice::metal(0));
    assert!(!v.is_empty(), "no GPU runtime compiled in");
    v
}

/// A device's runtime and wide scalar, as the verbose log names them.
fn label(d: &GpuDevice) -> String {
    let runtime = match d.backend() {
        arael::simple_lm::GpuBackend::Cuda => "cuda",
        arael::simple_lm::GpuBackend::Hip => "hip",
        arael::simple_lm::GpuBackend::Cpu => "cpu",
        arael::simple_lm::GpuBackend::Metal => "metal",
        other => panic!("a backend this test does not name: {other:?}"),
    };
    match d.wide() {
        arael::simple_lm::GpuWide::F64 => runtime.to_string(),
        arael::simple_lm::GpuWide::Df32 => format!("{runtime} df32"),
        other => panic!("a wide scalar this test does not name: {other:?}"),
    }
}

/// Every backend but Metal computes in f64; Metal's wide values are df32.
#[test]
fn a_device_says_whether_it_has_f64() {
    use arael::simple_lm::GpuWide;
    for d in [GpuDevice::cuda(0), GpuDevice::hip(0), GpuDevice::cpu()] {
        assert!(d.has_f64() && d.backend().has_f64(), "{}", label(&d));
        assert_eq!(d.wide(), GpuWide::F64, "{}", label(&d));
    }
    let metal = GpuDevice::metal(0);
    assert!(!metal.has_f64() && !metal.backend().has_f64());
    assert_eq!(metal.wide(), GpuWide::Df32);
    assert!(devices().iter().all(|d| d.has_f64()));
}

/// Whether the solve assembled and kept its loop on the device.
fn looped(report: Option<GpuReport>) -> bool {
    report.is_some_and(|g| g.work == GpuWork::Loop)
}

/// Whether the solve's damped solves ran on the device.
fn solves_on_device(report: Option<GpuReport>) -> bool {
    report.is_some_and(|g| g.work != GpuWork::Unused)
}

/// The reduced supernodal route, on `gpu` when it is given.
fn options(gpu: Option<&GpuDevice>, assembly: bool) -> arael::simple_lm::SparseFaerOptions {
    arael::simple_lm::SparseFaerOptions::default()
        .with_policy(arael::simple_lm::SchurPolicy::Force)
        .with_envelope_schur(arael::simple_lm::EnvelopeMode::Never)
        .with_block_supernodal(arael::simple_lm::BlockSupernodalMode::Always)
        .with_gpu(gpu.cloned())
        .with_gpu_assembly(assembly)
}

/// A program that drives the solver itself through `LmSolver` (compute,
/// extract_diagonal, solve_damped), as a loop of its own does, gets on a
/// GPU the CPU's linearizations and steps. With the assembly on the device
/// H stays there and each damped solve runs there, from the caller's
/// diagonal and damping scale (the diagonal, the diagonal floored, a scale
/// of its own); with the assembly on the host the solves alone do. With an
/// f64 factor, the f32 factor refined, and conjugate gradients.
#[test]
fn a_solver_driven_by_hand_solves_on_the_device() {
    use arael::simple_lm::{CgParams, LmSolver, MixedPrecision, SparseFaer, SparseFaerOptions};
    // a linearization: its cost, gradient and diagonal, and the step of each damped solve
    type Linearization = (f64, Vec<f64>, Vec<f64>, Vec<Vec<f64>>);
    let drive = |opts: &SparseFaerOptions| -> (Vec<Linearization>, Option<GpuReport>) {
        let (cameras, points, observations) = consistent_scene::<f64>();
        let mut s = Scene { cameras, points, observations };
        let mut x = Vec::new();
        s.serialize(&mut x);
        let n = x.len();
        let mut solver = SparseFaer::<f64>::from_options(opts);
        let mut ctx = arael::threads::Context::new();
        let mut matrix = solver.new_matrix(n);
        let (mut grad, mut diagonal, mut delta) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        let mut trace: Vec<Linearization> = Vec::new();
        for _ in 0..2 {
            let cost = solver.compute(&mut s, &x, &mut grad, &mut matrix, &mut ctx).unwrap();
            solver.extract_diagonal(&matrix, &mut diagonal);
            let floored: Vec<f64> = diagonal.iter().map(|d| d.max(1e3)).collect();
            let own: Vec<f64> = diagonal.iter().enumerate().map(|(i, d)| 0.5 * d + 1.0 + (i % 5) as f64).collect();
            let mut steps = Vec::new();
            for (scale, lambda) in [(&diagonal, 1e-3), (&diagonal, 1e-1), (&floored, 1e-2), (&own, 1e-2)] {
                let solved = solver.solve_damped(n, &mut matrix, &diagonal, scale, lambda, &grad, &mut delta).unwrap();
                assert!(solved, "a damped system is positive definite");
                steps.push(delta.clone());
            }
            // the next linearization at a point of the test's own: the
            // same for every solver, whose steps agree to their tolerance
            for (i, xi) in x.iter_mut().enumerate() {
                *xi += 1e-3 * (i as f64).sin();
            }
            trace.push((cost, grad.clone(), diagonal.clone(), steps));
        }
        (trace, solver.gpu_report())
    };
    let err = |a: &[f64], b: &[f64]| {
        let scale = b.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        a.iter().zip(b).fold(0.0f64, |e, (x, y)| e.max((x - y).abs())) / scale
    };
    // The step's tolerance against the CPU's. The conjugate gradients are
    // asked for a residual they do not reach on this scene (54 kept
    // parameters: they stop at the iteration cap), so their steps move
    // with rounding, most in df32, with the assembly on the host as on the
    // device.
    type Variant = (&'static str, fn(SparseFaerOptions) -> SparseFaerOptions, f64);
    let variants: [Variant; 3] = [
        ("an f64 factor", |o| o, 1e-9),
        ("the f32 factor refined", |o| o.with_mixed_precision(Some(MixedPrecision::default())), 1e-7),
        ("conjugate gradients", |o| o.with_iterative_schur(CgParams { tol: 1e-22, ..Default::default() }), 1e-5),
    ];
    for (what, with, tol) in variants {
        let (cpu, none) = drive(&with(options(None, true)));
        assert!(none.is_none());
        for d in devices() {
            for assembly in [true, false] {
                let name = format!("{}, {what}, assembly on the {}", label(&d), if assembly { "device" } else { "host" });
                let (dev, report) = drive(&with(options(Some(&d), assembly)));
                let work = report.expect("the solver's GPU report").work;
                if assembly {
                    assert_eq!(work, GpuWork::Loop, "{name}");
                } else {
                    assert_eq!(work, GpuWork::Solves(arael::simple_lm::HostAssembly::Asked), "{name}");
                }
                for (k, ((c, g, dg, steps), (cc, cg, cdg, csteps))) in dev.iter().zip(&cpu).enumerate() {
                    assert!((c - cc).abs() <= 1e-11 * cc, "{name}, linearization {k}: cost {c} against {cc}");
                    assert!(err(g, cg) < 1e-9 && err(dg, cdg) < 1e-9, "{name}, linearization {k}: gradient {:.1e}, diagonal {:.1e}", err(g, cg), err(dg, cdg));
                    for (j, (step, cstep)) in steps.iter().zip(csteps).enumerate() {
                        let e = err(step, cstep);
                        assert!(e < tol, "{name}, linearization {k}, solve {j}: the step against the CPU's, {e:.1e}");
                    }
                }
            }
        }
    }
}

/// The LM solve through the device assembly (H, the gradient and the
/// trial costs on the GPU, the rotations re-centred there after every
/// accepted step) reaches the CPU route's optimum, as the GPU route with
/// the assembly on the host does, on each runtime.
#[test]
fn a_solve_through_the_device_assembly_reaches_the_cpu_optimum() {
    let run = |gpu: Option<&GpuDevice>, assembly: bool| {
        let (cameras, points, observations) = consistent_scene::<f64>();
        let mut s = Scene { cameras, points, observations };
        let mut x = Vec::new();
        s.serialize(&mut x);
        let mut solver = arael::simple_lm::SparseFaer::<f64>::from_options(&options(gpu, assembly));
        let cfg = arael::simple_lm::LmConfig::<f64> { max_iters: 50, ..Default::default() };
        let r = arael::simple_lm::lm_solve(&x, &mut solver, &mut s, &cfg).unwrap();
        let plan = solver.plan().expect("a plan");
        assert!(plan.reduced && solves_on_device(solver.gpu_report()) == gpu.is_some());
        assert_eq!(looped(solver.gpu_report()), gpu.is_some() && assembly);
        (r.start_cost, r.end_cost, r.iterations)
    };
    let (start, cpu, _) = run(None, false);
    assert!(cpu < 0.05 * start, "the scene converges to its noise: {start} to {cpu}");
    for d in devices() {
        let (_, uploaded, _) = run(Some(&d), false);
        let (_, device, iters) = run(Some(&d), true);
        assert!(iters > 2, "{}: accepted steps re-centre the rotations: {iters} iterations", label(&d));
        for c in [uploaded, device] {
            assert!((c - cpu).abs() <= 1e-9 * cpu, "{}: {c} against the CPU's {cpu}", label(&d));
        }
    }
}

/// What runs a solve of the consistent scene to its optimum: the scene
/// descends a long shallow valley (about 200 iterations), so no small-step
/// stop short of it, and the damping floored for the bundle adjustment's
/// gauge freedom.
fn to_the_optimum<T: Float>() -> arael::simple_lm::LmConfig<T> {
    arael::simple_lm::LmConfig::<T> {
        max_iters: 1000,
        rel_precision: T::from(1e-8).unwrap(),
        abs_precision: T::from(1e-9).unwrap(),
        lambda_floor: T::from(1e-6).unwrap(),
        ..Default::default()
    }
}

/// The optimum of the consistent scene, solved as an f64 model on the CPU.
fn consistent_optimum() -> f64 {
    let (cameras, points, observations) = consistent_scene::<f64>();
    let mut s = Scene { cameras, points, observations };
    let mut x = Vec::new();
    s.serialize(&mut x);
    let mut solver = arael::simple_lm::SparseFaer::<f64>::from_options(&options(None, false));
    arael::simple_lm::lm_solve(&x, &mut solver, &mut s, &to_the_optimum()).unwrap().end_cost
}

/// An f64 root's scalar is its wide scalar, so the body's `with_wide`
/// scopes are dropped: the residuals read the rotation the derivatives
/// read. The f32 twin keeps the scopes and reads the wide rotation in them.
#[test]
fn an_f64_root_s_kernels_drop_the_wide_scopes() {
    let (cameras, points, observations) = consistent_scene::<f64>();
    let wide = Scene { cameras, points, observations };
    let (cameras, points, observations) = consistent_scene::<f32>();
    let narrow = SceneF { cameras, points, observations };
    let source = LmProblemInternals::<f64>::device_root(&wide).unwrap().device_cpp();
    assert!(!source.contains("rotation_matrix_wide"), "the f64 root's kernels read the wide rotation");
    let source = LmProblemInternals::<f32>::device_root(&narrow).unwrap().device_cpp();
    assert!(source.contains("rotation_matrix_wide"), "the f32 root's kernels lost the wide rotation");
}

/// The same for an f32 root, run to the optimum: the device route, its sums
/// wide, lands on the f64 model's optimum to 1e-4; the CPU's f32 route, its
/// gradient and Hessian summed in f32, to 1e-3.
#[test]
fn an_f32_solve_through_the_device_assembly_reaches_the_optimum() {
    let run = |gpu: Option<&GpuDevice>| {
        let (cameras, points, observations) = consistent_scene::<f32>();
        let mut s = SceneF { cameras, points, observations };
        let mut x = Vec::new();
        s.serialize(&mut x);
        let mut solver = arael::simple_lm::SparseFaer::<f32>::from_options(&options(gpu, true));
        let r = arael::simple_lm::lm_solve(&x, &mut solver, &mut s, &to_the_optimum()).unwrap();
        assert_eq!(looped(solver.gpu_report()), gpu.is_some());
        r.end_cost as f64
    };
    let optimum = consistent_optimum();
    let off = |c: f64| (c - optimum).abs() / optimum;
    let cpu = run(None);
    assert!(off(cpu) <= 1e-3, "the CPU's f32 route: {cpu} against the optimum {optimum}");
    for d in f32_devices() {
        let device = run(Some(&d));
        assert!(off(device) <= 1e-4, "{}: {device} against the optimum {optimum}", label(&d));
    }
}

/// Conjugate gradients on the reduced system, on each runtime: with the
/// loop on the device and with the assembly on the host, an f64 solve
/// reaches the optimum as the CPU's conjugate gradients do, and the report
/// says what ran; an f32 solve, its system in f32, lands on the f64 model's
/// optimum to 1e-4. A timed solve reports the device's time for its
/// attempts.
#[test]
fn conjugate_gradients_on_the_device_reach_the_optimum() {
    use arael::simple_lm::{CgParams, GpuSolve, SparseFaer};
    let cg = CgParams { tol: 1e-10, ..Default::default() };
    let optimum = consistent_optimum();
    let off = |c: f64| (c - optimum).abs() / optimum;
    // to the optimum, or a few iterations (`short`)
    let run = |gpu: Option<&GpuDevice>, assembly: bool, short: bool| {
        let (cameras, points, observations) = consistent_scene::<f64>();
        let mut s = Scene { cameras, points, observations };
        let mut solver = SparseFaer::<f64>::from_options(&options(gpu, assembly).with_iterative_schur(cg));
        let cfg = arael::simple_lm::LmConfig::<f64> { gather_timing: true, max_iters: if short { 12 } else { 1000 }, ..to_the_optimum() };
        let r = s.solve_with(&mut solver, &cfg).unwrap();
        let plan = solver.plan().expect("a plan");
        assert!(plan.reduced && !plan.block_supernodal && plan.cg_iterations.is_some_and(|n| n > 0), "{plan:?}");
        r
    };
    let cpu = run(None, false, false);
    assert!(cpu.gpu.is_none() && off(cpu.end_cost) <= 1e-6, "the CPU's conjugate gradients: {} against the optimum {optimum}", cpu.end_cost);
    let cpu_short = run(None, false, true).end_cost;
    for d in devices() {
        for assembly in [false, true] {
            // the assembly on the host: the first iterations, near the
            // CPU's. Not closer: on this small system (54 kept parameters)
            // most solves stop at the iteration cap, so the steps are
            // inexact and move with the rounding.
            let r = run(Some(&d), assembly, !assembly);
            let g = r.gpu.as_ref().expect("a GPU was given");
            assert_eq!(g.solve, Some(GpuSolve::ConjugateGradients), "{}", label(&d));
            assert_eq!(g.work == GpuWork::Loop, assembly, "{}: {g:?}", label(&d));
            assert!(g.work != GpuWork::Unused && !g.f32_system, "{}: {g:?}", label(&d));
            if assembly {
                assert!(off(r.end_cost) <= 1e-6, "{}: {} against the optimum {optimum}", label(&d), r.end_cost);
            } else {
                assert!((r.end_cost - cpu_short).abs() <= 1e-3 * cpu_short, "{}: {} after 12 iterations against the CPU's {cpu_short}", label(&d), r.end_cost);
            }
            let t = r.timing.as_ref().unwrap().gpu.unwrap_or_else(|| panic!("{}: a timed device solve", label(&d)));
            assert_eq!(t.attempt_count, r.iterations, "{}: every attempt timed", label(&d));
            assert!(!t.attempts.is_zero() && t.assembly.is_zero() != assembly, "{}: {t:?}", label(&d));
            // the iterations' time, a part of the attempts', and their
            // rounds: a wait or more an attempt
            assert!(!t.cg.is_zero() && t.cg <= t.attempts && t.cg_rounds >= t.attempt_count, "{}: {t:?}", label(&d));
            let text = r.report();
            assert!(text.contains(", conjugate gradients, system in ") && text.contains("solved by conjugate gradients ("), "{}:\n{text}", label(&d));
            assert!(text.contains(" calls, of them conjugate gradients ") && text.contains(&format!(" ms in {} rounds\n", t.cg_rounds)), "{}:\n{text}", label(&d));
        }
    }
    for d in f32_devices() {
        let (cameras, points, observations) = consistent_scene::<f32>();
        let mut s = SceneF { cameras, points, observations };
        let mut solver = SparseFaer::<f32>::from_options(&options(Some(&d), true).with_iterative_schur(cg));
        let c = s.solve_with(&mut solver, &to_the_optimum()).unwrap().end_cost as f64;
        let g = solver.gpu_report().expect("a GPU was given");
        assert!(g.solve == Some(GpuSolve::ConjugateGradients) && g.work == GpuWork::Loop && g.f32_system, "{}: {g:?}", label(&d));
        assert!(off(c) <= 1e-4, "{}: {c} against the optimum {optimum}", label(&d));
    }
    // an f64 model under mixed precision: the reduced system formed and
    // solved in f32, the assembly, the costs and the step f64, so the
    // solve lands on the f64 optimum closer than an f32 model's does
    for d in devices() {
        let (cameras, points, observations) = consistent_scene::<f64>();
        let mut s = Scene { cameras, points, observations };
        let opts = options(Some(&d), true).with_iterative_schur(cg).with_mixed_precision(Some(Default::default()));
        let mut solver = SparseFaer::<f64>::from_options(&opts);
        let c = s.solve_with(&mut solver, &to_the_optimum()).unwrap().end_cost;
        let g = solver.gpu_report().expect("a GPU was given");
        assert!(g.solve == Some(GpuSolve::ConjugateGradients) && g.work == GpuWork::Loop && g.f32_system, "{}: {g:?}", label(&d));
        assert!(solver.plan().unwrap().refinements.is_none(), "{}: nothing is refined", label(&d));
        assert!(off(c) <= 1e-6, "{}: {c} against the optimum {optimum}", label(&d));
    }
}

/// `MixedPrecision` with no refinement steps: an f32 solve under it forms
/// the system it factorizes in the wide values and refines nothing.
fn wide_system() -> Option<arael::simple_lm::MixedPrecision> {
    Some(arael::simple_lm::MixedPrecision { max_refinements: 0, ..Default::default() })
}

/// An f32 solve forms its reduced system in f32, as the CPU's f32 route,
/// or under `MixedPrecision` in the wide values: either lands on the f64
/// model's optimum to 1e-4. An f64 solve with `MixedPrecision`, whose
/// refinement measures its residuals against S, forms it in the wide
/// values too.
#[test]
fn an_f32_solve_reaches_the_optimum_with_s_in_f32_or_in_the_wide_values() {
    let optimum = consistent_optimum();
    for d in f32_devices() {
        for wide in [false, true] {
            let (cameras, points, observations) = consistent_scene::<f32>();
            let mut s = SceneF { cameras, points, observations };
            let mut x = Vec::new();
            s.serialize(&mut x);
            let opts = options(Some(&d), true).with_mixed_precision(if wide { wide_system() } else { None });
            let mut solver = arael::simple_lm::SparseFaer::<f32>::from_options(&opts);
            let c = arael::simple_lm::lm_solve(&x, &mut solver, &mut s, &to_the_optimum()).unwrap().end_cost as f64;
            assert!((c - optimum).abs() <= 1e-4 * optimum, "{}, wide S {wide}: {c} against the optimum {optimum}", label(&d));
            assert_eq!(solver.gpu_report().unwrap().f32_system, !wide, "{}", label(&d));
            assert_eq!(solver.plan().unwrap().refinements, wide.then_some(0), "{}: no refinement step", label(&d));
        }
        let (cameras, points, observations) = consistent_scene::<f64>();
        let mut s = Scene { cameras, points, observations };
        let mut x = Vec::new();
        s.serialize(&mut x);
        let refined = options(Some(&d), true).with_mixed_precision(Some(arael::simple_lm::MixedPrecision::default()));
        let mut solver = arael::simple_lm::SparseFaer::<f64>::from_options(&refined);
        let c = arael::simple_lm::lm_solve(&x, &mut solver, &mut s, &to_the_optimum()).unwrap().end_cost;
        assert!((c - optimum).abs() <= 1e-9 * optimum, "{}, refined: {c} against the optimum {optimum}", label(&d));
        let report = solver.gpu_report().unwrap();
        let f32_factor = report.solve == Some(arael::simple_lm::GpuSolve::Factor { f32: true });
        assert!(f32_factor && !report.f32_system, "{}: a refined solve's S is wide", label(&d));
        // an f64 root assembles on the host of a device without f64 (Metal)
        let work = if d.has_f64() { GpuWork::Loop } else { GpuWork::Solves(arael::simple_lm::HostAssembly::NoF64) };
        assert_eq!(report.work, work, "{}", label(&d));
    }
}

#[test]
fn a_root_with_a_constraint_without_a_device_form_says_which() {
    let mut points = refs::Vec::new();
    for _ in 0..2 {
        points.push(PriorPoint { pos: Param::new(vect3::new(0.0, 0.0, 0.0)), hb: SelfBlock::new() });
    }
    let aparts = vec![Apart { a: points.ref_at(0), b: points.ref_at(1) }];
    let s = Priors { points, aparts };
    let why = LmProblemInternals::<f64>::device_unsupported(&s).expect("a `coo` constraint has no device form yet");
    assert!(why.contains("Apart") && why.contains("coo"), "{why}");
}

/// A camera turned by a `QuaternionParam`: the device composes its
/// reference quaternion with its rotation-vector step.
#[arael::model]
#[derive(Clone)]
pub struct QCamera<T: Float> {
    pub t: Param<vect3<T>>,
    pub q: QuaternionParam<T>,
    pub intr: Param<vect3<T>>,
    pub hb: SelfBlock<QCamera<T>, T>,
}

/// An observation by a [`QCamera`], its residuals in `with_wide` as the
/// Euler scene's: computed in f32, the projection's intermediates (a focal
/// length of 500 times the image coordinates) round each residual by more
/// than an f32 solve's last steps gain, and the solve stops where the
/// rounding happens to favour it, up to 2e-4 above the optimum.
#[arael::model]
#[arael(constraint(hb, {
    let pc = cam.q.rotation_matrix() * pt.pos + cam.t;
    let px = -pc.x / pc.z;
    let py = -pc.y / pc.z;
    let r2 = px * px + py * py;
    let d = 1.0 + r2 * (cam.intr.y + cam.intr.z * r2);
    [with_wide(cam.intr.x * d * px - qobs.xy.x), with_wide(cam.intr.x * d * py - qobs.xy.y)]
}))]
#[derive(Clone)]
pub struct QObs<T: Float> {
    #[arael(ref = root.cameras)]
    pub cam: Ref<QCamera<T>>,
    #[arael(ref = root.points)]
    pub pt: Ref<Point<T>>,
    pub xy: vect2<T>,
    pub hb: CrossBlock<QCamera<T>, Point<T>, T>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct QScene {
    pub cameras: refs::Vec<QCamera<f64>>,
    pub points: refs::Vec<Point<f64>>,
    pub observations: std::vec::Vec<QObs<f64>>,
}

#[arael::model]
#[arael(root, f32, cost_f64)]
#[derive(Clone)]
pub struct QSceneF {
    pub cameras: refs::Vec<QCamera<f32>>,
    pub points: refs::Vec<Point<f32>>,
    pub observations: std::vec::Vec<QObs<f32>>,
}

type QParts<T> = (refs::Vec<QCamera<T>>, refs::Vec<Point<T>>, std::vec::Vec<QObs<T>>);

/// [`consistent_scene`] with the cameras turned by quaternions.
fn quaternion_parts<T: Float>() -> QParts<T> {
    let (cams, points, obs) = consistent_scene::<T>();
    let mut cameras = refs::Vec::new();
    for c in cams.iter() {
        let ea = c.ea.value;
        let ea = vect3::new(T::from(ea.x).unwrap(), T::from(ea.y).unwrap(), T::from(ea.z).unwrap());
        cameras.push(QCamera { t: c.t.clone(), q: QuaternionParam::from_euler_angles(ea), intr: c.intr.clone(), hb: SelfBlock::new() });
    }
    let observations = obs
        .iter()
        .map(|o| QObs { cam: cameras.ref_at(o.cam.index() as usize), pt: points.ref_at(o.pt.index() as usize), xy: o.xy, hb: CrossBlock::new() })
        .collect();
    (cameras, points, observations)
}

fn quaternion_scene() -> QScene {
    let (cameras, points, observations) = quaternion_parts::<f64>();
    QScene { cameras, points, observations }
}

fn quaternion_scene_f32() -> QSceneF {
    let (cameras, points, observations) = quaternion_parts::<f32>();
    QSceneF { cameras, points, observations }
}

/// The model `s` a solve (`r`) left behind costs what the solve ended at:
/// the solve wrote its parameters (re-centred references included) back.
/// To 1e-5 of the end cost, plus 1e-7 of the start's for the f32 rounding
/// of residuals small against their terms.
fn left_behind_costs<P: LmProblem<f32> + RootProblem<f32>>(s: &mut P, r: &arael::simple_lm::LmResult<f32>, what: &str) {
    let mut x = Vec::new();
    s.serialize(&mut x);
    let left = s.calc_cost(&x) as f64;
    let (start, end) = (r.start_cost as f64, r.end_cost as f64);
    assert!((left - end).abs() <= 1e-5 * end + 1e-7 * start, "{what}: the model left behind costs {left}, the solve ended at {end}");
}

/// The parameter values of a [`QScene`], the rotations as quaternions.
fn quaternion_state(s: &QScene) -> Vec<f64> {
    let mut v = Vec::new();
    for c in s.cameras.iter() {
        let q = c.q.value;
        v.extend([c.t.value.x, c.t.value.y, c.t.value.z, q.t, q.v.x, q.v.y, q.v.z, c.intr.value.x, c.intr.value.y, c.intr.value.z]);
    }
    for p in s.points.iter() {
        v.extend([p.pos.value.x, p.pos.value.y, p.pos.value.z]);
    }
    v
}

/// Cameras turned by quaternions assemble on the device as on the CPU, and
/// the solve re-centres them there and leaves the model where the CPU's
/// does.
#[test]
fn a_quaternion_scene_assembles_and_solves_on_the_device_as_on_the_cpu() {
    use arael::__gpu::Wide;
    use arael::simple_lm::{LmConfig, SparseFaer};
    let mut s = quaternion_scene();
    assert_eq!(LmProblemInternals::<f64>::device_unsupported(&s), None);
    let mut x = Vec::new();
    s.serialize(&mut x);
    let x1 = perturbed(&x);
    if checks_f64("the quaternion scene") {
        for (wide, tol) in [(Wide::F64, 1e-11), (Wide::Df32, 1e-10)] {
            let chk = arael::__gpu::device_check(&mut s, &x, &x1, &device(), wide);
            assert!((chk.device_cost - chk.host_cost).abs() <= tol * chk.host_cost, "{wide:?}: {chk:?}");
            assert!(chk.grad_err < tol && chk.hess_err < tol, "{wide:?}: {chk:?}");
        }
    }
    let cfg = LmConfig::<f64> { max_iters: 50, ..Default::default() };
    let run = |gpu: Option<&GpuDevice>| {
        let mut s = quaternion_scene();
        let mut solver = SparseFaer::<f64>::from_options(&options(gpu, true));
        let r = s.solve_with(&mut solver, &cfg).unwrap();
        assert_eq!(looped(solver.gpu_report()), gpu.is_some());
        (r.end_cost, r.iterations, quaternion_state(&s))
    };
    let (cpu, iters, cpu_state) = run(None);
    assert!(iters > 2, "accepted steps re-centre the rotations: {iters} iterations");
    for d in devices() {
        let (device, _, state) = run(Some(&d));
        assert!((device - cpu).abs() <= 1e-9 * cpu, "{}: {device} against the CPU's {cpu}", label(&d));
        assert_close(&state, &cpu_state, 1e-7, &format!("{}: the solved model", label(&d)));
    }
}

/// The f32 twin: the quaternion cameras assemble on the device as on the
/// CPU, solve on every device to the f64 scene's optimum, and the solve
/// writes the re-centred rotations back into the model.
#[test]
fn an_f32_quaternion_scene_assembles_and_solves_on_the_device_as_on_the_cpu() {
    use arael::simple_lm::SparseFaer;
    let what = "the f32 quaternion scene";
    f32_twin_assembles_and_solves(quaternion_scene, quaternion_scene_f32, |gpu| options(gpu, true), what);
    for d in f32_devices() {
        let mut s = quaternion_scene_f32();
        let start: Vec<f32> = s.cameras.iter().flat_map(|c| [c.q.value.t, c.q.value.v.x, c.q.value.v.y, c.q.value.v.z]).collect();
        let r = s.solve_with(&mut SparseFaer::<f32>::from_options(&options(Some(&d), true)), &to_the_optimum()).unwrap();
        let moved = s.cameras.iter().flat_map(|c| [c.q.value.t, c.q.value.v.x, c.q.value.v.y, c.q.value.v.z]).zip(&start).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(moved > 1e-4, "{what} {}: the rotations moved by {moved}", label(&d));
        left_behind_costs(&mut s, &r, &format!("{what} {}", label(&d)));
    }
}

#[test]
fn final_cost_checks_follow_the_rotation_representation() {
    assert!(quaternion_scene_f32().recentres_on_accept());
    assert!(euler_scene().recentres_on_accept());
    assert!(!drift_root_f32().recentres_on_accept());
    assert!(!slam_path_f32(8, 4, 17).recentres_on_accept());
}

/// An accepted last step can leave the loop before another assembly.
/// The returned rotation must be the one used to restart either solver.
#[test]
fn an_f32_quaternion_last_step_survives_warm_and_cold_restarts() {
    use arael::simple_lm::{LmConfig, LmSession, SparseFaer};
    let cfg = LmConfig::<f32> { max_accepted_iters: Some(1), ..Default::default() };
    for device in f32_devices() {
        let opts = options(Some(&device), true);
        let mut session = LmSession::new(SparseFaer::<f32>::from_options(&opts));
        let mut scene = quaternion_scene_f32();
        let first = session.solve(&mut scene, &cfg).unwrap();
        assert!(looped(first.gpu.clone()));
        assert_eq!(first.accepted_iterations, 1);
        let mut copy = scene.clone();
        let warm = session.solve(&mut scene, &cfg).unwrap();
        let cold = copy.solve_with(&mut SparseFaer::from_options(&opts), &cfg).unwrap();
        // The same device scores the same rounded quaternions with the
        // same reduction. The uncommitted trial can be just one ulp off.
        for result in [warm, cold] {
            assert!(looped(result.gpu));
            assert_eq!(first.end_cost, result.start_cost, "{}", label(&device));
        }
    }
}

/// A camera turned by an `EulerAngleParam`: the device keeps its reference
/// rotation in the root's scalar, as the parameter does.
#[arael::model]
#[derive(Clone)]
pub struct ECamera<T: Float> {
    pub t: Param<vect3<T>>,
    pub ea: arael::model::EulerAngleParam<T>,
    pub intr: Param<vect3<T>>,
    pub hb: SelfBlock<ECamera<T>, T>,
}

/// An observation by an [`ECamera`], as [`QObs`].
#[arael::model]
#[arael(constraint(hb, {
    let pc = cam.ea.rotation_matrix() * pt.pos + cam.t;
    let px = -pc.x / pc.z;
    let py = -pc.y / pc.z;
    let r2 = px * px + py * py;
    let d = 1.0 + r2 * (cam.intr.y + cam.intr.z * r2);
    [with_wide(cam.intr.x * d * px - eobs.xy.x), with_wide(cam.intr.x * d * py - eobs.xy.y)]
}))]
#[derive(Clone)]
pub struct EObs<T: Float> {
    #[arael(ref = root.cameras)]
    pub cam: Ref<ECamera<T>>,
    #[arael(ref = root.points)]
    pub pt: Ref<Point<T>>,
    pub xy: vect2<T>,
    pub hb: CrossBlock<ECamera<T>, Point<T>, T>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct EScene {
    pub cameras: refs::Vec<ECamera<f64>>,
    pub points: refs::Vec<Point<f64>>,
    pub observations: std::vec::Vec<EObs<f64>>,
}

#[arael::model]
#[arael(root, f32, cost_f64)]
#[derive(Clone)]
pub struct ESceneF {
    pub cameras: refs::Vec<ECamera<f32>>,
    pub points: refs::Vec<Point<f32>>,
    pub observations: std::vec::Vec<EObs<f32>>,
}

type EParts<T> = (refs::Vec<ECamera<T>>, refs::Vec<Point<T>>, std::vec::Vec<EObs<T>>);

/// [`consistent_scene`] with the cameras turned by `EulerAngleParam`s.
fn euler_parts<T: Float>() -> EParts<T> {
    let (cams, points, obs) = consistent_scene::<T>();
    let mut cameras = refs::Vec::new();
    for c in cams.iter() {
        let ea = c.ea.value;
        let ea = vect3::new(T::from(ea.x).unwrap(), T::from(ea.y).unwrap(), T::from(ea.z).unwrap());
        cameras.push(ECamera { t: c.t.clone(), ea: arael::model::EulerAngleParam::new(ea), intr: c.intr.clone(), hb: SelfBlock::new() });
    }
    let observations = obs
        .iter()
        .map(|o| EObs { cam: cameras.ref_at(o.cam.index() as usize), pt: points.ref_at(o.pt.index() as usize), xy: o.xy, hb: CrossBlock::new() })
        .collect();
    (cameras, points, observations)
}

fn euler_scene() -> EScene {
    let (cameras, points, observations) = euler_parts::<f64>();
    EScene { cameras, points, observations }
}

fn euler_scene_f32() -> ESceneF {
    let (cameras, points, observations) = euler_parts::<f32>();
    ESceneF { cameras, points, observations }
}

/// An accepted last step can leave the loop before another assembly. The
/// rotation a solve returns is the one the next solve starts from, on the
/// same solver and on a new one: the angles written back keep the
/// reference they were read from.
#[test]
fn an_f32_euler_last_step_survives_warm_and_cold_restarts() {
    use arael::simple_lm::{LmConfig, LmSession, SparseFaer};
    let cfg = LmConfig::<f32> { max_accepted_iters: Some(1), ..Default::default() };
    for device in f32_devices() {
        let opts = options(Some(&device), true);
        let mut session = LmSession::new(SparseFaer::<f32>::from_options(&opts));
        let mut scene = euler_scene_f32();
        let first = session.solve(&mut scene, &cfg).unwrap();
        assert!(looped(first.gpu.clone()));
        assert_eq!(first.accepted_iterations, 1);
        let mut copy = scene.clone();
        let warm = session.solve(&mut scene, &cfg).unwrap();
        let cold = copy.solve_with(&mut SparseFaer::from_options(&opts), &cfg).unwrap();
        for result in [warm, cold] {
            assert!(looped(result.gpu));
            assert_eq!(first.end_cost, result.start_cost, "{}", label(&device));
        }
    }
}

/// The parameter values of an [`EScene`], the rotations as their angles.
fn euler_state(s: &EScene) -> Vec<f64> {
    let mut v = Vec::new();
    for c in s.cameras.iter() {
        let a = c.ea.value;
        v.extend([c.t.value.x, c.t.value.y, c.t.value.z, a.x, a.y, a.z, c.intr.value.x, c.intr.value.y, c.intr.value.z]);
    }
    for p in s.points.iter() {
        v.extend([p.pos.value.x, p.pos.value.y, p.pos.value.z]);
    }
    v
}

/// Cameras turned by `EulerAngleParam`s assemble on the device as on the
/// CPU, and the solve re-centres them there and leaves the model where the
/// CPU's does.
#[test]
fn an_euler_scene_assembles_and_solves_on_the_device_as_on_the_cpu() {
    use arael::__gpu::Wide;
    use arael::simple_lm::{LmConfig, SparseFaer};
    let mut s = euler_scene();
    assert_eq!(LmProblemInternals::<f64>::device_unsupported(&s), None);
    let mut x = Vec::new();
    s.serialize(&mut x);
    let x1 = perturbed(&x);
    if checks_f64("the Euler scene") {
        for (wide, tol) in [(Wide::F64, 1e-11), (Wide::Df32, 1e-10)] {
            let chk = arael::__gpu::device_check(&mut s, &x, &x1, &device(), wide);
            assert!((chk.device_cost - chk.host_cost).abs() <= tol * chk.host_cost, "{wide:?}: {chk:?}");
            assert!(chk.grad_err < tol && chk.hess_err < tol, "{wide:?}: {chk:?}");
        }
    }
    let cfg = LmConfig::<f64> { max_iters: 50, ..Default::default() };
    let run = |gpu: Option<&GpuDevice>| {
        let mut s = euler_scene();
        let mut solver = SparseFaer::<f64>::from_options(&options(gpu, true));
        let r = s.solve_with(&mut solver, &cfg).unwrap();
        assert_eq!(looped(solver.gpu_report()), gpu.is_some());
        (r.end_cost, r.iterations, euler_state(&s))
    };
    let (cpu, iters, cpu_state) = run(None);
    assert!(iters > 2, "accepted steps re-centre the rotations: {iters} iterations");
    for d in devices() {
        let (device, _, state) = run(Some(&d));
        assert!((device - cpu).abs() <= 1e-9 * cpu, "{}: {device} against the CPU's {cpu}", label(&d));
        assert_close(&state, &cpu_state, 1e-7, &format!("{}: the solved model", label(&d)));
    }
}

/// The f32 twin: the reference rotations are f32 on the device as in the
/// parameter; the cameras assemble on the device as on the CPU and solve on
/// every device to the f64 scene's optimum. Each route keeps its references
/// orthonormal to f32's rounding (an accepted step's composition is
/// re-orthonormalized, on the CPU and on the device), so the model the
/// solve writes back costs what the solve ended at, after `serialize` seeds
/// the references from their angles again.
#[test]
fn an_f32_euler_scene_assembles_and_solves_on_the_device_as_on_the_cpu() {
    use arael::__gpu::{DeviceReference, ReferenceKind, Values, Wide};
    use arael::simple_lm::SparseFaer;
    let reference = DeviceReference { entity: 0, step: 0, kind: ReferenceKind::Euler, wide: false };
    assert!(reference.scalar(Values::f32(Wide::F64)).is_f32(), "the reference in f32");
    let what = "the f32 Euler scene";
    f32_twin_assembles_and_solves(euler_scene, euler_scene_f32, |gpu| options(gpu, true), what);
    let routes: Vec<Option<GpuDevice>> = std::iter::once(None).chain(f32_devices().into_iter().map(Some)).collect();
    for gpu in &routes {
        let name = gpu.as_ref().map_or("the CPU".to_string(), label);
        let mut s = euler_scene_f32();
        let start: Vec<f64> = s.cameras.iter().flat_map(|c| [c.ea.value.x, c.ea.value.y, c.ea.value.z]).map(|a| a as f64).collect();
        let r = s.solve_with(&mut SparseFaer::<f32>::from_options(&options(gpu.as_ref(), true)), &to_the_optimum()).unwrap();
        assert!(r.accepted_iterations > 100, "{what} {name}: {} accepted steps compose into the references", r.accepted_iterations);
        let moved = s.cameras.iter().flat_map(|c| [c.ea.value.x, c.ea.value.y, c.ea.value.z]).zip(&start).fold(0.0f64, |m, (a, b)| m.max((a as f64 - b).abs()));
        assert!(moved > 1e-4, "{what} {name}: the rotations moved by {moved}");
        // the largest entry of |R R^T - I| over the references written back
        let mut off = 0.0f64;
        for c in s.cameras.iter() {
            let m = c.ea.ref_rotation;
            for i in 0..3 {
                for j in 0..3 {
                    let p: f64 = (0..3).map(|k| m[i][k] as f64 * m[j][k] as f64).sum();
                    off = off.max((p - if i == j { 1.0 } else { 0.0 }).abs());
                }
            }
        }
        assert!(off < 4.0 * f32::EPSILON as f64, "{what} {name}: the references {off} from orthonormal");
        left_behind_costs(&mut s, &r, &format!("{what} {name}"));
    }
}

/// `parts` as a [`SceneW`]: the rotations' state moved into df32.
fn wide_scene((cams, points, obs): Parts<f32>) -> SceneW {
    let mut cameras = refs::Vec::new();
    for c in cams.iter() {
        let v = c.ea.value;
        let d = df32::from_f64;
        cameras.push(CameraW {
            t: c.t.clone(),
            ea: MixedEulerAngleParam::new(vect3::new(d(v.x), d(v.y), d(v.z))),
            intr: c.intr.clone(),
            zdrop: c.zdrop,
            hb: SelfBlock::new(),
        });
    }
    let observations = obs
        .iter()
        .map(|o| ObsW { cam: cameras.ref_at(o.cam.index() as usize), pt: points.ref_at(o.pt.index() as usize), xy: o.xy, hb: CrossBlock::new() })
        .collect();
    SceneW { cameras, points, observations }
}

/// An f32 root whose rotations keep their state in df32 (`wide = df32`),
/// run to the optimum, lands on the f64 model's optimum to 1e-4 on the
/// device as on the CPU, and the solve writes the model back: its rotations
/// moved, and the model left behind costs what the solve ended at (the pack
/// walk reads the df32 steps and reference rotations, and the device's
/// re-centred rotations come back into them). The routes' rotations
/// themselves differ along the scene's gauge freedom and are not compared.
#[test]
fn a_df32_wide_root_solves_on_the_device_as_on_the_cpu() {
    let optimum = consistent_optimum();
    let run = |gpu: Option<&GpuDevice>| {
        let name = gpu.map_or("the CPU".to_string(), label);
        let mut s = wide_scene(consistent_scene::<f32>());
        assert_eq!(LmProblemInternals::<f32>::device_unsupported(&s), None);
        let angles = |s: &SceneW| -> Vec<f64> { s.cameras.iter().flat_map(|c| [c.ea.value.x, c.ea.value.y, c.ea.value.z]).map(|a| a.to_f64()).collect() };
        let start = angles(&s);
        let mut solver = arael::simple_lm::SparseFaer::<f32>::from_options(&options(gpu, true));
        let r = s.solve_with(&mut solver, &to_the_optimum()).unwrap();
        assert_eq!(looped(solver.gpu_report()), gpu.is_some());
        let moved = angles(&s).iter().zip(&start).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        assert!(moved > 1e-3, "{name}: the solved rotations back in the model: moved by {moved}");
        let mut x = Vec::new();
        s.serialize(&mut x);
        let left = arael::simple_lm::LmProblem::<f32>::calc_cost(&mut s, &x) as f64;
        let end = r.end_cost as f64;
        assert!((left - end).abs() <= 1e-5 * end, "{name}: the model left behind costs {left}, the solve ended at {end}");
        assert!((end - optimum).abs() <= 1e-4 * optimum, "{name}: {end} against the optimum {optimum}");
    };
    run(None);
    for d in f32_devices() {
        run(Some(&d));
    }
}

/// The parameters' values as the model holds them after a solve.
fn state(s: &Scene) -> Vec<f64> {
    let mut v = Vec::new();
    for c in s.cameras.iter() {
        for p in [c.t.value, c.ea.value, c.intr.value] {
            v.extend([p.x, p.y, p.z]);
        }
    }
    for p in s.points.iter() {
        v.extend([p.pos.value.x, p.pos.value.y, p.pos.value.z]);
    }
    v
}

/// `a` within `tol` of `b`, entry by entry, relative to the entry's size
/// past 1: the scene's focal lengths are near 500, its angles near 0.1.
fn assert_close(a: &[f64], b: &[f64], tol: f64, what: &str) {
    assert_eq!(a.len(), b.len());
    let rel = |x: f64, y: f64| (x - y).abs() / y.abs().max(1.0);
    let (err, at) = a.iter().zip(b).enumerate().fold((0.0f64, 0), |m, (k, (&x, &y))| if rel(x, y) > m.0 { (rel(x, y), k) } else { m });
    assert!(err <= tol, "{what}: the largest difference is {err}, at {at} ({} against {})", a[at], b[at]);
}

/// The device solve leaves the model where the CPU's does (the reference
/// rotations come back from the device), and a session's next solve on
/// changed data reads the model again.
#[test]
fn a_device_solve_writes_the_model_back_and_a_warm_one_reads_it_again() {
    use arael::simple_lm::{LmConfig, LmSession, SparseFaer};
    let cfg = LmConfig::<f64> { max_iters: 50, ..Default::default() };
    let cpu = |s: &Scene| {
        let mut s = s.clone();
        let r = s.solve_with(&mut SparseFaer::<f64>::from_options(&options(None, false)), &cfg).unwrap();
        (r.end_cost, state(&s))
    };
    for d in devices() {
        let name = label(&d);
        let (cameras, points, observations) = consistent_scene::<f64>();
        let mut s = Scene { cameras, points, observations };
        let (cpu_cost, cpu_state) = cpu(&s);
        let mut session = LmSession::new(SparseFaer::<f64>::from_options(&options(Some(&d), true)));
        let r = session.solve(&mut s, &cfg).unwrap();
        assert!(looped(session.solver().gpu_report()));
        assert!((r.end_cost - cpu_cost).abs() <= 1e-9 * cpu_cost, "{name}: {} against the CPU's {cpu_cost}", r.end_cost);
        assert_close(&state(&s), &cpu_state, 1e-7, &format!("{name}: the solved model"));
        // other data: an observation, a camera's rotation, a point
        s.observations[5].xy.x += 3.0;
        s.cameras[1].ea.value.z += 0.02;
        s.points[7].pos.value.y -= 0.05;
        let (cpu_cost, cpu_state) = cpu(&s);
        let r = session.solve(&mut s, &cfg).unwrap();
        assert!((r.end_cost - cpu_cost).abs() <= 1e-9 * cpu_cost, "{name}: {} against the CPU's {cpu_cost}", r.end_cost);
        assert_close(&state(&s), &cpu_state, 1e-7, &format!("{name}: the warm solve's model"));
    }
}

/// The data the warm solves below change: an observation, a camera's
/// rotation, a point.
fn change_scene<T: Float>(cameras: &mut refs::Vec<Camera<T>>, points: &mut refs::Vec<Point<T>>, observations: &mut [Obs<T>]) {
    observations[5].xy.x = observations[5].xy.x + T::from(3.0).unwrap();
    cameras[1usize].ea.value.z += 0.02;
    points[7usize].pos.value.y = points[7usize].pos.value.y - T::from(0.05).unwrap();
}

/// The f32 twin: a device solve writes the model back, and after its data
/// changed a warm solve through the same session reads it again; each
/// lands on the optimum of the f64 scene as it then is.
#[test]
fn an_f32_device_solve_writes_the_model_back_and_a_warm_one_reads_it_again() {
    use arael::simple_lm::{LmSession, SparseFaer};
    let (optimum, changed) = {
        let (cameras, points, observations) = consistent_scene::<f64>();
        let mut s = Scene { cameras, points, observations };
        let first = s.solve_with(&mut SparseFaer::<f64>::from_options(&options(None, false)), &to_the_optimum()).unwrap().end_cost;
        change_scene(&mut s.cameras, &mut s.points, &mut s.observations);
        (first, s.solve_with(&mut SparseFaer::<f64>::from_options(&options(None, false)), &to_the_optimum()).unwrap().end_cost)
    };
    for d in f32_devices() {
        let name = label(&d);
        let (cameras, points, observations) = consistent_scene::<f32>();
        let mut s = SceneF { cameras, points, observations };
        let mut session = LmSession::new(SparseFaer::<f32>::from_options(&options(Some(&d), true)));
        let r = session.solve(&mut s, &to_the_optimum()).unwrap();
        assert!(looped(session.solver().gpu_report()));
        assert!((r.end_cost as f64 - optimum).abs() <= 1e-4 * optimum, "{name}: {} against the optimum {optimum}", r.end_cost);
        left_behind_costs(&mut s, &r, &format!("{name}: the solved model"));
        change_scene(&mut s.cameras, &mut s.points, &mut s.observations);
        let r = session.solve(&mut s, &to_the_optimum()).unwrap();
        assert!((r.end_cost as f64 - changed).abs() <= 1e-4 * changed, "{name}: the warm solve's {} against the optimum {changed}", r.end_cost);
        left_behind_costs(&mut s, &r, &format!("{name}: the warm solve's model"));
    }
}

/// The attempts of a solve as (cost stepped from, cost at the trial point,
/// accepted), the attempts without a trial point left out.
fn attempt_costs(timing: &Option<arael::simple_lm::LmTiming>) -> Vec<(f64, f64, bool)> {
    let steps = &timing.as_ref().expect("gather_timing").steps;
    steps.iter().filter(|s| !s.factorization_failed).map(|s| (s.cost, s.new_cost, s.accepted)).collect()
}

/// A device solve compares its steps with the cost of the parameters it
/// stands on, which each linearization computes there: in f64 the cost the
/// accepted trial point evaluated to, to rounding, and the same over the
/// retries of one linearization.
#[test]
fn a_device_solve_steps_from_the_cost_of_its_parameters() {
    use arael::simple_lm::SparseFaer;
    for d in devices() {
        let name = label(&d);
        let (cameras, points, observations) = consistent_scene::<f64>();
        let mut s = Scene { cameras, points, observations };
        let cfg = arael::simple_lm::LmConfig::<f64> { gather_timing: true, ..to_the_optimum() };
        let mut solver = SparseFaer::<f64>::from_options(&options(Some(&d), true));
        let r = s.solve_with(&mut solver, &cfg).unwrap();
        assert!(looped(solver.gpu_report()), "{name}");
        let costs = attempt_costs(&r.timing);
        let mut after_accepted = 0;
        for w in costs.windows(2) {
            let ((cost, new_cost, accepted), (next, _, _)) = (w[0], w[1]);
            if accepted {
                assert!((next - new_cost).abs() <= 1e-10 * new_cost, "{name}: stepping from {next} after a trial at {new_cost}");
                after_accepted += 1;
            } else {
                assert_eq!(next, cost, "{name}: a retry at the same parameters");
            }
        }
        assert!(after_accepted >= 3, "{name}: {after_accepted} linearizations on the device");
    }
}

/// The f32 twin: the cost of the device's parameters is the accepted
/// trial's to 1e-4 (the trial point is re-centered, its references
/// rounded to f32, before the device linearizes it), and the same over
/// the retries of one linearization.
#[test]
fn an_f32_device_solve_steps_from_the_cost_of_its_parameters() {
    use arael::simple_lm::SparseFaer;
    for d in f32_devices() {
        let name = label(&d);
        let (cameras, points, observations) = consistent_scene::<f32>();
        let mut s = SceneF { cameras, points, observations };
        let cfg = arael::simple_lm::LmConfig::<f32> { gather_timing: true, ..to_the_optimum() };
        let mut solver = SparseFaer::<f32>::from_options(&options(Some(&d), true));
        let r = s.solve_with(&mut solver, &cfg).unwrap();
        assert!(looped(solver.gpu_report()), "{name}");
        let costs = attempt_costs(&r.timing);
        let mut after_accepted = 0;
        for w in costs.windows(2) {
            let ((cost, new_cost, accepted), (next, _, _)) = (w[0], w[1]);
            if accepted {
                assert!((next - new_cost).abs() <= 1e-4 * new_cost, "{name}: stepping from {next} after a trial at {new_cost}");
                after_accepted += 1;
            } else {
                assert_eq!(next, cost, "{name}: a retry at the same parameters");
            }
        }
        assert!(after_accepted >= 3, "{name}: {after_accepted} linearizations on the device");
    }
}

#[test]
fn a_nonfinite_driver_lambda_keeps_the_accepted_device_step() {
    use arael::simple_lm::{LambdaDriver, LambdaState, LambdaStep, LmConfig, LmStatus, SolveFailureKind, SparseFaer};

    #[derive(Clone)]
    struct NanAfterAccept;
    impl LambdaDriver<f32> for NanAfterAccept {
        fn start(&mut self, cfg: &LmConfig<f32>, _: &LambdaState<f32>) -> f32 { cfg.initial_lambda }
        fn accepted(&mut self, _: &LambdaStep<f32>) -> Option<f32> { Some(f32::NAN) }
        fn rejected(&mut self, step: &LambdaStep<f32>) -> Option<f32> { Some(step.lambda * 10.0) }
        fn factorization_failed(&mut self, lambda: f32, _: &LambdaState<f32>) -> Option<f32> { Some(lambda * 10.0) }
    }

    for device in f32_devices() {
        let (cameras, points, observations) = consistent_scene::<f32>();
        let mut scene = SceneF { cameras, points, observations };
        let mut solver = SparseFaer::<f32>::from_options(&options(Some(&device), true));
        let cfg = LmConfig::default().with_driver(NanAfterAccept).with_gather_timing(true);
        let failure = scene.solve_with(&mut solver, &cfg).unwrap_err();
        assert!(matches!(failure.kind, SolveFailureKind::NonFiniteLambda { source: "LambdaDriver::accepted", .. }));
        let partial = failure.partial.unwrap();
        assert!(looped(solver.gpu_report()));
        assert_eq!(partial.status, LmStatus::Aborted);
        assert_eq!(partial.accepted_iterations, 1);
        let last = partial.timing.as_ref().unwrap().steps.last().unwrap();
        assert!(last.accepted);
        assert_eq!(partial.end_cost as f64, last.new_cost);
        left_behind_costs(&mut scene, &partial, &label(&device));
    }
}

type Seen = std::sync::Arc<std::sync::Mutex<Vec<(bool, Vec<f64>)>>>;

/// A lambda driver that records what it is handed: the vectors' lengths
/// and the predicted reduction, set and as the step reports it.
#[derive(Clone)]
struct Probe<T: Float> {
    inner: arael::simple_lm::DefaultLambdaDriver<T>,
    seen: std::sync::Arc<std::sync::Mutex<Vec<(usize, usize, usize, Option<f64>, f64)>>>,
}

impl<T: Float> Probe<T> {
    fn record(&self, step: &arael::simple_lm::LambdaStep<T>) {
        let predicted = step.predicted.map(|p| p.to_f64().unwrap());
        self.seen.lock().unwrap().push((step.grad.len(), step.diagonal.len(), step.delta.len(), predicted, step.predicted_reduction().to_f64().unwrap()));
    }
}

impl<T: Float> arael::simple_lm::LambdaDriver<T> for Probe<T> {
    fn start(&mut self, config: &arael::simple_lm::LmConfig<T>, state: &arael::simple_lm::LambdaState<T>) -> T {
        self.seen.lock().unwrap().push((state.grad.len(), state.diagonal.len(), 0, None, 0.0));
        self.inner.start(config, state)
    }
    fn accepted(&mut self, step: &arael::simple_lm::LambdaStep<T>) -> Option<T> {
        self.record(step);
        self.inner.accepted(step)
    }
    fn rejected(&mut self, step: &arael::simple_lm::LambdaStep<T>) -> Option<T> {
        self.record(step);
        self.inner.rejected(step)
    }
    fn factorization_failed(&mut self, lambda: T, state: &arael::simple_lm::LambdaState<T>) -> Option<T> {
        self.inner.factorization_failed(lambda, state)
    }
}

/// On the device the observer gets the parameters and the driver the
/// vectors only when the config asks; the predicted reduction always.
#[test]
fn the_device_solve_hands_out_vectors_when_asked() {
    use arael::simple_lm::{LmConfig, LmIter, SparseFaer};
    let run = |gpu: Option<&GpuDevice>, asked: bool| {
        let (cameras, points, observations) = consistent_scene::<f64>();
        let mut s = Scene { cameras, points, observations };
        let mut x = Vec::new();
        s.serialize(&mut x);
        let seen: Seen = Default::default();
        let log = seen.clone();
        let probe = Probe { inner: Default::default(), seen: Default::default() };
        let driven = probe.seen.clone();
        let cfg = LmConfig::<f64> { max_iters: 20, ..Default::default() }
            .with_driver(probe)
            .with_observer(move |it: &LmIter<f64>| {
                log.lock().unwrap().push((it.accepted, it.params.to_vec()));
                std::ops::ControlFlow::Continue(())
            })
            .with_device_observer_params(asked)
            .with_device_driver_vectors(asked);
        let mut solver = SparseFaer::<f64>::from_options(&options(gpu, true));
        let r = arael::simple_lm::lm_solve(&x, &mut solver, &mut s, &cfg).unwrap();
        let seen = seen.lock().unwrap().clone();
        let driven = driven.lock().unwrap().clone();
        (x.len(), r, seen, driven)
    };
    let (n, cpu, seen, driven) = run(None, false);
    assert!(seen.iter().all(|(_, p)| p.len() == n));
    assert!(driven.iter().skip(1).all(|d| d.0 == n && d.1 == n && d.2 == n && d.3.is_none()));
    for d in devices() {
        let name = label(&d);
        for asked in [false, true] {
            let (_, r, seen, driven) = run(Some(&d), asked);
            assert!(r.accepted_iterations > 2);
            assert!((r.end_cost - cpu.end_cost).abs() <= 1e-9 * cpu.end_cost, "{name}");
            let want = if asked { n } else { 0 };
            assert!(seen.iter().all(|(_, p)| p.len() == want), "{name}: asked {asked}");
            assert!(driven.iter().all(|d| d.0 == want && d.1 == want), "{name}");
            for &(_, _, delta, predicted, reduction) in driven.iter().skip(1) {
                assert_eq!(delta, want);
                assert_eq!(predicted, Some(reduction));
                assert!(reduction > 0.0);
            }
            if asked {
                // the last accepted step's parameters are the result
                let last = seen.iter().rev().find(|(a, _)| *a).unwrap();
                assert_close(&last.1, &r.x, 0.0, &format!("{name}: the observer's last parameters"));
            }
        }
    }
}

/// The f32 twin: on every device the observer gets the parameters and the
/// driver the vectors only when the config asks; the predicted reduction
/// always.
#[test]
fn an_f32_device_solve_hands_out_vectors_when_asked() {
    use arael::simple_lm::{LmConfig, LmIter, SparseFaer};
    let run = |gpu: Option<&GpuDevice>, asked: bool| {
        let (cameras, points, observations) = consistent_scene::<f32>();
        let mut s = SceneF { cameras, points, observations };
        let mut x = Vec::new();
        s.serialize(&mut x);
        let seen: Seen = Default::default();
        let log = seen.clone();
        let probe = Probe::<f32> { inner: Default::default(), seen: Default::default() };
        let driven = probe.seen.clone();
        let cfg = LmConfig::<f32> { max_iters: 20, ..Default::default() }
            .with_driver(probe)
            .with_observer(move |it: &LmIter<f32>| {
                log.lock().unwrap().push((it.accepted, it.params.iter().map(|&p| p as f64).collect()));
                std::ops::ControlFlow::Continue(())
            })
            .with_device_observer_params(asked)
            .with_device_driver_vectors(asked);
        let mut solver = SparseFaer::<f32>::from_options(&options(gpu, true));
        let r = arael::simple_lm::lm_solve(&x, &mut solver, &mut s, &cfg).unwrap();
        let seen = seen.lock().unwrap().clone();
        let driven = driven.lock().unwrap().clone();
        (x.len(), r, seen, driven)
    };
    let (n, _, seen, driven) = run(None, false);
    assert!(seen.iter().all(|(_, p)| p.len() == n));
    assert!(driven.iter().skip(1).all(|d| d.0 == n && d.1 == n && d.2 == n && d.3.is_none()));
    for d in f32_devices() {
        let name = label(&d);
        for asked in [false, true] {
            let (_, r, seen, driven) = run(Some(&d), asked);
            assert!(r.accepted_iterations > 2, "{name}");
            let want = if asked { n } else { 0 };
            assert!(seen.iter().all(|(_, p)| p.len() == want), "{name}: asked {asked}");
            assert!(driven.iter().all(|d| d.0 == want && d.1 == want), "{name}");
            for &(_, _, delta, predicted, reduction) in driven.iter().skip(1) {
                assert_eq!(delta, want);
                assert_eq!(predicted, Some(reduction));
                assert!(reduction > 0.0);
            }
            if asked {
                // the last accepted step's parameters are the result
                let last = seen.iter().rev().find(|(a, _)| *a).unwrap();
                let x: Vec<f64> = r.x.iter().map(|&v| v as f64).collect();
                assert_close(&last.1, &x, 0.0, &format!("{name}: the observer's last parameters"));
            }
        }
    }
}

/// A lambda driver that records each accepted step's predicted reduction
/// as the step carries it (the device's, with the vectors handed out) and as
/// the host's formula gives it from the vectors.
#[derive(Clone)]
struct Check<T>(std::sync::Arc<std::sync::Mutex<Vec<(f64, f64)>>>, core::marker::PhantomData<T>);

impl<T: Float> arael::simple_lm::LambdaDriver<T> for Check<T> {
    fn start(&mut self, config: &arael::simple_lm::LmConfig<T>, _state: &arael::simple_lm::LambdaState<T>) -> T {
        config.initial_lambda
    }
    fn accepted(&mut self, step: &arael::simple_lm::LambdaStep<T>) -> Option<T> {
        let host = arael::simple_lm::LambdaStep { predicted: None, ..*step }.predicted_reduction();
        self.0.lock().unwrap().push((step.predicted.unwrap().to_f64().unwrap(), host.to_f64().unwrap()));
        Some(step.lambda * T::from(0.2).unwrap())
    }
    fn rejected(&mut self, step: &arael::simple_lm::LambdaStep<T>) -> Option<T> {
        Some(step.lambda * T::from(10.0).unwrap())
    }
    fn factorization_failed(&mut self, lambda: T, _state: &arael::simple_lm::LambdaState<T>) -> Option<T> {
        Some(lambda * T::from(10.0).unwrap())
    }
}

/// The device recomputes the predicted reduction the host computes from
/// the vectors it hands out.
#[test]
fn the_device_predicted_reduction_is_the_host_formula() {
    use arael::simple_lm::{LmConfig, SparseFaer};
    for d in devices() {
        let (cameras, points, observations) = consistent_scene::<f64>();
        let mut s = Scene { cameras, points, observations };
        let mut x = Vec::new();
        s.serialize(&mut x);
        let pairs = Check::<f64>(Default::default(), Default::default());
        let cfg = LmConfig::<f64> { max_iters: 10, ..Default::default() }.with_driver(pairs.clone()).with_device_driver_vectors(true);
        arael::simple_lm::lm_solve(&x, &mut SparseFaer::<f64>::from_options(&options(Some(&d), true)), &mut s, &cfg).unwrap();
        let pairs = pairs.0.lock().unwrap();
        assert!(pairs.len() > 2);
        for &(device, host) in pairs.iter() {
            assert!((device - host).abs() <= 1e-12 * host.abs(), "{}: {device} against {host}", label(&d));
        }
    }
}

/// The f32 twin: on every device the predicted reduction the device
/// computes in its wide scalar is the host's formula over the f32 vectors
/// it hands out, to f32 rounding.
#[test]
fn an_f32_device_predicted_reduction_is_the_host_formula() {
    use arael::simple_lm::{LmConfig, SparseFaer};
    for d in f32_devices() {
        let (cameras, points, observations) = consistent_scene::<f32>();
        let mut s = SceneF { cameras, points, observations };
        let mut x = Vec::new();
        s.serialize(&mut x);
        let pairs = Check::<f32>(Default::default(), Default::default());
        let cfg = LmConfig::<f32> { max_iters: 10, ..Default::default() }.with_driver(pairs.clone()).with_device_driver_vectors(true);
        arael::simple_lm::lm_solve(&x, &mut SparseFaer::<f32>::from_options(&options(Some(&d), true)), &mut s, &cfg).unwrap();
        let pairs = pairs.0.lock().unwrap();
        assert!(pairs.len() > 2);
        for &(device, host) in pairs.iter() {
            assert!((device - host).abs() <= 1e-4 * host.abs(), "{}: {device} against {host}", label(&d));
        }
    }
}

/// The gradient test on a device linearization, made with its first
/// attempt's read, stops where the host's does.
#[test]
fn the_device_gradient_test_stops_where_the_host_one_does() {
    use arael::simple_lm::{LmConfig, LmStatus, SparseFaer};
    let run = |d: &GpuDevice, assembly: bool| {
        let (cameras, points, observations) = consistent_scene::<f64>();
        let mut s = Scene { cameras, points, observations };
        let mut x = Vec::new();
        s.serialize(&mut x);
        let cfg = LmConfig::<f64> { max_iters: 100, gradient_tolerance: Some(1e-3), abs_precision: 0.0, rel_precision: 0.0, ..Default::default() };
        let mut solver = SparseFaer::<f64>::from_options(&options(Some(d), assembly));
        let r = arael::simple_lm::lm_solve(&x, &mut solver, &mut s, &cfg).unwrap();
        assert_eq!(looped(solver.gpu_report()), assembly);
        (r.status, r.iterations, r.accepted_iterations)
    };
    for d in devices() {
        let host = run(&d, false);
        assert_eq!(host.0, LmStatus::GradientTolerance);
        assert!(host.2 > 2);
        assert_eq!(run(&d, true), host, "{}", label(&d));
    }
}

/// The f32 twin: the gradient test on a device linearization stops the
/// solve, as on the host's linearization, on every device.
#[test]
fn an_f32_device_gradient_test_stops_the_solve() {
    use arael::simple_lm::{LmConfig, LmStatus, SparseFaer};
    let run = |d: &GpuDevice, assembly: bool| {
        let (cameras, points, observations) = consistent_scene::<f32>();
        let mut s = SceneF { cameras, points, observations };
        let mut x = Vec::new();
        s.serialize(&mut x);
        let cfg = LmConfig::<f32> { max_iters: 100, gradient_tolerance: Some(1e-3), abs_precision: 0.0, rel_precision: 0.0, ..Default::default() };
        let mut solver = SparseFaer::<f32>::from_options(&options(Some(d), assembly));
        let r = arael::simple_lm::lm_solve(&x, &mut solver, &mut s, &cfg).unwrap();
        assert_eq!(looped(solver.gpu_report()), assembly);
        (r.status, r.accepted_iterations)
    };
    for d in f32_devices() {
        for assembly in [false, true] {
            let (status, accepted) = run(&d, assembly);
            assert_eq!(status, LmStatus::GradientTolerance, "{} assembly {assembly}", label(&d));
            assert!(accepted > 2, "{} assembly {assembly}", label(&d));
        }
    }
}

/// A slider pulled to 1 and, while the slider is below 0.5, a follower
/// pulled to 2: the first step takes the slider past 0.5, so no
/// curvature reaches the followers at the second linearization.
#[arael::model]
#[derive(Clone)]
pub struct Slider<T: Float> {
    pub s: Param<vect2<T>>,
    pub hb: SelfBlock<Slider<T>, T>,
}

#[arael::model]
#[derive(Clone)]
pub struct Follower<T: Float> {
    pub f: Param<vect2<T>>,
    pub hb: SelfBlock<Follower<T>, T>,
}

#[arael::model]
#[arael(constraint(hb, {
    [sl.s.x - 1.0, sl.s.y, branch(0.5 - sl.s.x, fo.f.x - 2.0, 0.0), branch(0.5 - sl.s.x, fo.f.y, 0.0)]
}))]
#[derive(Clone)]
pub struct Link<T: Float> {
    #[arael(ref = root.sliders)]
    pub sl: Ref<Slider<T>>,
    #[arael(ref = root.followers)]
    pub fo: Ref<Follower<T>>,
    pub hb: CrossBlock<Slider<T>, Follower<T>, T>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct Switch {
    pub sliders: refs::Vec<Slider<f64>>,
    pub followers: refs::Vec<Follower<f64>>,
    pub links: std::vec::Vec<Link<f64>>,
}

#[arael::model]
#[arael(root, f32)]
#[derive(Clone)]
pub struct SwitchF {
    pub sliders: refs::Vec<Slider<f32>>,
    pub followers: refs::Vec<Follower<f32>>,
    pub links: std::vec::Vec<Link<f32>>,
}

type SwitchParts<T> = (refs::Vec<Slider<T>>, refs::Vec<Follower<T>>, std::vec::Vec<Link<T>>);

/// Two sliders and three followers, each slider linked to each follower.
fn switch_parts<T: Float>() -> SwitchParts<T> {
    let zero = || Param::new(vect2::new(T::zero(), T::zero()));
    let mut sliders = refs::Vec::new();
    for _ in 0..2 {
        sliders.push(Slider { s: zero(), hb: SelfBlock::new() });
    }
    let mut followers = refs::Vec::new();
    for _ in 0..3 {
        followers.push(Follower { f: zero(), hb: SelfBlock::new() });
    }
    let mut links = std::vec::Vec::new();
    for k in 0..6 {
        links.push(Link { sl: sliders.ref_at(k % 2), fo: followers.ref_at(k % 3), hb: CrossBlock::new() });
    }
    (sliders, followers, links)
}

/// A bad diagonal found on a device linearization ends the solve as the
/// host's check does: the same parameter, the same partial state.
#[test]
fn a_bad_diagonal_on_the_device_ends_the_solve_as_on_the_host() {
    use arael::simple_lm::{DiagonalFault, LmConfig, SolveFailureKind, SparseFaer};
    let run = |gpu: Option<&GpuDevice>| {
        let (sliders, followers, links) = switch_parts::<f64>();
        let mut s = Switch { sliders, followers, links };
        assert_eq!(LmProblemInternals::<f64>::device_unsupported(&s), None);
        let mut x = Vec::new();
        s.serialize(&mut x);
        let mut solver = SparseFaer::<f64>::from_options(&options(gpu, true));
        let e = arael::simple_lm::lm_solve(&x, &mut solver, &mut s, &LmConfig::<f64>::default()).unwrap_err();
        assert_eq!(looped(solver.gpu_report()), gpu.is_some());
        let p = e.partial.expect("a partial state");
        (e.kind, p.iterations, p.accepted_iterations, p.x)
    };
    let host = run(None);
    assert!(matches!(host.0, SolveFailureKind::DegenerateDiagonal { param: 4, fault: DiagonalFault::Zero }), "{:?}", host.0);
    assert_eq!((host.1, host.2), (1, 1));
    for d in devices() {
        let name = label(&d);
        let device = run(Some(&d));
        assert_eq!(format!("{:?}", device.0), format!("{:?}", host.0), "{name}");
        assert_eq!((device.1, device.2), (host.1, host.2), "{name}");
        assert_close(&device.3, &host.3, 1e-12, &format!("{name}: the partial state"));
    }
}

/// The f32 twin: on every device a bad diagonal ends the solve as the
/// host's check does, the partial state to f32 rounding.
#[test]
fn an_f32_bad_diagonal_on_the_device_ends_the_solve_as_on_the_host() {
    use arael::simple_lm::{DiagonalFault, LmConfig, SolveFailureKind, SparseFaer};
    let run = |gpu: Option<&GpuDevice>| {
        let (sliders, followers, links) = switch_parts::<f32>();
        let mut s = SwitchF { sliders, followers, links };
        assert_eq!(LmProblemInternals::<f32>::device_unsupported(&s), None);
        let mut x = Vec::new();
        s.serialize(&mut x);
        let mut solver = SparseFaer::<f32>::from_options(&options(gpu, true));
        let e = arael::simple_lm::lm_solve(&x, &mut solver, &mut s, &LmConfig::<f32>::default()).unwrap_err();
        assert_eq!(looped(solver.gpu_report()), gpu.is_some());
        let p = e.partial.expect("a partial state");
        (e.kind, p.iterations, p.accepted_iterations, p.x.iter().map(|&v| v as f64).collect::<Vec<f64>>())
    };
    let host = run(None);
    assert!(matches!(host.0, SolveFailureKind::DegenerateDiagonal { param: 4, fault: DiagonalFault::Zero }), "{:?}", host.0);
    assert_eq!((host.1, host.2), (1, 1));
    for d in f32_devices() {
        let name = label(&d);
        let device = run(Some(&d));
        assert_eq!(format!("{:?}", device.0), format!("{:?}", host.0), "{name}");
        assert_eq!((device.1, device.2), (host.1, host.2), "{name}");
        assert_close(&device.3, &host.3, 1e-6, &format!("{name}: the partial state"));
    }
}

/// `GpuDevice::shared` hands every caller the same device state: a later
/// call finds the memory a solve through an earlier one left, a separately
/// created device has none. On each runtime, through the f32 scene.
#[test]
fn a_shared_device_is_one_state_per_process() {
    use arael::simple_lm::{LmConfig, SparseFaer};
    let mut backends = Vec::new();
    for d in f32_devices() {
        if backends.contains(&d.backend()) {
            continue;
        }
        backends.push(d.backend());
        let (cameras, points, observations) = consistent_scene::<f32>();
        let mut s = SceneF { cameras, points, observations };
        let opts = options(Some(&GpuDevice::shared(d.backend(), 0)), true);
        s.solve_with(&mut SparseFaer::<f32>::from_options(&opts), &LmConfig::<f32>::default()).unwrap();
        assert!(GpuDevice::shared(d.backend(), 0).reserved_bytes() > 0, "{}", label(&d));
        assert_eq!(d.reserved_bytes(), 0, "{}", label(&d));
    }
}

/// Solve after solve through one device, each with a solver of its own or
/// through one session, on scenes of other structures a few percent smaller
/// or larger than the first: the device allocates for the first and reuses
/// its memory for the rest.
#[test]
fn solves_of_slightly_changed_structures_allocate_nothing() {
    use arael::simple_lm::{LmConfig, LmSession, SparseFaer};
    let sizes = [(8usize, 80usize, 3u64), (8, 84, 4), (8, 77, 5), (8, 82, 6), (8, 80, 7)];
    let cfg = LmConfig::<f64> { max_iters: 8, ..Default::default() };
    for d in devices() {
        let name = label(&d);
        let mut made = Vec::new();
        for &(nc, np, seed) in &sizes {
            let (cameras, points, observations) = consistent_scene_of::<f64>(nc, np, seed);
            let mut s = Scene { cameras, points, observations };
            let mut solver = SparseFaer::<f64>::from_options(&options(Some(&d), true));
            assert!(s.solve_with(&mut solver, &cfg).unwrap().end_cost.is_finite(), "{name}");
            made.push(d.buffers_created());
        }
        assert!(made[0] > 0 && made.iter().all(|&m| m == made[0]), "{name}: buffers after each solve {made:?}");
        // a session told of each structural change, its solver kept
        let mut session = LmSession::new(SparseFaer::<f64>::from_options(&options(Some(&d), true)));
        for &(nc, np, seed) in &sizes {
            let (cameras, points, observations) = consistent_scene_of::<f64>(nc, np, seed + 10);
            let mut s = Scene { cameras, points, observations };
            session.invalidate();
            assert!(session.solve(&mut s, &cfg).unwrap().end_cost.is_finite(), "{name}");
            assert_eq!(d.buffers_created(), made[0], "{name}: a session's solve of another structure");
        }
    }
}

/// The f32 twin: on every device, solves of the f32 scene's slightly
/// changed structures reuse the first one's memory.
#[test]
fn f32_solves_of_slightly_changed_structures_allocate_nothing() {
    use arael::simple_lm::{LmConfig, LmSession, SparseFaer};
    let sizes = [(8usize, 80usize, 3u64), (8, 84, 4), (8, 77, 5), (8, 82, 6), (8, 80, 7)];
    let cfg = LmConfig::<f32> { max_iters: 8, ..Default::default() };
    for d in f32_devices() {
        let name = label(&d);
        let mut made = Vec::new();
        for &(nc, np, seed) in &sizes {
            let (cameras, points, observations) = consistent_scene_of::<f32>(nc, np, seed);
            let mut s = SceneF { cameras, points, observations };
            let mut solver = SparseFaer::<f32>::from_options(&options(Some(&d), true));
            assert!(s.solve_with(&mut solver, &cfg).unwrap().end_cost.is_finite(), "{name}");
            made.push(d.buffers_created());
        }
        assert!(made[0] > 0 && made.iter().all(|&m| m == made[0]), "{name}: buffers after each solve {made:?}");
        let mut session = LmSession::new(SparseFaer::<f32>::from_options(&options(Some(&d), true)));
        for &(nc, np, seed) in &sizes {
            let (cameras, points, observations) = consistent_scene_of::<f32>(nc, np, seed + 10);
            let mut s = SceneF { cameras, points, observations };
            session.invalidate();
            assert!(session.solve(&mut s, &cfg).unwrap().end_cost.is_finite(), "{name}");
            assert_eq!(d.buffers_created(), made[0], "{name}: a session's solve of another structure");
        }
    }
}

/// The log sink is the process's: the tests that capture its lines hold
/// this while theirs is set, or one's `reset_sink` takes the other's lines.
static LOG_SINK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// With a device assembly the first linearization is assembled on the
/// device too (the CPU only brings the model's working copies to the
/// start, which the layout reads), and the solve still lands on the CPU
/// route's optimum.
#[test]
fn the_first_linearization_is_assembled_on_the_device() {
    use arael::simple_lm::{LmConfig, SparseFaer};
    let run = |gpu: Option<&GpuDevice>, verbose: bool| {
        let (cameras, points, observations) = consistent_scene::<f64>();
        let mut s = Scene { cameras, points, observations };
        let cfg = LmConfig::<f64> { max_iters: 50, verbose, ..Default::default() };
        s.solve_with(&mut SparseFaer::<f64>::from_options(&options(gpu, true)), &cfg).unwrap()
    };
    let cpu = run(None, false);
    for d in devices() {
        let lines: std::sync::Arc<std::sync::Mutex<Vec<String>>> = Default::default();
        let sink = lines.clone();
        let turn = LOG_SINK.lock().unwrap_or_else(|e| e.into_inner());
        arael::log::set_sink(move |_, m| sink.lock().unwrap().push(m.to_string()));
        let device = run(Some(&d), true);
        arael::log::reset_sink();
        drop(turn);
        let lines = lines.lock().unwrap();
        let name = label(&d);
        assert!(lines.iter().any(|l| l.starts_with("gpu:") && l.contains("its first assembly")), "{name}: {lines:#?}");
        // each attempt's line has the device's time in it
        assert!(lines.iter().any(|l| l.contains(" (step=") && l.contains(", gpu=")), "{name}: {lines:#?}");
        assert!((device.start_cost - cpu.start_cost).abs() <= 1e-12 * cpu.start_cost, "{name}");
        assert!((device.end_cost - cpu.end_cost).abs() <= 1e-9 * cpu.end_cost, "{name}");
    }
}

/// The f32 twin: on every device the first linearization is assembled on
/// the device, the start cost is the CPU's to f32 rounding of the
/// residuals, and the solve lands on the optimum.
#[test]
fn an_f32_first_linearization_is_assembled_on_the_device() {
    use arael::simple_lm::SparseFaer;
    let run = |gpu: Option<&GpuDevice>, verbose: bool| {
        let (cameras, points, observations) = consistent_scene::<f32>();
        let mut s = SceneF { cameras, points, observations };
        let cfg = arael::simple_lm::LmConfig::<f32> { verbose, ..to_the_optimum() };
        s.solve_with(&mut SparseFaer::<f32>::from_options(&options(gpu, true)), &cfg).unwrap()
    };
    let optimum = consistent_optimum();
    let cpu = run(None, false);
    for d in f32_devices() {
        let lines: std::sync::Arc<std::sync::Mutex<Vec<String>>> = Default::default();
        let sink = lines.clone();
        let turn = LOG_SINK.lock().unwrap_or_else(|e| e.into_inner());
        arael::log::set_sink(move |_, m| sink.lock().unwrap().push(m.to_string()));
        let device = run(Some(&d), true);
        arael::log::reset_sink();
        drop(turn);
        let lines = lines.lock().unwrap();
        let name = label(&d);
        assert!(lines.iter().any(|l| l.starts_with("gpu:") && l.contains("its first assembly")), "{name}: {lines:#?}");
        // each attempt's line has the device's time in it
        assert!(lines.iter().any(|l| l.contains(" (step=") && l.contains(", gpu=")), "{name}: {lines:#?}");
        let (start, cpu_start) = (device.start_cost as f64, cpu.start_cost as f64);
        assert!((start - cpu_start).abs() <= 1e-5 * cpu_start, "{name}: start {start} against {cpu_start}");
        let end = device.end_cost as f64;
        assert!((end - optimum).abs() <= 1e-4 * optimum, "{name}: {end} against the optimum {optimum}");
    }
}

/// A device: CUDA when it is compiled in, else HIP, else Metal, else the
/// CPU device.
#[cfg(feature = "gpu-cuda")]
fn device() -> std::sync::Arc<arael::__gpu::cuda::CudaDevice> {
    std::sync::Arc::new(arael::__gpu::cuda::CudaDevice::new(0).unwrap())
}
#[cfg(all(feature = "gpu-hip", not(feature = "gpu-cuda")))]
fn device() -> std::sync::Arc<arael::__gpu::hip::HipDevice> {
    std::sync::Arc::new(arael::__gpu::hip::HipDevice::new(0).unwrap())
}
#[cfg(all(gpu_metal, not(any(feature = "gpu-cuda", feature = "gpu-hip"))))]
fn device() -> std::sync::Arc<arael::__gpu::metal::MetalDevice> {
    std::sync::Arc::new(arael::__gpu::metal::MetalDevice::new(0).unwrap())
}
#[cfg(all(feature = "gpu-cpu", not(any(feature = "gpu-cuda", feature = "gpu-hip", gpu_metal))))]
fn device() -> std::sync::Arc<arael::__gpu::cpu::CpuDevice> {
    std::sync::Arc::new(arael::__gpu::cpu::CpuDevice::new(0).unwrap())
}

/// The wide scalars a device check runs in on `device()`: both, or df32
/// alone on a device without f64 (Metal).
fn check_wides() -> Vec<arael::__gpu::Wide> {
    use arael::__gpu::{Device, Wide};
    if device().arch().has_f64 { vec![Wide::F64, Wide::Df32] } else { vec![Wide::Df32] }
}

/// Whether `device()` assembles f64 models (Metal does not); without, it
/// prints that the f64 device checks of `what` are skipped (its f32 twin
/// checks in f32).
fn checks_f64(what: &str) -> bool {
    use arael::__gpu::Device;
    let has = device().arch().has_f64;
    if !has {
        eprintln!("{what}: the device has no f64, its f64 device checks skipped");
    }
    has
}

/// The device check of an f32 model against its CPU assembly, at its start
/// and at a point off it, in each wide scalar of `device()`: the cost to
/// `cost_tol`, the gradient and the Hessian to `deriv_tol` (both sum their
/// f32 terms in f32, the CPU in order, the device in trees).
fn checks_f32<P: LmProblemInternals<f32> + RootProblem<f32>>(s: &mut P, cost_tol: f64, deriv_tol: f64, what: &str) {
    assert_eq!(LmProblemInternals::<f32>::device_unsupported(s), None, "{what}");
    let mut x = Vec::new();
    s.serialize(&mut x);
    let x1 = perturbed(&x);
    for wide in check_wides() {
        let chk = arael::__gpu::device_check(s, &x, &x1, &device(), wide);
        assert!(chk.values > 0, "{what}");
        assert!((chk.device_cost - chk.host_cost).abs() <= cost_tol * chk.host_cost, "{what} {wide:?}: {chk:?}");
        assert!(chk.grad_err < deriv_tol && chk.hess_err < deriv_tol, "{what} {wide:?}: {chk:?}");
    }
}

/// The cost an f64 model's solve through `opts` on the CPU runs to
/// ([`to_the_optimum`]): what its f32 twin is measured against.
fn optimum_of<P: LmProblemInternals<f64> + RootProblem<f64>>(mut s: P, opts: &arael::simple_lm::SparseFaerOptions) -> f64 {
    let mut x = Vec::new();
    s.serialize(&mut x);
    let mut solver = arael::simple_lm::SparseFaer::<f64>::from_options(opts);
    arael::simple_lm::lm_solve(&x, &mut solver, &mut s, &to_the_optimum()).unwrap().end_cost
}

/// An f32 model solved to its optimum ([`to_the_optimum`]) through `opts`,
/// a fresh `make()` each, on the CPU's f32 route and on every device of
/// [`f32_devices`]: the device routes land on `optimum` (the f64 twin's)
/// to `tol`, the CPU's f32 route to 1e-3; relative to the
/// optimum's cost, or to the start's where the optimum's is rounding of
/// zero.
fn f32_solves_reach<P: LmProblemInternals<f32> + RootProblem<f32>>(
    make: impl Fn() -> P,
    opts: impl Fn(Option<&GpuDevice>) -> arael::simple_lm::SparseFaerOptions,
    optimum: f64,
    tol: f64,
    what: &str,
) {
    let run = |gpu: Option<&GpuDevice>| {
        let mut s = make();
        let mut x = Vec::new();
        s.serialize(&mut x);
        let mut solver = arael::simple_lm::SparseFaer::<f32>::from_options(&opts(gpu));
        let r = arael::simple_lm::lm_solve(&x, &mut solver, &mut s, &to_the_optimum()).unwrap();
        assert_eq!(looped(solver.gpu_report()), gpu.is_some(), "{what}");
        (r.start_cost as f64, r.end_cost as f64)
    };
    let (start, cpu) = run(None);
    let near = |c: f64, tol: f64| (c - optimum).abs() <= tol * optimum + 1e-7 * start;
    assert!(near(cpu, 1e-3), "{what}: the CPU's f32 route ends at {cpu}, the optimum is {optimum}");
    for d in f32_devices() {
        let (_, device) = run(Some(&d));
        assert!(near(device, tol), "{what} {}: {device}, the optimum is {optimum}", label(&d));
    }
}

/// An f64 model's f32 twin (`make32`) assembles on the device as on the
/// CPU ([`checks_f32`]) and solves through `opts` on every device to the
/// f64 model's (`make64`) optimum ([`f32_solves_reach`], to 1e-4).
fn f32_twin_assembles_and_solves<P64, P32>(
    make64: impl Fn() -> P64,
    make32: impl Fn() -> P32,
    opts: impl Fn(Option<&GpuDevice>) -> arael::simple_lm::SparseFaerOptions,
    what: &str,
) where
    P64: LmProblemInternals<f64> + RootProblem<f64>,
    P32: LmProblemInternals<f32> + RootProblem<f32>,
{
    checks_f32(&mut make32(), 1e-5, 1e-4, what);
    let optimum = optimum_of(make64(), &opts(None));
    f32_solves_reach(make32, opts, optimum, 1e-4, what);
}

/// The device assembly matches the CPU's in both wide scalars: in df32 the
/// sums keep about 48 bits, against f64's 53. Some cameras see a point
/// twice, two observations with cross blocks of their own on one tile of H,
/// which the device sums as one.
#[test]
fn the_f64_bundle_adjustment_assembles_on_the_device_as_on_the_cpu() {
    use arael::__gpu::Wide;
    let (_, _, observations) = scene::<f64>();
    let pairs: std::collections::HashSet<(u32, u32)> = observations.iter().map(|o| (o.cam.index(), o.pt.index())).collect();
    assert!(pairs.len() < observations.len(), "the scene observes some pair twice");
    if !checks_f64("the f64 bundle adjustment") {
        return;
    }
    for (wide, tol) in [(Wide::F64, 1e-12), (Wide::Df32, 1e-11)] {
        let (cameras, points, observations) = scene::<f64>();
        let mut s = Scene { cameras, points, observations };
        assert_eq!(LmProblemInternals::<f64>::device_unsupported(&s), None);
        let mut x = Vec::new();
        s.serialize(&mut x);
        let x1 = perturbed(&x);
        let chk = arael::__gpu::device_check(&mut s, &x, &x1, &device(), wide);
        assert!(chk.values > 0);
        assert_eq!(chk.leaf_bits, 53, "an f64 model's leaves");
        assert!((chk.device_cost - chk.host_cost).abs() <= tol * chk.host_cost, "{wide:?}: {chk:?}");
        assert!(chk.grad_err < tol && chk.hess_err < tol, "{wide:?}: {chk:?}");
    }
}

#[test]
fn the_f32_bundle_adjustment_assembles_on_the_device_as_on_the_cpu() {
    for wide in check_wides() {
        let (cameras, points, observations) = scene::<f32>();
        let mut s = SceneF { cameras, points, observations };
        assert_eq!(LmProblemInternals::<f32>::device_unsupported(&s), None);
        let mut x = Vec::new();
        s.serialize(&mut x);
        let x1 = perturbed(&x);
        let chk = arael::__gpu::device_check(&mut s, &x, &x1, &device(), wide);
        assert_eq!(chk.leaf_bits, 24, "an f32 model's leaves");
        // the CPU sums its f32 products in f32, the device in its wide scalar
        assert!((chk.device_cost - chk.host_cost).abs() <= 1e-5 * chk.host_cost, "{wide:?}: {chk:?}");
        assert!(chk.grad_err < 1e-4 && chk.hess_err < 1e-4, "{wide:?}: {chk:?}");
    }
}

/// Six cameras and 600 points: each camera sees about 350 observations,
/// more than `HEAVY_SIDE` on average, so the cameras' sums take a block per
/// camera (`reduce_entity_block`). Camera 2's intrinsics are fixed, camera 3
/// is fixed whole: a block with nothing to sum.
fn many_observations_scene<T: Float>() -> Parts<T> {
    let (mut cameras, points, observations) = consistent_scene_of::<T>(6, 600, 17);
    cameras[2].intr.optimize = false;
    cameras[3].t.optimize = false;
    cameras[3].ea.optimize = false;
    cameras[3].intr.optimize = false;
    assert!(observations.len() >= arael::__gpu::HEAVY_SIDE * cameras.len(), "{} observations", observations.len());
    (cameras, points, observations)
}

/// [`many_observations_scene`] with every camera's intrinsics fixed: 27 of
/// the camera's 54 entries live, more than half in whole chunks, so the
/// cameras' sums take a block per camera, skipping the fixed entries.
fn many_observations_fixed_intrinsics_scene<T: Float>() -> Parts<T> {
    let (mut cameras, points, observations) = many_observations_scene::<T>();
    for c in cameras.iter_mut() {
        c.intr.optimize = false;
    }
    (cameras, points, observations)
}

/// [`many_observations_scene`] with only the cameras' rotations live: 9 of
/// the camera's 54 entries, from its middle, so the cameras' sums take a
/// warp per camera and chunk of entries (`reduce_entity_warp`, split where
/// those warps leave the device idle; `device_check` runs both), the
/// second chunk holding one entry.
fn many_observations_rotations_scene<T: Float>() -> Parts<T> {
    let (mut cameras, points, observations) = many_observations_scene::<T>();
    for c in cameras.iter_mut() {
        c.t.optimize = false;
        c.intr.optimize = false;
    }
    (cameras, points, observations)
}

#[test]
fn cameras_of_many_observations_assemble_on_the_device_as_on_the_cpu() {
    cameras_of_many_observations_assemble(many_observations_scene::<f32>, many_observations_scene::<f64>, "cameras of many observations");
}

#[test]
fn cameras_of_many_observations_and_fixed_intrinsics_assemble_on_the_device_as_on_the_cpu() {
    cameras_of_many_observations_assemble(
        many_observations_fixed_intrinsics_scene::<f32>,
        many_observations_fixed_intrinsics_scene::<f64>,
        "cameras of many observations and fixed intrinsics",
    );
}

/// The index columns that follow from the observations' order: by point, the
/// points' slots rise by steps and their instances are in order; by camera,
/// the cameras'; of one camera alone, its slots are all alike and both
/// sides' instances in order; shuffled, neither side's is. Each order
/// assembles as on the CPU, with the rules and without (`device_check`).
#[test]
fn index_columns_follow_the_order_of_the_observations() {
    use arael::__gpu::{IndexRules, Wide};
    let rules = |sort: &dyn Fn(&mut std::vec::Vec<Obs<f32>>)| -> IndexRules {
        let (cameras, points, mut observations) = many_observations_scene::<f32>();
        sort(&mut observations);
        let mut s = SceneF { cameras, points, observations };
        let mut x = Vec::new();
        s.serialize(&mut x);
        let x1: Vec<f32> = x.iter().enumerate().map(|(k, v)| v + 1e-3 * (k as f32).sin()).collect();
        let chk = arael::__gpu::device_check(&mut s, &x, &x1, &device(), Wide::Df32);
        assert!((chk.device_cost - chk.host_cost).abs() <= 1e-5 * chk.host_cost, "{chk:?}");
        assert!(chk.grad_err < 1e-4 && chk.hess_err < 1e-4, "{chk:?}");
        chk.rules
    };
    let by_point = rules(&|_| {});
    let by_camera = rules(&|o| o.sort_by_key(|o| o.cam.index()));
    let one_camera = rules(&|o| {
        let first = o[0].cam;
        o.retain(|o| o.cam == first);
    });
    let shuffled = rules(&|o| {
        let n = o.len();
        let from = o.clone();
        (0..n).for_each(|k| o[k] = from[k * 1009 % n].clone());
    });
    assert_eq!((by_point.steps, by_camera.steps, shuffled.steps), (1, 1, 0));
    // the points' strides and first parameters follow a rule in any order
    assert!(shuffled.lines >= 2, "{shuffled:?}");
    assert!(by_point.lines > shuffled.lines && by_camera.lines > shuffled.lines, "{by_point:?}, {by_camera:?}, {shuffled:?}");
    assert!(one_camera.lines > by_point.lines, "{one_camera:?}, {by_point:?}");
}

/// [`many_observations_scene`] with every camera fixed whole: the records'
/// camera side holds no partials, so the points' partials sit right after
/// the residual.
fn many_observations_fixed_cameras_scene<T: Float>() -> Parts<T> {
    let (mut cameras, points, observations) = many_observations_scene::<T>();
    for c in cameras.iter_mut() {
        c.t.optimize = false;
        c.ea.optimize = false;
        c.intr.optimize = false;
    }
    (cameras, points, observations)
}

#[test]
fn points_of_fixed_cameras_assemble_on_the_device_as_on_the_cpu() {
    cameras_of_many_observations_assemble(
        many_observations_fixed_cameras_scene::<f32>,
        many_observations_fixed_cameras_scene::<f64>,
        "points of fixed cameras",
    );
}

#[test]
fn cameras_of_many_observations_and_live_rotations_only_assemble_on_the_device_as_on_the_cpu() {
    cameras_of_many_observations_assemble(
        many_observations_rotations_scene::<f32>,
        many_observations_rotations_scene::<f64>,
        "cameras of many observations and live rotations only",
    );
}

/// Nine live entries, a fixed camera and enough repeated observations
/// to require several warps per chunk.
/// [`many_observations_rotations_scene`] with fewer points: fewer than
/// `HEAVY_SIDE` observations a camera, so the cameras' sums take a thread
/// per camera and live entry on every device, with no split.
fn few_observations_rotations_scene<T: Float>() -> Parts<T> {
    let (mut cameras, points, observations) = consistent_scene_of::<T>(6, 100, 17);
    for c in cameras.iter_mut() {
        c.t.optimize = false;
        c.intr.optimize = false;
    }
    assert!(observations.len() < arael::__gpu::HEAVY_SIDE * cameras.len(), "{} observations", observations.len());
    (cameras, points, observations)
}

/// [`many_observations_rotations_scene`] with each observation twelve
/// times: 12 warps of thousands of observations, whose sums split on
/// every device.
fn shared_cameras<T: Float>() -> Parts<T> {
    let (cameras, points, mut observations) = many_observations_rotations_scene::<T>();
    let n = observations.len();
    for _ in 1..12 {
        observations.extend_from_within(..n);
    }
    assert!(observations.len() >= 4096 * cameras.len());
    (cameras, points, observations)
}

/// The cameras' sums of [`consistent_scene_of`] scenes timed in each form
/// on `device()` (`side_sum_timing`), to measure a device's heavy-side sums
/// (`heavy_sums_on`). A line per scene: each form's side sums, ms a call
/// (its assembly less the assembly without them), the device's form and
/// the fastest. Run on the device alone:
///
/// ```text
/// RUST_TEST_THREADS=1 cargo test --release --features gpu-hip,threads --test device_assembly -- --ignored side_sum_sweep --nocapture
/// ```
///
/// `SWEEP_MODELS`: `f64,f32` (the default; f64 only on a device with f64);
/// `SWEEP_IPS`: the observations a camera (default `96,192,384,768,1536`);
/// `SWEEP_MAX`: the most observations a scene holds (default 300000);
/// `SWEEP_MIN_IPS`: also time sides of at least this many observations a
/// camera that take a thread per entry on the device.
#[test]
#[ignore]
fn side_sum_sweep() {
    use arael::__gpu::{Device, Wide};
    let var = |name: &str, default: &str| std::env::var(name).unwrap_or_else(|_| default.into());
    let models = var("SWEEP_MODELS", "f64,f32");
    let ipss: Vec<usize> = var("SWEEP_IPS", "96,192,384,768,1536").split(',').map(|v| v.parse().expect("SWEEP_IPS")).collect();
    let max: usize = var("SWEEP_MAX", "300000").parse().expect("SWEEP_MAX");
    let min_ips: Option<usize> = std::env::var("SWEEP_MIN_IPS").ok().map(|v| v.parse().expect("SWEEP_MIN_IPS"));
    let dev = device();
    let wide = if dev.arch().has_f64 { Wide::F64 } else { Wide::Df32 };
    println!("side sums, ms a call, on {} ({}, {} multiprocessors, warp {})", dev.arch().name, dev.arch().target, dev.arch().multiprocessors, dev.arch().warp);
    for model in models.split(',') {
        if model == "f64" && !checks_f64("side_sum_sweep") {
            continue;
        }
        for &ips in &ipss {
            for nc in [12usize, 24, 48, 96, 192, 384, 768, 1536] {
                if nc * ips > max {
                    continue;
                }
                let np = ((nc * ips) as f64 / 3.5).round() as usize;
                let ((times, sides), obs) = match model {
                    "f64" => {
                        let (cameras, points, observations) = consistent_scene_of::<f64>(nc, np, 17);
                        let obs = observations.len();
                        let mut s = Scene { cameras, points, observations };
                        let mut x = Vec::new();
                        s.serialize(&mut x);
                        (arael::__gpu::side_sum_timing(&mut s, &x, &dev, wide, min_ips, 10, 5), obs)
                    }
                    "f32" => {
                        let (cameras, points, observations) = consistent_scene_of::<f32>(nc, np, 17);
                        let obs = observations.len();
                        let mut s = SceneF { cameras, points, observations };
                        let mut x = Vec::new();
                        s.serialize(&mut x);
                        (arael::__gpu::side_sum_timing(&mut s, &x, &dev, wide, min_ips, 10, 5), obs)
                    }
                    other => panic!("SWEEP_MODELS: f64 or f32, not {other}"),
                };
                let skip = times.iter().find(|(n, _)| n == "skip").expect("the skipped form").1;
                let sums: Vec<(&str, f64)> = times.iter().filter(|(n, _)| n != "skip").map(|(n, ms)| (n.as_str(), ms - skip)).collect();
                let best = sums.iter().skip(1).min_by(|a, b| a.1.total_cmp(&b.1)).expect("a form");
                let auto = sums[0].1;
                let row: Vec<String> = sums.iter().map(|(n, ms)| format!("{n} {ms:.4}")).collect();
                println!(
                    "{model} cameras {nc} observations {obs} ({} a camera): {} | fastest {} (the device's x{:.2}) | {}",
                    obs / nc,
                    row.join(" "),
                    best.0,
                    auto / best.1,
                    sides.join("; ")
                );
            }
        }
    }
}

#[test]
fn shared_camera_stripes_assemble_like_the_host() {
    cameras_of_many_observations_assemble(shared_cameras::<f32>, shared_cameras::<f64>, "striped camera sums");
}

/// Rebuilding the same model with its cameras' sums split, then not
/// (fewer observations a camera), then split must not replay a graph
/// referencing a previous layout's partials.
#[test]
fn shared_camera_graphs_survive_changes_to_the_observation_lists() {
    use arael::simple_lm::{LmConfig, LmSession, SparseFaer};
    for d in devices() {
        let mut session = LmSession::new(SparseFaer::<f64>::from_options(&options(Some(&d), true)));
        let cfg = LmConfig::<f64> { max_iters: 4, ..Default::default() };
        for split in [true, false, true] {
            let (cameras, points, observations) = if split { shared_cameras() } else { few_observations_rotations_scene() };
            let mut scene = Scene { cameras, points, observations };
            let mut cpu = scene.clone();
            let host = cpu.solve_with(&mut SparseFaer::from_options(&options(None, true)), &cfg).unwrap();
            session.invalidate();
            let result = session.solve(&mut scene, &cfg).unwrap();
            assert!(looped(session.solver().gpu_report()));
            assert!(result.accepted_iterations >= 2);
            assert!((result.end_cost - host.end_cost).abs() <= 1e-8 * host.end_cost);
        }
    }
}

/// [`shared_camera_graphs_survive_changes_to_the_observation_lists`] of
/// the f32 scene, on every device, Metal's included: the session ends where
/// a fresh solver on the same device does (the f32 routes of the device and
/// the CPU part by about 1e-4 in four steps). Two f32 solves on one device
/// end up to about 1.5e-5 apart: the split camera sums add their parts in
/// a varying order.
#[test]
fn f32_shared_camera_graphs_survive_changes_to_the_observation_lists() {
    use arael::simple_lm::{LmConfig, LmSession, SparseFaer};
    for d in f32_devices() {
        let mut session = LmSession::new(SparseFaer::<f32>::from_options(&options(Some(&d), true)));
        let cfg = LmConfig::<f32> { max_iters: 4, ..Default::default() };
        for split in [true, false, true] {
            let (cameras, points, observations) = if split { shared_cameras() } else { few_observations_rotations_scene() };
            let mut scene = SceneF { cameras, points, observations };
            let mut fresh = scene.clone();
            let reference = fresh.solve_with(&mut SparseFaer::from_options(&options(Some(&d), true)), &cfg).unwrap();
            session.invalidate();
            let result = session.solve(&mut scene, &cfg).unwrap();
            assert!(looped(session.solver().gpu_report()), "{}", label(&d));
            assert!(result.accepted_iterations >= 2, "{}", label(&d));
            let (a, b) = (result.end_cost, reference.end_cost);
            assert!((a - b).abs() <= 5e-5 * b, "{} split {split}: {a} vs {b}", label(&d));
        }
    }
}

/// The device assembly of a scene of `make32` (and its f64 twin `make64`)
/// against the CPU's: in f32, and in f64 on a device with f64.
fn cameras_of_many_observations_assemble(make32: impl Fn() -> Parts<f32>, make64: impl Fn() -> Parts<f64>, what: &str) {
    use arael::__gpu::Wide;
    let (cameras, points, observations) = make32();
    checks_f32(&mut SceneF { cameras, points, observations }, 1e-5, 1e-4, what);
    if !checks_f64(what) {
        return;
    }
    for (wide, tol) in [(Wide::F64, 1e-12), (Wide::Df32, 1e-11)] {
        let (cameras, points, observations) = make64();
        let mut s = Scene { cameras, points, observations };
        let mut x = Vec::new();
        s.serialize(&mut x);
        let x1 = perturbed(&x);
        let chk = arael::__gpu::device_check(&mut s, &x, &x1, &device(), wide);
        assert!(chk.values > 0);
        assert!((chk.device_cost - chk.host_cost).abs() <= tol * chk.host_cost, "{wide:?}: {chk:?}");
        assert!(chk.grad_err < tol && chk.hess_err < tol, "{wide:?}: {chk:?}");
    }
}

/// Six cameras and 60 points, every camera's intrinsics fixed and camera
/// 1's translation fixed: the point-camera cross kernels take threads for
/// the 3 x 6 entries live in some camera, not all 3 x 9, and camera 1's
/// fixed translation is still skipped by its own slot.
fn fixed_everywhere_scene<T: Float>() -> Parts<T> {
    let (mut cameras, points, observations) = consistent_scene_of::<T>(6, 60, 23);
    for c in cameras.iter_mut() {
        c.intr.optimize = false;
    }
    cameras[1].t.optimize = false;
    (cameras, points, observations)
}

#[test]
fn cross_blocks_of_parameters_fixed_in_every_camera_assemble_on_the_device_as_on_the_cpu() {
    use arael::__gpu::Wide;
    let what = "cameras of fixed intrinsics";
    let (cameras, points, observations) = fixed_everywhere_scene::<f32>();
    checks_f32(&mut SceneF { cameras, points, observations }, 1e-5, 1e-4, what);
    if !checks_f64(what) {
        return;
    }
    for (wide, tol) in [(Wide::F64, 1e-12), (Wide::Df32, 1e-11)] {
        let (cameras, points, observations) = fixed_everywhere_scene::<f64>();
        let mut s = Scene { cameras, points, observations };
        let mut x = Vec::new();
        s.serialize(&mut x);
        let x1 = perturbed(&x);
        let chk = arael::__gpu::device_check(&mut s, &x, &x1, &device(), wide);
        assert!(chk.values > 0);
        assert!((chk.device_cost - chk.host_cost).abs() <= tol * chk.host_cost, "{wide:?}: {chk:?}");
        assert!(chk.grad_err < tol && chk.hess_err < tol, "{wide:?}: {chk:?}");
    }
}

/// A point of f32 parameters and data in an f64 root.
#[arael::model]
#[arael(constraint(hb, { [(narrowpt.x - narrowpt.mx) * 2.0, narrowpt.x * narrowpt.x - narrowpt.mx] }))]
#[derive(Clone)]
pub struct NarrowPt {
    pub x: Param<f32>,
    pub mx: f32,
    pub hb: SelfBlock<NarrowPt>,
}

/// A point of f64 parameters and data.
#[arael::model]
#[arael(constraint(hb, { [(widept.x - widept.mx) * 2.0] }))]
#[derive(Clone)]
pub struct WidePt {
    pub x: Param<f64>,
    pub mx: f64,
    pub hb: SelfBlock<WidePt>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct NarrowRoot {
    pub narrow: refs::Vec<NarrowPt>,
    pub wide: refs::Vec<WidePt>,
}

/// An f32 entity in an f64 root: the CPU computes its rows in f32, the
/// device in f64, and the device check reads the narrower leaves' bits.
#[test]
fn an_f32_entity_in_an_f64_root_reports_its_leaves_bits() {
    use arael::__gpu::Wide;
    if !checks_f64("an f32 entity in an f64 root") {
        return;
    }
    let mut s = NarrowRoot { narrow: refs::Vec::new(), wide: refs::Vec::new() };
    for k in 0..4 {
        let t = 0.3 + 0.2 * k as f64;
        s.narrow.push(NarrowPt { x: Param::new(t as f32), mx: (t + 0.1) as f32, hb: SelfBlock::new() });
        s.wide.push(WidePt { x: Param::new(t), mx: t - 0.1, hb: SelfBlock::new() });
    }
    let mut x = Vec::new();
    s.serialize(&mut x);
    let x1 = perturbed(&x);
    for wide in [Wide::F64, Wide::Df32] {
        let chk = arael::__gpu::device_check(&mut s, &x, &x1, &device(), wide);
        assert_eq!(chk.leaf_bits, 24, "{wide:?}: the f32 entity's leaves");
        let tol = arael::__gpu::check_tolerance(chk.leaf_bits);
        assert!((chk.device_cost - chk.host_cost).abs() <= tol * chk.host_cost, "{wide:?}: {chk:?}");
        assert!(chk.grad_err < tol && chk.hess_err < tol, "{wide:?}: {chk:?}");
    }
}

/// A solver with its GPU state moves to another thread, as a CPU one does,
/// and solves there.
#[test]
fn a_gpu_solver_moves_between_threads() {
    use arael::simple_lm::{LmConfig, SparseFaer};
    fn send<S: Send>(_: &S) {}
    for d in devices() {
        let mut solver = SparseFaer::<f64>::from_options(&options(Some(&d), true));
        let (cameras, points, observations) = consistent_scene::<f64>();
        let mut s = Scene { cameras, points, observations };
        s.solve_with(&mut solver, &LmConfig::<f64>::default()).unwrap();
        send(&solver);
        let cost = std::thread::spawn(move || s.solve_with(&mut solver, &LmConfig::<f64>::default()).unwrap().end_cost).join().unwrap();
        assert!(cost.is_finite(), "{}", label(&d));
    }
}

/// The f32 twin, on every device.
#[test]
fn an_f32_gpu_solver_moves_between_threads() {
    use arael::simple_lm::{LmConfig, SparseFaer};
    fn send<S: Send>(_: &S) {}
    for d in f32_devices() {
        let mut solver = SparseFaer::<f32>::from_options(&options(Some(&d), true));
        let (cameras, points, observations) = consistent_scene::<f32>();
        let mut s = SceneF { cameras, points, observations };
        s.solve_with(&mut solver, &LmConfig::<f32>::default()).unwrap();
        send(&solver);
        let cost = std::thread::spawn(move || s.solve_with(&mut solver, &LmConfig::<f32>::default()).unwrap().end_cost).join().unwrap();
        assert!(cost.is_finite(), "{}", label(&d));
    }
}

/// A 2D pose graph (benchmarks/pgo's): poses of a position and a heading,
/// relative-pose edges, and a prior on one pose, a root-level constraint of
/// one entity written into its own block.
#[arael::model]
#[derive(Clone)]
pub struct Pose2D<T: Float> {
    pub pos: Param<vect2<T>>,
    pub th: Param<T>,
    pub hb: SelfBlock<Pose2D<T>, T>,
}

#[arael::model]
#[arael(constraint(p.hb, {
    [p.pos.x - prior2d.pos.x, p.pos.y - prior2d.pos.y, p.th - prior2d.th]
}))]
#[derive(Clone)]
pub struct Prior2D<T: Float> {
    #[arael(ref = root.poses)]
    pub p: Ref<Pose2D<T>>,
    pub pos: vect2<T>,
    pub th: T,
}

#[arael::model]
#[arael(constraint(hb, {
    let c = cos(a.th);
    let s = sin(a.th);
    let dx = b.pos.x - a.pos.x;
    let dy = b.pos.y - a.pos.y;
    [(c * dx + s * dy - edge2d.dx) * edge2d.w,
     (c * dy - s * dx - edge2d.dy) * edge2d.w,
     rad_diff(b.th - a.th, edge2d.dth) * edge2d.w]
}))]
#[derive(Clone)]
pub struct Edge2D<T: Float> {
    #[arael(ref = root.poses)]
    pub a: Ref<Pose2D<T>>,
    #[arael(ref = root.poses)]
    pub b: Ref<Pose2D<T>>,
    pub dx: T,
    pub dy: T,
    pub dth: T,
    pub w: T,
    pub hb: CrossBlock<Pose2D<T>, Pose2D<T>, T>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct Graph2D {
    pub poses: refs::Vec<Pose2D<f64>>,
    pub edges: std::vec::Vec<Edge2D<f64>>,
    pub prior: Option<Prior2D<f64>>,
}

#[arael::model]
#[arael(root, f32)]
#[derive(Clone)]
pub struct Graph2DF {
    pub poses: refs::Vec<Pose2D<f32>>,
    pub edges: std::vec::Vec<Edge2D<f32>>,
    pub prior: Option<Prior2D<f32>>,
}

type Graph2DParts<T> = (refs::Vec<Pose2D<T>>, std::vec::Vec<Edge2D<T>>, Option<Prior2D<T>>);

/// A loop of `n` poses on a circle, odometry between neighbours and a loop
/// closure every fifth pose, the measurements the truth plus noise, the
/// poses moved off it; the prior holds the first pose where it starts.
fn pose_graph<T: Float>(n: usize, seed: u64) -> Graph2DParts<T> {
    let mut rng = Lcg(seed);
    let c = |v: f64| T::from(v).unwrap();
    let truth: Vec<(f64, f64, f64)> = (0..n)
        .map(|k| {
            let a = 2.0 * std::f64::consts::PI * k as f64 / n as f64;
            (5.0 * a.cos(), 5.0 * a.sin(), a + std::f64::consts::FRAC_PI_2)
        })
        .collect();
    let mut poses = refs::Vec::new();
    for (k, &(x, y, th)) in truth.iter().enumerate() {
        let off = if k == 0 { 0.0 } else { 1.0 };
        poses.push(Pose2D {
            pos: Param::new(vect2::new(c(x + off * 0.1 * rng.uniform()), c(y + off * 0.1 * rng.uniform()))),
            th: Param::new(c(th + off * 0.05 * rng.uniform())),
            hb: SelfBlock::new(),
        });
    }
    let mut edges = std::vec::Vec::new();
    let mut edge = |i: usize, j: usize, rng: &mut Lcg| {
        let ((xa, ya, ta), (xb, yb, tb)) = (truth[i], truth[j]);
        let (dx, dy) = (xb - xa, yb - ya);
        edges.push(Edge2D {
            a: poses.ref_at(i),
            b: poses.ref_at(j),
            dx: c(ta.cos() * dx + ta.sin() * dy + 0.01 * rng.uniform()),
            dy: c(ta.cos() * dy - ta.sin() * dx + 0.01 * rng.uniform()),
            dth: c(tb - ta + 0.005 * rng.uniform()),
            w: c(10.0),
            hb: CrossBlock::new(),
        });
    };
    for k in 0..n {
        edge(k, (k + 1) % n, &mut rng);
        if k % 5 == 0 {
            edge(k, (k + n / 2) % n, &mut rng);
        }
    }
    let (x0, y0, t0) = truth[0];
    let prior = Some(Prior2D { p: poses.ref_at(0), pos: vect2::new(c(x0), c(y0)), th: c(t0) });
    (poses, edges, prior)
}

/// The whole-system supernodal route, on `gpu` when it is given.
fn whole_options(gpu: Option<&GpuDevice>) -> arael::simple_lm::SparseFaerOptions {
    arael::simple_lm::SparseFaerOptions::default()
        .with_policy(arael::simple_lm::SchurPolicy::Never)
        .with_block_supernodal(arael::simple_lm::BlockSupernodalMode::Always)
        .with_gpu(gpu.cloned())
}

/// A pose graph with a prior, a root-level constraint of one entity, has a
/// device assembly, and it matches the CPU's, in f64 and f32 and both wide
/// scalars. Some pairs of poses are joined both ways, two edges of opposite
/// orientation on one cross tile of H.
#[test]
fn a_pose_graph_with_a_prior_assembles_on_the_device_as_on_the_cpu() {
    use arael::__gpu::Wide;
    let (_, edges, _) = pose_graph::<f64>(40, 3);
    let pairs: std::collections::HashSet<(u32, u32)> = edges.iter().map(|e| (e.a.index(), e.b.index())).collect();
    assert!(pairs.iter().any(|&(a, b)| pairs.contains(&(b, a))), "the graph joins some pair both ways");
    if checks_f64("the pose graph") {
        for (wide, tol) in [(Wide::F64, 1e-12), (Wide::Df32, 1e-11)] {
            let (poses, edges, prior) = pose_graph::<f64>(40, 3);
            let mut s = Graph2D { poses, edges, prior };
            assert_eq!(LmProblemInternals::<f64>::device_unsupported(&s), None);
            let mut x = Vec::new();
            s.serialize(&mut x);
            let x1 = perturbed(&x);
            let chk = arael::__gpu::device_check(&mut s, &x, &x1, &device(), wide);
            assert!(chk.values > 0);
            assert!((chk.device_cost - chk.host_cost).abs() <= tol * chk.host_cost, "{wide:?}: {chk:?}");
            assert!(chk.grad_err < tol && chk.hess_err < tol, "{wide:?}: {chk:?}");
        }
    }
    let (poses, edges, prior) = pose_graph::<f32>(40, 3);
    checks_f32(&mut Graph2DF { poses, edges, prior }, 1e-5, 1e-4, "the f32 pose graph");
}

/// Edges from a pose to itself, in [`pose_graph`] of `n` poses.
fn self_edges<T: Float>(n: usize) -> Graph2DParts<T> {
    let c = |v: f64| T::from(v).unwrap();
    let (poses, mut edges, prior) = pose_graph::<T>(n, 3);
    for k in [3usize, 11, 11] {
        edges.push(Edge2D { a: poses.ref_at(k), b: poses.ref_at(k), dx: c(0.01), dy: c(-0.02), dth: c(0.03), w: c(5.0), hb: CrossBlock::new() });
    }
    (poses, edges, prior)
}

/// Edges whose two refs name one pose: the cross block lands on the pose's
/// own tile, each symmetric pair of entries in one cell and the diagonal
/// twice, as the CPU writes an aliased cross block.
#[test]
fn an_edge_from_a_pose_to_itself_assembles_on_the_device_as_on_the_cpu() {
    use arael::__gpu::Wide;
    if checks_f64("an edge from a pose to itself") {
        for (wide, tol) in [(Wide::F64, 1e-12), (Wide::Df32, 1e-11)] {
            let (poses, edges, prior) = self_edges::<f64>(20);
            let mut s = Graph2D { poses, edges, prior };
            assert_eq!(LmProblemInternals::<f64>::device_unsupported(&s), None);
            let mut x = Vec::new();
            s.serialize(&mut x);
            let x1 = perturbed(&x);
            let chk = arael::__gpu::device_check(&mut s, &x, &x1, &device(), wide);
            assert!((chk.device_cost - chk.host_cost).abs() <= tol * chk.host_cost, "{wide:?}: {chk:?}");
            assert!(chk.grad_err < tol && chk.hess_err < tol, "{wide:?}: {chk:?}");
        }
    }
    let (poses, edges, prior) = self_edges::<f32>(20);
    checks_f32(&mut Graph2DF { poses, edges, prior }, 1e-5, 1e-4, "an f32 edge from a pose to itself");
}

/// [`pose_graph`] of `n` poses with pose 7 fixed whole and an edge from
/// pose 0 to itself, the self edge first in the edge list or last.
fn self_edge_beside_a_fixed_pose<T: Float>(n: usize, first: bool) -> Graph2DParts<T> {
    let c = |v: f64| T::from(v).unwrap();
    let (mut poses, mut edges, prior) = pose_graph::<T>(n, 3);
    let fixed = &mut poses[7usize];
    (fixed.pos.optimize, fixed.th.optimize) = (false, false);
    let own = Edge2D { a: poses.ref_at(0), b: poses.ref_at(0), dx: c(0.01), dy: c(-0.02), dth: c(0.03), w: c(5.0), hb: CrossBlock::new() };
    edges.insert(if first { 0 } else { edges.len() }, own);
    (poses, edges, prior)
}

/// An edge from the first pose to itself lands on that pose's own tile,
/// which starts H's values (base 0); the cross slots of the edges to a
/// fixed pose have no tile, written (0, 0, 0). The two are not one tile:
/// the self edge's sums reach H whichever comes first in the edge list.
#[test]
fn a_self_edge_on_the_first_pose_is_not_grouped_with_the_slots_of_a_fixed_pose() {
    use arael::__gpu::Wide;
    for first in [false, true] {
        if checks_f64("a self edge on the first pose beside a fixed pose") {
            for (wide, tol) in [(Wide::F64, 1e-12), (Wide::Df32, 1e-11)] {
                let (poses, edges, prior) = self_edge_beside_a_fixed_pose::<f64>(20, first);
                let mut s = Graph2D { poses, edges, prior };
                assert_eq!(LmProblemInternals::<f64>::device_unsupported(&s), None);
                let mut x = Vec::new();
                s.serialize(&mut x);
                let x1 = perturbed(&x);
                let chk = arael::__gpu::device_check(&mut s, &x, &x1, &device(), wide);
                assert!((chk.device_cost - chk.host_cost).abs() <= tol * chk.host_cost, "{wide:?}, self edge first {first}: {chk:?}");
                assert!(chk.grad_err < tol && chk.hess_err < tol, "{wide:?}, self edge first {first}: {chk:?}");
            }
        }
        let (poses, edges, prior) = self_edge_beside_a_fixed_pose::<f32>(20, first);
        checks_f32(&mut Graph2DF { poses, edges, prior }, 1e-5, 1e-4, "an f32 self edge on the first pose beside a fixed pose");
    }
}

/// The pose graph's whole-system solve through the device assembly reaches
/// the CPU route's optimum.
#[test]
fn a_pose_graph_solves_through_the_device_assembly_as_on_the_cpu() {
    let run = |gpu: Option<&GpuDevice>| {
        let (poses, edges, prior) = pose_graph::<f64>(40, 3);
        let mut s = Graph2D { poses, edges, prior };
        let mut x = Vec::new();
        s.serialize(&mut x);
        let mut solver = arael::simple_lm::SparseFaer::<f64>::from_options(&whole_options(gpu));
        let cfg = arael::simple_lm::LmConfig::<f64> { max_iters: 50, ..Default::default() };
        let r = arael::simple_lm::lm_solve(&x, &mut solver, &mut s, &cfg).unwrap();
        let plan = solver.plan().expect("a plan");
        assert!(!plan.reduced && solves_on_device(solver.gpu_report()) == gpu.is_some());
        assert_eq!(looped(solver.gpu_report()), gpu.is_some());
        (r.start_cost, r.end_cost)
    };
    let (start, cpu) = run(None);
    assert!(cpu < 0.05 * start, "the graph converges to its noise: {start} to {cpu}");
    for d in devices() {
        let (_, device) = run(Some(&d));
        assert!((device - cpu).abs() <= 1e-9 * cpu, "{}: {device} against the CPU's {cpu}", label(&d));
    }
}

/// The f32 twin: the pose graph's whole-system solve reaches the f64
/// graph's optimum on every device.
#[test]
fn an_f32_pose_graph_solves_through_the_device_assembly_to_the_optimum() {
    let (poses, edges, prior) = pose_graph::<f64>(40, 3);
    let optimum = optimum_of(Graph2D { poses, edges, prior }, &whole_options(None));
    let make = || {
        let (poses, edges, prior) = pose_graph::<f32>(40, 3);
        Graph2DF { poses, edges, prior }
    };
    f32_solves_reach(make, whole_options, optimum, 1e-4, "the f32 pose graph");
}

/// The pose graph of benchmarks/pgo, the heading an `AngleParam`: the
/// constraints read its rotation matrix, whose sin and cos the CPU caches
/// per iteration and the device computes from the angle.
#[arael::model]
#[derive(Clone)]
pub struct PoseA<T: Float> {
    pub pos: Param<vect2<T>>,
    pub rot: AngleParam<T>,
    pub hb: SelfBlock<PoseA<T>, T>,
}

#[arael::model]
#[arael(constraint(p.hb, {
    [p.pos.x - priora.pos.x, p.pos.y - priora.pos.y, p.rot.angle - priora.th]
}))]
#[derive(Clone)]
pub struct PriorA<T: Float> {
    #[arael(ref = root.poses)]
    pub p: Ref<PoseA<T>>,
    pub pos: vect2<T>,
    pub th: T,
}

#[arael::model]
#[arael(constraint(hb, {
    let local = b.rot.rotation_matrix.transpose()
        * (a.pos + a.rot.rotation_matrix * edgea.delta - b.pos);
    [local.x * edgea.wt,
     local.y * edgea.wt,
     rad_diff(a.rot.angle + edgea.dth, b.rot.angle) * edgea.wr]
}))]
#[derive(Clone)]
pub struct EdgeA<T: Float> {
    #[arael(ref = root.poses)]
    pub a: Ref<PoseA<T>>,
    #[arael(ref = root.poses)]
    pub b: Ref<PoseA<T>>,
    pub delta: vect2<T>,
    pub dth: T,
    pub wt: T,
    pub wr: T,
    pub hb: CrossBlock<PoseA<T>, PoseA<T>, T>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct GraphA {
    pub poses: refs::Vec<PoseA<f64>>,
    pub edges: std::vec::Vec<EdgeA<f64>>,
    pub prior: Option<PriorA<f64>>,
}

#[arael::model]
#[arael(root, f32)]
#[derive(Clone)]
pub struct GraphAF {
    pub poses: refs::Vec<PoseA<f32>>,
    pub edges: std::vec::Vec<EdgeA<f32>>,
    pub prior: Option<PriorA<f32>>,
}

type GraphAParts<T> = (refs::Vec<PoseA<T>>, std::vec::Vec<EdgeA<T>>, Option<PriorA<T>>);

fn angle_graph(n: usize, seed: u64) -> GraphA {
    let (poses, edges, prior) = angle_parts::<f64>(n, seed);
    GraphA { poses, edges, prior }
}

fn angle_graph_f32(n: usize, seed: u64) -> GraphAF {
    let (poses, edges, prior) = angle_parts::<f32>(n, seed);
    GraphAF { poses, edges, prior }
}

/// [`pose_graph`] with `AngleParam` headings.
fn angle_parts<T: Float>(n: usize, seed: u64) -> GraphAParts<T> {
    let (poses, edges, prior) = pose_graph::<T>(n, seed);
    let mut pa = refs::Vec::new();
    for p in poses.iter() {
        pa.push(PoseA { pos: p.pos.clone(), rot: AngleParam::new(p.th.value), hb: SelfBlock::new() });
    }
    let edges = edges
        .iter()
        .map(|e| {
            // the edge's delta in a's frame and the heading change, as pgo's
            EdgeA {
                a: pa.ref_at(e.a.index() as usize),
                b: pa.ref_at(e.b.index() as usize),
                delta: vect2::new(e.dx, e.dy),
                dth: e.dth,
                wt: e.w,
                wr: e.w,
                hb: CrossBlock::new(),
            }
        })
        .collect();
    let prior = prior.map(|q| PriorA { p: pa.ref_at(q.p.index() as usize), pos: q.pos, th: q.th });
    (pa, edges, prior)
}

/// The `AngleParam` pose graph assembles on the device as on the CPU at a
/// point away from the one its caches were computed for, and solves there
/// to the CPU's optimum.
#[test]
fn an_angle_pose_graph_assembles_and_solves_on_the_device_as_on_the_cpu() {
    use arael::__gpu::Wide;
    let mut s = angle_graph(40, 3);
    assert_eq!(LmProblemInternals::<f64>::device_unsupported(&s), None);
    let mut x = Vec::new();
    s.serialize(&mut x);
    let x1 = perturbed(&x);
    if checks_f64("the angle pose graph") {
        for (wide, tol) in [(Wide::F64, 1e-12), (Wide::Df32, 1e-11)] {
            let chk = arael::__gpu::device_check(&mut s, &x, &x1, &device(), wide);
            assert!((chk.device_cost - chk.host_cost).abs() <= tol * chk.host_cost, "{wide:?}: {chk:?}");
            assert!(chk.grad_err < tol && chk.hess_err < tol, "{wide:?}: {chk:?}");
        }
    }
    let run = |gpu: Option<&GpuDevice>| {
        let mut s = angle_graph(40, 3);
        let mut x = Vec::new();
        s.serialize(&mut x);
        let mut solver = arael::simple_lm::SparseFaer::<f64>::from_options(&whole_options(gpu));
        let cfg = arael::simple_lm::LmConfig::<f64> { max_iters: 50, ..Default::default() };
        let r = arael::simple_lm::lm_solve(&x, &mut solver, &mut s, &cfg).unwrap();
        assert_eq!(looped(solver.gpu_report()), gpu.is_some());
        r.end_cost
    };
    let cpu = run(None);
    for d in devices() {
        let device = run(Some(&d));
        assert!((device - cpu).abs() <= 1e-9 * cpu, "{}: {device} against the CPU's {cpu}", label(&d));
    }
}

#[test]
fn an_f32_angle_pose_graph_assembles_and_solves_on_the_device_as_on_the_cpu() {
    f32_twin_assembles_and_solves(|| angle_graph(40, 3), || angle_graph_f32(40, 3), whole_options, "the f32 angle pose graph");
}

/// The 2D pose graph with its poses' blocks stored at their live sizes
/// (`VarSelfBlock`), one pose's position fixed and one pose fixed whole.
#[arael::model]
#[derive(Clone)]
pub struct PoseV<T: Float> {
    pub pos: Param<vect2<T>>,
    pub th: Param<T>,
    pub hb: VarSelfBlock<PoseV<T>, T>,
}

#[arael::model]
#[arael(constraint(p.hb, {
    [p.pos.x - priorv.pos.x, p.pos.y - priorv.pos.y, p.th - priorv.th]
}))]
#[derive(Clone)]
pub struct PriorV<T: Float> {
    #[arael(ref = root.poses)]
    pub p: Ref<PoseV<T>>,
    pub pos: vect2<T>,
    pub th: T,
}

#[arael::model]
#[arael(constraint(hb, {
    let c = cos(a.th);
    let s = sin(a.th);
    let dx = b.pos.x - a.pos.x;
    let dy = b.pos.y - a.pos.y;
    [(c * dx + s * dy - edgev.dx) * edgev.w,
     (c * dy - s * dx - edgev.dy) * edgev.w,
     rad_diff(b.th - a.th, edgev.dth) * edgev.w]
}))]
#[derive(Clone)]
pub struct EdgeV<T: Float> {
    #[arael(ref = root.poses)]
    pub a: Ref<PoseV<T>>,
    #[arael(ref = root.poses)]
    pub b: Ref<PoseV<T>>,
    pub dx: T,
    pub dy: T,
    pub dth: T,
    pub w: T,
    pub hb: CrossBlock<PoseV<T>, PoseV<T>, T>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct GraphV {
    pub poses: refs::Vec<PoseV<f64>>,
    pub edges: std::vec::Vec<EdgeV<f64>>,
    pub prior: Option<PriorV<f64>>,
}

#[arael::model]
#[arael(root, f32)]
#[derive(Clone)]
pub struct GraphVF {
    pub poses: refs::Vec<PoseV<f32>>,
    pub edges: std::vec::Vec<EdgeV<f32>>,
    pub prior: Option<PriorV<f32>>,
}

type GraphVParts<T> = (refs::Vec<PoseV<T>>, std::vec::Vec<EdgeV<T>>, Option<PriorV<T>>);

fn var_graph(n: usize, seed: u64) -> GraphV {
    let (poses, edges, prior) = var_parts::<f64>(n, seed);
    GraphV { poses, edges, prior }
}

fn var_graph_f32(n: usize, seed: u64) -> GraphVF {
    let (poses, edges, prior) = var_parts::<f32>(n, seed);
    GraphVF { poses, edges, prior }
}

/// [`pose_graph`] over `PoseV`, pose 7's position and pose 11 fixed.
fn var_parts<T: Float>(n: usize, seed: u64) -> GraphVParts<T> {
    let (poses, edges, prior) = pose_graph::<T>(n, seed);
    let mut pv = refs::Vec::new();
    for (k, p) in poses.iter().enumerate() {
        pv.push(PoseV {
            pos: if k == 7 || k == 11 { Param::fixed(p.pos.value) } else { p.pos.clone() },
            th: if k == 11 { Param::fixed(p.th.value) } else { p.th.clone() },
            hb: VarSelfBlock::new(),
        });
    }
    let edges = edges
        .iter()
        .map(|e| EdgeV {
            a: pv.ref_at(e.a.index() as usize),
            b: pv.ref_at(e.b.index() as usize),
            dx: e.dx,
            dy: e.dy,
            dth: e.dth,
            w: e.w,
            hb: CrossBlock::new(),
        })
        .collect();
    let prior = prior.map(|q| PriorV { p: pv.ref_at(q.p.index() as usize), pos: q.pos, th: q.th });
    (pv, edges, prior)
}

/// Entities with blocks at their live sizes, some parameters fixed,
/// assemble on the device as on the CPU and solve there to the CPU's
/// optimum.
#[test]
fn a_var_self_block_pose_graph_assembles_and_solves_on_the_device_as_on_the_cpu() {
    use arael::__gpu::Wide;
    let mut s = var_graph(40, 3);
    assert_eq!(LmProblemInternals::<f64>::device_unsupported(&s), None);
    let mut x = Vec::new();
    s.serialize(&mut x);
    assert_eq!(x.len(), 3 * 40 - 2 - 3);
    let x1 = perturbed(&x);
    if checks_f64("the var self block pose graph") {
        for (wide, tol) in [(Wide::F64, 1e-12), (Wide::Df32, 1e-11)] {
            let chk = arael::__gpu::device_check(&mut s, &x, &x1, &device(), wide);
            assert!((chk.device_cost - chk.host_cost).abs() <= tol * chk.host_cost, "{wide:?}: {chk:?}");
            assert!(chk.grad_err < tol && chk.hess_err < tol, "{wide:?}: {chk:?}");
        }
    }
    let run = |gpu: Option<&GpuDevice>| {
        let mut s = var_graph(40, 3);
        let mut x = Vec::new();
        s.serialize(&mut x);
        let mut solver = arael::simple_lm::SparseFaer::<f64>::from_options(&whole_options(gpu));
        let cfg = arael::simple_lm::LmConfig::<f64> { max_iters: 50, ..Default::default() };
        let r = arael::simple_lm::lm_solve(&x, &mut solver, &mut s, &cfg).unwrap();
        assert_eq!(looped(solver.gpu_report()), gpu.is_some());
        r.end_cost
    };
    let cpu = run(None);
    for d in devices() {
        let device = run(Some(&d));
        assert!((device - cpu).abs() <= 1e-9 * cpu, "{}: {device} against the CPU's {cpu}", label(&d));
    }
}

#[test]
fn an_f32_var_self_block_pose_graph_assembles_and_solves_on_the_device_as_on_the_cpu() {
    f32_twin_assembles_and_solves(|| var_graph(40, 3), || var_graph_f32(40, 3), whole_options, "the f32 var self block pose graph");
}

/// A 3D pose graph (benchmarks/pgo's): poses of a position and a
/// `QuaternionParam` rotation, the first held by a prior written as the
/// pose's own constraint behind a guard over its data, relative-pose edges
/// with the quaternion-vector rotation residual.
#[arael::model]
#[arael(constraint(hb, guard = self.has_prior, {
    let rerr = pose3.prior_rot_t * pose3.ea.rotation_matrix();
    let s = rerr - rerr.transpose();
    let denom = safe_sqrt(rerr[0].x + rerr[1].y + rerr[2].z + 1.0);
    [pose3.pos.x - pose3.prior.x,
     pose3.pos.y - pose3.prior.y,
     pose3.pos.z - pose3.prior.z,
     s[2].y / denom,
     s[0].z / denom,
     s[1].x / denom]
}))]
#[derive(Clone)]
pub struct Pose3<T: Float> {
    pub pos: Param<vect3<T>>,
    pub ea: QuaternionParam<T>,
    pub prior: vect3<T>,
    pub prior_rot_t: arael::matrix::matrix3<T>,
    pub has_prior: bool,
    pub hb: SelfBlock<Pose3<T>, T>,
}

#[arael::model]
#[arael(constraint(hb, {
    let ra = a.ea.rotation_matrix();
    let rerr = edge3.rmeas_t * (ra.transpose() * b.ea.rotation_matrix());
    let s = rerr - rerr.transpose();
    let denom = safe_sqrt(rerr[0].x + rerr[1].y + rerr[2].z + 1.0);
    let terr = ra.transpose() * (b.pos - a.pos) - edge3.dt;
    [terr.x * edge3.wt, terr.y * edge3.wt, terr.z * edge3.wt,
     s[2].y / denom * edge3.wr, s[0].z / denom * edge3.wr, s[1].x / denom * edge3.wr]
}))]
#[derive(Clone)]
pub struct Edge3<T: Float> {
    #[arael(ref = root.poses)]
    pub a: Ref<Pose3<T>>,
    #[arael(ref = root.poses)]
    pub b: Ref<Pose3<T>>,
    pub dt: vect3<T>,
    pub rmeas_t: arael::matrix::matrix3<T>,
    pub wt: T,
    pub wr: T,
    pub hb: CrossBlock<Pose3<T>, Pose3<T>, T>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct Graph3 {
    pub poses: refs::Vec<Pose3<f64>>,
    pub edges: std::vec::Vec<Edge3<f64>>,
}

#[arael::model]
#[arael(root, f32)]
#[derive(Clone)]
pub struct Graph3F {
    pub poses: refs::Vec<Pose3<f32>>,
    pub edges: std::vec::Vec<Edge3<f32>>,
}

fn pose_graph3(n: usize, seed: u64) -> Graph3 {
    let (poses, edges) = pose_graph3_parts::<f64>(n, seed);
    Graph3 { poses, edges }
}

fn pose_graph3_f32(n: usize, seed: u64) -> Graph3F {
    let (poses, edges) = pose_graph3_parts::<f32>(n, seed);
    Graph3F { poses, edges }
}

/// A loop of `n` poses on a tilted circle, each turned along it,
/// odometry between neighbours and a closure every fifth pose, the
/// measurements the truth plus noise, the poses moved off it.
fn pose_graph3_parts<T: Float>(n: usize, seed: u64) -> (refs::Vec<Pose3<T>>, std::vec::Vec<Edge3<T>>) {
    use arael::matrix::matrix3d;
    use arael::vect::vect3d;
    let mut rng = Lcg(seed);
    let truth: Vec<(vect3d, matrix3d)> = (0..n)
        .map(|k| {
            let a = 2.0 * std::f64::consts::PI * k as f64 / n as f64;
            (vect3d::new(5.0 * a.cos(), 5.0 * a.sin(), a.sin()), matrix3d::rotation_from_euler_angles(vect3d::new(0.1 * a.cos(), 0.2 * a.sin(), a)))
        })
        .collect();
    let mut poses = refs::Vec::new();
    for (k, (t, r)) in truth.iter().enumerate() {
        let off = if k == 0 { 0.0 } else { 1.0 };
        let dr = matrix3d::rotation_from_euler_angles(vect3d::new(0.03 * rng.uniform(), 0.03 * rng.uniform(), 0.03 * rng.uniform()) * off);
        poses.push(Pose3 {
            pos: Param::new((*t + vect3d::new(0.1 * rng.uniform(), 0.1 * rng.uniform(), 0.1 * rng.uniform()) * off).cast()),
            ea: QuaternionParam::from_rotation_matrix((*r * dr).cast()),
            prior: t.cast(),
            prior_rot_t: r.transpose().cast(),
            has_prior: k == 0,
            hb: SelfBlock::new(),
        });
    }
    let mut edges = std::vec::Vec::new();
    let mut edge = |i: usize, j: usize, rng: &mut Lcg| {
        let ((ta, ra), (tb, rb)) = (truth[i], truth[j]);
        let noise = matrix3d::rotation_from_euler_angles(vect3d::new(0.005 * rng.uniform(), 0.005 * rng.uniform(), 0.005 * rng.uniform()));
        edges.push(Edge3 {
            a: poses.ref_at(i),
            b: poses.ref_at(j),
            dt: (ra.transpose() * (tb - ta) + vect3d::new(0.01 * rng.uniform(), 0.01 * rng.uniform(), 0.01 * rng.uniform())).cast(),
            rmeas_t: (ra.transpose() * rb * noise).transpose().cast(),
            wt: T::from(10.0).unwrap(),
            wr: T::from(20.0).unwrap(),
            hb: CrossBlock::new(),
        });
    };
    for k in 0..n {
        edge(k, (k + 1) % n, &mut rng);
        if k % 5 == 0 {
            edge(k, (k + n / 2) % n, &mut rng);
        }
    }
    (poses, edges)
}

/// The 3D pose graph assembles on the device as on the CPU, its prior
/// packed for the one pose its guard keeps, and solves there to the CPU's
/// optimum, the model's rotations where the CPU leaves them.
#[test]
fn a_3d_pose_graph_assembles_and_solves_on_the_device_as_on_the_cpu() {
    use arael::__gpu::Wide;
    let mut s = pose_graph3(40, 5);
    assert_eq!(LmProblemInternals::<f64>::device_unsupported(&s), None);
    let mut x = Vec::new();
    s.serialize(&mut x);
    let x1 = perturbed(&x);
    if checks_f64("the 3d pose graph") {
        for (wide, tol) in [(Wide::F64, 1e-11), (Wide::Df32, 1e-10)] {
            let chk = arael::__gpu::device_check(&mut s, &x, &x1, &device(), wide);
            assert!((chk.device_cost - chk.host_cost).abs() <= tol * chk.host_cost, "{wide:?}: {chk:?}");
            assert!(chk.grad_err < tol && chk.hess_err < tol, "{wide:?}: {chk:?}");
        }
    }
    let state = |s: &Graph3| -> Vec<f64> {
        s.poses.iter().flat_map(|p| [p.pos.value.x, p.pos.value.y, p.pos.value.z, p.ea.value.t, p.ea.value.v.x, p.ea.value.v.y, p.ea.value.v.z]).collect()
    };
    let run = |gpu: Option<&GpuDevice>| {
        let mut s = pose_graph3(40, 5);
        let mut x = Vec::new();
        s.serialize(&mut x);
        let mut solver = arael::simple_lm::SparseFaer::<f64>::from_options(&whole_options(gpu));
        let cfg = arael::simple_lm::LmConfig::<f64> { max_iters: 50, ..Default::default() };
        let r = arael::simple_lm::lm_solve(&x, &mut solver, &mut s, &cfg).unwrap();
        assert_eq!(looped(solver.gpu_report()), gpu.is_some());
        s.deserialize(&r.x);
        (r.start_cost, r.end_cost, state(&s))
    };
    let (start, cpu, cpu_state) = run(None);
    assert!(cpu < 0.05 * start, "the graph converges to its noise: {start} to {cpu}");
    for d in devices() {
        let (_, device, st) = run(Some(&d));
        assert!((device - cpu).abs() <= 1e-9 * cpu, "{}: {device} against the CPU's {cpu}", label(&d));
        assert_close(&st, &cpu_state, 1e-7, &format!("{}: the solved model", label(&d)));
    }
}

/// An f32 solve of the whole system forms it on the device in f32, as the
/// reduced route forms S, or under `MixedPrecision` in the wide values,
/// and the GPU report says which.
#[test]
fn an_f32_whole_system_solve_reports_its_systems_scalar() {
    for d in f32_devices() {
        for wide in [false, true] {
            let (poses, edges, prior) = pose_graph::<f32>(40, 3);
            let mut s = Graph2DF { poses, edges, prior };
            let mut x = Vec::new();
            s.serialize(&mut x);
            let opts = whole_options(Some(&d)).with_mixed_precision(if wide { wide_system() } else { None });
            let mut solver = arael::simple_lm::SparseFaer::<f32>::from_options(&opts);
            arael::simple_lm::lm_solve(&x, &mut solver, &mut s, &to_the_optimum()).unwrap();
            let report = solver.gpu_report().unwrap();
            assert!(report.work == GpuWork::Loop && !solver.plan().unwrap().reduced && report.elimination.is_none(), "{}", label(&d));
            assert_eq!(report.f32_system, !wide, "{}, wide {wide}", label(&d));
        }
    }
}

/// The f32 twin: the 3D pose graph assembles on the device as on the CPU,
/// solves on every device to the f64 graph's optimum, and the solve writes
/// the re-centred rotations back into the model.
#[test]
fn an_f32_3d_pose_graph_assembles_and_solves_on_the_device_as_on_the_cpu() {
    use arael::simple_lm::SparseFaer;
    let what = "the f32 3d pose graph";
    f32_twin_assembles_and_solves(|| pose_graph3(40, 5), || pose_graph3_f32(40, 5), whole_options, what);
    for d in f32_devices() {
        let mut s = pose_graph3_f32(40, 5);
        let r = s.solve_with(&mut SparseFaer::<f32>::from_options(&whole_options(Some(&d))), &to_the_optimum()).unwrap();
        left_behind_costs(&mut s, &r, &format!("{what} {}", label(&d)));
    }
}

/// The 2D pose graph with guards on all three forms: a heading prior on
/// the pose itself guarded by the pose's own parameter, a position prior
/// through a ref guarded by the root's data, edges guarded by their own
/// data. A guard does not change during a solve (docs/MODEL.md), so the
/// device evaluates each once and gives the instances it drops no row.
#[arael::model]
#[arael(constraint(hb, guard = f64::from(self.th.value) > 3.063, { [(poseg.th - poseg.heading) * 0.5] }))]
#[derive(Clone)]
pub struct PoseG<T: Float> {
    pub pos: Param<vect2<T>>,
    pub th: Param<T>,
    pub heading: T,
    pub hb: SelfBlock<PoseG<T>, T>,
}

#[arael::model]
#[arael(constraint(p.hb, guard = root.use_prior, {
    [p.pos.x - priorg.pos.x, p.pos.y - priorg.pos.y, p.th - priorg.th]
}))]
#[derive(Clone)]
pub struct PriorG<T: Float> {
    #[arael(ref = root.poses)]
    pub p: Ref<PoseG<T>>,
    pub pos: vect2<T>,
    pub th: T,
}

#[arael::model]
#[arael(constraint(hb, guard = self.on, {
    let c = cos(a.th);
    let s = sin(a.th);
    let dx = b.pos.x - a.pos.x;
    let dy = b.pos.y - a.pos.y;
    [(c * dx + s * dy - edgeg.dx) * edgeg.w,
     (c * dy - s * dx - edgeg.dy) * edgeg.w,
     rad_diff(b.th - a.th, edgeg.dth) * edgeg.w * root.edge_scale]
}))]
#[derive(Clone)]
pub struct EdgeG<T: Float> {
    #[arael(ref = root.poses)]
    pub a: Ref<PoseG<T>>,
    #[arael(ref = root.poses)]
    pub b: Ref<PoseG<T>>,
    pub dx: T,
    pub dy: T,
    pub dth: T,
    pub w: T,
    pub on: bool,
    pub hb: CrossBlock<PoseG<T>, PoseG<T>, T>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct GraphG {
    pub poses: refs::Vec<PoseG<f64>>,
    pub edges: std::vec::Vec<EdgeG<f64>>,
    pub priors: std::vec::Vec<PriorG<f64>>,
    pub use_prior: bool,
    /// Read by every edge's body: one value in the root's record.
    pub edge_scale: f64,
}

#[arael::model]
#[arael(root, f32)]
#[derive(Clone)]
pub struct GraphGF {
    pub poses: refs::Vec<PoseG<f32>>,
    pub edges: std::vec::Vec<EdgeG<f32>>,
    pub priors: std::vec::Vec<PriorG<f32>>,
    pub use_prior: bool,
    pub edge_scale: f32,
}

type GraphGParts<T> = (refs::Vec<PoseG<T>>, std::vec::Vec<EdgeG<T>>, std::vec::Vec<PriorG<T>>);

fn guarded_graph(n: usize, seed: u64, use_prior: bool) -> GraphG {
    let (poses, edges, priors) = guarded_parts::<f64>(n, seed);
    GraphG { poses, edges, priors, use_prior, edge_scale: 0.8 }
}

fn guarded_graph_f32(n: usize, seed: u64, use_prior: bool) -> GraphGF {
    let (poses, edges, priors) = guarded_parts::<f32>(n, seed);
    GraphGF { poses, edges, priors, use_prior, edge_scale: 0.8 }
}

/// [`pose_graph`] with guards: the closures every tenth edge off, the
/// heading prior on the poses whose heading starts above 3.063 (half way
/// between two of the loop's headings, so no pose crosses it in a solve).
fn guarded_parts<T: Float>(n: usize, seed: u64) -> GraphGParts<T> {
    let (poses, edges, prior) = pose_graph::<T>(n, seed);
    let mut pg = refs::Vec::new();
    for p in poses.iter() {
        pg.push(PoseG { pos: p.pos.clone(), th: p.th.clone(), heading: p.th.value + T::from(0.01).unwrap(), hb: SelfBlock::new() });
    }
    let edges = edges
        .iter()
        .enumerate()
        .map(|(k, e)| EdgeG {
            a: pg.ref_at(e.a.index() as usize),
            b: pg.ref_at(e.b.index() as usize),
            dx: e.dx,
            dy: e.dy,
            dth: e.dth,
            w: e.w,
            on: k % 10 != 3,
            hb: CrossBlock::new(),
        })
        .collect();
    let priors = prior.iter().map(|q| PriorG { p: pg.ref_at(q.p.index() as usize), pos: q.pos, th: q.th }).collect();
    (pg, edges, priors)
}

/// Guards over a parameter, the root's data and an instance's data: the
/// device keeps the instances the CPU keeps, assembles as the CPU does and
/// solves to its optimum.
#[test]
fn guards_on_every_form_keep_on_the_device_what_they_keep_on_the_cpu() {
    use arael::__gpu::Wide;
    let s0 = guarded_graph(40, 3, true);
    let headed = s0.poses.iter().filter(|p| p.th.value > 3.063).count();
    assert!(headed > 0 && headed < 40, "some poses have the heading prior: {headed}");
    assert!(s0.edges.iter().any(|e| !e.on));
    // the heading in the pose's record, the edge scale once in the root's
    let shape = arael::__gpu::DeviceRoot::<f64>::device_shape(&s0);
    assert_eq!((shape.entity_data, shape.root_data), (vec![16], 16));
    for use_prior in [true, false] {
        if !checks_f64("guards on every form") {
            break;
        }
        let mut s = guarded_graph(40, 3, use_prior);
        assert_eq!(LmProblemInternals::<f64>::device_unsupported(&s), None);
        let mut x = Vec::new();
        s.serialize(&mut x);
        let x1 = perturbed(&x);
        for (wide, tol) in [(Wide::F64, 1e-12), (Wide::Df32, 1e-11)] {
            let chk = arael::__gpu::device_check(&mut s, &x, &x1, &device(), wide);
            assert!((chk.device_cost - chk.host_cost).abs() <= tol * chk.host_cost, "{use_prior} {wide:?}: {chk:?}");
            assert!(chk.grad_err < tol && chk.hess_err < tol, "{use_prior} {wide:?}: {chk:?}");
        }
    }
    let run = |gpu: Option<&GpuDevice>| {
        let mut s = guarded_graph(40, 3, true);
        let mut x = Vec::new();
        s.serialize(&mut x);
        let mut solver = arael::simple_lm::SparseFaer::<f64>::from_options(&whole_options(gpu));
        let cfg = arael::simple_lm::LmConfig::<f64> { max_iters: 50, ..Default::default() };
        let r = arael::simple_lm::lm_solve(&x, &mut solver, &mut s, &cfg).unwrap();
        assert_eq!(looped(solver.gpu_report()), gpu.is_some());
        r.end_cost
    };
    let cpu = run(None);
    for d in devices() {
        let device = run(Some(&d));
        assert!((device - cpu).abs() <= 1e-9 * cpu, "{}: {device} against the CPU's {cpu}", label(&d));
    }
}

/// The f32 twin: the guards keep on every device what they keep on the
/// CPU, with the root's prior on and off.
#[test]
fn f32_guards_on_every_form_keep_on_the_device_what_they_keep_on_the_cpu() {
    let s0 = guarded_graph_f32(40, 3, true);
    let headed = s0.poses.iter().filter(|p| p.th.value > 3.063).count();
    assert_eq!(headed, guarded_graph(40, 3, true).poses.iter().filter(|p| p.th.value > 3.063).count());
    checks_f32(&mut guarded_graph_f32(40, 3, false), 1e-5, 1e-4, "f32 guards, the prior off");
    f32_twin_assembles_and_solves(|| guarded_graph(40, 3, true), || guarded_graph_f32(40, 3, true), whole_options, "f32 guards");
}

/// An edge with two constraints on one cross block, the second with a guard
/// of its own, each row of other parameters of the two poses.
#[arael::model]
#[arael(constraint(hb, { [(b.pos.x - a.pos.x) * 0.5 + a.th * 0.3 - edgetwo.d, b.pos.y * 0.7 - a.th] }))]
#[arael(constraint(hb, guard = self.on, { [a.pos.x * 0.4 + b.th * 0.9 - edgetwo.d, a.pos.y * b.pos.x * 0.1 - b.th * 0.2] }))]
#[derive(Clone)]
pub struct EdgeTwo<T: Float> {
    #[arael(ref = root.poses)]
    pub a: Ref<Pose2D<T>>,
    #[arael(ref = root.poses)]
    pub b: Ref<Pose2D<T>>,
    pub d: T,
    pub on: bool,
    pub hb: CrossBlock<Pose2D<T>, Pose2D<T>, T>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct GraphTwo {
    pub poses: refs::Vec<Pose2D<f64>>,
    pub edges: std::vec::Vec<EdgeTwo<f64>>,
}

/// Edges both ways between the same two poses share their cross tile. A
/// constraint whose guard drops the first of them starts at one the other
/// way round, and its sums go to the same entries.
#[test]
fn edges_both_ways_assemble_when_a_guard_drops_the_first() {
    use arael::__gpu::Wide;
    if !checks_f64("edges both ways") {
        return;
    }
    let (poses, _, _) = pose_graph::<f64>(6, 3);
    for on in [[true, true, true], [false, true, true], [true, false, true], [false, false, true]] {
        let mut edges = std::vec::Vec::new();
        for (a, b) in [(0, 1), (1, 2), (4, 3), (2, 5)] {
            for (k, (a, b)) in [(a, b), (b, a), (a, b)].into_iter().enumerate() {
                edges.push(EdgeTwo { a: poses.ref_at(a), b: poses.ref_at(b), d: 0.1 * k as f64, on: on[k], hb: CrossBlock::new() });
            }
        }
        let mut s = GraphTwo { poses: poses.clone(), edges };
        let mut x = Vec::new();
        s.serialize(&mut x);
        let x1 = perturbed(&x);
        let chk = arael::__gpu::device_check(&mut s, &x, &x1, &device(), Wide::F64);
        assert!(chk.grad_err < 1e-12 && chk.hess_err < 1e-12, "{on:?}: {chk:?}");
    }
}

#[arael::model]
#[arael(root, f32)]
#[derive(Clone)]
pub struct GraphTwoF {
    pub poses: refs::Vec<Pose2D<f32>>,
    pub edges: std::vec::Vec<EdgeTwo<f32>>,
}

/// The f32 twin, on every device.
#[test]
fn f32_edges_both_ways_assemble_when_a_guard_drops_the_first() {
    let (poses, _, _) = pose_graph::<f32>(6, 3);
    for on in [[true, true, true], [false, true, true], [true, false, true], [false, false, true]] {
        let mut edges = std::vec::Vec::new();
        for (a, b) in [(0, 1), (1, 2), (4, 3), (2, 5)] {
            for (k, (a, b)) in [(a, b), (b, a), (a, b)].into_iter().enumerate() {
                edges.push(EdgeTwo { a: poses.ref_at(a), b: poses.ref_at(b), d: 0.1 * k as f32, on: on[k], hb: CrossBlock::new() });
            }
        }
        checks_f32(&mut GraphTwoF { poses: poses.clone(), edges }, 1e-5, 1e-4, &format!("f32 edges both ways, {on:?}"));
    }
}

/// The 2D pose graph with a robust loss on every form: a Cauchy heading
/// prior on the pose itself, a soft-L1 position prior through a ref at the
/// root's scale, Huber odometry and Tukey loop closures at their own
/// scales, and Geman-McClure observations of landmarks, nested in them
/// (`parent = lm`).
#[arael::model]
#[arael(constraint(hb, loss = |s| loss_cauchy(s, 0.04), { [(posel.th - posel.heading) * 2.0] }))]
#[derive(Clone)]
pub struct PoseL<T: Float> {
    pub pos: Param<vect2<T>>,
    pub th: Param<T>,
    pub heading: T,
    pub hb: SelfBlock<PoseL<T>, T>,
}

#[arael::model]
#[arael(constraint(p.hb, loss = |s| loss_soft_l1(s, root.prior_k2), {
    [p.pos.x - priorl.pos.x, p.pos.y - priorl.pos.y, p.th - priorl.th]
}))]
#[derive(Clone)]
pub struct PriorL<T: Float> {
    #[arael(ref = root.poses)]
    pub p: Ref<PoseL<T>>,
    pub pos: vect2<T>,
    pub th: T,
}

#[arael::model]
#[arael(constraint(hb, loss = |s| loss_huber(s, odol.k2), {
    let cs = cos(a.th);
    let sn = sin(a.th);
    let dx = b.pos.x - a.pos.x;
    let dy = b.pos.y - a.pos.y;
    [(cs * dx + sn * dy - odol.dx) * 10.0, (cs * dy - sn * dx - odol.dy) * 10.0, rad_diff(b.th - a.th, odol.dth) * 10.0]
}))]
#[derive(Clone)]
pub struct OdoL<T: Float> {
    #[arael(ref = root.poses)]
    pub a: Ref<PoseL<T>>,
    #[arael(ref = root.poses)]
    pub b: Ref<PoseL<T>>,
    pub dx: T,
    pub dy: T,
    pub dth: T,
    pub k2: T,
    pub hb: CrossBlock<PoseL<T>, PoseL<T>, T>,
}

#[arael::model]
#[arael(constraint(hb, loss = |s| loss_tukey(s, loopl.k2), {
    let cs = cos(a.th);
    let sn = sin(a.th);
    let dx = b.pos.x - a.pos.x;
    let dy = b.pos.y - a.pos.y;
    [(cs * dx + sn * dy - loopl.dx) * 10.0, (cs * dy - sn * dx - loopl.dy) * 10.0, rad_diff(b.th - a.th, loopl.dth) * 10.0]
}))]
#[derive(Clone)]
pub struct LoopL<T: Float> {
    #[arael(ref = root.poses)]
    pub a: Ref<PoseL<T>>,
    #[arael(ref = root.poses)]
    pub b: Ref<PoseL<T>>,
    pub dx: T,
    pub dy: T,
    pub dth: T,
    pub k2: T,
    pub hb: CrossBlock<PoseL<T>, PoseL<T>, T>,
}

#[arael::model]
#[derive(Clone)]
pub struct LmL<T: Float> {
    pub pos: Param<vect2<T>>,
    pub sights: std::vec::Vec<SightL<T>>,
    pub hb: SelfBlock<LmL<T>, T>,
}

#[arael::model]
#[arael(constraint(hb, parent = lm, loss = |s| loss_geman_mcclure(s, 1.0), {
    let cs = cos(pose.th);
    let sn = sin(pose.th);
    let dx = lm.pos.x - pose.pos.x;
    let dy = lm.pos.y - pose.pos.y;
    [(cs * dx + sn * dy - sightl.x) * 10.0, (cs * dy - sn * dx - sightl.y) * 10.0]
}))]
#[derive(Clone)]
pub struct SightL<T: Float> {
    #[arael(ref = root.poses)]
    pub pose: Ref<PoseL<T>>,
    pub x: T,
    pub y: T,
    pub hb: CrossBlock<LmL<T>, PoseL<T>, T>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct GraphL {
    pub poses: refs::Vec<PoseL<f64>>,
    pub landmarks: refs::Vec<LmL<f64>>,
    pub odometry: std::vec::Vec<OdoL<f64>>,
    pub loops: std::vec::Vec<LoopL<f64>>,
    pub priors: std::vec::Vec<PriorL<f64>>,
    pub prior_k2: f64,
}

#[arael::model]
#[arael(root, f32)]
#[derive(Clone)]
pub struct GraphLF {
    pub poses: refs::Vec<PoseL<f32>>,
    pub landmarks: refs::Vec<LmL<f32>>,
    pub odometry: std::vec::Vec<OdoL<f32>>,
    pub loops: std::vec::Vec<LoopL<f32>>,
    pub priors: std::vec::Vec<PriorL<f32>>,
    pub prior_k2: f32,
}

type GraphLParts<T> = (refs::Vec<PoseL<T>>, refs::Vec<LmL<T>>, std::vec::Vec<OdoL<T>>, std::vec::Vec<LoopL<T>>, std::vec::Vec<PriorL<T>>);

fn lossy_graph(n: usize, m: usize, seed: u64) -> GraphL {
    let (poses, landmarks, odometry, loops, priors) = lossy_parts::<f64>(n, m, seed);
    GraphL { poses, landmarks, odometry, loops, priors, prior_k2: 0.01 }
}

fn lossy_graph_f32(n: usize, m: usize, seed: u64) -> GraphLF {
    let (poses, landmarks, odometry, loops, priors) = lossy_parts::<f32>(n, m, seed);
    GraphLF { poses, landmarks, odometry, loops, priors, prior_k2: 0.01 }
}

/// [`pose_graph`] under losses: every third loop closure and the odometry
/// out of pose 7 metres off, far past their scales, as is every fourth
/// landmark's first sighting; the landmarks on a ring outside the poses',
/// each seen by the poses within a twelfth of a turn of it.
fn lossy_parts<T: Float>(n: usize, m: usize, seed: u64) -> GraphLParts<T> {
    let c = |v: f64| T::from(v).unwrap();
    let (poses, edges, prior) = pose_graph::<T>(n, seed);
    let mut rng = Lcg(seed + 1);
    let mut pl = refs::Vec::new();
    for p in poses.iter() {
        pl.push(PoseL { pos: p.pos.clone(), th: p.th.clone(), heading: p.th.value + c(0.01), hb: SelfBlock::new() });
    }
    let (mut odometry, mut loops) = (std::vec::Vec::new(), std::vec::Vec::new());
    for e in edges.iter() {
        let (a, b) = (e.a.index() as usize, e.b.index() as usize);
        if b == (a + 1) % n {
            let off = c(if a == 7 { 1.0 } else { 0.0 });
            odometry.push(OdoL { a: pl.ref_at(a), b: pl.ref_at(b), dx: e.dx + off, dy: e.dy, dth: e.dth, k2: c(0.25), hb: CrossBlock::new() });
        } else {
            let off = c(if loops.len() % 3 == 1 { 1.0 } else { 0.0 });
            loops.push(LoopL { a: pl.ref_at(a), b: pl.ref_at(b), dx: e.dx + off, dy: e.dy - off, dth: e.dth, k2: c(25.0), hb: CrossBlock::new() });
        }
    }
    let mut landmarks = refs::Vec::new();
    for j in 0..m {
        let a = 2.0 * std::f64::consts::PI * (j as f64 + 0.5) / m as f64;
        let l = (7.0 * a.cos(), 7.0 * a.sin());
        let mut sights = std::vec::Vec::new();
        for k in 0..n {
            let t = 2.0 * std::f64::consts::PI * k as f64 / n as f64;
            let turn = (t - a).rem_euclid(2.0 * std::f64::consts::PI);
            if turn.min(2.0 * std::f64::consts::PI - turn) > std::f64::consts::PI / 6.0 {
                continue;
            }
            let (x, y, th) = (5.0 * t.cos(), 5.0 * t.sin(), t + std::f64::consts::FRAC_PI_2);
            let (dx, dy) = (l.0 - x, l.1 - y);
            let off = if j % 4 == 0 && sights.is_empty() { 1.0 } else { 0.0 };
            sights.push(SightL {
                pose: pl.ref_at(k),
                x: c(th.cos() * dx + th.sin() * dy + 0.01 * rng.uniform() + off),
                y: c(th.cos() * dy - th.sin() * dx + 0.01 * rng.uniform()),
                hb: CrossBlock::new(),
            });
        }
        landmarks.push(LmL { pos: Param::new(vect2::new(c(l.0 + 0.1 * rng.uniform()), c(l.1 + 0.1 * rng.uniform()))), sights, hb: SelfBlock::new() });
    }
    let priors = prior.iter().map(|q| PriorL { p: pl.ref_at(q.p.index() as usize), pos: q.pos, th: q.th }).collect();
    (pl, landmarks, odometry, loops, priors)
}

/// Losses on every form, some residuals far in their tails (Tukey's weight
/// zero there): the device assembles as the CPU does and solves to its
/// optimum.
#[test]
fn losses_on_every_form_assemble_and_solve_on_the_device_as_on_the_cpu() {
    use arael::__gpu::Wide;
    let mut s = lossy_graph(40, 12, 3);
    assert!(s.landmarks.iter().all(|l| l.sights.len() >= 2));
    assert_eq!(LmProblemInternals::<f64>::device_unsupported(&s), None);
    let mut x = Vec::new();
    s.serialize(&mut x);
    let x1 = perturbed(&x);
    if checks_f64("losses on every form") {
        for (wide, tol) in [(Wide::F64, 1e-12), (Wide::Df32, 1e-11)] {
            let chk = arael::__gpu::device_check(&mut s, &x, &x1, &device(), wide);
            assert!((chk.device_cost - chk.host_cost).abs() <= tol * chk.host_cost, "{wide:?}: {chk:?}");
            assert!(chk.grad_err < tol && chk.hess_err < tol, "{wide:?}: {chk:?}");
        }
    }
    let run = |gpu: Option<&GpuDevice>| {
        let mut s = lossy_graph(40, 12, 3);
        let mut x = Vec::new();
        s.serialize(&mut x);
        let mut solver = arael::simple_lm::SparseFaer::<f64>::from_options(&whole_options(gpu));
        let cfg = arael::simple_lm::LmConfig::<f64> { max_iters: 50, ..Default::default() };
        let r = arael::simple_lm::lm_solve(&x, &mut solver, &mut s, &cfg).unwrap();
        assert_eq!(looped(solver.gpu_report()), gpu.is_some());
        s.deserialize(&r.x);
        let st: Vec<f64> = s.poses.iter().flat_map(|p| [p.pos.value.x, p.pos.value.y, p.th.value]).collect();
        (r.start_cost, r.end_cost, st)
    };
    let (start, cpu, cpu_state) = run(None);
    // the outliers keep about 38 of the cost: Tukey's c2 / 3 per closure,
    // Huber's 2 sqrt(k2 s) - k2, Geman-McClure's c2 s / (c2 + s)
    assert!(cpu < 40.0 && cpu < 0.6 * start, "the graph converges past its outliers: {start} to {cpu}");
    for d in devices() {
        let (_, device, st) = run(Some(&d));
        assert!((device - cpu).abs() <= 1e-9 * cpu, "{}: {device} against the CPU's {cpu}", label(&d));
        assert_close(&st, &cpu_state, 1e-7, &format!("{}: the solved poses", label(&d)));
    }
}

#[test]
fn f32_losses_on_every_form_assemble_and_solve_on_the_device_as_on_the_cpu() {
    f32_twin_assembles_and_solves(|| lossy_graph(40, 12, 3), || lossy_graph_f32(40, 12, 3), whole_options, "f32 losses on every form");
}

/// The bundle-adjustment observation under a Huber loss of two pixels.
#[arael::model]
#[arael(constraint(hb, loss = |s| loss_huber(s, obsr.k2), {
    let pc = cam.ea.rotation_matrix() * pt.pos + cam.t;
    let keep = -pc.z - obsr.zdrop;
    let px = -pc.x / pc.z;
    let py = -pc.y / pc.z;
    let r2 = px * px + py * py;
    let d = 1.0 + r2 * (cam.intr.y + cam.intr.z * r2);
    [branch(keep, with_wide(cam.intr.x * d * px - obsr.xy.x), 0.0),
     branch(keep, with_wide(cam.intr.x * d * py - obsr.xy.y), 0.0)]
}))]
#[derive(Clone)]
pub struct ObsR<T: Float> {
    #[arael(ref = root.cameras)]
    pub cam: Ref<Camera<T>>,
    #[arael(ref = root.points)]
    pub pt: Ref<Point<T>>,
    pub xy: vect2<T>,
    pub k2: T,
    pub zdrop: T,
    pub hb: CrossBlock<Camera<T>, Point<T>, T>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct SceneR {
    pub cameras: refs::Vec<Camera<f64>>,
    pub points: refs::Vec<Point<f64>>,
    pub observations: std::vec::Vec<ObsR<f64>>,
}

#[arael::model]
#[arael(root, f32)]
#[derive(Clone)]
pub struct SceneRF {
    pub cameras: refs::Vec<Camera<f32>>,
    pub points: refs::Vec<Point<f32>>,
    pub observations: std::vec::Vec<ObsR<f32>>,
}

type RobustParts<T> = (refs::Vec<Camera<T>>, refs::Vec<Point<T>>, std::vec::Vec<ObsR<T>>);

/// [`consistent_scene`] under the Huber loss: every fifth observation
/// thirty pixels off, camera 4's of these dropped by their depth guard (the
/// loss skipped with the rows). The cutoffs are out of any point's reach: one
/// among the depths makes the cost discontinuous, and solves end on it.
fn robust_scene<T: Float>() -> RobustParts<T> {
    let (cameras, points, observations) = consistent_scene::<T>();
    let observations = observations
        .into_iter()
        .enumerate()
        .map(|(k, o)| {
            let outlier = k % 5 == 2;
            let off = T::from(if outlier { 30.0 } else { 0.0 }).unwrap();
            let zdrop = T::from(if outlier && o.cam.index() == 4 { 1e30 } else { -1e30 }).unwrap();
            ObsR { cam: o.cam, pt: o.pt, xy: vect2::new(o.xy.x + off, o.xy.y), k2: T::from(4.0).unwrap(), zdrop, hb: CrossBlock::new() }
        })
        .collect();
    (cameras, points, observations)
}

/// A loss behind a guard of the body (the depth's `branch`): the device
/// assembles as the CPU does in f64 and f32, and solves to its optimum.
#[test]
fn a_robust_bundle_adjustment_assembles_and_solves_on_the_device_as_on_the_cpu() {
    use arael::__gpu::Wide;
    let (_, _, observations) = robust_scene::<f64>();
    let dropped = observations.iter().filter(|o| o.zdrop > 0.0).count();
    let of_camera_4 = observations.iter().filter(|o| o.cam.index() == 4).count();
    assert!(0 < dropped && dropped < of_camera_4, "camera 4 drops {dropped} of its {of_camera_4} observations");
    if checks_f64("the robust bundle adjustment") {
        for (wide, tol) in [(Wide::F64, 1e-12), (Wide::Df32, 1e-11)] {
            let (cameras, points, observations) = robust_scene::<f64>();
            let mut s = SceneR { cameras, points, observations };
            assert_eq!(LmProblemInternals::<f64>::device_unsupported(&s), None);
            let mut x = Vec::new();
            s.serialize(&mut x);
            let x1 = perturbed(&x);
            let chk = arael::__gpu::device_check(&mut s, &x, &x1, &device(), wide);
            assert!((chk.device_cost - chk.host_cost).abs() <= tol * chk.host_cost, "{wide:?}: {chk:?}");
            assert!(chk.grad_err < tol && chk.hess_err < tol, "{wide:?}: {chk:?}");
        }
    }
    let (cameras, points, observations) = robust_scene::<f32>();
    checks_f32(&mut SceneRF { cameras, points, observations }, 1e-5, 1e-4, "the f32 robust bundle adjustment");
    let run = |gpu: Option<&GpuDevice>| {
        let (cameras, points, observations) = robust_scene::<f64>();
        let mut s = SceneR { cameras, points, observations };
        let mut x = Vec::new();
        s.serialize(&mut x);
        let mut solver = arael::simple_lm::SparseFaer::<f64>::from_options(&options(gpu, true));
        let cfg = arael::simple_lm::LmConfig::<f64> { max_iters: 50, ..Default::default() };
        let r = arael::simple_lm::lm_solve(&x, &mut solver, &mut s, &cfg).unwrap();
        assert_eq!(looped(solver.gpu_report()), gpu.is_some());
        (r.start_cost, r.end_cost)
    };
    let (start, cpu) = run(None);
    // most of the cost is the outliers', which no solve removes
    assert!(cpu < 0.75 * start, "the scene converges past its outliers: {start} to {cpu}");
    for d in devices() {
        let (_, device) = run(Some(&d));
        assert!((device - cpu).abs() <= 1e-9 * cpu, "{}: {device} against the CPU's {cpu}", label(&d));
    }
}

/// The f32 twin: the robust scene solves on every device to the f64
/// scene's optimum, to the CPU's f32 route's 1e-3.
#[test]
fn an_f32_robust_bundle_adjustment_solves_on_the_device_to_the_optimum() {
    let (cameras, points, observations) = robust_scene::<f64>();
    let optimum = optimum_of(SceneR { cameras, points, observations }, &options(None, true));
    let make = || {
        let (cameras, points, observations) = robust_scene::<f32>();
        SceneRF { cameras, points, observations }
    };
    f32_solves_reach(make, |gpu| options(gpu, true), optimum, 1e-3, "the f32 robust bundle adjustment");
}

/// One row, `v * d`, `v` a parameter held at 1: the residual is the datum.
#[arael::model]
#[arael(constraint(hb, { [cterm.v * cterm.d] }))]
#[derive(Clone)]
pub struct CTerm<T: Float> {
    pub v: Param<T>,
    pub d: T,
    pub hb: SelfBlock<CTerm<T>, T>,
}

#[arael::model]
#[arael(root, f32)]
pub struct CostPlainF32 {
    pub terms: refs::Vec<CTerm<f32>>,
}

#[arael::model]
#[arael(root, f32, cost_kahan)]
pub struct CostKahanF32 {
    pub terms: refs::Vec<CTerm<f32>>,
}

#[arael::model]
#[arael(root, f32, cost_f64)]
pub struct CostWideF32 {
    pub terms: refs::Vec<CTerm<f32>>,
}

#[arael::model]
#[arael(root, f32, wide_sums)]
pub struct WideSumsF32 {
    pub terms: refs::Vec<CTerm<f32>>,
}

/// 200k rows of data `m / 2^24`, `m` below 2^24 spread over its range:
/// f32 holds each exactly and the wide scalar its square; the exact sum of
/// the squares, formed in integers.
fn cost_terms() -> (refs::Vec<CTerm<f32>>, f64) {
    const N: u64 = 200_000;
    let scale = 16_777_216.0f64;
    let m = |i: u64| (i.wrapping_mul(2_654_435_761) % (1 << 24)) + 1;
    let mut v = refs::Vec::new();
    for i in 0..N {
        v.push(CTerm { v: Param::new(1.0f32), d: (m(i) as f64 / scale) as f32, hb: SelfBlock::new() });
    }
    let exact: u128 = (0..N).map(|i| (m(i) as u128) * (m(i) as u128)).sum();
    (v, exact as f64 / (scale * scale))
}

/// The device sums an f32 root's cost as the CPU's f32 route does: in f32
/// (`cost_kahan` too: the device's sums are trees), and with `cost_f64` or
/// `wide_sums` in the wide scalar, there to the exact sum. The generated source says
/// which.
#[test]
fn an_f32_root_s_cost_sums_on_the_device_as_its_keywords_say() {
    fn cost_of<P: LmProblemInternals<f32> + RootProblem<f32>>(s: &mut P, wide: arael::__gpu::Wide) -> arael::__gpu::DeviceCheck {
        let mut x = Vec::new();
        s.serialize(&mut x);
        arael::__gpu::device_check(s, &x, &x, &device(), wide)
    }
    let source = |s: &dyn LmProblemInternals<f32>| s.device_root().unwrap().device_cpp();
    let (terms, exact) = cost_terms();
    let mut plain = CostPlainF32 { terms: terms.clone() };
    let mut kahan = CostKahanF32 { terms: terms.clone() };
    let mut wide_cost = CostWideF32 { terms: terms.clone() };
    let mut wide_sums = WideSumsF32 { terms };
    assert!(source(&plain).contains("typedef V CACC;") && source(&kahan).contains("typedef V CACC;"));
    assert!(source(&wide_cost).contains("typedef W CACC;") && source(&wide_sums).contains("typedef W CACC;"));
    for wide in check_wides() {
        for (what, c) in [("plain", cost_of(&mut plain, wide).device_cost), ("cost_kahan", cost_of(&mut kahan, wide).device_cost)] {
            assert_eq!(c as f32 as f64, c, "{what} {wide:?}: an f32 sum");
            assert!((c - exact).abs() <= 2e-6 * exact, "{what} {wide:?}: {c} against the exact {exact}");
        }
        let tol = if wide == arael::__gpu::Wide::F64 { 1e-13 } else { 1e-11 };
        for (what, chk) in [("cost_f64", cost_of(&mut wide_cost, wide)), ("wide_sums", cost_of(&mut wide_sums, wide))] {
            assert!((chk.device_cost - exact).abs() <= tol * exact, "{what} {wide:?}: {} against the exact {exact}", chk.device_cost);
            // the CPU's f64 sum rounded to f32
            assert!((chk.device_cost - chk.host_cost).abs() <= 0.5 * f32::EPSILON as f64 * exact, "{what} {wide:?}: {chk:?}");
        }
    }
}

/// A point held near where it was seen.
#[arael::model]
#[arael(constraint(hb, { [(ptm.pos.x - ptm.prior.x) * 0.1, (ptm.pos.y - ptm.prior.y) * 0.1] }))]
#[derive(Clone)]
pub struct PtM<T: Float> {
    pub pos: Param<vect2<T>>,
    pub prior: vect2<T>,
    pub hb: SelfBlock<PtM<T>, T>,
}

/// A line `n . p = d`, its normal held near unit length.
#[arael::model]
#[arael(constraint(hb, { [(lnm.n.x * lnm.n.x + lnm.n.y * lnm.n.y - 1.0) * 10.0] }))]
#[derive(Clone)]
pub struct LnM<T: Float> {
    pub n: Param<vect2<T>>,
    pub d: Param<T>,
    pub hb: SelfBlock<LnM<T>, T>,
}

/// A segment of a line: the midpoint of `a` and `b` on the line, `b - a`
/// along it at length `len`. Three entities, a cross block per pair.
#[arael::model]
#[arael(constraint([hb_la, hb_lb, hb_ab], guard = self.on, loss = |s| loss_cauchy(s, 4.0), {
    let mx = (a.pos.x + b.pos.x) * 0.5;
    let my = (a.pos.y + b.pos.y) * 0.5;
    let dx = b.pos.x - a.pos.x;
    let dy = b.pos.y - a.pos.y;
    [(ln.n.x * mx + ln.n.y * my - ln.d) * mid.w,
     (sqrt(dx * dx + dy * dy) - mid.len) * mid.w,
     (ln.n.x * dx + ln.n.y * dy) * mid.w]
}))]
#[derive(Clone)]
pub struct Mid<T: Float> {
    #[arael(ref = root.lines)]
    pub ln: Ref<LnM<T>>,
    #[arael(ref = root.points)]
    pub a: Ref<PtM<T>>,
    #[arael(ref = root.points)]
    pub b: Ref<PtM<T>>,
    pub len: T,
    pub w: T,
    pub on: bool,
    #[arael(cross = (ln, a))]
    pub hb_la: CrossBlock<LnM<T>, PtM<T>, T>,
    #[arael(cross = (ln, b))]
    pub hb_lb: CrossBlock<LnM<T>, PtM<T>, T>,
    #[arael(cross = (a, b))]
    pub hb_ab: CrossBlock<PtM<T>, PtM<T>, T>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct MidWorld {
    pub lines: refs::Vec<LnM<f64>>,
    pub points: refs::Vec<PtM<f64>>,
    pub mids: std::vec::Vec<Mid<f64>>,
}

#[arael::model]
#[arael(root, f32)]
#[derive(Clone)]
pub struct MidWorldF {
    pub lines: refs::Vec<LnM<f32>>,
    pub points: refs::Vec<PtM<f32>>,
    pub mids: std::vec::Vec<Mid<f32>>,
}

fn mid_world(seed: u64) -> MidWorld {
    let (lines, points, mids) = mid_parts::<f64>(seed);
    MidWorld { lines, points, mids }
}

fn mid_world_f32(seed: u64) -> MidWorldF {
    let (lines, points, mids) = mid_parts::<f32>(seed);
    MidWorldF { lines, points, mids }
}

/// Five lines with six segments each; every third segment the one before
/// it with its points swapped (a pair of points on one cross tile both
/// ways round), every seventh guarded off, one point fixed; the points and
/// lines moved off the truth.
fn mid_parts<T: Float>(seed: u64) -> (refs::Vec<LnM<T>>, refs::Vec<PtM<T>>, std::vec::Vec<Mid<T>>) {
    let f = |v: f64| T::from(v).unwrap();
    let mut rng = Lcg(seed);
    let mut lines = refs::Vec::new();
    let mut points = refs::Vec::new();
    let mut mids = std::vec::Vec::new();
    for l in 0..5 {
        let th = 0.6 * l as f64 + 0.2;
        let (n, t) = ((th.cos(), th.sin()), (-th.sin(), th.cos()));
        let d = 1.0 + l as f64;
        let line = lines.push(LnM {
            n: Param::new(vect2::new(f(n.0 + 0.05 * rng.uniform()), f(n.1 + 0.05 * rng.uniform()))),
            d: Param::new(f(d + 0.05 * rng.uniform())),
            hb: SelfBlock::new(),
        });
        for k in 0..6 {
            let (a, b, len) = if k % 3 == 2 {
                let prev: &Mid<T> = mids.last().unwrap();
                (prev.b, prev.a, prev.len)
            } else {
                let s = k as f64 - 2.5;
                let len = 1.0 + 0.1 * k as f64;
                let c = (n.0 * d + t.0 * s, n.1 * d + t.1 * s);
                let mut pt = |sign: f64, rng: &mut Lcg| {
                    let p = vect2::new(f(c.0 + sign * t.0 * len / 2.0 + 0.05 * rng.uniform()), f(c.1 + sign * t.1 * len / 2.0 + 0.05 * rng.uniform()));
                    let pos = if points.len() == 3 { Param::fixed(p) } else { Param::new(p) };
                    points.push(PtM { pos, prior: p, hb: SelfBlock::new() })
                };
                (pt(-1.0, &mut rng), pt(1.0, &mut rng), f(len))
            };
            let on = mids.len() % 7 != 4;
            mids.push(Mid { ln: line, a, b, len, w: f(3.0), on, hb_la: CrossBlock::new(), hb_lb: CrossBlock::new(), hb_ab: CrossBlock::new() });
        }
    }
    (lines, points, mids)
}

/// A constraint of three entities with a cross block per pair (a guard, a
/// loss): one side per entity, one reducer per pair, the device assembles
/// as the CPU does and solves to its optimum.
#[test]
fn a_multi_cross_constraint_assembles_and_solves_on_the_device_as_on_the_cpu() {
    use arael::__gpu::Wide;
    let mut s = mid_world(5);
    assert!(s.mids.iter().any(|m| !m.on));
    assert_eq!(LmProblemInternals::<f64>::device_unsupported(&s), None);
    let shape = arael::__gpu::DeviceRoot::<f64>::device_shape(&s);
    let mid = shape.constraints.iter().find(|k| k.sides.len() == 3).expect("the segment's three sides");
    assert_eq!(mid.pairs.len(), 3);
    assert_eq!(mid.sides[1], mid.sides[2], "both points in one entity table");
    let mut x = Vec::new();
    s.serialize(&mut x);
    let x1 = perturbed(&x);
    if checks_f64("the multi cross constraint") {
        for (wide, tol) in [(Wide::F64, 1e-12), (Wide::Df32, 1e-11)] {
            let chk = arael::__gpu::device_check(&mut s, &x, &x1, &device(), wide);
            assert!((chk.device_cost - chk.host_cost).abs() <= tol * chk.host_cost, "{wide:?}: {chk:?}");
            assert!(chk.grad_err < tol && chk.hess_err < tol, "{wide:?}: {chk:?}");
        }
    }
    let run = |gpu: Option<&GpuDevice>| {
        let mut s = mid_world(5);
        let mut x = Vec::new();
        s.serialize(&mut x);
        let mut solver = arael::simple_lm::SparseFaer::<f64>::from_options(&whole_options(gpu));
        let cfg = arael::simple_lm::LmConfig::<f64> { max_iters: 50, ..Default::default() };
        let r = arael::simple_lm::lm_solve(&x, &mut solver, &mut s, &cfg).unwrap();
        assert_eq!(looped(solver.gpu_report()), gpu.is_some());
        (r.start_cost, r.end_cost, r.x.iter().copied().collect::<Vec<f64>>())
    };
    let (start, cpu, cpu_x) = run(None);
    assert!(cpu < 0.05 * start, "the segments converge: {start} to {cpu}");
    for d in devices() {
        let (_, device, dx) = run(Some(&d));
        assert!((device - cpu).abs() <= 1e-9 * cpu, "{}: {device} against the CPU's {cpu}", label(&d));
        assert_close(&dx, &cpu_x, 1e-7, &format!("{}: the solved parameters", label(&d)));
    }
}

#[test]
fn an_f32_multi_cross_constraint_assembles_and_solves_on_the_device_as_on_the_cpu() {
    f32_twin_assembles_and_solves(|| mid_world(5), || mid_world_f32(5), whole_options, "the f32 multi cross constraint");
}

/// A node of the shared cross tile tests, held near where it was seen.
#[arael::model]
#[arael(constraint(hb, { [(nodep.x - nodep.px) * 0.3, (nodep.y - nodep.py) * 0.3] }))]
#[derive(Clone)]
pub struct NodeP<T: Float> {
    pub x: Param<T>,
    pub y: Param<T>,
    pub px: T,
    pub py: T,
    pub hb: SelfBlock<NodeP<T>, T>,
}

/// A link like [`ShLink`] whose rows mix its ends' coordinates (b's x with
/// a's y, b's y with a's x): its cross tile has entries off the diagonal,
/// so a pair of the opposite order sums its products transposed.
#[arael::model]
#[arael(constraint(parent.hb, guard = self.on, {
    [(b.x - a.y - mxlink.dx) * mxlink.w, (b.y - 2.0 * a.x - mxlink.dy) * mxlink.w]
}))]
#[derive(Clone)]
pub struct MxLink<T: Float> {
    #[arael(ref = root.nodes)]
    pub a: Ref<NodeP<T>>,
    #[arael(ref = root.nodes)]
    pub b: Ref<NodeP<T>>,
    pub dx: T,
    pub dy: T,
    pub w: T,
    pub on: bool,
}

#[arael::model]
#[derive(Clone)]
pub struct MxPair<T: Float> {
    pub links: std::vec::Vec<MxLink<T>>,
    pub hb: CrossBlock<NodeP<T>, NodeP<T>, T>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct MxNet {
    pub nodes: refs::Vec<NodeP<f64>>,
    pub pairs: std::vec::Vec<MxPair<f64>>,
}

#[arael::model]
#[arael(root, f32)]
#[derive(Clone)]
pub struct MxNetF {
    pub nodes: refs::Vec<NodeP<f32>>,
    pub pairs: std::vec::Vec<MxPair<f32>>,
}

/// A link with refs of its own, written into its parent's cross block: one
/// tile for every link the parent holds.
#[arael::model]
#[arael(constraint(parent.hb, guard = self.on, {
    [(b.x - a.x - shlink.dx) * shlink.w, (b.y - a.y - shlink.dy) * shlink.w]
}))]
#[derive(Clone)]
pub struct ShLink<T: Float> {
    #[arael(ref = root.nodes)]
    pub a: Ref<NodeP<T>>,
    #[arael(ref = root.nodes)]
    pub b: Ref<NodeP<T>>,
    pub dx: T,
    pub dy: T,
    pub w: T,
    pub on: bool,
}

#[arael::model]
#[derive(Clone)]
pub struct ShPair<T: Float> {
    pub links: std::vec::Vec<ShLink<T>>,
    pub hb: CrossBlock<NodeP<T>, NodeP<T>, T>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct ShNet {
    pub nodes: refs::Vec<NodeP<f64>>,
    pub pairs: std::vec::Vec<ShPair<f64>>,
}

#[arael::model]
#[arael(root, f32)]
#[derive(Clone)]
pub struct ShNetF {
    pub nodes: refs::Vec<NodeP<f32>>,
    pub pairs: std::vec::Vec<ShPair<f32>>,
}

/// A link of no refs: its parent's refs are its entities, its parent's
/// cross block its tile, its parent's gain a factor.
#[arael::model]
#[arael(constraint(parent.hb, guard = self.on, {
    [(parent.b.x - parent.a.x - prlink.dx) * prlink.w * parent.gain,
     (parent.b.y - parent.a.y - prlink.dy) * prlink.w * parent.gain]
}))]
#[derive(Clone)]
pub struct PrLink<T: Float> {
    pub dx: T,
    pub dy: T,
    pub w: T,
    pub on: bool,
}

#[arael::model]
#[derive(Clone)]
pub struct PrPair<T: Float> {
    #[arael(ref = root.nodes)]
    pub a: Ref<NodeP<T>>,
    #[arael(ref = root.nodes)]
    pub b: Ref<NodeP<T>>,
    pub gain: T,
    pub links: std::vec::Vec<PrLink<T>>,
    pub hb: CrossBlock<NodeP<T>, NodeP<T>, T>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct PrNet {
    pub nodes: refs::Vec<NodeP<f64>>,
    pub pairs: std::vec::Vec<PrPair<f64>>,
}

#[arael::model]
#[arael(root, f32)]
#[derive(Clone)]
pub struct PrNetF {
    pub nodes: refs::Vec<NodeP<f32>>,
    pub pairs: std::vec::Vec<PrPair<f32>>,
}

/// A link with refs and a cross block of its own, held below the root.
#[arael::model]
#[arael(constraint(hb, guard = self.on, {
    [(b.x - a.x - ownlink.dx) * ownlink.w, (b.y - a.y - ownlink.dy) * ownlink.w]
}))]
#[derive(Clone)]
pub struct OwnLink<T: Float> {
    #[arael(ref = root.nodes)]
    pub a: Ref<NodeP<T>>,
    #[arael(ref = root.nodes)]
    pub b: Ref<NodeP<T>>,
    pub dx: T,
    pub dy: T,
    pub w: T,
    pub on: bool,
    pub hb: CrossBlock<NodeP<T>, NodeP<T>, T>,
}

#[arael::model]
#[derive(Clone)]
pub struct OwnPair<T: Float> {
    pub links: std::vec::Vec<OwnLink<T>>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct OwnNet {
    pub nodes: refs::Vec<NodeP<f64>>,
    pub pairs: std::vec::Vec<OwnPair<f64>>,
}

#[arael::model]
#[arael(root, f32)]
#[derive(Clone)]
pub struct OwnNetF {
    pub nodes: refs::Vec<NodeP<f32>>,
    pub pairs: std::vec::Vec<OwnPair<f32>>,
}

/// One table for both nets: per pair its nodes, its gain and its links
/// (dx, dy, w, on).
type NetPairs = Vec<((usize, usize), f64, Vec<(f64, f64, f64, bool)>)>;

/// Twelve nodes on a grid, moved off it; pairs of them with one to four
/// links each (the measurements the truth plus noise, every fifth link
/// guarded off), two pairs joining the same nodes in opposite orders, one
/// pair joining a node to itself, one pair with no links.
fn net_data(seed: u64) -> (Vec<(f64, f64)>, NetPairs) {
    net_data_of(seed, 1)
}

/// [`net_data`] with `per` times the links under each pair.
fn net_data_of(seed: u64, per: usize) -> (Vec<(f64, f64)>, NetPairs) {
    let mut rng = Lcg(seed);
    let truth: Vec<(f64, f64)> = (0..12).map(|i| ((i % 4) as f64, (i / 4) as f64)).collect();
    let nodes = truth.iter().map(|&(x, y)| (x + 0.1 * rng.uniform(), y + 0.1 * rng.uniform())).collect();
    let mut ends: Vec<(usize, usize)> = (0..16).map(|k| (k % 12, (k * 5 + 3) % 12)).filter(|(i, j)| i != j).collect();
    ends.extend([(1, 2), (2, 1), (5, 5), (0, 1)]);
    let mut n = 0;
    let pairs = ends
        .iter()
        .enumerate()
        .map(|(k, &(i, j))| {
            let count = if k + 1 == ends.len() { 0 } else { per * (1 + k % 4) };
            let links = (0..count)
                .map(|m| {
                    n += 1;
                    let (dx, dy) = (truth[j].0 - truth[i].0, truth[j].1 - truth[i].1);
                    (dx + 0.01 * rng.uniform(), dy + 0.01 * rng.uniform(), 1.0 + 0.2 * m as f64, n % 5 != 3)
                })
                .collect();
            ((i, j), 0.5 + 0.1 * k as f64, links)
        })
        .collect();
    (nodes, pairs)
}

fn net_nodes<T: Float>(nodes: &[(f64, f64)]) -> refs::Vec<NodeP<T>> {
    let mut v = refs::Vec::new();
    for &(x, y) in nodes {
        let (x, y) = (T::from(x).unwrap(), T::from(y).unwrap());
        v.push(NodeP { x: Param::new(x), y: Param::new(y), px: x, py: y, hb: SelfBlock::new() });
    }
    v
}

fn shared_parts<T: Float>(seed: u64) -> (refs::Vec<NodeP<T>>, std::vec::Vec<ShPair<T>>) {
    shared_parts_of(seed, 1)
}

fn shared_parts_of<T: Float>(seed: u64, per: usize) -> (refs::Vec<NodeP<T>>, std::vec::Vec<ShPair<T>>) {
    let f = |v: f64| T::from(v).unwrap();
    let (nodes, pairs) = net_data_of(seed, per);
    let nodes = net_nodes::<T>(&nodes);
    let pairs = pairs
        .into_iter()
        .map(|((i, j), _, links)| ShPair {
            links: links.into_iter().map(|(dx, dy, w, on)| ShLink { a: nodes.ref_at(i), b: nodes.ref_at(j), dx: f(dx), dy: f(dy), w: f(w), on }).collect(),
            hb: CrossBlock::new(),
        })
        .collect();
    (nodes, pairs)
}

fn shared_net(seed: u64) -> ShNet {
    let (nodes, pairs) = shared_parts(seed);
    ShNet { nodes, pairs }
}

fn shared_net_f32(seed: u64) -> ShNetF {
    let (nodes, pairs) = shared_parts(seed);
    ShNetF { nodes, pairs }
}

fn parent_ref_parts<T: Float>(seed: u64) -> (refs::Vec<NodeP<T>>, std::vec::Vec<PrPair<T>>) {
    parent_ref_parts_of(seed, 1)
}

/// [`net_data_of`]'s nodes and pairs, the links mixing their ends'
/// coordinates ([`MxLink`]).
fn mixed_parts_of<T: Float>(seed: u64, per: usize) -> (refs::Vec<NodeP<T>>, std::vec::Vec<MxPair<T>>) {
    let f = |v: f64| T::from(v).unwrap();
    let (nodes, pairs) = net_data_of(seed, per);
    let nodes = net_nodes::<T>(&nodes);
    let pairs = pairs
        .into_iter()
        .map(|((i, j), _, links)| MxPair {
            links: links.into_iter().map(|(dx, dy, w, on)| MxLink { a: nodes.ref_at(i), b: nodes.ref_at(j), dx: f(dx), dy: f(dy), w: f(w), on }).collect(),
            hb: CrossBlock::new(),
        })
        .collect();
    (nodes, pairs)
}

fn parent_ref_parts_of<T: Float>(seed: u64, per: usize) -> (refs::Vec<NodeP<T>>, std::vec::Vec<PrPair<T>>) {
    let f = |v: f64| T::from(v).unwrap();
    let (nodes, pairs) = net_data_of(seed, per);
    let nodes = net_nodes::<T>(&nodes);
    let pairs = pairs
        .into_iter()
        .map(|((i, j), gain, links)| PrPair {
            a: nodes.ref_at(i),
            b: nodes.ref_at(j),
            gain: f(gain),
            links: links.into_iter().map(|(dx, dy, w, on)| PrLink { dx: f(dx), dy: f(dy), w: f(w), on }).collect(),
            hb: CrossBlock::new(),
        })
        .collect();
    (nodes, pairs)
}

fn parent_ref_net(seed: u64) -> PrNet {
    let (nodes, pairs) = parent_ref_parts(seed);
    PrNet { nodes, pairs }
}

fn parent_ref_net_f32(seed: u64) -> PrNetF {
    let (nodes, pairs) = parent_ref_parts(seed);
    PrNetF { nodes, pairs }
}

fn own_block_parts<T: Float>(seed: u64) -> (refs::Vec<NodeP<T>>, std::vec::Vec<OwnPair<T>>) {
    let f = |v: f64| T::from(v).unwrap();
    let (nodes, pairs) = net_data(seed);
    let nodes = net_nodes::<T>(&nodes);
    let pairs = pairs
        .into_iter()
        .map(|((i, j), _, links)| OwnPair {
            links: links
                .into_iter()
                .map(|(dx, dy, w, on)| OwnLink { a: nodes.ref_at(i), b: nodes.ref_at(j), dx: f(dx), dy: f(dy), w: f(w), on, hb: CrossBlock::new() })
                .collect(),
        })
        .collect();
    (nodes, pairs)
}

fn own_block_net(seed: u64) -> OwnNet {
    let (nodes, pairs) = own_block_parts(seed);
    OwnNet { nodes, pairs }
}

fn own_block_net_f32(seed: u64) -> OwnNetF {
    let (nodes, pairs) = own_block_parts(seed);
    OwnNetF { nodes, pairs }
}

/// `make`'s model assembles on the device as on the CPU in both wide
/// scalars, and its whole-system solve on every device reaches the CPU's
/// optimum.
fn assembles_and_solves_as_on_the_cpu<P: LmProblemInternals<f64> + RootProblem<f64>>(make: impl Fn() -> P, what: &str) {
    use arael::__gpu::Wide;
    let mut s = make();
    assert_eq!(LmProblemInternals::<f64>::device_unsupported(&s), None, "{what}");
    let mut x = Vec::new();
    s.serialize(&mut x);
    let x1 = perturbed(&x);
    if checks_f64(what) {
        for (wide, tol) in [(Wide::F64, 1e-12), (Wide::Df32, 1e-11)] {
            let chk = arael::__gpu::device_check(&mut s, &x, &x1, &device(), wide);
            assert!((chk.device_cost - chk.host_cost).abs() <= tol * chk.host_cost, "{what} {wide:?}: {chk:?}");
            assert!(chk.grad_err < tol && chk.hess_err < tol, "{what} {wide:?}: {chk:?}");
        }
    }
    let run = |gpu: Option<&GpuDevice>| {
        let mut s = make();
        let mut x = Vec::new();
        s.serialize(&mut x);
        let mut solver = arael::simple_lm::SparseFaer::<f64>::from_options(&whole_options(gpu));
        let cfg = arael::simple_lm::LmConfig::<f64> { max_iters: 50, ..Default::default() };
        let r = arael::simple_lm::lm_solve(&x, &mut solver, &mut s, &cfg).unwrap();
        assert_eq!(looped(solver.gpu_report()), gpu.is_some(), "{what}");
        (r.start_cost, r.end_cost, r.x.to_vec())
    };
    let (start, cpu, cpu_x) = run(None);
    assert!(cpu < 0.05 * start, "{what} converges: {start} to {cpu}");
    for d in devices() {
        let (_, device, dx) = run(Some(&d));
        // relative to the optimum's cost, or to the start's where the
        // optimum's is rounding of zero
        assert!((device - cpu).abs() <= 1e-9 * cpu + 1e-15 * start, "{what} {}: {device} against the CPU's {cpu}", label(&d));
        assert_close(&dx, &cpu_x, 1e-7, &format!("{what} {}: the solved parameters", label(&d)));
    }
}

/// Links writing into their parent's cross block, with refs of their own
/// and with their parent's: every link under a parent sums into one tile,
/// two parents of opposite orders into one tile of H, a node joined to
/// itself into its own tile.
#[test]
fn parent_owned_cross_blocks_assemble_and_solve_on_the_device_as_on_the_cpu() {
    assembles_and_solves_as_on_the_cpu(|| shared_net(9), "own refs");
    assembles_and_solves_as_on_the_cpu(|| parent_ref_net(9), "parent refs");
}

#[test]
fn f32_parent_owned_cross_blocks_assemble_and_solve_on_the_device_as_on_the_cpu() {
    f32_twin_assembles_and_solves(|| shared_net(9), || shared_net_f32(9), whole_options, "f32 own refs");
    f32_twin_assembles_and_solves(|| parent_ref_net(9), || parent_ref_net_f32(9), whole_options, "f32 parent refs");
}

/// The links under a parent multiplied by 100: more than `HEAVY_SIDE`
/// instances a cross slot, so the parents' tiles take a warp per tile and
/// chunk of entries (`reduce_cross_warp`), over pairs in opposite orders and
/// a node joined to itself as well.
const MANY_LINKS: usize = 100;

#[test]
fn parent_owned_cross_blocks_of_many_links_assemble_and_solve_on_the_device_as_on_the_cpu() {
    let (_, pairs) = net_data_of(9, MANY_LINKS);
    let links: usize = pairs.iter().map(|p| p.2.len()).sum();
    assert!(links >= arael::__gpu::HEAVY_SIDE * pairs.len(), "{links} links over {} pairs", pairs.len());
    let shared = || {
        let (nodes, pairs) = shared_parts_of(9, MANY_LINKS);
        ShNet { nodes, pairs }
    };
    let parent_refs = || {
        let (nodes, pairs) = parent_ref_parts_of(9, MANY_LINKS);
        PrNet { nodes, pairs }
    };
    assembles_and_solves_as_on_the_cpu(shared, "own refs, many links");
    assembles_and_solves_as_on_the_cpu(parent_refs, "parent refs, many links");
    // the parents' tiles sum in parts (k_cross_parts) in device_check's
    // form of the most parts, reversed pairs and a node joined to itself
    // among them
    splits_a_pair(shared(), "own refs, many links");
    splits_a_pair(parent_refs(), "parent refs, many links");
}

/// Whether `s`'s device check, in its form of the most parts, sums the
/// cross tiles of some pair in parts.
fn splits_a_pair<P: LmProblemInternals<f64> + RootProblem<f64>>(mut s: P, what: &str) {
    if !checks_f64(what) {
        return;
    }
    let mut x = Vec::new();
    s.serialize(&mut x);
    let chk = arael::__gpu::device_check(&mut s, &x, &perturbed(&x), &device(), arael::__gpu::Wide::F64);
    assert!(chk.split.pairs > 0, "{what}: {chk:?}");
}

/// Links whose rows mix their ends' coordinates ([`MxLink`]): cross tiles
/// with entries off their diagonals, so the parents of opposite orders
/// (and the node joined to itself) assemble their products transposed.
/// With one to four links a parent the tiles take a thread per entry, with
/// [`MANY_LINKS`] times as many a warp per tile and chunk of entries.
#[test]
fn transposed_cross_products_assemble_on_the_device_as_on_the_cpu() {
    transposed_cross_products_assemble(false, "mixed links");
}

/// [`transposed_cross_products_assemble_on_the_device_as_on_the_cpu`] with
/// some coordinates fixed ([`fix_some_coordinates`]). Both coordinates stay
/// live in other nodes, so the pairs' lists keep their entries and a slot of
/// a node with a fixed coordinate skips them on its own, in the cross
/// threads and the cross warps alike.
#[test]
fn transposed_cross_products_of_partly_fixed_nodes_assemble_on_the_device_as_on_the_cpu() {
    transposed_cross_products_assemble(true, "mixed links, partly fixed nodes");
}

/// Holds x in every even node and y in node 1.
fn fix_some_coordinates<T: Float>(nodes: &mut refs::Vec<NodeP<T>>) {
    for (i, n) in nodes.iter_mut().enumerate() {
        n.x.optimize = i % 2 == 1;
        n.y.optimize = i != 1;
    }
}

/// The device assembly of [`mixed_parts_of`]'s nets, with one to four links
/// a parent and [`MANY_LINKS`] times as many, against the CPU's; with
/// `fixed` some coordinates held ([`fix_some_coordinates`]).
fn transposed_cross_products_assemble(fixed: bool, what: &str) {
    use arael::__gpu::Wide;
    for per in [1, MANY_LINKS] {
        let what = format!("{what}, {per} times");
        let (mut nodes, pairs) = mixed_parts_of::<f32>(9, per);
        if fixed {
            fix_some_coordinates(&mut nodes);
        }
        checks_f32(&mut MxNetF { nodes, pairs }, 1e-5, 1e-4, &what);
        if !checks_f64(&what) {
            continue;
        }
        for (wide, tol) in [(Wide::F64, 1e-12), (Wide::Df32, 1e-11)] {
            let (mut nodes, pairs) = mixed_parts_of::<f64>(9, per);
            if fixed {
                fix_some_coordinates(&mut nodes);
            }
            let mut s = MxNet { nodes, pairs };
            let mut x = Vec::new();
            s.serialize(&mut x);
            let x1 = perturbed(&x);
            let chk = arael::__gpu::device_check(&mut s, &x, &x1, &device(), wide);
            assert!(chk.values > 0);
            assert!((chk.device_cost - chk.host_cost).abs() <= tol * chk.host_cost, "{what} {wide:?}: {chk:?}");
            assert!(chk.grad_err < tol && chk.hess_err < tol, "{what} {wide:?}: {chk:?}");
            // the many links' tiles sum in parts (k_cross_parts) in the
            // check's form of the most parts
            assert_eq!(chk.split.pairs > 0, per == MANY_LINKS, "{what} {wide:?}: {chk:?}");
        }
    }
}

#[test]
fn f32_parent_owned_cross_blocks_of_many_links_assemble_and_solve_on_the_device_as_on_the_cpu() {
    let shared = || {
        let (nodes, pairs) = shared_parts_of(9, MANY_LINKS);
        ShNet { nodes, pairs }
    };
    let shared_f32 = || {
        let (nodes, pairs) = shared_parts_of(9, MANY_LINKS);
        ShNetF { nodes, pairs }
    };
    let parent_refs = || {
        let (nodes, pairs) = parent_ref_parts_of(9, MANY_LINKS);
        PrNet { nodes, pairs }
    };
    let parent_refs_f32 = || {
        let (nodes, pairs) = parent_ref_parts_of(9, MANY_LINKS);
        PrNetF { nodes, pairs }
    };
    f32_twin_assembles_and_solves(shared, shared_f32, whole_options, "f32 own refs, many links");
    f32_twin_assembles_and_solves(parent_refs, parent_refs_f32, whole_options, "f32 parent refs, many links");
}

/// The same links with cross blocks of their own, in collections below the
/// root: walked through their parents' loops.
#[test]
fn cross_constraints_below_the_root_assemble_and_solve_on_the_device_as_on_the_cpu() {
    assembles_and_solves_as_on_the_cpu(|| own_block_net(9), "own blocks");
}

#[test]
fn f32_cross_constraints_below_the_root_assemble_and_solve_on_the_device_as_on_the_cpu() {
    f32_twin_assembles_and_solves(|| own_block_net(9), || own_block_net_f32(9), whole_options, "f32 own blocks");
}

/// The mixed form's camera (a focal length) and point, each held near
/// where it was seen.
#[arael::model]
#[arael(constraint(hb, { [(camm.f - camm.pf) * 0.5] }))]
#[derive(Clone)]
pub struct CamM<T: Float> {
    pub f: Param<T>,
    pub pf: T,
    pub hb: SelfBlock<CamM<T>, T>,
}

#[arael::model]
#[arael(constraint(hb, { [(pointm.p.x - pointm.px) * 0.2, (pointm.p.y - pointm.py) * 0.2] }))]
#[derive(Clone)]
pub struct PointM<T: Float> {
    pub p: Param<vect2<T>>,
    pub px: T,
    pub py: T,
    pub hb: SelfBlock<PointM<T>, T>,
}

#[arael::model]
#[arael(constraint(hb, { [(posem.t.x - posem.px) * 0.3, (posem.t.y - posem.py) * 0.3] }))]
#[derive(Clone)]
pub struct PoseM<T: Float> {
    pub t: Param<vect2<T>>,
    pub px: T,
    pub py: T,
    pub hb: SelfBlock<PoseM<T>, T>,
}

/// An observation of a point in an image: its own (point, pose) and
/// (point, camera) tiles, the image's (pose, camera) tile shared by all
/// the image's observations, the pose and the camera the image's refs.
#[arael::model]
#[arael(constraint([hb_point_pose, hb_point_cam, parent.hb_pose_cam], parent = image, guard = self.on,
    loss = |s| loss_huber(s, 0.09), {
    [image.cam.f * (point.p.x - image.pose.t.x) - imgobs.m.x,
     image.cam.f * (point.p.y - image.pose.t.y) - imgobs.m.y]
}))]
#[derive(Clone)]
pub struct ImgObs<T: Float> {
    #[arael(ref = root.points)]
    pub point: Ref<PointM<T>>,
    pub m: vect2<T>,
    pub on: bool,
    pub hb_point_pose: CrossBlock<PointM<T>, PoseM<T>, T>,
    pub hb_point_cam: CrossBlock<PointM<T>, CamM<T>, T>,
}

#[arael::model]
#[derive(Clone)]
pub struct ImageM<T: Float> {
    #[arael(ref = root.poses)]
    pub pose: Ref<PoseM<T>>,
    #[arael(ref = root.cams)]
    pub cam: Ref<CamM<T>>,
    pub obs: std::vec::Vec<ImgObs<T>>,
    pub hb_pose_cam: CrossBlock<PoseM<T>, CamM<T>, T>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct ImgWorld {
    pub poses: refs::Vec<PoseM<f64>>,
    pub cams: refs::Vec<CamM<f64>>,
    pub points: refs::Vec<PointM<f64>>,
    pub images: std::vec::Vec<ImageM<f64>>,
}

#[arael::model]
#[arael(root, f32)]
#[derive(Clone)]
pub struct ImgWorldF {
    pub poses: refs::Vec<PoseM<f32>>,
    pub cams: refs::Vec<CamM<f32>>,
    pub points: refs::Vec<PointM<f32>>,
    pub images: std::vec::Vec<ImageM<f32>>,
}

/// A pose holding its images: the observation reaches it two levels up.
#[arael::model]
#[arael(constraint(hb, { [(poseh.t.x - poseh.px) * 0.3, (poseh.t.y - poseh.py) * 0.3] }))]
#[derive(Clone)]
pub struct PoseH<T: Float> {
    pub t: Param<vect2<T>>,
    pub px: T,
    pub py: T,
    pub w: T,
    pub images: std::vec::Vec<ImageH<T>>,
    pub hb: SelfBlock<PoseH<T>, T>,
}

#[arael::model]
#[derive(Clone)]
pub struct ImageH<T: Float> {
    #[arael(ref = root.cams)]
    pub cam: Ref<CamM<T>>,
    pub obs: std::vec::Vec<ObsH<T>>,
    pub hb_pose_cam: CrossBlock<PoseH<T>, CamM<T>, T>,
}

#[arael::model]
#[arael(constraint([hb_point_pose, hb_point_cam, parent.hb_pose_cam], parent = image, parent.parent = pose,
    guard = self.on, {
    [image.cam.f * (point.p.x - pose.t.x) * pose.w - obsh.m.x,
     image.cam.f * (point.p.y - pose.t.y) * pose.w - obsh.m.y]
}))]
#[derive(Clone)]
pub struct ObsH<T: Float> {
    #[arael(ref = root.points)]
    pub point: Ref<PointM<T>>,
    pub m: vect2<T>,
    pub on: bool,
    pub hb_point_pose: CrossBlock<PointM<T>, PoseH<T>, T>,
    pub hb_point_cam: CrossBlock<PointM<T>, CamM<T>, T>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct PoseWorld {
    pub poses: refs::Vec<PoseH<f64>>,
    pub cams: refs::Vec<CamM<f64>>,
    pub points: refs::Vec<PointM<f64>>,
}

#[arael::model]
#[arael(root, f32)]
#[derive(Clone)]
pub struct PoseWorldF {
    pub poses: refs::Vec<PoseH<f32>>,
    pub cams: refs::Vec<CamM<f32>>,
    pub points: refs::Vec<PointM<f32>>,
}

/// A 2D position.
type P2 = (f64, f64);

/// An image of the mixed scenes: its pose, its camera, and per observation
/// its point, its measurement and whether its guard keeps it.
type MixedImage = (usize, usize, Vec<(usize, P2, bool)>);

/// The truth of the mixed scenes: six poses, three cameras, twelve points.
fn mixed_truth() -> (Vec<P2>, Vec<f64>, Vec<P2>) {
    let poses = (0..6).map(|i| (0.4 * i as f64, -0.2 * i as f64 + 0.1)).collect();
    let cams = vec![1.5, 0.8, 1.2];
    let points = (0..12).map(|k| (1.0 + 0.3 * (k % 4) as f64, 0.5 - 0.25 * (k / 4) as f64)).collect();
    (poses, cams, points)
}

/// The images of the mixed scenes, (pose, camera) pairs; pose 4 through
/// camera 1 an image of no observations. Every image sees every point but
/// every seventh, the measurements the truth plus noise, some past the
/// Huber knee; every fifth observation guarded off.
fn mixed_images() -> Vec<MixedImage> {
    let (tp, tc, tk) = mixed_truth();
    let mut rng = Lcg(21);
    let mut n = 0;
    let mut images = Vec::new();
    for (i, &(px, py)) in tp.iter().enumerate() {
        for j in [i % 3, (i + 1) % 3] {
            let obs = (0..tk.len())
                .filter(|_| !(i == 4 && j == 1))
                .filter_map(|k| {
                    n += 1;
                    (n % 7 != 0).then(|| {
                        let m = (tc[j] * (tk[k].0 - px) + 0.05 * rng.uniform(), tc[j] * (tk[k].1 - py) + 0.05 * rng.uniform());
                        (k, m, n % 5 != 2)
                    })
                })
                .collect();
            images.push((i, j, obs));
        }
    }
    images
}

/// The mixed scenes' cameras and points, moved off the truth.
fn mixed_cams_points<T: Float>(tc: &[f64], tk: &[P2]) -> (refs::Vec<CamM<T>>, refs::Vec<PointM<T>>) {
    let f = |v: f64| T::from(v).unwrap();
    let mut cams = refs::Vec::new();
    for &c in tc {
        cams.push(CamM { f: Param::new(f(c * 1.1)), pf: f(c), hb: SelfBlock::new() });
    }
    let mut points = refs::Vec::new();
    for (k, &(x, y)) in tk.iter().enumerate() {
        points.push(PointM { p: Param::new(vect2::new(f(x - 0.06), f(y + 0.04 * k as f64))), px: f(x), py: f(y), hb: SelfBlock::new() });
    }
    (cams, points)
}

type ImgParts<T> = (refs::Vec<PoseM<T>>, refs::Vec<CamM<T>>, refs::Vec<PointM<T>>, std::vec::Vec<ImageM<T>>);

fn img_parts<T: Float>() -> ImgParts<T> {
    let f = |v: f64| T::from(v).unwrap();
    let (tp, tc, tk) = mixed_truth();
    let mut poses = refs::Vec::new();
    for (i, &(x, y)) in tp.iter().enumerate() {
        poses.push(PoseM { t: Param::new(vect2::new(f(x + 0.07), f(y - 0.05 * i as f64))), px: f(x), py: f(y), hb: SelfBlock::new() });
    }
    let (cams, points) = mixed_cams_points::<T>(&tc, &tk);
    let images = mixed_images()
        .into_iter()
        .map(|(i, j, obs)| ImageM {
            pose: poses.ref_at(i),
            cam: cams.ref_at(j),
            obs: obs
                .into_iter()
                .map(|(k, m, on)| ImgObs { point: points.ref_at(k), m: vect2::new(f(m.0), f(m.1)), on, hb_point_pose: CrossBlock::new(), hb_point_cam: CrossBlock::new() })
                .collect(),
            hb_pose_cam: CrossBlock::new(),
        })
        .collect();
    (poses, cams, points, images)
}

fn img_world() -> ImgWorld {
    let (poses, cams, points, images) = img_parts();
    ImgWorld { poses, cams, points, images }
}

fn img_world_f32() -> ImgWorldF {
    let (poses, cams, points, images) = img_parts();
    ImgWorldF { poses, cams, points, images }
}

fn pose_world_parts<T: Float>() -> (refs::Vec<PoseH<T>>, refs::Vec<CamM<T>>, refs::Vec<PointM<T>>) {
    let f = |v: f64| T::from(v).unwrap();
    let (tp, tc, tk) = mixed_truth();
    let (cams, points) = mixed_cams_points::<T>(&tc, &tk);
    let mut poses = refs::Vec::new();
    for (i, &(x, y)) in tp.iter().enumerate() {
        poses.push(PoseH { t: Param::new(vect2::new(f(x + 0.07), f(y - 0.05 * i as f64))), px: f(x), py: f(y), w: T::one(), images: std::vec::Vec::new(), hb: SelfBlock::new() });
    }
    for (i, j, obs) in mixed_images() {
        let image = ImageH {
            cam: cams.ref_at(j),
            obs: obs
                .into_iter()
                .map(|(k, m, on)| ObsH { point: points.ref_at(k), m: vect2::new(f(m.0), f(m.1)), on, hb_point_pose: CrossBlock::new(), hb_point_cam: CrossBlock::new() })
                .collect(),
            hb_pose_cam: CrossBlock::new(),
        };
        poses[i].images.push(image);
    }
    (poses, cams, points)
}

fn pose_world() -> PoseWorld {
    let (poses, cams, points) = pose_world_parts();
    PoseWorld { poses, cams, points }
}

fn pose_world_f32() -> PoseWorldF {
    let (poses, cams, points) = pose_world_parts();
    PoseWorldF { poses, cams, points }
}

#[test]
fn grouped_f32_steps_keep_the_model_order() {
    use arael::simple_lm::{LmConfig, SchurGrouping, SparseFaer};
    let mut scene = pose_world_f32();
    scene.poses.truncate(scene.cams.len());
    for pose in scene.poses.iter_mut() {
        pose.images.truncate(1);
    }
    let start = 2 * scene.poses.len() + scene.cams.len();
    let end = start + 2 * scene.points.len();
    let cfg = LmConfig::well_conditioned().with_max_iters(2);
    let host = options(None, true).with_marginalize(start..end);
    let reference = scene.clone().solve_with(&mut SparseFaer::from_options(&host), &cfg).unwrap();
    for gpu in f32_devices() {
        let opts = options(Some(&gpu), true)
            .with_marginalize(start..end)
            .with_schur_grouping(SchurGrouping::Auto);
        let mut solver = SparseFaer::from_options(&opts);
        let result = scene.clone().solve_with(&mut solver, &cfg).unwrap();
        assert!(looped(result.gpu));
        assert_eq!(solver.plan().unwrap().grouped_pairs, scene.cams.len());
        assert_eq!(result.accepted_iterations, reference.accepted_iterations);
        for (&x, &y) in result.x.iter().zip(&reference.x) {
            assert!((x - y).abs() <= 2e-4 * (1.0 + y.abs()), "{gpu:?}: {x} vs {y}");
        }
    }
}

/// The mixed form: own cross blocks per observation, the image's shared
/// one, the entities through the instance's ref, the image's refs and the
/// pose two levels up.
#[test]
fn the_mixed_form_assembles_and_solves_on_the_device_as_on_the_cpu() {
    let s = img_world();
    let shape = arael::__gpu::DeviceRoot::<f64>::device_shape(&s);
    let obs = shape.constraints.iter().find(|k| k.sides.len() == 3).expect("the observation's three sides");
    assert_eq!(obs.pairs.len(), 3);
    assembles_and_solves_as_on_the_cpu(img_world, "the image's refs");
    assembles_and_solves_as_on_the_cpu(pose_world, "the pose two levels up");
}

#[test]
fn the_f32_mixed_form_assembles_and_solves_on_the_device_as_on_the_cpu() {
    f32_twin_assembles_and_solves(img_world, img_world_f32, whole_options, "f32, the image's refs");
    f32_twin_assembles_and_solves(pose_world, pose_world_f32, whole_options, "f32, the pose two levels up");
}

/// The mixed form with one camera for its three images, each seeing every
/// one of `points` points.
fn one_camera_parts<T: Float>(points: usize) -> ImgParts<T> {
    let f = |v: f64| T::from(v).unwrap();
    let mut rng = Lcg(33);
    let (tp, tc): (Vec<P2>, f64) = ((0..3).map(|i| (0.4 * i as f64, -0.2 * i as f64 + 0.1)).collect(), 1.5);
    let tk: Vec<P2> = (0..points).map(|k| (1.0 + 0.003 * (k % 97) as f64, 0.5 - 0.002 * (k / 97) as f64)).collect();
    let mut poses = refs::Vec::new();
    for (i, &(x, y)) in tp.iter().enumerate() {
        poses.push(PoseM { t: Param::new(vect2::new(f(x + 0.07), f(y - 0.05 * i as f64))), px: f(x), py: f(y), hb: SelfBlock::new() });
    }
    let mut cams = refs::Vec::new();
    cams.push(CamM { f: Param::new(f(tc * 1.1)), pf: f(tc), hb: SelfBlock::new() });
    let mut pts = refs::Vec::new();
    for &(x, y) in &tk {
        pts.push(PointM { p: Param::new(vect2::new(f(x - 0.06), f(y + 0.04))), px: f(x), py: f(y), hb: SelfBlock::new() });
    }
    let images = tp
        .iter()
        .enumerate()
        .map(|(i, &(px, py))| ImageM {
            pose: poses.ref_at(i),
            cam: cams.ref_at(0),
            obs: tk
                .iter()
                .enumerate()
                .map(|(k, &(x, y))| ImgObs {
                    point: pts.ref_at(k),
                    m: vect2::new(f(tc * (x - px) + 0.05 * rng.uniform()), f(tc * (y - py) + 0.05 * rng.uniform())),
                    on: true,
                    hb_point_pose: CrossBlock::new(),
                    hb_point_cam: CrossBlock::new(),
                })
                .collect(),
            hb_pose_cam: CrossBlock::new(),
        })
        .collect();
    (poses, cams, pts, images)
}

/// A camera shared by images that see the same points: its own tile of
/// the reduced system has a pair a point, and so have the poses' tiles
/// here. With more points than a block of the device takes pairs
/// (arael-gpu's `GpuSchurParams::part_pairs`, 4096) those tiles are formed
/// in parts. The device's f64 solve is the host's, with the assembly on
/// the device and on the host, and its f32 solve the f64 solution to
/// single precision.
#[test]
fn tiles_of_more_pairs_than_a_block_takes_solve_as_on_the_host() {
    use arael::simple_lm::{LmConfig, SparseFaer};
    const POINTS: usize = 4500;
    let cfg = LmConfig::well_conditioned().with_max_iters(3);
    let (poses, cams, points, images) = one_camera_parts::<f64>(POINTS);
    let scene = ImgWorld { poses, cams, points, images };
    let start = 2 * scene.poses.len() + scene.cams.len();
    let range = start..start + 2 * POINTS;
    let reference = scene.clone().solve_with(&mut SparseFaer::from_options(&options(None, true).with_marginalize(range.clone())), &cfg).unwrap();
    assert!(reference.accepted_iterations > 0 && reference.end_cost < reference.start_cost);
    for gpu in devices() {
        for assembly in [true, false] {
            let opts = options(Some(&gpu), assembly).with_marginalize(range.clone());
            let result = scene.clone().solve_with(&mut SparseFaer::from_options(&opts), &cfg).unwrap();
            let at = format!("{}, device assembly {assembly}", label(&gpu));
            assert!(solves_on_device(result.gpu), "{at}");
            assert_eq!(result.accepted_iterations, reference.accepted_iterations, "{at}");
            for (&x, &y) in result.x.iter().zip(&reference.x) {
                assert!((x - y).abs() <= 1e-9 * (1.0 + y.abs()), "{at}: {x} vs {y}");
            }
        }
    }
    // the f32 model against the f64 solution: the host's f32 solve is
    // further from it after three steps than the device's
    let (poses, cams, points, images) = one_camera_parts::<f32>(POINTS);
    let scene = ImgWorldF { poses, cams, points, images };
    let cfg = LmConfig::<f32>::well_conditioned().with_max_iters(3);
    for gpu in f32_devices() {
        let opts = options(Some(&gpu), true).with_marginalize(range.clone());
        let result = scene.clone().solve_with(&mut SparseFaer::from_options(&opts), &cfg).unwrap();
        assert!(solves_on_device(result.gpu), "{}", label(&gpu));
        assert!(result.accepted_iterations > 0 && result.end_cost < result.start_cost, "{}", label(&gpu));
        for (&x, &y) in result.x.iter().zip(&reference.x) {
            assert!((x as f64 - y).abs() <= 2e-4 * (1.0 + y.abs()), "{}, f32: {x} vs the f64 solve's {y}", label(&gpu));
        }
    }
}

/// A sample of a line `y = a x + b` whose parameters are the root's: the
/// sample writes the root's self block, the root the one entity of its
/// table.
#[arael::model]
#[arael(constraint(root.hb, guard = self.ok, loss = |s| loss_huber(s, 0.01), { [sample.y - root.a * sample.x - root.b] }))]
#[derive(Clone)]
pub struct Sample<T: Float> {
    pub x: T,
    pub y: T,
    pub ok: bool,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct LineFit {
    pub a: Param<f64>,
    pub b: Param<f64>,
    pub hb: SelfBlock<LineFit>,
    pub samples: std::vec::Vec<Sample<f64>>,
}

#[arael::model]
#[arael(root, f32)]
#[derive(Clone)]
pub struct LineFitF {
    pub a: Param<f32>,
    pub b: Param<f32>,
    pub hb: SelfBlock<LineFitF, f32>,
    pub samples: std::vec::Vec<Sample<f32>>,
}

/// A sample of its curve, which holds the parameters: the sample writes
/// its parent's self block.
#[arael::model]
#[arael(constraint(parent.hb, { [csample.y - (curve.m * csample.x + curve.c)] }))]
#[derive(Clone)]
pub struct CSample<T: Float> {
    pub x: T,
    pub y: T,
}

#[arael::model]
#[derive(Clone)]
pub struct Curve<T: Float> {
    pub m: Param<T>,
    pub c: Param<T>,
    pub samples: std::vec::Vec<CSample<T>>,
    pub hb: SelfBlock<Curve<T>, T>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct Curves {
    pub curves: refs::Vec<Curve<f64>>,
}

#[arael::model]
#[arael(root, f32)]
#[derive(Clone)]
pub struct CurvesF {
    pub curves: refs::Vec<Curve<f32>>,
}

/// One self-constrained type held in two root collections: one entity
/// table over both, walked in their order.
#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct TwoHomes {
    pub near: refs::Vec<NodeP<f64>>,
    pub far: refs::Vec<NodeP<f64>>,
}

#[arael::model]
#[arael(root, f32)]
#[derive(Clone)]
pub struct TwoHomesF {
    pub near: refs::Vec<NodeP<f32>>,
    pub far: refs::Vec<NodeP<f32>>,
}

fn line_samples<T: Float>() -> std::vec::Vec<Sample<T>> {
    let mut rng = Lcg(31);
    (0..40)
        .map(|i| {
            let x = 0.1 * i as f64;
            let out = if i % 9 == 4 { 1.0 } else { 0.0 };
            Sample { x: T::from(x).unwrap(), y: T::from(2.0 * x + 1.0 + 0.02 * rng.uniform() + out).unwrap(), ok: i % 11 != 7 }
        })
        .collect()
}

fn line_fit() -> LineFit {
    LineFit { a: Param::new(0.3), b: Param::new(-0.2), hb: SelfBlock::new(), samples: line_samples() }
}

fn line_fit_f32() -> LineFitF {
    LineFitF { a: Param::new(0.3), b: Param::new(-0.2), hb: SelfBlock::new(), samples: line_samples() }
}

fn curve_list<T: Float>() -> refs::Vec<Curve<T>> {
    let f = |v: f64| T::from(v).unwrap();
    let mut rng = Lcg(32);
    let mut curves = refs::Vec::new();
    for k in 0..5 {
        let (m, c) = (0.5 * k as f64 - 1.0, 0.3 * k as f64);
        let samples = (0..8).map(|i| CSample { x: f(0.2 * i as f64), y: f(m * 0.2 * i as f64 + c + 0.01 * rng.uniform()) }).collect();
        curves.push(Curve { m: Param::new(f(m + 0.2)), c: Param::new(f(c - 0.1)), samples, hb: SelfBlock::new() });
    }
    curves
}

fn curves() -> Curves {
    Curves { curves: curve_list() }
}

fn curves_f32() -> CurvesF {
    CurvesF { curves: curve_list() }
}

fn two_homes_parts<T: Float>() -> (refs::Vec<NodeP<T>>, refs::Vec<NodeP<T>>) {
    let f = |v: f64| T::from(v).unwrap();
    let mut rng = Lcg(33);
    let (mut near, mut far) = (refs::Vec::new(), refs::Vec::new());
    for k in 0..20 {
        let (px, py) = (k as f64, 0.5 * k as f64);
        let p = NodeP { x: Param::new(f(px + 0.1 * rng.uniform())), y: Param::new(f(py + 0.1 * rng.uniform())), px: f(px), py: f(py), hb: SelfBlock::new() };
        if k % 3 == 0 { far.push(p) } else { near.push(p) };
    }
    (near, far)
}

fn two_homes() -> TwoHomes {
    let (near, far) = two_homes_parts();
    TwoHomes { near, far }
}

fn two_homes_f32() -> TwoHomesF {
    let (near, far) = two_homes_parts();
    TwoHomesF { near, far }
}

/// A pose held near where it was seen.
#[arael::model]
#[arael(constraint(hb_pose, { [(poser.pos.x - poser.px) * 0.5, (poser.pos.y - poser.py) * 0.5] }))]
#[derive(Clone)]
pub struct PoseR<T: Float> {
    pub pos: Param<vect2<T>>,
    pub px: T,
    pub py: T,
    pub hb_pose: SelfBlock<PoseR<T>, T>,
}

/// A sighting of a landmark's anchor from a pose, through the root's
/// offset: the pose's self block is the primary, the (pose, root) pair the
/// sighting's own cross block, the landmark's anchor parent data.
#[arael::model]
#[arael(constraint([pose.hb_pose, hb_root], parent = lm, {
    let d = lm.anchor - pose.pos;
    [(d.x + offsetroot.offset - frineo.dx) * offsetroot.isigma,
     (d.y + offsetroot.offset - frineo.dy) * offsetroot.isigma]
}))]
#[derive(Clone)]
pub struct FrineO {
    #[arael(ref = root.poses)]
    pub pose: Ref<PoseR<f64>>,
    pub dx: f64,
    pub dy: f64,
    pub hb_root: CrossBlock<PoseR<f64>, OffsetRoot>,
}

#[arael::model]
#[derive(Clone)]
pub struct LandmarkO {
    pub anchor: vect2<f64>,
    pub frines: std::vec::Vec<FrineO>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct OffsetRoot {
    pub poses: refs::Vec<PoseR<f64>>,
    pub landmarks: refs::Vec<LandmarkO>,
    pub offset: Param<f64>,
    pub isigma: f64,
    pub hb: SelfBlock<OffsetRoot>,
}

/// [`FrineO`] in an f32 root (its cross block names the root type, so a
/// concrete copy).
#[arael::model]
#[arael(constraint([pose.hb_pose, hb_root], parent = lm, {
    let d = lm.anchor - pose.pos;
    [(d.x + offsetrootf.offset - frineof.dx) * offsetrootf.isigma,
     (d.y + offsetrootf.offset - frineof.dy) * offsetrootf.isigma]
}))]
#[derive(Clone)]
pub struct FrineOF {
    #[arael(ref = root.poses)]
    pub pose: Ref<PoseR<f32>>,
    pub dx: f32,
    pub dy: f32,
    pub hb_root: CrossBlock<PoseR<f32>, OffsetRootF, f32>,
}

#[arael::model]
#[derive(Clone)]
pub struct LandmarkOF {
    pub anchor: vect2<f32>,
    pub frines: std::vec::Vec<FrineOF>,
}

#[arael::model]
#[arael(root, f32)]
#[derive(Clone)]
pub struct OffsetRootF {
    pub poses: refs::Vec<PoseR<f32>>,
    pub landmarks: refs::Vec<LandmarkOF>,
    pub offset: Param<f32>,
    pub isigma: f32,
    pub hb: SelfBlock<OffsetRootF, f32>,
}

/// The offset root's poses moved off the truth, and per landmark its
/// anchor and sightings (pose, dx, dy).
type OffsetData = (Vec<(f64, f64, f64, f64)>, Vec<((f64, f64), Vec<(usize, f64, f64)>)>);

fn offset_data() -> OffsetData {
    let mut rng = Lcg(34);
    let truth: Vec<(f64, f64)> = (0..8).map(|k| (k as f64, (0.4 * k as f64).sin())).collect();
    let poses = truth.iter().map(|&(x, y)| (x + 0.1 * rng.uniform(), y + 0.1 * rng.uniform(), x, y)).collect();
    let landmarks = (0..4)
        .map(|j| {
            let anchor = (2.0 * j as f64 + 0.5, 3.0);
            let frines = (0..8)
                .filter(|k| (k + j) % 3 != 0)
                .map(|k| (k, anchor.0 - truth[k].0 + 0.25 + 0.01 * rng.uniform(), anchor.1 - truth[k].1 + 0.25 + 0.01 * rng.uniform()))
                .collect();
            (anchor, frines)
        })
        .collect();
    (poses, landmarks)
}

fn offset_poses<T: Float>(poses: &[(f64, f64, f64, f64)]) -> refs::Vec<PoseR<T>> {
    let f = |v: f64| T::from(v).unwrap();
    let mut v = refs::Vec::new();
    for &(x, y, px, py) in poses {
        v.push(PoseR { pos: Param::new(vect2::new(f(x), f(y))), px: f(px), py: f(py), hb_pose: SelfBlock::new() });
    }
    v
}

fn offset_root() -> OffsetRoot {
    let (poses, marks) = offset_data();
    let poses = offset_poses(&poses);
    let mut landmarks = refs::Vec::new();
    for (anchor, frines) in marks {
        let frines = frines.into_iter().map(|(k, dx, dy)| FrineO { pose: poses.ref_at(k), dx, dy, hb_root: CrossBlock::new() }).collect();
        landmarks.push(LandmarkO { anchor: vect2::new(anchor.0, anchor.1), frines });
    }
    OffsetRoot { poses, landmarks, offset: Param::new(0.0), isigma: 3.0, hb: SelfBlock::new() }
}

fn offset_root_f32() -> OffsetRootF {
    let (poses, marks) = offset_data();
    let poses = offset_poses(&poses);
    let mut landmarks = refs::Vec::new();
    for (anchor, frines) in marks {
        let frines = frines.into_iter().map(|(k, dx, dy)| FrineOF { pose: poses.ref_at(k), dx: dx as f32, dy: dy as f32, hb_root: CrossBlock::new() }).collect();
        landmarks.push(LandmarkOF { anchor: vect2::new(anchor.0 as f32, anchor.1 as f32), frines });
    }
    OffsetRootF { poses, landmarks, offset: Param::new(0.0), isigma: 3.0, hb: SelfBlock::new() }
}

/// Data-only instances writing the root's self block and a parent's, and
/// an entity type held in two collections: the device assembles as the CPU
/// does and solves to its optimum.
#[test]
fn root_and_parent_self_blocks_assemble_and_solve_on_the_device_as_on_the_cpu() {
    assert!(line_fit().samples.iter().any(|s| !s.ok));
    assembles_and_solves_as_on_the_cpu(line_fit, "the root's self block");
    assembles_and_solves_as_on_the_cpu(curves, "the parent's self block");
    assembles_and_solves_as_on_the_cpu(two_homes, "a type in two collections");
}

#[test]
fn f32_root_and_parent_self_blocks_assemble_and_solve_on_the_device_as_on_the_cpu() {
    f32_twin_assembles_and_solves(line_fit, line_fit_f32, whole_options, "f32, the root's self block");
    f32_twin_assembles_and_solves(curves, curves_f32, whole_options, "f32, the parent's self block");
    f32_twin_assembles_and_solves(two_homes, two_homes_f32, whole_options, "f32, a type in two collections");
}

/// A remote primary block with an own cross block to the root, the root a
/// side of the constraint (its offset a parameter), the parent's data read
/// by name.
#[test]
fn the_root_as_a_side_assembles_and_solves_on_the_device_as_on_the_cpu() {
    let s = offset_root();
    let shape = arael::__gpu::DeviceRoot::<f64>::device_shape(&s);
    assert!(shape.constraints.iter().any(|k| k.sides.len() == 2 && k.pairs.len() == 1), "the sighting's pose and root");
    assembles_and_solves_as_on_the_cpu(offset_root, "the root as a side");
}

#[test]
fn f32_the_root_as_a_side_assembles_and_solves_on_the_device_as_on_the_cpu() {
    f32_twin_assembles_and_solves(offset_root, offset_root_f32, whole_options, "f32, the root as a side");
}

/// A point held near where it was seen.
#[arael::model]
#[arael(constraint(hb, { [(ownpt.x - ownpt.px) * 2.0] }))]
#[derive(Clone)]
pub struct OwnPt<T: Float> {
    pub x: Param<T>,
    pub px: T,
    pub hb: SelfBlock<OwnPt<T>, T>,
}

/// A sample of the line the root's scale and offset make, written into
/// the root's self block.
#[arael::model]
#[arael(constraint(root.hb, { [(ownsample.y - root.scale * ownsample.x - root.offset) * 2.0] }))]
#[derive(Clone)]
pub struct OwnSample<T: Float> {
    pub x: T,
    pub y: T,
}

/// A root with constraints of its own: a prior on its offset reading its
/// own data, and two rows over both its parameters behind a guard on its
/// own field; beside an entity collection and data instances writing its
/// self block.
#[arael::model]
#[arael(root)]
#[arael(constraint(hb, { [(ownroot.offset - ownroot.prior) * ownroot.isigma] }))]
#[arael(constraint(hb, guard = self.use_scale, {
    [(ownroot.scale * ownroot.scale - 2.0) * 0.5, (ownroot.scale - 1.4) * sin(ownroot.offset + 1.0)]
}))]
#[derive(Clone)]
pub struct OwnRoot {
    pub pts: refs::Vec<OwnPt<f64>>,
    pub samples: std::vec::Vec<OwnSample<f64>>,
    pub offset: Param<f64>,
    pub scale: Param<f64>,
    pub prior: f64,
    pub isigma: f64,
    pub use_scale: bool,
    pub hb: SelfBlock<OwnRoot>,
}

/// [`OwnRoot`] in f32 (its constraints name the root type, so a concrete
/// copy).
#[arael::model]
#[arael(root, f32)]
#[arael(constraint(hb, { [(ownrootf.offset - ownrootf.prior) * ownrootf.isigma] }))]
#[arael(constraint(hb, guard = self.use_scale, {
    [(ownrootf.scale * ownrootf.scale - 2.0) * 0.5, (ownrootf.scale - 1.4) * sin(ownrootf.offset + 1.0)]
}))]
#[derive(Clone)]
pub struct OwnRootF {
    pub pts: refs::Vec<OwnPt<f32>>,
    pub samples: std::vec::Vec<OwnSample<f32>>,
    pub offset: Param<f32>,
    pub scale: Param<f32>,
    pub prior: f32,
    pub isigma: f32,
    pub use_scale: bool,
    pub hb: SelfBlock<OwnRootF, f32>,
}

fn own_parts<T: Float>() -> (refs::Vec<OwnPt<T>>, std::vec::Vec<OwnSample<T>>) {
    let f = |v: f64| T::from(v).unwrap();
    let mut rng = Lcg(35);
    let mut pts = refs::Vec::new();
    for k in 0..5 {
        pts.push(OwnPt { x: Param::new(f(k as f64 + 0.1 * rng.uniform())), px: f(k as f64), hb: SelfBlock::new() });
    }
    let samples = (0..9)
        .map(|k| {
            let x = 0.5 * k as f64 - 2.0;
            OwnSample { x: f(x), y: f(1.4 * x + 0.3 + 0.01 * rng.uniform()) }
        })
        .collect();
    (pts, samples)
}

fn own_root(use_scale: bool) -> OwnRoot {
    let (pts, samples) = own_parts();
    OwnRoot { pts, samples, offset: Param::new(0.0), scale: Param::new(1.0), prior: 0.25, isigma: 3.0, use_scale, hb: SelfBlock::new() }
}

fn own_root_f32(use_scale: bool) -> OwnRootF {
    let (pts, samples) = own_parts();
    OwnRootF { pts, samples, offset: Param::new(0.0), scale: Param::new(1.0), prior: 0.25, isigma: 3.0, use_scale, hb: SelfBlock::new() }
}

/// The root's own constraints, the root its own instance (no containment
/// path), with its guard on and off: the device assembles as the CPU does
/// and solves to its optimum.
#[test]
fn constraints_on_the_root_itself_assemble_and_solve_on_the_device_as_on_the_cpu() {
    assembles_and_solves_as_on_the_cpu(|| own_root(true), "the root's own constraints");
    assembles_and_solves_as_on_the_cpu(|| own_root(false), "the root's own constraints, the guarded one off");
}

#[test]
fn f32_constraints_on_the_root_itself_assemble_and_solve_on_the_device_as_on_the_cpu() {
    f32_twin_assembles_and_solves(|| own_root(true), || own_root_f32(true), whole_options, "f32, the root's own constraints");
    f32_twin_assembles_and_solves(|| own_root(false), || own_root_f32(false), whole_options, "f32, the root's own constraints, the guarded one off");
}

/// A pose pulled toward its measurement and held near where the solve
/// started through its parameters' stored values (`<param>_value`): a
/// scalar's, a vector's and a `SimpleEulerAngleParam`'s.
#[arael::model]
#[arael(constraint(hb, {
    let d = driftp.p - driftp.p_value;
    let e = driftp.ea - driftp.ea_value;
    [(driftp.s - driftp.s_value) * 0.3, d.x * 0.25, d.y * 0.25, e.x * 0.2, e.y * 0.2, e.z * 0.2]
}))]
#[arael(constraint(hb, {
    [(driftp.s - driftp.ms) * 2.0, (driftp.p.x - driftp.mp.x) * 2.0, (driftp.p.y - driftp.mp.y) * 2.0,
     (driftp.ea.x + driftp.ea.y - driftp.me) * 2.0, (driftp.ea.z - driftp.me) * 1.5]
}))]
#[derive(Clone)]
pub struct DriftP<T: Float> {
    pub s: Param<T>,
    pub p: Param<vect2<T>>,
    pub ea: SimpleEulerAngleParam<T>,
    pub ms: T,
    pub mp: vect2<T>,
    pub me: T,
    pub hb: SelfBlock<DriftP<T>, T>,
}

/// A root whose own constraint holds its offset near its stored value
/// while pulling it to a target.
#[arael::model]
#[arael(root)]
#[arael(constraint(hb, { [(driftroot.offset - driftroot.offset_value) * 0.2, (driftroot.offset - driftroot.target) * 1.5] }))]
#[derive(Clone)]
pub struct DriftRoot {
    pub poses: refs::Vec<DriftP<f64>>,
    pub offset: Param<f64>,
    pub target: f64,
    pub hb: SelfBlock<DriftRoot>,
}

/// [`DriftRoot`] in f32 (its constraint names the root type, so a concrete
/// copy).
#[arael::model]
#[arael(root, f32)]
#[arael(constraint(hb, { [(driftrootf.offset - driftrootf.offset_value) * 0.2, (driftrootf.offset - driftrootf.target) * 1.5] }))]
#[derive(Clone)]
pub struct DriftRootF {
    pub poses: refs::Vec<DriftP<f32>>,
    pub offset: Param<f32>,
    pub target: f32,
    pub hb: SelfBlock<DriftRootF, f32>,
}

fn drift_poses<T: Float>() -> refs::Vec<DriftP<T>> {
    let f = |v: f64| T::from(v).unwrap();
    let mut rng = Lcg(36);
    let mut poses = refs::Vec::new();
    for k in 0..6 {
        let t = 0.3 * k as f64;
        poses.push(DriftP {
            s: Param::new(f(t)),
            p: Param::new(vect2::new(f(t), f(1.0 - t))),
            ea: SimpleEulerAngleParam::new(vect3::new(f(0.1 * t), f(-0.2 * t), f(0.05))),
            ms: f(t + 0.4 + 0.1 * rng.uniform()),
            mp: vect2::new(f(t - 0.3), f(1.2 - t)),
            me: f(0.2 + 0.1 * rng.uniform()),
            hb: SelfBlock::new(),
        });
    }
    poses
}

fn drift_root() -> DriftRoot {
    DriftRoot { poses: drift_poses(), offset: Param::new(0.0), target: 0.8, hb: SelfBlock::new() }
}

fn drift_root_f32() -> DriftRootF {
    DriftRootF { poses: drift_poses(), offset: Param::new(0.0), target: 0.8, hb: SelfBlock::new() }
}

/// The parameters' values as a drift root holds them.
fn drift_state(s: &DriftRoot) -> Vec<f64> {
    let mut v = vec![s.offset.value];
    for p in s.poses.iter() {
        v.extend([p.s.value, p.p.value.x, p.p.value.y, p.ea.value.x, p.ea.value.y, p.ea.value.z]);
    }
    v
}

/// Reads of the parameters' stored values, an entity's and the root's,
/// are data the device packs: it assembles as the CPU does at parameters
/// away from those values and solves to the CPU's optimum.
#[test]
fn stored_parameter_values_assemble_and_solve_on_the_device_as_on_the_cpu() {
    assembles_and_solves_as_on_the_cpu(drift_root, "the stored values");
}

/// A solve writes the optimum into the stored values; the next solve
/// through the same session holds the parameters near the new ones, on
/// the device as on the CPU.
#[test]
fn a_warm_solve_reads_the_stored_values_the_last_one_wrote() {
    use arael::simple_lm::{LmConfig, LmSession, SparseFaer};
    let cfg = LmConfig::<f64> { max_iters: 50, ..Default::default() };
    let cpu = |s: &DriftRoot| {
        let mut s = s.clone();
        let r = s.solve_with(&mut SparseFaer::<f64>::from_options(&whole_options(None)), &cfg).unwrap();
        (r.end_cost, s)
    };
    for d in devices() {
        let name = label(&d);
        let mut s = drift_root();
        let mut session = LmSession::new(SparseFaer::<f64>::from_options(&whole_options(Some(&d))));
        for solve in ["the first solve", "the warm solve"] {
            let (cpu_cost, cpu_model) = cpu(&s);
            let before = drift_state(&s);
            let r = session.solve(&mut s, &cfg).unwrap();
            assert!(looped(session.solver().gpu_report()), "{name}: {solve}");
            assert!((r.end_cost - cpu_cost).abs() <= 1e-9 * cpu_cost, "{name}: {solve}: {} against the CPU's {cpu_cost}", r.end_cost);
            assert_close(&drift_state(&s), &drift_state(&cpu_model), 1e-7, &format!("{name}: {solve}'s model"));
            assert!(drift_state(&s).iter().zip(&before).any(|(a, b)| (a - b).abs() > 1e-3), "{name}: {solve} moves the model");
        }
    }
}

#[test]
fn f32_stored_parameter_values_assemble_and_solve_on_the_device_as_on_the_cpu() {
    f32_twin_assembles_and_solves(drift_root, drift_root_f32, whole_options, "f32 stored values");
}

/// The f32 twin: on every device each solve through one session lands
/// where the CPU's f32 solve of the same model does, the model too (the
/// stored values it reads are the ones the last solve wrote), and moves the
/// model.
#[test]
fn an_f32_warm_solve_reads_the_stored_values_the_last_one_wrote() {
    use arael::simple_lm::{LmSession, SparseFaer};
    let state = |s: &DriftRootF| -> Vec<f64> {
        let mut v = vec![s.offset.value as f64];
        for p in s.poses.iter() {
            v.extend([p.s.value, p.p.value.x, p.p.value.y, p.ea.value.x, p.ea.value.y, p.ea.value.z].map(|x| x as f64));
        }
        v
    };
    for d in f32_devices() {
        let name = label(&d);
        let mut s = drift_root_f32();
        let mut session = LmSession::new(SparseFaer::<f32>::from_options(&whole_options(Some(&d))));
        for solve in ["the first solve", "the warm solve"] {
            let mut cpu_model = s.clone();
            let cpu = cpu_model.solve_with(&mut SparseFaer::<f32>::from_options(&whole_options(None)), &to_the_optimum()).unwrap();
            let before = state(&s);
            let r = session.solve(&mut s, &to_the_optimum()).unwrap();
            assert!(looped(session.solver().gpu_report()), "{name}: {solve}");
            let (end, cpu_end) = (r.end_cost as f64, cpu.end_cost as f64);
            assert!((end - cpu_end).abs() <= 1e-5 * cpu_end + 1e-7 * r.start_cost as f64, "{name}: {solve}: {end} against the CPU's {cpu_end}");
            assert_close(&state(&s), &state(&cpu_model), 1e-4, &format!("{name}: {solve}'s model"));
            assert!(state(&s).iter().zip(&before).any(|(a, b)| (a - b).abs() > 1e-3), "{name}: {solve} moves the model");
        }
    }
}

/// A one-coordinate point held near where it was seen, and again under the
/// loss its `kind` picks of `loss_select`'s six.
#[arael::model]
#[arael(constraint(hb, { [(ptk.x - ptk.px) * 0.5] }))]
#[arael(constraint(hb, loss = |s| loss_select(ptk.kind, s, ptk.k2), { [(ptk.x - ptk.px) * 2.0] }))]
#[derive(Clone)]
pub struct PtK<T: Float> {
    pub x: Param<T>,
    pub px: T,
    pub kind: u32,
    pub k2: T,
    pub hb: SelfBlock<PtK<T>, T>,
}

/// A camera of three parameters, each held near where it was seen; its
/// `model` picks which of them an observation reads.
#[arael::model]
#[arael(constraint(hb, { [(camk.f - camk.pf) * 0.3, (camk.k - camk.pk) * 0.3, (camk.c - camk.pc) * 0.3] }))]
#[derive(Clone)]
pub struct CamK<T: Float> {
    pub model: u32,
    pub f: Param<T>,
    pub k: Param<T>,
    pub c: Param<T>,
    pub pf: T,
    pub pk: T,
    pub pc: T,
    pub hb: SelfBlock<CamK<T>, T>,
}

/// An observation whose camera's model picks the residual (model 0 reads
/// f, 1 f and k, any other c: arms writing apart), behind a depth
/// `branch`, under the loss its own `kind` picks.
#[arael::model]
#[arael(constraint(hb, loss = |s| match obsk.kind { 0 => s, _ => loss_cauchy(s, obsk.k2) }, {
    [branch(pt.x, match cam.model {
        0 => pt.x * cam.f - obsk.m,
        1 => pt.x * cam.f * (1.0 + cam.k * pt.x * pt.x) - obsk.m,
        _ => pt.x + cam.c - obsk.m,
    }, 0.0)]
}))]
#[derive(Clone)]
pub struct ObsK<T: Float> {
    #[arael(ref = root.pts)]
    pub pt: Ref<PtK<T>>,
    #[arael(ref = root.cams)]
    pub cam: Ref<CamK<T>>,
    pub m: T,
    pub k2: T,
    pub kind: u32,
    pub hb: CrossBlock<PtK<T>, CamK<T>, T>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct SelWorld {
    pub pts: refs::Vec<PtK<f64>>,
    pub cams: refs::Vec<CamK<f64>>,
    pub obs: std::vec::Vec<ObsK<f64>>,
}

#[arael::model]
#[arael(root, f32)]
#[derive(Clone)]
pub struct SelWorldF {
    pub pts: refs::Vec<PtK<f32>>,
    pub cams: refs::Vec<CamK<f32>>,
    pub obs: std::vec::Vec<ObsK<f32>>,
}

type SelParts<T> = (refs::Vec<PtK<T>>, refs::Vec<CamK<T>>, std::vec::Vec<ObsK<T>>);

/// Four cameras of models 0, 1, 2 and 7 (7 outside the arms: the default),
/// twelve points (two behind the depth `branch`), every camera seeing
/// every point, the measurements the truth plus noise.
fn sel_parts<T: Float>() -> SelParts<T> {
    let v = |x: f64| T::from(x).unwrap();
    let mut rng = Lcg(41);
    let cam_truth = [(0u32, 1.5, 0.1, 0.4), (1, 0.8, 0.2, -0.3), (2, 1.1, -0.1, 0.7), (7, 1.3, 0.05, -0.6)];
    let mut cams = refs::Vec::new();
    for &(model, f, k, c) in &cam_truth {
        cams.push(CamK { model, f: Param::new(v(f * 1.1)), k: Param::new(v(k + 0.05)), c: Param::new(v(c - 0.1)), pf: v(f), pk: v(k), pc: v(c), hb: SelfBlock::new() });
    }
    let pt_truth: Vec<f64> = (0..12).map(|i| if i % 6 == 5 { -0.5 - 0.1 * i as f64 } else { 0.5 + 0.15 * i as f64 }).collect();
    let mut pts = refs::Vec::new();
    for (i, &x) in pt_truth.iter().enumerate() {
        pts.push(PtK { x: Param::new(v(x + 0.05 * rng.uniform())), px: v(x), kind: (i % 6) as u32, k2: v(0.04), hb: SelfBlock::new() });
    }
    let mut obs = std::vec::Vec::new();
    for (i, &x) in pt_truth.iter().enumerate() {
        for (j, &(model, f, k, c)) in cam_truth.iter().enumerate() {
            let pred = match model {
                0 => x * f,
                1 => x * f * (1.0 + k * x * x),
                _ => x + c,
            };
            obs.push(ObsK { pt: pts.ref_at(i), cam: cams.ref_at(j), m: v(pred + 0.01 * rng.uniform()), k2: v(0.25), kind: ((i + j) % 2) as u32, hb: CrossBlock::new() });
        }
    }
    (pts, cams, obs)
}

fn sel_world() -> SelWorld {
    let (pts, cams, obs) = sel_parts();
    SelWorld { pts, cams, obs }
}

fn sel_world_f32() -> SelWorldF {
    let (pts, cams, obs) = sel_parts();
    SelWorldF { pts, cams, obs }
}

/// Index selects in a body (arms writing apart, a default arm taken by a
/// model outside the arms) and picking losses, from instance and entity
/// data: the device assembles as the CPU does and solves to its optimum.
#[test]
fn index_selects_assemble_and_solve_on_the_device_as_on_the_cpu() {
    assembles_and_solves_as_on_the_cpu(sel_world, "index selects");
}

#[test]
fn f32_index_selects_assemble_and_solve_on_the_device_as_on_the_cpu() {
    f32_twin_assembles_and_solves(sel_world, sel_world_f32, whole_options, "f32 index selects");
}

/// A point whose select has no default.
#[arael::model]
#[arael(constraint(hb, { [select(selnan.k, selnan.x - 1.0, selnan.x * 2.0 - 1.0)] }))]
#[derive(Clone)]
pub struct SelNan<T: Float> {
    pub x: Param<T>,
    pub k: u32,
    pub hb: SelfBlock<SelNan<T>, T>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct SelNanRoot {
    pub items: refs::Vec<SelNan<f64>>,
}

#[arael::model]
#[arael(root, f32)]
#[derive(Clone)]
pub struct SelNanRootF {
    pub items: refs::Vec<SelNan<f32>>,
}

/// An index outside a select's arms, with no default: the CPU's solve
/// panics; the device's values turn NaN, and its solve fails with a NaN
/// diagonal at that instance's parameter.
#[test]
fn a_select_index_outside_its_arms_fails_the_device_solve_at_its_parameter() {
    use arael::simple_lm::{DiagonalFault, LmConfig, SolveFailureKind};
    let model = || {
        let mut items = refs::Vec::new();
        for k in [0u32, 1, 7, 0] {
            items.push(SelNan { x: Param::new(0.3), k, hb: SelfBlock::new() });
        }
        SelNanRoot { items }
    };
    let solve = |gpu: Option<&GpuDevice>| {
        let mut s = model();
        let mut x = Vec::new();
        s.serialize(&mut x);
        let mut solver = arael::simple_lm::SparseFaer::<f64>::from_options(&whole_options(gpu));
        arael::simple_lm::lm_solve(&x, &mut solver, &mut s, &LmConfig::<f64>::default())
    };
    assert!(std::panic::catch_unwind(|| solve(None)).is_err(), "the CPU's select panics");
    for d in devices() {
        let failure = solve(Some(&d)).expect_err("the device solve fails");
        assert_eq!(failure.kind, SolveFailureKind::DegenerateDiagonal { param: 2, fault: DiagonalFault::Nan }, "{}: {failure}", label(&d));
    }
}

/// The f32 twin, on every device.
#[test]
fn an_f32_select_index_outside_its_arms_fails_the_device_solve_at_its_parameter() {
    use arael::simple_lm::{DiagonalFault, LmConfig, SolveFailureKind};
    let solve = |gpu: Option<&GpuDevice>| {
        let mut items = refs::Vec::new();
        for k in [0u32, 1, 7, 0] {
            items.push(SelNan { x: Param::new(0.3f32), k, hb: SelfBlock::new() });
        }
        let mut s = SelNanRootF { items };
        let mut x = Vec::new();
        s.serialize(&mut x);
        let mut solver = arael::simple_lm::SparseFaer::<f32>::from_options(&whole_options(gpu));
        arael::simple_lm::lm_solve(&x, &mut solver, &mut s, &LmConfig::<f32>::default())
    };
    assert!(std::panic::catch_unwind(|| solve(None)).is_err(), "the CPU's select panics");
    for d in f32_devices() {
        let failure = solve(Some(&d)).expect_err("the device solve fails");
        assert_eq!(failure.kind, SolveFailureKind::DegenerateDiagonal { param: 2, fault: DiagonalFault::Nan }, "{}: {failure}", label(&d));
    }
}

/// The kernel library's fast atan and atan2 against arael::utils' on the
/// CPU, over signs, zeros, the folds' boundaries and wide magnitudes: the
/// same folds, polynomial and constants, equal to rounding (the device may
/// contract a product and an add into one rounding), in f32 and f64.
#[test]
fn the_device_fast_atan_is_the_cpus() {
    use arael::__gpu::{Arg, Device, Launch, Wide, ASSEMBLY, WIDE};
    const KERNEL: &str = r#"
KERNEL void fast_atans(GLOBAL const double* in, GLOBAL double* out_d, GLOBAL float* out_f, u32 n) {
    const u32 i = global_x();
    if (i >= n) return;
    const double y = in[2 * i], x = in[2 * i + 1];
    out_d[2 * i] = arael_fast_atan(y);
    out_d[2 * i + 1] = arael_fast_atan2(y, x);
    out_f[2 * i] = arael_fast_atan((float)y);
    out_f[2 * i + 1] = arael_fast_atan2((float)y, (float)x);
}
"#;
    if !checks_f64("the device fast atan") {
        return;
    }
    let dev = device();
    let source = format!("{WIDE}\n{ASSEMBLY}\n{KERNEL}");
    let kernel = dev.compile(&source, &format!("{}#define SCALAR double\n", Wide::F64.defines()), "fast_atans").unwrap();
    let mags = [0.0, 1e-8, 0.1, 0.2679491924311227, 0.268, 0.5, 0.57735, 1.0, 1.0000001, 3.7320508, 10.0, 1e6];
    let vals: Vec<f64> = mags.iter().flat_map(|&m| [m, -m]).collect();
    let pairs: Vec<(f64, f64)> = vals.iter().flat_map(|&y| vals.iter().map(move |&x| (y, x))).collect();
    let n = pairs.len();
    let input: Vec<f64> = pairs.iter().flat_map(|&(y, x)| [y, x]).collect();
    let mut inp = dev.alloc(8 * input.len()).unwrap();
    dev.write(&mut inp, 0, arael::__gpu::bytemuck::cast_slice(&input)).unwrap();
    let (out_d, out_f) = (dev.alloc(16 * n).unwrap(), dev.alloc(8 * n).unwrap());
    let args = [Arg::Block(&inp, 0), Arg::Block(&out_d, 0), Arg::Block(&out_f, 0), Arg::U32(n as u32)];
    dev.launch(&kernel, Launch::linear(n as u32, 256), &args).unwrap();
    let (mut d, mut f) = (vec![0f64; 2 * n], vec![0f32; 2 * n]);
    dev.read(&out_d, 0, arael::__gpu::bytemuck::cast_slice_mut(&mut d)).unwrap();
    dev.read(&out_f, 0, arael::__gpu::bytemuck::cast_slice_mut(&mut f)).unwrap();
    for (k, &(y, x)) in pairs.iter().enumerate() {
        let (yf, xf) = (y as f32, x as f32);
        let cpu_d = [arael::utils::fast_atan(y), arael::utils::fast_atan2(y, x)];
        let cpu_f = [arael::utils::fast_atan(yf), arael::utils::fast_atan2(yf, xf)];
        for j in 0..2 {
            assert!((d[2 * k + j] - cpu_d[j]).abs() <= 8.0 * f64::EPSILON, "f64 ({y}, {x}) [{j}]: {} vs {}", d[2 * k + j], cpu_d[j]);
            assert!((f[2 * k + j] - cpu_f[j]).abs() <= 8.0 * f32::EPSILON, "f32 ({y}, {x}) [{j}]: {} vs {}", f[2 * k + j], cpu_f[j]);
        }
    }
}

/// The f32 twin, in a kernel of floats alone (every device's).
#[test]
fn the_device_fast_atan_is_the_cpus_in_f32() {
    use arael::__gpu::{Arg, Device, Launch, Wide, ASSEMBLY, WIDE};
    const KERNEL: &str = r#"
KERNEL void fast_atans(GLOBAL const float* in, GLOBAL float* out, u32 n) {
    const u32 i = global_x();
    if (i >= n) return;
    const float y = in[2 * i], x = in[2 * i + 1];
    out[2 * i] = arael_fast_atan(y);
    out[2 * i + 1] = arael_fast_atan2(y, x);
}
"#;
    let dev = device();
    let source = format!("{WIDE}\n{ASSEMBLY}\n{KERNEL}");
    let kernel = dev.compile(&source, &format!("{}#define SCALAR float\n", Wide::Df32.defines()), "fast_atans").unwrap();
    let mags = [0.0f32, 1e-8, 0.1, 0.2679492, 0.268, 0.5, 0.57735, 1.0, 1.0000001, 3.7320508, 10.0, 1e6];
    let vals: Vec<f32> = mags.iter().flat_map(|&m| [m, -m]).collect();
    let pairs: Vec<(f32, f32)> = vals.iter().flat_map(|&y| vals.iter().map(move |&x| (y, x))).collect();
    let n = pairs.len();
    let input: Vec<f32> = pairs.iter().flat_map(|&(y, x)| [y, x]).collect();
    let mut inp = dev.alloc(4 * input.len()).unwrap();
    dev.write(&mut inp, 0, arael::__gpu::bytemuck::cast_slice(&input)).unwrap();
    let out = dev.alloc(8 * n).unwrap();
    let args = [Arg::Block(&inp, 0), Arg::Block(&out, 0), Arg::U32(n as u32)];
    dev.launch(&kernel, Launch::linear(n as u32, 256), &args).unwrap();
    let mut f = vec![0f32; 2 * n];
    dev.read(&out, 0, arael::__gpu::bytemuck::cast_slice_mut(&mut f)).unwrap();
    for (k, &(y, x)) in pairs.iter().enumerate() {
        let cpu = [arael::utils::fast_atan(y), arael::utils::fast_atan2(y, x)];
        for j in 0..2 {
            assert!((f[2 * k + j] - cpu[j]).abs() <= 8.0 * f32::EPSILON, "({y}, {x}) [{j}]: {} vs {}", f[2 * k + j], cpu[j]);
        }
    }
}

/// A purely symbolic user function (Form A), inlined into the body.
#[arael::function]
fn sq_dev(x: arael::sym::E) -> arael::sym::E {
    x * x
}

/// A typed user function (Form C), inlined into the body.
#[arael::function]
fn offset_dev(p: arael::sym::vect2sym, l: arael::sym::vect2sym) -> arael::sym::vect2sym {
    l - p
}

/// A 2D pose held near where it was seen.
#[arael::model]
#[arael(constraint(hb, { [(poseb.pos.x - poseb.px) * 0.2, (poseb.pos.y - poseb.py) * 0.2, (poseb.th - poseb.pth) * 0.2] }))]
#[derive(Clone)]
pub struct PoseB<T: Float> {
    pub pos: Param<vect2<T>>,
    pub th: Param<T>,
    pub px: T,
    pub py: T,
    pub pth: T,
    pub hb: SelfBlock<PoseB<T>, T>,
}

/// A landmark at a known place seen from a pose by bearing and squared
/// range, through the user functions; the root's atan2 the fast one.
#[arael::model]
#[arael(constraint(p.hb, {
    let d = offset_dev(p.pos, bearing.l);
    [rad_diff(atan2(d.y, d.x) - p.th, bearing.b) * 20.0, (sq_dev(d.x) + sq_dev(d.y) - bearing.r2) * 0.5]
}))]
#[derive(Clone)]
pub struct Bearing<T: Float> {
    #[arael(ref = root.poses)]
    pub p: Ref<PoseB<T>>,
    pub l: vect2<T>,
    pub b: T,
    pub r2: T,
}

#[arael::model]
#[arael(root, fast_atan)]
#[derive(Clone)]
pub struct BearingWorld {
    pub poses: refs::Vec<PoseB<f64>>,
    pub bearings: std::vec::Vec<Bearing<f64>>,
}

#[arael::model]
#[arael(root, f32, fast_atan)]
#[derive(Clone)]
pub struct BearingWorldF {
    pub poses: refs::Vec<PoseB<f32>>,
    pub bearings: std::vec::Vec<Bearing<f32>>,
}

/// Six poses on a circle seeing five landmarks, the measurements the truth
/// plus noise, the poses moved off it.
fn bearing_parts<T: Float>() -> (refs::Vec<PoseB<T>>, std::vec::Vec<Bearing<T>>) {
    let f = |v: f64| T::from(v).unwrap();
    let mut rng = Lcg(61);
    let truth: Vec<(f64, f64, f64)> = (0..6).map(|k| {
        let a = k as f64;
        (3.0 * a.cos(), 3.0 * a.sin(), a + 1.2)
    }).collect();
    let marks = [(0.5, 0.3), (-1.0, 1.5), (2.0, -1.0), (-2.5, -2.0), (4.5, 1.0)];
    let mut poses = refs::Vec::new();
    for &(x, y, th) in &truth {
        poses.push(PoseB {
            pos: Param::new(vect2::new(f(x + 0.1 * rng.uniform()), f(y + 0.1 * rng.uniform()))),
            th: Param::new(f(th + 0.05 * rng.uniform())),
            px: f(x),
            py: f(y),
            pth: f(th),
            hb: SelfBlock::new(),
        });
    }
    let mut bearings = std::vec::Vec::new();
    for (k, &(x, y, th)) in truth.iter().enumerate() {
        for &(lx, ly) in &marks {
            let (dx, dy) = (lx - x, ly - y);
            bearings.push(Bearing {
                p: poses.ref_at(k),
                l: vect2::new(f(lx), f(ly)),
                b: f(arael::utils::rad_diff(dy.atan2(dx), th) + 0.002 * rng.uniform()),
                r2: f(dx * dx + dy * dy + 0.01 * rng.uniform()),
            });
        }
    }
    (poses, bearings)
}

fn bearing_world() -> BearingWorld {
    let (poses, bearings) = bearing_parts();
    BearingWorld { poses, bearings }
}

fn bearing_world_f32() -> BearingWorldF {
    let (poses, bearings) = bearing_parts();
    BearingWorldF { poses, bearings }
}

/// A root's fast atan2 and user functions with a symbolic body (inlined)
/// assemble on the device as on the CPU and solve to its optimum.
#[test]
fn fast_atan_and_symbolic_user_functions_assemble_and_solve_on_the_device_as_on_the_cpu() {
    assembles_and_solves_as_on_the_cpu(bearing_world, "fast atan2 and user functions");
}

#[test]
fn f32_fast_atan_and_symbolic_user_functions_assemble_and_solve_on_the_device_as_on_the_cpu() {
    f32_twin_assembles_and_solves(bearing_world, bearing_world_f32, whole_options, "f32 fast atan2 and user functions");
}

/// A user function whose value is Rust code (Form B): no C++ form.
#[arael::function(opaque_dev, derivs = [x * 0.0 + 1.0])]
fn opaque_dev_eval(x: f64) -> f64 {
    x
}

#[arael::model]
#[arael(constraint(hb, { [opaque_dev(opaquee.x) - 1.0] }))]
#[derive(Clone)]
pub struct OpaqueE {
    pub x: Param<f64>,
    pub hb: SelfBlock<OpaqueE>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct OpaqueRoot {
    pub items: refs::Vec<OpaqueE>,
}

#[test]
fn a_user_function_of_rust_code_has_no_device_form() {
    let s = OpaqueRoot { items: refs::Vec::new() };
    let why = LmProblemInternals::<f64>::device_unsupported(&s).expect("a Rust-coded user function has no device form");
    assert!(why.contains("OpaqueE") && why.contains("opaque_dev_eval") && why.contains("no C++ form"), "{why}");
}

/// Free buffers count towards the reservation but not the live peak.
#[test]
fn a_fresh_solver_excludes_free_blocks_from_the_device_peak() {
    use arael::simple_lm::SparseFaer;
    for d in devices() {
        let solve = |nc: usize, np: usize| {
            let (cameras, points, observations) = consistent_scene_of::<f64>(nc, np, 7);
            let mut s = Scene { cameras, points, observations };
            let mut solver = SparseFaer::<f64>::from_options(&options(Some(&d), true));
            let cfg = arael::simple_lm::LmConfig::<f64> { max_iters: 3, ..Default::default() };
            s.solve_with(&mut solver, &cfg).unwrap().gpu.expect("a GPU was given")
        };
        let large = solve(12, 400);
        assert!(large.peak_bytes > 0 && large.peak_bytes <= large.reserved_bytes, "{}: {large:?}", label(&d));
        let small = solve(4, 40);
        assert!(small.peak_bytes > 0 && 2 * small.peak_bytes < large.peak_bytes, "{}: {small:?} after {large:?}", label(&d));
        assert_eq!(small.peak_bytes, d.peak_bytes(), "{}", label(&d));
        assert!(small.reserved_bytes >= large.peak_bytes, "{}: the buffers of the large solve are kept", label(&d));
        assert_eq!(d.live_bytes(), 0, "{}: the solvers are gone", label(&d));
    }
}

/// An invalidated session still holds the previous structure at solve entry.
#[test]
fn the_device_peak_includes_live_blocks_at_session_entry() {
    use arael::simple_lm::{LmConfig, LmSession, SparseFaer};
    for d in f32_devices() {
        let mut session = LmSession::new(SparseFaer::<f32>::from_options(&options(Some(&d), true)));
        let mut solve = |nc, np| {
            let (cameras, points, observations) = consistent_scene_of::<f32>(nc, np, 7);
            let mut s = SceneF { cameras, points, observations };
            session.invalidate();
            session.solve(&mut s, &LmConfig { max_iters: 3, ..Default::default() }).unwrap().gpu.unwrap()
        };
        solve(12, 400);
        let held = d.live_bytes();
        let first = solve(4, 40);
        assert!(first.peak_bytes >= held && held > d.live_bytes(), "{}: {held} at entry, {first:?}", label(&d));
        let next = solve(4, 40);
        assert!(next.peak_bytes < held, "{}: {held} before rebuilding, {next:?}", label(&d));
        assert_eq!(next.peak_bytes, d.peak_bytes());
    }
}

/// A solve's GPU report ([`LmResult::gpu`], the solver's `gpu_report`): no
/// report without a GPU; the device named, with the loop on it and memory
/// reserved; the assembly on the host as asked; and on the CPU because the
/// root has no device form, with the reason.
#[test]
fn a_solve_reports_what_ran_on_its_gpu() {
    use arael::simple_lm::{HostAssembly, SparseFaer};
    let solve = |opts: &arael::simple_lm::SparseFaerOptions| {
        let (cameras, points, observations) = consistent_scene::<f64>();
        let mut s = Scene { cameras, points, observations };
        let mut solver = SparseFaer::<f64>::from_options(opts);
        assert_eq!(solver.gpu_report(), None, "nothing before the first compute");
        let r = s.solve_with(&mut solver, &arael::simple_lm::LmConfig::<f64> { max_iters: 5, ..Default::default() }).unwrap();
        assert_eq!(r.gpu, solver.gpu_report(), "the result carries the solver's report");
        r.gpu
    };
    assert_eq!(solve(&options(None, true)), None);
    for d in devices() {
        let g = solve(&options(Some(&d), true)).expect("a GPU was given");
        assert_eq!((g.backend, g.index, g.wide), (d.backend(), d.index(), d.wide()), "{}", label(&d));
        assert!(!g.name.is_empty() && !g.target.is_empty(), "{}: {g:?}", label(&d));
        assert_eq!(g.work, GpuWork::Loop, "{}", label(&d));
        assert!(g.solve == Some(arael::simple_lm::GpuSolve::Factor { f32: false }) && !g.f32_system, "{}: an f64 solve", label(&d));
        assert!(g.reserved_bytes > 0 && g.buffers_created > 0, "{}: {g:?}", label(&d));
        assert_eq!(g.reserved_bytes, d.reserved_bytes(), "{}", label(&d));
        // in use at the peak: some of what is reserved
        assert!(g.peak_bytes > 0 && g.peak_bytes <= g.reserved_bytes, "{}: {g:?}", label(&d));
        assert_eq!(g.peak_bytes, d.peak_bytes(), "{}", label(&d));

        let g = solve(&options(Some(&d), false)).unwrap();
        assert_eq!(g.work, GpuWork::Solves(HostAssembly::Asked), "{}", label(&d));

        let mut items = refs::Vec::new();
        for k in 0..4 {
            items.push(OpaqueE { x: Param::new(0.25 * k as f64), hb: SelfBlock::new() });
        }
        let mut s = OpaqueRoot { items };
        let mut solver = SparseFaer::<f64>::from_options(&whole_options(Some(&d)));
        let r = s.solve_with(&mut solver, &arael::simple_lm::LmConfig::<f64> { max_iters: 5, ..Default::default() }).unwrap();
        let GpuWork::Solves(HostAssembly::NoDeviceForm(why)) = r.gpu.expect("a GPU was given").work else {
            panic!("{}: a root without a device form assembles on the CPU", label(&d));
        };
        assert!(why.contains("opaque_dev_eval"), "{}: {why}", label(&d));
    }
}

/// A timed device solve's setup has the device's parts: its plan of the
/// reduction and the device assembly's layout, on the reduced route and on
/// the whole-system one.
#[test]
fn a_timed_device_solve_itemises_the_devices_setup() {
    let cfg = arael::simple_lm::LmConfig::<f64> { max_iters: 5, gather_timing: true, ..Default::default() };
    for d in devices() {
        let (cameras, points, observations) = consistent_scene::<f64>();
        let mut s = Scene { cameras, points, observations };
        let r = s.solve_with(&mut arael::simple_lm::SparseFaer::<f64>::from_options(&options(Some(&d), true)), &cfg).unwrap();
        let t = r.timing.as_ref().unwrap();
        let setup = t.setup.expect("the sparse backend times its setup");
        assert!(!setup.gpu_plan.is_zero() && !setup.gpu_layout.is_zero() && !setup.factor.is_zero(), "{}: {setup:?}", label(&d));
        assert!(setup.total() <= t.analysis, "{}: {setup:?} within {:?}", label(&d), t.analysis);
        // the device loop's later linearizations do not go through
        // `compute`: one analysis, its setup counted once
        assert_eq!(t.analysis_count, 1, "{}", label(&d));
        assert!(r.report().contains("gpu plan ") && r.report().contains("gpu layout "), "{}:\n{}", label(&d), r.report());

        let (poses, edges, prior) = pose_graph::<f64>(40, 3);
        let mut s = Graph2D { poses, edges, prior };
        let r = s.solve_with(&mut arael::simple_lm::SparseFaer::<f64>::from_options(&whole_options(Some(&d))), &cfg).unwrap();
        let t = r.timing.as_ref().unwrap();
        let setup = t.setup.expect("the sparse backend times its setup");
        assert!(!setup.gpu_plan.is_zero() && !setup.gpu_layout.is_zero() && !setup.factor.is_zero(), "{}, whole: {setup:?}", label(&d));
        assert!(setup.weighing.is_zero() && setup.total() <= t.analysis, "{}, whole: {setup:?} within {:?}", label(&d), t.analysis);
    }
}

/// A timed device solve reports the device's own time (`LmTiming::gpu`),
/// from stamps in its queue: every attempt timed, and with the device
/// assembly every linearization, which the host's phases see only as
/// waits. With the assembly on the host the attempts alone. An untimed
/// solve stamps nothing, and a CPU solve has no device time.
#[test]
fn a_timed_device_solve_reports_the_devices_time() {
    let solve = |opts: &arael::simple_lm::SparseFaerOptions, timed: bool| {
        let (cameras, points, observations) = consistent_scene::<f64>();
        let mut s = Scene { cameras, points, observations };
        let cfg = arael::simple_lm::LmConfig::<f64> { max_iters: 12, gather_timing: timed, ..Default::default() };
        s.solve_with(&mut arael::simple_lm::SparseFaer::<f64>::from_options(opts), &cfg).unwrap()
    };
    assert_eq!(solve(&options(None, true), true).timing.unwrap().gpu, None, "no device, no device time");
    for d in devices() {
        assert!(solve(&options(Some(&d), true), false).timing.is_none(), "{}", label(&d));

        let r = solve(&options(Some(&d), true), true);
        let t = r.timing.as_ref().unwrap();
        let g = t.gpu.unwrap_or_else(|| panic!("{}: a timed device solve", label(&d)));
        assert_eq!(g.attempt_count, r.iterations, "{}: every attempt timed", label(&d));
        // the first linearization and one after each accepted step that
        // another attempt followed
        assert!(g.assembly_count >= 1 && g.assembly_count <= r.accepted_iterations + 1, "{}: {g:?} of {} accepted", label(&d), r.accepted_iterations);
        assert!(!g.assembly.is_zero() && !g.attempts.is_zero(), "{}: {g:?}", label(&d));
        assert!(g.assembly + g.attempts <= t.total, "{}: {g:?} within {:?}", label(&d), t.total);
        assert!(g.cg.is_zero() && g.cg_rounds == 0, "{}: a factor has no iterations to time, {g:?}", label(&d));
        // the loop on the device: the host's rows say what the host does,
        // the trial cost and the accepted step have none, and the device's
        // own time has both its parts
        let text = r.report();
        let rows: Vec<&str> = text.lines().filter(|l| l.starts_with("    ") && !l.starts_with("     ")).filter_map(|l| l.split("  ").find(|w| !w.is_empty())).map(str::trim).collect();
        assert_eq!(rows, ["analysis", "queueing", "device wait", "on the device", "steps"], "{}:\n{text}", label(&d));
        assert!(text.contains(&format!("ms in {} calls, attempts ", g.assembly_count)) && text.contains(&format!("ms in {} calls\n", g.attempt_count)), "{}:\n{text}", label(&d));

        let r = solve(&options(Some(&d), false), true);
        let g = r.timing.as_ref().unwrap().gpu.unwrap_or_else(|| panic!("{}: a timed device solve", label(&d)));
        assert_eq!((g.assembly_count, g.attempt_count), (0, r.iterations), "{}: the host assembles", label(&d));
        assert!(g.assembly.is_zero() && !g.attempts.is_zero(), "{}: {g:?}", label(&d));
        // the host assembles and evaluates the trial costs: its rows keep
        // their names, and the device's row has its attempts alone
        let text = r.report();
        let rows: Vec<&str> = text.lines().filter(|l| l.starts_with("    ") && !l.starts_with("     ")).filter_map(|l| l.split("  ").find(|w| !w.is_empty())).map(str::trim).collect();
        assert_eq!(rows, ["analysis", "assembly", "linear solve", "cost eval", "advance", "on the device", "steps"], "{}:\n{text}", label(&d));
        assert!(text.contains("ms  attempts ") && !text.contains("ms  assembly "), "{}:\n{text}", label(&d));
    }
}

/// Data fields whose paths look alike once spelled as record fields:
/// `p.x` and `p_x` of an entity, `q.x` and `q_x` of the root.
#[arael::model]
#[arael(constraint(hb, { [(clash.x - clash.p.x - clash.p_x) * 2.0, (clash.x - clash.p.x - clash.p_x) * (root.q.x - root.q_x)] }))]
#[derive(Clone)]
pub struct Clash<T: Float> {
    pub x: Param<T>,
    pub p: vect2<T>,
    pub p_x: T,
    pub hb: SelfBlock<Clash<T>, T>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct ClashRoot {
    pub items: refs::Vec<Clash<f64>>,
    pub q: vect2<f64>,
    pub q_x: f64,
}

#[arael::model]
#[arael(root, f32)]
#[derive(Clone)]
pub struct ClashRootF {
    pub items: refs::Vec<Clash<f32>>,
    pub q: vect2<f32>,
    pub q_x: f32,
}

fn clash_items<T: Float>() -> refs::Vec<Clash<T>> {
    let f = |v: f64| T::from(v).unwrap();
    let mut items = refs::Vec::new();
    for k in 0..5 {
        let t = 0.4 * k as f64;
        items.push(Clash { x: Param::new(f(t + 0.2)), p: vect2::new(f(t), f(-1.0)), p_x: f(0.1 * t), hb: SelfBlock::new() });
    }
    items
}

fn clash_root() -> ClashRoot {
    ClashRoot { items: clash_items(), q: vect2::new(0.7, 9.0), q_x: -0.2 }
}

fn clash_root_f32() -> ClashRootF {
    ClashRootF { items: clash_items(), q: vect2::new(0.7, 9.0), q_x: -0.2 }
}

/// Paths that spell alike as record fields (`p.x`, `p_x`) take a field
/// each; the model builds (it did not, with or without the `gpu`
/// feature) and assembles on the device as on the CPU.
#[test]
fn data_fields_of_alike_names_assemble_and_solve_on_the_device_as_on_the_cpu() {
    assembles_and_solves_as_on_the_cpu(clash_root, "alike names");
}

#[test]
fn f32_data_fields_of_alike_names_assemble_and_solve_on_the_device_as_on_the_cpu() {
    f32_twin_assembles_and_solves(clash_root, clash_root_f32, whole_options, "f32 alike names");
}

/// Optional data of an entity, read under a guard on it.
#[arael::model]
#[derive(Clone)]
pub struct Extra<T: Float> {
    pub off: T,
}

#[arael::model]
#[arael(constraint(hb, { [(optent.x - optent.px) * 0.5] }))]
#[arael(constraint(hb, guard = self.has_extra, { [(optent.x - optent.extra.off) * 2.0] }))]
#[arael(constraint(hb, guard = root.has_bias, { [(optent.x - optent.px) * root.bias.off] }))]
#[derive(Clone)]
pub struct OptEnt<T: Float> {
    pub x: Param<T>,
    pub px: T,
    pub extra: Option<Extra<T>>,
    pub has_extra: bool,
    pub hb: SelfBlock<OptEnt<T>, T>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct OptRoot {
    pub items: refs::Vec<OptEnt<f64>>,
    pub bias: Option<Extra<f64>>,
    pub has_bias: bool,
}

#[arael::model]
#[arael(root, f32)]
#[derive(Clone)]
pub struct OptRootF {
    pub items: refs::Vec<OptEnt<f32>>,
    pub bias: Option<Extra<f32>>,
    pub has_bias: bool,
}

/// Six entities, every other one with its optional data.
fn opt_items<T: Float>() -> refs::Vec<OptEnt<T>> {
    let mut items = refs::Vec::new();
    for k in 0..6 {
        let some = k % 2 == 0;
        let px = T::from(0.3 * k as f64).unwrap();
        items.push(OptEnt {
            x: Param::new(px + T::from(0.2).unwrap()),
            px,
            extra: some.then(|| Extra { off: px }),
            has_extra: some,
            hb: SelfBlock::new(),
        });
    }
    items
}

/// [`opt_items`], the root's optional data present or not.
fn opt_root(bias: bool) -> OptRoot {
    OptRoot { items: opt_items(), bias: bias.then(|| Extra { off: 0.4 }), has_bias: bias }
}

fn opt_root_f32(bias: bool) -> OptRootF {
    OptRootF { items: opt_items(), bias: bias.then(|| Extra { off: 0.4 }), has_bias: bias }
}

/// Optional data of entities and of the root read under guards on it:
/// the device writes what a `None` leaves as NaN, which no kept instance
/// reads (it panicked writing it), and assembles as the CPU does.
#[test]
fn optional_data_read_under_a_guard_assembles_and_solves_on_the_device_as_on_the_cpu() {
    assembles_and_solves_as_on_the_cpu(|| opt_root(true), "the root's data present");
    assembles_and_solves_as_on_the_cpu(|| opt_root(false), "the root's data absent");
}

#[test]
fn f32_optional_data_read_under_a_guard_assembles_and_solves_on_the_device_as_on_the_cpu() {
    f32_twin_assembles_and_solves(|| opt_root(true), || opt_root_f32(true), whole_options, "f32, the root's data present");
    f32_twin_assembles_and_solves(|| opt_root(false), || opt_root_f32(false), whole_options, "f32, the root's data absent");
}

/// A component whose value follows a reference its `update` moves after
/// every accepted step (`ref_c`), which the device cannot run: its caches
/// are computed from data, not from parameters alone.
#[arael::model]
#[arael(component)]
#[derive(Clone)]
pub struct Moved {
    pub ref_c: f64,
    pub d: Param<f64>,
    #[arael(symbolic = ref_c + d)]
    pub c: f64,
}

impl arael::model::Component for Moved {
    fn start(&mut self) {
        self.ref_c = self.c;
        self.d.value = 0.0;
    }
    fn update(&mut self) {
        self.ref_c += self.d.value;
        self.d.value = 0.0;
    }
    fn finish(&mut self) {
        self.c = self.ref_c + self.d.value;
    }
}

#[arael::model]
#[arael(constraint(hb, { [movedholder.m.c - 2.0] }))]
#[derive(Clone)]
pub struct MovedHolder {
    pub m: Moved,
    pub hb: SelfBlock<MovedHolder>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct MovedRoot {
    pub items: refs::Vec<MovedHolder>,
}

/// A `compute =` field read by a body: Rust code reassigns it on every
/// update, which the device cannot run.
#[arael::model]
#[arael(constraint(hb, { [computed.c - 1.0] }))]
#[derive(Clone)]
pub struct Computed {
    pub w: Param<f64>,
    #[arael(compute = w.exp())]
    pub c: f64,
    pub hb: SelfBlock<Computed>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct ComputedRoot {
    pub items: refs::Vec<Computed>,
}

/// A stored parameter value inside a component read by a body: the
/// component's update stores it between steps (`Moved::update` zeroes
/// `d.value`), which the device cannot follow.
#[arael::model]
#[arael(constraint(hb, { [(storedholder.m.d - storedholder.m.d_value) * 2.0] }))]
#[derive(Clone)]
pub struct StoredHolder {
    pub m: Moved,
    pub hb: SelfBlock<StoredHolder>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct StoredRoot {
    pub items: refs::Vec<StoredHolder>,
}

#[test]
fn a_constraint_reading_state_the_device_does_not_compute_has_no_device_form() {
    let s = MovedRoot { items: refs::Vec::new() };
    let why = LmProblemInternals::<f64>::device_unsupported(&s).expect("a cache over moved data has no device form");
    assert!(why.contains("MovedHolder") && why.contains("m.c") && why.contains("m.ref_c"), "{why}");
    let s = ComputedRoot { items: refs::Vec::new() };
    let why = LmProblemInternals::<f64>::device_unsupported(&s).expect("a `compute =` field has no device form");
    assert!(why.contains("Computed") && why.contains("computed.c") && why.contains("compute ="), "{why}");
    let s = StoredRoot { items: refs::Vec::new() };
    let why = LmProblemInternals::<f64>::device_unsupported(&s).expect("a stored value inside a component has no device form");
    assert!(why.contains("StoredHolder") && why.contains("storedholder.m.d.value") && why.contains("inside the component"), "{why}");
}

/// A Sim(3) pose (`ScaledTransformParam`): its pose a transform's reference
/// kind, its scale `exp(log_s)` a cache over an absolute parameter. Three
/// known points seen from it.
#[arael::model]
#[arael(constraint(hb, {
    let r = simpose.stp.rotation_matrix;
    let t = simpose.stp.translation;
    let s = simpose.stp.scale_factor;
    let p1 = r * simpose.x1 * s + t;
    let p2 = r * simpose.x2 * s + t;
    let p3 = r * simpose.x3 * s + t;
    [p1.x - simpose.m1.x, p1.y - simpose.m1.y, p1.z - simpose.m1.z,
     p2.x - simpose.m2.x, p2.y - simpose.m2.y, p2.z - simpose.m2.z,
     p3.x - simpose.m3.x, p3.y - simpose.m3.y, p3.z - simpose.m3.z]
}))]
#[derive(Clone)]
pub struct SimPose<T: Float> {
    pub stp: arael::transform::ScaledTransformParam<T>,
    pub x1: vect3<T>,
    pub x2: vect3<T>,
    pub x3: vect3<T>,
    pub m1: vect3<T>,
    pub m2: vect3<T>,
    pub m3: vect3<T>,
    pub hb: SelfBlock<SimPose<T>, T>,
}

/// The relative translation, rotation and log scale between two Sim(3)
/// poses.
#[arael::model]
#[arael(constraint(hb, {
    let ra = a.stp.rotation_matrix;
    let dt = ra.transpose() * (b.stp.translation - a.stp.translation) - simlink.dt;
    let dr = simlink.rmeas_t * (ra.transpose() * b.stp.rotation_matrix);
    let c1 = dr * vect3sym::from_components(1.0, 0.0, 0.0);
    let c2 = dr * vect3sym::from_components(0.0, 1.0, 0.0);
    let c3 = dr * vect3sym::from_components(0.0, 0.0, 1.0);
    [dt.x, dt.y, dt.z,
     (c2.z - c3.y) * 0.5, (c3.x - c1.z) * 0.5, (c1.y - c2.x) * 0.5,
     b.stp.log_s - a.stp.log_s - simlink.dls]
}))]
#[derive(Clone)]
pub struct SimLink<T: Float> {
    #[arael(ref = root.poses)]
    pub a: Ref<SimPose<T>>,
    #[arael(ref = root.poses)]
    pub b: Ref<SimPose<T>>,
    pub dt: vect3<T>,
    pub rmeas_t: arael::matrix::matrix3<T>,
    pub dls: T,
    pub hb: CrossBlock<SimPose<T>, SimPose<T>, T>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct SimWorld {
    pub poses: refs::Vec<SimPose<f64>>,
    pub links: std::vec::Vec<SimLink<f64>>,
}

#[arael::model]
#[arael(root, f32)]
#[derive(Clone)]
pub struct SimWorldF {
    pub poses: refs::Vec<SimPose<f32>>,
    pub links: std::vec::Vec<SimLink<f32>>,
}

fn sim_world() -> SimWorld {
    let (poses, links) = sim_parts();
    SimWorld { poses, links }
}

fn sim_world_f32() -> SimWorldF {
    let (poses, links) = sim_parts();
    SimWorldF { poses, links }
}

/// Six Sim(3) poses along a turning path, each seeing three known points,
/// links between neighbours and one closing the loop, the measurements the
/// truth plus noise, the poses moved off it; the first pose fixed.
fn sim_parts<T: Float>() -> (refs::Vec<SimPose<T>>, std::vec::Vec<SimLink<T>>) {
    use arael::quatern::quaternd;
    use arael::vect::vect3d;
    let f = |v: f64| T::from(v).unwrap();
    let mut rng = Lcg(51);
    let truth: Vec<(vect3d, quaternd, f64)> = (0..6)
        .map(|i| {
            let th = i as f64 * 0.4;
            let q = (quaternd::from_axis_angle(vect3d::new(0.0, 0.0, 1.0), th * 0.9) * quaternd::from_axis_angle(vect3d::new(1.0, 0.0, 0.0), 0.15 * th)).unit();
            (vect3d::new(i as f64 * 1.1, 0.2 * th.sin(), -0.1 * th), q, 1.0 + 0.06 * i as f64)
        })
        .collect();
    let jitter = |rng: &mut Lcg, s: f64| vect3d::new(s * rng.uniform(), s * rng.uniform(), s * rng.uniform());
    let xs = [vect3d::new(1.0, 0.0, 0.0), vect3d::new(0.0, 1.0, 0.5), vect3d::new(0.3, -0.4, 1.0)];
    let mut poses = refs::Vec::new();
    for (k, &(t, q, s)) in truth.iter().enumerate() {
        let r = q.rotation_matrix();
        let m: Vec<vect3d> = xs.iter().map(|&x| r * x * s + t + jitter(&mut rng, 0.01)).collect();
        let stp = if k == 0 {
            arael::transform::ScaledTransformParam::fixed(t.cast(), q.cast(), f(s))
        } else {
            let dq = quaternd::from_rotation_vector(jitter(&mut rng, 0.05));
            arael::transform::ScaledTransformParam::new((t + jitter(&mut rng, 0.05)).cast(), (q * dq).unit().cast(), f(s * 1.05))
        };
        let (x, m) = (|k: usize| xs[k].cast(), |k: usize| m[k].cast());
        poses.push(SimPose { stp, x1: x(0), x2: x(1), x3: x(2), m1: m(0), m2: m(1), m3: m(2), hb: SelfBlock::new() });
    }
    let mut links = std::vec::Vec::new();
    for (a, b) in (0..6).map(|a| (a, (a + 1) % 6)) {
        let ((ta, qa, sa), (tb, qb, sb)) = (truth[a], truth[b]);
        let ra = qa.rotation_matrix();
        links.push(SimLink {
            a: poses.ref_at(a),
            b: poses.ref_at(b),
            dt: (ra.transpose() * (tb - ta) + jitter(&mut rng, 0.01)).cast(),
            rmeas_t: (ra.transpose() * qb.rotation_matrix()).transpose().cast(),
            dls: f(sb.ln() - sa.ln() + 0.002 * rng.uniform()),
            hb: CrossBlock::new(),
        });
    }
    (poses, links)
}

/// A `#[arael(symbolic = exp(w))]` field of an entity: the body reads its
/// cache, which the device computes from the parameter as it goes (the
/// stored field follows the parameter between steps).
#[arael::model]
#[arael(constraint(hb, { [(curvee.target - curvee.base * curvee.scale) * curvee.isigma] }))]
#[derive(Clone)]
pub struct CurveE<T: Float> {
    pub w: Param<T>,
    pub base: T,
    pub target: T,
    pub isigma: T,
    #[arael(symbolic = exp(w))]
    pub scale: T,
    pub hb: SelfBlock<CurveE<T>, T>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct CurvesE {
    pub curves: refs::Vec<CurveE<f64>>,
}

#[arael::model]
#[arael(root, f32)]
#[derive(Clone)]
pub struct CurvesEF {
    pub curves: refs::Vec<CurveE<f32>>,
}

fn curve_e_list<T: Float>() -> refs::Vec<CurveE<T>> {
    let f = |v: f64| T::from(v).unwrap();
    let mut curves = refs::Vec::new();
    for k in 0..6 {
        let (base, w) = (1.0 + 0.5 * k as f64, 0.3 * k as f64 - 0.7);
        curves.push(CurveE { w: Param::new(f(w + 0.3)), base: f(base), target: f(base * w.exp()), isigma: f(1.5), scale: T::zero(), hb: SelfBlock::new() });
    }
    curves
}

fn curves_e() -> CurvesE {
    CurvesE { curves: curve_e_list() }
}

fn curves_e_f32() -> CurvesEF {
    CurvesEF { curves: curve_e_list() }
}

/// A user component over parameters alone: its caches, values and a
/// declared derivative, computed by the device from the parameters.
#[arael::model]
#[arael(component)]
#[derive(Clone)]
pub struct Polar<T: Float> {
    pub r: Param<T>,
    pub th: Param<T>,
    #[arael(symbolic = r * cos(th))]
    pub x: T,
    #[arael(symbolic = r * sin(th))]
    pub y: T,
    #[arael(deriv = x, by = th)]
    pub x_th: [T; 1],
}

impl<T: Float> arael::model::Component for Polar<T> {}

#[arael::model]
#[arael(constraint(hb, { [(beacon.polar.x - beacon.mx) * 2.0, (beacon.polar.y - beacon.my) * 2.0, (beacon.polar.r - beacon.mr) * 0.5] }))]
#[derive(Clone)]
pub struct Beacon<T: Float> {
    pub polar: Polar<T>,
    pub mx: T,
    pub my: T,
    pub mr: T,
    pub hb: SelfBlock<Beacon<T>, T>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct Beacons {
    pub beacons: refs::Vec<Beacon<f64>>,
}

#[arael::model]
#[arael(root, f32)]
#[derive(Clone)]
pub struct BeaconsF {
    pub beacons: refs::Vec<Beacon<f32>>,
}

fn beacon_list<T: Float>() -> refs::Vec<Beacon<T>> {
    let f = |v: f64| T::from(v).unwrap();
    let mut rng = Lcg(52);
    let mut beacons = refs::Vec::new();
    for k in 0..6 {
        let (r, th) = (1.0 + 0.4 * k as f64, 0.5 * k as f64 - 1.0);
        beacons.push(Beacon {
            polar: Polar { r: Param::new(f(r + 0.1)), th: Param::new(f(th - 0.1)), x: T::zero(), y: T::zero(), x_th: [T::zero()] },
            mx: f(r * th.cos() + 0.01 * rng.uniform()),
            my: f(r * th.sin() + 0.01 * rng.uniform()),
            mr: f(r),
            hb: SelfBlock::new(),
        });
    }
    beacons
}

fn beacons() -> Beacons {
    Beacons { beacons: beacon_list() }
}

fn beacons_f32() -> BeaconsF {
    BeaconsF { beacons: beacon_list() }
}

/// `symbolic =` and `deriv =` caches over parameters, on an entity and in a
/// user component, and the `ScaledTransformParam` (a transform's pose and
/// a scale cache): the device computes them, assembles as the CPU does and
/// solves to its optimum.
#[test]
fn caches_over_parameters_assemble_and_solve_on_the_device_as_on_the_cpu() {
    assembles_and_solves_as_on_the_cpu(curves_e, "a symbolic field of an entity");
    assembles_and_solves_as_on_the_cpu(beacons, "a user component");
    assembles_and_solves_as_on_the_cpu(sim_world, "Sim(3) poses");
    // the device's re-centred references handed back to the model
    let solved = |gpu: Option<&GpuDevice>| {
        let mut s = sim_world();
        let mut x = Vec::new();
        s.serialize(&mut x);
        let mut solver = arael::simple_lm::SparseFaer::<f64>::from_options(&whole_options(gpu));
        let cfg = arael::simple_lm::LmConfig::<f64> { max_iters: 50, ..Default::default() };
        let r = arael::simple_lm::lm_solve(&x, &mut solver, &mut s, &cfg).unwrap();
        s.deserialize(&r.x);
        s.poses
            .iter()
            .flat_map(|p| {
                let (t, q) = (p.stp.translation, p.stp.rotation);
                [t.x, t.y, t.z, q.t, q.v.x, q.v.y, q.v.z, p.stp.scale]
            })
            .collect::<Vec<f64>>()
    };
    let cpu = solved(None);
    for d in devices() {
        assert_close(&solved(Some(&d)), &cpu, 1e-7, &format!("{}: the Sim(3) poses written back", label(&d)));
    }
}

/// The f32 twin: the caches and the Sim(3) poses on every device, the
/// device's re-centred references written back into the model.
#[test]
fn f32_caches_over_parameters_assemble_and_solve_on_the_device_as_on_the_cpu() {
    use arael::simple_lm::SparseFaer;
    f32_twin_assembles_and_solves(curves_e, curves_e_f32, whole_options, "f32, a symbolic field of an entity");
    f32_twin_assembles_and_solves(beacons, beacons_f32, whole_options, "f32, a user component");
    f32_twin_assembles_and_solves(sim_world, sim_world_f32, whole_options, "f32 Sim(3) poses");
    for d in f32_devices() {
        let mut s = sim_world_f32();
        let r = s.solve_with(&mut SparseFaer::<f32>::from_options(&whole_options(Some(&d))), &to_the_optimum()).unwrap();
        left_behind_costs(&mut s, &r, &format!("{}: the Sim(3) poses written back", label(&d)));
    }
}

/// The plane SLAM model of benchmarks/plane: `TransformParam` poses,
/// planes of a `UnitVecParam` normal and a distance, odometry and plane
/// observations.
#[arael::model]
#[derive(Clone)]
pub struct PoseT<T: Float> {
    pub r2w: arael::transform::TransformParam<T>,
    pub hb: SelfBlock<PoseT<T>, T>,
}

#[arael::model]
#[derive(Clone)]
pub struct PlaneT<T: Float> {
    pub n: arael::unitvec::UnitVecParam<T>,
    pub c: Param<T>,
    pub hb: SelfBlock<PlaneT<T>, T>,
}

#[arael::model]
#[arael(constraint(hb, {
    let rel = a.r2w.inv() * b.r2w;
    let dt = rel.translation - odot.measured_translation;
    let dr = odot.measured_rotation_transposed * rel.rotation_matrix;
    let c1 = dr * vect3sym::from_components(1.0, 0.0, 0.0);
    let c2 = dr * vect3sym::from_components(0.0, 1.0, 0.0);
    let c3 = dr * vect3sym::from_components(0.0, 0.0, 1.0);
    [dt.x * odot.wt, dt.y * odot.wt, dt.z * odot.wt,
     (c2.z - c3.y) * 0.5 * odot.wr, (c3.x - c1.z) * 0.5 * odot.wr, (c1.y - c2.x) * 0.5 * odot.wr]
}, parent = odot))]
#[derive(Clone)]
pub struct OdoT<T: Float> {
    #[arael(ref = root.poses)]
    pub a: Ref<PoseT<T>>,
    #[arael(ref = root.poses)]
    pub b: Ref<PoseT<T>>,
    pub measured_translation: vect3<T>,
    pub measured_rotation_transposed: arael::matrix::matrix3<T>,
    pub wt: T,
    pub wr: T,
    pub hb: CrossBlock<PoseT<T>, PoseT<T>, T>,
}

#[arael::model]
#[arael(constraint(hb, {
    let rp = p.r2w.rotation_matrix;
    let nw = l.n.unit;
    let nl = rp.transpose() * nw;
    let cl = l.c + p.r2w.translation * nw;
    let h = sqrt(nl.x * nl.x + nl.y * nl.y);
    let mx = nl * obst.measured_normal;
    let my = (obst.measured_normal.y * nl.x - obst.measured_normal.x * nl.y) / h;
    let mz = (obst.measured_normal.z * (nl.x * nl.x + nl.y * nl.y)
        - nl.z * (nl.x * obst.measured_normal.x + nl.y * obst.measured_normal.y)) / h;
    [atan2(my, mx) * obst.wa, atan2(mz, sqrt(mx * mx + my * my)) * obst.wa, (obst.measured_c - cl) * obst.wd]
}, parent = obst))]
#[derive(Clone)]
pub struct ObsT<T: Float> {
    #[arael(ref = root.poses)]
    pub p: Ref<PoseT<T>>,
    #[arael(ref = root.planes)]
    pub l: Ref<PlaneT<T>>,
    pub measured_normal: vect3<T>,
    pub measured_c: T,
    pub wa: T,
    pub wd: T,
    pub hb: CrossBlock<PoseT<T>, PlaneT<T>, T>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct WorldT {
    pub poses: refs::Vec<PoseT<f64>>,
    pub planes: refs::Vec<PlaneT<f64>>,
    pub odos: std::vec::Vec<OdoT<f64>>,
    pub obs: std::vec::Vec<ObsT<f64>>,
}

#[arael::model]
#[arael(root, f32)]
#[derive(Clone)]
pub struct WorldTF {
    pub poses: refs::Vec<PoseT<f32>>,
    pub planes: refs::Vec<PlaneT<f32>>,
    pub odos: std::vec::Vec<OdoT<f32>>,
    pub obs: std::vec::Vec<ObsT<f32>>,
}

type PlaneParts<T> = (refs::Vec<PoseT<T>>, refs::Vec<PlaneT<T>>, std::vec::Vec<OdoT<T>>, std::vec::Vec<ObsT<T>>);

fn plane_world(n: usize, seed: u64) -> WorldT {
    let (poses, planes, odos, obs) = plane_parts(n, seed);
    WorldT { poses, planes, odos, obs }
}

fn plane_world_f32(n: usize, seed: u64) -> WorldTF {
    let (poses, planes, odos, obs) = plane_parts(n, seed);
    WorldTF { poses, planes, odos, obs }
}

/// `n` poses along a curve looking at 8 planes, odometry between
/// neighbours, each pose observing every plane, the measurements the truth
/// plus noise, the poses and planes moved off it. Pose 0 is fixed, pose 3
/// holds its rotation, plane 5 holds its normal.
fn plane_parts<T: Float>(n: usize, seed: u64) -> PlaneParts<T> {
    use arael::matrix::matrix3d;
    use arael::quatern::quatern;
    use arael::vect::vect3d;
    let f = |v: f64| T::from(v).unwrap();
    let mut rng = Lcg(seed);
    let truth: Vec<(vect3d, matrix3d)> = (0..n)
        .map(|k| {
            let a = 0.3 * k as f64;
            (vect3d::new(2.0 * a.cos(), 2.0 * a.sin(), 0.2 * a), matrix3d::rotation_from_euler_angles(vect3d::new(0.05 * a.sin(), 0.05 * a.cos(), a)))
        })
        .collect();
    let planes_truth: Vec<(vect3d, f64)> = (0..8)
        .map(|k| {
            let a = std::f64::consts::PI * k as f64 / 4.0;
            let nrm = vect3d::new(a.cos(), a.sin(), 0.3 * (k as f64 - 3.5) / 3.5);
            (nrm * (1.0 / (nrm * nrm).sqrt()), -6.0 - 0.5 * k as f64)
        })
        .collect();
    let mut poses = refs::Vec::new();
    for (k, (t, r)) in truth.iter().enumerate() {
        let off = if k == 0 { 0.0 } else { 1.0 };
        let dr = matrix3d::rotation_from_euler_angles(vect3d::new(0.02 * rng.uniform(), 0.02 * rng.uniform(), 0.02 * rng.uniform()) * off);
        let tt = *t + vect3d::new(0.05 * rng.uniform(), 0.05 * rng.uniform(), 0.05 * rng.uniform()) * off;
        let mut r2w = arael::transform::TransformParam::new(tt.cast(), quatern::from_rotation_matrix(*r * dr).cast());
        if k == 0 {
            r2w = arael::transform::TransformParam::fixed(tt.cast(), quatern::from_rotation_matrix(*r).cast());
        }
        if k == 3 {
            r2w.optimize_rotation = false;
        }
        poses.push(PoseT { r2w, hb: SelfBlock::new() });
    }
    let mut planes = refs::Vec::new();
    for (k, (nrm, c)) in planes_truth.iter().enumerate() {
        let moved = *nrm + vect3d::new(0.02 * rng.uniform(), 0.02 * rng.uniform(), 0.02 * rng.uniform());
        let n = if k == 5 { arael::unitvec::UnitVecParam::fixed(nrm.cast()) } else { arael::unitvec::UnitVecParam::new(moved.cast()) };
        planes.push(PlaneT { n, c: Param::new(f(c + 0.05 * rng.uniform())), hb: SelfBlock::new() });
    }
    let mut odos = std::vec::Vec::new();
    for k in 1..n {
        let ((ta, ra), (tb, rb)) = (truth[k - 1], truth[k]);
        let noise = matrix3d::rotation_from_euler_angles(vect3d::new(0.002 * rng.uniform(), 0.002 * rng.uniform(), 0.002 * rng.uniform()));
        odos.push(OdoT {
            a: poses.ref_at(k - 1),
            b: poses.ref_at(k),
            measured_translation: (ra.transpose() * (tb - ta) + vect3d::new(0.005 * rng.uniform(), 0.005 * rng.uniform(), 0.005 * rng.uniform())).cast(),
            measured_rotation_transposed: (ra.transpose() * rb * noise).transpose().cast(),
            wt: f(20.0),
            wr: f(50.0),
            hb: CrossBlock::new(),
        });
    }
    let mut obs = std::vec::Vec::new();
    for (k, (t, r)) in truth.iter().enumerate() {
        for (j, (nrm, c)) in planes_truth.iter().enumerate() {
            let nl = r.transpose() * *nrm + vect3d::new(0.003 * rng.uniform(), 0.003 * rng.uniform(), 0.003 * rng.uniform());
            obs.push(ObsT {
                p: poses.ref_at(k),
                l: planes.ref_at(j),
                measured_normal: (nl * (1.0 / (nl * nl).sqrt())).cast(),
                measured_c: f(c + *t * *nrm + 0.01 * rng.uniform()),
                wa: f(30.0),
                wd: f(10.0),
                hb: CrossBlock::new(),
            });
        }
    }
    (poses, planes, odos, obs)
}

/// The plane model assembles on the device as on the CPU, the poses' and
/// the normals' references kept there, and solves there to the CPU's
/// optimum, the model where the CPU leaves it.
#[test]
fn a_plane_world_assembles_and_solves_on_the_device_as_on_the_cpu() {
    use arael::__gpu::Wide;
    let mut s = plane_world(30, 9);
    assert_eq!(LmProblemInternals::<f64>::device_unsupported(&s), None);
    let mut x = Vec::new();
    s.serialize(&mut x);
    let x1 = perturbed(&x);
    if checks_f64("the plane world") {
        for (wide, tol) in [(Wide::F64, 1e-11), (Wide::Df32, 1e-10)] {
            let chk = arael::__gpu::device_check(&mut s, &x, &x1, &device(), wide);
            assert!((chk.device_cost - chk.host_cost).abs() <= tol * chk.host_cost, "{wide:?}: {chk:?}");
            assert!(chk.grad_err < tol && chk.hess_err < tol, "{wide:?}: {chk:?}");
        }
    }
    let state = |s: &WorldT| -> Vec<f64> {
        let mut v = Vec::new();
        for p in s.poses.iter() {
            let (t, q) = (p.r2w.translation, p.r2w.rotation);
            v.extend([t.x, t.y, t.z, q.t, q.v.x, q.v.y, q.v.z]);
        }
        for l in s.planes.iter() {
            v.extend([l.n.unit.x, l.n.unit.y, l.n.unit.z, l.c.value]);
        }
        v
    };
    let run = |gpu: Option<&GpuDevice>| {
        let mut s = plane_world(30, 9);
        let mut x = Vec::new();
        s.serialize(&mut x);
        let mut solver = arael::simple_lm::SparseFaer::<f64>::from_options(&whole_options(gpu));
        let cfg = arael::simple_lm::LmConfig::<f64> { max_iters: 50, ..Default::default() };
        let r = arael::simple_lm::lm_solve(&x, &mut solver, &mut s, &cfg).unwrap();
        assert_eq!(looped(solver.gpu_report()), gpu.is_some());
        s.deserialize(&r.x);
        (r.start_cost, r.end_cost, r.iterations, state(&s))
    };
    let (start, cpu, iters, cpu_state) = run(None);
    assert!(cpu < 0.05 * start && iters > 2, "the world converges to its noise: {start} to {cpu} in {iters} iterations");
    for d in devices() {
        let (_, device, _, st) = run(Some(&d));
        assert!((device - cpu).abs() <= 1e-9 * cpu, "{}: {device} against the CPU's {cpu}", label(&d));
        assert_close(&st, &cpu_state, 1e-7, &format!("{}: the solved model", label(&d)));
    }
}

/// The f32 twin: the plane world on every device, the poses' and the
/// normals' references written back into the model.
#[test]
fn an_f32_plane_world_assembles_and_solves_on_the_device_as_on_the_cpu() {
    use arael::simple_lm::SparseFaer;
    let what = "the f32 plane world";
    f32_twin_assembles_and_solves(|| plane_world(30, 9), || plane_world_f32(30, 9), whole_options, what);
    for d in f32_devices() {
        let mut s = plane_world_f32(30, 9);
        let r = s.solve_with(&mut SparseFaer::<f32>::from_options(&whole_options(Some(&d))), &to_the_optimum()).unwrap();
        left_behind_costs(&mut s, &r, &format!("{what} {}", label(&d)));
    }
}

/// An accepted last step can leave the loop before another assembly. The
/// poses and normals a solve returns are the ones the next solve starts
/// from, on the same solver and on a new one.
///
/// The end cost is the cost kernel's, a start cost the assembly kernel's.
/// A compiler may fuse other products and sums of a residual in each, so
/// the two agree to rounding, not exactly. A rotation or a normal that
/// changes on the way moves the cost by more, but not in every world.
#[test]
fn an_f32_plane_world_last_step_survives_warm_and_cold_restarts() {
    use arael::simple_lm::{LmConfig, LmSession, SparseFaer};
    let cfg = LmConfig::<f32> { max_accepted_iters: Some(1), ..Default::default() };
    for device in f32_devices() {
        let opts = whole_options(Some(&device));
        for seed in 1..=24 {
            let mut session = LmSession::new(SparseFaer::<f32>::from_options(&opts));
            let mut world = plane_world_f32(30, seed);
            let first = session.solve(&mut world, &cfg).unwrap();
            assert!(looped(first.gpu.clone()));
            assert_eq!(first.accepted_iterations, 1);
            let mut copy = world.clone();
            let warm = session.solve(&mut world, &cfg).unwrap();
            let cold = copy.solve_with(&mut SparseFaer::from_options(&opts), &cfg).unwrap();
            for result in [warm, cold] {
                assert!(looped(result.gpu));
                let (end, start) = (first.end_cost, result.start_cost);
                assert!((end - start).abs() <= 16.0 * f32::EPSILON * end, "{}, world {seed}: ended at {end}, started at {start}", label(&device));
            }
        }
    }
}

/// The device assembly's image staged in ordinary memory: the copies go
/// through the runtime's own staging, and a session's solves (the first
/// image, then values only) reach the CPU's optimum as with pinned memory.
#[test]
fn an_image_staged_in_pageable_memory_solves_as_a_pinned_one() {
    use arael::simple_lm::{GpuStaging, LmConfig, LmSession, SparseFaer};
    let cfg = LmConfig::<f64> { max_iters: 50, ..Default::default() };
    let cpu = |s: &Scene| {
        let mut s = s.clone();
        let r = s.solve_with(&mut SparseFaer::<f64>::from_options(&options(None, false)), &cfg).unwrap();
        (r.end_cost, state(&s))
    };
    for d in devices() {
        let d = d.with_staging(GpuStaging::Pageable);
        let name = label(&d);
        let (cameras, points, observations) = consistent_scene::<f64>();
        let mut s = Scene { cameras, points, observations };
        let mut session = LmSession::new(SparseFaer::<f64>::from_options(&options(Some(&d), true)));
        for round in 0..2 {
            let (cpu_cost, cpu_state) = cpu(&s);
            let r = session.solve(&mut s, &cfg).unwrap();
            assert!(looped(session.solver().gpu_report()));
            assert!((r.end_cost - cpu_cost).abs() <= 1e-9 * cpu_cost, "{name}, solve {round}: {} against the CPU's {cpu_cost}", r.end_cost);
            assert_close(&state(&s), &cpu_state, 1e-7, &format!("{name}, solve {round}: the solved model"));
            s.observations[5].xy.x += 3.0;
        }
    }
}

/// Under a memory limit below what the solve takes without one, the points
/// are eliminated in batches: the solve keeps to the limit and reaches the
/// same cost. A limit too small for the batches too is an error that names
/// the memory, and without the limit the same device solves at once again.
#[test]
fn a_solve_past_the_memory_limit_eliminates_in_batches() {
    use arael::simple_lm::GpuElimination;
    let (solve, tight, limit, cost) = past_the_memory_limit(true, false);
    let small = f32_devices().remove(0).with_memory_limit(Some(limit / 20));
    let why = format!("{:?}", solve(&small).unwrap_err());
    assert!(why.contains("out of GPU memory") && why.contains("the limit set"), "{why}");
    // the limit is the value's the solve was given
    let (got, elimination) = solve(&tight).unwrap();
    assert_eq!(elimination, Some(GpuElimination::AtOnce));
    assert!((got - cost).abs() < 1e-3 * cost && tight.peak_bytes() > limit, "{got} against {cost}");
}

/// [`a_solve_past_the_memory_limit_eliminates_in_batches`] with the
/// assembly on the host: the damped solves alone on the device.
#[test]
fn a_host_assembled_solve_past_the_memory_limit_eliminates_in_batches() {
    let _ = past_the_memory_limit(false, false);
}

/// [`a_solve_past_the_memory_limit_eliminates_in_batches`] with conjugate
/// gradients: no factor in the place of a batch's couplings.
#[test]
fn conjugate_gradients_past_the_memory_limit_eliminate_in_batches() {
    let _ = past_the_memory_limit(true, true);
}

/// Solves `make`'s model by `opts` without a memory limit and then under
/// lower and lower ones, down to where the device has no memory for it: a
/// solve within its limit ends where the one without does, to `tol`, and
/// the first that does not is an error that names the memory. The report
/// names a form that takes less memory as the limit falls, the smallest at
/// the lowest. Returns the peak without a limit and the lowest limit that
/// served.
fn down_to_no_memory<T: Float, P: LmProblemInternals<T> + RootProblem<T> + arael::model::Model>(
    device: impl Fn() -> GpuDevice, make: impl Fn() -> P, opts: impl Fn(Option<&GpuDevice>) -> arael::simple_lm::SparseFaerOptions, tol: f64, what: &str,
) -> (usize, usize)
where
    arael::simple_lm::SparseFaer<T>: arael::simple_lm::LmSolver<T>,
{
    use arael::simple_lm::{GpuElimination, SparseFaer};
    let cfg = arael::simple_lm::LmConfig::<T> { max_iters: 2, ..Default::default() };
    let solve = |gpu: &GpuDevice| {
        let mut solver = SparseFaer::<T>::from_options(&opts(Some(gpu)));
        let r = make().solve_with(&mut solver, &cfg)?;
        assert!(looped(solver.gpu_report()), "{what}");
        let form = solver.gpu_report().unwrap().elimination.unwrap();
        Ok::<_, arael::simple_lm::SolveFailure<T>>((r.end_cost.to_f64().unwrap(), form))
    };
    let free = device();
    let ((cost, mut form), peak) = (solve(&free).unwrap(), free.peak_bytes());
    assert_eq!(form, GpuElimination::AtOnce, "{what}");
    let (mut limit, mut served) = (peak, peak);
    loop {
        limit = limit * 7 / 8;
        // a device of its own: none of the memory another solve left
        let gpu = device().with_memory_limit(Some(limit));
        match solve(&gpu) {
            Ok((got, took)) => {
                assert!((got - cost).abs() <= tol * cost.abs(), "{what}, {limit} bytes of {peak}: {got} against {cost}");
                assert!(took as u8 >= form as u8, "{what}, {limit} bytes of {peak}: {took:?} after {form:?}");
                form = took;
                assert!(gpu.reserved_bytes() <= limit, "{what}: {} bytes held of {limit}", gpu.reserved_bytes());
                served = limit;
            }
            Err(e) => {
                let why = format!("{e:?}");
                assert!(why.contains("out of GPU memory"), "{what}, {limit} bytes: {why}");
                assert_eq!(form, GpuElimination::HessianBatches, "{what}");
                return (peak, served);
            }
        }
    }
}

/// Under lower and lower memory limits a solve forms H's tiles between the
/// points and the cameras for one batch of points at a time, and reaches
/// the same cost. These tiles and their records are most of the memory
/// here: the batches alone, with the whole of H, fit no lower limit.
#[test]
fn a_solve_that_forms_its_couplings_in_batches_reaches_the_same_cost() {
    // few cameras: few pairs of them, and a small reduced system
    let (cameras, points, observations) = consistent_scene_seen::<f64>(12, 800, |_| 12, 5);
    let scene = Scene { cameras, points, observations };
    let (cameras, points, observations) = consistent_scene_seen::<f32>(12, 800, |_| 12, 5);
    let scene_f = SceneF { cameras, points, observations };
    for k in 0..f32_devices().len() {
        let what = format!("f32, {}", label(&f32_devices()[k]));
        let (peak, served) = down_to_no_memory(|| f32_devices().remove(k), || scene_f.clone(), |gpu| options(gpu, true), 1e-3, &what);
        assert!(served < peak / 2, "{what}: {served} bytes of {peak}");
    }
    for k in 0..devices().len() {
        let what = format!("f64, {}", label(&devices()[k]));
        let (peak, served) = down_to_no_memory(|| devices().remove(k), || scene.clone(), |gpu| options(gpu, true), 1e-7, &what);
        assert!(served < peak / 2, "{what}: {served} bytes of {peak}");
    }
}

/// A limit below what an earlier solve of the same structure left in the
/// GPU's memory holds from the next solve on: that memory goes back, and
/// the solve takes a form that fits. Without the limit the solve after it
/// is at once again.
#[test]
fn a_limit_lowered_between_solves_holds() {
    use arael::simple_lm::{GpuElimination, LmConfig, SparseFaer};
    let (cameras, points, observations) = consistent_scene_seen::<f32>(12, 800, |_| 12, 5);
    let scene = SceneF { cameras, points, observations };
    let cfg = LmConfig::<f32> { max_iters: 2, ..Default::default() };
    for gpu in f32_devices() {
        let solve = |limit: Option<usize>| {
            let given = gpu.clone().with_memory_limit(limit);
            let mut solver = SparseFaer::<f32>::from_options(&options(Some(&given), true));
            let r = scene.clone().solve_with(&mut solver, &cfg).unwrap();
            (r.end_cost as f64, r.gpu.unwrap())
        };
        let (cost, free) = solve(None);
        assert_eq!(free.elimination, Some(GpuElimination::AtOnce), "{}", label(&gpu));
        let limit = free.peak_bytes / 2;
        for round in 0..2 {
            let (got, tight) = solve(Some(limit));
            let what = format!("{}, {limit} bytes of {}, solve {round}: {tight:?}", label(&gpu), free.peak_bytes);
            assert_eq!(tight.elimination, Some(GpuElimination::HessianBatches), "{what}");
            assert!(tight.reserved_bytes <= limit && tight.peak_bytes <= limit, "{what}");
            assert!((got - cost).abs() <= 1e-3 * cost, "{what}: {got} against {cost}");
        }
        let (got, again) = solve(None);
        assert_eq!(again.elimination, Some(GpuElimination::AtOnce), "{}", label(&gpu));
        assert!((got - cost).abs() <= 1e-3 * cost, "{}: {got} against {cost}", label(&gpu));
    }
}

/// Solves that form their couplings in batches, at a limit no other form
/// fits, against the solves without a limit: a session whose data changes
/// between its solves, with a factor and with conjugate gradients. The
/// factor's first solve rejects steps: the couplings are then formed again
/// at the point of the linearization, not at the trial point.
#[test]
fn rejected_steps_and_changed_data_solve_with_couplings_formed_in_batches() {
    use arael::simple_lm::{CgParams, LmConfig, LmSession, SchurMethod, SparseFaer};
    let (cameras, points, observations) = consistent_scene_seen::<f64>(12, 500, |_| 12, 5);
    let scene = Scene { cameras, points, observations };
    let cfg = LmConfig::<f64> { max_iters: 100, initial_lambda: 1e-9, ..Default::default() };
    for (k, cg) in (0..devices().len()).flat_map(|k| [(k, false), (k, true)]) {
        let solve = |gpu: &GpuDevice| {
            let mut opts = options(Some(gpu), true);
            if cg {
                opts = opts.with_schur_solve(SchurMethod::Iterative(CgParams { tol: 1e-12, ..Default::default() }));
            }
            let mut session = LmSession::new(SparseFaer::<f64>::from_options(&opts));
            let mut s = scene.clone();
            // far enough off for steps that raise the cost
            s.points.iter_mut().for_each(|p| p.pos.value.z *= 0.5);
            s.cameras.iter_mut().enumerate().for_each(|(i, c)| c.ea.value.x += if i % 2 == 0 { 0.8 } else { -0.8 });
            let mut costs = Vec::new();
            for round in 0..2 {
                let r = session.solve(&mut s, &cfg).unwrap();
                assert!(looped(r.gpu));
                assert!(cg || round > 0 || r.accepted_iterations < r.iterations, "no step was rejected");
                costs.push(r.end_cost);
                s.observations.iter_mut().step_by(7).for_each(|o| o.xy.x += 2.0);
            }
            costs
        };
        let (free, tight) = (devices().remove(k), devices().remove(k));
        let what = format!("{}, {}", label(&free), if cg { "conjugate gradients" } else { "a factor" });
        let costs = solve(&free);
        let got = solve(&tight.clone().with_memory_limit(Some(free.peak_bytes() / 2)));
        assert!(tight.reserved_bytes() <= free.peak_bytes() / 2, "{what}");
        assert!(got.iter().zip(&costs).all(|(a, b)| (a - b).abs() <= 1e-9 * b), "{what}: {got:?} against {costs:?}");
    }
}

/// The f32 twin, on every device, over the first three attempts of each
/// solve. A whole f32 solve of this scene can stop up to 0.2% above its
/// minimum, and rounding decides where: its end cost tells nothing about
/// the form. With the damping held at 1e-5 or more the attempts of the two
/// agree closely; down at f32's epsilon they part from the first step on.
/// Couplings formed at the rejected trial point make the next
/// factorization fail.
#[test]
fn f32_rejected_steps_and_changed_data_solve_with_couplings_formed_in_batches() {
    use arael::simple_lm::{CgParams, GpuElimination, LmConfig, LmSession, SchurMethod, SparseFaer};
    let (cameras, points, observations) = consistent_scene_seen::<f32>(12, 500, |_| 12, 5);
    let scene = SceneF { cameras, points, observations };
    let cfg = LmConfig::<f32> { max_iters: 3, initial_lambda: 1e-4, lambda_floor: 1e-5, gather_timing: true, ..Default::default() };
    for (k, cg) in (0..f32_devices().len()).flat_map(|k| [(k, false), (k, true)]) {
        let solve = |gpu: &GpuDevice, form: GpuElimination| {
            let mut opts = options(Some(gpu), true);
            if cg {
                opts = opts.with_schur_solve(SchurMethod::Iterative(CgParams { tol: 1e-10, ..Default::default() }));
            }
            let mut session = LmSession::new(SparseFaer::<f32>::from_options(&opts));
            // the points twice as far: the first step raises the cost
            let mut far = scene.clone();
            far.points.iter_mut().for_each(|p| p.pos.value.z *= 2.0);
            let mut changed = scene.clone();
            changed.observations.iter_mut().step_by(7).for_each(|o| o.xy.x += 2.0);
            [far, changed].map(|mut s| {
                let r = session.solve(&mut s, &cfg).unwrap();
                assert_eq!(r.gpu.as_ref().unwrap().elimination, Some(form));
                assert!(looped(r.gpu));
                // 'r' rejected, 'f' not factorized
                let verdicts: String = r.timing.unwrap().steps.iter().map(|s| if s.accepted { 'a' } else if s.factorization_failed { 'f' } else { 'r' }).collect();
                (verdicts, r.end_cost as f64)
            })
        };
        let (free, tight) = (f32_devices().remove(k), f32_devices().remove(k));
        let what = format!("{}, {}", label(&free), if cg { "conjugate gradients" } else { "a factor" });
        let want = solve(&free, GpuElimination::AtOnce);
        assert_eq!([&*want[0].0, &*want[1].0], ["raa", "aaa"], "{what}");
        let got = solve(&tight.clone().with_memory_limit(Some(free.peak_bytes() / 2)), GpuElimination::HessianBatches);
        assert!(tight.reserved_bytes() <= free.peak_bytes() / 2, "{what}");
        for (a, b, tol) in [(&got[0], &want[0], 5e-2), (&got[1], &want[1], 1e-4)] {
            assert!(a.0 == b.0 && (a.1 - b.1).abs() <= tol * b.1, "{what}: {got:?} against {want:?}");
        }
    }
}

/// A scene solved without a limit and, on a device of its own, within 95%
/// of the memory that took, `assembly` on the device or on the host, with
/// conjugate gradients (`cg`) or a factor. Returns the solve, the second
/// device without its limit, the limit and the cost.
fn past_the_memory_limit(assembly: bool, cg: bool) -> (impl Fn(&GpuDevice) -> Result<(f64, Option<arael::simple_lm::GpuElimination>), arael::simple_lm::SolveFailure<f32>>, GpuDevice, usize, f64) {
    use arael::simple_lm::{CgParams, GpuElimination, SchurMethod, SparseFaer};
    // every camera sees every point: the pairs are most of the memory
    let (cameras, points, observations) = consistent_scene_seen::<f32>(121, 600, |_| 121, 5);
    let scene = SceneF { cameras, points, observations };
    let cfg = arael::simple_lm::LmConfig::<f32> { max_iters: 2, ..Default::default() };
    let solve = move |gpu: &GpuDevice| {
        let mut opts = options(Some(gpu), assembly);
        if cg {
            opts = opts.with_schur_solve(SchurMethod::Iterative(CgParams { tol: 1e-10, ..Default::default() }));
        }
        let mut solver = SparseFaer::<f32>::from_options(&opts);
        let end = scene.clone().solve_with(&mut solver, &cfg)?.end_cost as f64;
        let elimination = solver.gpu_report().unwrap().elimination;
        assert_eq!(looped(solver.gpu_report()), assembly);
        Ok((end, elimination))
    };
    let (free, tight) = (f32_devices().remove(0), f32_devices().remove(0));
    let what = label(&free);
    let (cost, elimination) = solve(&free).unwrap();
    assert_eq!(elimination, Some(GpuElimination::AtOnce), "{what}");
    let limit = free.peak_bytes() * 19 / 20;
    let limited = tight.clone().with_memory_limit(Some(limit));
    assert_eq!((limited.memory_limit(), tight.memory_limit()), (Some(limit), None));
    let (got, elimination) = solve(&limited).unwrap_or_else(|e| panic!("{what}, {limit} bytes: {e:?}"));
    assert_eq!(elimination, Some(GpuElimination::Batches), "{what}");
    assert!((got - cost).abs() < 1e-3 * cost, "{what}: {got} against {cost}");
    assert!(tight.reserved_bytes() <= limit, "{what}: {} bytes held of {limit}", tight.reserved_bytes());
    (solve, tight, limit, cost)
}

/// The f32 twin: on every device, a session's solves through pageable
/// staging land on the f64 scene's optimum as it is at each solve.
#[test]
fn an_f32_image_staged_in_pageable_memory_solves_to_the_optimum() {
    use arael::simple_lm::{GpuStaging, LmSession, SparseFaer};
    let optimum = |s: &Scene| s.clone().solve_with(&mut SparseFaer::<f64>::from_options(&options(None, false)), &to_the_optimum()).unwrap().end_cost;
    for d in f32_devices() {
        let d = d.with_staging(GpuStaging::Pageable);
        let name = label(&d);
        let (cameras, points, observations) = consistent_scene::<f64>();
        let mut s64 = Scene { cameras, points, observations };
        let (cameras, points, observations) = consistent_scene::<f32>();
        let mut s = SceneF { cameras, points, observations };
        let mut session = LmSession::new(SparseFaer::<f32>::from_options(&options(Some(&d), true)));
        for round in 0..2 {
            let opt = optimum(&s64);
            let r = session.solve(&mut s, &to_the_optimum()).unwrap();
            assert!(looped(session.solver().gpu_report()));
            assert!((r.end_cost as f64 - opt).abs() <= 1e-4 * opt, "{name}, solve {round}: {} against the optimum {opt}", r.end_cost);
            left_behind_costs(&mut s, &r, &format!("{name}, solve {round}"));
            s.observations[5].xy.x += 3.0;
            s64.observations[5].xy.x += 3.0;
        }
    }
}

/// A covariance after a solve that assembled on the device: the solve bound
/// no positions into H, so the covariance binds them itself, under the
/// solve's pattern and symbolic analysis (none built again), and matches
/// the covariance after the CPU's solve.
#[test]
fn a_covariance_after_a_device_solve_reuses_its_analysis() {
    use arael::covariance::CovMode;
    let run = |gpu: Option<&GpuDevice>| {
        let (poses, edges, prior) = pose_graph::<f64>(40, 3);
        let mut s = Graph2D { poses, edges, prior };
        let mut solver = arael::simple_lm::SparseFaer::<f64>::from_options(&whole_options(gpu));
        let cfg = arael::simple_lm::LmConfig::<f64> { max_iters: 50, covariance: Some(CovMode::PerQuery), ..Default::default() };
        let r = s.solve_with(&mut solver, &cfg).unwrap();
        assert_eq!(looped(solver.gpu_report()), gpu.is_some());
        let cov = r.covariance.as_ref().expect("the covariance");
        assert!(cov.took_block_route());
        assert_eq!(cov.plan().symbolics_built, 0, "the covariance factors under the solve's analysis");
        cov.marginal_cov(&s.poses[7]).unwrap()
    };
    let cpu = run(None);
    for d in devices() {
        let dev = run(Some(&d));
        let scale = cpu.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let diff = dev.iter().zip(cpu.iter()).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        assert!(diff <= 1e-7 * scale, "{}: the marginal covariance differs by {diff} of {scale}", label(&d));
    }
}

/// A covariance after a device solve of a model with blocks no kept
/// constraint writes (the guarded graph's edges turned off): the solve's
/// pattern, from the device structure, is the pattern the host's assembly
/// binds, so the covariance factors under the solve's analysis, and
/// matches the covariance after the CPU's solve.
#[test]
fn a_covariance_after_a_device_solve_of_a_guarded_model_reuses_its_analysis() {
    use arael::covariance::CovMode;
    let run = |gpu: Option<&GpuDevice>| {
        let mut g = guarded_graph(40, 3, true);
        let mut solver = arael::simple_lm::SparseFaer::<f64>::from_options(&whole_options(gpu));
        let cfg = arael::simple_lm::LmConfig::<f64> { max_iters: 50, covariance: Some(CovMode::PerQuery), ..Default::default() };
        let r = g.solve_with(&mut solver, &cfg).unwrap();
        assert_eq!(looped(solver.gpu_report()), gpu.is_some());
        let cov = r.covariance.as_ref().expect("the covariance");
        assert!(cov.took_block_route());
        assert_eq!(cov.plan().symbolics_built, 0, "the covariance factors under the solve's analysis");
        cov.marginal_cov(&g.poses[7]).unwrap()
    };
    let cpu = run(None);
    for d in devices() {
        let dev = run(Some(&d));
        let scale = cpu.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let diff = dev.iter().zip(cpu.iter()).fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        assert!(diff <= 1e-7 * scale, "{}: the marginal covariance differs by {diff} of {scale}", label(&d));
    }
}

/// The f32 twin: on every device the covariance after an f32 device solve
/// factors under the solve's analysis and matches the f64 CPU solve's to
/// f32 precision. Pose 7's marginal rests on H's smallest eigenvalue (one
/// prior, at the loop's start): in f32 it is good to about 1% at any
/// solve's point, the CPU's f32 route's included.
#[test]
fn an_f32_covariance_after_a_device_solve_reuses_its_analysis() {
    use arael::covariance::CovMode;
    let reference = {
        let (poses, edges, prior) = pose_graph::<f64>(40, 3);
        let mut s = Graph2D { poses, edges, prior };
        let cfg = arael::simple_lm::LmConfig::<f64> { covariance: Some(CovMode::PerQuery), ..to_the_optimum() };
        let r = s.solve_with(&mut arael::simple_lm::SparseFaer::<f64>::from_options(&whole_options(None)), &cfg).unwrap();
        r.covariance.as_ref().expect("the covariance").marginal_cov(&s.poses[7]).unwrap()
    };
    let scale = reference.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    for d in f32_devices() {
        let (poses, edges, prior) = pose_graph::<f32>(40, 3);
        let mut s = Graph2DF { poses, edges, prior };
        let mut solver = arael::simple_lm::SparseFaer::<f32>::from_options(&whole_options(Some(&d)));
        let cfg = arael::simple_lm::LmConfig::<f32> { covariance: Some(CovMode::PerQuery), ..to_the_optimum() };
        let r = s.solve_with(&mut solver, &cfg).unwrap();
        assert!(looped(solver.gpu_report()), "{}", label(&d));
        let cov = r.covariance.as_ref().expect("the covariance");
        assert!(cov.took_block_route());
        assert_eq!(cov.plan().symbolics_built, 0, "{}: the covariance factors under the solve's analysis", label(&d));
        let dev = cov.marginal_cov(&s.poses[7]).unwrap();
        let diff = dev.iter().zip(reference.iter()).fold(0.0f64, |m, (&a, &b)| m.max((a as f64 - b).abs()));
        assert!(diff <= 3e-2 * scale, "{}: the marginal covariance differs by {diff} of {scale}", label(&d));
    }
}

/// The SLAM model of benchmarks/slam: poses of a position and
/// `SimpleEulerAngleParam` angles with three constraints on themselves
/// reading root scalars, landmarks in an arena with a drift prior, bearing
/// observations nested in their landmark (`parent = lm`, the landmark and
/// the observing pose), odometry between poses.
#[arael::model]
#[arael(constraint(hb_pose, {
    let raw = spose.pos - spose.gps_pos;
    let rt = spose.gps_cov_r.transpose() * raw;
    [rt.x * spose.gps_isigma.x, rt.y * spose.gps_isigma.y, rt.z * spose.gps_isigma.z]
}))]
#[arael(constraint(hb_pose, {
    let pd = spose.pos - spose.prior_pos;
    let ed = spose.ea - spose.prior_ea;
    [pd.x * root.drift_pos_isigma, pd.y * root.drift_pos_isigma, pd.z * root.drift_pos_isigma,
     ed.x * root.drift_ea_isigma, ed.y * root.drift_ea_isigma, ed.z * root.drift_ea_isigma]
}))]
#[arael(constraint(hb_pose, {
    [(spose.ea.x - spose.tilt_roll) * root.tilt_isigma, (spose.ea.y - spose.tilt_pitch) * root.tilt_isigma]
}))]
#[derive(Clone)]
pub struct SPose<T: Float> {
    pub pos: Param<vect3<T>>,
    pub ea: SimpleEulerAngleParam<T>,
    pub prior_pos: vect3<T>,
    pub prior_ea: vect3<T>,
    pub gps_pos: vect3<T>,
    pub gps_cov_r: arael::matrix::matrix3<T>,
    pub gps_isigma: vect3<T>,
    pub tilt_roll: T,
    pub tilt_pitch: T,
    pub hb_pose: SelfBlock<SPose<T>, T>,
}

#[arael::model]
#[arael(constraint(hb_drift, {
    let d = slm.pos - slm.prior_pos;
    [d.x * root.drift_lm_isigma, d.y * root.drift_lm_isigma, d.z * root.drift_lm_isigma]
}))]
#[derive(Clone)]
pub struct SLm<T: Float> {
    pub pos: Param<vect3<T>>,
    pub prior_pos: vect3<T>,
    pub frines: std::vec::Vec<SFrine<T>>,
    pub hb_drift: SelfBlock<SLm<T>, T>,
}

#[arael::model]
#[arael(constraint(hb, parent = lm, {
    let mr2w = pose.ea.rotation_matrix();
    let lm_r = mr2w.transpose() * (lm.pos - pose.pos);
    let r_r = lm_r - sfrine.camera_pos;
    let r_f = sfrine.mf2r.transpose() * r_r;
    [atan2(r_f.y, r_f.x) * sfrine.isigma.x * root.frine_isigma_scale,
     atan2(r_f.z, r_f.x) * sfrine.isigma.y * root.frine_isigma_scale]
}))]
#[derive(Clone)]
pub struct SFrine<T: Float> {
    #[arael(ref = root.poses)]
    pub pose: Ref<SPose<T>>,
    pub mf2r: arael::matrix::matrix3<T>,
    pub camera_pos: vect3<T>,
    pub isigma: vect2<T>,
    pub hb: CrossBlock<SLm<T>, SPose<T>, T>,
}

#[arael::model]
#[arael(constraint(hb, {
    let mr2w_prev = prev.ea.rotation_matrix();
    let pos_diff = mr2w_prev.transpose() * (cur.pos - prev.pos);
    let pos_err = pos_diff - spair.delta_pos;
    let pos_w = spair.pos_cov_r.transpose() * pos_err;
    let mr2w_cur = cur.ea.rotation_matrix();
    let expected = mr2w_prev * spair.delta_ea.rotation_matrix();
    let error_rot = expected.transpose() * mr2w_cur;
    let ea_err = error_rot.get_euler_angles();
    let ea_w = spair.ea_cov_r.transpose() * ea_err;
    [pos_w.x * spair.pos_isigma.x, pos_w.y * spair.pos_isigma.y, pos_w.z * spair.pos_isigma.z,
     ea_w.x * spair.ea_isigma.x, ea_w.y * spair.ea_isigma.y, ea_w.z * spair.ea_isigma.z]
}))]
#[derive(Clone)]
pub struct SPair<T: Float> {
    #[arael(ref = root.poses)]
    pub prev: Ref<SPose<T>>,
    #[arael(ref = root.poses)]
    pub cur: Ref<SPose<T>>,
    pub delta_pos: vect3<T>,
    pub delta_ea: vect3<T>,
    pub pos_cov_r: arael::matrix::matrix3<T>,
    pub pos_isigma: vect3<T>,
    pub ea_cov_r: arael::matrix::matrix3<T>,
    pub ea_isigma: vect3<T>,
    pub hb: CrossBlock<SPose<T>, SPose<T>, T>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct SPath {
    pub poses: refs::Vec<SPose<f64>>,
    pub landmarks: refs::Arena<SLm<f64>>,
    pub pairs: std::vec::Vec<SPair<f64>>,
    pub drift_pos_isigma: f64,
    pub drift_ea_isigma: f64,
    pub drift_lm_isigma: f64,
    pub tilt_isigma: f64,
    pub frine_isigma_scale: f64,
}

#[arael::model]
#[arael(root, f32)]
#[derive(Clone)]
pub struct SPathF {
    pub poses: refs::Vec<SPose<f32>>,
    pub landmarks: refs::Arena<SLm<f32>>,
    pub pairs: std::vec::Vec<SPair<f32>>,
    pub drift_pos_isigma: f32,
    pub drift_ea_isigma: f32,
    pub drift_lm_isigma: f32,
    pub tilt_isigma: f32,
    pub frine_isigma_scale: f32,
}

type SPathParts<T> = (refs::Vec<SPose<T>>, refs::Arena<SLm<T>>, std::vec::Vec<SPair<T>>);

fn slam_path(n: usize, m: usize, seed: u64) -> SPath {
    let (poses, landmarks, pairs) = slam_parts(n, m, seed);
    SPath { poses, landmarks, pairs, drift_pos_isigma: 0.01, drift_ea_isigma: 0.01, drift_lm_isigma: 0.01, tilt_isigma: 10.0, frine_isigma_scale: 1.0 }
}

fn slam_path_f32(n: usize, m: usize, seed: u64) -> SPathF {
    let (poses, landmarks, pairs) = slam_parts(n, m, seed);
    SPathF { poses, landmarks, pairs, drift_pos_isigma: 0.01, drift_ea_isigma: 0.01, drift_lm_isigma: 0.01, tilt_isigma: 10.0, frine_isigma_scale: 1.0 }
}

/// `n` poses along a winding path and `m` landmarks beside it, each seen
/// by the poses within four steps of it, the measurements the truth plus
/// noise, the poses and landmarks moved off it.
fn slam_parts<T: Float>(n: usize, m: usize, seed: u64) -> SPathParts<T> {
    use arael::matrix::matrix3d;
    use arael::quatern::quatern;
    use arael::vect::vect3d;
    let f = |v: f64| T::from(v).unwrap();
    let mut rng = Lcg(seed);
    let truth: Vec<(vect3d, vect3d)> = (0..n)
        .map(|k| {
            let t = k as f64;
            (vect3d::new(t, 2.0 * (0.3 * t).sin(), 0.1 * t), vect3d::new(0.02 * t.sin(), 0.03 * t.cos(), 0.3 * (0.3 * t).cos()))
        })
        .collect();
    let lms: Vec<vect3d> = (0..m)
        .map(|j| vect3d::new(j as f64 * n as f64 / m as f64, if j % 2 == 0 { 5.0 } else { -5.0 }, 1.0 + (j % 3) as f64))
        .collect();
    let jitter = |rng: &mut Lcg, s: f64| vect3d::new(s * rng.uniform(), s * rng.uniform(), s * rng.uniform());
    let mut poses = refs::Vec::new();
    for (k, &(p, ea)) in truth.iter().enumerate() {
        let off = if k == 0 { 0.0 } else { 1.0 };
        let (p0, ea0) = (p + jitter(&mut rng, 0.05 * off), ea + jitter(&mut rng, 0.01 * off));
        poses.push(SPose {
            pos: Param::new(p0.cast()),
            ea: SimpleEulerAngleParam::new(ea0.cast()),
            prior_pos: p0.cast(),
            prior_ea: ea0.cast(),
            gps_pos: (p + jitter(&mut rng, 0.1)).cast(),
            gps_cov_r: matrix3d::identity().cast(),
            gps_isigma: vect3d::new(2.0, 2.0, 1.0).cast(),
            tilt_roll: f(ea.x + 0.002 * rng.uniform()),
            tilt_pitch: f(ea.y + 0.002 * rng.uniform()),
            hb_pose: SelfBlock::new(),
        });
    }
    let mut landmarks = refs::Arena::new();
    for (j, &l) in lms.iter().enumerate() {
        let mut frines = std::vec::Vec::new();
        for (k, &(p, ea)) in truth.iter().enumerate() {
            if (k as f64 - l.x).abs() > 4.0 {
                continue;
            }
            let r = matrix3d::rotation_from_euler_angles(ea).transpose() * (l - p);
            let d = r * (1.0 / (r * r).sqrt());
            let noise = matrix3d::rotation_from_euler_angles(jitter(&mut rng, 0.002));
            frines.push(SFrine {
                pose: poses.ref_at(k),
                mf2r: (quatern::from_two_vectors(vect3d::new(1.0, 0.0, 0.0), d).rotation_matrix() * noise).cast(),
                camera_pos: vect3::new(f(0.0), f(0.0), f(0.0)),
                isigma: vect2::new(f(100.0), f(100.0)),
                hb: CrossBlock::new(),
            });
        }
        let _ = j;
        let l0 = (l + jitter(&mut rng, 0.1)).cast();
        landmarks.push(SLm { pos: Param::new(l0), prior_pos: l0, frines, hb_drift: SelfBlock::new() });
    }
    let mut pairs = std::vec::Vec::new();
    for k in 1..n {
        let ((pa, ea), (pb, eb)) = (truth[k - 1], truth[k]);
        let (ra, rb) = (matrix3d::rotation_from_euler_angles(ea), matrix3d::rotation_from_euler_angles(eb));
        pairs.push(SPair {
            prev: poses.ref_at(k - 1),
            cur: poses.ref_at(k),
            delta_pos: (ra.transpose() * (pb - pa) + jitter(&mut rng, 0.01)).cast(),
            delta_ea: ((ra.transpose() * rb).get_euler_angles() + jitter(&mut rng, 0.002)).cast(),
            pos_cov_r: matrix3d::identity().cast(),
            pos_isigma: vect3d::new(20.0, 20.0, 20.0).cast(),
            ea_cov_r: matrix3d::identity().cast(),
            ea_isigma: vect3d::new(50.0, 50.0, 50.0).cast(),
            hb: CrossBlock::new(),
        });
    }
    (poses, landmarks, pairs)
}

/// The SLAM model assembles on the device as on the CPU (nested
/// observations, simple Euler angles, root scalars) and solves there to
/// The root's kernels name what each piece of the C++ is: the root's,
/// the entity tables' and the constraints' source lines, a constraint's
/// attribute, the model path of each data record field and of each leaf
/// a kernel reads (an instance's field by the attribute's name, not the
/// walk's); the code indented by its braces.
#[test]
fn a_roots_kernels_are_commented_with_the_model() {
    use arael::__gpu::DeviceRoot;
    let cpp = DeviceRoot::<f64>::device_cpp(&slam_path(2, 2, 1));
    let me = include_str!("device_assembly.rs");
    let line = |text: &str| me.lines().position(|l| l == text).unwrap() + 1;
    let path = "tests/device_assembly.rs";
    for want in [
        format!("// Device assembly of the root `SPath` ({path}:{}), generated by #[arael::model].", line("pub struct SPath {")),
        format!("//   E0: `SPose` ({path}:{}), self block `hb_pose`, parameters: pos.work().x, pos.work().y, pos.work().z, ea.work().x, ea.work().y, ea.work().z", line("pub struct SPose<T: Float> {")),
        "    F gps_ucov_ur_l0_r_dx; // gps_cov_r[0].x".to_string(),
        format!("// C4: a constraint of `SFrine` ({path}:{}), 2 rows", line("#[arael(constraint(hb, parent = lm, {")),
        "//       let r_f = sfrine.mf2r.transpose() * r_r;".to_string(),
        "// Instance data D5: sfrine.mf2r[0].x".to_string(),
        "        const F __l15 = COL(B, F, C0_EV0)[s0 * 6u + 0u]; // spose.pos.work().x".to_string(),
    ] {
        assert!(cpp.lines().any(|l| l == want), "no line `{want}` in\n{cpp}");
    }
    assert!(!cpp.contains("__frine."), "an instance field by the walk's name");
}

/// the CPU's optimum.
#[test]
fn a_slam_path_assembles_and_solves_on_the_device_as_on_the_cpu() {
    use arael::__gpu::Wide;
    let mut s = slam_path(24, 30, 13);
    assert_eq!(LmProblemInternals::<f64>::device_unsupported(&s), None);
    let mut x = Vec::new();
    s.serialize(&mut x);
    let x1 = perturbed(&x);
    if checks_f64("the slam path") {
        for (wide, tol) in [(Wide::F64, 1e-11), (Wide::Df32, 1e-10)] {
            let chk = arael::__gpu::device_check(&mut s, &x, &x1, &device(), wide);
            assert!((chk.device_cost - chk.host_cost).abs() <= tol * chk.host_cost, "{wide:?}: {chk:?}");
            assert!(chk.grad_err < tol && chk.hess_err < tol, "{wide:?}: {chk:?}");
        }
    }
    let run = |gpu: Option<&GpuDevice>| {
        let mut s = slam_path(24, 30, 13);
        let mut x = Vec::new();
        s.serialize(&mut x);
        let mut solver = arael::simple_lm::SparseFaer::<f64>::from_options(&whole_options(gpu));
        let cfg = arael::simple_lm::LmConfig::<f64> { max_iters: 50, ..Default::default() };
        let r = arael::simple_lm::lm_solve(&x, &mut solver, &mut s, &cfg).unwrap();
        assert_eq!(looped(solver.gpu_report()), gpu.is_some());
        (r.start_cost, r.end_cost)
    };
    let (start, cpu) = run(None);
    assert!(cpu < 0.05 * start, "the path converges to its noise: {start} to {cpu}");
    for d in devices() {
        let (_, device) = run(Some(&d));
        assert!((device - cpu).abs() <= 1e-9 * cpu, "{}: {device} against the CPU's {cpu}", label(&d));
    }
}

#[test]
fn an_f32_slam_path_assembles_and_solves_on_the_device_as_on_the_cpu() {
    f32_twin_assembles_and_solves(|| slam_path(24, 30, 13), || slam_path_f32(24, 30, 13), whole_options, "the f32 slam path");
}


/// The bundle-adjustment observation under a loss that is not zero at zero
/// rows, rho(s) = s + 0.5 (the built-in losses are zero there).
#[arael::model]
#[arael(constraint(hb, loss = |s| s + 0.5, {
    let pc = cam.ea.rotation_matrix() * pt.pos + cam.t;
    let keep = -pc.z - cam.zdrop;
    let px = -pc.x / pc.z;
    let py = -pc.y / pc.z;
    let r2 = px * px + py * py;
    let d = 1.0 + r2 * (cam.intr.y + cam.intr.z * r2);
    [branch(keep, with_wide(cam.intr.x * d * px - obso.xy.x), 0.0),
     branch(keep, with_wide(cam.intr.x * d * py - obso.xy.y), 0.0)]
}))]
#[derive(Clone)]
pub struct ObsO<T: Float> {
    #[arael(ref = root.cameras)]
    pub cam: Ref<Camera<T>>,
    #[arael(ref = root.points)]
    pub pt: Ref<Point<T>>,
    pub xy: vect2<T>,
    pub hb: CrossBlock<Camera<T>, Point<T>, T>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct SceneO {
    pub cameras: refs::Vec<Camera<f64>>,
    pub points: refs::Vec<Point<f64>>,
    pub observations: std::vec::Vec<ObsO<f64>>,
}

#[arael::model]
#[arael(root, f32)]
#[derive(Clone)]
pub struct SceneOF {
    pub cameras: refs::Vec<Camera<f32>>,
    pub points: refs::Vec<Point<f32>>,
    pub observations: std::vec::Vec<ObsO<f32>>,
}

type OffsetParts<T> = (refs::Vec<Camera<T>>, refs::Vec<Point<T>>, std::vec::Vec<ObsO<T>>);

/// [`consistent_scene`] under the offset loss, camera 4's observations of
/// points less than five units deep dropped by its depth guard.
fn offset_scene<T: Float>() -> OffsetParts<T> {
    let (mut cameras, points, observations) = consistent_scene::<T>();
    cameras[4usize].zdrop = T::from(5.0).unwrap();
    let observations = observations.into_iter().map(|o| ObsO { cam: o.cam, pt: o.pt, xy: o.xy, hb: CrossBlock::new() }).collect();
    (cameras, points, observations)
}

/// An instance behind the body's dead branch has zero rows; its cost is
/// the loss at zero, rho(0), in the linearization as in the cost alone.
/// With rho(0) = 0.5 the linearization's cost is the cost path's on the
/// CPU, the device's costs are the CPU's, and a device solve takes the
/// CPU's steps.
#[test]
fn a_loss_not_zero_at_zero_costs_the_same_behind_a_dead_branch_on_the_device() {
    use arael::__gpu::Wide;
    let (cameras, points, observations) = offset_scene::<f64>();
    let mut s = SceneO { cameras, points, observations };
    let c4 = s.cameras[4usize].clone();
    let depth = |o: &ObsO<f64>| -(arael::matrix::matrix3d::rotation_from_euler_angles(c4.ea.value) * s.points[o.pt].pos.value + c4.t.value).z;
    let off = s.observations.iter().filter(|o| o.cam.index() == 4 && depth(o) < 5.0).count();
    assert!(off > 0, "camera 4 drops some observations");
    let mut x = Vec::new();
    s.serialize(&mut x);
    let cost = LmProblem::<f64>::calc_cost(&mut s, &x);
    let (mut g, mut h) = (vec![0.0; x.len()], vec![0.0; x.len() * x.len()]);
    let linearized = LmProblem::<f64>::calc_grad_hessian_dense(&mut s, &x, &mut g, &mut h);
    assert!((linearized - cost).abs() <= 1e-12 * cost, "the CPU's linearization costs {linearized}, its cost path {cost} ({off} observations off, 0.5 each)");
    if checks_f64("a loss not zero at zero") {
        for (wide, tol) in [(Wide::F64, 1e-12), (Wide::Df32, 1e-11)] {
            let (cameras, points, observations) = offset_scene::<f64>();
            let mut s = SceneO { cameras, points, observations };
            assert_eq!(LmProblemInternals::<f64>::device_unsupported(&s), None);
            let mut x = Vec::new();
            s.serialize(&mut x);
            let x1 = perturbed(&x);
            let chk = arael::__gpu::device_check(&mut s, &x, &x1, &device(), wide);
            assert!((chk.device_cost - chk.host_cost).abs() <= tol * chk.host_cost, "{wide:?}: {chk:?}");
            assert!(chk.grad_err < tol && chk.hess_err < tol, "{wide:?}: {chk:?}");
        }
    }
    let (cameras, points, observations) = offset_scene::<f32>();
    checks_f32(&mut SceneOF { cameras, points, observations }, 1e-5, 1e-4, "an f32 loss not zero at zero");
    let run = |gpu: Option<&GpuDevice>| {
        let (cameras, points, observations) = offset_scene::<f64>();
        let mut s = SceneO { cameras, points, observations };
        let mut x = Vec::new();
        s.serialize(&mut x);
        let mut solver = arael::simple_lm::SparseFaer::<f64>::from_options(&options(gpu, true));
        let cfg = arael::simple_lm::LmConfig::<f64> { max_iters: 50, ..Default::default() };
        let r = arael::simple_lm::lm_solve(&x, &mut solver, &mut s, &cfg).unwrap();
        (r.start_cost, r.end_cost, r.iterations)
    };
    let (start, end, iterations) = run(None);
    assert!((start - cost).abs() <= 1e-12 * cost, "the solve starts at the cost path's cost: {start} against {cost}");
    for d in devices() {
        let (dstart, dend, diterations) = run(Some(&d));
        assert!((dstart - start).abs() <= 1e-9 * start && (dend - end).abs() <= 1e-9 * end, "{}: {dstart} to {dend} against the CPU's {start} to {end}", label(&d));
        assert_eq!(diterations, iterations, "{}", label(&d));
    }
}

/// A point pulled toward its anchor with a weight.
#[arael::model]
#[arael(constraint(hb, { [(pull.p.x - pull.a.x) * pull.w, (pull.p.y - pull.a.y) * pull.w] }))]
#[derive(Clone)]
pub struct Pull {
    pub p: Param<vect2<f32>>,
    pub a: vect2<f32>,
    pub w: f32,
    pub hb: SelfBlock<Pull, f32>,
}

#[arael::model]
#[arael(root, f32)]
#[derive(Clone)]
pub struct PullsF {
    pub pulls: refs::Vec<Pull>,
}

/// With every block marginalized the reduced system keeps none: the
/// conjugate gradients on the device have nothing to iterate, and the solve
/// reaches the optimum (cost 0) as the CPU's conjugate gradients and the
/// device's factor do.
#[test]
fn conjugate_gradients_over_a_reduction_that_keeps_no_block_solve() {
    use arael::simple_lm::{CgParams, SparseFaer};
    let mut pulls = refs::Vec::new();
    for k in 0..50 {
        pulls.push(Pull { p: Param::new(vect2::new(0.0, 0.0)), a: vect2::new(k as f32 * 0.01, 0.5), w: 1.0, hb: SelfBlock::new() });
    }
    let mut s = PullsF { pulls };
    let mut x = Vec::new();
    s.serialize(&mut x);
    let n = x.len();
    let devices = f32_devices();
    let mut runs = vec![(None, true)];
    for d in &devices {
        runs.extend([(Some(d), false), (Some(d), true)]);
    }
    for (gpu, cg) in runs {
        let mut opts = options(gpu, true).with_marginalize(0..n);
        if cg {
            opts = opts.with_iterative_schur(CgParams::default());
        }
        let mut s = s.clone();
        let mut solver = SparseFaer::<f32>::from_options(&opts);
        let c = arael::simple_lm::lm_solve(&x, &mut solver, &mut s, &to_the_optimum()).unwrap().end_cost;
        let what = format!("{}, cg {cg}", gpu.map_or("cpu".to_string(), label));
        assert!(c.abs() < 1e-10, "{what}: {c}");
        let plan = solver.plan().unwrap();
        assert!(plan.reduced && plan.kept_params == 0, "{what}: {plan:?}");
        if cg {
            assert_eq!(plan.cg_iterations, Some(0), "{what}");
        }
    }
}

/// The CPU sums an f32 root's cost in a chain per constraint, each small
/// term rounded against the partial so far; the device sums in trees. 100k
/// pulls, ten of them a thousand times the rest: the two costs part beyond
/// the f32 tolerance, and stay within the cost's own
/// (`check_cost_tolerance`), which allows for the chain.
#[test]
fn the_cost_check_allows_for_the_cpus_chain_of_adds() {
    let n = 100_000;
    let mut pulls = refs::Vec::new();
    for k in 0..n {
        let a = vect2::new(0.01 + (k % 97) as f32 * 0.01, 0.5 - (k % 89) as f32 * 0.01);
        let w = if k % 10_000 == 0 { 1000.0 } else { 1.0 };
        pulls.push(Pull { p: Param::new(vect2::new(0.0, 0.0)), a, w, hb: SelfBlock::new() });
    }
    let mut s = PullsF { pulls };
    assert_eq!(LmProblemInternals::<f32>::device_unsupported(&s), None);
    let mut x = Vec::new();
    s.serialize(&mut x);
    let x1 = perturbed(&x);
    let tol = arael::__gpu::check_tolerance(24);
    for wide in check_wides() {
        let chk = arael::__gpu::device_check(&mut s, &x, &x1, &device(), wide);
        assert_eq!(chk.chain, n, "{wide:?}");
        let rel = (chk.device_cost - chk.host_cost).abs() / chk.host_cost;
        assert!(rel > tol, "{wide:?}: the chain rounds less than this test needs: {chk:?}");
        assert!(rel <= arael::__gpu::check_cost_tolerance(24, 24, chk.chain), "{wide:?}: {chk:?}");
        assert!(chk.grad_err <= tol && chk.hess_err <= tol, "{wide:?}: {chk:?}");
    }
}

/// A frame with a position prior held as an optional child, whose
/// constraint writes the frame's block and reads its rotation:
/// `prior + R^T t`, as COLMAP's pose-prior bundle adjustment.
#[arael::model]
#[arael(constraint(parent.hb, {
    let t = vect3sym::from_components(priorframe.tx, priorframe.ty, priorframe.tz);
    let r = centreprior.prior + priorframe.rot.rotation_matrix().transpose() * t;
    [r.x, r.y, r.z]
}))]
#[derive(Clone)]
pub struct CentrePrior {
    pub prior: vect3<f64>,
}

#[arael::model]
#[derive(Clone)]
pub struct PriorFrame {
    pub rot: QuaternionParam<f64>,
    pub tx: Param<f64>,
    pub ty: Param<f64>,
    pub tz: Param<f64>,
    pub prior: Option<CentrePrior>,
    pub hb: SelfBlock<PriorFrame>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
pub struct PriorFrames {
    pub frames: refs::Vec<PriorFrame>,
}

/// A constraint writing its parent's block reads the parent's rotation
/// through the parent's caches, as the parent's own constraints do: the
/// root has a device form, the device assembles it as the CPU does, and
/// the CPU's gradient matches finite differences.
#[test]
fn a_childs_constraint_reads_its_parents_rotation_on_the_device() {
    use arael::__gpu::Wide;
    let mut frames = refs::Vec::new();
    for k in 0..5 {
        let a = 0.3 * k as f64;
        frames.push(PriorFrame {
            rot: QuaternionParam::new(arael::quatern::quatern::from_euler_angles(vect3::new(0.1 * a, -0.2, a))),
            tx: Param::new(1.0 + a),
            ty: Param::new(-0.5 * a),
            tz: Param::new(2.0),
            prior: (k != 2).then(|| CentrePrior { prior: vect3::new(0.2 * a, 1.0, -a) }),
            hb: SelfBlock::new(),
        });
    }
    let mut s = PriorFrames { frames };
    assert_eq!(LmProblemInternals::<f64>::device_unsupported(&s), None);
    let mut x = Vec::new();
    s.serialize(&mut x);
    let x1 = perturbed(&x);
    assert!(s.check_gradients(&x1).is_clean(), "the CPU's derivatives");
    if !checks_f64("the frames with position priors") {
        return;
    }
    for (wide, tol) in [(Wide::F64, 1e-12), (Wide::Df32, 1e-11)] {
        let chk = arael::__gpu::device_check(&mut s, &x, &x1, &device(), wide);
        assert!(chk.values > 0);
        assert!((chk.device_cost - chk.host_cost).abs() <= tol * chk.host_cost, "{wide:?}: {chk:?}");
        assert!(chk.grad_err < tol && chk.hess_err < tol, "{wide:?}: {chk:?}");
    }
}

/// A point whose residuals call, in `with_wide`, each function a wide
/// scope can call, and select: the device computes them in its wide
/// scalar, df32 too.
#[arael::model]
#[arael(constraint(hb, {
    let u = fnpoint.p.x;
    let v = fnpoint.p.y;
    [with_wide(exp(0.5 * u) + exp_m1(0.1 * v) + ln(2.0 + u * u) + ln_1p(0.2 * v * v) - fnpoint.ta),
     with_wide(sin(u) * cos(v) + tan(0.3 * u) + sinh(0.5 * v) + cosh(0.2 * u) + tanh(v) - fnpoint.tb),
     with_wide(asin(0.5 * sin(u)) + acos(0.5 * cos(v)) + atan(u) + atan2(v, 1.5 + u * u) - fnpoint.tc),
     with_wide(log2(3.0 + v * v) + log10(4.0 + u * u) + pow(2.0 + u * u, 0.7) + safe_sqrt(1.0 + v * v) - fnpoint.td),
     with_wide(rad_diff(u, v) + rad_sum(u, 2.0 * v) + fast_atan(u) + fast_atan2(v, 2.0 + u) + epsilon_for(u) - fnpoint.te),
     with_wide(select(fnpoint.k, exp(u), u * v, cos(v)) - fnpoint.tf)]
}))]
#[derive(Clone)]
pub struct FnPoint<T: Float> {
    pub p: Param<vect2<T>>,
    pub ta: T,
    pub tb: T,
    pub tc: T,
    pub td: T,
    pub te: T,
    pub tf: T,
    /// The arm of the select.
    pub k: T,
    pub hb: SelfBlock<FnPoint<T>, T>,
}

#[arael::model]
#[arael(root, f32)]
#[derive(Clone)]
pub struct FnPoints {
    pub points: refs::Vec<FnPoint<f32>>,
}

/// An f32 model's `with_wide` scopes calling the elementary functions,
/// arael's helpers among them, and a select, assemble on the device as on
/// the CPU in both wide scalars.
#[test]
fn wide_scopes_compute_the_functions_on_the_device() {
    let mut points = refs::Vec::new();
    for k in 0..24 {
        let a = k as f32 / 24.0;
        points.push(FnPoint {
            p: Param::new(vect2::new(1.6 * a - 0.8, 0.7 - 1.4 * (a * 7.0).fract())),
            ta: 2.0 + 0.1 * a,
            tb: 1.0 - 0.2 * a,
            tc: 2.0 + 0.3 * a,
            td: 5.0 - 0.1 * a,
            te: 0.4 * a - 0.2,
            tf: 0.5,
            k: (k % 3) as f32,
            hb: SelfBlock::new(),
        });
    }
    let mut s = FnPoints { points };
    checks_f32(&mut s, 1e-5, 1e-4, "the wide functions");
}

/// H's cells from the block stores are the device structure's (the device
/// check asserts the two lists are equal). The guarded graph turns every
/// tenth edge off, and a pair of poses only such an edge joins has a block
/// in neither: with every edge on the pattern has more blocks. The
/// consistent scene has no guard.
#[test]
fn the_stores_cells_are_the_device_structures() {
    if !checks_f64("the device structure's cells") {
        return;
    }
    let blocks = |g: &mut GraphG| {
        let mut x = Vec::new();
        g.serialize(&mut x);
        arael::__gpu::device_check(g, &x, &x, &device(), arael::__gpu::Wide::F64).blocks
    };
    let mut g = guarded_graph(40, 3, true);
    let guarded = blocks(&mut g);
    for e in g.edges.iter_mut() {
        e.on = true;
    }
    let whole = blocks(&mut g);
    assert!(guarded < whole, "{guarded} blocks with the guards, {whole} with every edge on");
    let (cameras, points, observations) = consistent_scene::<f64>();
    let mut s = Scene { cameras, points, observations };
    let mut x = Vec::new();
    s.serialize(&mut x);
    arael::__gpu::device_check(&mut s, &x, &x, &device(), arael::__gpu::Wide::F64);
}

/// A solve that assembles on its GPU builds no host block stores: H's
/// cells come from the device structure, which the device assembly then
/// takes as walked. Through a context a host solve left its stores in,
/// they are dropped. The host solve and the device solves reach the same
/// optimum.
#[test]
fn a_solve_that_assembles_on_its_gpu_builds_no_host_block_stores() {
    let run = |gpu: Option<&GpuDevice>, ctx: &mut arael::threads::Context| {
        let (cameras, points, observations) = consistent_scene::<f64>();
        let mut s = Scene { cameras, points, observations };
        let mut x = Vec::new();
        s.serialize(&mut x);
        let mut solver = arael::simple_lm::SparseFaer::<f64>::from_options(&options(gpu, true));
        let cfg = arael::simple_lm::LmConfig::<f64> { max_iters: 50, ..Default::default() };
        let r = arael::simple_lm::lm_solve_with_context(&x, &mut solver, &mut s, &cfg, ctx).unwrap();
        assert_eq!(looped(solver.gpu_report()), gpu.is_some());
        r.end_cost
    };
    let mut host = arael::threads::Context::new();
    let cpu = run(None, &mut host);
    assert!(host.has_blocks(), "a host solve builds its stores");
    for d in devices() {
        let mut ctx = arael::threads::Context::new();
        let device = run(Some(&d), &mut ctx);
        assert!(!ctx.has_blocks(), "{}: a device solve builds no stores", label(&d));
        assert!((device - cpu).abs() <= 1e-9 * cpu, "{}: {device} against the CPU's {cpu}", label(&d));
        // the host solve's context, its stores dropped
        let again = run(Some(&d), &mut host);
        assert!(!host.has_blocks(), "{}: the stores a host solve left are dropped", label(&d));
        assert!((again - cpu).abs() <= 1e-9 * cpu, "{}: {again} against the CPU's {cpu}", label(&d));
        run(None, &mut host);
    }
}

/// A solve given a GPU whose route assembles on the host takes H's cells
/// from the device structure first, then builds the stores and goes on:
/// their cells are the device structure's. On the consistent scene the
/// reduced system is solved by conjugate gradients without being formed;
/// on the guarded graph, with edges turned off, the whole system is
/// factored by the scalar sparse Cholesky. Both reach the host solve's
/// optimum.
#[test]
fn a_gpu_solve_on_a_host_route_builds_its_stores() {
    use arael::simple_lm::{BlockSupernodalMode, LmConfig, SchurPolicy, SparseFaer, SparseFaerOptions};
    let cfg = LmConfig::<f64> { max_iters: 50, ..Default::default() };
    let scene = |gpu: Option<&GpuDevice>| {
        let (cameras, points, observations) = consistent_scene::<f64>();
        let mut s = Scene { cameras, points, observations };
        let mut x = Vec::new();
        s.serialize(&mut x);
        let mut solver = SparseFaer::<f64>::from_options(&options(gpu, true).with_implicit_schur(Default::default()));
        let mut ctx = arael::threads::Context::new();
        let r = arael::simple_lm::lm_solve_with_context(&x, &mut solver, &mut s, &cfg, &mut ctx).unwrap();
        assert!(!solves_on_device(solver.gpu_report()));
        (r.end_cost, ctx.has_blocks())
    };
    let graph = |gpu: Option<&GpuDevice>| {
        let mut g = guarded_graph(40, 3, true);
        let mut x = Vec::new();
        g.serialize(&mut x);
        let opts = SparseFaerOptions::default()
            .with_policy(SchurPolicy::Never)
            .with_block_supernodal(BlockSupernodalMode::Never)
            .with_gpu(gpu.cloned())
            .with_gpu_assembly(true);
        let mut solver = SparseFaer::<f64>::from_options(&opts);
        let mut ctx = arael::threads::Context::new();
        let r = arael::simple_lm::lm_solve_with_context(&x, &mut solver, &mut g, &cfg, &mut ctx).unwrap();
        assert!(!solves_on_device(solver.gpu_report()));
        (r.end_cost, ctx.has_blocks())
    };
    let runs: [(&str, &dyn Fn(Option<&GpuDevice>) -> (f64, bool)); 2] = [("the consistent scene", &scene), ("the guarded graph", &graph)];
    for (what, run) in runs {
        let (cpu, _) = run(None);
        for d in devices() {
            let (gpu, blocks) = run(Some(&d));
            assert!(blocks, "{what}, {}: the host route built its stores", label(&d));
            assert!((gpu - cpu).abs() <= 1e-9 * cpu, "{what}, {}: {gpu} against the CPU's {cpu}", label(&d));
        }
    }
}

/// An f64 root on a GPU without f64 (Metal) assembles on the host, so its
/// solve needs the block stores from the start and takes H's cells from
/// them, not from the device structure. An f32 root on that GPU, and an
/// f64 root on a GPU with f64, can assemble on the device and need none.
/// Only the devices' descriptions are read; none is opened.
#[test]
fn an_f64_root_on_a_gpu_without_f64_needs_the_host_stores() {
    use arael::simple_lm::{LmSolver, SparseFaer};
    let (cameras, points, observations) = consistent_scene::<f64>();
    let s = Scene { cameras, points, observations };
    let (cameras, points, observations) = consistent_scene::<f32>();
    let sf = SceneF { cameras, points, observations };
    let needs64 = |d: &GpuDevice, assembly: bool| SparseFaer::<f64>::from_options(&options(Some(d), assembly)).needs_host_blocks(&s);
    let needs32 = |d: &GpuDevice| SparseFaer::<f32>::from_options(&options(Some(d), true)).needs_host_blocks(&sf);
    let (metal, cpu) = (GpuDevice::metal(0), GpuDevice::cpu());
    assert!(needs64(&metal, true), "an f64 root on Metal assembles on the host");
    assert!(!needs32(&metal), "an f32 root on Metal can assemble on the device");
    assert!(!needs64(&cpu, true), "an f64 root on a GPU with f64 can assemble on the device");
    assert!(needs64(&cpu, false), "without the device assembly a root assembles on the host");
}

// -- walks on several threads --------------------------------------------
//
// A nested model large enough for the structure and values walks to run on
// several threads: marks in an arena with free slots, each holding its
// sightings of the shared stations, some of which a guard drops, and the
// stations' type in two collections.

#[arael::model]
#[arael(constraint(hb, {
    [(station.x - station.ax) * 0.2, (station.y - station.ay) * 0.2]
}))]
#[derive(Clone)]
struct Station {
    x: Param<f64>,
    y: Param<f64>,
    ax: f64,
    ay: f64,
    hb: SelfBlock<Station>,
}

#[arael::model]
#[arael(constraint(hb, {
    [(mark.x - mark.ax) * 0.1, (mark.y - mark.ay) * 0.1]
}))]
#[derive(Clone)]
struct Mark {
    x: Param<f64>,
    y: Param<f64>,
    ax: f64,
    ay: f64,
    sightings: std::vec::Vec<Sighting>,
    hb: SelfBlock<Mark>,
}

#[arael::model]
#[arael(constraint(hb, guard = self.on, {
    let dx = mark.x - station.x;
    let dy = mark.y - station.y;
    [dx * sighting.w - sighting.dx, dy * sighting.w - sighting.dy, dx * dy * 0.01]
}))]
#[derive(Clone)]
struct Sighting {
    #[arael(ref = root.stations)]
    station: Ref<Station>,
    dx: f64,
    dy: f64,
    w: f64,
    on: bool,
    hb: CrossBlock<Mark, Station>,
}

#[arael::model]
#[arael(root)]
#[derive(Clone)]
struct Survey {
    stations: refs::Vec<Station>,
    spare: refs::Vec<Station>,
    marks: refs::Arena<Mark>,
}

/// About 4,000 marks and 18,000 sightings of 40 stations, 0 to 9 a mark, a
/// seventh of the sightings off, every ninth place of the arena free, and
/// 2,500 stations no mark sees.
fn survey() -> Survey {
    let mut rng = Lcg(11);
    let place = |k: usize| ((k % 8) as f64 * 3.0, (k / 8) as f64 * 3.0);
    let station = |k: usize| {
        let (ax, ay) = place(k);
        Station { x: Param::new(ax + 0.1), y: Param::new(ay - 0.1), ax, ay, hb: SelfBlock::new() }
    };
    let mut stations = refs::Vec::new();
    let seen: Vec<Ref<Station>> = (0..40).map(|k| stations.push(station(k))).collect();
    let spare = (0..2500).map(|k| station(k % 40)).collect::<Vec<_>>().into();
    let mut marks = refs::Arena::new();
    let held: Vec<Ref<Mark>> = (0..4500)
        .map(|k| {
            let (ax, ay) = (24.0 * rng.uniform(), 15.0 * rng.uniform());
            let sightings = (0..k * 7 % 10)
                .map(|_| {
                    let s = (rng.uniform() * 40.0) as usize % 40;
                    let w = 1.0 + rng.uniform();
                    let (sx, sy) = place(s);
                    Sighting {
                        station: seen[s],
                        dx: (ax - sx) * w + 0.02 * rng.uniform(),
                        dy: (ay - sy) * w - 0.02 * rng.uniform(),
                        w,
                        on: rng.uniform() > 1.0 / 7.0,
                        hb: CrossBlock::new(),
                    }
                })
                .collect();
            marks.push(Mark { x: Param::new(ax + 0.05), y: Param::new(ay + 0.05), ax, ay, sightings, hb: SelfBlock::new() })
        })
        .collect();
    for r in held.into_iter().step_by(9) {
        marks.remove(r);
    }
    Survey { stations, spare, marks }
}

/// The parameters' values, the marks in slot order.
fn survey_state(s: &Survey) -> Vec<f64> {
    let stations = s.stations.iter().chain(s.spare.iter()).flat_map(|p| [p.x.value, p.y.value]);
    stations.chain(s.marks.iter().flat_map(|m| [m.x.value, m.y.value])).collect()
}

/// The structure and the values read on several threads, from a container
/// with free slots, two places of one type and dropped instances, are the
/// model's: the device assembles what the CPU does.
#[test]
fn a_large_nested_model_assembles_on_the_device_as_on_the_cpu() {
    if !checks_f64("the survey") {
        return;
    }
    let mut s = survey();
    assert_eq!(LmProblemInternals::<f64>::device_unsupported(&s), None);
    let mut x = Vec::new();
    s.serialize(&mut x);
    let x1: Vec<f64> = x.iter().enumerate().map(|(i, v)| v + 1e-3 * ((i % 7) as f64 - 3.0)).collect();
    for wide in check_wides() {
        let chk = arael::__gpu::device_check(&mut s, &x, &x1, &device(), wide);
        assert!((chk.device_cost - chk.host_cost).abs() <= 1e-12 * chk.host_cost, "{wide:?}: {chk:?}");
        assert!(chk.grad_err < 1e-10 && chk.hess_err < 1e-10, "{wide:?}: {chk:?}");
    }
}

/// A warm solve reads the changed values of a large model on several
/// threads: it ends where the CPU's solve of the changed model does.
#[test]
fn a_warm_solve_of_a_large_nested_model_reads_its_changed_values() {
    use arael::simple_lm::{LmConfig, LmSession, SparseFaer};
    let cfg = LmConfig::<f64> { max_iters: 30, ..Default::default() }.with_num_threads(8);
    for d in devices() {
        let name = label(&d);
        let mut s = survey();
        let mut session = LmSession::new(SparseFaer::<f64>::from_options(&options(Some(&d), true)));
        session.solve(&mut s, &cfg).unwrap();
        assert!(looped(session.solver().gpu_report()), "{name}");
        for (k, m) in s.marks.iter_mut().enumerate() {
            m.x.value += 0.01 * (k % 5) as f64;
            m.ax -= 0.02 * (k % 3) as f64;
            for o in &mut m.sightings {
                o.dx += 0.01;
            }
        }
        s.spare.iter_mut().for_each(|p| p.ay += 0.03);
        let mut host = s.clone();
        let expect = host.solve_with(&mut SparseFaer::<f64>::from_options(&options(None, false)), &cfg).unwrap();
        let r = session.solve(&mut s, &cfg).unwrap();
        assert!((r.end_cost - expect.end_cost).abs() <= 1e-9 * expect.end_cost, "{name}: {} against {}", r.end_cost, expect.end_cost);
        assert_close(&survey_state(&s), &survey_state(&host), 1e-6, &format!("{name}: the warm solve's model"));
    }
}

/// A sighting moved from the first mark to the last without `invalidate()`,
/// every guard true, leaves the model's counts and kept blocks as they were,
/// and the warm solve still panics: each part of the values walk holds what
/// the structure walk found there. Only a walk on threads has parts.
#[cfg(feature = "threads")]
#[test]
#[should_panic(expected = "it changed without LmSession::invalidate()")]
fn a_sighting_moved_between_marks_in_a_warm_session_panics() {
    use arael::simple_lm::{LmConfig, LmSession, SparseFaer};
    let d = devices().into_iter().next().expect("it changed without LmSession::invalidate() (no f64 device here)");
    let cfg = LmConfig::<f64> { max_iters: 2, ..Default::default() }.with_num_threads(8);
    let mut s = survey();
    s.marks.iter_mut().flat_map(|m| &mut m.sightings).for_each(|o| o.on = true);
    let mut session = LmSession::new(SparseFaer::<f64>::from_options(&options(Some(&d), true)));
    session.solve(&mut s, &cfg).unwrap();
    assert!(looped(session.solver().gpu_report()));
    let moved = s.marks.iter_mut().find(|m| m.sightings.len() > 1).unwrap().sightings.pop().unwrap();
    s.marks.iter_mut().last().unwrap().sightings.push(moved);
    let _ = session.solve(&mut s, &cfg);
}
