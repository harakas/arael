//! The sums a sweep keeps of the blocks around its innermost loop. A view
//! ties one pose and one camera and holds thousands of rows, so every entry
//! of the pose's block, the camera's and the tile between them is a sum of
//! thousands of terms; the root's own block sums a whole collection. The
//! blocks of an f32 root have to come out as an f64 root's do: to a few
//! roundings where the rows are computed in f64 or df32 or the root says
//! `wide_sums`, and close to it where they add in f32.

use arael::df32;
use arael::model::{CrossBlock, Param, SelfBlock, VarCrossBlock, VarSelfBlock};
use arael::refs::{self, Ref};
use arael::simple_lm::{LmProblem, LmProblemInternals, RootProblem};
use arael::threads::Context;
use arael::vect::vect2;

// Both arms contribute to the same self and cross sums. A field named
// like a generated local must not be interpreted as another sum.
#[arael::model]
#[arael(constraint(parent.hb, {
    [match self.kind {
        0 => parent.a.offset + parent.a.x[1] + parent.b.x[13] - self.__sum42,
        _ => parent.a.x[14] + parent.b.offset + parent.b.x[2] - self.__sum42,
    }]
}))]
struct Reading {
    kind: u32,
    __sum42: f32,
}

#[arael::model]
struct Sensor {
    offset: Param<f32>,
    x: Param<arael::vect::vectf<16>>,
    hb: VarSelfBlock<Sensor, f32>,
}

#[arael::model]
struct Pair {
    #[arael(ref = root.sensors)] a: Ref<Sensor>,
    #[arael(ref = root.sensors)] b: Ref<Sensor>,
    hb: VarCrossBlock<Sensor, Sensor, f32>,
    rows: Vec<Reading>,
}

#[arael::model]
#[arael(root, f32)]
struct Readings {
    sensors: refs::Vec<Sensor>,
    pairs: Vec<Pair>,
}

#[test]
fn each_arm_of_a_sum_is_cleared_between_groups() {
    let mut sensors = refs::Vec::new();
    for _ in 0..2 {
        sensors.push(Sensor {
            offset: Param::fixed(0.0),
            x: Param::new(arael::vect::vectf::new([0.0; 16])),
            hb: VarSelfBlock::new(),
        });
    }
    let pair = Pair {
        a: sensors.ref_at(0),
        b: sensors.ref_at(1),
        hb: VarCrossBlock::new(),
        rows: (0..129).map(|i| Reading { kind: i % 2, __sum42: 1.0 }).collect(),
    };
    let mut m = Readings { sensors, pairs: vec![pair] };
    let mut x = Vec::new();
    m.serialize(&mut x);
    let (mut g, mut h) = ([0.0; 32], [0.0; 32 * 32]);
    assert_eq!(m.calc_grad_hessian_dense(&x, &mut g, &mut h), 129.0);
    let mut grad = [0.0; 32];
    let mut hessian = [0.0; 32 * 32];
    for (a, b, count) in [(1, 16 + 13, 65.), (14, 16 + 2, 64.)] {
        for i in [a, b] {
            grad[i] = -2.0 * count;
            for j in [a, b] { hessian[i * 32 + j] = 2.0 * count; }
        }
    }
    assert_eq!(g, grad);
    assert_eq!(h, hessian);
}

/// Rows of each view.
const ROWS: usize = 40_000;

/// A number in (0, 1], spread over the range.
fn spread(i: usize, k: u64) -> f64 {
    (((i as u64 + 1).wrapping_mul(2_654_435_761).wrapping_add(k * 40_503)) % (1 << 24) + 1) as f64 / (1u64 << 24) as f64
}

struct Assembled {
    cost: [f64; 3],
    grad: Vec<f64>,
    hessian: Vec<f64>,
}

/// `$t` is the root's scalar, `$d` the one of the rows' data. The structs
/// are named in the call: a model's names are its own in the whole crate.
macro_rules! scene {
    ($name:ident [$World:ident $Pose:ident $Cam:ident $View:ident $Row:ident $Tick:ident], ($($root:tt)*), $t:ident, $d:ident, $sb:ident) => {
        mod $name {
            use super::*;

            #[arael::model]
            pub struct $Pose { p: Param<vect2<$t>>, hb: $sb<$Pose, $t> }
            #[arael::model]
            pub struct $Cam { f: Param<$t>, c: Param<$t>, hb: SelfBlock<$Cam, $t> }
            #[arael::model]
            pub struct $View {
                #[arael(ref = root.poses)] pose: Ref<$Pose>,
                #[arael(ref = root.cams)] cam: Ref<$Cam>,
                rows: std::vec::Vec<$Row>,
                hb: CrossBlock<$Pose, $Cam, $t>,
            }
            // The second residual does not read `f`, the third neither of
            // the camera's: writes over some of a block's parameters.
            #[arael::model]
            #[arael(constraint(parent.hb, guard = self.on, loss = |s| loss_cauchy(s, 4.0), {
                [parent.cam.f * (self.u - parent.pose.p.x) - self.v,
                 parent.cam.c * self.u + parent.pose.p.y * self.v - 0.4,
                 parent.pose.p.x * self.u - parent.pose.p.y * self.v]
            }))]
            pub struct $Row { u: $d, v: $d, on: bool }
            #[arael::model]
            #[arael(constraint(root.hb, { [(root.shift - self.u) * self.v] }))]
            pub struct $Tick { u: $d, v: $d }
            #[arael::model]
            #[arael($($root)*)]
            pub struct $World {
                poses: refs::Vec<$Pose>,
                cams: refs::Vec<$Cam>,
                views: std::vec::Vec<$View>,
                ticks: std::vec::Vec<$Tick>,
                shift: Param<$t>,
                hb: SelfBlock<$World, $t>,
            }

            /// Views 0 and 1 share camera 0 and view 2 returns to pose 0
            /// with camera 1, so the sums change block and come back.
            pub fn make(fixed: bool) -> $World {
                let (mut poses, mut cams) = (refs::Vec::new(), refs::Vec::new());
                for k in 0..2 {
                    let mut p = Param::new(vect2::new(0.25 + 0.125 * k as $t, -0.5));
                    p.optimize = !(fixed && k == 1);
                    poses.push($Pose { p, hb: $sb::new() });
                    let mut f = Param::new(1.5 + 0.25 * k as $t);
                    f.optimize = !(fixed && k == 0);
                    cams.push($Cam { f, c: Param::new(0.75), hb: SelfBlock::new() });
                }
                let views = [(0, 0), (1, 0), (0, 1)].iter().enumerate().map(|(n, &(p, c))| $View {
                    pose: poses.ref_at(p),
                    cam: cams.ref_at(c),
                    rows: (0..ROWS).map(|i| $Row {
                        u: <$d>::from(spread(i, n as u64) as f32), v: <$d>::from(spread(i, 7 + n as u64) as f32), on: i % 5 != 0,
                    }).collect(),
                    hb: CrossBlock::new(),
                }).collect();
                let ticks = (0..ROWS).map(|i| $Tick { u: <$d>::from(spread(i, 20) as f32), v: <$d>::from(spread(i, 21) as f32) }).collect();
                $World { poses, cams, views, ticks, shift: Param::new(0.125), hb: SelfBlock::new() }
            }

            /// The standalone cost and both sweeps under the solve context.
            pub fn assembled(fixed: bool, threads: usize) -> Assembled {
                let mut w = make(fixed);
                let mut x = Vec::new();
                RootProblem::serialize(&mut w, &mut x);
                let n = x.len();
                let (mut g, mut h) = (vec![0.0 as $t; n], vec![0.0 as $t; n * n]);
                let mut ctx = Context::new();
                ctx.set_threads(threads);
                w.begin_with_context(&mut ctx);
                let cost = w.calc_grad_hessian_dense_with_context(&x, &mut g, &mut h, &mut ctx);
                let cost_only = w.calc_cost_with_context(&x, &mut ctx);
                let sweeps = ctx.sweeps().unwrap();
                assert_eq!(sweeps.threads, threads);
                assert_eq!(sweeps.assembly.threaded, threads > 1);
                assert_eq!(sweeps.cost.threaded, threads > 1);
                Assembled {
                    cost: [w.calc_cost(&x) as f64, cost_only as f64, cost as f64],
                    grad: g.iter().map(|&v| v as f64).collect(),
                    hessian: h.iter().map(|&v| v as f64).collect(),
                }
            }

            pub fn cancelling_gradient() -> $t {
                let mut w = $World {
                    poses: refs::Vec::new(), cams: refs::Vec::new(), views: Vec::new(),
                    shift: Param::new(0.0), hb: SelfBlock::new(),
                    ticks: vec![
                        $Tick { u: <$d>::from(-1.0f32), v: <$d>::from(4097.0f32) },
                        $Tick { u: <$d>::from(4098.0f32 / 4096.0), v: <$d>::from(4096.0f32) },
                    ],
                };
                let mut x = Vec::new();
                w.serialize(&mut x);
                let mut g = [0.0];
                w.calc_grad_hessian_dense(&x, &mut g, &mut [0.0]);
                g[0]
            }
        }
    };
}

scene!(in_f64 [World0 Pose0 Cam0 View0 Row0 Tick0], (root), f64, f64, SelfBlock);
scene!(wide_f64 [World1 Pose1 Cam1 View1 Row1 Tick1], (root, f32), f32, f64, SelfBlock);
scene!(wide_df32 [World2 Pose2 Cam2 View2 Row2 Tick2], (root, f32, wide = df32), f32, df32, SelfBlock);
scene!(wide_var [World3 Pose3 Cam3 View3 Row3 Tick3], (root, f32), f32, f64, VarSelfBlock);
scene!(wide_grad_kahan [World4 Pose4 Cam4 View4 Row4 Tick4], (root, f32, grad_kahan), f32, f64, SelfBlock);
scene!(wide_grad_f64 [World5 Pose5 Cam5 View5 Row5 Tick5], (root, f32, grad_f64), f32, f64, SelfBlock);
scene!(wide_var_grad_f64 [World6 Pose6 Cam6 View6 Row6 Tick6], (root, f32, grad_f64, grad_kahan), f32, f64, VarSelfBlock);
scene!(f64_grad_kahan [World7 Pose7 Cam7 View7 Row7 Tick7], (root, grad_kahan), f64, f64, VarSelfBlock);
scene!(in_f32 [World8 Pose8 Cam8 View8 Row8 Tick8], (root, f32), f32, f32, SelfBlock);
scene!(var_f32 [World9 Pose9 Cam9 View9 Row9 Tick9], (root, f32), f32, f32, VarSelfBlock);
scene!(sums_f64 [WorldA PoseA CamA ViewA RowA TickA], (root, f32, wide_sums), f32, f32, SelfBlock);
scene!(sums_df32 [WorldB PoseB CamB ViewB RowB TickB], (root, f32, wide_sums, wide = df32), f32, f32, SelfBlock);
scene!(sums_kahan [WorldC PoseC CamC ViewC RowC TickC], (root, f32, wide_sums, cost_kahan, grad_kahan, wide = df32), f32, f32, VarSelfBlock);
scene!(f64_sums [WorldD PoseD CamD ViewD RowD TickD], (root, wide_sums), f64, f64, SelfBlock);

/// At shift = 0 the gradient is 2 * (4097 * 4097 - 4098 * 4096).
/// Forming the products in f32 loses the difference before summation.
#[test]
fn wide_gradient_products_survive_cancellation() {
    let exact = in_f64::cancelling_gradient();
    assert_eq!(exact, 2.0);
    assert_eq!(f64_grad_kahan::cancelling_gradient(), exact);
    assert_eq!(f64_sums::cancelling_gradient(), exact);

    // Compensation alone cannot recover a rounded product.
    assert_eq!(in_f32::cancelling_gradient(), 0.0);
    assert_eq!(var_f32::cancelling_gradient(), 0.0);
    assert_eq!(wide_grad_kahan::cancelling_gradient(), 0.0);

    let expected = exact as f32;
    assert_eq!(wide_f64::cancelling_gradient(), expected);
    assert_eq!(wide_df32::cancelling_gradient(), expected);
    assert_eq!(wide_var::cancelling_gradient(), expected);
    assert_eq!(wide_grad_f64::cancelling_gradient(), expected);
    assert_eq!(wide_var_grad_f64::cancelling_gradient(), expected);
    assert_eq!(sums_f64::cancelling_gradient(), expected);
    assert_eq!(sums_df32::cancelling_gradient(), expected);
    assert_eq!(sums_kahan::cancelling_gradient(), expected);
}

/// The largest error of the costs, of a gradient entry relative to the
/// largest, and of a Hessian entry relative to the two diagonal entries it
/// lies between; in f32 epsilons.
struct Errors {
    cost: f64,
    grad: f64,
    hessian: f64,
}

fn errors(got: &Assembled, exact: &Assembled) -> Errors {
    let n = got.grad.len();
    assert_eq!(n, exact.grad.len());
    let eps = f32::EPSILON as f64;
    let (h, he) = (&got.hessian, &exact.hessian);
    let mut hessian = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            let scale = (he[i * n + i] * he[j * n + j]).sqrt();
            hessian = hessian.max((h[i * n + j] - he[i * n + j]).abs() / scale);
        }
    }
    let top = exact.grad.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let grad = got.grad.iter().zip(&exact.grad).fold(0.0f64, |m, (a, b)| m.max((a - b).abs() / top));
    let cost = got.cost.iter().zip(&exact.cost).fold(0.0f64, |m, (a, b)| m.max((a - b).abs() / b));
    Errors { cost: cost / eps, grad: grad / eps, hessian: hessian / eps }
}

/// (Fixed parameters, threads) for each build.
const RUNS: &[(bool, usize)] = if cfg!(feature = "threads") {
    &[(false, 1), (true, 1), (false, 3), (true, 3)]
} else {
    &[(false, 1), (true, 1)]
};

#[test]
fn rows_computed_wide_are_summed_wide() {
    for &(fixed, threads) in RUNS {
        let exact = in_f64::assembled(fixed, 1);
        assert_eq!(exact.grad.len(), if fixed { 6 } else { 9 });
        for (name, got) in [
            ("f64", wide_f64::assembled(fixed, threads)),
            ("df32", wide_df32::assembled(fixed, threads)),
            ("a VarSelfBlock", wide_var::assembled(fixed, threads)),
            ("grad_kahan", wide_grad_kahan::assembled(fixed, threads)),
            ("grad_f64", wide_grad_f64::assembled(fixed, threads)),
            ("a VarSelfBlock, grad_f64 and grad_kahan", wide_var_grad_f64::assembled(fixed, threads)),
        ] {
            let e = errors(&got, &exact);
            assert!(e.hessian < 4.0 && e.grad < 4.0,
                "{name}, fixed {fixed}, {threads} threads: the Hessian is {:.1} epsilons off, the gradient {:.1}", e.hessian, e.grad);
        }
    }
}

/// `wide_sums` with rows in f32: the cost is as good as the rest.
#[test]
fn wide_sums_widens_every_sum() {
    for &(fixed, threads) in RUNS {
        let exact = in_f64::assembled(fixed, 1);
        for (name, got) in [
            ("f64", sums_f64::assembled(fixed, threads)),
            ("df32", sums_df32::assembled(fixed, threads)),
            ("df32 with Kahan, a VarSelfBlock", sums_kahan::assembled(fixed, threads)),
        ] {
            let e = errors(&got, &exact);
            assert!(e.hessian < 4.0 && e.grad < 4.0 && e.cost < 4.0,
                "{name}, fixed {fixed}, {threads} threads: the Hessian is {:.1} epsilons off, the gradient {:.1}, the cost {:.1}", e.hessian, e.grad, e.cost);
        }
    }
}

/// Rows in f32 are summed in f32, a few of them at a time: far closer than
/// the 100 to 240 epsilons of one sum over all rows.
#[test]
fn f32_rows_are_summed_in_short_sums() {
    for &(fixed, threads) in RUNS {
        let exact = in_f64::assembled(fixed, 1);
        for (name, got) in [("f32", in_f32::assembled(fixed, threads)), ("a VarSelfBlock", var_f32::assembled(fixed, threads))] {
            let e = errors(&got, &exact);
            println!("{name}, fixed {fixed}, {threads} threads: Hessian {:.1}, gradient {:.1}, cost {:.1}", e.hessian, e.grad, e.cost);
            assert!(e.hessian < 24.0 && e.grad < 24.0,
                "{name}, fixed {fixed}, {threads} threads: the Hessian is {:.1} epsilons off, the gradient {:.1}", e.hessian, e.grad);
        }
    }
}

/// The sums under an f64 root, `wide_sums` or a compensated gradient or
/// neither, agree to f64 rounding.
#[test]
fn an_f64_root_sums_in_f64() {
    for &(fixed, threads) in RUNS {
        let exact = in_f64::assembled(fixed, 1);
        for got in [f64_grad_kahan::assembled(fixed, threads), f64_sums::assembled(fixed, threads)] {
            let e = errors(&got, &exact);
            assert!(e.grad < 1e-5 && e.hessian < 1e-5 && e.cost < 1e-5,
                "fixed {fixed}, {threads} threads: {:e} {:e} {:e} f32 epsilons", e.grad, e.hessian, e.cost);
        }
    }
}
