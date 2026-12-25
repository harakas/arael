//! Fields of the wide scalar in an f32 model: parameters and data that keep
//! f64 (or df32) digits while the solve is f32.
use arael::angle::AngleParam;
use arael::matrix::matrix3;
use arael::model::{CrossBlock, EulerAngleParam, JacobianModel, MixedEulerAngleParam, Model, Param, QuaternionParam, RecenteredParam, SelfBlock, SimpleEulerAngleParam};
use arael::quatern::{quatern, quaternd};
use arael::refs::{self, Ref};
use arael::simple_lm::{LmConfig, LmProblem};
use arael::transform::{ScaledTransformParam, TransformParam};
use arael::unitvec::UnitVecParam;
use arael::utils::Float;
use arael::vect::{vect, vect2, vect3, vect3d};
use arael::df32;

/// Where the scenes lie: an f32 coordinate there has steps of 6e-5.
const FAR: vect3d = vect3d { x: 1000.0, y: -1000.0, z: 1000.0 };

fn at(i: usize) -> vect3d {
    let k = i as f64;
    vect3d::new((k * 1.7).sin(), (k * 2.3).cos(), (k * 0.9).sin() * 0.5)
}

fn largest(e: vect3d) -> f64 {
    e.x.abs().max(e.y.abs()).max(e.z.abs())
}

// --- a scene far from the origin -------------------------------------------

macro_rules! scene { ($m:ident, $World:ident, $Pose:ident, $Point:ident, $Obs:ident, $root:tt, $real:ident, $kept:ident) => { mod $m {
    use super::*;
    #[arael::model]
    #[derive(Default)]
    pub struct $Pose { pub r2w: TransformParam<$kept>, pub hb: SelfBlock<$Pose, $real> }
    #[arael::model]
    #[arael(constraint(hb_point, {
        let e = self.pos - self.marker;
        [e.x - self.off.x, e.y - self.off.y, e.z - self.off.z]
    }))]
    #[derive(Default)]
    pub struct $Point { pub pos: RecenteredParam<vect3<$kept>>, pub marker: vect3<$kept>, pub off: vect3<$real>, pub hb_point: SelfBlock<$Point, $real> }
    #[arael::model]
    #[arael(constraint(hb, {
        let p = pose.r2w.inv() * point.pos;
        [with_wide(p.x - self.seen.x), with_wide(p.y - self.seen.y), with_wide(p.z - self.seen.z)]
    }))]
    #[derive(Default)]
    pub struct $Obs {
        #[arael(ref = root.poses)] pub pose: Ref<$Pose>,
        #[arael(ref = root.points)] pub point: Ref<$Point>,
        pub seen: vect3<$real>,
        pub hb: CrossBlock<$Pose, $Point, $real>,
    }
    #[arael::model]
    #[arael $root]
    #[derive(Default)]
    pub struct $World { pub poses: refs::Vec<$Pose>, pub points: refs::Vec<$Point>, pub obs: std::vec::Vec<$Obs> }

    /// Eight points seen from three poses, all of them off by some.
    pub fn make() -> $World {
        let mut w = $World::default();
        let c = |v: vect3d| v.cast::<$kept>();
        let r = |v: vect3d| v.cast::<$real>();
        let points: Vec<_> = (0..8).map(|i| w.points.push($Point {
            pos: RecenteredParam::new(c(FAR + at(i) + at(i + 20) * 0.01)), marker: c(FAR), off: r(at(i)), ..Default::default() })).collect();
        for k in 0..3 {
            let q = quatern { t: 0.0, v: at(k + 40) * 0.3 }.exp();
            let t = FAR + at(k + 50) * 2.0;
            let pose = w.poses.push($Pose { r2w: TransformParam::new(c(t + at(k + 60) * 0.02), q.cast()), ..Default::default() });
            for (i, p) in points.iter().enumerate() {
                let seen = q.rotation_matrix().transpose() * (FAR + at(i) - t);
                w.obs.push($Obs { pose, point: *p, seen: r(seen), ..Default::default() });
            }
        }
        w
    }

    /// The largest error of a solved point.
    pub fn error(w: &$World) -> f64 {
        w.points.iter().enumerate().map(|(i, p)| largest(p.pos.value.cast::<f64>() - (FAR + at(i)))).fold(0.0, f64::max)
    }

    pub fn solve() -> f64 {
        let mut w = make();
        w.solve_dense(&LmConfig::default()).unwrap();
        error(&w)
    }
} } }
scene!(all_f64, World64, Pose64, Point64, Obs64, (root), f64, f64);
scene!(all_f32, World32, Pose32, Point32, Obs32, (root, f32), f32, f32);
scene!(f64_fields, WorldMixed, PoseMixed, PointMixed, ObsMixed, (root, f32), f32, f64);
scene!(df32_fields, WorldDf, PoseDf, PointDf, ObsDf, (root, f32, wide = df32), f32, df32);

#[test]
fn wide_fields_keep_an_f32_model_precise_far_from_the_origin() {
    let (f64_err, f32_err) = (all_f64::solve(), all_f32::solve());
    assert!(f64_err < 1e-9, "{f64_err}");
    assert!(f32_err > 1e-5, "the scene must be hard for f32: {f32_err}");
    for (kept, err) in [("f64", f64_fields::solve()), ("df32", df32_fields::solve())] {
        assert!(err < 1e-6, "{kept}: {err}");
    }
}

// --- every kind of parameter and data --------------------------------------

macro_rules! kinds { ($m:ident, $Root:ident, $One:ident, $Turns:ident, $Values:ident, $Offset:ident, $Extra:ident, $root:tt, $real:ident, $kept:ident, $wide:ident) => { mod $m {
    use super::*;
    /// A component generic in its scalar.
    #[arael::model]
    #[arael(component)]
    #[derive(Default, Clone)]
    pub struct $Offset<T: Float> { pub by: RecenteredParam<vect2<T>> }
    impl<T: Float> arael::model::Component for $Offset<T> {}
    /// Data a model may be without.
    #[arael::model]
    #[derive(Default, Clone)]
    pub struct $Extra { pub far: vect3<$kept>, pub gain: $real }
    #[arael::model]
    #[arael(constraint(hb, {
        let x = self.x;
        let q = self.q.rotation_matrix() * x - self.t0;
        let e = self.e.rotation_matrix() * x - self.t0;
        let m = self.m.rotation_matrix() * x;
        let se = self.se.rotation_matrix() * x;
        [q.x - self.r[0], q.y - self.r[1], q.z - self.r[2],
         e.x - self.r[3], e.y - self.r[4], e.z - self.r[5],
         with_wide(m.x - self.r[6]), with_wide(m.y - self.r[7]), with_wide(m.z - self.r[8]),
         se.x - self.r[9], se.y - self.r[10], se.z - self.r[11],
         self.q.x * 0.01, self.q.y * 0.01, self.q.z * 0.01, self.e.x * 0.01, self.e.y * 0.01, self.e.z * 0.01,
         self.m.x * 0.01, self.m.y * 0.01, self.m.z * 0.01, self.se.x * 0.01, self.se.y * 0.01, self.se.z * 0.01]
    }))]
    #[derive(Default)]
    pub struct $Turns {
        pub q: QuaternionParam<$kept>, pub e: EulerAngleParam<$kept>, pub m: MixedEulerAngleParam<$real, $wide>,
        pub se: SimpleEulerAngleParam<$kept>,
        pub x: vect3<$kept>, pub t0: vect3<$kept>, pub r: vect<$real, 12>,
        pub hb: SelfBlock<$Turns, $real>,
    }
    #[arael::model]
    #[arael(constraint(hb, {
        let a = self.a.rotation_matrix * self.p2;
        [a.x - self.r[0], a.y - self.r[1],
         self.v[0] - self.v0[0] - self.r[2], self.v[3] - self.v0[3] - self.r[3],
         self.v[1] - self.v0[1], self.v[2] - self.v0[2],
         (self.o.by.x - self.from.x) * self.gain - self.r[4], (self.o.by.y - self.from.y) * self.gain - self.r[5],
         self.h - self.h0]
    }))]
    #[derive(Default)]
    pub struct $Values {
        pub a: AngleParam<$kept>, pub v: RecenteredParam<vect<$kept, 4>>, pub o: $Offset<$kept>, pub h: Param<$kept>,
        pub p2: vect2<$kept>, pub v0: vect<$kept, 4>, pub from: vect2<$kept>, pub gain: $real, pub h0: $kept, pub r: vect<$real, 6>,
        pub hb: SelfBlock<$Values, $real>,
    }
    #[arael::model]
    #[arael(constraint(hb, {
        let t = self.t * self.x - self.t0;
        let s = self.s * self.x - self.t0;
        [t.x - self.r[0], t.y - self.r[1], t.z - self.r[2],
         s.x - self.r[3], s.y - self.r[4], s.z - self.r[5],
         self.u.unit.x - self.r[6], self.u.unit.y - self.r[7], self.u.unit.z - self.r[8],
         self.k - self.k0 - self.r[9],
         self.t.w.x * 0.01, self.t.w.y * 0.01, self.t.w.z * 0.01, self.s.w.x * 0.01, self.s.w.y * 0.01, self.s.w.z * 0.01,
         (self.s.scale_factor - 1.0) * 0.01]
    }))]
    // an optional group behind a guard, a matrix, the root's data and a
    // robust loss, a plain `with_wide` of a whole row among them
    #[arael(constraint(hb, guard = self.extra.is_some(), loss = |s| loss_huber(s, root.limit), {
        let far = self.turn * self.extra.far;
        let e = self.t * self.x - far;
        [e.x * root.unit, e.y * root.unit, with_wide((self.k - root.origin) * self.extra.gain * 0.01)]
    }))]
    #[derive(Default)]
    pub struct $One {
        pub t: TransformParam<$kept>, pub s: ScaledTransformParam<$kept>, pub u: UnitVecParam<$kept>, pub k: RecenteredParam<$kept>,
        pub x: vect3<$kept>, pub t0: vect3<$kept>, pub k0: $kept, pub r: vect<$real, 10>,
        pub turn: matrix3<$kept>, pub extra: Option<$Extra>,
        pub hb: SelfBlock<$One, $real>,
    }
    #[arael::model]
    #[arael $root]
    #[derive(Default)]
    pub struct $Root {
        pub turns: refs::Vec<$Turns>, pub values: refs::Vec<$Values>, pub ones: refs::Vec<$One>,
        pub origin: $kept, pub limit: $real, pub unit: $real,
    }

    /// One of each parameter, two of them; `fixed` holds some.
    pub fn start(fixed: bool) -> $Root {
        let mut w = $Root { limit: 1.0, unit: 0.5, ..Default::default() };
        let c = |v: vect3d| v.cast::<$kept>();
        let n = |v: f64| num::cast::<f64, $kept>(v).unwrap();
        let (x, t0) = (vect3d::new(1.0, 2.0, 3.0), vect3d::new(1000.0, -2000.0, 3000.0));
        let v0 = vect::<f64, 4> { e: [5000.1, -5000.2, 5000.3, -5000.4] };
        w.origin = n(4000.125);
        for extra in [None, Some($Extra { far: c(vect3d::new(1001.5, -1998.25, 3003.0)), gain: 0.5 })] {
            // f32 offsets for every variant, which then solve one problem
            let r = |i: usize| (at(i).x * 0.1) as f32 as $real;
            let turned = vect3d::new(1.3, 1.9, 3.0).unit() * x.norm();
            let mut turn = $Turns { x: c(x), t0: c(t0), ..Default::default() };
            for (i, v) in [turned.x, turned.y, turned.z].into_iter().enumerate() {
                let from = [t0.x, t0.y, t0.z][i];
                for (at, v) in [(0, v - from), (3, v - from), (6, v), (9, v)] { turn.r.e[at + i] = v as f32 as $real; }
            }
            let mut values = $Values {
                p2: vect2::new(n(1.5), n(-0.5)), gain: 2.0,
                v: RecenteredParam::new(vect { e: v0.e.map(|x| n(x + 0.5)) }), v0: vect { e: v0.e.map(n) },
                o: $Offset { by: RecenteredParam::new(vect2::new(n(3000.5), n(-3000.5))) }, from: vect2::new(n(3000.0), n(-3000.0)),
                h: Param::new(n(0.5)), h0: n(0.2), ..Default::default()
            };
            for i in 0..6 { values.r.e[i] = r(i + 12); }
            let mut one = $One {
                x: c(x), t0: c(t0),
                s: ScaledTransformParam::new(c(t0), quaternd::identity().cast(), n(1.0)),
                t: TransformParam::new(c(t0), quaternd::identity().cast()),
                u: UnitVecParam::new(c(vect3d::new(1.0, 0.1, 0.1))),
                k: RecenteredParam::new(n(4000.25)), k0: n(4000.000001), extra, ..Default::default()
            };
            for i in 0..10 { one.r.e[i] = r(i + 20); }
            for at in [0, 3] { for (i, v) in [1.4, 1.8, 3.1].into_iter().enumerate() { one.r.e[at + i] = v as f32 as $real; } }
            if fixed {
                one.k.optimize = false;
                one.s.optimize_scale = false;
                one.t.optimize_rotation = false;
                turn.se.optimize = false;
                // a plain parameter is of the vector's digits while it is
                // optimized and keeps its own where it is held
                (values.h, values.h0) = (Param::fixed(n(4000000.1)), n(3999999.8));
            }
            w.turns.push(turn);
            w.values.push(values);
            w.ones.push(one);
        }
        w
    }
    /// Every parameter of the solved model, in f64; `solves` in a row.
    pub fn solved(fixed: bool, solves: usize) -> Vec<(&'static str, f64)> {
        let mut w = start(fixed);
        for _ in 0..solves {
            let r = w.solve_dense(&LmConfig { max_iters: 60, ..LmConfig::default() }).unwrap();
            assert!(r.end_cost <= r.start_cost);
        }
        values(&w)
    }

    /// Accepting a step moves the references and leaves what a body reads:
    /// the largest change of a value over three steps.
    pub fn moved_by_accepting() -> f64 {
        let mut w = start(false);
        let mut x = Vec::<$real>::new();
        w.serialize_params(&mut x);
        let mut worst = 0.0f64;
        for step in 0..3 {
            for (i, v) in x.iter_mut().enumerate() { *v += (at(i + 7 * step).x * 1e-2) as $real; }
            w.update_params(&x);
            let trial = works(&w);
            w.advance_params(&mut x);
            w.update_params(&x);
            for (a, b) in works(&w).iter().zip(&trial) { worst = worst.max((a - b).abs()); }
        }
        worst
    }

    /// What a body reads of each parameter, in f64.
    fn works(w: &$Root) -> Vec<f64> {
        let f = |x: $kept| num::cast::<$kept, f64>(x).unwrap();
        let mut out = Vec::new();
        let mut rows = |m: [vect3d; 3]| for r in m { out.extend([r.x, r.y, r.z]); };
        for turn in w.turns.iter() {
            rows(turn.m.rotation_matrix_wide.rows.map(|r| r.cast()));
            for m in [turn.q.rotation_matrix, turn.e.rotation_matrix, turn.se.rotation_matrix] { rows(m.rows.map(|r| r.cast())); }
        }
        for one in w.ones.iter() {
            for m in [one.t.rotation_matrix, one.s.rotation_matrix] { rows(m.rows.map(|r| r.cast())); }
            rows([one.t.translation, one.s.translation, one.u.unit].map(|v| v.cast()));
        }
        for one in w.ones.iter() { out.extend([f(one.s.scale_factor), f(one.k.work())]); }
        for v in w.values.iter() {
            out.extend([f(v.a.sin), f(v.a.cos), f(v.h.work()), f(v.o.by.work().x), f(v.o.by.work().y)]);
            out.extend(v.v.work().e.map(f));
        }
        out
    }

    pub fn values(w: &$Root) -> Vec<(&'static str, f64)> {
        let f = |x: $kept| num::cast::<$kept, f64>(x).unwrap();
        let mut out = Vec::new();
        let mut vec = |name, v: vect3<$kept>| out.extend([(name, f(v.x)), (name, f(v.y)), (name, f(v.z))]);
        for turn in w.turns.iter() {
            vec("e", turn.e.value);
            vec("m", turn.m.value.cast());
            vec("se", turn.se.value);
            vec("q", turn.q.value.rotation_matrix().get_euler_angles());
        }
        for one in w.ones.iter() {
            // one point leaves a transform's rotation free: where it moves it
            vec("t", one.t.rotation.rotation_matrix() * one.x + one.t.translation);
            vec("s", one.s.rotation.rotation_matrix() * one.x * one.s.scale + one.s.translation);
            vec("u", one.u.unit);
        }
        for one in w.ones.iter() { out.extend([("s.s", f(one.s.scale)), ("k", f(one.k.value))]); }
        for v in w.values.iter() {
            out.extend([("a", f(v.a.angle.value)), ("h", f(v.h.value)), ("o", f(v.o.by.value.x)), ("o", f(v.o.by.value.y))]);
            out.extend(v.v.value.e.map(|x| ("v", f(x))));
        }
        out
    }
} } }
kinds!(kinds64, Root64, One64, Turns64, Values64, Offset64, Extra64, (root), f64, f64, f64);
kinds!(kinds_mixed, RootMixed, OneMixed, TurnsMixed, ValuesMixed, OffsetMixed, ExtraMixed, (root, f32), f32, f64, f64);
kinds!(kinds_df32, RootDf, OneDf, TurnsDf, ValuesDf, OffsetDf, ExtraDf, (root, f32, wide = df32), f32, df32, df32);
// no field wider than the root: a step from a reference in the root's scalar
kinds!(kinds32, Root32, One32, Turns32, Values32, Offset32, Extra32, (root, f32), f32, f32, f64);

#[test]
fn every_parameter_kind_keeps_its_digits_in_an_f32_model() {
    for (fixed, solves) in [(false, 1), (false, 3), (true, 2)] {
        let want = kinds64::solved(fixed, solves);
        let mut kinds = vec![("f64", 2e-6, kinds_mixed::solved(fixed, solves)), ("df32", 2e-6, kinds_df32::solved(fixed, solves))];
        // values of thousands are 5e-4 apart in f32; what is held is too
        // large for it
        if !fixed {
            kinds.push(("f32", 5e-3, kinds32::solved(fixed, solves)));
        }
        for (kept, tol, got) in kinds {
            assert_eq!(got.len(), want.len());
            let off: Vec<_> = got.iter().zip(&want).filter(|((_, g), (_, w))| (g - w).abs() > tol)
                .map(|((name, g), (_, w))| format!("{name} {g} against {w}")).collect();
            assert!(off.is_empty(), "{kept}, fixed {fixed}, {solves} solves: {}", off.join(", "));
        }
    }
}

/// An accepted step is folded into the references once: the values a body
/// reads stay, to the rounding of the kept scalar.
#[test]
fn accepting_a_step_changes_no_value() {
    for (kept, tol, worst) in [("f64 in f64", 1e-11, kinds64::moved_by_accepting()), ("f64", 1e-11, kinds_mixed::moved_by_accepting()), ("df32", 1e-9, kinds_df32::moved_by_accepting()), ("f32", 1e-3, kinds32::moved_by_accepting())] {
        assert!(worst < tol, "{kept}: a value moved by {worst:e}");
    }
}

// --- what the parameter vector holds ---------------------------------------

/// The vector carries a `RecenteredParam`'s step from its reference, whatever
/// the two scalars, and leaves `value` alone until the result is read back.
#[test]
fn the_vector_holds_the_step_of_a_recentered_parameter() {
    fn check<F: Float + std::fmt::Debug>() {
        let start = vect3d::new(1000.000001, 2.0, 3.0);
        let mut p = RecenteredParam::new(start);
        let mut x = Vec::<F>::new();
        p.serialize_params(&mut x);
        assert_eq!(x, [F::zero(); 3]);
        x[0] = F::from(1e-6).unwrap();
        p.update_params(&x);
        assert!((p.work().x - 1000.000002).abs() < 1e-12 && p.reference().x == start.x);
        p.advance_params(&mut x);
        assert_eq!((x[0], largest(p.value - start)), (F::zero(), 0.0));
        assert!((p.reference().x - 1000.000002).abs() < 1e-12);
        p.update_params(&x);
        assert_eq!(largest(p.work() - p.reference()), 0.0);
        p.deserialize_params(&x);
        assert_eq!(largest(p.value - p.work()), 0.0);
        // a state is returned to by its value
        p.value = start;
        p.update_self();
        assert_eq!((largest(p.work() - start), largest(p.reference() - start)), (0.0, 0.0));
    }
    check::<f32>();
    check::<f64>();

    let mut p = RecenteredParam::fixed(2.5f64);
    let mut x = Vec::<f32>::new();
    p.serialize_params(&mut x);
    p.update_params(&x);
    p.advance_params(&mut x);
    p.deserialize_params(&x);
    assert!(x.is_empty() && p.value == 2.5 && p.work() == 2.5 && p.reference() == 2.5);
}

/// A `Param`'s entries are its value, rounded where the vector is narrower.
#[test]
fn the_vector_holds_the_value_of_a_plain_parameter() {
    let value = 1000.000001f64;
    let mut p = Param::new(value);
    let mut x = Vec::<f32>::new();
    p.serialize_params(&mut x);
    assert_eq!(x, [1000.0f32]);
    x[0] = 1001.5;
    p.update_params(&x);
    p.advance_params(&mut x);
    assert_eq!((p.work(), p.value, x[0]), (1001.5, value, 1001.5));
    p.deserialize_params(&x);
    assert_eq!(p.value, 1001.5);
}

// --- the start of a solve in a body ----------------------------------------

macro_rules! drift { ($m:ident, $Root:ident, $Spot:ident, $root:tt, $real:ident) => { mod $m {
    use super::*;
    /// Pulled to `goal` and, as strongly, to where the solve started.
    #[arael::model]
    #[arael(constraint(hb, {
        let pull = self.pos - self.goal;
        let drift = self.pos - self.pos_value;
        [pull.x, pull.y, pull.z, drift.x, drift.y, drift.z]
    }))]
    #[derive(Default)]
    pub struct $Spot { pub pos: RecenteredParam<vect3<f64>>, pub goal: vect3<f64>, pub hb: SelfBlock<$Spot, $real> }
    #[arael::model]
    #[arael $root]
    #[derive(Default)]
    pub struct $Root { pub spots: refs::Vec<$Spot> }

    pub fn make() -> $Root {
        let mut w = $Root::default();
        for i in 0..3 {
            w.spots.push($Spot { pos: RecenteredParam::new(FAR + at(i)), goal: FAR + at(i + 10) * 3.0, ..Default::default() });
        }
        w
    }
    /// Damped enough that a solve takes several steps.
    pub fn config() -> LmConfig<$real> {
        LmConfig { initial_lambda: 1.0, max_iters: 60, ..LmConfig::default() }
    }
    /// How far the spots are from halfway between their start and goal.
    pub fn error(w: &$Root) -> f64 {
        w.spots.iter().enumerate().map(|(i, s)| largest(s.pos.value - (FAR + at(i) + s.goal) * 0.5)).fold(0.0, f64::max)
    }
} } }
drift!(drift32, Drift32, Spot32, (root, f32), f32);
drift!(drift64, Drift64, Spot64, (root), f64);

/// `pos_value` is the start of the solve through every accepted step.
#[test]
fn the_value_of_a_recentered_parameter_is_the_start_of_the_solve() {
    let mut w = drift64::make();
    let r = w.solve_dense(&drift64::config()).unwrap();
    assert!(r.accepted_iterations > 2 && drift64::error(&w) < 1e-5, "f64: {} steps, off by {}", r.accepted_iterations, drift64::error(&w));
    let mut w = drift32::make();
    let r = w.solve_dense(&drift32::config()).unwrap();
    assert!(r.accepted_iterations > 2 && drift32::error(&w) < 1e-4, "f32: {} steps, off by {}", r.accepted_iterations, drift32::error(&w));
}

// --- what reads an f64 field is computed in f64 ----------------------------

mod promoted {
    use super::*;
    /// Every number is exact in f32 and every product of two needs f64: at
    /// 1.2e7 an f32 has steps of 1, at 1.7e7 of 2.
    #[arael::model]
    #[arael(constraint(hb, loss = |s| loss_huber(s, self.limit), {
        let d = self.a * self.b - self.c * self.d;
        [self.x - d,
         branch(d - self.least, self.y - d, self.y + d),
         self.z - (self.f * self.g - self.h),
         0.5 * branch(d - self.least, self.w - d, self.w * 3.0 + d),
         // of these the derivative needs f64 too: d, which in f32 is zero
         d * self.s - 1.0,
         match self.pick { 0 => self.m, _ => d * self.m - 1.0 },
         // and of this, which reads no f64 field
         self.one - self.n * (self.t * self.u - self.v * self.k)]
    }))]
    pub struct Product {
        pub a: f64, pub b: f64, pub c: f64, pub d: f64, pub least: f64, pub limit: f64, pub pick: f64, pub one: f64,
        pub f: f32, pub g: f32, pub h: f64,
        pub t: f32, pub u: f32, pub v: f32, pub k: f32,
        pub x: Param<f32>, pub y: Param<f32>, pub z: Param<f32>, pub w: Param<f32>,
        pub s: Param<f32>, pub m: Param<f32>, pub n: Param<f32>,
        pub hb: SelfBlock<Product, f32>,
    }
    #[arael::model]
    #[arael(root, f32)]
    #[derive(Default)]
    pub struct Products { pub all: refs::Vec<Product> }

    pub fn make() -> Products {
        let mut w = Products::default();
        w.all.push(Product {
            a: 4000.5, b: 3000.5, c: 4000.0, d: 3000.875, least: 0.2, limit: 1000.0, pick: 1.0, one: 1.0,
            f: 4097.0, g: 4099.0, h: 16793602.5,
            t: 4000.5, u: 3000.5, v: 4000.0, k: 3000.875,
            x: Param::new(1.0), y: Param::new(1.0), z: Param::new(1.0), w: Param::new(1.0),
            s: Param::new(1.0), m: Param::new(1.0), n: Param::new(1.0),
            hb: SelfBlock::new(),
        });
        w
    }
    /// How far the solved values are from d = a * b - c * d, the same on the
    /// arm it selects, f * g - h, and 1 / d.
    pub fn error(w: &Products) -> f32 {
        let p = w.all.iter().next().unwrap();
        [p.x.value - 0.25, p.y.value - 0.25, p.z.value - 0.5, p.w.value - 0.25, p.s.value - 4.0, p.m.value - 4.0, p.n.value - 4.0]
            .into_iter().fold(0.0, |m, e| m.max(e.abs()))
    }
}

/// Products, the condition of a branch and the f32 factors of a row are
/// computed in f64 where it reads an f64 field, and so are its derivatives,
/// without `with_wide`.
#[test]
fn what_reads_an_f64_field_is_computed_in_f64() {
    let mut w = promoted::make();
    w.solve_dense(&LmConfig::<f32>::default()).unwrap();
    assert!(promoted::error(&w) < 1e-6, "off by {}", promoted::error(&w));
}

// Only the additive offset is wide. Differentiating removes the addition
// and exposes a branch that was inside the wide arithmetic.
#[arael::model]
#[arael(constraint(hb, {
    let q = self.c - identity(self.big + self.b);
    let chosen = branch(q, -2.0 * self.x, 3.0 * self.x);
    let selected = match self.arm { 0 => chosen, _ => -self.x };
    [self.offset + chosen,
     self.offset + branch(self.b, chosen, 0.0),
     self.offset + selected,
     with_wide(chosen - 6.0),
     // Only one arm is wide. Both offsets disappear in the derivative.
     branch(self.b, self.local + chosen, self.offset + chosen),
     match self.arm { 0 => self.local + chosen, _ => self.offset + chosen }]
}))]
struct Switched {
    arm: u32, big: f32, b: f32, c: f32, local: f32, offset: f64, x: Param<f32>,
    hb: SelfBlock<Switched, f32>,
}

#[arael::model]
#[arael(root, f32, jacobian)]
#[derive(Default)]
struct Switches { rows: refs::Vec<Switched> }

fn switches() -> Switches {
    let mut m = Switches::default();
    // At 2^24, adding 1 in f32 leaves q = 0. In f64 q = -1.
    m.rows.push(Switched {
        arm: 0, big: 16777216.0, b: 1.0, c: 16777216.0, local: 4.0, offset: -6.0,
        x: Param::new(1.0), hb: SelfBlock::new(),
    });
    m
}

#[test]
fn a_branch_exposed_by_differentiation_keeps_the_rows_precision() {
    use arael::simple_lm::RootProblem;
    let mut m = switches();
    let mut x = Vec::new();
    m.serialize(&mut x);
    let jac = m.calc_jacobian(&x);
    let lo = m.calc_jacobian(&[0.75]);
    let hi = m.calc_jacobian(&[1.25]);
    assert_eq!(jac.rows.len(), 6);
    for (i, row) in jac.rows.iter().enumerate() {
        let expected = if i < 4 { 3.0 } else { -2.0 };
        assert_eq!(row.residual, -expected);
        let slope = (hi.rows[i].residual - lo.rows[i].residual) / 0.5;
        assert_eq!(slope, expected);
        assert_eq!(row.entries, [(0, slope)]);
    }
    let (mut g, mut h) = ([0.0], [0.0]);
    m.calc_grad_hessian_dense(&x, &mut g, &mut h);
    assert_eq!((g, h), ([-88.0], [88.0]));
    let result = m.solve_dense(&LmConfig::<f32>::default()).unwrap();
    assert!(result.end_cost < 1e-10 && (m.rows[0].x.value - 2.0).abs() < 1e-5);
}

// Rows that are off on the other side of a branch are skipped. Whether they
// are is decided as the branch decides it: here -0.5 in f32, 0.5 in f64.
macro_rules! skipped { ($m:ident, $Row:ident, $Root:ident, $body:tt) => { mod $m {
    use super::*;
    #[arael::model]
    #[arael(constraint(hb, $body))]
    pub struct $Row { pub big: f32, pub b: f32, pub c: f32, pub gain: f64, pub x: Param<f32>, pub hb: SelfBlock<$Row, f32> }
    #[arael::model]
    #[arael(root, f32, jacobian)]
    #[derive(Default)]
    pub struct $Root { pub rows: refs::Vec<$Row> }
    /// On in f64 alone, and with `b` = 0 off in both.
    pub fn make(b: f32) -> $Root {
        let mut m = $Root::default();
        m.rows.push($Row { big: 16777216.0, b, c: 16777216.0, gain: 2.0, x: Param::new(1.0), hb: SelfBlock::new() });
        m
    }
    #[test]
    fn a_row_is_skipped_where_its_branch_is_off() {
        use arael::simple_lm::RootProblem;
        for b in [1.0, 0.0] {
            let mut m = make(b);
            m.serialize(&mut Vec::new());
            let r = if b == 1.0 { -4.0 } else { 0.0 };
            assert_eq!(m.calc_jacobian(&[1.0]).rows[0].residual, r);
            let (mut g, mut h) = ([0.0], [0.0]);
            let cost = m.calc_grad_hessian_dense(&[1.0], &mut g, &mut h);
            assert_eq!((cost, g[0], h[0]), if b == 1.0 { (16.0, -16.0, 8.0) } else { (0.0, 0.0, 0.0) });
        }
        let mut m = make(1.0);
        m.solve_dense(&LmConfig::<f32>::default()).unwrap();
        assert!((m.rows.iter().next().unwrap().x.value - 3.0).abs() < 1e-3);
    }
} } }
skipped!(off_in_a_wide_row, OffRow, OffRows, {
    [self.gain * branch(identity(self.big + self.b) - self.c - 0.5, self.x - 3.0, 0.0)]
});
skipped!(off_in_a_scope, OffScope, OffScopes, {
    [with_wide(branch(identity(self.big + self.b) - self.c - 0.5, 2.0 * (self.x - 3.0), 0.0))]
});
// The branch on its own is decided in f32, as the one around it: the row
// in its arm by a scope of its own.
skipped!(off_in_two_scalars, OffTwice, OffTwices, {
    let q = identity(self.big + self.b) - self.c - 0.5;
    [branch(q + 1.0, with_wide(branch(q, 2.0 * (self.x - 3.0), 0.0)), 0.0)]
});

// --- data on the parent of a constraint ------------------------------------

macro_rules! views { ($m:ident, $Root:ident, $View:ident, $Mark:ident, $Gain:ident, $Seen:ident, $Lens:ident, $root:tt, $real:ident, $kept:ident) => { mod $m {
    use super::*;
    /// Data generic in its scalar, held by the parent.
    #[arael::model]
    #[derive(Default, Clone)]
    pub struct $Lens<T: Float> { pub shift: vect3<T> }
    #[arael::model]
    #[derive(Default)]
    pub struct $Mark { pub pos: RecenteredParam<vect3<$kept>>, pub hb: SelfBlock<$Mark, $real> }
    #[arael::model]
    #[derive(Default)]
    pub struct $Gain { pub k: Param<$real>, pub hb: SelfBlock<$Gain, $real> }
    /// A constant view: its observations read `r`, `t` and `lens` by the
    /// parent's name and as `parent`.
    #[arael::model]
    #[derive(Default)]
    pub struct $View {
        #[arael(ref = root.gains)] pub gain: Ref<$Gain>,
        pub r: matrix3<$kept>, pub t: vect3<$kept>, pub lens: $Lens<$kept>, pub seen: std::vec::Vec<$Seen>,
    }
    #[arael::model]
    #[arael(constraint([hb], parent = view, {
        let p = (view.r * mark.pos + view.t) * view.gain.k;
        let q = mark.pos - parent.lens.shift;
        [p.x - self.at.x, p.y - self.at.y, p.z - self.at.z, q.x - self.off.x, q.y - self.off.y, q.z - self.off.z]
    }))]
    #[derive(Default)]
    pub struct $Seen {
        #[arael(ref = root.marks)] pub mark: Ref<$Mark>,
        pub at: vect3<$real>, pub off: vect3<$real>,
        pub hb: CrossBlock<$Mark, $Gain, $real>,
    }
    #[arael::model]
    #[arael $root]
    #[derive(Default)]
    pub struct $Root { pub marks: refs::Vec<$Mark>, pub gains: refs::Vec<$Gain>, pub views: refs::Vec<$View> }

    /// Marks far from the origin in two constant views.
    pub fn make() -> $Root {
        let mut w = $Root::default();
        let marks: Vec<_> = (0..6).map(|i| w.marks.push($Mark { pos: RecenteredParam::new((FAR + at(i) + at(i + 20) * 0.1).cast()), ..Default::default() })).collect();
        for v in 0..2 {
            let gain = w.gains.push($Gain { k: Param::new(1.2), ..Default::default() });
            let r = quaternd::new(0.6, vect3d::new(0.0, 0.8, 0.0)).rotation_matrix();
            let (t, shift) = (at(v + 30) - r * FAR, FAR - at(v + 40));
            let seen = marks.iter().enumerate().map(|(i, &mark)| $Seen {
                mark, at: (r * (FAR + at(i)) + t).cast(), off: (FAR + at(i) - shift).cast(), ..Default::default()
            }).collect();
            w.views.push($View { gain, r: r.cast(), t: t.cast(), lens: $Lens { shift: shift.cast() }, seen });
        }
        w
    }
    pub fn error(w: &$Root) -> f64 {
        w.marks.iter().enumerate().map(|(i, m)| largest(m.pos.value.cast::<f64>() - (FAR + at(i)))).fold(0.0, f64::max)
    }
} } }
views!(views64, ViewRoot64, View64, Mark64, Gain64, Seen64, Lens64, (root), f64, f64);
views!(views_mixed, ViewRootMixed, ViewMixed, MarkMixed, GainMixed, SeenMixed, LensMixed, (root, f32), f32, f64);

/// Wide data a body reads through `parent` keeps its digits.
#[test]
fn wide_data_of_a_parent_keeps_its_digits() {
    let mut w = views64::make();
    w.solve_dense(&LmConfig::default()).unwrap();
    assert!(views64::error(&w) < 1e-6, "f64: {}", views64::error(&w));
    let mut w = views_mixed::make();
    w.solve_dense(&LmConfig::default()).unwrap();
    assert!(views_mixed::error(&w) < 1e-5, "f64 fields: {}", views_mixed::error(&w));
}

// --- on a device -----------------------------------------------------------

// --- a transform inside a component ----------------------------------------

mod nested {
    use super::*;
    #[arael::model]
    #[arael(component)]
    #[derive(Default, Clone)]
    pub struct Mount<T: Float> { pub at: TransformParam<T> }
    impl<T: Float> arael::model::Component for Mount<T> {}
    #[arael::model]
    #[arael(constraint(hb, {
        let p = self.mount.at.rotation_matrix * self.arm + self.mount.at.translation - self.goal;
        [p.x, p.y, p.z, self.mount.at.w.x * 0.1, self.mount.at.w.y * 0.1, self.mount.at.w.z * 0.1]
    }))]
    #[derive(Default)]
    pub struct Rig { pub mount: Mount<f64>, pub arm: vect3<f64>, pub goal: vect3<f64>, pub hb: SelfBlock<Rig, f32> }
    #[arael::model]
    #[arael(root, f32)]
    #[derive(Default)]
    pub struct Rigs { pub rigs: refs::Vec<Rig> }

    pub fn make() -> Rigs {
        let mut w = Rigs::default();
        for i in 0..3 {
            let mut rig = Rig { arm: at(i), goal: FAR + at(i + 3), ..Default::default() };
            rig.mount.at = TransformParam::new(FAR + at(i + 6) * 0.1, quaternd::identity());
            w.rigs.push(rig);
        }
        w
    }
}

#[test]
fn a_wide_transform_inside_a_component_keeps_its_digits() {
    let mut w = nested::make();
    w.solve_dense(&LmConfig { max_iters: 60, ..LmConfig::default() }).unwrap();
    for rig in w.rigs.iter() {
        let at = &rig.mount.at;
        let e = at.rotation.rotate(rig.arm) + at.translation - rig.goal;
        assert!(largest(e) < 1e-6, "{e:?}");
    }
}

#[cfg(any(feature = "gpu-cuda", feature = "gpu-hip", feature = "gpu-cpu", gpu_metal))]
mod device {
    use super::*;
    use arael::__gpu::{device_check, Device, Wide};
    use arael::simple_lm::{lm_solve, EnvelopeMode, GpuDevice, GpuWide, GpuWork, LmProblemInternals, RootProblem, SchurPolicy, SparseFaer, SparseFaerOptions};
    use std::sync::Arc;

    /// `problem` assembled on `dev` at its start and at a step from it, in
    /// both wide scalars, against the host.
    fn check_on<T: Float + 'static, P: LmProblemInternals<T> + RootProblem<T>, D: Device>(dev: D, make: &impl Fn() -> P, what: &str) {
        let dev = Arc::new(dev);
        if size_of::<T>() == 8 && !dev.arch().has_f64 {
            return;
        }
        let (cost_tol, tol) = if size_of::<T>() == 8 { (1e-10, 1e-10) } else { (1e-5, 1e-4) };
        let wides = if dev.arch().has_f64 { vec![Wide::F64, Wide::Df32] } else { vec![Wide::Df32] };
        for wide in wides {
            let mut w = make();
            assert_eq!(LmProblemInternals::<T>::device_unsupported(&w), None, "{what}");
            let mut x = Vec::new();
            w.serialize(&mut x);
            let moved: Vec<T> = x.iter().enumerate().map(|(i, &v)| v + T::from(at(i).x * 1e-2).unwrap()).collect();
            for x1 in [&x, &moved] {
                let chk = device_check(&mut w, &x, x1, &dev, wide);
                assert!(chk.values > 0 && (chk.device_cost - chk.host_cost).abs() <= cost_tol * chk.host_cost, "{what} {wide:?}: {chk:?}");
                assert!(chk.grad_err < tol && chk.hess_err < tol, "{what} {wide:?}: {chk:?}");
            }
        }
    }

    fn check<T: Float + 'static, P: LmProblemInternals<T> + RootProblem<T>>(make: impl Fn() -> P, what: &str) {
        #[cfg(feature = "gpu-cpu")]
        check_on(arael::__gpu::cpu::CpuDevice::new(0).unwrap(), &make, what);
        #[cfg(feature = "gpu-cuda")]
        check_on(arael::__gpu::cuda::CudaDevice::new(0).unwrap(), &make, what);
        #[cfg(feature = "gpu-hip")]
        check_on(arael::__gpu::hip::HipDevice::new(0).unwrap(), &make, what);
        #[cfg(gpu_metal)]
        check_on(arael::__gpu::metal::MetalDevice::new(0).unwrap(), &make, what);
    }

    /// Every runtime compiled in, in each wide scalar it has.
    fn devices() -> Vec<(String, GpuDevice)> {
        #[allow(unused_mut)]
        let mut v: Vec<(&str, GpuDevice)> = Vec::new();
        #[cfg(feature = "gpu-cpu")]
        v.push(("cpu", GpuDevice::cpu()));
        #[cfg(feature = "gpu-cuda")]
        v.push(("cuda", GpuDevice::cuda(0)));
        #[cfg(feature = "gpu-hip")]
        v.push(("hip", GpuDevice::hip(0)));
        #[cfg(gpu_metal)]
        v.push(("metal", GpuDevice::metal(0)));
        v.into_iter()
            .flat_map(|(name, d)| {
                let df32 = (format!("{name} df32"), d.clone().with_wide(GpuWide::Df32));
                if d.has_f64() { vec![(name.to_string(), d), df32] } else { vec![df32] }
            })
            .collect()
    }

    macro_rules! solve_on { ($name:ident, $t:ident) => {
        /// `w` solved on `gpu`, its LM loop there, `solves` times in a row;
        /// the accepted steps of the last.
        fn $name<P: LmProblemInternals<$t> + RootProblem<$t>>(
            w: &mut P, gpu: &GpuDevice, policy: SchurPolicy, solves: usize, config: &LmConfig<$t>, what: &str,
        ) -> usize {
            let options = SparseFaerOptions::default()
                .with_policy(policy)
                .with_envelope_schur(EnvelopeMode::Never)
                .with_gpu(Some(gpu.clone()))
                .with_gpu_assembly(true);
            let mut solver = SparseFaer::<$t>::from_options(&options);
            let mut accepted = 0;
            for _ in 0..solves {
                let mut x = Vec::new();
                w.serialize(&mut x);
                let r = lm_solve(&x, &mut solver, w, config).unwrap();
                assert!(r.end_cost <= r.start_cost, "{what}");
                w.deserialize(&r.x);
                accepted = r.accepted_iterations;
            }
            let report = solver.gpu_report();
            assert!(report.as_ref().is_some_and(|r| r.work == GpuWork::Loop), "{what}: the loop did not run on the device: {report:?}");
            accepted
        }
    } }
    solve_on!(solve_on, f32);
    solve_on!(solve_on_f64, f64);

    fn config() -> LmConfig<f32> {
        LmConfig { max_iters: 60, ..LmConfig::default() }
    }

    #[test]
    fn a_far_scene_with_wide_fields_assembles_on_the_device() {
        check(f64_fields::make, "the far scene with f64 fields");
        check(df32_fields::make, "the far scene with df32 fields");
    }

    #[test]
    fn every_kind_in_f64_assembles_on_the_device() {
        check(|| kinds_mixed::start(false), "every kind in f64");
    }

    #[test]
    fn every_kind_in_df32_assembles_on_the_device() {
        check(|| kinds_df32::start(false), "every kind in df32");
    }

    /// The references in the root's own scalar.
    #[test]
    fn every_kind_in_the_roots_scalar_assembles_on_the_device() {
        check(|| kinds32::start(false), "every kind in f32 in an f32 root");
        check(|| kinds64::start(false), "every kind in f64 in an f64 root");
    }

    #[test]
    fn wide_data_of_a_parent_assembles_and_solves_on_the_device() {
        check(views_mixed::make, "f64 data of the parent");
        for (name, gpu) in devices() {
            let mut w = views_mixed::make();
            solve_on(&mut w, &gpu, SchurPolicy::Never, 1, &config(), &name);
            assert!(views_mixed::error(&w) < 1e-5, "{name}: {}", views_mixed::error(&w));
        }
    }

    #[test]
    fn a_branch_exposed_by_differentiation_solves_on_the_device() {
        check(switches, "branches in wide rows");
        for (name, gpu) in devices() {
            let mut m = switches();
            solve_on(&mut m, &gpu, SchurPolicy::Never, 1, &config(), &name);
            assert!((m.rows[0].x.value - 2.0).abs() < 1e-5, "{name}: x = {}", m.rows[0].x.value);
        }
    }

    #[test]
    fn a_row_is_skipped_where_its_branch_is_off_on_the_device() {
        macro_rules! solve { ($($m:ident)*) => { $(
            for b in [1.0, 0.0] {
                check(|| $m::make(b), stringify!($m));
            }
            for (name, gpu) in devices() {
                let mut m = $m::make(1.0);
                solve_on(&mut m, &gpu, SchurPolicy::Never, 1, &config(), &name);
                let x = m.rows.iter().next().unwrap().x.value;
                assert!((x - 3.0).abs() < 1e-3, "{name}, {}: x = {x}", stringify!($m));
            }
        )* } }
        solve!(off_in_a_wide_row off_in_a_scope off_in_two_scalars);
    }

    #[test]
    fn what_reads_an_f64_field_is_computed_in_f64_on_the_device() {
        check(promoted::make, "products of f64 fields");
        for (name, gpu) in devices() {
            let mut w = promoted::make();
            solve_on(&mut w, &gpu, SchurPolicy::Never, 1, &config(), &name);
            assert!(promoted::error(&w) < 1e-6, "{name}: off by {}", promoted::error(&w));
        }
    }

    #[test]
    fn fixed_wide_parameters_assemble_on_the_device() {
        check(|| kinds_mixed::start(true), "every kind in f64, some fixed");
        check(|| kinds64::start(true), "every kind in f64 in an f64 root, some fixed");
    }

    /// `pos_value` stays the start of the solve while the device moves the
    /// reference.
    #[test]
    fn the_value_of_a_recentered_parameter_is_the_start_of_the_solve_on_the_device() {
        for (name, gpu) in devices() {
            let mut w = drift32::make();
            let steps = solve_on(&mut w, &gpu, SchurPolicy::Never, 1, &drift32::config(), &name);
            assert!(steps > 2 && drift32::error(&w) < 1e-4, "{name}, f32: {steps} steps, off by {}", drift32::error(&w));
            if gpu.has_f64() {
                let mut w = drift64::make();
                let steps = solve_on_f64(&mut w, &gpu, SchurPolicy::Never, 1, &drift64::config(), &name);
                assert!(steps > 2 && drift64::error(&w) < 1e-5, "{name}, f64: {steps} steps, off by {}", drift64::error(&w));
            }
        }
    }

    /// The device computes no caches of a component's fields: it says so, and
    /// the host assembles.
    #[test]
    fn a_wide_transform_inside_a_component_has_no_device_form() {
        let why = LmProblemInternals::<f32>::device_unsupported(&nested::make()).expect("no device form");
        assert!(why.contains("rig.mount.at"), "{why}");
    }

    #[test]
    fn a_far_scene_with_wide_fields_solves_on_the_device() {
        for (name, gpu) in devices() {
            let mut w = f64_fields::make();
            solve_on(&mut w, &gpu, SchurPolicy::Force, 1, &config(), &name);
            assert!(f64_fields::error(&w) < 1e-6, "{name}, f64 fields: {}", f64_fields::error(&w));
            let mut w = df32_fields::make();
            solve_on(&mut w, &gpu, SchurPolicy::Force, 1, &config(), &name);
            assert!(df32_fields::error(&w) < 1e-6, "{name}, df32 fields: {}", df32_fields::error(&w));
        }
    }

    /// The references a device moved come back into the model: a solve that
    /// starts from them stays.
    #[test]
    fn every_parameter_kind_comes_back_from_the_device() {
        for (name, gpu) in devices() {
            for (fixed, solves) in [(false, 1), (false, 2), (true, 2)] {
                let want = kinds64::solved(fixed, solves);
                let mut w = kinds_mixed::start(fixed);
                solve_on(&mut w, &gpu, SchurPolicy::Never, solves, &config(), &name);
                let got = kinds_mixed::values(&w).into_iter();
                let off: Vec<_> = got.zip(&want).filter(|((_, g), (_, w))| (g - w).abs() > 5e-6)
                    .map(|((what, g), (_, w))| format!("{what} {g} against {w}")).collect();
                assert!(off.is_empty(), "{name}, fixed {fixed}, {solves} solves: {}", off.join(", "));
            }
        }
    }
}
