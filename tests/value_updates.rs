//! Value sweeps must leave derivative storage untouched. The next
//! linearization must refresh it, even at the same parameters.

use arael::angle::AngleParam;
use arael::model::Derivatives;
use arael::threads::Context;
use arael::model::{
    EulerAngleParam, ExtendedModel, JacobianModel, MixedEulerAngleParam, Model,
    QuaternionParam, SelfBlock, SimpleEulerAngleParam,
};
use arael::quatern::quaternd;
use arael::refs;
use arael::simple_lm::{LmProblem, LmProblemInternals, RootProblem};
use arael::transform::{ScaledTransformParam, TransformParam};
use arael::unitvec::UnitVecParam;
use arael::vect::vect3d;

#[arael::model]
#[arael(constraint(hb, name = "rot", {
    let a = rotation.simple.rotation_matrix();
    let b = rotation.euler.rotation_matrix();
    let c = rotation.mixed.rotation_matrix();
    let d = rotation.q.rotation_matrix();
    [a[1][0], b[2][1], c[0][2], d[1][2]]
}))]
#[derive(Default)]
struct Rotation {
    simple: SimpleEulerAngleParam<f64>,
    euler: EulerAngleParam<f64>,
    mixed: MixedEulerAngleParam<f64>,
    q: QuaternionParam<f64>,
    #[arael(symbolic = q.z)]
    yaw: f64,
    hb: SelfBlock<Rotation>,
}

#[arael::model]
#[arael(root, jacobian)]
struct Rotations {
    items: refs::Vec<Rotation>,
}

fn samples(r: &Rotation) -> [f64; 4] {
    [
        r.simple.rotation_matrix_deriv()[2][1][0],
        r.euler.rotation_matrix_deriv()[0][2][1],
        r.mixed.rotation_matrix_deriv()[1][0][2],
        r.q.rotation_matrix_deriv()[0][1][2],
    ]
}

#[test]
fn trial_cost_and_device_packing_skip_rotation_jacobians() {
    let mut m = Rotations { items: refs::Vec::new() };
    m.items.push(Rotation::default());
    let mut x = Vec::new();
    m.serialize(&mut x);
    let mut ctx = Context::new();
    m.begin_with_context(&mut ctx);
    for sign in [1.0, -1.0] {
        for (i, v) in x.iter_mut().enumerate() {
            *v = sign * 0.02 * (i + 1) as f64;
        }
        let cost = m.calc_cost_with_context(&x, &mut ctx);
        assert!(cost.is_finite() && cost > 0.0);
        assert_eq!(cost, m.calc_cost_table(&x)["rot"]);
        LmProblemInternals::update_params(&mut m, &x);
        let r = &m.items[0usize];
        assert_eq!(ctx.derivative_bytes(), 0);
        assert_eq!(r.yaw, r.q.rotation_matrix.get_euler_angles().z);
        assert!(r.yaw * sign > 0.0);
        assert_eq!(r.euler.work().x, r.euler.rotation_matrix.get_euler_angles().x);
        assert_eq!(r.mixed.work().y, r.mixed.rotation_matrix_wide.get_euler_angles().y);
    }
    let trial = m.calc_cost(&x);
    let mut g = vec![0.0; x.len()];
    let mut h = vec![0.0; x.len() * x.len()];
    let full = m.calc_grad_hessian_dense_with_context(&x, &mut g, &mut h, &mut ctx);
    let bytes = 4 * 27 * size_of::<f64>();
    assert_eq!(ctx.derivative_bytes(), bytes);
    assert!((full - trial).abs() < 1e-14);
    assert!(g.iter().chain(&h).all(|v| v.is_finite()));
    let first = samples(&m.items[0usize]);
    assert!(first.into_iter().all(f64::is_finite));
    x.fill(0.0);
    assert_eq!(m.calc_cost_with_context(&x, &mut ctx), 0.0);
    let expected = [1.0, 1.0, 1.0, -1.0];
    assert_ne!(first, expected);
    assert_eq!(samples(&m.items[0usize]), expected);
    let jac = m.calc_jacobian(&x);
    for (row, (column, derivative)) in jac.rows.iter().zip([2, 3, 7, 9].into_iter().zip(expected)) {
        assert!(row.entries.contains(&(column, derivative)));
    }
    m.calc_grad_hessian_dense_with_context(&x, &mut g, &mut h, &mut ctx);
    // The Hessian of the sum of squared residuals is 2 * J^T J here.
    for i in [2, 3, 7, 9] { assert_eq!(h[i * x.len() + i], 2.0); }
    assert_eq!(ctx.derivative_bytes(), bytes);
    assert_eq!(ctx.clone().derivative_bytes(), 0);
    ctx.clear_blocks();
    assert_eq!(ctx.derivative_bytes(), 0);
}

#[arael::model]
#[arael(root)]
#[arael(constraint(hb, {
    let p = motion.pose * motion.point;
    let q = motion.sim * motion.point;
    let n = motion.dir.unit;
    [p.x, p.y, q.y, q.z, n.x, n.y, sin(motion.angle.angle)]
}))]
struct Motion {
    pose: TransformParam,
    sim: ScaledTransformParam,
    dir: UnitVecParam,
    angle: AngleParam,
    point: vect3d,
    hb: SelfBlock<Motion>,
}

#[test]
fn value_sweeps_preserve_scale_and_partial_freezes() {
    let point = vect3d::new(0.4, -0.5, 0.6);
    let q = quaternd::from_euler_angles(point);
    for (rotation, translation) in [(true, true), (true, false), (false, true), (false, false)] {
        let mut m = Motion {
            pose: TransformParam::new(point, q),
            sim: ScaledTransformParam::new(point, q, 1.7),
            dir: UnitVecParam::new(point),
            angle: AngleParam::new(0.6),
            point,
            hb: SelfBlock::new(),
        };
        m.pose.optimize_rotation = rotation;
        m.pose.optimize_translation = translation;
        m.sim.optimize_rotation = rotation;
        m.sim.optimize_translation = translation;
        m.sim.optimize_scale = rotation;
        m.dir.optimize = translation;
        let mut x = Vec::new();
        m.serialize(&mut x);
        for v in &mut x { *v += 0.1; }
        let mut ctx = Context::new();
        let trial = m.calc_cost_with_context(&x, &mut ctx);
        assert!(!ctx.has_blocks(), "a cost alone cannot mark the block structure as built");
        assert_eq!(ctx.derivative_bytes(), 0);
        assert!(trial.is_finite());
        assert_eq!(m.angle.sin, 0.7f64.sin());
        assert!((m.sim.scale_factor - 1.7 * if rotation { 0.1f64.exp() } else { 1.0 }).abs() < 1e-12);
        let mut g = vec![0.0; x.len()];
        let mut h = vec![0.0; x.len() * x.len()];
        let full = m.calc_grad_hessian_dense_with_context(&x, &mut g, &mut h, &mut ctx);
        assert!((full - trial).abs() < 1e-12);
        assert!(g.iter().chain(&h).all(|v| v.is_finite()));
        // Two poses share one zero row per inactive array kind.
        let rotations = if rotation { 2 } else { 1 };
        let translations = match (rotation, translation) {
            (true, true) => 4,
            (false, true) => 3,
            (_, false) => 1,
        };
        assert_eq!(ctx.derivative_bytes(), (27 * rotations + 9 * translations + 6) * size_of::<f64>());
        let mut direct = Derivatives::default();
        direct.linearize(&mut m, &x);
        if rotation {
            assert_eq!(m.pose.__rotation_matrix_dw(&direct)[0][0].x, m.pose.rotation_matrix_dw()[0][0].x);
            assert_eq!(m.sim.__translation_dw(&direct)[0].x, m.sim.translation_dw()[0].x);
        }
        if translation {
            assert_eq!(m.pose.__translation_dd(&direct)[0].x, m.pose.translation_dd()[0].x);
            assert_eq!(m.dir.__unit_d(&direct)[0].z, m.dir.unit_d()[0].z);
        }
    }
}

#[arael::model]
#[arael(root, extended)]
struct Hook {
    q: QuaternionParam<f64>,
    hb: SelfBlock<Hook>,
}

impl ExtendedModel<f64> for Hook {
    fn extended_cost(&self, _: &[f64]) -> f64 {
        self.q.rotation_matrix_deriv()[2][1][0]
    }
}

#[test]
fn extended_cost_has_fresh_derivatives() {
    let mut m = Hook { q: QuaternionParam::default(), hb: SelfBlock::new() };
    let mut x = Vec::new();
    m.serialize(&mut x);
    assert_eq!(m.calc_cost(&x), 1.0);
    x[2] = 0.3;
    let cost = m.calc_cost(&x);
    assert_ne!(cost, 1.0);
    assert_eq!(cost, m.q.rotation_matrix_deriv()[2][1][0]);
}

#[arael::model]
struct Children {
    inner: Rotation,
    #[arael(compute = self.inner.q.rotation_matrix_deriv()[2][1][0])]
    derivative: f64,
}

#[arael::model]
struct Computed {
    ea: EulerAngleParam<f64>,
    #[arael(compute = ea.z)]
    yaw: f64,
    hb: SelfBlock<Computed>,
}

#[test]
fn compute_expressions_see_current_rotations_and_child_derivatives() {
    let mut m = Computed { ea: EulerAngleParam::default(), yaw: 0.0, hb: SelfBlock::new() };
    let mut x = Vec::<f64>::new();
    m.serialize_params(&mut x);
    x[2] = 0.25;
    m.update_params(&x);
    assert!((m.yaw - 0.25).abs() < 1e-14);
    x[2] = -0.5;
    Derivatives::default().linearize(&mut m, &x);
    assert!((m.yaw + 0.5).abs() < 1e-14);

    let mut children = Children { inner: Rotation::default(), derivative: 0.0 };
    x.clear();
    children.serialize_params(&mut x);
    children.update_params(&x);
    assert_eq!(children.derivative, 1.0);
}

#[test]
fn mixed_working_angles_use_the_wide_matrix() {
    use arael::vect::vect3f;
    let mut ea = MixedEulerAngleParam::<f32>::new(vect3d::new(0.2, 1.57075, 0.3));
    let mut x = Vec::<f32>::new();
    ea.serialize_params(&mut x);
    ea.update_params(&x);
    let expected: vect3f = ea.rotation_matrix_wide.get_euler_angles().cast();
    let actual = ea.work();
    assert_eq!([actual.x, actual.y, actual.z], [expected.x, expected.y, expected.z]);
    assert_ne!(actual.y, ea.rotation_matrix.get_euler_angles().y);
}

#[derive(Default)]
struct Manual(usize);

impl Model for Manual {
    fn update_params<F: arael::utils::Float>(&mut self, _: &[F]) {
        self.0 += 1;
    }
}

#[test]
fn nested_collections_forward_values_and_preserve_manual_updates() {
    let mut group = refs::Arena::new();
    let mut deque = refs::Deque::new();
    let mut pose = TransformParam::<f64>::default();
    let mut x = Vec::<f64>::new();
    pose.serialize_params(&mut x);
    deque.push_back(Some(pose));
    let key = group.push(vec![deque]);
    x[3] = 4.0;
    group.update_params(&x);
    let item = group[key][0][0usize].as_ref().unwrap();
    assert_eq!(item.translation.x, 4.0);
    assert_eq!(item.translation_dd()[0].x, 1.0);
    let mut storage = Derivatives::default();
    storage.linearize(&mut group, &x);
    assert_eq!(storage.bytes(), 45 * size_of::<f64>());
    assert_eq!(group[key][0][0usize].as_ref().unwrap().__translation_dd(&storage)[0].x, 1.0);

    let mut manual = vec![Some(Manual::default()), None];
    storage.linearize(&mut manual, &x);
    assert_eq!(manual[0].as_ref().unwrap().0, 1);
}

#[test]
fn workers_share_rows_and_a_reused_context_follows_a_new_mask() {
    let mut m = Rotations { items: refs::Vec::new() };
    for _ in 0..24 { m.items.push(Rotation::default()); }
    let mut ctx = Context::new();
    ctx.set_threads(4);
    for parity in [0, 1, 0] {
        for (i, r) in m.items.iter_mut().enumerate() {
            r.simple.optimize = false;
            r.mixed.optimize = false;
            r.euler.optimize = i % 2 == parity;
            r.q.optimize = !r.euler.optimize;
        }
        let mut x = Vec::new();
        m.serialize(&mut x);
        for (i, v) in x.iter_mut().enumerate() { *v = 0.003 * (i + 1) as f64; }
        m.begin_with_context(&mut ctx);
        let mut g = vec![0.0; x.len()];
        let mut h = vec![0.0; x.len() * x.len()];
        m.calc_grad_hessian_dense_with_context(&x, &mut g, &mut h, &mut ctx);
        // One active rotation per item and a single zero row for every fixed field.
        assert_eq!(ctx.derivative_bytes(), 25 * 27 * size_of::<f64>());
        for (i, actual) in g.iter().enumerate() {
            let mut probe = x.clone();
            probe[i] += 1e-6;
            let hi = m.calc_cost(&probe);
            probe[i] -= 2e-6;
            let lo = m.calc_cost(&probe);
            let expected = (hi - lo) / 2e-6;
            assert!((expected - actual).abs() < 1e-8, "gradient {i} for mask {parity}");
        }
    }
}

#[test]
fn zero_translation_steps_share_a_row_until_a_nonzero_step() {
    let mut poses = vec![TransformParam::<f64>::default(); 32];
    let mut x = Vec::<f64>::new();
    poses.serialize_params(&mut x);
    let mut rows = Derivatives::default();
    rows.linearize(&mut poses, &x);
    assert_eq!(rows.bytes(), (32 * 36 + 9) * size_of::<f64>());
    assert!(std::ptr::eq(poses[0].__translation_dw(&rows), poses[1].__translation_dw(&rows)));
    let i = poses[0].d.index() as usize;
    for step in [0.25, 1e-20, 0.0] {
        x[i] = step;
        rows.linearize(&mut poses, &x);
        let first = poses[0].__translation_dw(&rows);
        let next = poses[1].__translation_dw(&rows);
        assert_eq!(std::ptr::eq(first, next), step == 0.0);
        assert_eq!(first[2].y, step * 0.5);
        assert_eq!(next[2].y, 0.0);
    }
}

#[test]
fn mixed_rows_use_each_parameters_own_precision() {
    let mut m = MixedEulerAngleParam::<f32>::new(vect3d::new(0.2, 0.1, 0.3));
    let mut q = QuaternionParam::<f64>::default();
    let mut x = Vec::<f64>::new();
    m.serialize_params(&mut x);
    q.serialize_params(&mut x);
    x[0] = 0.1;
    x[4] = -0.2;
    let mut rows = Derivatives::default();
    m.__linearize(&x, &mut rows);
    q.__linearize(&x, &mut rows);
    let mr = m.__rotation_matrix_deriv(&rows);
    let qr = q.__rotation_matrix_deriv(&rows);
    assert_eq!(mr[1][0].x, m.rotation_matrix_deriv()[1][0].x);
    assert_eq!(qr[1][0].x, q.rotation_matrix_deriv()[1][0].x);
    assert_eq!(size_of_val(mr), 27 * size_of::<f32>());
    assert_eq!(size_of_val(qr), 27 * size_of::<f64>());
}
