//! Value sweeps must leave derivative storage untouched. The next
//! linearization must refresh it, even at the same parameters.

use arael::angle::AngleParam;
use arael::model::{
    EulerAngleParam, ExtendedModel, JacobianModel, MixedEulerAngleParam, Model,
    QuaternionParam, SelfBlock, SimpleEulerAngleParam,
};
use arael::quatern::quaternd;
use arael::refs;
use arael::simple_lm::{LmProblem, LmProblemInternals, RootProblem};
use arael::threads::Context;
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

/// The first cost of a root type, taken before a test marks derivative
/// storage. Under `ARAEL_DEVICE_CHECK` that call also assembles the root
/// on the host and on the device, which fills the storage.
fn take_device_check<P: LmProblem<f64>>(m: &mut P, x: &[f64]) {
    m.calc_cost(x);
}

fn samples(r: &Rotation) -> [f64; 4] {
    [
        r.simple.rotation_matrix_deriv[2][1][0],
        r.euler.rotation_matrix_deriv[0][2][1],
        r.mixed.rotation_matrix_deriv[1][0][2],
        r.q.rotation_matrix_deriv[0][1][2],
    ]
}

#[test]
fn trial_cost_and_device_packing_skip_rotation_jacobians() {
    let mut m = Rotations { items: refs::Vec::new() };
    m.items.push(Rotation::default());
    let mut x = Vec::new();
    m.serialize(&mut x);
    take_device_check(&mut m, &x);
    let r = &mut m.items[0usize];
    r.simple.rotation_matrix_deriv[2][1][0] = f64::NAN;
    r.euler.rotation_matrix_deriv[0][2][1] = f64::NAN;
    r.mixed.rotation_matrix_deriv[1][0][2] = f64::NAN;
    r.q.rotation_matrix_deriv[0][1][2] = f64::NAN;
    for sign in [1.0, -1.0] {
        for (i, v) in x.iter_mut().enumerate() {
            *v = sign * 0.02 * (i + 1) as f64;
        }
        let cost = m.calc_cost(&x);
        assert!(cost.is_finite() && cost > 0.0);
        assert_eq!(cost, m.calc_cost_table(&x)["rot"]);
        #[cfg(feature = "gpu")]
        LmProblemInternals::device_root_mut(&mut m)
            .expect("the root has a device form")
            .device_update(&x);
        let r = &m.items[0usize];
        assert!(samples(r).into_iter().all(f64::is_nan));
        assert_eq!(r.yaw, r.q.rotation_matrix.get_euler_angles().z);
        assert!(r.yaw * sign > 0.0);
        assert_eq!(r.euler.work().x, r.euler.rotation_matrix.get_euler_angles().x);
        assert_eq!(r.mixed.work().y, r.mixed.rotation_matrix_wide.get_euler_angles().y);
    }
    let trial = m.calc_cost(&x);
    let mut g = vec![0.0; x.len()];
    let mut h = vec![0.0; x.len() * x.len()];
    let full = m.calc_grad_hessian_dense(&x, &mut g, &mut h);
    assert!((full - trial).abs() < 1e-14);
    assert!(g.iter().chain(&h).all(|v| v.is_finite()));
    let first = samples(&m.items[0usize]);
    assert!(first.into_iter().all(f64::is_finite));
    x.fill(0.0);
    assert_eq!(m.calc_cost(&x), 0.0);
    assert_eq!(first, samples(&m.items[0usize]));
    m.calc_jacobian(&x);
    assert_eq!(samples(&m.items[0usize]), [1.0, 1.0, 1.0, -1.0]);
}

#[arael::model]
#[arael(root)]
#[arael(constraint(hb, {
    let p = motion.pose * motion.point;
    let q = motion.sim * motion.point;
    let n = motion.dir.unit;
    [p.x, p.y, q.y, q.z, n.x, n.y, sin(motion.angle.angle)]
}))]
#[derive(Default)]
struct Motion {
    pose: TransformParam,
    sim: ScaledTransformParam,
    dir: UnitVecParam,
    angle: AngleParam,
    point: vect3d,
    hb: SelfBlock<Motion>,
}

#[test]
fn update_self_keeps_edited_poses_and_refreshes_their_values() {
    let mut m = Motion::default();
    let t = vect3d::new(10.0, -2.0, 3.0);
    let q = quaternd::from_euler_angles(vect3d::new(0.1, 0.2, 0.4));
    let x = vect3d::new(1.0, 2.0, 3.0);
    m.pose.translation = t;
    m.pose.rotation = q;
    m.pose.optimize_rotation = false;
    m.sim.translation = t;
    m.sim.rotation = q;
    m.sim.scale = 3.7;
    m.sim.optimize_translation = false;
    for _ in 0..2 {
        m.update_self();
        assert_eq!((m.pose.translation - t).norm(), 0.0);
        assert_eq!((m.sim.translation - t).norm(), 0.0);
        assert_eq!(m.sim.scale_factor, 3.7);
        assert!((m.pose.transform(x) - (t + q.rotate(x))).norm() < 1e-14);
        assert!((m.sim.transform(x) - (t + q.rotate(x) * 3.7)).norm() < 1e-14);
    }
    let dt = m.pose.translation_dd;
    let dr = m.sim.rotation_matrix_dw;
    let mut params = Vec::new();
    m.serialize(&mut params);
    m.update_params(&params);
    for k in 0..3 {
        assert_eq!((dt[k] - m.pose.translation_dd[k]).norm(), 0.0);
        for i in 0..3 {
            assert_eq!((dr[k][i] - m.sim.rotation_matrix_dw[k][i]).norm(), 0.0);
        }
    }
}

#[arael::model]
struct LogScale {
    sim: ScaledTransformParam,
    #[arael(compute = self.sim.log_s.work())]
    log_scale: f64,
    hb: SelfBlock<LogScale>,
}

#[test]
fn update_self_refreshes_the_log_scale() {
    for optimize_scale in [true, false] {
        let mut m = LogScale {
            sim: ScaledTransformParam::default(),
            log_scale: 0.0,
            hb: SelfBlock::new(),
        };
        m.sim.optimize_scale = optimize_scale;
        // Before the first serialization, then after one.
        for scale in [5.0f64, 2.0] {
            m.sim.scale = scale;
            m.update_self();
            assert_eq!((m.sim.scale, m.sim.scale_factor), (scale, scale));
            assert_eq!(m.log_scale, scale.ln());
            let mut x = Vec::<f64>::new();
            m.serialize_params(&mut x);
            m.update_params(&x);
            assert_eq!(m.log_scale, scale.ln());
        }
    }
}

#[test]
fn update_self_refreshes_a_direction_before_serialization_and_after_edits() {
    let mut dir = UnitVecParam::<f64>::default();
    for unit in [vect3d::new(0.0, 1.0, 0.0), vect3d::new(0.0, 0.0, 1.0)] {
        dir.unit = unit;
        dir.update_self();
        assert_eq!((dir.unit - unit).norm(), 0.0);
        assert!((dir.rot * vect3d::new(1.0, 0.0, 0.0) - unit).norm() < 1e-14);
        let [a, b] = dir.unit_d;
        for tangent in [a, b] {
            assert!((tangent.norm() - 1.0).abs() < 1e-14);
            assert!((tangent * unit).abs() < 1e-14);
        }
        assert!((a * b).abs() < 1e-14);
        dir.serialize_params(&mut Vec::<f64>::new());
        dir.update_params(&[0.0, 0.0]);
        assert!((dir.unit_d[0] - a).norm() < 1e-14);
        assert!((dir.unit_d[1] - b).norm() < 1e-14);
        dir.update_params(&[0.3, -0.5]);
    }
}

#[test]
fn update_self_after_readback_uses_the_edited_pose() {
    let mut m = Motion::default();
    m.pose.translation.x = 10.0;
    let mut x = Vec::new();
    m.serialize(&mut x);
    x[m.pose.d.index() as usize] = 3.0;
    x[m.sim.d.index() as usize] = 4.0;
    x[m.sim.log_s.index() as usize] = 2.0f64.ln();
    x[m.dir.d.index() as usize] = 0.2;
    m.update_params(&x);
    let unit = m.dir.unit;
    // The last trial differs from the step handed back to the model.
    m.update_params(&vec![0.1; x.len()]);
    for _ in 0..2 {
        m.deserialize(&x);
        assert_eq!(m.pose.translation.x, 13.0);
        assert_eq!(m.sim.translation.x, 4.0);
        assert_eq!(m.sim.scale_factor, 2.0);
        assert!((m.dir.unit - unit).norm() < 1e-14);
    }
    m.pose.translation.x = 20.0;
    m.sim.translation.x = 30.0;
    m.sim.scale = 5.0;
    m.update_self();
    assert_eq!(m.pose.translation.x, 20.0);
    assert_eq!(m.sim.translation.x, 30.0);
    assert_eq!(m.sim.scale_factor, 5.0);
    x.clear();
    m.serialize(&mut x);
    m.update_params(&x);
    assert_eq!(m.pose.translation.x, 20.0);
    assert_eq!(m.sim.translation.x, 30.0);
    assert!((m.sim.scale_factor - 5.0).abs() < 1e-14);
}

#[track_caller]
fn check_size(m: &mut impl Model, expected: u32) {
    let before = m.serialize_size();
    let mut params = vec![0.0f64];
    m.serialize_params(&mut params);
    assert_eq!(params.len() - 1, expected as usize);
    assert_eq!(before, expected);
    assert_eq!(m.serialize_size(), expected);
}

#[test]
fn serialize_size_tracks_pose_flags_before_serialization() {
    let mut pose = TransformParam::fixed(vect3d::default(), quaternd::identity());
    check_size(&mut pose, 0);
    for (rotation, translation, size) in [(true, false, 3), (true, true, 6), (false, true, 3), (false, false, 0)] {
        pose.optimize_rotation = rotation;
        pose.optimize_translation = translation;
        check_size(&mut pose, size);
    }
}

#[test]
fn serialize_size_tracks_scale_independently_of_pose_flags() {
    let mut sim = ScaledTransformParam::<f32>::default();
    for (rotation, translation, size) in [(false, false, 0), (true, false, 3), (false, true, 3), (true, true, 6)] {
        sim.optimize_rotation = rotation;
        sim.optimize_translation = translation;
        sim.optimize_scale = false;
        check_size(&mut sim, size);
        sim.optimize_scale = true;
        check_size(&mut sim, size + 1);
    }
}

#[test]
fn serialize_size_counts_a_reenabled_direction() {
    let mut dir = UnitVecParam::<f64>::default();
    dir.optimize = false;
    check_size(&mut dir, 0);
    dir.optimize = true;
    check_size(&mut dir, 2);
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
        let size = m.serialize_size();
        let mut x = Vec::new();
        m.serialize(&mut x);
        assert_eq!(size as usize, x.len());
        take_device_check(&mut m, &x);
        for v in &mut x { *v += 0.1; }
        m.pose.rotation_matrix_dw[0][0][0] = f64::NAN;
        m.pose.translation_dd[0].x = f64::NAN;
        m.sim.translation_dw[0].x = f64::NAN;
        m.sim.translation_dd[0].x = f64::NAN;
        m.dir.unit_d[0].x = f64::NAN;
        let trial = m.calc_cost(&x);
        assert!(trial.is_finite());
        assert_eq!(m.angle.sin, 0.7f64.sin());
        assert!((m.sim.scale_factor - 1.7 * if rotation { 0.1f64.exp() } else { 1.0 }).abs() < 1e-12);
        let cached = |m: &Motion| [
            m.pose.rotation_matrix_dw[0][0][0], m.pose.translation_dd[0].x,
            m.sim.translation_dw[0].x, m.sim.translation_dd[0].x, m.dir.unit_d[0].x,
        ].map(f64::is_finite);
        assert_eq!(cached(&m), [false; 5]);
        let mut g = vec![0.0; x.len()];
        let mut h = vec![0.0; x.len() * x.len()];
        let full = m.calc_grad_hessian_dense(&x, &mut g, &mut h);
        assert!((full - trial).abs() < 1e-12);
        assert!(g.iter().chain(&h).all(|v| v.is_finite()));
        assert_eq!(cached(&m), [rotation, translation, rotation, translation, translation]);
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
        self.q.rotation_matrix_deriv[2][1][0]
    }
}

#[test]
fn extended_cost_has_fresh_derivatives() {
    let mut m = Hook { q: QuaternionParam::default(), hb: SelfBlock::new() };
    let mut x = Vec::new();
    m.serialize(&mut x);
    m.q.rotation_matrix_deriv[2][1][0] = f64::NAN;
    assert_eq!(m.calc_cost(&x), 1.0);
}

#[arael::model]
struct Children {
    inner: Rotation,
    #[arael(compute = self.inner.q.rotation_matrix_deriv[2][1][0])]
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
    m.__update_params::<_, false>(&x);
    assert!((m.yaw + 0.5).abs() < 1e-14);

    let mut children = Children { inner: Rotation::default(), derivative: 0.0 };
    x.clear();
    children.serialize_params(&mut x);
    children.inner.q.rotation_matrix_deriv[2][1][0] = f64::NAN;
    children.__update_params::<_, false>(&x);
    assert_eq!(children.derivative, 1.0);
}

#[test]
fn mixed_working_angles_use_the_wide_matrix() {
    use arael::vect::vect3f;
    let mut ea = MixedEulerAngleParam::<f32>::new(vect3d::new(0.2, 1.57075, 0.3));
    let mut x = Vec::<f32>::new();
    ea.serialize_params(&mut x);
    ea.__update_params::<_, false>(&x);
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
    let mut pose = TransformParam::default();
    let mut x = Vec::<f64>::new();
    pose.serialize_params(&mut x);
    pose.translation_dd[0].x = f64::NAN;
    deque.push_back(Some(pose));
    let key = group.push(vec![deque]);
    x[3] = 4.0;
    group.__update_params::<_, false>(&x);
    let item = group[key][0][0usize].as_ref().unwrap();
    assert_eq!(item.translation.x, 4.0);
    assert!(item.translation_dd[0].x.is_nan());
    group.update_params(&x);
    assert_eq!(group[key][0][0usize].as_ref().unwrap().translation_dd[0].x, 1.0);

    let mut manual = vec![Some(Manual::default()), None];
    manual.__update_params::<_, false>(&x);
    assert_eq!(manual[0].as_ref().unwrap().0, 1);
}

#[test]
fn a_cost_on_a_fresh_context_leaves_the_structure_to_the_next_assembly() {
    let mut m = Rotations { items: refs::Vec::new() };
    m.items.push(Rotation::default());
    let mut x = Vec::new();
    m.serialize(&mut x);
    for (i, v) in x.iter_mut().enumerate() {
        *v = 0.02 * (i + 1) as f64;
    }
    let mut ctx = Context::new();
    let trial = m.calc_cost_with_context(&x, &mut ctx);
    assert_eq!(trial, m.calc_cost(&x));
    assert!(!ctx.has_blocks(), "a cost alone builds no block structure");
    let n = x.len();
    let (mut g, mut h) = (vec![0.0; n], vec![0.0; n * n]);
    let full = m.calc_grad_hessian_dense_with_context(&x, &mut g, &mut h, &mut ctx);
    let (mut g0, mut h0) = (vec![0.0; n], vec![0.0; n * n]);
    assert_eq!(full, m.calc_grad_hessian_dense(&x, &mut g0, &mut h0));
    assert_eq!((g, h), (g0, h0));
    assert!(ctx.has_blocks());
    assert_eq!(m.calc_cost_with_context(&x, &mut ctx), trial);
}
