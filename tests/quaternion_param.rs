// QuaternionParam behavior through the macro and solver. It is a gimbal-lock-free
// rotation whose reference is kept as a unit quaternion. It reuses
// EulerAngleParam's universal constraint codegen (ref_rotation * rotation(delta))
// -- only the re-centering differs (quaternion product + renormalize).

use arael::simple_lm::RootProblem;
use arael::model::{Model, SelfBlock, QuaternionParam};
use arael::simple_lm::{self, LmConfig};
use arael::vect::vect3d;
use arael::matrix::matrix3d;
use arael::quatern::quaternd;

// Captured reference quaternions (w, x, y, z) and steps from Sagrada
// local 17, pose 3678 and global 4819, followed by a larger control step.
const STEPS: [([f32; 4], [f32; 3]); 4] = [
    ([0.9218894, 0.30476063, 0.23590587, -0.039868116], [4.342259e-7, -4.303163e-6, -1.2220091e-5]),
    ([0.647224, -0.67679936, 0.15379484, 0.31526312], [1.0221848e-6, -1.0346681e-6, -1.8207289e-6]),
    ([0.99111664, 0.0013266017, 0.10121872, 0.08626055], [5.5065215e-9, 1.8922305e-10, -1.419901e-9]),
    ([0.5, 0.5, -0.5, 0.5], [0.3, -0.4, 0.5]),
];

fn quat([w, x, y, z]: [f32; 4]) -> arael::quatern::quaternf {
    arael::quatern::quaternf::new(w, arael::vect::vect3::new(x, y, z))
}

fn components(q: arael::quatern::quaternf) -> [f32; 4] {
    [q.t, q.v.x, q.v.y, q.v.z]
}

// Normalizing the product absorbs the normalization of (1, step/2).
fn wide_update(q: [f32; 4], step: [f32; 3]) -> [f32; 4] {
    let [w, x, y, z] = q.map(f64::from);
    let [a, b, c] = step.map(|d| 0.5 * f64::from(d));
    let p = [
        w - x * a - y * b - z * c,
        x + w * a + y * c - z * b,
        y + w * b + z * a - x * c,
        z + w * c + x * b - y * a,
    ];
    let norm = p.iter().map(|v| v * v).sum::<f64>().sqrt();
    p.map(|x| (x / norm) as f32)
}

#[test]
fn f32_quaternion_steps_round_once_and_survive_readback() {
    for (q, mut step) in STEPS {
        let mut att = QuaternionParam::new(quat(q));
        att.serialize_params(&mut Vec::<f32>::new());
        let reference = att.__reference_quaternion().map(|v| v as f32);
        let expected = wide_update(reference, step);
        let mut direct = att;
        direct.deserialize_params(&step);
        assert_eq!(components(direct.value), expected, "nonzero step from {reference:?}");

        att.update_params(&step);
        att.advance_params(&mut step);
        assert_eq!(step, [0.0; 3]);
        assert_eq!(att.__reference_quaternion(), expected.map(f64::from));
        att.deserialize_params(&step);
        assert_eq!(components(att.value), expected, "readback of a zero step");

        // A new solve and a device restore must preserve the accepted reference.
        att.serialize_params(&mut Vec::<f32>::new());
        assert_eq!(att.__reference_quaternion(), expected.map(f64::from));
        let json = serde_json::to_string(&att).unwrap();
        let mut loaded: QuaternionParam<f32> = serde_json::from_str(&json).unwrap();
        loaded.update_self();
        assert_eq!(loaded.__reference_quaternion(), expected.map(f64::from));
        let mut restored = QuaternionParam::<f32>::default();
        restored.serialize_params(&mut Vec::<f32>::new());
        restored.set_references(&mut |_| Some(arael::model::Reference::Quaternion(expected.map(f64::from))));
        restored.advance();
        assert_eq!(restored.__reference_quaternion(), expected.map(f64::from));
    }
}

#[test]
fn f32_quaternion_linearization_matches_the_rotation_at_a_nonzero_step() {
    let input = quat([3.0, -4.0, 5.0, 2.0]);
    let mut att = QuaternionParam::new(input);
    let reference = input.cast::<f64>().unit();
    assert_eq!(components(att.value), components(reference.cast()));
    att.serialize_params(&mut Vec::<f32>::new());
    let step = [0.3f32, -0.4, 0.5];
    att.update_params(&step);
    att.__precompute();
    let rotation = |[x, y, z]: [f64; 3]| {
        (reference * quaternd::new(1.0, vect3d::new(x, y, z) * 0.5)).unit().rotation_matrix()
    };
    let at = step.map(f64::from);
    let exact = rotation(at);
    let h = 1e-5;
    for k in 0..3 {
        let (mut plus, mut minus) = (at, at);
        plus[k] += h;
        minus[k] -= h;
        let diff = (rotation(plus) - rotation(minus)) * (0.5 / h);
        for i in 0..3 {
            for j in 0..3 {
                assert!((f64::from(att.rotation_matrix[i][j]) - exact[i][j]).abs() < 5e-7);
                assert!((f64::from(att.rotation_matrix_deriv[k][i][j]) - diff[i][j]).abs() < 5e-7);
            }
        }
    }
}

#[cfg(any(feature = "gpu-cpu", feature = "gpu-cuda", feature = "gpu-hip", gpu_metal))]
#[test]
fn f32_quaternion_device_update_matches_the_wide_product() {
    use arael::__gpu::{Arg, Device, Launch, ReferenceKind, Values, Wide, ASSEMBLY, WIDE, bytemuck};

    fn check<D: Device>(dev: D) {
        let source = format!("{WIDE}\n{ASSEMBLY}\n{}", ReferenceKind::Quaternion.kernels(false).unwrap().source);
        for wide in [Wide::F64, Wide::Df32] {
            if wide == Wide::F64 && !dev.arch().has_f64 { continue; }
            let defines = format!("{}#define SCALAR float\n", Values::f32(wide).defines());
            let k = dev.compile(&source, &defines, "k_quat_advance").unwrap();
            let upload = |bytes: &[u8]| {
                let mut b = dev.alloc(bytes.len()).unwrap();
                dev.write(&mut b, 0, bytes).unwrap();
                b
            };
            let mut cases = STEPS.to_vec();
            // The input of a fixed rotation has no update.
            cases.push((STEPS[0].0, [0.0; 3]));
            let q: Vec<_> = cases.iter().map(|&(q, _)| q).collect();
            let steps: Vec<_> = cases.iter().map(|&(_, d)| d).collect();
            let at: Vec<_> = (0..cases.len() as u32).map(|i| 3 * i).collect();
            let refs = upload(bytemuck::cast_slice(&q));
            let deltas = upload(bytemuck::cast_slice(&steps));
            let offsets = upload(bytemuck::cast_slice(&at));
            let n = cases.len() as u32;
            let args = [Arg::Block(&refs, 0), Arg::Block(&deltas, 0), Arg::Block(&offsets, 0), Arg::U32(n)];
            dev.launch(&k, Launch::linear(n, 256), &args).unwrap();
            let mut result = vec![[0.0f32; 4]; cases.len()];
            dev.read(&refs, 0, bytemuck::cast_slice_mut(&mut result)).unwrap();
            for ((q, d), actual) in cases.into_iter().zip(result) {
                let expected = if d == [0.0; 3] { q } else { wide_update(q, d) };
                assert_eq!(actual, expected, "{wide:?} from {q:?} with {d:?}");
            }
        }
    }
    #[cfg(feature = "gpu-cpu")]
    check(arael::__gpu::cpu::CpuDevice::new(0).unwrap());
    #[cfg(feature = "gpu-cuda")]
    check(arael::__gpu::cuda::CudaDevice::new(0).unwrap());
    #[cfg(feature = "gpu-hip")]
    check(arael::__gpu::hip::HipDevice::new(0).unwrap());
    #[cfg(gpu_metal)]
    check(arael::__gpu::metal::MetalDevice::new(0).unwrap());
}

// A rotation pulled to a 149-degree pitch target (as a rotation matrix -- such a
// pitch has no principal euler triple). The delta must travel through
// pitch = 90; without per-step re-centering (advance) the delta parametrization
// degenerates at the gimbal and the solve stalls.
#[arael::model]
#[arael(root)]
#[arael(constraint(hb, {
    let d = rig.att.rotation_matrix() - rig.target;
    [d[0][0] * rig.isigma, d[0][1] * rig.isigma, d[0][2] * rig.isigma,
     d[1][0] * rig.isigma, d[1][1] * rig.isigma, d[1][2] * rig.isigma,
     d[2][0] * rig.isigma, d[2][1] * rig.isigma, d[2][2] * rig.isigma]
}))]
struct Rig {
    att: QuaternionParam<f64>,
    target: matrix3d,
    isigma: f64,
    hb: SelfBlock<Rig>,
}

#[test]
fn quaternion_param_advances_through_gimbal() {
    let target = matrix3d::rotation_from_euler_angles(vect3d::new(0.0, 1.2, 0.0))
        * matrix3d::rotation_from_euler_angles(vect3d::new(0.0, 1.4, 0.0));
    // Combined pitch 2.6 rad (149 deg), well past the gimbal at pi/2.
    let mut rig = Rig {
        att: QuaternionParam::new(quaternd::identity()),
        target,
        isigma: 1.0,
        hb: SelfBlock::new(),
    };
    let mut params = Vec::new();
    rig.serialize(&mut params);
    let result = simple_lm::lm_solve(&params, &mut simple_lm::SparseFaer::new(), &mut rig,
        &LmConfig { max_iters: 200, ..Default::default() }).unwrap();
    rig.deserialize(&result.x);

    assert!(result.end_cost < 1e-12,
        "QuaternionParam must converge through the gimbal, cost={}", result.end_cost);

    // The reference quaternion recomposes to the target rotation.
    let m = rig.att.value.rotation_matrix();
    let err: f64 = (0..3).map(|i| (0..3).map(|j| (m[i][j] - target[i][j]).abs()).sum::<f64>()).sum();
    assert!(err < 1e-6, "recomposition error {}", err);

    // The reference stays a unit quaternion (re-centering renormalizes it).
    assert!((rig.att.value.norm() - 1.0).abs() < 1e-9,
        "reference drifted off the unit sphere: |q| = {}", rig.att.value.norm());
}

// `value` holds the initial guess during the solve; the solver works on an
// internal reference and syncs `value` only when deserialize reads back the
// result.
#[test]
fn value_syncs_only_on_deserialize() {
    let target = matrix3d::rotation_from_euler_angles(vect3d::new(0.3, -0.4, 0.9));
    let q0 = quaternd::from_euler_angles(vect3d::new(0.05, -0.02, 0.1));
    let mut rig = Rig {
        att: QuaternionParam::new(q0),
        target,
        isigma: 1.0,
        hb: SelfBlock::new(),
    };
    let mut params = Vec::new();
    rig.serialize(&mut params);
    let result = simple_lm::lm_solve(&params, &mut simple_lm::SparseFaer::new(), &mut rig,
        &LmConfig { max_iters: 200, ..Default::default() }).unwrap();
    assert!(result.end_cost < 1e-12, "solve must converge, cost={}", result.end_cost);

    // Before deserialize, value still holds the initial guess untouched.
    let v = rig.att.value;
    assert!(v.t == q0.t && v.v.x == q0.v.x && v.v.y == q0.v.y && v.v.z == q0.v.z,
        "value must stay at the initial guess until deserialize");

    // After deserialize, value carries the optimized orientation.
    rig.deserialize(&result.x);
    let m = rig.att.value.rotation_matrix();
    let err: f64 = (0..3).map(|i| (0..3).map(|j| (m[i][j] - target[i][j]).abs()).sum::<f64>()).sum();
    assert!(err < 1e-6, "deserialized value must recompose the result, err={}", err);
}

// Deserialize folds the handed-back delta with the same retraction advance
// uses (the rotation-vector map, not euler angles), and is idempotent.
#[test]
fn deserialize_folds_delta_via_exp_map() {
    let q0 = quaternd::from_euler_angles(vect3d::new(0.2, 0.5, -0.7));
    let mut att = QuaternionParam::new(q0);
    let mut data = Vec::<f64>::new();
    att.serialize_params(&mut data);
    assert_eq!(data.len(), 3);

    // A large delta, where the rotation-vector and euler retractions differ.
    let w = vect3d::new(0.3, -0.4, 0.5);
    data[0] = w.x; data[1] = w.y; data[2] = w.z;
    att.deserialize_params(&data);

    let expected = (q0 * quaternd::from_rotation_vector_small(w)).unit();
    let v = att.value;
    assert!((v.t - expected.t).abs() < 1e-12
        && (v.v.x - expected.v.x).abs() < 1e-12
        && (v.v.y - expected.v.y).abs() < 1e-12
        && (v.v.z - expected.v.z).abs() < 1e-12,
        "deserialize must fold via the rotation-vector retraction");

    // A second deserialize with the same data must not fold the delta twice.
    att.deserialize_params(&data);
    let v2 = att.value;
    assert!(v2.t == v.t && v2.v.x == v.v.x && v2.v.y == v.v.y && v2.v.z == v.v.z,
        "deserialize must be idempotent");
}

// update_self resets the working state from `value` (the documented Model
// contract), including on a model that was never serialized.
#[test]
fn update_self_derives_working_state_from_value() {
    let q = quaternd::from_euler_angles(vect3d::new(0.4, -0.3, 1.1));
    let mut att = QuaternionParam::new(q);
    att.update_self();
    let t = q.rotation_matrix();
    let err: f64 = (0..3).map(|i| (0..3).map(|j| (att.rotation_matrix[i][j] - t[i][j]).abs()).sum::<f64>()).sum();
    assert!(err < 1e-12, "update_self must derive the rotation from value, err={}", err);
}

// An optimizable rotation pulled to match a FIXED, non-identity rotation.
// The fixed att must evaluate at its value during the solve, not at the
// identity its default reference starts from.
#[arael::model]
#[arael(root)]
#[arael(constraint(hb, {
    let d = pairrig.free_att.rotation_matrix() - pairrig.fixed_att.rotation_matrix();
    [d[0][0], d[0][1], d[0][2],
     d[1][0], d[1][1], d[1][2],
     d[2][0], d[2][1], d[2][2]]
}))]
struct PairRig {
    free_att: QuaternionParam<f64>,
    fixed_att: QuaternionParam<f64>,
    hb: SelfBlock<PairRig>,
}

#[test]
fn fixed_quaternion_param_drives_constraints() {
    let q = quaternd::from_euler_angles(vect3d::new(0.4, -0.3, 1.1));
    let mut rig = PairRig {
        free_att: QuaternionParam::new(quaternd::identity()),
        fixed_att: QuaternionParam::fixed(q),
        hb: SelfBlock::new(),
    };
    let mut params = Vec::new();
    rig.serialize(&mut params);
    let result = simple_lm::lm_solve(&params, &mut simple_lm::SparseFaer::new(), &mut rig,
        &LmConfig { max_iters: 100, ..Default::default() }).unwrap();
    rig.deserialize(&result.x);

    let m = rig.free_att.value.rotation_matrix();
    let t = q.rotation_matrix();
    let err: f64 = (0..3).map(|i| (0..3).map(|j| (m[i][j] - t[i][j]).abs()).sum::<f64>()).sum();
    assert!(err < 1e-6,
        "free rotation must land on the fixed one's actual orientation, err={}", err);
}

// A fixed QuaternionParam contributes no parameters and must not be touched
// by the solver.
#[arael::model]
#[arael(root)]
#[arael(constraint(hb, {
    let d = fixedrig.att.rotation_matrix() - fixedrig.target;
    [d[0][0], d[1][1], d[2][2]]
}))]
struct FixedRig {
    att: QuaternionParam<f64>,
    target: matrix3d,
    hb: SelfBlock<FixedRig>,
}

#[test]
fn fixed_quaternion_param_has_no_params() {
    let q = quaternd::from_euler_angles(vect3d::new(0.1, -0.2, 0.3));
    let mut rig = FixedRig {
        att: QuaternionParam::fixed(q),
        target: q.rotation_matrix(),
        hb: SelfBlock::new(),
    };
    let mut params = Vec::new();
    rig.serialize(&mut params);
    assert_eq!(params.len(), 0, "a fixed QuaternionParam must serialize no params");
    assert_eq!(rig.att.index(), u32::MAX);
}

// A `symbolic =` field may read a QuaternionParam's orientation as euler
// angles; the macro reaches them through `work_euler_angles()`.
#[arael::model]
#[arael(root)]
#[arael(constraint(hb, {
    let d = yawrig.att.rotation_matrix() - yawrig.target;
    [d[0][0], d[1][1], d[2][2]]
}))]
struct YawRig {
    att: QuaternionParam<f64>,
    target: matrix3d,
    #[arael(symbolic = att.z)]
    yaw: f64,
    hb: SelfBlock<YawRig>,
}

#[test]
fn symbolic_field_reads_quaternion_param_euler_angles() {
    let q = quaternd::from_euler_angles(vect3d::new(0.1, -0.2, 0.3));
    let mut rig = YawRig {
        att: QuaternionParam::new(q),
        target: q.rotation_matrix(),
        yaw: 0.0,
        hb: SelfBlock::new(),
    };
    rig.update_self();
    assert!((rig.yaw - 0.3).abs() < 1e-12, "yaw {}", rig.yaw);
}
