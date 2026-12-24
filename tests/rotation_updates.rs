// Accepted steps of the rotation references other than QuaternionParam's
// (tests/quaternion_param.rs): TransformParam, ScaledTransformParam and
// UnitVecParam move an f32 reference quaternion by the product normalized
// in f64 and rounded once, and no reference moves at a zero step.

use arael::model::{EulerAngleParam, MixedEulerAngleParam, Model, Reference};
use arael::quatern::{quaternd, quaternf};
use arael::transform::{ScaledTransformParam, ScaledTransformParamF, TransformParam, TransformParamF};
use arael::unitvec::{UnitVecParam, UnitVecParamF};
use arael::vect::{vect3, vect3d, vect3f};

// The reference quaternions (w, x, y, z) and rotation steps of
// tests/quaternion_param.rs: three captured from Sagrada, one larger.
const STEPS: [([f32; 4], [f32; 3]); 4] = [
    ([0.9218894, 0.30476063, 0.23590587, -0.039868116], [4.342259e-7, -4.303163e-6, -1.2220091e-5]),
    ([0.647224, -0.67679936, 0.15379484, 0.31526312], [1.0221848e-6, -1.0346681e-6, -1.8207289e-6]),
    ([0.99111664, 0.0013266017, 0.10121872, 0.08626055], [5.5065215e-9, 1.8922305e-10, -1.419901e-9]),
    ([0.5, 0.5, -0.5, 0.5], [0.3, -0.4, 0.5]),
];

const TRANSLATION: [f32; 3] = [12.5, -340.25, 7.125];
const TRANSLATION_STEP: [f32; 3] = [3.0e-4, -2.0e-5, 1.5e-3];

fn quat([w, x, y, z]: [f32; 4]) -> quaternf {
    quaternf::new(w, vect3::new(x, y, z))
}

fn components(q: quaternf) -> [f32; 4] {
    [q.t, q.v.x, q.v.y, q.v.z]
}

fn parts(v: vect3f) -> [f32; 3] {
    [v.x, v.y, v.z]
}

fn v3([x, y, z]: [f32; 3]) -> vect3f {
    vect3::new(x, y, z)
}

/// `unit(q unit(1, step / 2))` in f64, rounded once: normalizing the
/// product absorbs the normalization of `(1, step / 2)`.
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

/// Unit quaternions rounded to f32, spread over the rotations.
fn rotations(n: usize) -> Vec<[f32; 4]> {
    let mut state = 0x2545f4914f6cdd1du64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    };
    (0..n)
        .map(|_| {
            let q = quaternd::new(next(), vect3d::new(next(), next(), next())).unit();
            [q.t as f32, q.v.x as f32, q.v.y as f32, q.v.z as f32]
        })
        .collect()
}

/// The rotation part of a transform's reference, as stored.
fn rotation_of(reference: [f64; 7]) -> [f32; 4] {
    [reference[0] as f32, reference[1] as f32, reference[2] as f32, reference[3] as f32]
}

fn translation_of(reference: [f64; 7]) -> [f32; 3] {
    [reference[4] as f32, reference[5] as f32, reference[6] as f32]
}

// One body for the rigid and the scaled transform: `$new` builds the
// parameter from a translation and a rotation, `$tail` is the step's values
// after w and d (the scaled transform's log scale).
macro_rules! transform_tests {
    ($module:ident, $param:ident, $new:expr, $tail:expr) => {
        mod $module {
            use super::*;

            fn step_of(w: [f32; 3], d: [f32; 3]) -> Vec<f32> {
                let mut step = Vec::from(w);
                step.extend(d);
                step.extend($tail);
                step
            }

            #[test]
            fn f32_steps_round_once_and_survive_readback() {
                for (q, w) in STEPS {
                    let mut pose: $param<f32> = $new(v3(TRANSLATION), quat(q));
                    let mut x = Vec::<f32>::new();
                    pose.serialize_params(&mut x);
                    let reference = rotation_of(pose.__reference());
                    let expected = wide_update(reference, w);
                    let mut step = step_of(w, TRANSLATION_STEP);

                    // The step handed back at the end of a solve.
                    let mut direct = pose.clone();
                    direct.deserialize_params(&step);
                    assert_eq!(components(direct.rotation), expected, "a nonzero step from {reference:?}");

                    // The accepted step keeps the translation the trial read.
                    pose.update_params(&step);
                    let trial = parts(pose.translation);
                    pose.advance_params(&mut step);
                    assert_eq!(step[..6], [0.0; 6]);
                    assert_eq!(rotation_of(pose.__reference()), expected, "the accepted step from {reference:?}");
                    assert_eq!(translation_of(pose.__reference()), trial);
                    pose.deserialize_params(&step);
                    assert_eq!(components(pose.rotation), expected, "the readback of a zero step");
                    assert_eq!(parts(pose.translation), trial);
                    pose.update_self();
                    assert_eq!(components(pose.rotation), expected);
                    assert_eq!(parts(pose.translation), trial);

                    // A new solve, a saved model and a device's reference
                    // start from the accepted rotation.
                    pose.serialize_params(&mut Vec::<f32>::new());
                    assert_eq!(rotation_of(pose.__reference()), expected, "a new solve");
                    let json = serde_json::to_string(&pose).unwrap();
                    let mut loaded: $param<f32> = serde_json::from_str(&json).unwrap();
                    loaded.serialize_params(&mut Vec::<f32>::new());
                    assert_eq!(rotation_of(loaded.__reference()), expected, "a saved model");
                    let mut restored: $param<f32> = $new(v3([0.0; 3]), quaternf::identity());
                    restored.serialize_params(&mut Vec::<f32>::new());
                    let handed = pose.__reference();
                    restored.set_references(&mut |_| Some(Reference::Transform(handed)));
                    assert_eq!(restored.__reference(), handed, "a device's reference");
                    let mut zero = step_of([0.0; 3], [0.0; 3]);
                    restored.update_params(&zero);
                    restored.advance_params(&mut zero);
                    assert_eq!(restored.__reference(), handed, "a zero step after a device's reference");
                }
            }

            /// A translation step with no rotation step, as every step of a
            /// transform with its rotation held.
            #[test]
            fn a_zero_rotation_step_keeps_the_rotation() {
                for held in [false, true] {
                    for q in rotations(2000) {
                        let mut pose: $param<f32> = $new(v3(TRANSLATION), quat(q));
                        pose.optimize_rotation = !held;
                        let mut x = Vec::<f32>::new();
                        pose.serialize_params(&mut x);
                        let before = pose.__reference();
                        let mut step = if held {
                            let mut step = Vec::from(TRANSLATION_STEP);
                            step.extend($tail);
                            step
                        } else {
                            step_of([0.0; 3], TRANSLATION_STEP)
                        };
                        pose.update_params(&step);
                        let trial = parts(pose.translation);
                        pose.advance_params(&mut step);
                        let after = pose.__reference();
                        assert_eq!(after[..4], before[..4], "held {held}: the rotation of {q:?} moved");
                        assert_eq!(translation_of(after), trial);
                        assert_ne!(after[4..], before[4..], "the translation step is taken");
                    }
                }
            }

            /// The same in f64: a held rotation does not move at all.
            #[test]
            fn an_f64_zero_rotation_step_keeps_the_rotation() {
                for q in rotations(2000) {
                    let q = quat(q).cast::<f64>().unit();
                    let mut pose: $param<f64> = $new(v3(TRANSLATION).cast(), q);
                    pose.optimize_rotation = false;
                    let mut x = Vec::<f64>::new();
                    pose.serialize_params(&mut x);
                    let before = pose.__reference();
                    let mut step: Vec<f64> = TRANSLATION_STEP.iter().map(|&v| f64::from(v)).collect();
                    step.extend($tail.iter().map(|&v: &f32| f64::from(v)));
                    pose.update_params(&step);
                    pose.advance_params(&mut step);
                    assert_eq!(pose.__reference()[..4], before[..4], "the rotation {q:?} moved");
                }
            }

            /// A unit quaternion rounded to f32 is taken as it is; one that
            /// is not unit is normalized in f64.
            #[test]
            fn an_f32_input_rotation_is_normalized_in_f64() {
                for q in rotations(2000) {
                    let pose: $param<f32> = $new(v3(TRANSLATION), quat(q));
                    assert_eq!(rotation_of(pose.__reference()), q, "a rounded unit quaternion");
                }
                let input = quat([3.0, -4.0, 5.0, 2.0]);
                let pose: $param<f32> = $new(v3(TRANSLATION), input);
                let expected = input.cast::<f64>().unit().cast::<f32>();
                assert_eq!(rotation_of(pose.__reference()), components(expected));
            }
        }
    };
}

transform_tests!(rigid, TransformParam, |t, q| TransformParam::new(t, q), [0.0f32; 0]);
transform_tests!(scaled, ScaledTransformParam, |t, q| ScaledTransformParam::new(t, q, 1.5), [1.5f32.ln()]);

#[test]
fn the_f32_aliases_name_the_tested_types() {
    let _: TransformParamF = TransformParam::<f32>::new(v3([0.0; 3]), quaternf::identity());
    let _: ScaledTransformParamF = ScaledTransformParam::<f32>::new(v3([0.0; 3]), quaternf::identity(), 1.0);
}

fn direction_reference(p: &UnitVecParamF) -> [f32; 4] {
    p.__reference_quaternion().map(|v| v as f32)
}

#[test]
fn f32_unit_vector_steps_round_once() {
    for (q, [_, dx, dy]) in STEPS {
        let direction = quat(q).rotate(vect3::new(1.0, 0.0, 0.0));
        let mut p: UnitVecParamF = UnitVecParam::new(direction);
        let mut x = Vec::<f32>::new();
        p.serialize_params(&mut x);
        let reference = direction_reference(&p);
        let expected = wide_update(reference, [0.0, dx, dy]);
        let mut step = [dx, dy];
        p.update_params(&step);
        p.advance_params(&mut step);
        assert_eq!(step, [0.0; 2]);
        assert_eq!(direction_reference(&p), expected, "the accepted step from {reference:?}");

        // A device's reference is taken as it is, and a zero step keeps it.
        let mut restored: UnitVecParamF = UnitVecParam::new(vect3::new(0.0, 0.0, 1.0));
        restored.serialize_params(&mut Vec::<f32>::new());
        restored.set_references(&mut |_| Some(Reference::Quaternion(expected.map(f64::from))));
        assert_eq!(direction_reference(&restored), expected, "a device's reference");
        restored.update_params(&step);
        restored.advance_params(&mut step);
        assert_eq!(direction_reference(&restored), expected, "a zero step after a device's reference");
    }
}

#[test]
fn a_zero_unit_vector_step_keeps_the_reference() {
    for q in rotations(2000) {
        let mut p: UnitVecParamF = UnitVecParam::new(quat(q).rotate(vect3::new(1.0, 0.0, 0.0)));
        let mut x = Vec::<f32>::new();
        p.serialize_params(&mut x);
        let before = p.__reference_quaternion();
        let mut step = [0.0f32; 2];
        p.update_params(&step);
        let unit = parts(p.unit);
        p.advance_params(&mut step);
        assert_eq!(p.__reference_quaternion(), before, "the reference of {q:?} moved");
        p.update_params(&step);
        assert_eq!(parts(p.unit), unit);
    }
}

/// A solve that follows another starts from the direction that one ended
/// at: the reference is kept while it holds `unit`, and built again from a
/// `unit` set by hand.
#[test]
fn a_unit_vector_restart_keeps_the_solved_direction() {
    for (i, q) in rotations(2000).into_iter().enumerate() {
        let mut p: UnitVecParamF = UnitVecParam::new(quat(q).rotate(vect3::new(1.0, 0.0, 0.0)));
        let mut x = Vec::<f32>::new();
        p.serialize_params(&mut x);
        let mut step = [3.0e-3f32, -1.0e-3];
        p.update_params(&step);
        p.advance_params(&mut step);
        p.deserialize_params(&step);
        let (solved, reference) = (parts(p.unit), p.__reference_quaternion());

        p.update_self();
        assert_eq!(p.__reference_quaternion(), reference, "update_self must keep the solved frame");
        assert_eq!(parts(p.unit), solved);
        p.serialize_params(&mut Vec::<f32>::new());
        assert_eq!(p.__reference_quaternion(), reference, "the reference of {q:?} after a restart");
        p.update_params(&step);
        assert_eq!(parts(p.unit), solved, "the direction of {q:?} after a restart");

        // The reference a device hands back is one a restart keeps.
        let mut restored: UnitVecParamF = UnitVecParam::new(vect3::new(0.0, 0.0, 1.0));
        restored.serialize_params(&mut Vec::<f32>::new());
        restored.set_references(&mut |_| Some(Reference::Quaternion(reference)));
        restored.deserialize_params(&step);
        restored.serialize_params(&mut Vec::<f32>::new());
        assert_eq!(restored.__reference_quaternion(), reference, "a device's reference after a restart");

        // A direction set by hand takes a new reference.
        let turned = quat(rotations(2000)[(i + 1) % 2000]).rotate(vect3::new(1.0, 0.0, 0.0));
        p.unit = turned;
        p.serialize_params(&mut Vec::<f32>::new());
        p.update_params(&step);
        assert!((p.unit - turned.unit()).norm() < 1e-6, "the direction set by hand");
    }
}

/// The reference turns the x-axis onto the direction. Towards -x that
/// rotation is found from a short vector, so it is built in f64.
#[test]
fn an_f32_unit_vector_starts_at_its_direction() {
    let mut directions: Vec<vect3d> = rotations(2000).into_iter()
        .map(|q| quat(q).cast::<f64>().unit().rotate(vect3d::new(1.0, 0.0, 0.0)))
        .collect();
    for k in 1..=200 {
        let (off, turn) = (2.0e-4 * k as f64, 0.37 * k as f64);
        directions.push(vect3d::new(-off.cos(), off.sin() * turn.cos(), off.sin() * turn.sin()));
    }
    for dir in directions {
        let given: vect3f = dir.cast();
        let mut p: UnitVecParamF = UnitVecParam::new(given);
        p.serialize_params(&mut Vec::<f32>::new());
        p.update_params(&[0.0f32; 2]);
        let moved = (p.unit.cast::<f64>() - given.cast::<f64>().unit()).norm();
        assert!(moved < 5e-7, "the direction {dir:?} starts {moved} away");
    }
}

fn rows<T: arael::utils::Float>(m: arael::matrix::matrix3<T>) -> [f64; 9] {
    let f = |v: T| v.to_f64().unwrap();
    [f(m[0].x), f(m[0].y), f(m[0].z), f(m[1].x), f(m[1].y), f(m[1].z), f(m[2].x), f(m[2].y), f(m[2].z)]
}

/// The Euler angles of the test rotations.
fn angles(n: usize) -> Vec<vect3d> {
    rotations(n).into_iter().map(|q| quat(q).cast::<f64>().unit().rotation_matrix().get_euler_angles()).collect()
}

#[test]
fn a_zero_step_keeps_an_euler_reference() {
    for ea in angles(2000) {
        let mut step = [0.0f32; 3];
        let mut narrow = EulerAngleParam::<f32>::new(ea.cast());
        narrow.serialize_params(&mut Vec::<f32>::new());
        let before = rows(narrow.ref_rotation);
        narrow.update_params(&step);
        narrow.advance_params(&mut step);
        assert_eq!(rows(narrow.ref_rotation), before, "f32, {ea:?}");
        narrow.advance();
        assert_eq!(rows(narrow.ref_rotation), before, "f32, {ea:?}, advance");

        let mut wide = EulerAngleParam::<f64>::new(ea);
        wide.serialize_params(&mut Vec::<f64>::new());
        let before = rows(wide.ref_rotation);
        let mut step64 = [0.0f64; 3];
        wide.update_params(&step64);
        wide.advance_params(&mut step64);
        assert_eq!(rows(wide.ref_rotation), before, "f64, {ea:?}");

        let mut mixed = MixedEulerAngleParam::<f32>::new(ea);
        mixed.serialize_params(&mut Vec::<f32>::new());
        let before = rows(mixed.ref_rotation);
        mixed.update_params(&step);
        mixed.advance_params(&mut step);
        assert_eq!(rows(mixed.ref_rotation), before, "mixed, {ea:?}");
    }
}

/// A solve that follows another starts from the rotation that one ended
/// at: the reference is kept while `value` is the angles it reads back as,
/// and built again from a `value` set by hand.
#[test]
fn an_euler_restart_keeps_the_solved_rotation() {
    let all = angles(2000);
    for (i, ea) in all.iter().enumerate() {
        let mut step = [3.0e-3f32, -1.0e-3, 2.0e-3];
        let mut narrow = EulerAngleParam::<f32>::new(ea.cast());
        narrow.serialize_params(&mut Vec::<f32>::new());
        narrow.update_params(&step);
        narrow.advance_params(&mut step);
        narrow.deserialize_params(&step);
        let solved = rows(narrow.ref_rotation);
        narrow.serialize_params(&mut Vec::<f32>::new());
        assert_eq!(rows(narrow.ref_rotation), solved, "f32, {ea:?}: a new solve");
        narrow.update_self();
        assert_eq!(rows(narrow.ref_rotation), solved, "f32, {ea:?}: update_self");
        assert_eq!(rows(narrow.rotation_matrix), solved, "f32, {ea:?}: the rotation read");

        let mut mixed = MixedEulerAngleParam::<f32>::new(*ea);
        mixed.serialize_params(&mut Vec::<f32>::new());
        let mut taken = [3.0e-3f32, -1.0e-3, 2.0e-3];
        mixed.update_params(&taken);
        mixed.advance_params(&mut taken);
        mixed.deserialize_params(&taken);
        let solved = rows(mixed.ref_rotation);
        mixed.serialize_params(&mut Vec::<f32>::new());
        assert_eq!(rows(mixed.ref_rotation), solved, "mixed, {ea:?}: a new solve");
        mixed.update_self();
        assert_eq!(rows(mixed.ref_rotation), solved, "mixed, {ea:?}: update_self");

        // Angles set by hand take a new reference.
        let turned: vect3f = all[(i + 1) % all.len()].cast();
        narrow.value = turned;
        narrow.serialize_params(&mut Vec::<f32>::new());
        let expected = arael::matrix::matrix3f::rotation_from_euler_angles(turned);
        assert_eq!(rows(narrow.ref_rotation), rows(expected), "f32: angles set by hand");
    }
}

/// The handed-back zero step of a solve's end leaves the reference too: a
/// restart then starts from the rotation the solve ended at.
#[test]
fn a_zero_step_read_back_keeps_an_euler_reference() {
    for ea in angles(2000) {
        let mut narrow = EulerAngleParam::<f32>::new(ea.cast());
        narrow.serialize_params(&mut Vec::<f32>::new());
        let before = rows(narrow.ref_rotation);
        narrow.deserialize_params(&[0.0f32; 3]);
        assert_eq!(rows(narrow.ref_rotation), before, "f32, {ea:?}");

        let mut mixed = MixedEulerAngleParam::<f32>::new(ea);
        mixed.serialize_params(&mut Vec::<f32>::new());
        let before = rows(mixed.ref_rotation);
        mixed.deserialize_params(&[0.0f32; 3]);
        assert_eq!(rows(mixed.ref_rotation), before, "mixed, {ea:?}");
    }
}

// The device's advance kernels: one source for CUDA, HIP, Metal and the
// CPU device, checked with f64 and df32 as the solve's wide scalar.
#[cfg(any(feature = "gpu-cpu", feature = "gpu-cuda", feature = "gpu-hip", gpu_metal))]
mod device {
    use super::*;
    use arael::__gpu::{bytemuck, Arg, Device, Launch, ReferenceKind, Values, Wide, ASSEMBLY, WIDE};

    fn each_device(check: impl Fn(&dyn Fn(&str, Values, &mut [&mut [u8]], &[u32], u32), bool)) {
        fn run<D: Device>(dev: D, check: &impl Fn(&dyn Fn(&str, Values, &mut [&mut [u8]], &[u32], u32), bool)) {
            // One launch of `kernel` over `n` entities: its buffers in
            // argument order (read back after it), then `at` and `n`.
            let launch = |kernel: &str, values: Values, buffers: &mut [&mut [u8]], at: &[u32], n: u32| {
                let kinds = [ReferenceKind::Euler, ReferenceKind::Quaternion, ReferenceKind::Transform, ReferenceKind::UnitVec];
                let kernels: String = kinds.iter().flat_map(|k| [false, true].map(|wide| k.kernels(wide).unwrap().source)).collect();
                let source = format!("{WIDE}\n{ASSEMBLY}\n{kernels}");
                let scalar = if values.is_f32() { "float" } else { "double" };
                let defines = format!("{}#define SCALAR {scalar}\n", values.defines());
                let k = dev.compile(&source, &defines, kernel).unwrap();
                let upload = |bytes: &[u8]| {
                    let mut b = dev.alloc(bytes.len()).unwrap();
                    dev.write(&mut b, 0, bytes).unwrap();
                    b
                };
                let blocks: Vec<_> = buffers.iter().map(|b| upload(b)).collect();
                let offsets = upload(bytemuck::cast_slice(at));
                let mut args: Vec<Arg<_>> = Vec::new();
                // refr, ev, at, then the kernel's outputs
                args.extend(blocks[..2].iter().map(|b| Arg::Block(b, 0)));
                args.push(Arg::Block(&offsets, 0));
                args.extend(blocks[2..].iter().map(|b| Arg::Block(b, 0)));
                args.push(Arg::U32(n));
                dev.launch(&k, Launch::linear(n, 256), &args).unwrap();
                for (block, bytes) in blocks.iter().zip(buffers.iter_mut()) {
                    dev.read(block, 0, bytes).unwrap();
                }
            };
            check(&launch, dev.arch().has_f64);
        }
        #[cfg(feature = "gpu-cpu")]
        run(arael::__gpu::cpu::CpuDevice::new(0).unwrap(), &check);
        #[cfg(feature = "gpu-cuda")]
        run(arael::__gpu::cuda::CudaDevice::new(0).unwrap(), &check);
        #[cfg(feature = "gpu-hip")]
        run(arael::__gpu::hip::HipDevice::new(0).unwrap(), &check);
        #[cfg(gpu_metal)]
        run(arael::__gpu::metal::MetalDevice::new(0).unwrap(), &check);
    }

    fn wides(has_f64: bool) -> Vec<Wide> {
        if has_f64 { vec![Wide::F64, Wide::Df32] } else { vec![Wide::Df32] }
    }

    /// The rotation steps of `STEPS`, then a zero one.
    fn cases() -> Vec<([f32; 4], [f32; 3])> {
        let mut cases = STEPS.to_vec();
        cases.push((STEPS[0].0, [0.0; 3]));
        cases.push((STEPS[1].0, [0.0; 3]));
        cases
    }

    #[test]
    fn f32_transform_device_updates_match_the_wide_product() {
        each_device(|launch, has_f64| {
            for wide in wides(has_f64) {
                let cases = cases();
                let n = cases.len() as u32;
                let refs: Vec<[f32; 7]> = cases.iter().map(|&(q, _)| {
                    let [a, b, c] = TRANSLATION;
                    [q[0], q[1], q[2], q[3], a, b, c]
                }).collect();
                // The second zero rotation step moves no translation either.
                let steps: Vec<[f32; 6]> = cases.iter().enumerate().map(|(i, &(_, w))| {
                    let [a, b, c] = if i + 1 == cases.len() { [0.0; 3] } else { TRANSLATION_STEP };
                    [w[0], w[1], w[2], a, b, c]
                }).collect();
                let at: Vec<u32> = (0..n).map(|i| 6 * i).collect();
                let values = Values::f32(wide);

                // What a trial at the step reads: 12 wide and 12 f32 values.
                let mut trial_refs = refs.clone();
                let mut trial_steps = steps.clone();
                let mut trial_wide = vec![0u64; 12 * cases.len()];
                let mut trial = vec![[0.0f32; 12]; cases.len()];
                launch("k_transform_values", values, &mut [
                    bytemuck::cast_slice_mut(&mut trial_refs), bytemuck::cast_slice_mut(&mut trial_steps),
                    bytemuck::cast_slice_mut(&mut trial_wide), bytemuck::cast_slice_mut(&mut trial),
                ], &at, n);

                let mut moved = refs.clone();
                let mut moved_steps = steps.clone();
                launch("k_transform_advance", values, &mut [
                    bytemuck::cast_slice_mut(&mut moved), bytemuck::cast_slice_mut(&mut moved_steps),
                ], &at, n);
                for (i, &(q, w)) in cases.iter().enumerate() {
                    let expected = if w == [0.0; 3] { q } else { wide_update(q, w) };
                    assert_eq!(moved[i][..4], expected, "{wide:?}: the rotation from {q:?} by {w:?}");
                    assert_eq!(moved[i][4..], trial[i][9..], "{wide:?}: the translation the trial read");
                    if steps[i][3..] == [0.0; 3] {
                        assert_eq!(moved[i], refs[i], "{wide:?}: a zero step");
                    } else {
                        assert_ne!(moved[i][4..], refs[i][4..], "{wide:?}: the translation step is taken");
                    }
                }
            }
        });
    }

    #[test]
    fn f32_unit_vector_device_updates_match_the_wide_product() {
        each_device(|launch, has_f64| {
            for wide in wides(has_f64) {
                let cases = cases();
                let n = cases.len() as u32;
                let mut refs: Vec<[f32; 4]> = cases.iter().map(|&(q, _)| q).collect();
                let mut steps: Vec<[f32; 2]> = cases.iter().map(|&(_, w)| [w[1], w[2]]).collect();
                let at: Vec<u32> = (0..n).map(|i| 2 * i).collect();
                launch("k_unitvec_advance", Values::f32(wide), &mut [
                    bytemuck::cast_slice_mut(&mut refs), bytemuck::cast_slice_mut(&mut steps),
                ], &at, n);
                for (&(q, w), moved) in cases.iter().zip(refs) {
                    let step = [0.0, w[1], w[2]];
                    let expected = if step == [0.0; 3] { q } else { wide_update(q, step) };
                    assert_eq!(moved, expected, "{wide:?}: from {q:?} by {step:?}");
                }
            }
        });
    }

    /// A zero step leaves an f64 model's references too.
    #[test]
    fn f64_device_references_stay_at_a_zero_step() {
        each_device(|launch, has_f64| {
            if !has_f64 { return; }
            let rotations = rotations(64);
            let n = rotations.len() as u32;
            let quaternions: Vec<[f64; 4]> = rotations.iter().map(|&q| {
                let q = quat(q).cast::<f64>().unit();
                [q.t, q.v.x, q.v.y, q.v.z]
            }).collect();
            let values = Values::from(Wide::F64);

            let mut refs = quaternions.clone();
            let mut steps = vec![[0.0f64; 3]; rotations.len()];
            let at: Vec<u32> = (0..n).map(|i| 3 * i).collect();
            launch("k_quat_advance", values, &mut [
                bytemuck::cast_slice_mut(&mut refs), bytemuck::cast_slice_mut(&mut steps),
            ], &at, n);
            for (moved, q) in refs.iter().zip(&quaternions) {
                assert_eq!(moved, q, "a quaternion");
            }

            let poses: Vec<[f64; 7]> = quaternions.iter().map(|q| [q[0], q[1], q[2], q[3], 12.5, -340.25, 7.125]).collect();
            let mut refs = poses.clone();
            let mut steps: Vec<[f64; 6]> = vec![[0.0, 0.0, 0.0, 3.0e-4, -2.0e-5, 1.5e-3]; rotations.len()];
            let at: Vec<u32> = (0..n).map(|i| 6 * i).collect();
            launch("k_transform_advance", values, &mut [
                bytemuck::cast_slice_mut(&mut refs), bytemuck::cast_slice_mut(&mut steps),
            ], &at, n);
            for (moved, pose) in refs.iter().zip(&poses) {
                assert_eq!(moved[..4], pose[..4], "a transform's rotation");
                assert_ne!(moved[4..], pose[4..], "the translation step is taken");
            }
        });
    }

    #[test]
    fn device_euler_references_stay_at_a_zero_step() {
        each_device(|launch, has_f64| {
            let matrices: Vec<[f64; 9]> = rotations(64).into_iter()
                .map(|q| rows(quat(q).cast::<f64>().unit().rotation_matrix()))
                .collect();
            let n = matrices.len() as u32;
            let at: Vec<u32> = (0..n).map(|i| 3 * i).collect();
            // every second step zero, the others taken
            let step = |i: usize| if i % 2 == 0 { [0.0f32; 3] } else { [1.0e-3, -2.0e-3, 5.0e-4] };
            for wide in wides(has_f64) {
                // An EulerAngleParam's f32 reference.
                let narrow: Vec<[f32; 9]> = matrices.iter().map(|m| m.map(|v| v as f32)).collect();
                let mut refs = narrow.clone();
                let mut steps: Vec<[f32; 3]> = (0..matrices.len()).map(step).collect();
                launch("k_euler_advance", Values::f32(wide), &mut [
                    bytemuck::cast_slice_mut(&mut refs), bytemuck::cast_slice_mut(&mut steps),
                ], &at, n);
                for (i, (moved, before)) in refs.iter().zip(&narrow).enumerate() {
                    assert_eq!(moved == before, i % 2 == 0, "{wide:?}: the f32 reference {i}");
                }

                // A MixedEulerAngleParam's reference in the wide scalar.
                let stored: Vec<[u64; 9]> = matrices.iter().map(|m| m.map(|v| wide.bits(v))).collect();
                let mut refs = stored.clone();
                launch("k_wide_euler_advance", Values::f32(wide), &mut [
                    bytemuck::cast_slice_mut(&mut refs), bytemuck::cast_slice_mut(&mut steps),
                ], &at, n);
                for (i, (moved, before)) in refs.iter().zip(&stored).enumerate() {
                    assert_eq!(moved == before, i % 2 == 0, "{wide:?}: the wide reference {i}");
                }
            }
        });
    }
}
