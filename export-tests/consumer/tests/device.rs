// Imported models on the device (feature gpu-cuda, gpu-hip, gpu-metal or
// gpu-cpu): roots of an imported generic entity, a `vect<T, 4>` parameter and
// a `matrix<T, 2, 4>` datum, assemble on the device as on the CPU in f64 and
// f32. A device without f64 (Metal) takes the f32 roots, in df32.
#![cfg(any(feature = "gpu-cuda", feature = "gpu-hip", feature = "gpu-cpu", all(feature = "gpu-metal", target_vendor = "apple")))]

use arael::__gpu::{Device, Wide};
use arael::matrix::matrixd;
use arael::model::{Param, RecenteredParam, SelfBlock};
use arael::refs;
use arael::simple_lm::{LmProblemInternals, RootProblem};
use arael::quatern::quatern;
use arael::transform::TransformParam;
use arael::vect::{vect3, vect3d, vectd};
use export_consumer::{CalWorld32, CalWorld64, FarWorld};
use export_models::{Cal, Far};

#[cfg(feature = "gpu-cuda")]
fn device() -> std::sync::Arc<arael::__gpu::cuda::CudaDevice> {
    std::sync::Arc::new(arael::__gpu::cuda::CudaDevice::new(0).unwrap())
}
#[cfg(all(feature = "gpu-hip", not(feature = "gpu-cuda")))]
fn device() -> std::sync::Arc<arael::__gpu::hip::HipDevice> {
    std::sync::Arc::new(arael::__gpu::hip::HipDevice::new(0).unwrap())
}
#[cfg(all(feature = "gpu-metal", target_vendor = "apple", not(any(feature = "gpu-cuda", feature = "gpu-hip"))))]
fn device() -> std::sync::Arc<arael::__gpu::metal::MetalDevice> {
    std::sync::Arc::new(arael::__gpu::metal::MetalDevice::new(0).unwrap())
}
#[cfg(all(feature = "gpu-cpu", not(any(feature = "gpu-cuda", feature = "gpu-hip", all(feature = "gpu-metal", target_vendor = "apple")))))]
fn device() -> std::sync::Arc<arael::__gpu::cpu::CpuDevice> {
    std::sync::Arc::new(arael::__gpu::cpu::CpuDevice::new(0).unwrap())
}

/// The wide scalars the device computes in.
fn wides() -> Vec<Wide> {
    if device().arch().has_f64 { vec![Wide::F64, Wide::Df32] } else { vec![Wide::Df32] }
}

macro_rules! cals {
    ($t:ty) => {{
        let mut cals = refs::Vec::new();
        for k in 0..5 {
            let s = 0.2 * k as f64;
            cals.push(Cal {
                v: Param::new(vectd::new([0.4 + s, -0.1, 0.9 - s, 0.0]).cast()),
                t: vectd::new([0.1, 0.2 + s, 0.5, -0.3]).cast(),
                h: matrixd::from_array([[1.0, 0.5, 0.0, -0.2], [0.0, 1.0, 0.3, 0.4 + s]]).cast(),
                wp: 0.7 as $t,
                w: 1.3 as $t,
                hb: SelfBlock::new(),
            });
        }
        cals
    }};
}

/// The parameters moved off the serialized point.
fn moved<T: arael::utils::Float>(x: &[T]) -> Vec<T> {
    x.iter().enumerate().map(|(i, &v)| v + T::from(1e-3 * ((i % 7) as f64 - 3.0)).unwrap()).collect()
}

#[test]
fn imported_models_assemble_on_the_device_as_on_the_cpu() {
    if device().arch().has_f64 {
        let mut w = CalWorld64 { cals: cals!(f64) };
        assert_eq!(LmProblemInternals::<f64>::device_unsupported(&w), None);
        let mut x = Vec::new();
        w.serialize(&mut x);
        let x1 = moved(&x);
        for wide in wides() {
            let chk = arael::__gpu::device_check(&mut w, &x, &x1, &device(), wide);
            assert!((chk.device_cost - chk.host_cost).abs() <= 1e-11 * chk.host_cost, "f64 {wide:?}: {chk:?}");
            assert!(chk.grad_err < 1e-11 && chk.hess_err < 1e-11, "f64 {wide:?}: {chk:?}");
        }
    }
    let mut w = CalWorld32 { cals: cals!(f32) };
    assert_eq!(LmProblemInternals::<f32>::device_unsupported(&w), None);
    let mut x = Vec::new();
    w.serialize(&mut x);
    let x1 = moved(&x);
    for wide in wides() {
        let chk = arael::__gpu::device_check(&mut w, &x, &x1, &device(), wide);
        assert!((chk.device_cost - chk.host_cost).abs() <= 1e-5 * chk.host_cost, "f32 {wide:?}: {chk:?}");
        assert!(chk.grad_err < 1e-4 && chk.hess_err < 1e-4, "f32 {wide:?}: {chk:?}");
    }
}

/// An imported entity whose fields are f64, in an f32 root.
#[test]
fn imported_f64_fields_assemble_on_the_device_as_on_the_cpu() {
    let mut w = FarWorld { fars: refs::Vec::new() };
    for k in 0..5 {
        let goal = vect3d::new(4500000.1 + k as f64, -2200000.7, 1.3);
        w.fars.push(Far {
            pos: RecenteredParam::new(goal + vect3d::new(0.15, 0.2, -0.3)),
            frame: TransformParam::new(goal + vect3d::new(0.9, -0.3, -1.3), quatern::new(0.6, vect3d::new(0.0, 0.8, 0.0))),
            goal,
            seen: vect3::new(0.5, -0.25, 1.0),
            hb: SelfBlock::new(),
        });
    }
    assert_eq!(LmProblemInternals::<f32>::device_unsupported(&w), None);
    let mut x = Vec::new();
    w.serialize(&mut x);
    assert!(x.iter().all(|&v| v == 0.0), "the vector holds steps: {x:?}");
    let x1 = moved(&x);
    for wide in wides() {
        let chk = arael::__gpu::device_check(&mut w, &x, &x1, &device(), wide);
        assert!((chk.device_cost - chk.host_cost).abs() <= 1e-5 * chk.host_cost, "{wide:?}: {chk:?}");
        assert!(chk.grad_err < 1e-4 && chk.hess_err < 1e-4, "{wide:?}: {chk:?}");
    }
}
