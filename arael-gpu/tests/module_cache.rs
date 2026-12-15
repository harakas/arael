//! The global flush runs in a separate process with the disk cache off.
#![cfg(any(feature = "cuda", feature = "hip", feature = "cpu", all(feature = "metal", target_vendor = "apple")))]

#[cfg(all(feature = "cpu", not(any(feature = "cuda", feature = "hip", all(feature = "metal", target_vendor = "apple")))))]
use arael_gpu::cpu::{CpuDevice as Dev, compiles};
#[cfg(feature = "cuda")]
use arael_gpu::cuda::{CudaDevice as Dev, compiles};
#[cfg(all(feature = "hip", not(feature = "cuda")))]
use arael_gpu::hip::{HipDevice as Dev, compiles};
#[cfg(all(feature = "metal", target_vendor = "apple", not(any(feature = "cuda", feature = "hip"))))]
use arael_gpu::metal::{MetalDevice as Dev, compiles};
use arael_gpu::{Arg, Device, GpuError, KernelCache, Launch, flush, set_kernel_cache};

const HEADER: &str = "#define STEP 2u";
const ADD: &str = "KERNEL void add(GLOBAL u32* x) { x[0] += STEP; }";
const MUL: &str = "KERNEL void mul(GLOBAL u32* x) { x[0] *= SCALE; }";
const SCALE: &str = "#define SCALE 3u\n";

#[test]
fn reuse_entry_points_and_flush_all_devices_without_invalidating_graphs() {
    assert!(set_kernel_cache(KernelCache::Off));
    flush();
    let a = Dev::new(0).unwrap();
    let b = Dev::new(0).unwrap();
    let src = [HEADER, ADD, MUL];
    let start = compiles();
    // The CPU builds a separate library for each set of C++ launchers.
    let extra = usize::from(Dev::RUNTIME == "cpu");
    let mut x = a.alloc(4).unwrap();
    let mut out = [0u32];
    let one = Launch::linear(1, 1);
    let graph = {
        let add = a.compile_static(&src, SCALE, &["add"]).unwrap();
        let both = a.compile_static(&src, SCALE, &["mul", "add", "mul"]).unwrap();
        // Changing the order or requesting a duplicate needs no new code.
        a.compile_static(&src, SCALE, &["add", "mul"]).unwrap();
        a.compile(&src.join("\n"), SCALE, "add").unwrap();
        assert!(a.compile_static(&src, SCALE, &["missing"]).is_err());
        assert_eq!(compiles(), start + 1 + extra);
        let graph = a
            .capture(|| {
                let args = [Arg::Block(&x, 0)];
                a.launch(&add[0], one, &args)?;
                for f in &both {
                    a.launch(f, one, &args)?;
                }
                Ok(())
            })
            .unwrap();
        assert!(matches!(
            a.capture(|| {
                a.compile_static(&src, SCALE, &["add"])?;
                Ok(())
            }),
            Err(GpuError::Capture(_))
        ));
        graph
    };
    let five = a.compile_static(&src, "#define SCALE 5u\n", &["mul"]).unwrap();
    let other = a.compile_static(&["#define STEP 4u", ADD, MUL], SCALE, &["add"]).unwrap();
    b.compile_static(&src, SCALE, &["mul"]).unwrap();
    assert_eq!(compiles(), start + 4 + extra);
    let reserved = a.reserved_bytes();
    flush();
    flush();
    assert_eq!(a.reserved_bytes(), reserved);
    a.write(&mut x, 0, bytemuck::cast_slice(&[1u32])).unwrap();
    a.replay(&graph).unwrap();
    a.launch(&five[0], one, &[Arg::Block(&x, 0)]).unwrap();
    a.launch(&other[0], one, &[Arg::Block(&x, 0)]).unwrap();
    a.read(&x, 0, bytemuck::cast_slice_mut(&mut out)).unwrap();
    assert_eq!(out[0], (((1 + 2) * 3 + 2) * 3) * 5 + 4);
    a.compile_static(&src, SCALE, &["add"]).unwrap();
    b.compile_static(&src, SCALE, &["mul"]).unwrap();
    assert_eq!(compiles(), start + 6 + extra);
}
