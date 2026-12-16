//! The striped reduction of long entity lists against the
//! one-thread-per-entry reduction. On CUDA (feature `cuda`), else on HIP
//! (`hip`), else on Metal (`metal`), else on the CPU device (`cpu`).
#![cfg(any(feature = "cuda", feature = "hip", feature = "cpu", all(feature = "metal", target_vendor = "apple")))]

use arael_gpu::{ASSEMBLY, Arg, Device, ENTRY_CHUNK, FIXED, Launch, TILE_STORE, Values, WIDE, Wide};

#[cfg(feature = "cuda")]
type Dev = arael_gpu::cuda::CudaDevice;
#[cfg(all(feature = "hip", not(feature = "cuda")))]
type Dev = arael_gpu::hip::HipDevice;
#[cfg(all(feature = "metal", target_vendor = "apple", not(any(feature = "cuda", feature = "hip"))))]
type Dev = arael_gpu::metal::MetalDevice;
#[cfg(all(feature = "cpu", not(any(feature = "cuda", feature = "hip", all(feature = "metal", target_vendor = "apple")))))]
type Dev = arael_gpu::cpu::CpuDevice;

const REFERENCE: &str = r#"
KERNEL_THREADS(256) void k_reference(GLOBAL const F* rec, GLOBAL const u32* off, GLOBAL const u32* inst,
                                    GLOBAL const u32* idx, GLOBAL const u32* tile, GLOBAL const u32* live,
                                    GLOBAL V* h, GLOBAL V* g, u32 nlive) {
    reduce_entity<3, 2>(rec, off, inst, idx, tile, live, h, g, 5, 2, 3, nlive, global_x());
}
"#;

#[test]
fn striped_sums_preserve_empty_slots_fixed_entries_and_other_writers() {
    let dev = Dev::new(0).unwrap();
    let source = format!("{WIDE}\n{ASSEMBLY}\n{REFERENCE}");
    let upload = |bytes: &[u8]| {
        let mut block = dev.alloc(bytes.len()).unwrap();
        dev.write(&mut block, 0, bytes).unwrap();
        block
    };
    let words = |v: &[u32]| upload(bytemuck::cast_slice(v));
    // Slot 0 stores its tile. Slot 1 is empty. Slot 2 has one instance,
    // a fixed middle parameter and an existing tile to add to.
    let n = 4099u32;
    let off = words(&[0, n, n, n + 1]);
    let inst = words(&(0..=n).rev().collect::<Vec<_>>());
    let idx = words(&[0, 1, 2, 3, 4, 5, 6, FIXED, 7]);
    let tile = words(&[0, 3 | TILE_STORE, 0, 9, 3 | TILE_STORE, 3, 18, 2, 6]);
    let live = words(&[0, 1, 2, 3, 4, 5, 6, 7, 8]);
    // Small integers give exact sums in both precisions.
    let records: Vec<_> = (0..10 * (n + 1)).map(|k| (k % 11) as f64 - 5.0).collect();
    let slots = 3;
    let width = 3;
    let parts = 37;
    // without f64 (Metal) the f32 values with df32, its wide scalar
    let routes: Vec<(&str, Values)> = if dev.arch().has_f64 {
        vec![("float", Values::f32(Wide::F64)), ("double", Wide::F64.into())]
    } else {
        vec![("float", Values::f32(Wide::Df32))]
    };
    for (scalar, v) in routes {
        let defines = format!("{}#define SCALAR {scalar}\n", v.defines());
        let kernels = dev.compile_many(&source, &defines, &["k_reference", "k_entity_parts", "k_entity_finish"]).unwrap();
        let rec = upload(&v.encode(&records));
        for count in [7, 8, 9] {
            let scratch = upload(&v.encode(&vec![f64::NAN; (slots * count * parts) as usize]));
            let run = |split: bool| {
                let h = upload(&v.encode(&[7.0; 22]));
                let g = upload(&v.encode(&[1.0; 8]));
                use Arg::{Block, U32};
                let (r, o, i, l) = (Block(&rec, 0), Block(&off, 0), Block(&inst, 0), Block(&live, 0));
                let (x, t, p) = (Block(&idx, 0), Block(&tile, 0), Block(&scratch, 0));
                let (a, b) = (Block(&h, 0), Block(&g, 0));
                for _ in 0..2 {
                    if split {
                        let first = [r, o, i, l, p, U32(width), U32(2), U32(5), U32(2), U32(slots), U32(count), U32(parts)];
                        let last = [p, o, x, t, l, a, b, U32(width), U32(slots), U32(count), U32(parts)];
                        let warps = slots * count.div_ceil(ENTRY_CHUNK) * parts;
                        dev.launch(&kernels[1], Launch::linear(32 * warps, 256), &first).unwrap();
                        dev.launch(&kernels[2], Launch::linear(32 * slots * count, 256), &last).unwrap();
                    } else {
                        dev.launch(&kernels[0], Launch::linear(slots * count, 256), &[r, o, i, x, t, l, a, b, U32(count)]).unwrap();
                    }
                }
                let mut out = vec![0u8; 30 * v.bytes()];
                dev.read(&h, 0, &mut out[..22 * v.bytes()]).unwrap();
                dev.read(&g, 0, &mut out[22 * v.bytes()..]).unwrap();
                out
            };
            assert_eq!(run(true), run(false), "{scalar}, {count} entries");
        }
    }
}
