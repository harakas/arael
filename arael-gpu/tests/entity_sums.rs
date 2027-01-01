//! The striped reductions of long entity and cross lists against the
//! unsplit reductions. On CUDA (feature `cuda`), else on HIP (`hip`), else
//! on Metal (`metal`), else on the CPU device (`cpu`).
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

/// Index columns one after another in a block, and each one's word: its
/// byte offset there, the values as they are (`IndexCol`, assembly.cpp).
fn columns<const N: usize>(columns: [&[u32]; N]) -> (Vec<u32>, [u64; N]) {
    let mut block = Vec::new();
    let words = columns.map(|c| {
        let at = 4 * block.len() as u64;
        block.extend_from_slice(c);
        at
    });
    (block, words)
}

/// Word `w` of every tile's record.
fn word(tiles: &[u32], w: usize) -> Vec<u32> {
    tiles.chunks(3).map(|t| t[w]).collect()
}

/// An index column reads the same in each of its forms: the values, start
/// and step, and a sorted column's first value and steps per 32.
#[test]
fn an_index_column_reads_the_same_in_every_form() {
    const READ: &str = r#"
KERNEL_THREADS(256) void k_read(GLOBAL const u8* B, u64 column, GLOBAL u32* out, u32 n) {
    const u32 k = global_x();
    if (k < n) out[k] = slot_at(index_col(B, column), k);
}
"#;
    let dev = Dev::new(0).unwrap();
    let v: Values = if dev.arch().has_f64 { Wide::F64.into() } else { Values::f32(Wide::Df32) };
    let scalar = if dev.arch().has_f64 { "double" } else { "float" };
    let source = format!("{WIDE}\n{ASSEMBLY}\n{READ}");
    let kernel = dev.compile_many(&source, &format!("{}#define SCALAR {scalar}\n", v.defines()), &["k_read"]).unwrap().remove(0);
    let n = 101usize;
    let line: Vec<u32> = (0..n as u32).map(|k| 0x8000_0005 + 9 * k).collect();
    // steps of irregular lengths, one at each end of a group of 32
    let mut sorted = vec![70u32];
    for k in 1..n {
        sorted.push(sorted[k - 1] + (k % 32 == 0 || k % 32 == 31 || k % 5 == 2) as u32);
    }
    let steps: Vec<u32> = sorted
        .chunks(32)
        .flat_map(|c| [c[0], c.windows(2).enumerate().fold(0, |bits, (i, w)| bits | (w[1] - w[0]) << (i + 1))])
        .collect();
    let (block, [l, s, b]) = columns([&line, &sorted, &steps]);
    let mut on = dev.alloc(4 * block.len()).unwrap();
    dev.write(&mut on, 0, bytemuck::cast_slice(&block)).unwrap();
    let out = dev.alloc(4 * n).unwrap();
    for (word, want, form) in [
        (l, &line, "a line stored"),
        (1 << 62 | 9 << 32 | 0x8000_0005, &line, "a line"),
        (s, &sorted, "sorted values stored"),
        (2 << 62 | b, &sorted, "sorted values by their steps"),
    ] {
        dev.launch(&kernel, Launch::linear(n as u32, 256), &[Arg::Block(&on, 0), Arg::Bits(word), Arg::Block(&out, 0), Arg::U32(n as u32)]).unwrap();
        let mut got = vec![0u32; n];
        dev.read(&out, 0, bytemuck::cast_slice_mut(&mut got)).unwrap();
        assert_eq!(&got, want, "{form}");
    }
}

const REFERENCE: &str = r#"
KERNEL_THREADS(256) void k_reference(GLOBAL const u8* B, GLOBAL const F* rec, u64 off, u64 inst,
                                    GLOBAL const u32* idx, u64 tile, u64 tile_sw, u64 tile_at,
                                    GLOBAL const u32* live, GLOBAL V* h, GLOBAL V* g, u32 nlive) {
    reduce_entity<3, 2>(rec, index_col(B, off), index_col(B, inst), idx, tile_cols(B, tile, tile_sw, tile_at), live, h, g,
                        5, 2, 3, nlive, global_x());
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
    let inst: Vec<u32> = (0..=n).rev().collect();
    let idx = words(&[0, 1, 2, 3, 4, 5, 6, FIXED, 7]);
    let tile = [0, 3 | TILE_STORE, 0, 9, 3 | TILE_STORE, 3, 18, 2, 6];
    let (block, [off, inst, base, sw, at]) = columns([&[0, n, n, n + 1], &inst, &word(&tile, 0), &word(&tile, 1), &word(&tile, 2)]);
    let block = words(&block);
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
                use Arg::{Bits, Block, U32};
                let (c, r, o, i, l) = (Block(&block, 0), Block(&rec, 0), Bits(off), Bits(inst), Block(&live, 0));
                let (x, t, ts, ta, p) = (Block(&idx, 0), Bits(base), Bits(sw), Bits(at), Block(&scratch, 0));
                let (a, b) = (Block(&h, 0), Block(&g, 0));
                for _ in 0..2 {
                    if split {
                        let first = [c, r, o, i, l, p, U32(width), U32(2), U32(5), U32(2), U32(slots), U32(count), U32(parts)];
                        let last = [c, p, o, x, t, ts, ta, l, a, b, U32(width), U32(slots), U32(count), U32(parts)];
                        let warps = slots * count.div_ceil(ENTRY_CHUNK) * parts;
                        dev.launch(&kernels[1], Launch::linear(32 * warps, 256), &first).unwrap();
                        dev.launch(&kernels[2], Launch::linear(32 * slots * count, 256), &last).unwrap();
                    } else {
                        dev.launch(&kernels[0], Launch::linear(slots * count, 256), &[c, r, o, i, x, t, ts, ta, l, a, b, U32(count)]).unwrap();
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

const CROSS_REFERENCE: &str = r#"
KERNEL_THREADS(256) void k_cross_reference(GLOBAL const u8* B, GLOBAL const F* rec, u64 off, u64 inst, u64 sa, u64 sb,
                                          GLOBAL const u32* idx, u64 first, u64 tile, u64 tile_sw, u64 tile_at,
                                          GLOBAL const u32* live, GLOBAL V* h, u32 slots, u32 nlive) {
    reduce_cross_warp<3, 3, 2>(rec, index_col(B, off), index_col(B, inst), index_col(B, sa), index_col(B, sb), idx,
                               index_col(B, first), idx, index_col(B, first), tile_cols(B, tile, tile_sw, tile_at), live,
                               h, 7, 1, 4, slots, nlive, global_x());
}
"#;

#[test]
fn striped_cross_sums_preserve_reversed_aliased_empty_and_fixed_slots() {
    let dev = Dev::new(0).unwrap();
    let source = format!("{WIDE}\n{ASSEMBLY}\n{CROSS_REFERENCE}");
    let upload = |bytes: &[u8]| {
        let mut block = dev.alloc(bytes.len()).unwrap();
        dev.write(&mut block, 0, bytes).unwrap();
        block
    };
    let words = |v: &[u32]| upload(bytemuck::cast_slice(v));
    // Four entities of three parameters, one array; the last holds its
    // middle parameter fixed. Cross slot 0 joins entities 0 and 1, half its
    // instances the other way round, and stores its tile; slot 1 is empty;
    // slot 2 joins entity 2 to itself, into that entity's tile; slot 3
    // joins entities 3 and 0 in one instance, transposed (flip), and adds
    // to its tile.
    let (many, aliased) = (4099u32, 200u32);
    let n = many + aliased + 1;
    // instance k at position n - 1 - k of the slots' lists
    let inst: Vec<u32> = (0..n).rev().collect();
    let ends = |k: u32| match n - 1 - k {
        q if q < many => if q % 2 == 0 { (0, 1) } else { (1, 0) },
        q if q < many + aliased => (2, 2),
        _ => (3, 0),
    };
    let sa: Vec<u32> = (0..n).map(|k| ends(k).0).collect();
    let sb: Vec<u32> = (0..n).map(|k| ends(k).1).collect();
    let idx = words(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, FIXED, 10]);
    // of the entities' tiles only the first live parameter is read here
    let first = [0, 3, 6, 9];
    let tile_x = [0, 3 | TILE_STORE, 0, 27, 3, 0, 9, 3, 0, 18, 3, 1];
    let (block, [off, inst, sa, sb, first, base, sw, flip]) =
        columns([&[0, many, many, many + aliased, n], &inst, &sa, &sb, &first, &word(&tile_x, 0), &word(&tile_x, 1), &word(&tile_x, 2)]);
    let block = words(&block);
    let live: Vec<u32> = (0..3).flat_map(|i| (0..3).map(move |j| i | j << 16)).collect();
    let live = words(&live);
    // Small integers give exact sums in both precisions: a record row is
    // the residual, A's three derivatives and B's three.
    let records: Vec<_> = (0..14 * n).map(|k| (k % 11) as f64 - 5.0).collect();
    let slots = 4;
    let routes: Vec<(&str, Values)> = if dev.arch().has_f64 {
        vec![("float", Values::f32(Wide::F64)), ("double", Wide::F64.into())]
    } else {
        vec![("float", Values::f32(Wide::Df32))]
    };
    for (scalar, v) in routes {
        let defines = format!("{}#define SCALAR {scalar}\n", v.defines());
        let kernels = dev.compile_many(&source, &defines, &["k_cross_reference", "k_cross_parts", "k_cross_finish"]).unwrap();
        let rec = upload(&v.encode(&records));
        for (count, parts) in [(7u32, 37u32), (8, 2), (9, 37), (9, 129)] {
            let scratch = upload(&v.encode(&vec![f64::NAN; (slots * count * parts) as usize]));
            let run = |split: bool| {
                let h = upload(&v.encode(&[7.0; 36]));
                use Arg::{Bits, Block, U32};
                let (c, r, o, i, a, b) = (Block(&block, 0), Block(&rec, 0), Bits(off), Bits(inst), Bits(sa), Bits(sb));
                let (x, f, l, p, hh) = (Block(&idx, 0), Bits(first), Block(&live, 0), Block(&scratch, 0), Block(&h, 0));
                let (tx, ts, tf) = (Bits(base), Bits(sw), Bits(flip));
                let warps = slots * count.div_ceil(ENTRY_CHUNK);
                for _ in 0..2 {
                    if split {
                        let first = [c, r, o, i, a, b, f, f, l, p, U32(3), U32(3), U32(2), U32(7), U32(1), U32(4), U32(slots), U32(count), U32(parts)];
                        let last = [c, p, o, i, a, b, x, f, x, f, tx, ts, tf, l, hh, U32(3), U32(3), U32(slots), U32(count), U32(parts)];
                        dev.launch(&kernels[1], Launch::linear(32 * warps * parts, 256), &first).unwrap();
                        dev.launch(&kernels[2], Launch::linear(32 * slots * count, 256), &last).unwrap();
                    } else {
                        dev.launch(&kernels[0], Launch::linear(32 * warps, 256), &[c, r, o, i, a, b, x, f, tx, ts, tf, l, hh, U32(slots), U32(count)]).unwrap();
                    }
                }
                let mut out = vec![0u8; 36 * v.bytes()];
                dev.read(&h, 0, &mut out).unwrap();
                out
            };
            let (split, warps) = (run(true), run(false));
            let mut sums = vec![0f64; 36];
            v.decode(&warps, &mut sums);
            // every slot but the empty one wrote its tile
            assert!(sums[..9].iter().any(|&s| s != 7.0) && sums[9..18].iter().any(|&s| s != 7.0) && sums[18..27].iter().any(|&s| s != 7.0), "{sums:?}");
            assert!(sums[27..].iter().all(|&s| s == 7.0), "{sums:?}");
            assert_eq!(split, warps, "{scalar}, {count} entries, {parts} parts");
        }
    }
}
