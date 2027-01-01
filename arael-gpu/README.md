# arael-gpu

The GPU runtime and the sparse solvers of [arael](https://crates.io/crates/arael)
on a GPU: the Schur reduction, the block supernodal Cholesky factorization,
preconditioned conjugate gradients and the vector passes of the
Levenberg-Marquardt (LM) loop.

Most programs use it through arael: turn on one of arael's features
`gpu-cuda`, `gpu-hip`, `gpu-metal` or `gpu-cpu` and give the solver a GPU.

```rust,ignore
let opts = SparseFaerOptions::default().with_gpu(GpuDevice::detect());
```

The section "Solving on a GPU" of `docs/SOLVERS.md` in the arael repository
describes solving on a GPU through arael. Use this crate directly to run the
solvers, or kernels of your own, on a device.

## Runtimes

| Feature | Runtime | GPUs | Needed at run time |
|---|---|---|---|
| `cuda` | CUDA | NVIDIA | the CUDA driver library (`libcuda`) and NVRTC, CUDA's run-time compiler (`libnvrtc`) |
| `hip` | HIP | AMD | the HIP runtime (`libamdhip64`) and hipRTC, HIP's run-time compiler (`libhiprtc`), from ROCm |
| `metal` | Metal | Apple silicon (M1 on) | nothing: Metal ships with macOS |
| `cpu` | the CPU device | none | a C++17 compiler (GCC or Clang) on Linux |

The libraries are loaded at run time, so a build needs neither the CUDA
toolkit nor ROCm, and a Metal build needs no Xcode. Without a runtime
feature there is no device. The CPU device runs the GPU kernels on the host,
compiled by `ARAEL_CPU_CXX`, else `CXX`, else `c++`: it is slow, for tests
on machines without a GPU.

## Example

```rust,ignore
use std::sync::Arc;
use arael_gpu::{cuda::CudaDevice, GpuFactor, GpuPrecision, GpuSchur, Wide};

let dev = Arc::new(CudaDevice::new(0)?);
// built once per sparsity structure, from arael-faer's symbolic analysis
let mut schur = GpuSchur::new(&dev, &schur_sym, h.symbolic(), Wide::F64)?;
let mut factor = GpuFactor::new(&dev, GpuPrecision::F32, &sn_of_s, &schur_sym.s, &Default::default(), Wide::F64)?;
// one damped solve: reduce, factorize, refine up to 4 steps, back-substitute; one wait
let stats = schur.solve(&mut factor, h.vals(), &rhs, Some((4, 1e-10)), &mut delta)?;
```

`GpuCg` solves the reduced system by conjugate gradients in place of the
factor, and `LmVectors` keeps the LM loop's vectors on the device. The crate
docs describe each type.

## Testing

```sh
cargo test -p arael-gpu --features cuda    # on an NVIDIA GPU
cargo test -p arael-gpu --features hip     # on an AMD GPU
cargo test -p arael-gpu --features metal   # on an Apple silicon Mac
cargo test -p arael-gpu --features cpu     # without a GPU
```

The tests compare the device's results with arael-faer's host
factorization and reduction, in f64, f32 and df32.

## Kernel cache

Compiled kernels are kept on disk between processes, so only the first run
on a machine compiles them: in `~/.cache/arael/kernels` on Linux, or the
directory `ARAEL_KERNEL_CACHE` names (`off` keeps nothing), or the one
`set_kernel_cache` sets. Metal keeps its own cache.

Each device caches loaded modules and kernel handles in memory.
`arael_gpu::flush()` clears those caches on all devices made by this
copy of arael-gpu; a library that links its own copy keeps its own.
Live kernels and graphs keep their code. The buffer pools and disk
cache stay intact.

## Tracing

`ARAEL_GPU_TRACE=<file>` (or `trace::start`) writes every operation of a
traced device into the file, one JSON object per line: allocations, copies,
launches with their arguments, graph captures and replays. arael, built
with its feature `gpu-trace`, traces its devices; a direct user wraps a
device with `trace::traced`. `ARAEL_GPU_TRACE_TIME=1` adds each launch's
time on the device. `tools/devmap` in the arael repository turns a trace
into a browsable map of a solve.

## Settings

The solvers take their settings in `GpuSupernodalParams`, `GpuSchurParams`
and `GpuCgParams`. Each field's rustdoc gives its unit and allowed values;
the rustdoc of `GpuSupernodalParams` defines the terms used here
(supernode, update, level, panel steps). In the defaults, discrete means a
discrete GPU and integrated an integrated GPU or the CPU device.

`GpuSupernodalParams` (the factorization):

| Field | Meaning | Default |
|---|---|---|
| `small_q` | supernodes narrower than this many columns are factored by one block each | 96 |
| `small_flops` | the most multiply-adds of a supernode one block factors | 3e5 |
| `big_pair_flops` | an update of at least this many multiply-adds is tiled over many blocks | 2e6 |
| `wide_pair_k`, `wide_pair_flops` | so is an update from a supernode at least this wide, from this many multiply-adds on | 64, 1e5 |
| `chain_flops_f32`, `chain_flops_f64` | the most multiply-adds of a level in a chain (consecutive levels one block factors in one launch), by factor scalar; 0 is off | 3e5, 0 |
| `chain_items` | the most update pieces of a level in a chain | 32 |
| `solve_chain_work` | the most multiply-adds of a level's solve in a solve chain | 1e5 |
| `blocks_per_sm` | blocks per multiprocessor a level's updates are cut to make | 4 |
| `gather_work` | multiply-adds per block of the forward solve's gather | 65536 |
| `gemv_work` | multiply-adds per block of the backward solve's product | 2048 discrete, 16384 integrated |
| `lane_unroll` | loads per loop pass of the backward solve's dot products | 8 in f64, 4 in f32 |
| `syrk_block` | the column group of the panel steps' trailing update | 32 discrete, 256 Apple, other integrated 256 in f32 and 128 in f64 |
| `syrk_tile` | the tile of the trailing update: 32, 64, or 128 in f32 off Metal | 64 in f32 integrated, else 32 |
| `trsm_rows` | rows per block of the panel steps' solve below a diagonal tile | the warp width discrete, 64 integrated |
| `potf2_unroll` | whether a diagonal tile's pivot steps are unrolled | on discrete, off integrated |
| `diag_warps` | warps per diagonal tile: 1 or 4 | 4 NVIDIA and AMD, 1 Apple and the CPU device |
| `trsv_wide` | the narrowest supernode whose triangular solves run over many blocks | 512 discrete, 1024 integrated |
| `trsv_block` | columns per launch of those solves | 128 discrete, 256 integrated |
| `pair_tiles` | whether every target's big updates are tiled in their own rows and columns (pair tiles) or in the target's (target tiles) | per target by `pair_tiles_above` |
| `pair_tiles_above` | a target's big updates take pair tiles when target tiles execute more than this many times their multiply-adds | 2 in f32 discrete, else 0 (pair tiles) |
| `lookahead` | whether a column group's trailing update overlaps the next group's steps, on the side stream | off |
| `wide_syrk_bytes` | a level whose panel-step supernodes hold at least this many bytes takes the wide update (`wide_syrk_block`, `wide_syrk_tile`) | the L2 cache discrete, none integrated or with no cache size reported |
| `wide_syrk_block`, `wide_syrk_tile` | the column group and tile of the wide update | 512 and 128 in f32 (256 and 64 on Apple), 256 and 32 in f64 |
| `row_tiles` | whether tiles of 64 are computed a row a thread straight from the factor, or from columns staged in shared memory; without effect on Metal | on integrated AMD, else off |
| `pair_slab` | columns of a small update staged in shared memory per pass, 1 to 16 | 8 integrated AMD, else 16 |
| `diag_apart` | the fewest blocks of a trailing update from which the next diagonal tile is factored in a launch of its own | 128 integrated AMD, else never |
| `syrk_square` | the side, in tiles, of the squares in which the trailing update takes its tiles; 1 is row by row | 4 integrated AMD, else 1 |

`GpuSchurParams` (the reduction):

| Field | Meaning | Default |
|---|---|---|
| `tile_warps` | units per block forming S, a tile each | 4 discrete, 8 Apple, 1 other integrated |
| `split_pairs` | a tile of more pairs takes a whole block | 128 |
| `part_pairs` | a tile of more pairs is formed in parts, a block each, beside the other tiles; 0 never | 4096 |
| `min_part_pairs` | the fewest pairs a part takes: a small reduction, one that does not fill the device, cuts its tiles at half again its balanced share of time, down to this | 128 |
| `short_pairs` | pairs of two kept blocks of at most this many observers each, all of one size, take 4 bytes instead of 8 (with `root_w`); 0 none | 65536 |
| `tile_order` | the order the blocks take the tiles in: `TileOrder::Pairs`, by pair count, or `TileOrder::Columns`, by the columns of S in a numbering of the kept blocks where neighbours share the most eliminated blocks | `Columns` discrete and Apple, `Pairs` other integrated |
| `tile_groups` | lane groups per unit: 1, 2, 4 or 8 | 1 or 2, by the tiles; 1 on Apple where all are summed by rows (`row_lanes`) |
| `f32_reduction` | whether the reduction computes in f32 | off |
| `root_w` | whether S is formed from W alone, `W = C L^-T` for `D = L L^T`, rather than from `W = C D^-1` and H's coupling tiles C | on where tiles are summed by rows (`row_lanes`) and on AMD integrated |
| `row_lanes` | whether a unit's lanes are rows when it sums a tile's pairs, many pairs a step, rather than entries of the tile; needs `root_w` and at least 3 pairs a step in f32, 4 in the wide scalar | on |
| `kept_warps` | warps per kept block in the reduced right-hand side and the residual | by the structure |
| `batches` | the batches the eliminated blocks are reduced in, one after another: W and the pairs take the memory of one batch, and every reduction writes the pairs again; 0 or 1 all at once | 1 |

With `tile_groups` unset, `GpuSchur` estimates the number of products.
For direct f64 solves on discrete CUDA devices, arael can request one
group based on the coupling widths, their layout and the device's L2
cache size. `Device::l2_cache_bytes()` returns zero where none is
reported: on Metal by choice, as Schur grouping's cache check, which a zero
skips, is not wanted on Apple GPUs.

`GpuCgParams` (conjugate gradients):

| Field | Meaning | Default |
|---|---|---|
| `graph_iters` | iterations per captured graph | 8 |
| `first_iters` | iterations the first round of the first solve queues | 16 |
| `matvec_warps` | warps per kept block in the product with S | by the structure |
