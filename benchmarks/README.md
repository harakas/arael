# Benchmarks

Each benchmark times arael against other nonlinear least-squares solvers on
one problem family, every system minimizing the same cost:

| directory | problem |
|---|---|
| [bal](bal/README.md) | bundle adjustment on the BAL datasets |
| [ba-synth](ba-synth/README.md) | bundle adjustment on generated scenes: shared cameras, rigs, distortion models |
| [slam](slam/README.md) | monocular SLAM, six factor types |
| [pgo](pgo/README.md) | 2D and 3D pose graphs |
| [plane](plane/README.md) | SLAM with plane landmarks |
| [loc](loc/README.md) | localization against a fixed landmark map |

They share [harness](harness): the probes, the timing rules, the table, the
core pin and the environment variables below. Run a benchmark from its
directory with `cargo run -r`; its README says what else it needs (datasets,
the C++ runners) and lists its own variables.

[aerobatics](aerobatics/README.md) compares arael's rotation
parameterizations with each other on a pose chain with large rotations. It
runs no other solver and does not use the harness.

## Compiler flags

The Rust systems build with the repository's flags, `.cargo/config.toml`
at its root, for the default target: code that runs on any x86-64 CPU. The
C++ runners are CMake Release builds for the same target.

To build for the CPU at hand, name a target in `RUSTFLAGS`. `RUSTFLAGS`
replaces the repository's flags, so its option is given again:

```sh
RUSTFLAGS="-C target-cpu=native -C llvm-args=-slp-inst-count-check=false" cargo run -r
```

`target-cpu` takes `x86-64-v3` (AVX2 and FMA), `x86-64-v4` (AVX-512) or
`native` (the machine doing the build). A wider target moves the arael
rows both ways, and leaves the C++ runners as they were built: compare
systems built for one target.

## Running the tables

`run_here.sh` in a benchmark's directory runs the cases of its Apple M4 Pro
solver tables (not the covariance ones), one after another on one core. It
rebuilds the C++ runners and the benchmark first, and writes
`output.<date>.txt`. Run nothing else meanwhile.

```sh
slam/run_here.sh
```

[run_env.sh](run_env.sh) holds what the scripts share: the thread caps, the
[malloc setting](#malloc) and the build.

## Environment variables

These mean the same in every benchmark. On/off variables take `0` or `1`.
A value that does not parse stops the run, and so does a variable the
benchmark does not read, or a name the benchmarks no longer read (the
message names the one to use; the list is `RENAMED` in
[harness/src/env.rs](harness/src/env.rs)).

| variable | meaning | default |
|---|---|---|
| `ROUNDS` | interleaved rounds; each time is the minimum over them, full-iter their median | per benchmark |
| `BENCH_THREADS` | threads for every system, and the number of cores the run is pinned to (the last ones); `0` is every core | 1 |
| `BENCH_PIN` | `0`: keep the thread caps, do not pin | pinned |
| `CERES_BUILD` | the directory under the benchmark's `cpp/` the Ceres and cuNLS runners come from ([Ceres with CUDA](#ceres-with-cuda)) | `build` |
| `OMP_WAIT_POLICY`, `OPENBLAS_THREAD_TIMEOUT` | how idle OpenMP and OpenBLAS threads wait in the C++ runners ([threads and pinning](#threads-and-pinning)) | `passive`, `4`: they sleep |
| `BENCH_SYSTEMS` | comma-separated patterns: only the rows whose label contains one run; a pattern ending in `$` must be the whole label. A filtered run validates only against what ran | every row |
| `BENCH_MAX_ITERS` | every row's full solve stops after this many attempts; a diagnostic, not a table | unset |
| `BENCH_SOLVE_ONLY` | `1`: each row runs its full solve alone, without the warmup and the probes | 0 |
| `BENCH_ITER_SPAN` | how many iterations of the full solve, from the second on, full-iter is the median of; a retry ends the span early | 1 |
| `BENCH_ITER_DUMP` | `1`: every round of every row prints its probes' times and the time of each iteration of its full solve (`r` after one that retried) | 0 |
| `BENCH_NO_MEM` | `1`: skip the peak-memory pass | 0 |
| `BENCH_MEM_ITERS` | iterations of the memory pass's solve (not pgo, whose pass runs the full solve) | 3 |
| `BENCH_MEM_EXE` | the binary the memory pass runs instead of this one | this binary |
| `BENCH_COV` | `1`: the covariance benchmark instead of the solves (bal, slam, loc) | 0 |
| `COV_BUDGET_S`, `COV_CAP`, `COV_CELL_CAP_S` | covariance benchmark: seconds spent on one cell, the most repetitions in it, and the seconds over which a cell is not run (`*`) | 5, per benchmark, 120 |
| `VERBOSE` | `1`: arael logs every iteration; the external runners' messages are printed | 0 |
| `TIMING` | `1`: every arael solve prints its phase times (below) | 0 |
| `REPORT` | `1`: each arael row's solve report is printed under the row | 0 |
| `DRIVER` | arael's lambda driver: `nielsen` (gain ratio) or `fixed` | per benchmark |
| `ARAEL_LAMBDA0` | arael's first lambda, for every row and dataset | per benchmark |
| `ARAEL_GPU` | the GPU for the arael rows: `cuda`, `hip` or `metal`, with an optional device index (`cuda:1`), or `cpu`, the CPU device | none |
| `ARAEL_GPU_WIDE` | `f64` or `df32` (two f32s): the device's wide scalar | the device's |
| `ARAEL_GPU_STAGING` | `pinned` or `pageable`: the host memory uploads go through | pinned |
| `ARAEL_F32_FACTOR` | n: factorize in f32 and refine each solve by at most n steps | off |
| `ARAEL_REFINE_TOL` | the relative residual the refinement stops at; needs `ARAEL_F32_FACTOR` | arael's |
| `ARAEL_ORDERING` | `auto`, `amd`, `nd` (nested dissection), `natural` or `marginalize-first`: the elimination ordering of the rows that set one (not plane, loc) | per benchmark |
| `ARAEL_SCHUR` | `auto`, `force` or `never`: whether the rows that may marginalize do (not loc) | per benchmark |
| `ARAEL_SCHUR_GROUPING` | `off` or `auto` for [pairing kept blocks](../docs/SOLVERS.md#grouping-kept-blocks) in bal, pgo, plane and slam | off |
| `ARAEL_SCHUR_GROUPING_MAX_WIDTH` | Maximum combined live width of a candidate pair | 8 |
| `ARAEL_SCHUR_GROUPING_L2_FACTOR` | GPU L2 threshold multiplier. Zero skips the cache check | 1.0 |
| `ARAEL_ENVELOPE` | `auto`, `always` or `never`: how a reduced system is factored (slam, plane) | auto |
| `ARAEL_CG_TOL`, `ARAEL_CG_MAXITER`, `ARAEL_CG_RESTART` | the conjugate gradient rows' tolerance, iteration cap and true-residual interval (bal, slam) | per benchmark, arael's, arael's |
| `ARAEL_COV_ORDERING` | `auto`, `amd`, `nd` or `natural`: the covariance factorization's ordering (bal, slam) | per benchmark |
| `ARAEL_BLOCK_SUPERNODAL` | `auto`, `1`/`always` or `0`/`off`/`scalar`: when the block supernodal Cholesky factorizes | auto |
| `ARAEL_BLOCK_SUPERNODAL_BATCH` | a ratio (`1.5`), or `0`/`off`: its update batching | arael's |
| `ARAEL_BLOCK_SUPERNODAL_LEAN` | `1`: its memory-lean amalgamation | 0 |

### Threads and pinning

Every system gets `BENCH_THREADS` threads on the same cores. The benchmark
pins itself to the last `BENCH_THREADS` cores it may run on and sets every
thread pool's cap (`RAYON_NUM_THREADS`, `OMP_NUM_THREADS`,
`OPENBLAS_NUM_THREADS` and the others in
[harness/src/pin.rs](harness/src/pin.rs)). The C++ runners are child
processes: they start with that environment and on those cores, and each
run checks the cores a runner reports.

Idle OpenMP and OpenBLAS threads sleep instead of spinning
(`OMP_WAIT_POLICY=passive`, `OPENBLAS_THREAD_TIMEOUT=4`, set unless given).
Spinning threads hold pinned cores that other threads need: pinned to eight
cores with them, Ceres is 2 to 3 times slower.

Threaded runs are pinned for the same reason single-threaded ones are.
Unpinned, the scheduler places threads freely, and two of them can share one
core's hyperthreads: eight-thread times then vary by 6 to 9% between runs.
On a 16-core CPU with hyperthreads, eight threads are pinned to the last
eight logical CPUs, one on each of eight cores.

### Malloc

Every system of a benchmark runs under the same malloc setting, and the
`malloc` line of the header prints it. `run_here.sh` uses glibc's defaults,
except in loc and plane. There `GLIBC_TUNABLES` (`keep_freed_memory` in
[run_env.sh](run_env.sh)) asks for one arena and keeps up to 64 MB of freed
memory in the process instead of returning it to the kernel. Blocks of 8 MB
and more are still returned as soon as they are freed.

### Ceres with CUDA

Ceres's master branch (unreleased) can factor sparse systems on the GPU
with NVIDIA cuDSS (`CUDA_SPARSE`). Built against such a Ceres, the bal and
slam benchmarks add a `cuda` row: `ceres sparse_schur cuda` and
`ceres sparse_cholesky cuda`. Ceres keeps the Jacobian, the Schur
elimination and the LM loop on the CPU; the reduced system is factored and
solved on the GPU. Only `sparse_schur` and `sparse_normal_cholesky`
accept the `_cuda` suffix. The runner reports a CUDA row only when Ceres
completed the solve with the solver asked for.

Build Ceres with CUDA, cuDSS 1.0 or later, and SuiteSparse, which Ceres's
master leaves off by default (`89` is the RTX 40 series):

```sh
cmake -S ceres-solver -B ceres-build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=$HOME/ceres-cuda/install -DBUILD_SHARED_LIBS=ON \
  -DBUILD_TESTING=OFF -DBUILD_EXAMPLES=OFF -DBUILD_BENCHMARKS=OFF \
  -DWITH_SUITESPARSE=ON -DWITH_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 \
  -Dcudss_DIR=$CUDSS/lib/cmake/cudss \
  '-DCMAKE_INSTALL_RPATH=$ORIGIN' -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON
cmake --build ceres-build --target install
```

Then build a benchmark's runners against it beside the default build, and
run with `CERES_BUILD` naming that directory:

```sh
cmake -S cpp -B cpp/build-cuda -DCMAKE_BUILD_TYPE=Release \
  -DCeres_DIR=$HOME/ceres-cuda/install/lib/cmake/Ceres -Dcudss_DIR=$CUDSS/lib/cmake/cudss
cmake --build cpp/build-cuda
CERES_BUILD=build-cuda cargo run -r
```

The header's `ceres` line names the Ceres version the runners load and
whether the `cuda` rows run. A runner stops when the Ceres library it loads
is not the version its headers came from.

### cuNLS

[cuNLS](https://github.com/nvidia-isaac/cuNLS) is NVIDIA's nonlinear least
squares solver. It runs the whole solve on an NVIDIA GPU, in f32. Where CMake
finds it, the bal and slam benchmarks add two rows:

- `cunls f32 schur cuda`: the landmarks are eliminated, and the reduced system
  is factorized.
- `cunls f32 sparse cuda`: the whole system is factorized.

The residuals are differentiated in the kernels by forward differentiation
([cpp/bench_cunls.h](cpp/bench_cunls.h)), as cuNLS leaves derivatives to its
user. Its options are its defaults, but for the stopping rule (a relative
reduction of 1e-5, as for the other systems) and the first damping,
`CUNLS_LAMBDA0`. The time of a solve is the minimizer's setup and its
iterations; filling the factors and states before it is not counted.

Install cuNLS, then add its CMake package to a runner build:

```sh
cmake -S cpp -B cpp/build-cuda -DCMAKE_BUILD_TYPE=Release \
  -Dcunls_DIR=$HOME/cunls/install/lib/cmake/cunls -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build cpp/build-cuda
CERES_BUILD=build-cuda cargo run -r
```

The header's `cunls` line names the cuNLS version and the GPU.

`TIMING=1` prints, under every arael solve (the warmup and the probes
included): `[timing]` -- total, assembly, analysis, linear solve and cost
evaluation; `[setup]` -- the parts of the first solve's setup; `[gpu]` -- the
device time of the assemblies, the attempts and the conjugate gradients; and
`[par]` -- the threaded sweeps.

### Checking Schur grouping

The header shows the requested settings. `TIMING=1` prints a
`[grouping]` line per sparse solve and `REPORT=1` includes the
decision in the solver report. Run from `benchmarks/bal`.

```sh
ARAEL_SCHUR=force ARAEL_ORDERING=auto ARAEL_SCHUR_GROUPING=auto \
ARAEL_SCHUR_GROUPING_MAX_WIDTH=12 ARAEL_SCHUR_GROUPING_L2_FACTOR=0.5 \
BAL_ONLY=138 BENCH_SYSTEMS='arael LM f64 schur$' TIMING=1 cargo run --release
```

The standard BAL model already combines camera parameters in one
block. Expect no candidates. Its usual explicit ordering skips
discovery, hence the ordering override. Grouping also skips automatic
Schur policy and iterative solves. The grouping settings never force
elimination.

## On a GPU

A cargo feature builds a GPU runtime into a benchmark, and `ARAEL_GPU` gives
the GPU to its arael rows. Every benchmark has the same features:

| runtime | build | the machine needs | run |
|---|---|---|---|
| CUDA | `--features gpu-cuda` | an NVIDIA GPU, the CUDA driver library and NVRTC | `ARAEL_GPU=cuda cargo run -r --features gpu-cuda` |
| HIP | `--features gpu-hip` | an AMD GPU, the HIP runtime and hipRTC from ROCm | `ARAEL_GPU=hip cargo run -r --features gpu-hip` |
| Metal | `--features gpu-metal` | Apple silicon, macOS | `ARAEL_GPU=metal ARAEL_F32_FACTOR=4 cargo run -r --features gpu-metal` |
| CPU device | `--features gpu-cpu` | a C++17 compiler | `ARAEL_GPU=cpu cargo run -r --features gpu-cpu` |

Metal has no f64: an f64 row that factorizes on it needs `ARAEL_F32_FACTOR`,
or it fails. The CPU device runs the GPU's kernels on the host; it is slow,
for tests and [tools/devmap](../tools/devmap/README.md). `gpu-trace` records
the device's work (`ARAEL_GPU_TRACE`), for tools/devmap.

The header names the GPU the rows are given:

```
=== slam-bench configuration ===
...
arael gpu         : cuda:0 NVIDIA GeForce RTX 4090, wide f64, staging pinned [ARAEL_GPU, ARAEL_GPU_WIDE, ARAEL_GPU_STAGING]
arael f32 factor  : off [ARAEL_F32_FACTOR]
```

`arael gpu` is the device as its runtime lists it, its wide scalar and its
staging; a GPU the build does not find on the machine reads `NOT FOUND`, and
its rows fail. `arael f32 factor` is `off`, or the refinement that
`ARAEL_F32_FACTOR` and `ARAEL_REFINE_TOL` set. Under each arael row given a
GPU, a `gpu:` line says what its full solve did on it:

```
system         total ms     iters    ms/iter  full-iter  full-norm  1st-iter ms     final cost
arael LM f64       3.63      3(3)       1.21       0.81      1.000         1.91      3062.0482
    gpu: cuda:0 NVIDIA GeForce RTX 4090 (sm_89), wide f64 -- assembly, damped solves and the LM loop on the device, f64 factor
```

- `cuda:0 NVIDIA GeForce RTX 4090 (sm_89)`: the device, its name and target
  (`, integrated` follows the target on an integrated GPU).
- `wide f64`: the scalar the device keeps its wide values in (`df32` on Metal).
- After `--`, where the work ran: `assembly, damped solves and the LM loop on
  the device`; or `damped solves on the device, assembly on the host (why)`;
  or `not used: the solve took a route that does not run on a device` (arael
  logs a warning that names the route).
- Last, how the device solves: `f64 factor`, `f32 factor` (an f32 row, or
  `ARAEL_F32_FACTOR`) or `conjugate gradients`.

The external systems always run on the host.

## gpu_factor_bench

`gpu_factor_bench` (in bal, slam, pgo and plane) times one matrix of the
benchmark's problem: its block supernodal factorization and solve on the
GPU, in f64 and with the f32 factor, against the CPU's, the solutions
checked against the CPU's. It prints ms per factorization and per solve.

```sh
ARAEL_GPU=cuda cargo run -r --features gpu-cuda --bin gpu_factor_bench
```

| benchmark | matrix | chosen by |
|---|---|---|
| bal | the reduced camera system S of a Ladybug dataset | `BAL_DATASET` (camera count, 372 default), damped by 1 + `ARAEL_LAMBDA0` (1e-4) |
| slam | the reduced pose system S | `SLAM_POSES` |
| pgo | the whole Hessian | `PGO_DATASET`: `M3500` (default), `city10000`, `sphere2500`, `parking-garage` |
| plane | the whole Hessian | `PLANE_POSES` |

It reads `ROUNDS` (20), `BENCH_THREADS` (the CPU's threads, 8; not pinned)
and `ARAEL_GPU` (`cuda`, the default, `hip` or `metal`; device 0), and needs
`gpu-cuda`, `gpu-hip` or `gpu-metal`. `GPU_ORDER` picks the ordering (`amd`
or `nd`), `GPU_CHECK_FACTOR=1` compares the f64 factor with the CPU's,
`GPU_LEVELS=1` prints the elimination tree's levels, `GPU_PROFILE=1` (Metal)
times each kernel; the `GPU_*` kernel parameters are listed in
[harness/src/gpu_factor.rs](harness/src/gpu_factor.rs).

## Reading a table

One cell per system. total ms is the minimum over the rounds; full-iter and
1st-iter are medians over them:

| column | meaning |
|---|---|
| total ms | the whole solve: setup and every iteration, retries included |
| iters | `accepted(attempts)`. An attempt is one linear solve; a rejected step raises the damping and costs a factorization. One number where a system reports no attempts |
| ms/iter | total ms over attempts, the setup included |
| full-iter | one complete iteration (linearize, assemble, factorize, solve): the second iteration of the full solve, timed inside it |
| +-% | the standard error of full-iter, in percent of it, from its spread over the rounds |
| full-norm | full-iter over the reference row's (named in each README) |
| 1st-iter ms | the first iteration of the full solve, timed inside it: one iteration and the setup the later ones do not pay again |
| peak MB | the process's peak resident memory (`VmHWM`), each system in a process of its own |
| final cost | the one reference cost function of the benchmark, evaluated on each system's result |

full-iter is the number that compares across systems. Total time and the
iteration count depend on each system's damping schedule and termination
rule, so they are no ranking.

Each runner reads one clock at its solver's iteration hook (a callback, an
observer, a post-iteration action), so every iteration of a solve is timed
from the end of the one before. The first carries the setup and is 1st-iter;
full-iter is the second, and with `BENCH_ITER_SPAN` above 1 the median of that
many from the second on. SymForce has no hook: its runner needs
[cpp/symforce_iteration_times.patch](cpp/symforce_iteration_times.patch)
applied to the SymForce checkout. A row whose runner has no hook
(tiny-solver) falls back to two capped solves of the same round: t(1
iteration) for 1st-iter and t(2 iterations) - t(1 iteration) for full-iter.

Two full-norm values differ only when they are further apart than the +-% of
the two rows and of the reference row together.

A `-` means the number cannot be measured cleanly:

- full-iter, full-norm and 1st-iter are `-` for a row whose first
  iteration was not one accepted step: it holds wasted factorizations.
  full-iter and full-norm are also `-` when the second was not.
- +-% is `-` with fewer than four rounds.
- full-iter and full-norm are `-` for the conjugate gradient rows (marked
  `*` in the READMEs): their work per iteration changes as the solve converges, so one
  iteration does not stand for the others. They are read on total ms and
  ms/iter.

1st-iter and full-iter are medians over the same solves, so 1st-iter minus
full-iter is the setup.

A row is at the common optimum when its cost is within 1% of the best and its
solution within the benchmark's distance of the best; the line under the
table counts them.
