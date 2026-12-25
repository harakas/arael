# Localization benchmark

A trajectory estimated against a known, fixed landmark map from bearing
observations, wheel/visual odometry, and pose priors -- the localization
problem, as distinct from SLAM. It is ported from `examples/loc_demo.rs`, and
it runs on the shared [`benchmarks/harness`](../harness) -- the same probes,
timing rules, table and core pin as the other benchmarks;
[benchmarks/README.md](../README.md) lists the variables they share and the
GPU builds. What is local to this benchmark is its problem:
one scene generator, one reference cost function every system is validated
against, and a cross-checked initial cost.

## Why localization is its own benchmark

In SLAM the landmarks are optimized, so the Hessian fills in (each landmark
couples every pose that sees it) -- a bundle-adjustment structure. In
localization the landmarks are constants: the bearing factors hit fixed
points, so they contribute no pose-to-pose coupling, and the only thing that
couples poses is the consecutive odometry. The Hessian is therefore
block-tridiagonal -- a band. With 6-DOF poses laid out consecutively the
half-bandwidth is `kd = 2*6 - 1 = 11`, and arael solves it with its band
Cholesky (`solve_band`), matching `loc_demo`. A fixed map also removes the
gauge freedom, so absolute pose errors are meaningful and no GPS is needed.

The factor graph is deliberately heterogeneous -- bearings (atan2), euler
odometry (rotation composition + euler extraction), and pose drift + tilt
priors -- which stresses per-factor code generation, not just a pose chain.

## The systems

Every system optimizes the identical problem (the exported scene) and is
scored by the one `scene::reference_cost`. The bearing residuals are plain
Gaussian: this is the outlier-free scenario, so `loc_demo`'s robust
`gamma*atan` kernel is omitted (with no outliers it has no benefit, and its
saturation manufactures spurious minima different solvers fall into).

- arael (f64 + f32) -- band Cholesky (`kd=11`); `LOC_ARAEL_SOLVER=faer`
  switches to the general sparse solver for comparison. Both roots use
  `#[arael(root, fast_atan)]`: the bearing residuals go through the fast
  polynomial atan2 (max error < 1e-6 rad), which is why the shared
  initial-cost cross-check tolerance is 1e-5 (arael measures ~4e-7
  relative, the exact systems ~1e-16). The validation gates (cost
  within 1%, pose RMSE < 5 cm) are orders of magnitude above the
  approximation.
- factrs -- Rust, dual-number autodiff, its own LM.
- tiny-solver -- Rust, dual-number autodiff. Excluded from the default
  output for being an order of magnitude slower than the field; `RUN_TINY=1`
  brings it back, and the harness runs and validates it exactly as it does
  the others.
- Ceres (3 linear solvers), g2o, GTSAM, SymForce (f64 + f32) --
  C++: analytic Jacobians (g2o/GTSAM), autodiff (Ceres), or code-generated
  linearization (SymForce, from `symforce_gen.py`). Each is cross-checked to
  the reference cost; g2o/GTSAM are additionally Jacobian-verified against
  finite differences (`G2O_VERIFY_JAC=1`, `GTSAM_VERIFY_JAC=1`).

The bearing factor is single-variable (the fixed landmark carries no
derivatives): a remote block on the pose in arael, a unary edge/factor in
g2o/GTSAM.

## What is measured

One iteration (full-iter, the second iteration of the full solve) is the number
that compares across systems;\* [benchmarks/README.md](../README.md#reading-a-table)
explains it and the other columns.

\* Ceres's `iterative_schur` uses a different algorithm, so its iterations
cannot be compared one on one.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/harakas/arael/master/benchmarks/charts/v0.11.0/slam-loc-setup-dark.svg">
  <img alt="Two bar charts, landmark SLAM and localization: each system's bar is split into one complete iteration and the setup it pays once" src="../charts/v0.11.0/slam-loc-setup-light.svg">
</picture>

The same two panels as the chart on the front page, with the setup drawn
alongside the iteration it is paid in: solid is one complete iteration, faded is
the setup. Together they are the first iteration. Setup is what a system does
once and reuses -- assembly structure, fill-reducing ordering, symbolic
factorization -- so on a solve of three iterations it is a third of the bill, and
on a long-running estimator it rounds to nothing. Neither the front-page chart
nor this one is the whole story on its own.

## Results (Apple M4 Pro, single core enforced by the harness; 60 poses 2026-12-25, 64 interleaved rounds; 300 poses 2026-12-24, 32 rounds)

full-norm is relative to `arael LM f64`; Ceres's `iterative_schur` is the
conjugate gradient row.

`LOC_POSES=N` sets the pose count (landmarks scale as `4N`). The arael rows use
`fast_atan` (above).

### 60 poses (240 landmarks, 5,357 frines, 360 parameters; `ARAEL_LAMBDA0=1e-5`)

This run sets glibc's malloc to keep freed memory in the process, for every
system. Without it `symforce LM f64` took 0.3 ms more per iteration in some
runs:

```sh
export GLIBC_TUNABLES="glibc.malloc.arena_max=1:glibc.malloc.trim_threshold=67108864:glibc.malloc.top_pad=8388608:glibc.malloc.mmap_threshold=8388608"
```

| system                | total ms |  iters | ms/iter | full-iter | +-% | full-norm | 1st-iter ms | peak MB | final cost |
|-----------------------|---------:|-------:|--------:|----------:|----:|----------:|------------:|--------:|-----------:|
| arael LM f64 (band)   |     0.56 |   3(3) |    0.19 |      0.21 | 0.8 |     1.000 |        0.19 |     5.5 |  3274.6025 |
| arael LM f32 (band)   |     0.58 |   3(3) |    0.19 |      0.22 | 0.9 |     1.062 |        0.20 |     5.0 |  3274.6025 |
| symforce LM f32       |     4.37 |   3(3) |    1.46 |      0.47 | 0.7 |     2.244 |        3.56 |    18.2 |  3274.6025 |
| symforce LM f64       |     4.73 |   3(3) |    1.58 |      0.52 | 0.5 |     2.469 |        3.68 |    20.9 |  3274.6025 |
| g2o LM                |     4.58 |   3(3) |    1.53 |      1.29 | 0.5 |     6.108 |        2.25 |    11.1 |  3274.6025 |
| ceres sparse_cholesky |     6.37 |   3(3) |    2.12 |      2.03 | 0.6 |     9.645 |        3.99 |    13.2 |  3274.6025 |
| ceres sparse_schur    |     6.53 |   3(3) |    2.18 |      2.12 | 0.6 |    10.056 |        4.10 |    12.9 |  3274.6025 |
| ceres iterative_schur\* |   6.66 |   3(3) |    2.22 |         - |   - |         - |        4.10 |    12.0 |  3274.6025 |
| factrs LM             |    11.45 |   3(3) |    3.82 |      3.29 | 0.4 |    15.589 |        5.12 |    12.1 |  3274.6025 |
| gtsam LM              |    10.37 |   3(3) |    3.46 |      3.44 | 0.3 |    16.335 |        4.00 |    14.6 |  3274.6025 |

### 300 poses (1,200 landmarks, 41,323 frines, 1,800 parameters; `ARAEL_LAMBDA0=1e-5`)

| system                | total ms |  iters | ms/iter | full-iter | +-% | full-norm | 1st-iter ms | peak MB | final cost |
|-----------------------|---------:|-------:|--------:|----------:|----:|----------:|------------:|--------:|-----------:|
| arael LM f64 (band)   |     5.86 |   3(3) |    1.95 |      2.09 | 0.3 |     1.000 |        2.02 |    14.2 | 25269.0409 |
| arael LM f32 (band)   |     5.76 |   2(3) |    1.92 |      2.02 | 0.3 |     0.970 |        1.94 |    10.6 | 25269.0410 |
| symforce LM f32       |    40.38 |   2(3) |   13.46 |      3.46 | 0.3 |     1.658 |       30.85 |   100.1 | 25269.0410 |
| symforce LM f64       |    44.49 |   3(3) |   14.83 |      3.93 | 0.3 |     1.884 |       34.04 |   112.5 | 25269.0409 |
| g2o LM                |    38.72 |   3(3) |   12.91 |     10.49 | 0.3 |     5.026 |       16.29 |    37.6 | 25269.0409 |
| ceres sparse_cholesky |    51.80 |   3(3) |   17.27 |     15.48 | 0.2 |     7.415 |       33.30 |    42.2 | 25269.0409 |
| ceres sparse_schur    |    51.90 |   3(3) |   17.30 |     16.32 | 0.2 |     7.815 |       31.91 |    37.1 | 25269.0409 |
| ceres iterative_schur\* |  53.49 |   3(3) |   17.83 |         - |   - |         - |       31.64 |    37.2 | 25269.0409 |
| factrs LM             |    91.11 |   3(3) |   30.37 |     24.78 | 0.5 |    11.869 |       40.36 |    65.0 | 25269.0409 |
| gtsam LM              |    85.66 |   3(3) |   28.55 |     27.95 | 0.2 |    13.389 |       32.36 |    58.9 | 25269.0409 |

### Raspberry Pi 5 (2026-12-25; Cortex-A76, single core, 60 poses; ROUNDS=32, ARAEL_LAMBDA0=1e-2, default damping)

Ceres is 2.1.0 on this machine.

| system                | total ms |  iters | ms/iter | full-iter | +-% | full-norm | 1st-iter ms | peak MB | final cost |
|-----------------------|---------:|-------:|--------:|----------:|----:|----------:|------------:|--------:|-----------:|
| arael LM f64 (band)   |     2.71 |   3(3) |    0.90 |      0.90 | 0.0 |     1.000 |        0.90 |     5.4 |  3274.6025 |
| arael LM f32 (band)   |     2.70 |   3(3) |    0.90 |      0.90 | 0.0 |     1.000 |        0.90 |     4.7 |  3274.6025 |
| symforce LM f32       |    18.22 |   3(3) |    6.07 |      1.71 | 0.2 |     1.892 |       14.41 |    18.3 |  3274.6025 |
| symforce LM f64       |    20.24 |   3(3) |    6.75 |      1.82 | 0.1 |     2.012 |       16.11 |    20.6 |  3274.6025 |
| g2o LM                |    16.12 |   3(3) |    5.37 |      4.24 | 0.1 |     4.698 |        7.87 |    10.0 |  3274.6025 |
| ceres sparse_cholesky |    18.99 |   3(3) |    6.33 |      5.46 | 0.1 |     6.041 |       11.76 |    11.0 |  3274.6025 |
| ceres sparse_schur    |    20.23 |   3(3) |    6.74 |      6.03 | 0.2 |     6.680 |       11.97 |    11.0 |  3274.6025 |
| ceres iterative_schur\* |  19.93 |   3(3) |    6.64 |         - |   - |         - |       11.48 |    10.8 |  3274.6025 |
| factrs LM             |    45.75 |   3(3) |   15.25 |     12.80 | 0.2 |    14.169 |       19.62 |    12.1 |  3274.6025 |
| gtsam LM              |    44.58 |   3(3) |   14.86 |     14.26 | 0.3 |    15.783 |       16.94 |    15.3 |  3274.6025 |

### Raspberry Pi Zero (ARM1176, ARMv6, single core, 60 poses; ROUNDS=10, ARAEL_LAMBDA0=1e-2)

The cross-compiled static-musl binary on a real Pi Zero (2026-10-04, on the
harness). The C++ solvers are not cross-built, so factrs is the only external
system here and the sole anchor for the validation; tiny-solver is off by
default. factrs matches the reference initial cost to 1.1e-16, so the ARMv6
build is bit-faithful; the arael rows go through `fast_atan` (4.4e-7, within
the shared tolerance).

This table takes full-iter as t(2 iterations) - t(1 iteration) of two capped
solves and 1st-iter as t(1 iteration), each the minimum over the rounds. A row
whose t(2) sampled unusually well reads a full-iter below what its own
iterations cost, and one whose t(1) did reads above.

| system                  | total ms |  iters | ms/iter | full-iter | full-norm | 1st-iter ms | peak MB | final cost |
|-------------------------|---------:|-------:|--------:|----------:|----------:|------------:|--------:|-----------:|
| arael LM f32 (band) |    57.36 |   3(3) |   19.12 |     18.79 |     0.674 |       19.59 |     2.7 |  3274.6021 |
| arael LM f64 (band) |    84.21 |   3(3) |   28.07 |     27.90 |     1.000 |       28.49 |     3.3 |  3274.6021 |
| factrs LM               |  1168.05 |   3(3) |  389.35 |    340.56 |    12.205 |      481.15 |     7.3 |  3274.6021 |

The four tables above, drawn as one iteration plus the setup it pays once, one
cell per machine:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/harakas/arael/master/benchmarks/charts/v0.11.0/loc-dark.svg">
  <img alt="2x2 bar charts of localization solve time on an Apple M4 Pro (60 and 300 poses), a Raspberry Pi 5 and a Raspberry Pi Zero: each system's bar split into one complete iteration and the setup it pays once" src="../charts/v0.11.0/loc-light.svg">
</picture>

## The charts

`../make_slam_loc_chart.py` writes the two cross-benchmark charts into
`../charts/v<version>/`: `slam-loc-*.svg`, the per-iteration chart embedded in
the top-level README, and `slam-loc-setup-*.svg`, the one further up. Both read
the same `PANELS` table -- the localization panel from the Raspberry Pi 5 rows,
the SLAM panel from `benchmarks/slam`'s 1200-pose figure-8 rows. `slam-loc-*.svg` carries a
second row of panels for peak memory, from `MEM_PANELS` and the `peak MB` column
of those same two tables.

`../make_loc_chart.py` writes the localization-only 2x2 above (`loc-*.svg`),
one cell per results table. Both scripts are stdlib only; after re-running the
benchmark, update the `PANELS` data (full-iter and 1st-iter per system) in each
and re-run.

## Covariance recovery (2026-07-16, Apple M4 Pro, single core)

Pose covariance at the solution, `Sigma = 2 H^-1`. The map is fixed, so `H` is
block-tridiagonal over the pose chain, and three arael methods apply:

- `TriDiagonal` runs the band forward/backward Schur recursion, no
  factorization -- the last pose (the localization query) falls out of the
  forward pass the solve already computes.
- `PerQuery` factors `H` and solves per query; `AllMarginals` is one bulk
  selected inverse over the factor.
- Ceres (`SPARSE_QR`), GTSAM (`Marginals`) and g2o (`computeMarginals`)
  recover the same marginals for comparison; Ceres and GTSAM build cold, g2o reuses
  the factor from the solve it just ran (warm). All agree on the std devs to four
  figures.

Cost to recover N pose marginals from the solved state, 300 poses, median ms
(reps). `1 (last)` is the last pose (the localization query); the other columns
spread N poses over the trajectory.

| method | 1 (last) | 1 | 2 | 8 | 32 | all (300) |
|--------|--:|--:|--:|--:|--:|--:|
| arael TriDiagonal | 2.2 (2000) | 2.4 (2000) | 2.3 (2000) | 2.3 (2000) | 2.3 (2000) | 2.4 (2000) |
| arael PerQuery | 2.8 (1744) | 2.8 (1793) | 2.8 (1750) | 3.2 (1570) | 4.5 (1090) | 19.6 (254) |
| arael AllMarginals | - | - | - | - | - | 2.8 (1773) |
| Ceres SPARSE_QR | 39.8 (124) | 39.8 (126) | 40.3 (122) | 42.7 (116) | 43.3 (115) | 74.0 (68) |
| GTSAM Marginals | 22.5 (215) | 23.5 (211) | 23.1 (214) | 22.9 (218) | 23.1 (216) | 24.2 (206) |
| g2o computeMarginals | 1.1 (2000) | 0.2 (2000) | 0.6 (2000) | 1.0 (2000) | 1.1 (2000) | 1.3 (2000) |

`BENCH_COV=1 cargo run --release` reproduces this (`LOC_POSES` sets the size,
`COV_BUDGET_S` the per-cell budget).

## Running

```sh
cmake -B cpp/build cpp && cmake --build cpp/build   # Ceres, g2o, GTSAM
# g2o needs libg2o-dev + cholmod; GTSAM needs libgtsam-dev (+ libtbb-dev)
# add -DSYMFORCE_DIR=/path/to/symforce for the SymForce runner -- a checkout
#   that has been BUILT, since its libraries are read from build/temp.*,
#   with ../cpp/symforce_iteration_times.patch applied before the build
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1     # before load; see ../README.md
ROUNDS=10 cargo run --release                       # 60 poses (default)
LOC_POSES=300 ROUNDS=5 cargo run --release          # larger tier
BENCH_COV=1 cargo run --release                     # covariance recovery (above)
RUN_TINY=1 cargo run --release                      # include tiny-solver (off by default)
VERBOSE=1 cargo run --release                       # arael per-iteration trace
G2O_VERIFY_JAC=1 cpp/build/g2o_loc scene.txt lm out.txt     # check g2o Jacobians
GTSAM_VERIFY_JAC=1 cpp/build/gtsam_loc scene.txt lm out.txt # check GTSAM Jacobians
```

On a GPU ([benchmarks/README.md](../README.md#on-a-gpu) has the other
runtimes): the arael rows take it on the `faer` and `narrow_band` backends.
The default `band` backend has no GPU route, and a run with it stops when
`ARAEL_GPU`, `ARAEL_F32_FACTOR` or an `ARAEL_BLOCK_SUPERNODAL` variable is set.

```sh
ARAEL_GPU=cuda LOC_ARAEL_SOLVER=faer cargo run --release --features gpu-cuda
```

The run prints all of its settings in a header, so a pasted result carries
what produced it. The variables of loc alone, and loc's values of the shared
ones:

| env | effect |
|-----|--------|
| `LOC_POSES` | scene size (60 default; landmarks scale as 4N) |
| `LOC_ARAEL_SOLVER` | `band` (default, `kd=11`), `faer` (arael's general sparse solver) or `narrow_band` (the block band Cholesky on the whole system) |
| `LOC_PHASES` | arael f64-vs-f32 per-phase steady-state table, instead of the benchmark |
| `RUN_TINY` | include tiny-solver (off by default: an order of magnitude slower than the field) |
| `CERES_SOLVERS` | comma list of Ceres linear solvers (Ceres's own names; the table shows the short one) |
| `CERES_RADIUS0`, `G2O_LAMBDA_INIT`, `GTSAM_LAMBDA0`, `SYMFORCE_LAMBDA0`, `TINY_RADIUS0` | initial damping of the other systems |
| `ROUNDS` | 3 |
| `ARAEL_LAMBDA0` | 1e-8; the f32 row 1e-7 up to 60 poses |
| `DRIVER` | `fixed`; `nielsen` is the gain-ratio driver |
| `COV_CAP` | 2000 |

The C++ runners execute as subprocesses over an exported copy of the scene;
they are skipped with a warning if their binary is absent. `G2O_VERIFY_JAC=1`
and `GTSAM_VERIFY_JAC=1` check each analytic Jacobian against finite
differences (verification only, never in the timed solve).

### Cross-compiling for Raspberry Pi

`.cargo/config.toml` defines two dependency-free static-musl targets, linked by
the bundled `rust-lld` -- no external cross toolchain. The C++ solvers are not
built; on the device the harness detects they are missing and runs the Rust
solvers only (arael f64/f32 and factrs; tiny-solver with `RUN_TINY=1`).

```sh
# Pi Zero / Zero W / Pi 1 (BCM2835, ARM1176 = ARMv6)
rustup target add arm-unknown-linux-musleabihf
cargo build --release --target arm-unknown-linux-musleabihf

# Pi 5 / any aarch64 board
rustup target add aarch64-unknown-linux-musl
cargo build --release --target aarch64-unknown-linux-musl
```

Copy `target/<triple>/release/loc-bench` to the device and run it there.

### SymForce

The generated factor headers are committed under `cpp/symforce_gen/`, so the
runner builds directly against a SymForce source checkout:

```sh
cmake -B cpp/build cpp -DSYMFORCE_DIR=<checkout> && cmake --build cpp/build
```

To regenerate the headers after changing a residual, run `symforce_gen.py` with
the SymForce Python toolchain on its path -- the sympy backend suffices, no
symengine build needed:

```sh
SYMFORCE_SYMBOLIC_API=sympy PYTHONPATH=<checkout>:<checkout>/gen/python \
    python symforce_gen.py cpp/symforce_gen
```
