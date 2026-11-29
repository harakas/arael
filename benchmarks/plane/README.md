# Plane SLAM benchmark

Poses on a closed loop, plane landmarks (unit normal + distance) placed along
it, noisy odometry between consecutive poses, and per-pose plane observations.
The plane representation and the observation residual follow g2o's
`slam3d_addons` plane types, and the g2o runner uses the shipped vertex and
edge; the scene is generated here. It runs on the shared
[`benchmarks/harness`](../harness) -- the same probes, timing rules, table and
core pin as the other benchmarks; [benchmarks/README.md](../README.md) lists
the variables they share and the GPU builds. What is local to this benchmark is its problem:
one scene generator, one reference cost function every system is validated
against, and a cross-checked initial cost.

## Why plane landmarks are their own benchmark

A plane landmark is a direction on S^2 plus a scalar -- 3 numbers carrying
2 rotational degrees of freedom and one distance. Every system has to pick a
chart for the direction, and they pick different ones, which is the point of
the benchmark: the same problem exercises six parameterizations of the same
manifold.

The scene keeps landmark visibility local. One anchor every 8 poses carries a
triplet of planes with spanning normals -- an inward wall 3 m outside the path,
a tilted ground patch under it, a tilted side wall 3 m inside and 1.5 m up --
each seen from a 6-pose window, so every pose sees at least three independent
orientations and no plane is global. Consecutive poses are a fixed 0.6 m apart
at every scene size, so the loop radius grows with the pose count and an index
window is also a fixed spatial window.

Poses run at 1 m height with yaw along the path, plus a small roll/pitch
wobble. That wobble is deliberate: with yaw-only poses a near-vertical normal
lands exactly on the azimuth chart's pole in the sensor frame, where the
observation Jacobian is undefined for every implementation alike.

The initial estimate is the noisy odometry chained from the first pose, so the
error accumulates around the loop and the closure is what the observations have
to pull shut. Each plane starts from the first observation of it.

Planes are mutually uncoupled, so the Hessian admits a Schur reduction. On this
scene arael's auto gate prices both routes and declines it -- the reduced
system is denser than the whole one. `PLANE_SHARED=1` switches to a degenerate
6-plane room where every pose sees every plane; there the reduced system is
fully dense, and it exists as the gate's stress case.

`ARAEL_SCHUR=force` reduces anyway, for studying the reduced system on this
model rather than solving it fastest. The path is a closed loop, so that system
carries the loop's coupling: at 60 poses it stays naturally ordered and has an
envelope to factor under, and above that it takes a fill-reducing ordering
instead, which leaves none.

## The systems

Every system optimizes the identical problem (the exported scene) and is scored
by the one `scene::scene_cost`.

| system | plane direction | pose |
|---|---|---|
| arael (f64 + f32) | `UnitVecParam` -- 2-DOF body delta on a re-centred reference chart | `TransformParam` (translation + rotation, twist delta) |
| g2o | shipped `VertexPlane` (azimuth / elevation / distance oplus) | shipped `VertexSE3` |
| Ceres | `SphereManifold<3>` + scalar block | translation + `EigenQuaternionManifold` |
| GTSAM | `Vector3` (dy, dz, c), fixed tangent chart at the initial normal | `Pose3` |
| SymForce (f64 + f32) | `V3` (dy, dz, c), same fixed chart | `Pose3` |
| factrs | `VectorVar<3>`, same fixed chart | `SE3` |

arael and factrs are Rust; the rest are C++ subprocesses over an exported copy
of the scene, skipped with a warning if their binary is absent. SymForce's
linearization is code-generated from `symforce_gen.py` and committed under
`cpp/symforce_gen/`.

## Shared cost

Every runner minimizes the same whitened residuals, so the initial costs must
agree (the parity gate; `scene_cost` in `src/scene.rs` is the independent
evaluator):

- plane observation -- g2o `Plane3D::ominus` of the predicted local plane
  against the measurement: azimuth and elevation of the measured normal in the
  frame aligning the predicted normal with e1, plus the distance difference.
  The g2o runner uses the shipped `EdgeSE3PlaneSensorCalib` for this.
- odometry -- `err_t = R_a^T (t_b - t_a) - t_m`,
  `err_r = vee((R_m^T R_a^T R_b - transpose)/2)`. A custom edge in each runner:
  the shipped g2o `EdgeSE3` uses the error-quaternion vector part instead, a
  slightly different objective.

Gauge: pose 0 fixed. factrs has no fixed variables and uses a 1e6-weight prior
instead, zero at the start point.

## Methodology

- One termination class. Every system stops when a step improves the cost
  by less than 1e-7, absolute or relative (`PLANE_TOL`). Tighter than the
  sibling benchmarks because these costs are large: 1e-5 relative at a cost of
  12000 stops once a step gains less than 0.12, short of the 5 cm agreement
  gate.
- A separate class for single precision, 1e-5 (`PLANE_TOL_F32`). f32
  epsilon is 1.2e-7, so the f64 class sits below the noise floor and a solver
  asked to chase it spends its iterations on steps that cannot register.
- Problem-appropriate initial damping for every LM, as on the sibling
  benchmarks: arael 1e-8, Ceres trust region 1e7, g2o 2e-3, SymForce 3e-3. Each
  is the value that clears the first iteration on the long loops and changes
  nothing below 300 poses. factrs keeps its default -- its `LevenMarquardt`
  hard-codes the initial lambda with no parameter to set.

## What is measured

One iteration (full-iter, the second iteration of the full solve) is the number
that compares across systems; [benchmarks/README.md](../README.md#reading-a-table)
explains it and the other columns.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/harakas/arael/master/benchmarks/charts/v0.10.0/plane-setup-dark.svg">
  <img alt="2x2 bar charts, one per scene size: each system's bar is split into one complete iteration and the setup it pays once" src="../charts/v0.10.0/plane-setup-light.svg">
</picture>

Setup drawn alongside the iteration it is paid in: solid is one complete
iteration, faded is the setup, and together they are the first iteration. Setup
is what a system does once and reuses -- assembly structure, fill-reducing
ordering, symbolic factorization -- so on a solve of five iterations it is a
fifth of the bill, and on a long-running estimator it rounds to nothing.

## Results (2026-11-29, Apple M4 Pro, single core enforced by the harness, 128 interleaved rounds; 64 at 900 poses)

full-norm is relative to `arael LM f64`. All eight rows reach the common optimum at all four sizes.

### 60 poses (24 planes, 59 odometry pairs, 312 observations, 426 parameters)

| system          | total ms |  iters | ms/iter | full-iter | +-% | full-norm | 1st-iter ms | peak MB | final cost |
|-----------------|---------:|-------:|--------:|----------:|----:|----------:|------------:|--------:|-----------:|
| arael LM f32    |     0.59 |   4(4) |    0.15 |      0.10 | 0.5 |     0.863 |        0.35 |     5.1 |   866.5574 |
| arael LM f64    |     0.87 |   6(6) |    0.14 |      0.11 | 0.5 |     1.000 |        0.36 |     4.9 |   866.5573 |
| symforce LM f32 |     1.48 |   4(4) |    0.37 |      0.23 | 0.6 |     2.035 |        0.89 |     7.8 |   866.5574 |
| symforce LM f64 |     2.01 |   6(6) |    0.33 |      0.24 | 0.6 |     2.143 |        0.90 |     8.2 |   866.5573 |
| ceres LM        |     2.84 |   6(6) |    0.47 |      0.47 | 0.3 |     4.187 |        0.94 |     9.7 |   866.5573 |
| gtsam LM        |     3.55 |   6(6) |    0.59 |      0.62 | 0.2 |     5.535 |        0.68 |     8.7 |   866.5573 |
| factrs LM       |     4.73 |   6(6) |    0.79 |      0.81 | 0.2 |     7.293 |        1.19 |     5.9 |   866.5573 |
| g2o LM          |     6.43 |   6(6) |    1.07 |      1.11 | 0.2 |     9.974 |        1.19 |     6.0 |   866.5573 |

### 120 poses (45 planes, 119 odometry pairs, 585 observations, 849 parameters)

| system          | total ms |  iters | ms/iter | full-iter | +-% | full-norm | 1st-iter ms | peak MB | final cost |
|-----------------|---------:|-------:|--------:|----------:|----:|----------:|------------:|--------:|-----------:|
| arael LM f32    |     1.41 |   4(4) |    0.35 |      0.19 | 0.4 |     0.862 |        0.93 |     5.4 |  1630.3924 |
| arael LM f64    |     1.72 |   5(5) |    0.34 |      0.22 | 0.4 |     1.000 |        0.96 |     5.3 |  1630.3923 |
| symforce LM f32 |     2.96 |   4(4) |    0.74 |      0.43 | 0.2 |     1.972 |        1.76 |     9.7 |  1630.3924 |
| symforce LM f64 |     3.49 |   5(5) |    0.70 |      0.46 | 0.2 |     2.073 |        1.80 |    10.0 |  1630.3923 |
| ceres LM        |     4.87 |   5(5) |    0.97 |      0.91 | 0.3 |     4.163 |        1.86 |    10.6 |  1630.3924 |
| gtsam LM        |     5.84 |   5(5) |    1.17 |      1.20 | 0.2 |     5.479 |        1.32 |     9.5 |  1630.3923 |
| factrs LM       |     7.83 |   5(5) |    1.57 |      1.53 | 0.2 |     6.952 |        2.44 |     7.6 |  1630.3923 |
| g2o LM          |    10.33 |   5(5) |    2.07 |      2.12 | 0.2 |     9.652 |        2.29 |     6.9 |  1630.3923 |

### 300 poses (114 planes, 299 odometry pairs, 1482 observations, 2136 parameters)

| system          | total ms |  iters | ms/iter | full-iter | +-% | full-norm | 1st-iter ms | peak MB | final cost |
|-----------------|---------:|-------:|--------:|----------:|----:|----------:|------------:|--------:|-----------:|
| arael LM f32    |     3.60 |   4(4) |    0.90 |      0.48 | 0.1 |     0.859 |        2.38 |     6.6 |  4046.0552 |
| arael LM f64    |     4.51 |   5(5) |    0.90 |      0.56 | 0.2 |     1.000 |        2.48 |     7.0 |  4046.0548 |
| symforce LM f32 |     7.87 |   4(4) |    1.97 |      1.12 | 0.2 |     1.999 |        4.74 |    15.5 |  4046.0552 |
| symforce LM f64 |     9.23 |   5(5) |    1.85 |      1.18 | 0.2 |     2.100 |        4.85 |    16.7 |  4046.0548 |
| ceres LM        |    12.42 |   5(5) |    2.48 |      2.35 | 0.3 |     4.189 |        4.90 |    13.4 |  4046.0551 |
| gtsam LM        |    15.29 |   5(5) |    3.06 |      3.12 | 0.1 |     5.560 |        3.40 |    11.9 |  4046.0548 |
| factrs LM       |    19.76 |   5(5) |    3.95 |      3.43 | 0.2 |     6.122 |        6.54 |    14.0 |  4046.0548 |
| g2o LM          |    26.62 |   5(5) |    5.32 |      5.40 | 0.2 |     9.646 |        5.87 |     9.6 |  4046.0548 |

### 900 poses (339 planes, 899 odometry pairs, 4407 observations, 6411 parameters)

| system          | total ms |  iters | ms/iter | full-iter | +-% | full-norm | 1st-iter ms | peak MB | final cost |
|-----------------|---------:|-------:|--------:|----------:|----:|----------:|------------:|--------:|-----------:|
| arael LM f32\*  |    16.99 |   8(8) |    2.12 |      1.46 | 0.1 |     0.858 |        7.33 |    11.8 | 12202.9133 |
| arael LM f64    |    15.63 |   6(6) |    2.61 |      1.70 | 0.1 |     1.000 |        7.60 |    12.3 | 12202.8496 |
| symforce LM f32 |    35.52 |   7(7) |    5.07 |      3.52 | 0.3 |     2.075 |       15.46 |    31.3 | 12202.8497 |
| symforce LM f64 |    37.59 |   7(7) |    5.37 |      3.70 | 0.2 |     2.179 |       16.38 |    38.9 | 12202.8495 |
| ceres LM        |    83.99 | 11(12) |    7.00 |      7.10 | 0.3 |     4.188 |       15.09 |    22.7 | 12202.8497 |
| g2o LM          |   138.50 |  8(12) |   11.54 |     16.15 | 0.2 |     9.522 |       17.64 |    18.8 | 12202.8496 |
| gtsam LM        |   102.22 |   6(6) |   17.04 |         - |   - |         - |           - |    20.4 | 12202.8496 |
| factrs LM       |    80.17 |   6(8) |   10.02 |         - |   - |         - |           - |    32.6 | 12202.8496 |

\* arael f32 passes the cost gate but sits 0.32 m from the f64 solution,
outside the 5 cm geometric gate -- the single-precision floor on this scene.
The harness marks the row and counts it against the looser f32 gate.

Two rows have neither a 1st-iter nor a full-iter at this size, which the
smaller scenes do not show. factrs rejects a step inside its first iteration,
and its hard-coded initial lambda leaves no way to tune it away. GTSAM retries
inside its first iteration as well.

## The chart

`make_chart.py` (stdlib only) writes `plane-setup-{light,dark}.svg` into
`../charts/v<version>/`. Its `PANELS` table holds full-iter and 1st-iter per
system; after re-running the benchmark, update it from the results above and
re-run the script.

## Running

```sh
cmake -B cpp/build cpp && cmake --build cpp/build   # Ceres, g2o, GTSAM
# g2o needs libg2o-dev + cholmod; GTSAM needs libgtsam-dev (+ libtbb-dev)
# add -DSYMFORCE_DIR=/path/to/symforce for the SymForce runner -- a checkout
#   that has been BUILT, since its libraries are read from build/temp.*,
#   with ../cpp/symforce_iteration_times.patch applied before the build
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1     # before load, see ../README.md
ROUNDS=10 cargo run --release                       # 64 poses (default)
PLANE_POSES=900 ROUNDS=64 cargo run --release       # largest tier
PLANE_SHARED=1 cargo run --release                  # degenerate 6-plane room
VERBOSE=1 cargo run --release                       # arael per-iteration trace
```

On a GPU ([benchmarks/README.md](../README.md#on-a-gpu) has the other
runtimes); both arael rows take it:

```sh
ARAEL_GPU=cuda PLANE_POSES=900 cargo run --release --features gpu-cuda
```

The run prints all of its settings in a header, so a pasted result carries what
produced it. The variables of plane alone, and plane's values of the shared
ones:

| env | effect |
|-----|--------|
| `PLANE_POSES` | scene size (64 default; planes and observations scale with it) |
| `PLANE_SHARED` | set: the degenerate 6-plane room instead of local landmarks |
| `PLANE_OPEN` | set: an open half-turn arc instead of the closed loop |
| `PLANE_TOL`, `PLANE_TOL_F32` | the termination class, f64 and f32 |
| `CERES_RADIUS0`, `G2O_LAMBDA_INIT`, `SYMFORCE_LAMBDA0` | initial damping of the other systems |
| `ROUNDS` | 3 |
| `ARAEL_LAMBDA0` | 1e-8 |
| `DRIVER` | `nielsen`; `fixed` is the ladder |
| `ARAEL_SCHUR` | `auto` (declines here); `force` marginalizes the planes anyway |
| `ARAEL_ENVELOPE` | `auto`; needs `ARAEL_SCHUR=force` to bite |

### SymForce

The generated factor headers are committed under `cpp/symforce_gen/`, so the
runner builds directly against a SymForce source checkout. To regenerate them
after changing a residual:

```sh
SYMFORCE_SYMBOLIC_API=sympy PYTHONPATH=<checkout>:<checkout>/gen/python \
    python symforce_gen.py cpp/symforce_gen
```
