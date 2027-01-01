# Bundle-adjustment benchmark: arael vs Ceres vs g2o (BAL)

Bundle adjustment on the [BAL](https://grail.cs.washington.edu/projects/bal/)
(Bundle Adjustment in the Large) datasets -- the standard BA solver
benchmark -- comparing arael against [Ceres](http://ceres-solver.org)
on Ceres's home turf (BAL is the problem family Ceres's examples,
defaults, and Schur solvers were built around) and
[g2o](https://github.com/RainerKuemmerle/g2o) in its own bal_example
configuration: flat 9-parameter camera vertices, point vertices
marginalized so g2o performs its Schur elimination (its sparse-BA
heritage), CHOLMOD on the reduced camera system, the residual
autodiffed with g2o's bundled AD. With unit information g2o's chi2 IS
the reference cost, asserted at the initial estimate like the others.
A second g2o row solves that reduced system with block-Jacobi
preconditioned conjugate gradient instead of factorizing it -- the
configuration Ceres calls `iterative_schur`. `BAL_PCG_ITERS` and
`BAL_PCG_TOLS` make one row per inner-solve setting. With a Ceres built
with CUDA, `ceres sparse_schur cuda` factors the reduced camera system on
the GPU ([Ceres with CUDA](../README.md#ceres-with-cuda)). With cuNLS, two
`cunls` rows run the whole solve on the GPU ([cuNLS](../README.md#cunls)).

It runs on the shared [benchmarks/harness](../harness) -- the same probes,
timing rules, table and core pin as the other benchmarks;
[benchmarks/README.md](../README.md) lists the variables they share and the
GPU builds. What is local to this benchmark is its problem: the BAL loader,
the one reference cost function every system's final parameters are scored
by, the initial cost ASSERTED against it on every run, and a validation gate
that has to cope with a 7-DOF gauge.

## Problem

BAL problems are the post-front-end refinement step of
structure-from-motion: given an initial reconstruction (3D points,
camera poses, per-camera intrinsics -- internet photos, so `f, k1, k2`
are per-image unknowns), minimize total squared reprojection error.
The residual is the Snavely convention: `X_cam = R X + t`, perspective
divide with negative z, radial distortion `1 + k1 r^2 + k2 r^4`, scale
by `f`; unit pixel weights, no robust loss, no gauge prior (the 7-DOF
gauge is left to LM damping, as Ceres runs these problems).

- Camera: 9 parameters. arael parameterizes the rotation with
  `EulerAngleParam` (delta composed with a re-centered reference,
  initialized from the file's Rodrigues vector); Ceres runs its own
  example's plain axis-angle block. The parameterization is
  solver-internal; the cost is defined on the rotation itself, and a
  unit test pins arael's symbolic residual to the reference cost on the
  real dataset to 1e-9 relative.
- Point: 3 parameters, `CrossBlock<Camera, Point>` per observation.

## Validation

A row converges when BOTH its reference cost is within 1% of the best
AND its similarity-aligned (rotation + translation + scale: the BA
gauge) camera-center RMSE is under 5e-3 of the scene extent. Landmark
positions are deliberately NOT the geometric gate: BAL scenes contain
weakly-observed points (two rays at tiny parallax) that slide along
their rays almost cost-free -- converged solutions with costs within
0.004% of each other differ by 3-8% in all-points RMSE. Camera centers
are constrained by hundreds of residuals each; the 5e-3 threshold sits
above the measured scatter of genuinely converged solutions (up to
~1.3e-3 between stops agreeing in cost to 0.13% -- the valley is that
flat) and below measured non-converged plateaus (5.8e-3 and beyond,
which fail the cost gate too).

## Damping

arael runs the gain-ratio `NielsenLambdaDriver` here, not the fixed-multiplier
ladder the pose-graph benchmarks use (`DRIVER=fixed` selects that one).

The initial damping is per dataset, and per system: each is tuned so that the
system's first two iterations are single accepted steps. That is what the
per-iteration measurement needs -- full-iter is the second iteration of the full
solve, and a rejected step in either of them makes it unreportable. `BAL_LAMBDAS`
sweeps the values (see Running).

| dataset | arael `ARAEL_LAMBDA0` | Ceres `CERES_RADIUS0` |
|---|---|---|
| Ladybug-49 | 5e-5 | 1e4 (Ceres's own default) |
| Ladybug-138 | 1e-3 | 1e2 |
| Ladybug-372 | 1e-4 | 1e4, `iterative_schur` 1e2 |
| Ladybug-1723, -1723-clean | 1e-1 | 1e1 |

g2o runs its auto lambda heuristic, which scales the initial damping to each
problem and already lands both steps (`G2O_LAMBDA_INIT` overrides it).

## What is measured

One iteration (full-iter, the second iteration of the full solve) is the number
that compares across systems;\* [benchmarks/README.md](../README.md#reading-a-table)
explains it and the other columns.

\* The starred rows solve the step equation with a conjugate-gradient method
rather than by factorization, so their iterations cannot be compared one on one
with the others': the work per iteration moves with the damping and with how
many CG steps the tolerance needs. Ceres's `iterative_schur`, arael's
`schur-cg-implicit` and g2o's `pcg` never form the reduced camera system at all,
only multiply by it, which is what makes their memory the lowest in the field.

The four arael routes are the full-system sparse solve (`sparse`), the
Schur-complement solve (`schur`: points marginalized on every damped solve, only
the camera system factorized), and two that reduce the same way but solve the
camera system by conjugate gradients instead of factorizing it -- `schur-cg`
forming the reduced system, `schur-cg-implicit` never forming it. The two direct
routes reach the same optimum by construction, so the rows compare linear solvers
directly; the CG routes stop when their tolerance says so, which is why they can
land on a slightly different cost.

## Results (2026-12-31, Apple M4 Pro, single core enforced by the harness; 8 interleaved rounds at Ladybug-49, 4 at 138 and 372)

full-norm is relative to `arael LM f64 schur`, the route arael's policy picks
here. A run also prints two columns of its own, not in the tables below:

| column | meaning |
|--------|---------|
| px p50/p95 | the median and the 95th-percentile reprojection error of the result, in pixels: what the reconstruction is worth, where the cost's low digits say little. |
| cam-rmse | similarity-aligned relative camera-centre RMSE against the lowest-cost row (the validation distance). |

### Ladybug-49 (23769 parameters)

| system                           | total ms |   iters | ms/iter | full-iter | +-% | full-norm | 1st-iter ms | peak MB |  final cost |
|----------------------------------|---------:|--------:|--------:|----------:|----:|----------:|------------:|--------:|------------:|
| arael LM f64 sparse              |   303.63 |  21(21) |   14.46 |     14.05 | 0.5 |     1.457 |       27.78 |    37.9 |  26689.2948 |
| arael LM f32 sparse              |   249.47 |  19(22) |   11.34 |     11.24 | 0.3 |     1.165 |       24.46 |    25.4 |  26690.4550 |
| arael LM f64 schur               |   201.63 |  21(21) |    9.60 |      9.64 | 0.5 |     1.000 |       11.64 |    30.0 |  26689.2948 |
| arael LM f32 schur               |   160.54 |  18(21) |    7.64 |      8.00 | 0.5 |     0.830 |        9.91 |    21.0 |  26690.8288 |
| arael LM f64 schur-cg\*          |   214.67 |  22(22) |    9.76 |         - |   - |         - |       11.18 |    28.1 |  26689.2782 |
| arael LM f32 schur-cg\*          |   172.84 |  21(21) |    8.23 |         - |   - |         - |        9.70 |    19.9 |  26689.2646 |
| arael LM f64 schur-cg-implicit\* |   494.08 |  22(22) |   22.46 |         - |   - |         - |       14.41 |    27.5 |  26689.2782 |
| arael LM f32 schur-cg-implicit\* |   417.24 |  21(21) |   19.87 |         - |   - |         - |       13.03 |    19.3 |  26689.4931 |
| ceres dense_schur                |   459.98 |  22(22) |   20.91 |     20.46 | 0.3 |     2.121 |       40.50 |    38.4 |  26689.7174 |
| ceres sparse_schur               |   493.35 |  22(22) |   22.42 |     21.88 | 0.9 |     2.269 |       52.18 |    41.6 |  26689.7174 |
| ceres iterative_schur\*          |   681.35 |  24(24) |   28.39 |         - |   - |         - |       41.48 |    37.0 |  26689.5841 |
| g2o LM (schur)                   |  1008.54 |  42(58) |   17.39 |     20.58 | 0.2 |     2.134 |       34.92 |    45.4 |  26714.5561 |
| g2o LM (pcg)\*                   |  1355.92 |  46(70) |   19.37 |         - |   - |         - |       33.33 |    40.2 |  26735.3208 |

### Ladybug-138 (60876 parameters)

| system                           | total ms |   iters | ms/iter | full-iter | +-% | full-norm | 1st-iter ms | peak MB |  final cost |
|----------------------------------|---------:|--------:|--------:|----------:|----:|----------:|------------:|--------:|------------:|
| arael LM f64 sparse              |  1242.08 |  21(24) |   51.75 |     50.37 | 0.4 |     1.419 |       98.32 |    99.3 | 119055.9244 |
| arael LM f32 sparse              |   926.83 |  21(24) |   38.62 |     38.01 | 0.2 |     1.071 |       79.38 |    62.2 | 119055.0409 |
| arael LM f64 schur               |   833.70 |  21(24) |   34.74 |     35.49 | 0.4 |     1.000 |       41.35 |    78.6 | 119055.9244 |
| arael LM f32 schur               |   633.01 |  21(24) |   26.38 |     27.21 | 0.1 |     0.767 |       32.71 |    50.6 | 119054.7702 |
| arael LM f64 schur-cg\*          |   791.83 |  21(25) |   31.67 |         - |   - |         - |       34.30 |    69.8 | 118752.9363 |
| arael LM f32 schur-cg\*          |   646.71 |  21(25) |   25.87 |         - |   - |         - |       28.89 |    46.2 | 118751.8846 |
| arael LM f64 schur-cg-implicit\* |  1636.99 |  21(25) |   65.48 |         - |   - |         - |       37.58 |    66.4 | 118752.9332 |
| arael LM f32 schur-cg-implicit\* |  1548.72 |  23(27) |   57.36 |         - |   - |         - |       34.18 |    44.5 | 118751.8192 |
| ceres dense_schur                |  1873.28 |  23(24) |   78.05 |     78.32 | 1.2 |     2.207 |      142.12 |    98.0 | 119056.6359 |
| ceres sparse_schur               |  1699.05 |  23(24) |   70.79 |     69.36 | 0.7 |     1.955 |      167.79 |   105.7 | 119056.6359 |
| ceres iterative_schur\*          |  2482.33 |  23(27) |   91.94 |         - |   - |         - |      113.22 |    85.3 | 118753.5023 |
| g2o LM (schur)                   |  3517.48 |  40(59) |   59.62 |     70.55 | 0.8 |     1.988 |      123.00 |   120.5 | 118904.3429 |
| g2o LM (pcg)\*                   | 10000.52 | 64(104) |   96.16 |         - |   - |         - |      111.02 |    97.9 | 118835.8811 |

### Ladybug-372 (145617 parameters)

| system                           | total ms |   iters | ms/iter | full-iter | +-% | full-norm | 1st-iter ms | peak MB |  final cost |
|----------------------------------|---------:|--------:|--------:|----------:|----:|----------:|------------:|--------:|------------:|
| arael LM f64 sparse              |  4000.00 |  10(19) |  210.53 |    211.15 | 0.2 |     1.198 |      330.30 |   263.2 | 225431.3936 |
| arael LM f32 sparse              |  2546.50 |  10(18) |  141.47 |    141.86 | 0.1 |     0.805 |      248.20 |   156.9 | 225431.6925 |
| arael LM f64 schur               |  3263.09 |  10(19) |  171.74 |    176.29 | 0.3 |     1.000 |      207.61 |   229.7 | 225431.3936 |
| arael LM f32 schur               |  1982.58 |  10(18) |  110.14 |    115.16 | 0.2 |     0.653 |      139.05 |   140.9 | 225431.9742 |
| arael LM f64 schur-cg\*          |  1484.41 |   9(16) |   92.78 |         - |   - |         - |       99.27 |   172.0 | 225347.2179 |
| arael LM f32 schur-cg\*          |  1257.91 |  10(18) |   69.88 |         - |   - |         - |       78.43 |   110.8 | 225350.0189 |
| arael LM f64 schur-cg-implicit\* |  2487.59 |   9(16) |  155.47 |         - |   - |         - |       95.47 |   154.9 | 225347.2179 |
| arael LM f32 schur-cg-implicit\* |  1794.02 |   8(14) |  128.14 |         - |   - |         - |       81.27 |   102.3 | 225364.3398 |
| ceres dense_schur                |  7437.98 |  10(17) |  437.53 |    456.99 | 0.2 |     2.592 |      656.18 |   285.6 | 225447.1709 |
| ceres sparse_schur               |  4327.55 |  10(17) |  254.56 |    267.01 | 0.3 |     1.515 |      568.43 |   287.4 | 225447.1709 |
| ceres iterative_schur\*          |  2286.55 |  13(17) |  134.50 |         - |   - |         - |      317.01 |   192.1 | 225696.1695 |
| g2o LM (schur)                   |  9234.94 |  28(35) |  263.86 |    278.08 | 0.3 |     1.577 |      431.87 |   358.0 | 226586.4232 |
| g2o LM (pcg)\*                   |  7949.40 |  28(35) |  227.13 |         - |   - |         - |      288.02 |   236.4 | 226586.6244 |

All thirteen rows validate on all three datasets.

### Ladybug-1723-clean (485k parameters, exploratory: `BAL_ONLY=1723-clean`, one round)

The raw Ladybug-1723 carries observations no solver can use: 199 points behind
the camera and fourteen on the optical centre (`pc.z` down to 3.65e-9), where
the perspective divide is 0/0. f64 absorbs them; f32 turns them into a NaN on
the Hessian diagonal and stops at iteration 0. `clean_bal.py` drops them and
renumbers, giving the 1722-camera problem measured here; every runner is
pointed at the same cleaned file. (`BAL_GUARD_Z=1e-2` lets the arael rows,
f32 included, run the raw file; see the note under the table.)

Not a ranking. With the damping in the Damping section the iterations are
measurable, but no system reaches the shared 1e-5 tolerances here. They stop on
different plateaus of a long descent, 765440 to 779612, a 1.9% spread. The
dataset is excluded from the default suite until it has a termination criterion
the systems can share. `full-iter` is the only column here that means what it
means elsewhere; `total ms`, `iters` and `final cost` are each reporting a
different, arbitrary stopping point. One round, so the table has no `+-%`.

| system                           |  total ms |    iters | ms/iter | full-iter | full-norm | 1st-iter ms | peak MB |  final cost |
|----------------------------------|----------:|---------:|--------:|----------:|----------:|------------:|--------:|------------:|
| arael LM f64 sparse              |  70725.57 |   18(27) | 2619.47 |   2617.74 |     1.477 |     3088.25 |  1153.8 | 771218.8250 |
| arael LM f32 sparse              |  49685.96 |   26(33) | 1505.64 |   1504.01 |     0.849 |     1856.35 |   666.3 | 768701.0744 |
| arael LM f64 schur               |  47614.93 |   18(27) | 1763.52 |   1771.99 |     1.000 |     1905.85 |   903.0 | 771218.8250 |
| arael LM f32 schur               |  35168.12 |   27(34) | 1034.36 |   1031.87 |     0.582 |     1122.12 |   515.1 | 768707.2797 |
| arael LM f64 schur-cg\*          |   8505.28 |   23(32) |  265.79 |         - |         - |      359.57 |   582.0 | 765600.3130 |
| arael LM f32 schur-cg\*          |   5932.20 |   19(28) |  211.86 |         - |         - |      285.52 |   367.5 | 768656.6442 |
| arael LM f64 schur-cg-implicit\* |   6628.54 |   23(32) |  207.14 |         - |         - |      295.90 |   508.1 | 765600.3130 |
| arael LM f32 schur-cg-implicit\* |   4774.29 |   17(25) |  190.97 |         - |         - |      258.14 |   330.6 | 768689.8098 |
| ceres sparse_schur               |  75555.85 |   18(26) | 2905.99 |   2916.82 |     1.646 |     4127.30 |  1244.1 | 765439.5587 |
| ceres iterative_schur\*          |   9108.06 |   19(25) |  364.32 |         - |         - |     1166.98 |   619.0 | 769150.2812 |
| g2o LM (schur)                   | 382582.25 |  92(142) | 2694.24 |   2309.20 |     1.303 |     2926.32 |  1539.8 | 779611.7031 |
| g2o LM (pcg)\*                   | 183967.16 | 100(158) | 1164.35 |         - |         - |     1107.15 |   789.9 | 771546.7358 |

10/12 at the common optimum, anchored by two external systems. The two that
miss are the g2o rows, whose camera centres land 6.9e-3 out against a 5e-3
gate -- the plateaus are close in cost and further apart in geometry. g2o
`schur` also stops 1.9% above the plateau, outside the 1% cost gate.

Conjugate gradients is the whole story at this size. The ratios below are in
ms/iter, the column the inexact rows are read on, taken on both sides.

Arael's `schur-cg` iterates 6.6x cheaper than its own factorized Schur route
(266 vs 1764 ms) and `schur-cg-implicit`, which never forms the reduced camera
system at all, 8.5x cheaper (207 ms) on 508 MB against 903. Both reach a lower
cost than either direct route. The crossover is visible across the suite --
against arael's factorized Schur route, `schur-cg` costs the same at
Ladybug-49, 1.1x less at 138, 1.9x less at 372 and 6.6x less here;
`schur-cg-implicit` is 2.3x more expensive at 49 and only overtakes at 372.
Forming the reduced system is worth it until it isn't, and the implicit route
is for when it isn't.

Ceres's `iterative_schur` shows the same crossover from the other side: 3.0x
more expensive than arael's factorized Schur route at Ladybug-49, 2.6x at 138,
then 1.3x cheaper at 372 and 4.8x cheaper here -- but 1.4x more expensive than
arael's own CG route on this dataset, and 1.8x more than the implicit one.

The factorized Schur route still beats the full sparse solve (1772 vs 2618 ms),
on the largest reduced system in the suite -- 15,498 parameters.

arael's f32 rows stop on the plateau with the f64 rows, at 768657 to 768707.
What gets them there is the `with_wide` scope around each residual, which
computes its value in f64: without it the four rows stopped at 4.32-4.54M on
this file, 2.5-2.6 px of reprojection RMS against 1.06 px. The other limit
on an f32 model is the near-plane observations the cleaning leaves in (274
within 0.001 of depth at the optimum; `f32_floor` measures both), and the raw
Ladybug-1723 still stops it at iteration 0. `BAL_GUARD_Z=1e-2` drops those
observations: with it the f32 rows run the raw file too and reach the f64 rows'
optimum on both (2026-10-31, one round): f64 schur 764716.85 against f32 schur
764488.89 and f32 sparse 764631.65 on the cleaned file, 764676.53 against
764717.02 and 764736.38 on the raw one, the percentiles 0.535/2.227 and
0.535/2.232 on every row.

The four tables above, drawn as one iteration plus the setup it pays once,
one cell per dataset:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/harakas/arael/master/benchmarks/charts/v0.11.1/bal-dark.svg">
  <img alt="2x2 bar charts of bundle-adjustment solve time on the four Ladybug datasets: each system's bar split into one complete iteration and the setup it pays once" src="../charts/v0.11.1/bal-light.svg">
</picture>

`../make_bal_chart.py` (stdlib only) writes this 2x2 (`bal-*.svg`), one cell
per results table, every row with a full-iter a bar -- BAL compares linear
solvers, so arael's two direct routes, Ceres's two and g2o's one each get one.
The inexact rows have no full-iter and are left out. After re-running the
benchmark, update the `PANELS` data (full-iter and 1st-iter per row) and re-run
it. The threads chart (`../charts/v<version>/threads-*.svg`, from
`../make_threads_chart.py`) takes its bundle panel from the Ladybug-372
`full-iter` column at 1, 2, 4 and 8 threads the same way, and its GPU bars
from the arael rows of a run with `ARAEL_GPU` at 8 threads; the script lists
the commands.

## The Schur reduction, and its ordering

Marginalizing the points is automatic. arael's sparse backend defaults to
`SchurPolicy::Auto`: it finds the eliminable blocks in the model's coupling graph
and decides for itself, declining the reduction when the reduced factor would hold
relatively more fill than the full one. It takes the reduction on all four BAL
datasets, and on the two largest the fill check runs and passes with room to spare
(0.51 on Ladybug-372, 0.55 on Ladybug-1723, against a decline threshold of 0.8).
The two arael rows in the tables exist because the benchmark OVERRIDES that policy
in both directions -- `Never` for the `sparse` rows, `Force` for the `schur` ones
(`ARAEL_SCHUR` sets the `schur` rows' policy) -- so that it measures the two
routes rather than the policy's verdict about them.

The order S is factorized in is arael's own choice (`SolveOrdering::Auto`),
made from the number of flops of the factor: approximate minimum degree (AMD)
on Ladybug-372, nested dissection on Ladybug-1723. `ARAEL_ORDERING` names one
instead: `amd`, `nd` or `natural`.

The Schur route has the cheaper iteration on every dataset in the suite,
including the 1723-clean exploratory one (1772 ms against the full system's
2618). `schur_stats` reports S's size, density, fill and the split between
forming it and factorizing it, per dataset. It orders S with faer's AMD, which
leaves the cameras with the most neighbours unordered, so its factorization
times on the large datasets are longer than the benchmark's.

## Covariance recovery (2026-08-06, Apple M4 Pro, single core)

Parameter covariance at the solution, `Sigma = 2 H^-1`, recovered without
inverting `H`. Intrinsics are held (known calibration), so a camera marginal is
its 6-DOF pose; the gauge is fixed by holding cameras 0 and 1. Three arael methods,
and the cost of scaling from one marginal to all of them:

- `PerQuery` factors `H` once, then solves for each queried block -- cheap for
  a few, linear in the count.
- `AllMarginals` runs one bulk selected inverse over the factor: every camera
  AND point marginal at once, at a cost that does not grow with how many you read.
- Ceres (`SPARSE_QR`) and g2o (`computeMarginals`) recover the same
  marginals for comparison. arael and Ceres build cold (assemble + factor +
  query); g2o reuses the factor from the solve it just ran (warm). On
  Ladybug-372 g2o's std devs come out smaller across every component: it
  recovers them from its own solved state, which on that dataset stops 0.5%
  higher in cost (226586 against 225431).

BAL is rank-deficient at the solution (weakly triangulated point depths), which
Ceres's QR does not invert without a small anchoring prior on the points; arael
and g2o (Cholesky) factor through it and need none. g2o marginalizes the points,
so it recovers camera poses only.

arael orders by minimum degree here (`ARAEL_COV_ORDERING=amd`, the default in this
benchmark). A BAL block graph is mostly 3-DOF points -- 47423 of them at
Ladybug-372 -- and minimum degree wins the flop pricing on all three datasets,
so `auto` would build a second symbolic analysis to reach the same answer.

Time to recover N marginals from the solved state, median ms (reps). `all` is
every free camera / every point; `-` a count a method does not cover; `*` a cell
past the 120 s cap (`COV_CELL_CAP_S`).

Camera pose (6-DOF):

| method | 1 | 2 | 8 | 32 | all |
|--------|--:|--:|--:|--:|--:|
| Ladybug-49 (all=47) | | | | | |
| arael PerQuery | 25.7 (195) | 28.0 (179) | 41.3 (121) | 94.4 (53) | 127.1 (40) |
| arael AllMarginals | - | - | - | - | 74.6 (67) |
| Ceres SPARSE_QR | 277.7 (18) | 280.6 (18) | 297.2 (17) | 358.1 (14) | 397.5 (13) |
| g2o computeMarginals | 12.3 (200) | 12.3 (200) | 18.7 (200) | 20.8 (200) | 21.4 (200) |
| Ladybug-138 (all=136) | | | | | |
| arael PerQuery | 87.0 (58) | 93.4 (54) | 130.8 (39) | 278.0 (18) | 918.3 (6) |
| arael AllMarginals | - | - | - | - | 338.7 (15) |
| Ceres SPARSE_QR | 1744.8 (3) | 1751.8 (3) | 1804.3 (3) | 2016.2 (3) | 2919.5 (2) |
| g2o computeMarginals | 17.1 (200) | 55.2 (91) | 287.0 (18) | 307.9 (17) | 289.8 (18) |
| Ladybug-372 (all=370) | | | | | |
| arael PerQuery | 258.0 (20) | 274.2 (19) | 373.1 (14) | 767.1 (7) | 6321.6 (1) |
| arael AllMarginals | - | - | - | - | 1468.3 (4) |
| Ceres SPARSE_QR | 15203.0 (1) | 14840.1 (1) | 14972.7 (1) | 15671.0 (1) | * |
| g2o computeMarginals | 344.0 (16) | 3485.8 (2) | 3553.1 (2) | 7212.0 (1) | 6915.6 (1) |

Point (3-DOF). `AllMarginals` is the same bulk pass as above (it returns cameras
and points together):

| method | 1 | 2 | 8 | 32 | all |
|--------|--:|--:|--:|--:|--:|
| Ladybug-49 (all=7776) | | | | | |
| arael PerQuery | 25.3 (198) | 26.9 (186) | 35.8 (139) | 70.5 (71) | 11051.7 (1) |
| arael AllMarginals | - | - | - | - | 74.6 (67) |
| Ceres SPARSE_QR | 279.1 (18) | 281.7 (18) | 293.8 (18) | 343.0 (15) | 16049.7 (1) |
| Ladybug-138 (all=19878) | | | | | |
| arael PerQuery | 85.2 (59) | 89.4 (56) | 113.2 (45) | 207.1 (25) | * |
| arael AllMarginals | - | - | - | - | 338.7 (15) |
| Ceres SPARSE_QR | 1741.3 (3) | 1748.0 (3) | 1785.5 (3) | 1940.5 (3) | * |
| Ladybug-372 (all=47423) | | | | | |
| arael PerQuery | 251.2 (20) | 261.8 (20) | 324.8 (16) | 575.6 (9) | * |
| arael AllMarginals | - | - | - | - | 1468.3 (4) |
| Ceres SPARSE_QR | 14789.5 (1) | 14775.4 (1) | 14905.3 (1) | 15376.9 (1) | * |

`BENCH_COV=1 cargo run --release` reproduces this (`COV_BUDGET_S` the per-cell
budget, `COV_CELL_CAP_S` the cap).

## Running

```sh
./fetch_datasets.sh                                  # Ladybug-49, also in the repository
# Ladybug-138, -372 and -1723: problem-<n>-<points>-pre.txt.bz2 from
#   https://grail.cs.washington.edu/projects/bal/data/ladybug/, bunzip2 into datasets/
cmake -B cpp/build cpp && cmake --build cpp/build    # Ceres, g2o (+ cholmod)
./run_here.sh                                        # rebuild, then the four tables above
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1      # before load; see ../README.md
ROUNDS=5 cargo run --release
BAL_ONLY=1723-clean cargo run --release              # the exploratory dataset
BENCH_COV=1 cargo run --release                      # covariance recovery (above)
cargo run -r --bin schur_stats                       # S's size, density, cost split
cargo run -r --bin f32_floor datasets/problem-372-47423-pre.txt 1e-4   # where f32 loses (below)
cargo run -r --bin wide_cost datasets/problem-49-7776-pre.txt         # the with_wide scope in f64 against df32 (below)
```

On a GPU ([benchmarks/README.md](../README.md#on-a-gpu) has the other
runtimes):

```sh
ARAEL_GPU=cuda BAL_ONLY=372 cargo run --release --features gpu-cuda
```

The `sparse`, `schur` and `schur-cg` rows take the GPU; the
`schur-cg-implicit` and `cholmod-gpl` rows run on the host.

The run prints all of its settings in a header, so a pasted result carries what
produced it. The variables of bal alone, and bal's values of the shared ones:

| env | effect |
|-----|--------|
| `BAL_ONLY` | substring; runs only the matching datasets (`1723-clean` reaches the exploratory one; `1723` also matches the raw file, which f32 cannot solve) |
| `BAL_GUARD_Z` | the near-plane guard: an observation whose point is closer than this depth to the camera's focal plane, or behind it, is dropped by the arael models and by the reference cost. 1e-2 lets f32 reach the f64 optimum on every Ladybug file; 1e-3 makes both precisions thrash on the points at the cut. Off by default |
| `BAL_LAMBDAS` | comma-separated damping values: sweep them instead of running the benchmark (below) |
| `BAL_PCG_ITERS` | comma-separated CG iteration caps for g2o's PCG row, one row each; `0` is uncapped |
| `BAL_PCG_TOLS` | comma-separated inner-solve tolerances, same (crossed with the caps) |
| `BAL_COV_SUPERNODAL` | covariance factorization form: `auto` (default), `always`, `never` |
| `BAL_SCHUR_PLAN` | set: each schur row prints its Schur plan to stderr |
| `G2O_LAMBDA_INIT`, `CERES_RADIUS0`, `CUNLS_LAMBDA0` | initial damping of g2o, Ceres and cuNLS (see Damping; cuNLS starts from arael's) |
| `ARAEL_LAMBDA_FLOOR` | arael's smallest lambda (1e-12) |
| `ROUNDS` | 5 |
| `ARAEL_LAMBDA0` | per dataset (see Damping) |
| `DRIVER` | `nielsen`; `fixed` is the ladder the pose-graph benchmarks use |
| `ARAEL_ORDERING` | the schur rows' reduced camera system; `auto` |
| `ARAEL_SCHUR` | the schur rows; `force` |
| `ARAEL_CG_TOL` | the schur-cg rows; 1e-3, not arael's 1e-6 |
| `ARAEL_COV_ORDERING` | `amd` |
| `COV_CAP` | 200 |

`f32_floor <dataset> <lambda0>` measures, at the f64 optimum, what an f32
model can and cannot do with the problem: the cost rise from rounding the
parameters to f32, the f32 residuals' error against f64, the f32 model's
gradient and Hessian diagonal against the f64 model's at the same point
(parameters and observations rounded to f32; the rotations are f64 in both
models), the gradient
error split between the Jacobian and the residuals through the two
Jacobians, and the near-plane observations by depth. The arael bodies wrap
each residual value in `with_wide` (docs/MODEL.md, "Precision scope") and the
cameras' rotation is a `MixedEulerAngleParam`, whose f64 rotation the scope
reads; together they bring the f32 model's residuals to within 2e-8 px of the
f64 model's at the same point, at no measurable cost per iteration at 372 and
one to five percent at 49.

`wide_cost <dataset> [repeats]` compares the scope's two wide scalars on the
f32 model at the dataset's initial point: f64 against `df32` (two f32s, for a
target without f64), the residuals of both against the f64 model's and against
each other, and the time of the cost and of the assembly for each.

### Tuning the damping

`BAL_LAMBDAS` sweeps damping values instead of running the benchmark. For each
selected row and each value it runs ONE solve capped at 1 iteration and one
capped at 2 -- no warmup, no sub-rounds, no full solve, no memory pass -- and
says whether those two iterations were clean:

```sh
BAL_ONLY=1723 BENCH_SYSTEMS="f64 schur" BAL_LAMBDAS=1e-2,1e-1,1 cargo run --release
```

```
system                     damping    t(1) acc/att     t(2)   acc  full-iter    cost after 2
arael LM f64 schur            1e-2    2199   1/1     4019   1/-          -      21104621.5   <- first two iterations not clean
arael LM f64 schur            1e-1    2210   1/1     4031   2/-       1821       7300667.1
arael LM f64 schur             1e0    2224   1/1     4042   2/-       1818       8545466.9
```

That is all the per-iteration number needs -- the table reports full-iter only
when the first two iterations are single accepted steps; the sweep's own
full-iter is t(2) - t(1) -- and it is the difference between seconds and hours
on Ladybug-1723. The values are arael's
initial lambda for the arael rows, Ceres's trust-region radius for its rows, and
g2o's initial lambda for g2o (which normally runs its own auto heuristic, so
forcing a value there is usually the wrong move). The external runners are held
to the same two iterations by `BENCH_QUICK`, which never belongs in a
measurement.

`--features cholmod-gpl` adds an `arael LM f64 cholmod-gpl` row solving the full
system with CHOLMOD's supernodal backend (not in the tables above, which come
from a default build). That module is GPL-licensed, so the resulting binary is
subject to the GPL -- enable knowingly. Such a build also links a BLAS/LAPACK stack whose shared-library baseline inflates every
arael row's peak memory; `BENCH_MEM_EXE=<default-build binary>` sources those
rows from a clean build instead.
