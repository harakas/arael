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
`BAL_PCG_TOLS` make one row per inner-solve setting.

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

## Results (2026-12-01, Apple M4 Pro, single core enforced by the harness; 32 interleaved rounds at Ladybug-49, 8 at 138, 4 at 372)

full-norm is relative to `arael LM f64 schur`, the route arael's policy picks
here. A run also prints two columns of its own, not in the tables below:

| column | meaning |
|--------|---------|
| px p50/p95 | the median and the 95th-percentile reprojection error of the result, in pixels: what the reconstruction is worth, where the cost's low digits say little. |
| cam-rmse | similarity-aligned relative camera-centre RMSE against the lowest-cost row (the validation distance). |

### Ladybug-49 (23769 parameters)

| system                           | total ms |   iters | ms/iter | full-iter | +-% | full-norm | 1st-iter ms | peak MB |  final cost |
|----------------------------------|---------:|--------:|--------:|----------:|----:|----------:|------------:|--------:|------------:|
| arael LM f64 sparse              |   307.56 |  21(21) |   14.65 |     14.24 | 0.1 |     1.473 |       30.14 |    37.9 |  26689.2948 |
| arael LM f32 sparse              |   249.65 |  19(22) |   11.35 |     11.29 | 0.1 |     1.168 |       24.81 |    25.7 |  26690.4550 |
| arael LM f64 schur               |   203.36 |  21(21) |    9.68 |      9.67 | 0.1 |     1.000 |       11.91 |    30.0 |  26689.2948 |
| arael LM f32 schur               |   167.54 |  19(22) |    7.62 |      7.95 | 0.2 |     0.822 |       10.06 |    20.4 |  26690.4848 |
| arael LM f64 schur-cg\*          |   214.62 |  22(22) |    9.76 |         - |   - |         - |       11.34 |    28.2 |  26689.2782 |
| arael LM f32 schur-cg\*          |   164.20 |  20(20) |    8.21 |         - |   - |         - |        9.78 |    19.3 |  26689.6917 |
| arael LM f64 schur-cg-implicit\* |   517.89 |  22(22) |   23.54 |         - |   - |         - |       14.99 |    27.5 |  26689.2782 |
| arael LM f32 schur-cg-implicit\* |   426.39 |  21(21) |   20.30 |         - |   - |         - |       13.41 |    19.0 |  26689.4931 |
| ceres dense_schur                |   454.04 |  22(22) |   20.64 |     20.41 | 0.4 |     2.112 |       44.44 |    38.5 |  26689.7174 |
| ceres sparse_schur               |   469.08 |  22(22) |   21.32 |     20.65 | 0.3 |     2.137 |       51.62 |    41.7 |  26689.7174 |
| ceres iterative_schur\*          |   679.86 |  24(24) |   28.33 |         - |   - |         - |       36.88 |    37.0 |  26689.5841 |
| g2o LM (schur)                   |  1010.72 |  42(58) |   17.43 |     20.65 | 0.2 |     2.136 |       35.54 |    45.4 |  26714.5561 |
| g2o LM (pcg)\*                   |  1364.23 |  46(70) |   19.49 |         - |   - |         - |       34.05 |    40.3 |  26735.3208 |

### Ladybug-138 (60876 parameters)

| system                           | total ms |   iters | ms/iter | full-iter | +-% | full-norm | 1st-iter ms | peak MB |  final cost |
|----------------------------------|---------:|--------:|--------:|----------:|----:|----------:|------------:|--------:|------------:|
| arael LM f64 sparse              |  1233.24 |  21(24) |   51.39 |     50.77 | 0.2 |     1.408 |       97.26 |    99.3 | 119055.9244 |
| arael LM f32 sparse              |   928.19 |  21(24) |   38.67 |     38.13 | 0.4 |     1.057 |       77.49 |    63.2 | 119055.0409 |
| arael LM f64 schur               |   838.58 |  21(24) |   34.94 |     36.07 | 0.2 |     1.000 |       42.46 |    79.3 | 119055.9244 |
| arael LM f32 schur               |   634.54 |  21(24) |   26.44 |     27.19 | 0.4 |     0.754 |       33.54 |    50.3 | 119054.5486 |
| arael LM f64 schur-cg\*          |   797.88 |  21(25) |   31.92 |         - |   - |         - |       35.39 |    69.7 | 118752.9345 |
| arael LM f32 schur-cg\*          |   646.14 |  21(25) |   25.85 |         - |   - |         - |       29.61 |    46.0 | 118751.5625 |
| arael LM f64 schur-cg-implicit\* |  1725.32 |  21(25) |   69.01 |         - |   - |         - |       39.58 |    66.3 | 118752.9337 |
| arael LM f32 schur-cg-implicit\* |  1583.06 |  23(27) |   58.63 |         - |   - |         - |       35.29 |    44.4 | 118751.8192 |
| ceres dense_schur                |  1853.48 |  23(24) |   77.23 |     77.28 | 0.1 |     2.143 |      142.43 |    98.1 | 119056.6359 |
| ceres sparse_schur               |  1716.15 |  23(24) |   71.51 |     70.69 | 0.6 |     1.960 |      171.66 |   105.7 | 119056.6359 |
| ceres iterative_schur\*          |  2503.90 |  23(27) |   92.74 |         - |   - |         - |      115.74 |    85.3 | 118753.5023 |
| g2o LM (schur)                   |  3522.91 |  40(59) |   59.71 |     70.20 | 0.2 |     1.946 |      125.24 |   120.6 | 118904.3429 |
| g2o LM (pcg)\*                   | 10051.19 | 64(104) |   96.65 |         - |   - |         - |      113.50 |    97.9 | 118835.8811 |

### Ladybug-372 (145617 parameters)

| system                           | total ms |   iters | ms/iter | full-iter | +-% | full-norm | 1st-iter ms | peak MB |  final cost |
|----------------------------------|---------:|--------:|--------:|----------:|----:|----------:|------------:|--------:|------------:|
| arael LM f64 sparse              |  3958.57 |  10(19) |  208.35 |    212.20 | 0.4 |     1.133 |      328.90 |   266.2 | 225431.3936 |
| arael LM f32 sparse              |  2486.10 |  10(18) |  138.12 |    141.60 | 0.2 |     0.756 |      247.23 |   154.1 | 225431.6925 |
| arael LM f64 schur               |  3433.77 |  10(19) |  180.72 |    187.29 | 0.3 |     1.000 |      221.41 |   235.3 | 225431.3936 |
| arael LM f32 schur               |  2029.83 |  10(18) |  112.77 |    119.46 | 0.5 |     0.638 |      143.84 |   137.3 | 225431.6906 |
| arael LM f64 schur-cg\*          |  1485.69 |   9(16) |   92.86 |         - |   - |         - |      100.58 |   171.8 | 225347.2179 |
| arael LM f32 schur-cg\*          |  1232.18 |  11(18) |   68.45 |         - |   - |         - |       77.45 |   110.6 | 225349.2734 |
| arael LM f64 schur-cg-implicit\* |  2517.87 |   9(16) |  157.37 |         - |   - |         - |       98.46 |   154.8 | 225347.2179 |
| arael LM f32 schur-cg-implicit\* |  1816.51 |   8(14) |  129.75 |         - |   - |         - |       83.36 |   102.1 | 225364.3398 |
| ceres dense_schur                |  7444.54 |  10(17) |  437.91 |    461.56 | 0.6 |     2.464 |      662.60 |   285.6 | 225447.1709 |
| ceres sparse_schur               |  4249.41 |  10(17) |  249.97 |    263.71 | 0.7 |     1.408 |      563.61 |   287.1 | 225447.1709 |
| ceres iterative_schur\*          |  2290.14 |  13(17) |  134.71 |         - |   - |         - |      314.46 |   192.0 | 225696.1695 |
| g2o LM (schur)                   |  9097.61 |  28(35) |  259.93 |    276.26 | 0.9 |     1.475 |      429.13 |   358.0 | 226586.4232 |
| g2o LM (pcg)\*                   |  7867.60 |  28(35) |  224.79 |         - |   - |         - |      286.10 |   236.5 | 226586.6244 |

All thirteen rows validate on all three datasets.

### Ladybug-1723-clean (485k parameters, exploratory: `BAL_ONLY=1723-clean`, measured 2026-10-03, one round)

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
different, arbitrary stopping point. This table takes full-iter as t(2
iterations) - t(1 iteration) of two capped solves and 1st-iter as t(1
iteration).

| system                                | total ms |   iters | ms/iter | full-iter | full-norm | 1st-iter ms | peak MB |   final cost |
|---------------------------------------|---------:|--------:|--------:|----------:|----------:|------------:|--------:|-------------:|
| arael LM f64 sparse                   | 67386.81 |  18(27) | 2495.81 |   2469.42 |     1.458 |     2892.48 |  1172.3 |  771218.8250 |
| arael LM f32 sparse\*\*               | 37549.97 |  18(26) | 1444.23 |   1436.12 |     0.848 |     1843.05 |   676.9 | 4531892.8629 |
| arael LM f64 schur                    | 45642.07 |  18(27) | 1690.45 |   1693.97 |     1.000 |     1883.35 |   914.2 |  771218.8250 |
| arael LM f32 schur\*\*                | 25453.66 |  18(26) |  978.99 |    986.19 |     0.582 |     1139.62 |   528.2 | 4537518.0794 |
| arael LM f64 schur-cg\*               |  8504.60 |  23(32) |  265.77 |         - |         - |      374.05 |   595.4 |  765600.3135 |
| arael LM f32 schur-cg\* \*\*          |  5999.44 |  22(30) |  199.98 |         - |         - |      286.82 |   384.2 | 4325287.3213 |
| arael LM f64 schur-cg-implicit\*      |  6831.11 |  23(32) |  213.47 |         - |         - |      317.02 |   518.4 |  765600.3135 |
| arael LM f32 schur-cg-implicit\* \*\* |  5256.20 |  22(30) |  175.21 |         - |         - |      275.80 |   344.1 | 4322810.7372 |
| ceres sparse_schur                    | 75088.60 |  18(26) | 2888.02 |   2918.00 |     1.723 |     4134.12 |  1244.1 |  765439.5587 |
| ceres iterative_schur\*               |  9385.67 |  19(25) |  375.43 |         - |         - |     1216.90 |   618.5 |  769150.2812 |
| g2o LM (schur)                        | 348239.43 | 92(142) | 2452.39 |   2304.01 |     1.360 |     2938.80 |  1539.8 |  779611.7031 |
| g2o LM (pcg)\*                        | 278831.63 | 100(158) | 1764.76 |         - |         - |      996.03 |   789.9 |  771546.7358 |

6/12 at the common optimum, anchored by two external systems. The six that miss
are the four f32 rows (below) and both g2o rows, whose camera centres land
6.9e-3 out against a 5e-3 gate -- the plateaus are close in cost and further
apart in geometry. g2o `schur` also stops 1.9% above the plateau, outside the
1% cost gate.

Conjugate gradients is the whole story at this size. The ratios below are in
ms/iter, the column the inexact rows are read on, taken on both sides.

Arael's `schur-cg` iterates 6.4x cheaper than its own factorized Schur route
(266 vs 1690 ms) and `schur-cg-implicit`, which never forms the reduced camera
system at all, 7.9x cheaper (213 ms) on 518 MB against 914. Both reach a lower
cost than either direct route. The crossover is visible across the suite --
against arael's factorized Schur route, `schur-cg` costs the same at
Ladybug-49, 1.1x less at 138, 1.9x less at 372 and 6.4x less here;
`schur-cg-implicit` is 2.4x more expensive at 49 and only overtakes at 372.
Forming the reduced system is worth it until it isn't, and the implicit route
is for when it isn't.

Ceres's `iterative_schur` shows the same crossover from the other side: 2.9x
more expensive than arael's factorized Schur route at Ladybug-49, 2.7x at 138,
then 1.3x cheaper at 372 and 4.5x cheaper here -- but 1.4x more expensive than
arael's own CG route on this dataset, and 1.8x more than the implicit one.

The factorized Schur route still beats the full sparse solve (1694 vs 2469 ms),
on the largest reduced system in the suite -- 15,498 parameters. That holds only
under nested dissection; see the section below.

\*\* arael's f32 rows run on the cleaned data but stop far short in this
table, which was measured without the near-plane guard and without the
`with_wide` scope around each residual. All four land at 4.32-4.54M against
the 765440 plateau -- 1.06 px reprojection RMS for the f64 rows against
2.5-2.6 px for these. Their camera centres are close (3.4-3.5e-3, inside the
gate the f32 rows are given), so the geometry is roughly right and the fine
fit is not. Two things hold them back (`f32_floor` measures both): the
near-plane observations the cleaning does not remove (274 within 0.001 of
depth at the optimum) and the f32 evaluation of the residual values. With
`BAL_GUARD_Z=1e-2` and the `with_wide` scope the f32 rows reach the f64 rows'
optimum on this file and on the raw Ladybug-1723 (2026-10-31, one round):
f64 schur 764716.85 against f32 schur 764488.89 and f32 sparse 764631.65
on the cleaned file, 764676.53 against 764717.02 and 764736.38 on the raw
one, the percentiles 0.535/2.227 and 0.535/2.232 on every row.

The four tables above, drawn as one iteration plus the setup it pays once,
one cell per dataset:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/harakas/arael/master/benchmarks/charts/v0.10.0/bal-dark.svg">
  <img alt="2x2 bar charts of bundle-adjustment solve time on the four Ladybug datasets: each system's bar split into one complete iteration and the setup it pays once" src="../charts/v0.10.0/bal-light.svg">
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

## The Schur reduction, and the ordering it needs

Marginalizing the points is automatic. arael's sparse backend defaults to
`SchurPolicy::Auto`: it finds the eliminable blocks in the model's coupling graph
and decides for itself, declining the reduction when the reduced factor would hold
relatively more fill than the full one. It takes the reduction on all four BAL
datasets, and on the two largest the fill check runs and passes with room to spare
(0.47 on Ladybug-372, 0.55 on Ladybug-1723, against a decline threshold of 0.8).
The two arael rows in the tables exist because the benchmark OVERRIDES that policy
in both directions -- `Never` for the `sparse` rows, `Force` for the `schur` ones
(`ARAEL_SCHUR` sets the `schur` rows' policy) -- so that it measures the two
routes rather than the policy's verdict about them.

The ordering is the opt-in, and it is what makes the reduction pay. The
reduced system S is camera-camera, and a 3D point makes a CLIQUE of every camera
that sees it, so S is a union of cliques -- the structure AMD is worst at. The
benchmark therefore orders S with nested dissection. `ARAEL_ORDERING` picks
another: `auto` is arael's own rule (docs/SOLVERS.md), `amd` and `natural`
name one. It is not a small effect: `cargo run -r
--bin schur_stats` measures S under AMD and reports 4716 ms to factorize it on
Ladybug-1723, where under nested dissection the WHOLE Schur iteration -- assembly,
reduction, factorization, solve -- takes 1796 ms. The same swap moves the fill
ratio the policy decides on from 1.21 to 0.55, which is the difference between
declining the reduction and taking it.

With that ordering the Schur route has the cheaper iteration on every dataset in
the suite, including the 1723-clean exploratory one (1694 ms against the full
system's 2469). `schur_stats` reports S's size, density, fill and the split
between forming it and factorizing it, per dataset.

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
| `G2O_LAMBDA_INIT`, `CERES_RADIUS0` | initial damping of g2o and Ceres (see Damping) |
| `ARAEL_LAMBDA_FLOOR` | arael's smallest lambda (1e-12) |
| `ROUNDS` | 5 |
| `ARAEL_LAMBDA0` | per dataset (see Damping) |
| `DRIVER` | `nielsen`; `fixed` is the ladder the pose-graph benchmarks use |
| `ARAEL_ORDERING` | the schur rows' reduced camera system; `nd` |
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
