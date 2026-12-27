# Synthetic bundle adjustment benchmark

Bundle adjustment of generated problems that the BAL datasets do not have:
images that share a camera whose intrinsics are refined, camera rigs, and
camera models with distortion. Each problem is generated from a seed in
the benchmark (no download, no images) and sized after a real
reconstruction. arael is compared with [Ceres](http://ceres-solver.org).

## Problem

A preset generates a box room with points on its surfaces and frames along
a path inside it. A frame is a rig pose (rig-from-world); its images are
one per rig camera, or, for the shared-camera presets, one through the
camera of its group. A point is observed when it is in front of the camera
within the depth limits, inside the image, at an angle to its surface
below the limit, and a draw keeps it: the detection rate is spread per
point and per image, as real points and images differ. Points seen fewer
than twice are dropped. Pixels get Gaussian noise; `BA_OUTLIERS` replaces
a share of them by uniform pixels.

The residual of an observation is the projected pixel less the observed
one; `BA_LOSS` puts a robust loss on its squared norm. The parameters are
the frames (a unit quaternion and a translation), the cameras' focal
lengths and distortion (the principal point is held, as COLMAP holds it)
and the points. Each camera's pose in the rig is constant.

The start state is the truth perturbed: frame rotations (0.3 deg) and
centres, points, focal lengths (1%) and distortion (10%). Frame 0 and one
translation coordinate of frame 1 are held at the truth (the gauge), so a
solution is compared with the truth directly.

| preset | cameras | frames, images | points, observations | sized after |
|---|---|---|---|---|
| `dslr` | 1 pinhole DSLR camera, 6208x4135 | 68, 68 | 43k, 211k | ETH3D exhibition_hall |
| `dslr-fisheye` | 4 thin-prism fisheye DSLR cameras, groups of the frames | 38, 38 | 34k, 136k | ETH3D courtyard (distorted) |
| `rig4` | a rig of 4 pinhole cameras, 938x512 | 165, 660 | 52k, 807k | ETH3D terrains (rig) |
| `stereo-pinhole` | a stereo pair, OpenCV radial-tangential, 11 cm | 300, 600 | 31k, 575k | EuRoC's calibration |
| `stereo-fisheye` | a stereo pair, OpenCV fisheye, 10.1 cm | 300, 600 | 26k, 946k | TUM-VI's calibration |
| `small-city` (optional) | 1 pinhole camera, 1024x690 | 5822, 5822 | 2.5M, 26.3M | Inria Small City |

`small-city` is a city in place of the room: 3 by 3 blocks of buildings
with points on the facades and the streets, the frames along every street
once. A share of its points (landmarks) is seen from farther than the
others' depth limit and in most images, which makes the long tracks of a
large capture. It is optional: it runs only when `BA_PRESET` names it, and
by default only its rows `schur-cg` and `arael LM f32 schur`
(`BENCH_SYSTEMS` overrides). Each of its points draws from a seed of its
own, so it generates on threads, the same scene at any thread count. A
host row takes 11 to 19 GB of memory; one round (`ROUNDS=1`) is minutes.
On a 24 GB GPU the f64 `schur-cg` row does not fit, as with the real
scene.

The run prints each scene's statistics against its targets, measured from
the ETH3D and Inria reconstructions: images, points, observations, track
lengths (mean, median, 99th percentile), co-visible images (sharing at
least 15 points with an image) and depth; for `small-city` also the
observer pairs (a point of n observations has n (n + 1) / 2), their share
in tracks longer than 100, and the image pairs that share a point (the
reduced system's off-diagonal blocks). `rig4` matches the size and the
mean track length; its median track is longer (8 against 5) and its
longest tracks shorter (99th percentile 69 against 158) than the real
capture's. `small-city` matches the observations an image, the median
track, the share of pairs in long tracks and the co-visible images within
6%; it has 13% fewer observer pairs, 9% fewer image pairs, a longer 99th
percentile track (132 against 106) and shorter longest tracks (325
against 1,222). The Inria model's units are not metres; its depth is 146
times its frame spacing, the preset's 79.

Calibrations: [EuRoC MAV](https://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets)
(cam0, cam1), [TUM-VI](https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset)
(the 512x512 room sequences' cam0, cam1), [ETH3D](https://www.eth3d.net)
(the DSLR and rig calibrations), [Inria](https://repo-sam.inria.fr/fungraph/hierarchical-3d-gaussians/)
(Small City's camera).

## Systems

- arael: one generic model, f64 and f32 roots. Rows: the points
  marginalized with the reduced system factorized (`schur`) or solved by
  conjugate gradients (`schur-cg`), and the whole system factorized
  (`sparse`, f64).
- Ceres: an `AutoDiffCostFunction` per observation, templated on the
  camera model (the intrinsics block has the model's size), the rotation
  on `QuaternionManifold`, the points eliminated first; `dense_schur` (up
  to 400 frames), `sparse_schur`, `iterative_schur`.

Validation: an independent reference cost (`scene::reference_cost`) scores
every solution; each Ceres row's cost at the start must equal it to 1e-9.
The rows must reach the common optimum (cost within 1%, frame centres
within 2e-3 of their spread). The quality columns give the reprojection
error's median and 95th percentile and, against the truth, the frame
centres' and rotations' RMS error and the focal lengths' mean relative
error.

## Results (2026-12-20, AMD Ryzen 9 7950X3D, 8 threads pinned to one CCD; NVIDIA RTX 4090 for the CUDA rows; 3 interleaved rounds, `small-city` 1)

arael 0.11.0-dev at 90c303f9, Ceres 2.2.0 (Ubuntu's), seed 1. full-iter
and the other columns are described in
[../README.md](../README.md#reading-a-table); peak MB is the process's
host high-water mark, also for the CUDA rows. The CUDA rows are arael's
only; the Ceres rows run on the host. Every preset validates every row
that ran.

### dslr

| system | total ms | iters | full-iter | 1st-iter ms | peak MB | final cost |
|---|---:|---:|---:|---:|---:|---:|
| arael LM f64 schur | 116.66 | 4(4) | 24.25 | 41.42 | 168.3 | 201443.1962 |
| arael LM f32 schur | 85.63 | 4(4) | 17.78 | 30.79 | 126.3 | 201443.2607 |
| arael LM f64 schur-cg | 146.57 | 5(5) | - | 41.08 | 171.8 | 201443.8652 |
| arael LM f32 schur-cg | 109.16 | 5(5) | - | 32.24 | 125.9 | 201443.8863 |
| arael LM f64 sparse | 223.58 | 4(4) | 45.16 | 81.91 | 209.8 | 201443.1962 |
| ceres dense_schur | 424.80 | 4(4) | 74.00 | 223.55 | 244.0 | 201444.7986 |
| ceres sparse_schur | 591.57 | 4(4) | 84.99 | 364.63 | 247.7 | 201444.7986 |
| ceres iterative_schur | 5047.45 | 8(8) | - | 209.35 | 232.2 | 201443.7968 |
| arael LM f64 schur (CUDA) | 22.14 | 4(4) | 1.91 | 16.28 | 228.3 | 201443.1962 |
| arael LM f32 schur (CUDA) | 17.95 | 4(4) | 1.06 | 15.12 | 223.0 | 201443.2876 |
| arael LM f64 schur-cg (CUDA) | 27.77 | 5(5) | - | 16.09 | 225.6 | 201443.8652 |
| arael LM f32 schur-cg (CUDA) | 23.68 | 5(5) | - | 15.29 | 221.9 | 201443.9752 |
| arael LM f64 sparse (CUDA) | 111.52 | 4(4) | 3.38 | 101.59 | 283.6 | 201443.1962 |

### rig4

| system | total ms | iters | full-iter | 1st-iter ms | peak MB | final cost |
|---|---:|---:|---:|---:|---:|---:|
| arael LM f64 schur | 411.92 | 4(4) | 85.52 | 150.24 | 548.1 | 714477.2690 |
| arael LM f32 schur | 313.76 | 4(4) | 63.55 | 124.17 | 391.5 | 714477.1989 |
| arael LM f64 schur-cg | 507.55 | 5(5) | - | 146.32 | 540.8 | 714477.1598 |
| arael LM f32 schur-cg | 394.06 | 5(5) | - | 122.22 | 400.6 | 714476.8843 |
| arael LM f64 sparse | 762.05 | 4(4) | 154.83 | 273.47 | 662.0 | 714477.2690 |
| ceres dense_schur | 1889.12 | 4(4) | 359.98 | 862.72 | 797.0 | 714479.9328 |
| ceres sparse_schur | 4574.78 | 4(4) | 463.24 | 3352.36 | 820.9 | 714479.9328 |
| ceres iterative_schur | 12732.85 | 9(9) | - | 704.09 | 729.8 | 714558.3137 |
| arael LM f64 schur (CUDA) | 82.09 | 4(4) | 8.16 | 57.37 | 430.3 | 714477.2690 |
| arael LM f32 schur (CUDA) | 65.11 | 4(4) | 4.55 | 52.11 | 419.1 | 714477.2939 |
| arael LM f64 schur-cg (CUDA) | 86.59 | 5(5) | - | 55.03 | 428.8 | 714477.1598 |
| arael LM f32 schur-cg (CUDA) | 67.33 | 4(4) | - | 51.73 | 417.3 | 714478.0841 |
| arael LM f64 sparse (CUDA) | 425.33 | 4(4) | 14.67 | 385.77 | 674.1 | 714477.2690 |

### stereo-pinhole

| system | total ms | iters | full-iter | 1st-iter ms | peak MB | final cost |
|---|---:|---:|---:|---:|---:|---:|
| arael LM f64 schur | 312.59 | 4(4) | 67.96 | 104.38 | 448.8 | 263867.9484 |
| arael LM f32 schur | 246.67 | 4(4) | 54.24 | 85.37 | 309.8 | 263867.9525 |
| arael LM f64 schur-cg | 437.19 | 5(5) | - | 98.31 | 424.8 | 263867.2301 |
| arael LM f32 schur-cg | 360.47 | 5(5) | - | 80.57 | 300.9 | 263867.2309 |
| arael LM f64 sparse | 648.23 | 4(4) | 137.75 | 222.96 | 540.1 | 263867.9484 |
| ceres dense_schur | 1923.89 | 4(4) | 404.36 | 815.44 | 632.9 | 263870.3519 |
| ceres sparse_schur | 3548.67 | 4(4) | 381.76 | 2521.24 | 655.0 | 263870.3519 |
| ceres iterative_schur | 16222.90 | 7(7) | - | 702.33 | 562.0 | 263866.9956 |
| arael LM f64 schur (CUDA) | 67.31 | 4(4) | 8.52 | 41.60 | 333.3 | 263867.9484 |
| arael LM f32 schur (CUDA) | 50.55 | 4(4) | 4.53 | 36.99 | 324.1 | 263867.9490 |
| arael LM f64 schur-cg (CUDA) | 68.78 | 5(5) | - | 38.04 | 329.4 | 263867.2302 |
| arael LM f32 schur-cg (CUDA) | 55.24 | 5(5) | - | 34.32 | 321.9 | 263867.2331 |
| arael LM f64 sparse (CUDA) | 263.76 | 4(4) | 13.66 | 224.80 | 494.2 | 263867.9484 |

### stereo-fisheye

| system | total ms | iters | full-iter | 1st-iter ms | peak MB | final cost |
|---|---:|---:|---:|---:|---:|---:|
| arael LM f64 schur | 485.32 | 3(3) | 133.35 | 210.02 | 704.7 | 289890.3435 |
| arael LM f32 schur | 380.95 | 3(3) | 104.14 | 166.24 | 489.4 | 289890.3454 |
| arael LM f64 schur-cg | 641.85 | 4(4) | - | 198.63 | 679.0 | 289890.1538 |
| arael LM f32 schur-cg | 512.05 | 4(4) | - | 159.87 | 476.9 | 289890.1524 |
| arael LM f64 sparse | 961.11 | 3(3) | 271.09 | 393.32 | 827.7 | 289890.3435 |
| ceres dense_schur | 2612.58 | 3(3) | 699.52 | 1374.82 | 972.8 | 289891.5020 |
| ceres sparse_schur | 7092.92 | 3(3) | 785.65 | 5800.23 | 1018.7 | 289891.5020 |
| ceres iterative_schur | 12371.05 | 7(7) | - | 1170.48 | 870.3 | 289890.3250 |
| arael LM f64 schur (CUDA) | 99.72 | 3(3) | 15.35 | 68.97 | 449.8 | 289890.3435 |
| arael LM f32 schur (CUDA) | 76.50 | 3(3) | 8.31 | 60.45 | 441.8 | 289890.3424 |
| arael LM f64 schur-cg (CUDA) | 102.94 | 4(4) | - | 63.73 | 445.3 | 289890.1538 |
| arael LM f32 schur-cg (CUDA) | 81.62 | 4(4) | - | 57.44 | 432.6 | 289890.1580 |
| arael LM f64 sparse (CUDA) | 453.50 | 3(3) | 24.83 | 410.12 | 793.1 | 289890.3435 |

### dslr-fisheye

| system | total ms | iters | full-iter | 1st-iter ms | peak MB | final cost |
|---|---:|---:|---:|---:|---:|---:|
| arael LM f64 schur | 151.89 | 6(6) | 22.43 | 37.40 | 159.6 | 71644.6637 |
| arael LM f32 schur | 122.57 | 6(6) | 18.37 | 28.74 | 108.2 | 71644.7842 |
| arael LM f64 schur-cg | 179.88 | 7(7) | - | 36.84 | 159.3 | 71644.6635 |
| arael LM f32 schur-cg | 148.69 | 7(7) | - | 28.37 | 108.5 | 71644.7803 |
| arael LM f64 sparse | 330.35 | 6(6) | 51.45 | 71.19 | 201.5 | 71644.6637 |
| ceres dense_schur | 551.64 | 6(6) | 76.72 | 198.12 | 185.7 | 71644.7320 |
| ceres sparse_schur | 626.78 | 6(6) | 79.74 | 260.70 | 187.3 | 71644.7320 |
| ceres iterative_schur | 4695.37 | 8(8) | - | 186.40 | 178.4 | 71644.7631 |
| arael LM f64 schur (CUDA) | 32.82 | 6(6) | 3.59 | 14.92 | 201.9 | 71644.6637 |
| arael LM f32 schur (CUDA) | 19.40 | 6(6) | 1.47 | 11.95 | 197.9 | 71644.7247 |
| arael LM f64 schur-cg (CUDA) | 52.88 | 7(7) | - | 14.82 | 200.0 | 71644.6635 |
| arael LM f32 schur-cg (CUDA) | 32.74 | 7(7) | - | 12.39 | 196.4 | 71644.7724 |
| arael LM f64 sparse (CUDA) | 124.59 | 6(6) | 5.33 | 98.20 | 285.9 | 71644.6637 |

### small-city

| system | total ms | iters | full-iter | 1st-iter ms | peak MB | final cost |
|---|---:|---:|---:|---:|---:|---:|
| arael LM f32 schur | 69823.10 | 5(6) | 10768.38 | 17761.89 | 18450.7 | 7231094.4181 |
| arael LM f64 schur-cg | 72720.22 | 5(5) | - | 16585.12 | 17032.3 | 7231091.8021 |
| arael LM f32 schur-cg | 47175.23 | 5(5) | - | 11506.72 | 11448.9 | 7231097.0268 |
| arael LM f32 schur (CUDA) | 7269.19 | 5(5) | 564.57 | 4992.89 | 5866.6 | 7231086.7588 |
| arael LM f64 schur-cg (CUDA) | out of device memory (the device assembly's setup) | | | | | |
| arael LM f32 schur-cg (CUDA) | 5236.70 | 5(5) | - | 4190.00 | 5717.0 | 7231095.8040 |

## Results on one core (2026-12-27, Apple M4 Pro, single core enforced by the harness, 3 interleaved rounds)

arael 0.11.0 (this tree), Ceres 2.2.0 (Ubuntu's), seed 1; `run_here.sh` runs
these tables. Every preset validates every row.

### dslr (one core)

| system | total ms | iters | full-iter | 1st-iter ms | peak MB | final cost |
|---|---:|---:|---:|---:|---:|---:|
| arael LM f64 schur | 235.44 | 4(4) | 51.15 | 80.85 | 153.6 | 201443.1962 |
| arael LM f32 schur | 198.36 | 4(4) | 43.51 | 68.42 | 111.1 | 201443.2793 |
| arael LM f64 schur-cg | 283.38 | 5(5) | - | 79.91 | 153.4 | 201443.8652 |
| arael LM f32 schur-cg | 244.02 | 5(5) | - | 67.77 | 110.9 | 201443.9516 |
| arael LM f64 sparse | 361.63 | 4(4) | 80.10 | 120.26 | 194.0 | 201443.1962 |
| ceres dense_schur | 777.40 | 4(4) | 177.57 | 317.95 | 233.5 | 201444.7986 |
| ceres sparse_schur | 1058.86 | 4(4) | 213.45 | 504.80 | 235.4 | 201444.7986 |
| ceres iterative_schur | 6265.30 | 8(8) | - | 268.12 | 222.2 | 201443.7600 |

### rig4 (one core)

| system | total ms | iters | full-iter | 1st-iter ms | peak MB | final cost |
|---|---:|---:|---:|---:|---:|---:|
| arael LM f64 schur | 1582.76 | 4(4) | 363.65 | 496.23 | 480.4 | 714477.2690 |
| arael LM f32 schur | 1306.85 | 4(4) | 295.48 | 416.00 | 334.2 | 714477.2884 |
| arael LM f64 schur-cg | 1938.18 | 5(5) | - | 488.82 | 479.2 | 714477.1590 |
| arael LM f32 schur-cg | 1611.67 | 5(5) | - | 413.10 | 334.2 | 714477.1624 |
| arael LM f64 sparse | 2881.31 | 4(4) | 678.36 | 835.20 | 640.0 | 714477.2690 |
| ceres dense_schur | 5242.47 | 4(4) | 1231.98 | 1831.50 | 786.5 | 714479.9328 |
| ceres sparse_schur | 8719.30 | 4(4) | 1482.23 | 4599.17 | 798.9 | 714479.9328 |
| ceres iterative_schur | 15778.03 | 9(9) | - | 1088.59 | 719.1 | 714558.3154 |

### stereo-pinhole (one core)

| system | total ms | iters | full-iter | 1st-iter ms | peak MB | final cost |
|---|---:|---:|---:|---:|---:|---:|
| arael LM f64 schur | 1332.66 | 4(4) | 310.37 | 410.24 | 431.3 | 263867.9484 |
| arael LM f32 schur | 1105.26 | 4(4) | 252.55 | 340.84 | 299.3 | 263867.9471 |
| arael LM f64 schur-cg | 1599.53 | 5(5) | - | 379.84 | 413.6 | 263867.2301 |
| arael LM f32 schur-cg | 1346.80 | 5(5) | - | 326.67 | 285.9 | 263867.2357 |
| arael LM f64 sparse | 2234.53 | 4(4) | 526.32 | 647.08 | 507.9 | 263867.9484 |
| ceres dense_schur | 5001.93 | 4(4) | 1203.97 | 1897.26 | 628.0 | 263870.3519 |
| ceres sparse_schur | 7424.34 | 4(4) | 1353.89 | 3814.09 | 635.9 | 263870.3519 |
| ceres iterative_schur | 13727.96 | 7(7) | - | 1233.55 | 547.3 | 263866.9989 |

### stereo-fisheye (one core)

| system | total ms | iters | full-iter | 1st-iter ms | peak MB | final cost |
|---|---:|---:|---:|---:|---:|---:|
| arael LM f64 schur | 2323.25 | 3(3) | 711.51 | 884.17 | 647.6 | 289890.3435 |
| arael LM f32 schur | 1906.57 | 3(3) | 579.90 | 738.49 | 430.2 | 289890.3454 |
| arael LM f64 schur-cg | 2890.56 | 4(4) | - | 835.82 | 622.6 | 289890.1538 |
| arael LM f32 schur-cg | 2432.28 | 4(4) | - | 717.64 | 417.8 | 289890.1526 |
| arael LM f64 sparse | 4516.60 | 3(3) | 1436.44 | 1626.33 | 773.1 | 289890.3435 |
| ceres dense_schur | 8139.52 | 3(3) | 2583.66 | 3694.49 | 968.2 | 289891.5020 |
| ceres sparse_schur | 13947.25 | 3(3) | 3008.36 | 8664.10 | 999.2 | 289891.5020 |
| ceres iterative_schur | 12378.18 | 7(7) | - | 2023.63 | 863.1 | 289890.3250 |

### dslr-fisheye (one core)

| system | total ms | iters | full-iter | 1st-iter ms | peak MB | final cost |
|---|---:|---:|---:|---:|---:|---:|
| arael LM f64 schur | 429.33 | 6(6) | 66.78 | 93.47 | 145.1 | 71644.6637 |
| arael LM f32 schur | 383.35 | 6(6) | 60.92 | 78.13 | 96.1 | 71644.7153 |
| arael LM f64 schur-cg | 500.26 | 7(7) | - | 92.96 | 145.3 | 71644.6636 |
| arael LM f32 schur-cg | 444.09 | 7(7) | - | 77.29 | 96.1 | 71644.7604 |
| arael LM f64 sparse | 634.57 | 6(6) | 99.70 | 133.01 | 189.3 | 71644.6637 |
| ceres dense_schur | 1419.18 | 6(6) | 228.34 | 416.06 | 177.2 | 71644.7320 |
| ceres sparse_schur | 1641.54 | 6(6) | 252.36 | 527.49 | 177.7 | 71644.7320 |
| ceres iterative_schur | 6374.19 | 8(8) | - | 360.90 | 170.0 | 71645.0422 |

## Running

The Ceres runner needs Ceres:

```sh
cmake -B cpp/build cpp && cmake --build cpp/build
# a vcpkg Ceres: -DCMAKE_TOOLCHAIN_FILE=<vcpkg>/scripts/buildsystems/vcpkg.cmake
#                -DVCPKG_INSTALLED_DIR=<installed> -DVCPKG_TARGET_TRIPLET=<triplet>
cargo run -r
./run_here.sh     # rebuild, then the one-core tables above
```

| variable | meaning | default |
|---|---|---|
| `BA_PRESET` | comma-separated presets | every one but the optional ones |
| `BA_SEED` | the scenes' seed | 1 |
| `BA_OUTLIERS` | fraction of observations replaced by uniform pixels, from 0 to 1 | 0 |
| `BA_LOSS` | `none`, or `cauchy`, `soft_l1`, `huber` with a positive scale in pixels (`cauchy:2`). The squared scale must be finite and positive | `none` |

The shared variables are in [../README.md](../README.md). A GPU needs the
feature (`--features gpu-metal`, `gpu-cuda`, `gpu-hip`) and `ARAEL_GPU`; on
Metal, which has no f64, the f64 rows need `ARAEL_F32_FACTOR`.

`cargo run -r --bin stats [preset...]` prints the presets' statistics
against their targets; `BA_TUNE` (`field=value,...`, see `src/bin/stats.rs`)
overrides a preset's fields while fitting it.
