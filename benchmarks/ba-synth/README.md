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

The run prints each scene's statistics against its targets, measured from
the ETH3D reconstructions: images, points, observations, track lengths
(mean, median, 99th percentile), co-visible images (sharing at least 15
points with an image) and depth. `rig4` matches the size and the mean
track length; its median track is longer (8 against 5) and its longest
tracks shorter (99th percentile 69 against 158) than the real capture's.

Calibrations: [EuRoC MAV](https://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets)
(cam0, cam1), [TUM-VI](https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset)
(the 512x512 room sequences' cam0, cam1), [ETH3D](https://www.eth3d.net)
(the DSLR and rig calibrations).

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

## Running

The Ceres runner needs Ceres:

```sh
cmake -B cpp/build cpp && cmake --build cpp/build
# a vcpkg Ceres: -DCMAKE_TOOLCHAIN_FILE=<vcpkg>/scripts/buildsystems/vcpkg.cmake
#                -DVCPKG_INSTALLED_DIR=<installed> -DVCPKG_TARGET_TRIPLET=<triplet>
cargo run -r
```

| variable | meaning | default |
|---|---|---|
| `BA_PRESET` | comma-separated presets | every one |
| `BA_SEED` | the scenes' seed | 1 |
| `BA_OUTLIERS` | share of observations replaced by uniform pixels | 0 |
| `BA_LOSS` | `none`, or `cauchy`, `soft_l1`, `huber` with the scale in pixels (`cauchy:2`) | `none` |

The shared variables are in [../README.md](../README.md). A GPU needs the
feature (`--features gpu-metal`, `gpu-cuda`, `gpu-hip`) and `ARAEL_GPU`; on
Metal, which has no f64, the f64 rows need `ARAEL_F32_FACTOR`.

`cargo run -r --bin stats [preset...]` prints the presets' statistics
against their targets; `BA_TUNE` (`field=value,...`, see `src/bin/stats.rs`)
overrides a preset's fields while fitting it.
