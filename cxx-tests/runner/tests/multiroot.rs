// Multi-root export parity: both roots of the cxx-mr fixture solved
// from ONE C++ translation unit (nested namespaces, one capi
// staticlib), compared exactly against the same solves in Rust.

use arael::model::{CrossBlock, Param, RecenteredParam, SelfBlock};
use arael::simple_lm::{LmConfig, LmProblem, LmStatus};
use arael::quatern::quatern;
use arael::transform::{ScaledTransformParam, TransformParam};
use arael::unitvec::UnitVecParam;
use arael::vect::{vect2, vect3};
use cxx_mr::{Cell, Decay, Far, Line, Ob, Part, Tie};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::Command;

/// The shim's status mapping (kept in lockstep with emit_ffi).
fn code(s: &LmStatus) -> f64 {
    (match s {
        LmStatus::Converged => 0,
        LmStatus::CostThreshold => 1,
        LmStatus::MaxIterations => 2,
        LmStatus::GradientTolerance => 3,
        LmStatus::ParameterTolerance => 4,
        LmStatus::PredictedReduction => 5,
        LmStatus::LambdaCeiling => 6,
        LmStatus::DriverTerminated => 7,
        LmStatus::ObserverTerminated => 8,
        LmStatus::TimeLimit => 9,
        LmStatus::RetryBudgetExhausted => 10,
        LmStatus::Aborted => 11,
        _ => 12,
    }) as f64
}

fn find_compiler() -> Option<&'static str> {
    for cc in ["c++", "g++", "clang++"] {
        if Command::new(cc).arg("--version")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status().map(|s| s.success()).unwrap_or(false)
        {
            return Some(cc);
        }
    }
    None
}

#[test]
fn both_roots_from_one_translation_unit() {
    let Some(cc) = find_compiler() else {
        eprintln!("cxx multiroot: no C++ compiler found, skipping");
        return;
    };
    let ws: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");

    let status = Command::new("cargo")
        .args(["build", "-p", "cxx-mr-capi", "--release"])
        .current_dir(&ws)
        .status().expect("cargo spawn");
    assert!(status.success(), "capi build failed");

    let bin = Path::new(env!("CARGO_TARGET_TMPDIR")).join("cxx_multiroot");
    let status = Command::new(cc)
        .arg("-std=c++17").arg("-O2").arg("-ffp-contract=off")
        .arg("-I").arg(ws.join("mr/cxx/include"))
        .arg(ws.join("runner/tests/multiroot_main.cpp"))
        .arg(ws.join("target/release/libcxx_mr_capi.a"))
        .arg("-lpthread").arg("-ldl").arg("-lm")
        .arg("-o").arg(&bin)
        .status().expect("compiler spawn");
    assert!(status.success(), "C++ compile/link failed");

    let out = Command::new(&bin).output().expect("run");
    assert!(out.status.success(), "C++ run failed: {}",
        String::from_utf8_lossy(&out.stderr));
    let mut got: HashMap<String, f64> = HashMap::new();
    for line in String::from_utf8(out.stdout).unwrap().lines() {
        let mut it = line.split_whitespace();
        if let (Some(n), Some(v)) = (it.next(), it.next()) {
            got.insert(n.to_string(), v.parse().unwrap());
        }
    }
    verify_mr(&got);
}

/// The Rust mirror both language twins are compared against.
fn verify_mr(got: &HashMap<String, f64>) {
    let g = |n: &str| *got.get(n).unwrap_or_else(|| panic!("output missing `{n}`"));

    // Root A (f64) mirrored.
    let mut line = Line::default();
    for i in 1..=4 {
        let x = i as f64;
        line.obs.push(Ob { x, y: 3.0 * x + if i % 2 == 0 { 0.25 } else { -0.25 } });
    }
    let lc = LmConfig::<f64> { max_iters: 30, ..Default::default() };
    let lr = line.solve_dense(&lc).unwrap();
    assert!(lr.status.is_success(), "{:?}", lr.status);
    assert_eq!(g("line_status"), code(&lr.status));
    assert_eq!(g("line_end"), lr.end_cost);
    assert_eq!(g("line_k"), line.k.value);
    assert!((line.k.value - 3.0).abs() < 0.1);

    // Root B (f32) mirrored.
    let mut decay = Decay::default();
    for (i, t) in [0.5f32, -1.5, 2.0].into_iter().enumerate() {
        decay.cells.push(Cell {
            v: Param::default(),
            t,
            w: 1.0 + i as f32,
            hb: SelfBlock::new(),
        });
    }
    // The non-generic entity over the generic one: cells 0 and 2 tied.
    let (a, b) = (decay.cells.ref_at(0), decay.cells.ref_at(2));
    decay.ties.push(Tie { a, b, d: 0.75, at: vect2::new(1.5, -2.5), hb: CrossBlock::new() });
    assert_eq!(g("tie_a_is_cell0"), 1.0);
    assert_eq!(g("tie_b_is_cell2"), 1.0);
    assert_eq!((g("tie_at_x"), g("tie_at_y")), (1.5, -2.5));
    // The built-in components, `fine` at f64.
    let q = quatern::new(0.6f32, vect3::new(0.0, 0.8, 0.0));
    let from = [vect3::new(0.1f32, 0.2, 0.3), vect3::new(0.4, 0.5, 0.6)];
    let fine = [vect3::new(1.0f64 / 3.0, 0.1, 1e-12), vect3::new(2.0 / 3.0, 0.2, 2e-12)];
    for i in 0..2 {
        let mut part = Part::<f32> {
            arm: vect3::new(0.5, -0.25, 1.0),
            at: vect3::new(1.1 + i as f32, 2.2, 3.3),
            axis: vect3::new(0.6, 0.8, 0.0),
            gain: 1.7 + i as f32,
            turn: 0.3 + i as f32,
            pose: TransformParam::new(from[i], q),
            scaled: ScaledTransformParam::new(vect3::default(), q, [1.25, 1.5][i]),
            dir: UnitVecParam::new(vect3::new(1.0, 0.0, 0.0)),
            fine: TransformParam::new(fine[i], quatern::identity()),
            ..Default::default()
        };
        part.pose.optimize_rotation = false;
        part.scaled.optimize_rotation = false;
        part.mount.at.rotation = q;
        part.mount.at.optimize_rotation = false;
        part.fine.optimize_translation = false;
        part.fine.optimize_rotation = false;
        decay.parts.push(part);
    }
    assert_eq!(g("part_columns_set"), 1.0);
    assert_eq!(g("part_from"), 0.5f32 as f64);
    // f64 parameters and data in the f32 root.
    let goal = vect3::new(4500000.1f64, -2200000.7, 1.3);
    let mut far = Far {
        pos: RecenteredParam::new(vect3::new(4500000.25, -2200000.5, 1.0)),
        goal,
        seen: vect3::new(0.5, -0.25, 1.0),
        frame: TransformParam::new(vect3::new(4500001.0, -2200001.0, 0.0), quatern::new(0.6, vect3::new(0.0, 0.8, 0.0))),
        ..Default::default()
    };
    far.frame.optimize_rotation = false;
    decay.fars.push(far);

    let dc = LmConfig::<f32> { max_iters: 30, ..Default::default() };
    let dr = decay.solve_dense(&dc).unwrap();
    assert!(dr.status.is_success(), "{:?}", dr.status);
    assert_eq!(g("decay_status"), code(&dr.status));
    assert_eq!(g("decay_end"), dr.end_cost as f64);
    for i in 0..3 {
        let r = decay.cells.ref_at(i);
        assert_eq!(g(&format!("cell{i}")), decay.cells[r].v.value as f64);
    }
    for i in 0..2 {
        let part = &decay.parts[decay.parts.ref_at(i as u32)];
        for (name, want) in [
            ("pose_x", part.pose.translation.x as f64),
            ("pose_z", part.pose.translation.z as f64),
            ("pose_qy", part.pose.rotation.v.y as f64),
            ("scaled_y", part.scaled.translation.y as f64),
            ("scale", part.scaled.scale as f64),
            ("dir_y", part.dir.unit.y as f64),
            ("heading", part.heading.angle.value as f64),
            ("mount_x", part.mount.at.translation.x as f64),
            ("mount_gain", part.mount.gain.value as f64),
            ("fine_x", fine[i].x),
            ("fine_z", fine[i].z),
        ] {
            assert_eq!(g(&format!("part{i}_{name}")), want, "part{i}_{name}");
        }
        // The solve moved them: a mirror that never solved would agree too.
        assert!((part.scaled.scale - part.gain).abs() < 1e-3, "scale {}", part.scaled.scale);
        assert!((part.dir.unit.y - 0.8).abs() < 1e-3, "dir {:?}", part.dir.unit);
        assert!((part.heading.angle.value - part.turn).abs() < 1e-3, "heading {}", part.heading.angle.value);
    }
    let far = &decay.fars[decay.fars.ref_at(0)];
    let (pos, frame) = (far.pos.value, far.frame.translation);
    for (name, want) in [
        ("far_pos_x", pos.x), ("far_pos_y", pos.y), ("far_pos_z", pos.z),
        ("far_frame_x", frame.x), ("far_frame_y", frame.y), ("far_frame_z", frame.z),
    ] {
        assert_eq!(g(name), want, "{name}");
    }
    // An f32 has steps of 0.5 at this distance.
    let off = pos - goal;
    assert!(off.x.abs().max(off.y.abs()).max(off.z.abs()) < 1e-5, "{off:?}");
}

#[test]
fn both_roots_from_one_python_interpreter() {
    let ws: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    if !Command::new("python3").arg("--version")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status().map(|s| s.success()).unwrap_or(false)
    {
        eprintln!("python multiroot: no python3 found, skipping");
        return;
    }
    let status = Command::new("cargo")
        .args(["build", "-p", "cxx-mr-capi", "--release"])
        .current_dir(&ws)
        .status().expect("cargo spawn");
    assert!(status.success(), "capi build failed");

    let out = Command::new("python3")
        .arg(ws.join("runner/tests/multiroot_main.py"))
        .env("ARAEL_CAPI", ws.join("target/release/libcxx_mr_capi.so"))
        .output().expect("python spawn");
    assert!(out.status.success(), "python run failed: {}",
        String::from_utf8_lossy(&out.stderr));
    let mut got: HashMap<String, f64> = HashMap::new();
    for line in String::from_utf8(out.stdout).unwrap().lines() {
        let mut it = line.split_whitespace();
        if let (Some(n), Some(v)) = (it.next(), it.next()) {
            got.insert(n.to_string(), v.parse().unwrap());
        }
    }
    verify_mr(&got);
}

#[test]
fn mr_generated_tree_is_current() {
    // `cargo arael check` on the multi-root fixture.
    let ws: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let status = Command::new("cargo")
        .args(["run", "-q", "-p", "cargo-arael", "--manifest-path"])
        .arg(ws.join("../Cargo.toml"))
        .args(["--", "check", "--manifest-dir"])
        .arg(ws.join("mr"))
        .status().expect("cargo spawn");
    assert!(status.success(), "mr generated tree is stale -- rerun `cargo arael export`");
}
