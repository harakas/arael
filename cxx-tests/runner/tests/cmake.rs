// The generated CMake glue, driven exactly as a consumer would:
// configure the checked-in consumer project against the generated
// cxx/ tree, build (which runs cargo for the capi staticlib), run the
// smoke binary. Skipped with a note when cmake or a C++ compiler is
// missing.

#[path = "common/gpu_report.rs"]
mod gpu_report;

use std::path::{Path, PathBuf};
use std::process::Command;

fn have(tool: &str) -> bool {
    Command::new(tool).arg("--version")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status().map(|s| s.success()).unwrap_or(false)
}

/// Whether CMake and a C++ compiler are installed. On Windows CMake finds
/// Visual Studio's compiler itself; it is not on the path.
fn have_build_tools() -> bool {
    have("cmake") && (cfg!(windows) || have("c++"))
}

/// Builds the consumer project in a fresh directory `name` with the
/// configure options `options`, runs its line fit (`smoke`) and the same
/// fit linked into a shared library (`smoke_shared`), and returns the
/// directory. On Windows it does so in Debug and in Release: CMake's
/// default generator there holds both in one build directory.
fn build_and_run_consumer(name: &str, options: &[&str]) -> PathBuf {
    let ws: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let build = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&build);

    let status = Command::new("cmake")
        .arg("-S").arg(ws.join("runner/tests/cmake_consumer"))
        .arg("-B").arg(&build)
        .arg(format!("-DMODEL_CXX_DIR:PATH={}", ws.join("model/cxx").display()))
        .args(options)
        .status().expect("cmake spawn");
    assert!(status.success(), "cmake configure failed");

    let configs: &[&str] = if cfg!(windows) { &["Debug", "Release"] } else { &[""] };
    for config in configs {
        let mut cmake = Command::new("cmake");
        cmake.arg("--build").arg(&build);
        if !config.is_empty() {
            cmake.args(["--config", config]);
        }
        let status = cmake.status().expect("cmake build spawn");
        assert!(status.success(), "cmake build failed {config}");

        let programs = build.join(config);
        let out = Command::new(programs.join("smoke")).output().expect("smoke run");
        assert!(out.status.success(), "smoke failed {config}: {}",
            String::from_utf8_lossy(&out.stderr));
        let text = String::from_utf8(out.stdout).unwrap();
        assert!(text.contains("m ") && text.contains("end_cost "), "{text}");

        // The same interface linked into a shared library.
        let out = Command::new(programs.join("smoke_shared")).output().expect("smoke_shared run");
        assert!(out.status.success(), "smoke_shared failed {config}: {}{}",
            String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    }
    build
}

#[test]
fn cmake_consumer_builds_and_runs() {
    if !have_build_tools() {
        eprintln!("cmake consumer: cmake or a C++ compiler missing, skipping");
        return;
    }
    let build = build_and_run_consumer("cmake_build", &[]);
    if cfg!(target_os = "linux") {
        exports_only_its_own(&build.join("libconsumer_shared.so"));
    }
}

/// The staticlib's symbols stay inside the shared library `lib`: exported,
/// the asm routines faer uses on x86-64 (private-gemm-x86) call one another
/// through lazily bound PLT slots, which they do not survive.
fn exports_only_its_own(lib: &Path) {
    if !have("nm") {
        eprintln!("cmake consumer: nm missing, export check skipped");
        return;
    }
    let out = Command::new("nm").args(["-D", "--defined-only"]).arg(lib).output().expect("nm spawn");
    assert!(out.status.success(), "nm failed");
    let names: Vec<String> = String::from_utf8_lossy(&out.stdout).lines()
        .filter_map(|l| l.split_whitespace().last().map(str::to_string))
        .collect();
    assert!(names.iter().any(|n| n == "consumer_fit_slope"), "{names:?}");
    let leaked: Vec<&String> = names.iter()
        .filter(|n| n.starts_with("fit_") || is_rust_symbol(n))
        .collect();
    assert!(leaked.is_empty(),
        "{} staticlib symbols exported, e.g. {:?}", leaked.len(), &leaked[..leaked.len().min(5)]);
}

/// The interface built with the CUDA and HIP runtimes links on Windows, and
/// lists the machine's GPUs, none where there is no GPU (`smoke_gpus`).
#[cfg(windows)]
#[test]
fn cmake_consumer_builds_with_cuda_and_hip() {
    if !have_build_tools() {
        eprintln!("cmake consumer with cuda and hip: cmake missing, skipping");
        return;
    }
    let build = build_and_run_consumer("cmake_build_cuda_hip", &["-DARAEL_GPU=cuda,hip"]);
    for config in ["Debug", "Release"] {
        let out = Command::new(build.join(config).join("smoke_gpus")).output().expect("smoke_gpus run");
        assert!(out.status.success(), "smoke_gpus failed {config}: {}{}",
            String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    }
}

/// The consumer with the interface built for the CPU device
/// (`-DARAEL_GPU=cpu`): `LmResult::gpu()` of the line fit solved there with
/// the device assembly on and off, and without a GPU (`smoke_gpu`).
#[cfg(not(windows))] // the CPU device's runtime needs POSIX
#[test]
fn cmake_consumer_reports_the_gpu() {
    if !have("cmake") || !have("c++") {
        eprintln!("cmake consumer's gpu report: cmake or c++ missing, skipping");
        return;
    }
    let ws: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let build = Path::new(env!("CARGO_TARGET_TMPDIR")).join("cmake_build_gpu_cpu");
    let _ = std::fs::remove_dir_all(&build);

    let status = Command::new("cmake")
        .arg("-S").arg(ws.join("runner/tests/cmake_consumer"))
        .arg("-B").arg(&build)
        .arg(format!("-DMODEL_CXX_DIR={}", ws.join("model/cxx").display()))
        .arg("-DARAEL_GPU=cpu")
        .status().expect("cmake spawn");
    assert!(status.success(), "cmake configure failed");

    let status = Command::new("cmake")
        .arg("--build").arg(&build)
        .status().expect("cmake build spawn");
    assert!(status.success(), "cmake build failed");

    let out = Command::new(build.join("smoke_gpu")).output().expect("smoke_gpu run");
    assert!(out.status.success(), "smoke_gpu failed: {}{}",
        String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    gpu_report::verify(&String::from_utf8(out.stdout).unwrap());
}

/// The interface built with two runtimes (`-DARAEL_GPU=cpu,cuda`): both
/// compiled in (CUDA's libraries load at run time, so it builds without
/// the toolkit), the line fit's GPU report on the CPU device the
/// one-runtime build's, and the machine's CUDA GPUs, if any, listed.
#[cfg(not(windows))] // the CPU device's runtime needs POSIX
#[test]
fn cmake_consumer_builds_with_a_list_of_runtimes() {
    if !have("cmake") || !have("c++") {
        eprintln!("cmake consumer with two runtimes: cmake or c++ missing, skipping");
        return;
    }
    let ws: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let build = Path::new(env!("CARGO_TARGET_TMPDIR")).join("cmake_build_gpu_list");
    let _ = std::fs::remove_dir_all(&build);

    let status = Command::new("cmake")
        .arg("-S").arg(ws.join("runner/tests/cmake_consumer"))
        .arg("-B").arg(&build)
        .arg(format!("-DMODEL_CXX_DIR={}", ws.join("model/cxx").display()))
        .arg("-DARAEL_GPU=cpu,cuda")
        .status().expect("cmake spawn");
    assert!(status.success(), "cmake configure failed");

    let status = Command::new("cmake")
        .arg("--build").arg(&build)
        .status().expect("cmake build spawn");
    assert!(status.success(), "cmake build failed");

    let out = Command::new(build.join("smoke_gpu")).output().expect("smoke_gpu run");
    assert!(out.status.success(), "smoke_gpu failed: {}{}",
        String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    gpu_report::verify_with_other_runtimes(&String::from_utf8(out.stdout).unwrap());
}

/// A runtime the glue does not know, alone or in a list, fails the
/// configure step and names the value.
#[test]
fn cmake_glue_refuses_an_unknown_runtime() {
    if !have("cmake") {
        eprintln!("cmake glue: cmake missing, skipping");
        return;
    }
    let ws: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    for (i, value) in ["vulkan", "cpu,vulkan"].iter().enumerate() {
        let build = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("cmake_build_bad_gpu_{i}"));
        let _ = std::fs::remove_dir_all(&build);
        let out = Command::new("cmake")
            .arg("-S").arg(ws.join("runner/tests/cmake_consumer"))
            .arg("-B").arg(&build)
            .arg(format!("-DMODEL_CXX_DIR:PATH={}", ws.join("model/cxx").display()))
            .arg(format!("-DARAEL_GPU={value}"))
            .output().expect("cmake spawn");
        assert!(!out.status.success(), "{value}: configure succeeded");
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(err.contains(&format!("ARAEL_GPU is '{value}'")), "{value}: {err}");
    }
}

/// The consumer with the interface built for Metal (`-DARAEL_GPU=metal`):
/// the glue links Metal's frameworks, and the line fit solves on the
/// device's f32 factor to the CPU's end cost (`smoke_metal`).
#[cfg(target_vendor = "apple")]
#[test]
fn cmake_consumer_solves_on_metal() {
    if !have("cmake") || !have("c++") {
        eprintln!("cmake consumer on metal: cmake or c++ missing, skipping");
        return;
    }
    let ws: PathBuf = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let build = Path::new(env!("CARGO_TARGET_TMPDIR")).join("cmake_build_metal");
    let _ = std::fs::remove_dir_all(&build);

    let status = Command::new("cmake")
        .arg("-S").arg(ws.join("runner/tests/cmake_consumer"))
        .arg("-B").arg(&build)
        .arg(format!("-DMODEL_CXX_DIR={}", ws.join("model/cxx").display()))
        .arg("-DARAEL_GPU=metal")
        .status().expect("cmake spawn");
    assert!(status.success(), "cmake configure failed");

    let status = Command::new("cmake")
        .arg("--build").arg(&build)
        .status().expect("cmake build spawn");
    assert!(status.success(), "cmake build failed");

    let out = Command::new(build.join("smoke_metal")).output().expect("smoke_metal run");
    assert!(out.status.success(), "smoke_metal failed: {}{}",
        String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(text.contains("on_device 1") && text.contains("f32_factor 1"), "{text}");
}

// A Rust symbol: v0 mangling, or legacy mangling ending in the hash
// `17h<16 hex digits>E`.
fn is_rust_symbol(name: &str) -> bool {
    if name.starts_with("_R") {
        return true;
    }
    let b = name.as_bytes();
    name.starts_with("_ZN") && b.len() > 20 && name.ends_with('E')
        && &name[b.len() - 20..b.len() - 17] == "17h"
        && name[b.len() - 17..b.len() - 1].bytes().all(|c| c.is_ascii_hexdigit())
}
