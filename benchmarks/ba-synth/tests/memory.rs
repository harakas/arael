use std::process::Command;

fn memory_row() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_ba-synth-bench"));
    cmd.env_clear()
        .env("BENCH_PIN", "0")
        .env("BA_MEM", "arael LM f64 schur")
        .env("BA_MEM_PRESET", "dslr-fisheye")
        .env("BENCH_MEM_ITERS", "1");
    cmd
}

#[test]
fn memory_rows_validate_the_scene_overrides() {
    for (name, value) in [
        ("BA_OUTLIERS", "1.1"), ("BA_OUTLIERS", "NaN"),
        ("BA_LOSS", "cauchy:NaN"), ("BA_LOSS", "huber:1e-200"), ("BA_LOSS", "soft_l1:1e200"),
    ] {
        let out = memory_row().env(name, value).output().unwrap();
        assert!(!out.status.success(), "{name}={value}");
        assert!(String::from_utf8_lossy(&out.stderr).contains(name));
        assert!(!String::from_utf8_lossy(&out.stdout).contains("PEAK_MB "));
    }
}

#[cfg(not(feature = "gpu-cpu"))]
#[test]
fn a_solver_failure_does_not_report_a_peak() {
    let out = memory_row().env("ARAEL_GPU", "cpu").output().unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("memory solve failed"));
    assert!(!String::from_utf8_lossy(&out.stdout).contains("PEAK_MB "));
}
