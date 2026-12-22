use std::process::Command;

/// ARAEL_SCHUR and ARAEL_ENVELOPE reach the memory rows as they do the
/// timed ones.
#[test]
fn memory_rows_use_the_timed_schur_settings() {
    for row in ["arael LM f64", "arael LM f32"] {
        for (envelope, factor) in [("always", "factoring it under its envelope"), ("never", "factoring with the block supernodal")] {
            let out = Command::new(env!("CARGO_BIN_EXE_plane-bench"))
                .env_clear()
                .env("PLANE_MEM", row)
                .env("BENCH_MEM_ITERS", "1")
                .env("BENCH_PIN", "0")
                .env("ARAEL_SCHUR", "force")
                .env("ARAEL_ENVELOPE", envelope)
                .env("VERBOSE", "1")
                .output().unwrap();
            let log = String::from_utf8_lossy(&out.stderr);
            assert!(out.status.success(), "{row}: {log}");
            assert!(log.contains("schur: REDUCING"), "{row}: {log}");
            assert!(log.contains(factor), "{row}, ARAEL_ENVELOPE={envelope}: {log}");
            assert!(String::from_utf8_lossy(&out.stdout).contains("PEAK_MB "));
        }
    }
}
