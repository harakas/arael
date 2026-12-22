use std::process::Command;

#[test]
fn memory_rows_use_the_timed_threads_and_damping() {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(8));
    // The first step logs the effective damping after the driver's floor.
    let floor = format!("{:.5e}", f32::EPSILON);
    for (poses, f64_lambda, f32_lambda) in [(60, "1e-8", floor.as_str()), (120, "3e-7", "3e-7"), (300, "1e-8", floor.as_str())] {
        for (row, lambda) in [("arael LM f64", f64_lambda), ("arael LM f32", f32_lambda)] {
            let out = Command::new(env!("CARGO_BIN_EXE_slam-bench"))
                .env_clear()
                .env("SLAM_MEM", row)
                .env("SLAM_POSES", poses.to_string())
                .env("BENCH_MEM_ITERS", "1")
                .env("BENCH_THREADS", "8")
                .env("BENCH_PIN", "0")
                .env("VERBOSE", "1")
                .output().unwrap();
            let log = String::from_utf8_lossy(&out.stderr);
            assert!(out.status.success(), "{row}, {poses} poses: {log}");
            assert!(log.contains(&format!("LM threads: sweeps {threads}, linear {threads}")), "{log}");
            assert!(log.contains(&format!("lambda={lambda} ")), "{row}, {poses} poses: {log}");
            assert!(String::from_utf8_lossy(&out.stdout).contains("PEAK_MB "));
        }
    }
}
