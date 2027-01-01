// The cuNLS rows: NVIDIA's nonlinear least squares solver
// (https://github.com/nvidia-isaac/cuNLS), which runs the whole solve on a
// CUDA GPU, in f32.
//
// A cuNLS runner is built beside the Ceres runners where CMake is given
// cuNLS's package (-Dcunls_DIR), and runs from the same build directory
// (CERES_BUILD). Without one a benchmark has no cuNLS rows.

use std::process::Command;

/// The solvers of a cuNLS runner, one row each: the landmarks eliminated
/// (`schur`), and the whole system factorized (`sparse`).
pub const SOLVERS: [&str; 2] = ["schur", "sparse"];

/// The cuNLS runner `name` of the benchmark run from the current directory,
/// or None when it is not built.
///
/// ```ignore
/// bench_harness::cunls::runner("cunls_bal")  // Some("cpp/build-cuda/cunls_bal") under CERES_BUILD=build-cuda
/// ```
pub fn runner(name: &str) -> Option<String> {
    let path = crate::ceres::runner_in(crate::ceres::build().as_deref(), name);
    std::path::Path::new(&path).exists().then_some(path)
}

/// The table label of the cuNLS solver `solver`.
///
/// ```ignore
/// assert_eq!(bench_harness::cunls::label("schur"), "cunls f32 schur cuda");
/// ```
pub fn label(solver: &str) -> String {
    format!("cunls f32 {solver} cuda")
}

/// The `cunls` header line's value: the runner's cuNLS version and its GPU,
/// from `<runner> features`. A runner that fails stops the run.
pub fn header_value(name: &str) -> String {
    let Some(runner) = runner(name) else {
        return "not built: no cunls rows [CERES_BUILD]".to_string();
    };
    let out = Command::new(&runner).arg("features").output()
        .unwrap_or_else(|e| panic!("failed to run {runner} features: {e}"));
    assert!(out.status.success(), "{runner} features failed: {}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8_lossy(&out.stdout);
    let (version, gpu) = parse_features(&text).unwrap_or_else(|why| panic!("{runner} features: {why} -- {text}"));
    format!("{version} from {runner}, {gpu}, first damping {} [CUNLS_LAMBDA0]",
        std::env::var("CUNLS_LAMBDA0").unwrap_or_else(|_| "per problem".to_string()))
}

fn parse_features(line: &str) -> Result<(String, String), String> {
    let json: serde_json::Value = serde_json::from_str(line.trim()).map_err(|e| format!("not JSON: {e}"))?;
    let text = |key: &str| json.get(key).and_then(|v| v.as_str()).map(str::to_string).ok_or(format!("no {key}"));
    Ok((text("cunls_version")?, text("gpu")?))
}

/// Checks that the cost `reported` by cuNLS at the start is the `reference`
/// cost: the proof that it minimizes the same objective. Its residuals and
/// their sum are in f32, so they agree to 1e-4 and not to f64's rounding.
pub fn check_initial(label: &str, reported: f64, reference: f64) {
    let rel = ((reported - reference) / reference).abs();
    assert!(rel < 1e-4, "{label} initial cost {reported} vs reference {reference} (rel {rel:.2e})");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_name_the_precision_the_solver_and_the_gpu() {
        assert_eq!(SOLVERS.map(label), ["cunls f32 schur cuda", "cunls f32 sparse cuda"]);
    }

    /// The runner's own line gives the version and the GPU; another is an error.
    #[test]
    fn the_features_line_is_parsed() {
        assert_eq!(
            parse_features("{\"cunls_version\": \"0.4.5\", \"gpu\": \"NVIDIA GeForce RTX 4090\"}\n"),
            Ok(("0.4.5".to_string(), "NVIDIA GeForce RTX 4090".to_string()))
        );
        assert!(parse_features("{\"gpu\": \"x\"}").is_err());
        assert!(parse_features("cuNLS 0.4.5").is_err());
    }

    #[test]
    #[should_panic(expected = "initial cost")]
    fn another_objective_is_refused() {
        check_initial("cunls f32 schur cuda", 2000.0, 1000.0);
    }
}
