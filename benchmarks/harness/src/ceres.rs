// Where a benchmark's Ceres runners are, and what their Ceres build has.
//
// A benchmark's Ceres runners live in `cpp/build/`, built against the Ceres
// CMake finds (the system's). CERES_BUILD names another build directory
// beside it, configured against another Ceres (one built with CUDA and
// cuDSS, say): every Ceres runner of the run then comes from there.

use std::process::Command;

/// The Ceres runner `name` of the benchmark run from the current directory:
/// `cpp/build/<name>`, or `cpp/<CERES_BUILD>/<name>`. A CERES_BUILD whose
/// directory lacks the runner stops the run; without CERES_BUILD a missing
/// runner skips the Ceres rows, as before.
///
/// ```ignore
/// let runner = bench_harness::ceres::runner("ceres_bal");  // "cpp/build/ceres_bal"
/// ```
pub fn runner(name: &str) -> String {
    let build = build();
    let path = runner_in(build.as_deref(), name);
    if let Some(dir) = &build {
        if !std::path::Path::new(&path).exists() {
            eprintln!("CERES_BUILD={dir}: {path} does not exist (cmake -B cpp/{dir} cpp -DCeres_DIR=... && cmake --build cpp/{dir})");
            std::process::exit(2);
        }
    }
    path
}

/// CERES_BUILD, the build directory name under `cpp/`; None when unset. An
/// empty value or one with a path separator stops the run.
pub(crate) fn build() -> Option<String> {
    let value = std::env::var("CERES_BUILD").ok()?;
    if let Err(why) = check_build(&value) {
        eprintln!("CERES_BUILD={value}: {why}");
        std::process::exit(2);
    }
    Some(value)
}

fn check_build(value: &str) -> Result<(), &'static str> {
    if value.is_empty() {
        Err("expected a build directory name under cpp/")
    } else if value.contains('/') {
        Err("expected a directory name under cpp/, not a path")
    } else {
        Ok(())
    }
}

pub(crate) fn runner_in(build: Option<&str>, name: &str) -> String {
    format!("cpp/{}/{}", build.unwrap_or("build"), name)
}

/// What a Ceres runner was built with, from `<runner> features`.
#[derive(Clone, Debug, PartialEq)]
pub struct Features {
    /// Ceres's version string, "2.2.0" say.
    pub version: String,
    /// Whether the sparse direct solvers factor on the GPU (Ceres's
    /// CUDA_SPARSE, cuDSS): the `cuda` rows run only then.
    pub cuda_sparse: bool,
}

/// Asks the Ceres `runner` ([`runner`]) what it was built with, once per
/// runner and process; None when it is missing. A runner that fails or
/// answers something else stops the run.
pub fn features(runner: &str) -> Option<Features> {
    static ASKED: std::sync::Mutex<Vec<(String, Option<Features>)>> = std::sync::Mutex::new(Vec::new());
    let mut asked = ASKED.lock().unwrap();
    if let Some((_, f)) = asked.iter().find(|(r, _)| r == runner) {
        return f.clone();
    }
    let f = ask_features(runner);
    asked.push((runner.to_string(), f.clone()));
    f
}

/// Whether the `cuda` rows of the Ceres runner `name` run: its build
/// factors on the GPU ([`Features::cuda_sparse`]).
pub fn cuda_rows(name: &str) -> bool {
    features(&runner(name)).is_some_and(|f| f.cuda_sparse)
}

fn ask_features(runner: &str) -> Option<Features> {
    if !std::path::Path::new(runner).exists() {
        return None;
    }
    let out = Command::new(runner).arg("features").output()
        .unwrap_or_else(|e| panic!("failed to run {runner} features: {e}"));
    assert!(out.status.success(), "{runner} features failed: {}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8_lossy(&out.stdout);
    Some(parse_features(&text).unwrap_or_else(|why| panic!("{runner} features: {why} -- {text}")))
}

fn parse_features(line: &str) -> Result<Features, String> {
    let json: serde_json::Value = serde_json::from_str(line.trim()).map_err(|e| format!("not JSON: {e}"))?;
    let version = json.get("ceres_version").and_then(|v| v.as_str()).ok_or("no ceres_version")?;
    let cuda_sparse = json.get("cuda_sparse").and_then(|v| v.as_bool()).ok_or("no cuda_sparse")?;
    Ok(Features { version: version.to_string(), cuda_sparse })
}

/// The `ceres` header line's value: the runner's Ceres version, where it
/// is, and whether the `cuda` rows can run.
pub fn header_value(runner: &str, features: Option<&Features>) -> String {
    match features {
        None => format!("{runner} missing [CERES_BUILD]"),
        Some(f) => format!(
            "{} from {}, {} [CERES_BUILD]",
            f.version,
            runner,
            if f.cuda_sparse { "sparse factorization on the GPU (CUDA_SPARSE, cuDSS) for the cuda rows" } else { "no GPU sparse factorization: no cuda rows" }
        ),
    }
}

/// The table label of the Ceres solver `solver`: "ceres <solver>", a
/// `_cuda` suffix written as " cuda".
///
/// ```ignore
/// assert_eq!(bench_harness::ceres::label("sparse_schur_cuda"), "ceres sparse_schur cuda");
/// ```
pub fn label(solver: &str) -> String {
    match solver.strip_suffix("_cuda") {
        Some(base) => format!("ceres {base} cuda"),
        None => format!("ceres {solver}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The runners come from cpp/build unless CERES_BUILD names another
    /// directory beside it.
    #[test]
    fn the_runner_is_in_the_named_build() {
        assert_eq!(runner_in(None, "ceres_bal"), "cpp/build/ceres_bal");
        assert_eq!(runner_in(Some("build-cuda"), "ceres_slam"), "cpp/build-cuda/ceres_slam");
    }

    /// CERES_BUILD is one directory name: empty or a path is refused.
    #[test]
    fn ceres_build_is_a_directory_name() {
        assert!(check_build("build-cuda").is_ok());
        assert!(check_build("").is_err());
        assert!(check_build("../build").is_err());
        assert!(check_build("/home/x/build").is_err());
    }

    /// The features line parses into the version and the GPU flag, and a
    /// line without either is an error.
    #[test]
    fn the_features_line_parses() {
        assert_eq!(
            parse_features("{\"ceres_version\": \"2.3.0\", \"cuda_sparse\": true}\n"),
            Ok(Features { version: "2.3.0".to_string(), cuda_sparse: true })
        );
        assert!(parse_features("{\"ceres_version\": \"2.2.0\"}").is_err());
        assert!(parse_features("{\"cuda_sparse\": false}").is_err());
        assert!(parse_features("usage: ceres_bal").is_err());
    }

    /// A GPU solver's label names the solver and then cuda.
    #[test]
    fn a_cuda_solver_is_labelled_cuda() {
        assert_eq!(label("sparse_schur"), "ceres sparse_schur");
        assert_eq!(label("sparse_schur_cuda"), "ceres sparse_schur cuda");
    }

    /// The header line names the version and whether the cuda rows run.
    #[test]
    fn the_header_line_names_version_and_gpu() {
        let f = Features { version: "2.3.0".to_string(), cuda_sparse: true };
        let v = header_value("cpp/build-cuda/ceres_bal", Some(&f));
        assert!(v.starts_with("2.3.0 from cpp/build-cuda/ceres_bal, sparse factorization on the GPU"), "{v}");
        assert_eq!(header_value("cpp/build/ceres_bal", None), "cpp/build/ceres_bal missing [CERES_BUILD]");
    }
}
