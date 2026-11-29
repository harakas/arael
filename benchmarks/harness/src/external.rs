// The protocol an external runner speaks: one JSON line on stdout.
//
// Parsed as JSON, not by searching the line for a key -- a substring search for
// "accepted" also matches inside "second_accepted", which is printed first, and
// that silently reported the probe's step count as the solve's for every
// subprocess system on one of pgo's two code paths.

use std::process::Command;

pub struct Protocol {
    pub solve_ms: f64,
    pub first_iter_ms: f64,
    /// Attempts: accepted steps plus damping retries.
    pub iterations: usize,
    pub accepted: Option<usize>,
    /// t(2 iterations), already gated on the second step having been accepted
    /// and the first iteration having been clean.
    pub full_ms: Option<f64>,
    /// Every iteration of the full solve, timed from inside it; empty for a
    /// runner that reports none (`iter_ms`, `iter_clean`).
    pub iters: Vec<crate::probe::Iteration>,
    /// Anything else the runner reported (a cost cross-check, say).
    pub json: serde_json::Value,
}

/// The iterations a protocol line carries: `iter_ms`, their times in
/// milliseconds, and `iter_clean`, 1 for one accepted step and 0 otherwise,
/// one entry per iteration. Empty when the line has neither.
fn iterations(json: &serde_json::Value, line: &str) -> Vec<crate::probe::Iteration> {
    let (Some(ms), Some(clean)) = (json.get("iter_ms"), json.get("iter_clean")) else {
        return Vec::new();
    };
    let ms = ms.as_array().unwrap_or_else(|| panic!("iter_ms is not a list: {line}"));
    let clean = clean.as_array().unwrap_or_else(|| panic!("iter_clean is not a list: {line}"));
    assert!(ms.len() == clean.len(), "iter_ms and iter_clean differ in length: {line}");
    ms.iter()
        .zip(clean)
        .map(|(ms, clean)| crate::probe::Iteration {
            ms: ms.as_f64().unwrap_or_else(|| panic!("iter_ms holds a non-number: {line}")),
            clean: clean.as_u64().unwrap_or_else(|| panic!("iter_clean holds a non-number: {line}")) != 0,
        })
        .collect()
}

/// Run an external benchmark process and read its protocol line.
///
/// Asserts the child inherited the core pin: a subprocess that escaped it is
/// not measuring what the rest of the table measures.
pub fn run(mut cmd: Command) -> Protocol {
    // Under TIMING the external runners are asked for their own phase
    // split (Ceres prints its full report), and their stderr is passed
    // through instead of swallowed -- otherwise a runner's diagnostics
    // reach nobody on a successful run.
    let loud = crate::env::timing() || crate::env::verbose();
    if loud {
        cmd.env("CERES_REPORT", "1");
    }
    let out = cmd.output().unwrap_or_else(|e| panic!("failed to run {:?}: {}", cmd, e));
    assert!(out.status.success(), "{:?} failed: {}", cmd,
        String::from_utf8_lossy(&out.stderr));
    if loud && !out.stderr.is_empty() {
        let name = cmd.get_program().to_string_lossy().to_string();
        for line in String::from_utf8_lossy(&out.stderr).lines() {
            eprintln!("  [{}] {}", name.rsplit('/').next().unwrap_or(&name), line);
        }
    }
    let text = String::from_utf8(out.stdout).unwrap();
    let line = text.lines().rev().find(|l| l.contains("solve_ms"))
        .unwrap_or_else(|| panic!("no protocol line from {:?}", cmd));
    let json: serde_json::Value = serde_json::from_str(line)
        .unwrap_or_else(|e| panic!("bad protocol line from {:?}: {} -- {}", cmd, e, line));
    let get = |key: &str| -> Option<f64> { json.get(key)?.as_f64() };

    let core = std::env::var("BENCH_CORE").unwrap();
    assert!(json["cpus_allowed"].as_str() == Some(core.as_str()),
        "{:?} not pinned to CPU {}: {}", cmd, core, line);

    // A first-iteration time is only meaningful if that iteration WAS one clean
    // iteration: a single attempt, accepted. Everything derived from it -- the
    // complete iteration above all, which is t(2) - t(1) -- inherits the lie
    // otherwise. Runners that report the counts are held to them.
    let first_clean = match (get("first_attempts"), get("first_accepted")) {
        (Some(a), Some(ok)) => a as usize == 1 && ok as usize == 1,
        _ => true, // runner does not report it; nothing to check against
    };
    let full_ms = match (get("second_run_ms"), get("second_accepted")) {
        (Some(ms), Some(acc)) if acc as usize >= 2 && first_clean => Some(ms),
        _ => None,
    };
    let first_iter_ms = if first_clean {
        get("first_iter_ms").expect("first_iter_ms")
    } else {
        f64::NAN
    };

    Protocol {
        solve_ms: get("solve_ms").expect("solve_ms"),
        first_iter_ms,
        iterations: get("iterations").expect("iterations") as usize,
        accepted: get("accepted").map(|v| v as usize),
        full_ms,
        iters: iterations(&json, line),
        json,
    }
}

/// The protocol line a Rust subprocess runner prints -- the twin of what
/// benchmarks/cpp/bench.h prints for the C++ ones. `full_ms` is omitted when
/// the probes could not produce a trustworthy one, which the parser above reads
/// as "not measurable".
pub fn protocol_line<S>(row: &crate::table::Row<S>) -> String {
    let cpus = std::fs::read_to_string("/proc/self/status")
        .unwrap()
        .lines()
        .find(|l| l.starts_with("Cpus_allowed_list"))
        .map(|l| l.split_whitespace().last().unwrap().to_string())
        .unwrap_or_else(|| "?".to_string());
    let second = match row.full_ms {
        Some(ms) => format!(", \"second_run_ms\": {:.3}, \"second_accepted\": 2", ms),
        None => String::new(),
    };
    // A first iteration that was not one clean accepted step reports nothing:
    // NaN would not survive JSON, and a number would be a lie.
    let first = if row.probe_first_ms.is_finite() {
        format!(", \"first_iter_ms\": {:.3}, \"first_attempts\": 1, \"first_accepted\": 1",
            row.probe_first_ms)
    } else {
        ", \"first_iter_ms\": 0, \"first_attempts\": 2, \"first_accepted\": 1".to_string()
    };
    format!(
        "{{\"solve_ms\": {:.3}{}, \"iterations\": {}, \"accepted\": {}{}{}, \
         \"peak_mb\": {:.1}, \"cpus_allowed\": \"{}\"}}",
        row.solve_ms, first, row.iterations,
        row.accepted.unwrap_or(row.iterations), second, iterations_json(&row.iters),
        crate::mem::peak_rss_mb(), cpus)
}

/// The `iter_ms` and `iter_clean` members of a protocol line, with their
/// leading comma; nothing for a row without iteration times.
fn iterations_json(iters: &[crate::probe::Iteration]) -> String {
    if iters.is_empty() {
        return String::new();
    }
    let ms: Vec<String> = iters.iter().map(|i| format!("{:.4}", i.ms)).collect();
    let clean: Vec<&str> = iters.iter().map(|i| if i.clean { "1" } else { "0" }).collect();
    format!(", \"iter_ms\": [{}], \"iter_clean\": [{}]", ms.join(", "), clean.join(", "))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::probe::Iteration;

    /// A protocol line's iterations parse back as they were written, and a
    /// line without them has none.
    #[test]
    fn iterations_round_trip_through_a_protocol_line() {
        let iters = vec![
            Iteration { ms: 7.25, clean: true },
            Iteration { ms: 1.5, clean: true },
            Iteration { ms: 3.125, clean: false },
        ];
        let line = format!("{{\"solve_ms\": 12.0{}}}", iterations_json(&iters));
        assert_eq!(line, "{\"solve_ms\": 12.0, \"iter_ms\": [7.2500, 1.5000, 3.1250], \"iter_clean\": [1, 1, 0]}");
        let json: serde_json::Value = serde_json::from_str(&line).unwrap();
        assert_eq!(iterations(&json, &line), iters);

        let bare: serde_json::Value = serde_json::from_str("{\"solve_ms\": 12.0}").unwrap();
        assert_eq!(iterations(&bare, ""), []);
        assert_eq!(iterations_json(&[]), "");
    }

    /// Lists of different lengths are a broken line, not a shorter solve.
    #[test]
    fn mismatched_iteration_lists_are_an_error() {
        let line = "{\"iter_ms\": [1.0, 2.0], \"iter_clean\": [1]}";
        let json: serde_json::Value = serde_json::from_str(line).unwrap();
        assert!(std::panic::catch_unwind(|| iterations(&json, line)).is_err());
    }
}
