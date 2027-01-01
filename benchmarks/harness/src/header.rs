// The configuration header a benchmark prints at startup: one line per
// setting, with the environment variable that changes it in brackets.
//
// The values are read from the objects the run uses, not from the
// environment again, so the header says what ran.

pub struct Header {
    title: String,
    lines: Vec<(String, String)>,
}

impl Header {
    pub fn new(title: &str) -> Self {
        Header { title: title.to_string(), lines: Vec::new() }
    }

    pub fn line(mut self, key: &str, value: impl std::fmt::Display) -> Self {
        self.lines.push((key.to_string(), value.to_string()));
        self
    }

    /// The `rounds` line ([`rounds_value`]).
    pub fn rounds(self, rounds: usize) -> Self {
        self.line("rounds", rounds_value(rounds))
    }

    /// The `systems` line: the row filter ([`crate::env::systems_value`]).
    pub fn systems(self) -> Self {
        self.line("systems", crate::env::systems_value())
    }

    /// The `ceres` line ([`crate::ceres::header_value`]): the Ceres build of
    /// the runner `name`.
    pub fn ceres(self, name: &str) -> Self {
        let runner = crate::ceres::runner(name);
        let features = crate::ceres::features(&runner);
        self.line("ceres", crate::ceres::header_value(&runner, features.as_ref()))
    }

    /// The `cunls` line ([`crate::cunls::header_value`]): the cuNLS build of
    /// the runner `name`.
    pub fn cunls(self, name: &str) -> Self {
        self.line("cunls", crate::cunls::header_value(name))
    }

    /// The `arael gpu` and `arael f32 factor` lines
    /// ([`crate::arael::gpu_value`], [`crate::arael::f32_factor_value`]).
    pub fn gpu(self) -> Self {
        self.line("arael gpu", crate::arael::gpu_value()).line("arael f32 factor", crate::arael::f32_factor_value())
    }

    /// The `solver verbose` line: VERBOSE and TIMING.
    pub fn verbose(self) -> Self {
        let on_off = |on: bool| if on { "on" } else { "off" };
        self.line(
            "solver verbose",
            format!("{} [VERBOSE], per-solve timing {} [TIMING]", on_off(crate::env::verbose()), on_off(crate::env::timing())),
        )
    }

    /// The `memory pass` line: BENCH_NO_MEM.
    pub fn memory(self) -> Self {
        self.line("memory pass", format!("{} [BENCH_NO_MEM]", if crate::env::memory_pass() { "on" } else { "off" }))
    }

    /// The `pinned to core` line ([`core_value`]), the `idle threads` line
    /// ([`idle_value`]) and the `malloc` line ([`malloc_value`]).
    pub fn core(self) -> Self {
        let core = std::env::var("BENCH_CORE").unwrap_or_else(|_| "?".to_string());
        let idle = idle_value(|var| std::env::var(var).ok());
        self.line("pinned to core", core_value(&core, crate::pin::threads(), crate::pin::pinned()))
            .line("idle threads", idle)
            .line("malloc", malloc_value(std::env::var("GLIBC_TUNABLES").ok().as_deref()))
    }

    pub fn print(&self) {
        println!("=== {} configuration ===", self.title);
        let w = self.lines.iter().map(|(k, _)| k.len()).max().unwrap_or(0);
        for (key, value) in &self.lines {
            println!("{:<w$} : {}", key, value, w = w);
        }
    }
}

/// The pin line's value: the cores the run is held to (`core`, as the
/// kernel names them), or that it is not pinned, and the thread count
/// every thread pool is capped at.
fn core_value(core: &str, threads: usize, pinned: bool) -> String {
    if pinned {
        format!("{core} (every thread pool capped at {threads}) [BENCH_THREADS, BENCH_PIN]")
    } else {
        format!("no, BENCH_PIN=0 (cpus allowed {core}; every thread pool capped at {threads}) [BENCH_THREADS]")
    }
}

/// The idle threads line's value: each [`crate::pin::NO_SPIN`] variable as
/// the run has it (`get`), and whether that is the no-spin setting.
fn idle_value(get: impl Fn(&str) -> Option<String>) -> String {
    let settings: Vec<String> = crate::pin::NO_SPIN
        .iter()
        .map(|(var, value)| match get(var) {
            Some(v) if v == *value => format!("{var}={v}"),
            Some(v) => format!("{var}={v} (not {value})"),
            None => format!("{var} unset"),
        })
        .collect();
    format!("{} [{}]", settings.join(", "), crate::pin::NO_SPIN.map(|(var, _)| var).join(", "))
}

/// The malloc line's value: the settings of glibc's malloc in
/// `GLIBC_TUNABLES`, which the C++ runners inherit, or that it has none.
fn malloc_value(tunables: Option<&str>) -> String {
    let settings: Vec<&str> = tunables
        .unwrap_or("")
        .split(':')
        .filter_map(|setting| setting.strip_prefix("glibc.malloc."))
        .collect();
    let settings = if settings.is_empty() { "the system's defaults".to_string() } else { settings.join(", ") };
    format!("{settings} [GLIBC_TUNABLES]")
}

/// The rounds line's value: how many interleaved rounds, how many
/// sub-rounds each probe runs (or none: the solve alone), the full
/// solve's cap when set, and which of its iterations full-iter is taken
/// from.
///
/// ```ignore
/// println!("rounds : {}", bench_harness::header::rounds_value(5));
/// ```
pub fn rounds_value(rounds: usize) -> String {
    let probes = if crate::solver::solve_only() {
        "the full solve alone, no warmup or probes [BENCH_SOLVE_ONLY]".to_string()
    } else {
        format!("{} probe sub-rounds per round", crate::probe::PROBE_SUBROUNDS)
    };
    let cap = match crate::solver::max_iters() {
        Some(n) => format!(", the full solve held to {} iteration{}: a diagnostic [BENCH_MAX_ITERS]", n, if n == 1 { "" } else { "s" }),
        None => String::new(),
    };
    format!("{} [ROUNDS], {}{}, {}", rounds, probes, cap, span_value(crate::env::iter_span()))
}

/// Which iterations of the full solve full-iter is taken from, for the
/// rounds line.
fn span_value(span: usize) -> String {
    match span {
        1 => "full-iter from iteration 2 [BENCH_ITER_SPAN]".to_string(),
        n => format!("full-iter from iterations 2 to {} [BENCH_ITER_SPAN]", n + 1),
    }
}

/// "run" or "skipped", for an optional system.
pub fn on_off(skipped: bool) -> &'static str {
    if skipped { "skipped" } else { "run" }
}

#[cfg(test)]
mod tests {
    use super::{core_value, idle_value, malloc_value, span_value};

    /// The malloc line names malloc's settings alone, and says when there
    /// are none.
    #[test]
    fn the_malloc_line_names_the_settings() {
        assert_eq!(malloc_value(None), "the system's defaults [GLIBC_TUNABLES]");
        assert_eq!(malloc_value(Some("glibc.pthread.rseq=0")), "the system's defaults [GLIBC_TUNABLES]");
        assert_eq!(
            malloc_value(Some("glibc.malloc.arena_max=1:glibc.pthread.rseq=0:glibc.malloc.top_pad=8")),
            "arena_max=1, top_pad=8 [GLIBC_TUNABLES]"
        );
    }

    /// The idle threads line names each variable's value, and marks one
    /// given in the environment that is not the no-spin setting.
    #[test]
    fn the_idle_line_marks_a_spinning_setting() {
        let set = |var: &str| Some(if var == "OMP_WAIT_POLICY" { "passive" } else { "4" }.to_string());
        assert_eq!(
            idle_value(set),
            "OMP_WAIT_POLICY=passive, OPENBLAS_THREAD_TIMEOUT=4 [OMP_WAIT_POLICY, OPENBLAS_THREAD_TIMEOUT]"
        );
        let active = |var: &str| (var == "OMP_WAIT_POLICY").then(|| "active".to_string());
        assert_eq!(
            idle_value(active),
            "OMP_WAIT_POLICY=active (not passive), OPENBLAS_THREAD_TIMEOUT unset [OMP_WAIT_POLICY, OPENBLAS_THREAD_TIMEOUT]"
        );
    }

    /// The span is named by the iterations it covers: the second alone, or
    /// the second up to the last one counted.
    #[test]
    fn the_span_names_its_iterations() {
        assert_eq!(span_value(1), "full-iter from iteration 2 [BENCH_ITER_SPAN]");
        assert_eq!(span_value(4), "full-iter from iterations 2 to 5 [BENCH_ITER_SPAN]");
    }

    /// The pin line names the thread count the run resolved to, pinned or
    /// not.
    #[test]
    fn the_pin_line_reports_the_resolved_thread_count() {
        assert_eq!(core_value("12-15", 4, true), "12-15 (every thread pool capped at 4) [BENCH_THREADS, BENCH_PIN]");
        let free = core_value("0-15", 4, false);
        assert!(free.starts_with("no, BENCH_PIN=0") && free.contains("capped at 4"), "{free}");
    }
}
