// Peak memory.
//
// VmHWM is a high-water mark for the whole PROCESS, so solvers that share one
// contaminate each other's peak: the second solver inherits the first's, and an
// allocator that retains freed pages hides the difference entirely. Each system
// is therefore measured in a process of its own, running the solve alone.

/// Peak resident set of this process, in MB: VmHWM on Linux, `getrusage`'s
/// `ru_maxrss` elsewhere.
pub fn peak_rss_mb() -> f64 {
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").expect("read /proc/self/status");
        let kb: f64 = status
            .lines()
            .find_map(|l| l.strip_prefix("VmHWM:"))
            .and_then(|v| v.split_whitespace().next())
            .and_then(|v| v.parse().ok())
            .expect("no VmHWM");
        kb / 1024.0
    }
    #[cfg(not(target_os = "linux"))]
    {
        // SAFETY: getrusage fills the struct it is given.
        let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
        let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
        assert_eq!(rc, 0, "getrusage: {}", std::io::Error::last_os_error());
        // bytes on macOS, kilobytes on the BSDs
        let kb = if cfg!(target_os = "macos") { usage.ru_maxrss as f64 / 1024.0 } else { usage.ru_maxrss as f64 };
        kb / 1024.0
    }
}

/// Run this executable again in memory-measurement mode and read back the peak
/// it printed. `env` names the variable the child checks to know which system to
/// run alone. A child that fails or prints no peak is reported on stderr, with
/// the end of its output, and gives `None`.
///
/// BENCH_MEM_EXE=<path> measures with a different binary instead of this one. A
/// build with optional C backends linked in (Eigen, CHOLMOD and their BLAS/
/// LAPACK/gfortran stack) carries a few MB of shared-library baseline in every
/// row's VmHWM that a pure-Rust deployment would not, so a feature build sources
/// its Rust rows' memory from a clean default build.
pub fn measure(env: &str, which: &str, extra: &[(&str, &str)]) -> Option<f64> {
    let exe = match std::env::var("BENCH_MEM_EXE") {
        Ok(alt) => std::path::PathBuf::from(alt),
        Err(_) => std::env::current_exe().ok()?,
    };
    let mut cmd = std::process::Command::new(exe);
    cmd.env(env, which);
    for (k, v) in extra {
        cmd.env(k, v);
    }
    let out = match cmd.output() {
        Ok(out) => out,
        Err(e) => {
            eprintln!("memory pass of {which}: the child did not start: {e}");
            return None;
        }
    };
    let peak = String::from_utf8_lossy(&out.stdout)
        .lines()
        .rev()
        .find_map(|l| l.strip_prefix("PEAK_MB "))
        .and_then(|v| v.trim().parse().ok());
    if !out.status.success() || peak.is_none() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let tail: Vec<&str> = stderr.lines().rev().take(3).collect();
        eprintln!("memory pass of {which}: the child failed ({}), no peak: {}", out.status,
            tail.into_iter().rev().collect::<Vec<_>>().join(" | "));
        return None;
    }
    peak
}

/// Printed by the child in memory-measurement mode; read by [`measure`].
pub fn report_peak() {
    println!("PEAK_MB {:.1}", peak_rss_mb());
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The peak is the process's resident high-water mark on every system:
    /// it covers the pages an allocation touches, and never falls.
    #[test]
    fn the_peak_covers_touched_memory() {
        let before = peak_rss_mb();
        assert!(before > 0.0, "a peak of {before} MB");
        let mut v = vec![0u8; 256 << 20];
        for b in v.iter_mut().step_by(4096) {
            *b = 1;
        }
        std::hint::black_box(&v);
        let after = peak_rss_mb();
        assert!(after >= before && after >= 256.0, "the peak went {before} -> {after} MB over 256 MB touched");
    }
}
