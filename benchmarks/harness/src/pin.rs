// Core pinning, and the thread-pool muzzle that has to come with it.
//
// The benchmark measures every solver on the same hardware. Each system here can
// be told to use threads (rayon, OpenMP, Eigen's, CHOLMOD's), and a system that
// quietly spreads over eight cores is not comparable to one that does not -- so
// they all get the same cores and the same thread cap, and the pin is ASSERTED in
// every subprocess, not assumed (see external.rs).
//
// BENCH_THREADS is the one knob: it sizes the pinned core count, every thread
// pool's cap, AND arael's LmConfig::num_threads. Default 1, which is the
// single-core comparison every committed number was measured under. 0 means every
// core. BENCH_PIN=0 keeps the caps and drops the pin. Idle library threads are
// told to sleep (NO_SPIN), so no system's workers spin on the pinned cores.

/// Threads -- and cores -- every system gets. 1 by default; 0 means every core.
///
/// After [`enforce_cores`] this is the RESOLVED count: it rewrites BENCH_THREADS
/// with the number actually pinned, so 0 reads back as the real core count.
pub fn threads() -> usize {
    threads_or(1)
}

/// BENCH_THREADS, `default` when unset, for a tool that does not pin
/// ([`enforce_cores`]). A value that is not a count stops the run.
///
/// ```ignore
/// let cpu_threads = bench_harness::pin::threads_or(8);
/// ```
pub fn threads_or(default: usize) -> usize {
    crate::env::parsed("BENCH_THREADS", "a thread count").unwrap_or(default)
}

/// Whether the run pins to cores: BENCH_PIN, on unless it says 0.
pub fn pinned() -> bool {
    pin_from(std::env::var("BENCH_PIN").ok().as_deref())
}

fn pin_from(value: Option<&str>) -> bool {
    value.map(str::trim) != Some("0")
}

/// Pin this process (and everything it spawns) to `BENCH_THREADS` cores, and hold
/// every thread pool to the same number, with idle threads sleeping ([`NO_SPIN`]).
/// Exports BENCH_CORE for the subprocess assert. Under BENCH_PIN=0 the caps and
/// the no-spin settings still apply and the mask is the inherited one.
pub fn enforce_cores() {
    let total = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let n = match threads() {
        0 => total,
        n => n.min(total),
    };
    // Resolved, so threads() reads back a real count and every reader agrees --
    // arael's num_threads included.
    std::env::set_var("BENCH_THREADS", n.to_string());

    // Same budget for everyone. A system given eight threads is not comparable to
    // one given one, whichever way the result falls.
    for var in [
        "RAYON_NUM_THREADS",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "TBB_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ] {
        std::env::set_var(var, n.to_string());
    }

    // Idle library threads sleep, every system's alike: a worker that spins
    // takes a pinned core from a thread with work. A value already in the
    // environment stays.
    for (var, value) in unset_no_spin(|name| std::env::var_os(name).is_some()) {
        std::env::set_var(var, value);
    }

    // The LAST n cores: core 0 preferentially receives timer ticks and IRQs, so a
    // benchmark that lands there shares its core with kernel housekeeping.
    // Linux only: the other platforms have no affinity call, so the thread
    // caps above are all the budget there is.
    // The cores are counted in the set the process may run on, so a run
    // started under `taskset` stays inside it.
    #[cfg(target_os = "linux")]
    if pinned() {
        unsafe {
            let size = std::mem::size_of::<libc::cpu_set_t>();
            let mut allowed_set: libc::cpu_set_t = std::mem::zeroed();
            assert_eq!(libc::sched_getaffinity(0, size, &mut allowed_set), 0, "cannot read the allowed cores");
            let allowed: Vec<usize> = (0..libc::CPU_SETSIZE as usize).filter(|&c| libc::CPU_ISSET(c, &allowed_set)).collect();
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            libc::CPU_ZERO(&mut set);
            for &c in last_cores(&allowed, n) {
                libc::CPU_SET(c, &mut set);
            }
            assert_eq!(
                libc::sched_setaffinity(0, size, &set),
                0,
                "cannot pin to the last {n} of the allowed cores {allowed:?}"
            );
        }
    }

    // Export what the KERNEL calls this mask, not what we think it should be
    // called: the subprocess assert compares its own Cpus_allowed_list against
    // this string, so both have to come from the same formatter.
    std::env::set_var("BENCH_CORE", cpus_allowed());
}

/// This process's `Cpus_allowed_list`, in the kernel's own formatting -- "7" for
/// one core, "4-7" for a range. The C++ runners read the same field.
pub fn cpus_allowed() -> String {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("Cpus_allowed_list:"))
                .map(|l| l.split_whitespace().last().unwrap_or("?").to_string())
        })
        .unwrap_or_else(|| "?".to_string())
}

/// The settings that put idle library threads to sleep instead of spinning:
/// OpenMP's (Ceres's CHOLMOD) and OpenBLAS's pthread workers (`2^4` cycles of
/// spinning, the least it takes). Pinned to eight cores with them spinning,
/// Ceres runs its iteration 2 to 3 times slower.
pub const NO_SPIN: [(&str, &str); 2] = [("OMP_WAIT_POLICY", "passive"), ("OPENBLAS_THREAD_TIMEOUT", "4")];

/// The [`NO_SPIN`] settings whose variable is not `set`.
fn unset_no_spin(set: impl Fn(&str) -> bool) -> Vec<(&'static str, &'static str)> {
    NO_SPIN.into_iter().filter(|(var, _)| !set(var)).collect()
}

/// The last `n` of the `allowed` cores (ascending), all of them when there
/// are fewer.
fn last_cores(allowed: &[usize], n: usize) -> &[usize] {
    &allowed[allowed.len().saturating_sub(n)..]
}

#[cfg(test)]
mod tests {
    use super::{last_cores, pin_from, unset_no_spin, NO_SPIN};

    /// Every no-spin setting is made unless its variable is already set:
    /// a value given in the environment wins.
    #[test]
    fn the_no_spin_settings_keep_a_given_value() {
        assert_eq!(unset_no_spin(|_| false), NO_SPIN.to_vec());
        assert_eq!(unset_no_spin(|v| v == "OMP_WAIT_POLICY"), vec![("OPENBLAS_THREAD_TIMEOUT", "4")]);
        assert!(unset_no_spin(|_| true).is_empty());
    }

    /// The pinned cores are the last of the allowed set, not the last core
    /// numbers: under `taskset -c 7` the one core is 7.
    #[test]
    fn the_pinned_cores_are_the_last_allowed_ones() {
        assert_eq!(last_cores(&[0, 1, 2, 3, 4, 5, 6, 7], 4), &[4, 5, 6, 7]);
        assert_eq!(last_cores(&[7], 1), &[7]);
        assert_eq!(last_cores(&[2, 5, 9], 2), &[5, 9]);
        assert_eq!(last_cores(&[2, 5], 4), &[2, 5]);
    }

    #[test]
    fn the_pin_is_on_unless_bench_pin_says_zero() {
        assert!(pin_from(None));
        assert!(pin_from(Some("1")));
        assert!(pin_from(Some("")));
        assert!(pin_from(Some("yes")));
        assert!(!pin_from(Some("0")));
        assert!(!pin_from(Some(" 0 ")));
    }
}
