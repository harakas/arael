// Timing probes, and the rules for when a probe's number means anything.

use std::time::{Duration, Instant};

/// Repeat `f` until `budget` elapses -- at least once, never more than `cap`
/// times -- and return the median wall-clock milliseconds together with the
/// repetition count. Covariance measurements span microseconds (one marginal) to
/// seconds (a cross-library dense solve), so a fixed rep count either wastes time
/// or rests the median on a single noisy sample; a time budget adapts, and
/// reporting the count lets the reader see how many samples back each number.
pub fn median_ms(budget: Duration, cap: usize, mut f: impl FnMut()) -> (f64, usize) {
    let mut samples: Vec<f64> = Vec::new();
    let start = Instant::now();
    while samples.len() < cap {
        let t = Instant::now();
        f();
        samples.push(t.elapsed().as_secs_f64() * 1e3);
        if start.elapsed() >= budget {
            break;
        }
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mid = samples.len() / 2;
    let median = if samples.len() % 2 == 0 {
        (samples[mid - 1] + samples[mid]) / 2.0
    } else {
        samples[mid]
    };
    (median, samples.len())
}

/// Sub-rounds per probe: within a round the reported time is the fastest of
/// these.
///
/// For a row without iteration times ([`Iteration`]) one complete iteration
/// is read off as t(2 iterations) - t(1 iteration). Differencing two noisy
/// measurements amplifies the noise, so within a round each side is a minimum
/// before the subtraction rather than a single sample, and over the rounds
/// the table takes the median of the differences ([`median`]).
pub const PROBE_SUBROUNDS: usize = 2;

/// One iteration of a solve, timed from inside it: from the end of the
/// iteration before -- the solve's start, for the first -- to its own end.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Iteration {
    pub ms: f64,
    /// One accepted step. An iteration that retried at another damping, or
    /// whose step was rejected, holds wasted factorizations.
    pub clean: bool,
}

/// What one COMPLETE iteration cost in one solve: the median time of its
/// iterations from the second on, `span` of them at most, up to the first
/// that was not clean. The first iteration carries the setup and is never
/// among them.
///
/// `None` unless the first and the second iteration were both clean.
pub fn iteration_ms(iters: &[Iteration], span: usize) -> Option<f64> {
    let (first, later) = iters.split_first()?;
    if !first.clean {
        return None;
    }
    let run: Vec<f64> = later.iter().take_while(|i| i.clean).take(span).map(|i| i.ms).collect();
    (!run.is_empty()).then(|| median(&run))
}

/// A solve's [`Iteration`]s from the marks of a hook that fires once per
/// attempt -- one linear solve -- with whether the attempt's step was
/// accepted. An iteration ends with its accepted attempt and is clean when
/// that was its only one; attempts after the last accepted one make a last
/// iteration that is not clean.
pub fn iterations_from_attempts(start: Instant, attempts: &[(Instant, bool)]) -> Vec<Iteration> {
    let mut iters = Vec::new();
    let mut last = start;
    let mut retried = false;
    for &(at, accepted) in attempts {
        if accepted {
            iters.push(Iteration { ms: at.duration_since(last).as_secs_f64() * 1e3, clean: !retried });
            last = at;
            retried = false;
        } else {
            retried = true;
        }
    }
    if let (true, Some(&(at, _))) = (retried, attempts.last()) {
        iters.push(Iteration { ms: at.duration_since(last).as_secs_f64() * 1e3, clean: false });
    }
    iters
}

/// The median of `v`; NaN when it is empty.
pub fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    match s.len() {
        0 => f64::NAN,
        n if n % 2 == 0 => (s[n / 2 - 1] + s[n / 2]) / 2.0,
        n => s[n / 2],
    }
}

/// Fewest samples [`median_error`] gives a figure for.
pub const MEDIAN_ERROR_MIN: usize = 4;

/// The standard error of the median of `v`, or `None` with fewer than
/// [`MEDIAN_ERROR_MIN`] samples.
///
/// The spread is taken from the median absolute deviation, which a few
/// disturbed rounds do not move, scaled to a standard deviation as for a
/// normal distribution; the median of `n` such samples then has a standard
/// error of 1.2533 standard deviations over the square root of `n`.
pub fn median_error(v: &[f64]) -> Option<f64> {
    if v.len() < MEDIAN_ERROR_MIN {
        return None;
    }
    let m = median(v);
    let deviations: Vec<f64> = v.iter().map(|x| (x - m).abs()).collect();
    Some(1.2533 * 1.4826 * median(&deviations) / (v.len() as f64).sqrt())
}

/// A first-iteration time means something only if that iteration WAS one
/// iteration: a single attempt, accepted. An iteration that rejected a step is
/// mostly wasted factorizations -- g2o at the wrong damping burned six trials in
/// its first iteration on sphere2500 -- and every number derived from it,
/// full-iter above all, inherits that. Returns NaN otherwise; the table prints
/// NaN as "-".
pub fn first_iter_ms(ms: f64, attempts: usize, accepted: usize) -> f64 {
    if attempts == 1 && accepted == 1 { ms } else { f64::NAN }
}

/// t(2 iterations), or `None` when it cannot be differenced against a clean
/// t(1): either the first iteration was not clean, or the second step was a
/// damping retry rather than an accepted step.
pub fn two_iter_ms(ms: f64, first_iter_ms: f64, two_accepted: usize) -> Option<f64> {
    (first_iter_ms.is_finite() && two_accepted >= 2).then_some(ms)
}

/// A measured millisecond value, or "-" when the harness could not measure it
/// cleanly. Two decimals, like ms/iter and full-iter: on the small scenes a
/// whole column of solves lands under a millisecond, where one decimal
/// rounds distinct systems onto the same number.
pub fn fmt_ms(v: f64) -> String {
    if v.is_finite() { format!("{:.2}", v) } else { "-".to_string() }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn its(v: &[(f64, bool)]) -> Vec<Iteration> {
        v.iter().map(|&(ms, clean)| Iteration { ms, clean }).collect()
    }

    /// The figure of one solve is its second iteration with a span of 1, and
    /// the median of that many iterations from the second on with a longer
    /// one; the first iteration, which carries the setup, is never in it.
    #[test]
    fn iteration_ms_takes_the_span_from_the_second_iteration() {
        let solve = its(&[(50.0, true), (4.0, true), (6.0, true), (5.0, true), (9.0, true)]);
        assert_eq!(iteration_ms(&solve, 1), Some(4.0));
        assert_eq!(iteration_ms(&solve, 2), Some(5.0));
        assert_eq!(iteration_ms(&solve, 3), Some(5.0));
        assert_eq!(iteration_ms(&solve, 100), Some(5.5));
    }

    /// The span ends at the first iteration that was not clean, and there is
    /// no figure when the first or the second was not, or without a second.
    #[test]
    fn iteration_ms_stops_at_a_retry_and_needs_two_clean_iterations() {
        let late_retry = its(&[(50.0, true), (4.0, true), (6.0, true), (30.0, false), (5.0, true)]);
        assert_eq!(iteration_ms(&late_retry, 100), Some(5.0));
        assert_eq!(iteration_ms(&its(&[(50.0, false), (4.0, true)]), 1), None);
        assert_eq!(iteration_ms(&its(&[(50.0, true), (9.0, false), (4.0, true)]), 3), None);
        assert_eq!(iteration_ms(&its(&[(50.0, true)]), 1), None);
        assert_eq!(iteration_ms(&[], 1), None);
    }

    /// Attempts group into iterations at each accepted one: a rejected
    /// attempt's time goes to the iteration its retry completes, which is
    /// then not clean, and attempts left over at the end make a last
    /// iteration that is not clean.
    #[test]
    fn attempts_group_into_iterations() {
        let start = Instant::now();
        let at = |ms: u64| start + Duration::from_millis(ms);
        let iters = iterations_from_attempts(
            start,
            &[(at(10), true), (at(13), true), (at(15), false), (at(19), true), (at(22), false), (at(23), false)],
        );
        let want = its(&[(10.0, true), (3.0, true), (6.0, false), (4.0, false)]);
        assert_eq!(iters.len(), want.len());
        for (got, want) in iters.iter().zip(&want) {
            assert!((got.ms - want.ms).abs() < 1e-9 && got.clean == want.clean, "{got:?} against {want:?}");
        }
        assert_eq!(iterations_from_attempts(start, &[]), []);
    }

    /// The median of an odd count is its middle value, of an even count the
    /// mean of the two middle ones, whatever the order; none of nothing.
    #[test]
    fn median_of_odd_even_and_empty() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[4.0, 1.0, 3.0, 2.0]), 2.5);
        assert_eq!(median(&[7.0]), 7.0);
        assert!(median(&[]).is_nan());
    }

    /// The error of a median shrinks with the square root of the sample
    /// count, ignores a disturbed sample, and is not given for a handful.
    #[test]
    fn median_error_follows_the_spread_and_the_count() {
        assert_eq!(median_error(&[1.0, 2.0, 3.0]), None);
        // deviations from the median 3: 2 1 0 1 2, their median 1
        let five = median_error(&[1.0, 2.0, 3.0, 4.0, 5.0]).unwrap();
        assert!((five - 1.2533 * 1.4826 / 5f64.sqrt()).abs() < 1e-12, "{five}");
        // one sample far out moves neither the median nor the deviation
        let disturbed = median_error(&[1.0, 2.0, 3.0, 4.0, 500.0]).unwrap();
        assert_eq!(disturbed, five);
        // four times the samples, half the error
        let twenty: Vec<f64> = (0..20).map(|i| 1.0 + (i % 5) as f64).collect();
        let e20 = median_error(&twenty).unwrap();
        assert!((e20 - five / 2.0).abs() < 1e-12, "{e20} against {five}");
        // no spread, no error
        assert_eq!(median_error(&[2.0; 8]), Some(0.0));
    }
}
