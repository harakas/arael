// Attempt counting for factrs, shared by every benchmark that runs it.
//
// factrs's LM keeps its damping retry loop INSIDE step(): a rejected step
// multiplies lambda and re-solves the damped system -- another full
// factorization -- without ever returning. Its iteration count and its
// on_step observers therefore see accepted steps only, and the retries are
// invisible while still being paid for.
//
// Counting the linear solves recovers them: factrs issues exactly one solve
// per attempt, so solves = accepted + retries. The work is still factrs's own
// CholeskySolver -- this only wraps it to count. Gauss-Newton has no retry
// loop, so there its attempts always equal its steps.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use factrs::dtype;
use factrs::containers::Values;
use factrs::linear::{CholeskySolver, LinearSolver};
use factrs::optimizers::OptObserver;
use faer23::sparse::SparseColMatRef;
use faer23::{Mat, MatRef};

static STEPS: AtomicUsize = AtomicUsize::new(0);
static SOLVES: AtomicUsize = AtomicUsize::new(0);
/// When each accepted step ended, and the linear solves counted by then.
static MARKS: Mutex<Vec<(Instant, usize)>> = Mutex::new(Vec::new());

/// Accepted steps: factrs notifies observers once per accepted step(). Each
/// is also noted with its time, for [`iterations_since`].
pub struct StepCounter;

impl OptObserver for StepCounter {
    fn on_step(&self, _values: &Values, _time: i64) {
        STEPS.fetch_add(1, Ordering::Relaxed);
        MARKS.lock().unwrap().push((Instant::now(), SOLVES.load(Ordering::Relaxed)));
    }
}

/// The iterations of the solve that started at `start` with the counts
/// `before` ([`counts`]): one per accepted step, from the end of the step
/// before -- the solve's start, for the first -- to its own end, clean when
/// it took one linear solve. Forgets the steps noted so far.
pub fn iterations_since(start: Instant, before: (usize, usize)) -> Vec<crate::probe::Iteration> {
    let marks = std::mem::take(&mut *MARKS.lock().unwrap());
    let (mut last, mut solves) = (start, before.1);
    marks
        .into_iter()
        .filter(|&(at, _)| at >= start)
        .map(|(at, solved)| {
            let iteration = crate::probe::Iteration {
                ms: at.duration_since(last).as_secs_f64() * 1e3,
                clean: solved - solves == 1,
            };
            (last, solves) = (at, solved);
            iteration
        })
        .collect()
}

/// factrs's own Cholesky solver, wrapped to count the systems it is handed.
#[derive(Default)]
pub struct CountingSolver(CholeskySolver);

impl LinearSolver for CountingSolver {
    fn solve_symmetric(
        &mut self,
        a: SparseColMatRef<usize, dtype>,
        b: MatRef<dtype>,
    ) -> Mat<dtype> {
        SOLVES.fetch_add(1, Ordering::Relaxed);
        self.0.solve_symmetric(a, b)
    }

    fn solve_lst_sq(
        &mut self,
        a: SparseColMatRef<usize, dtype>,
        b: MatRef<dtype>,
    ) -> Mat<dtype> {
        SOLVES.fetch_add(1, Ordering::Relaxed);
        self.0.solve_lst_sq(a, b)
    }
}

/// Steps and solves counted so far, for differencing across one solve.
pub fn counts() -> (usize, usize) {
    (STEPS.load(Ordering::Relaxed), SOLVES.load(Ordering::Relaxed))
}

/// Accepted steps and total attempts between two [`counts`] readings.
pub fn since(before: (usize, usize)) -> (usize, usize) {
    let (steps, solves) = counts();
    (steps - before.0, solves - before.1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each step observed since the solve started is one iteration, clean
    /// when one linear solve came before it and a retry otherwise; a step
    /// noted before the start is left out, and the notes do not carry over.
    #[test]
    fn observed_steps_become_iterations() {
        let values = Values::new();
        StepCounter.on_step(&values, 0); // an earlier solve's
        std::thread::sleep(std::time::Duration::from_millis(1));
        let before = counts();
        let start = Instant::now();
        for solves in [1, 3, 1] {
            SOLVES.fetch_add(solves, Ordering::Relaxed);
            StepCounter.on_step(&values, 0);
        }
        let iters = iterations_since(start, before);
        assert_eq!(iters.iter().map(|i| i.clean).collect::<Vec<_>>(), [true, false, true]);
        assert!(iters.iter().all(|i| i.ms >= 0.0));
        assert_eq!(since(before), (3, 5));
        assert_eq!(iterations_since(start, before), []);
    }
}
