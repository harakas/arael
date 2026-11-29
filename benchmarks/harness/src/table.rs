// The results table: one cell per system, its solve time minimized over
// interleaved rounds, its first and its complete iteration their medians,
// validated against the common optimum, printed.
//
// A benchmark differs in what a solution IS (2D poses, SE3 poses, poses plus
// landmarks, cameras plus points) and in how to score one. It does not differ in
// what a results table is. Keeping a copy per benchmark is how the Ceres
// iteration-0 discount and the "-" rule for an unclean first iteration each
// landed in one benchmark and not the others.

use std::collections::BTreeSet;

use crate::probe::{fmt_ms, Iteration};

/// What one system's run reports.
pub struct Row<S> {
    pub solve_ms: f64,
    /// t(1 iteration): a solve capped at one iteration. NaN when that
    /// iteration was not one clean accepted step -- see
    /// [`crate::probe::first_iter_ms`].
    pub probe_first_ms: f64,
    /// Attempts: accepted steps plus damping retries, each of which costs a
    /// factorization.
    pub iterations: usize,
    /// Accepted steps, where the system reports them apart from attempts.
    pub accepted: Option<usize>,
    /// t(2 iterations); `None` when the pair cannot be differenced.
    pub full_ms: Option<f64>,
    /// Every iteration of the full solve, timed from inside it; empty for a
    /// runner without an iteration hook.
    pub iters: Vec<Iteration>,
    /// One complete iteration as each round measured it
    /// ([`Self::round_iter_ms`]). The table fills it as it records the
    /// rounds; a row as a runner hands it over has none.
    pub iter_rounds: Vec<f64>,
    /// The first iteration as each round measured it
    /// ([`Self::round_first_ms`]), filled like `iter_rounds`.
    pub first_rounds: Vec<f64>,
    /// Peak resident set, measured in a process of its own -- VmHWM is a
    /// process-wide high-water mark, so solvers sharing a process contaminate
    /// each other's peak.
    pub peak_mb: Option<f64>,
    /// An inexact linear solver: conjugate gradients rather than a
    /// factorization. Its iterations are not equal-cost -- the inner solve
    /// gets harder as the outer one converges -- so one iteration does not
    /// stand for the rest and the table prints "-" for full-iter.
    pub inexact: bool,
    /// The solver's own report of the full solve `solve_ms` timed, printed
    /// under the row.
    pub report: Option<String>,
    /// What the full solve did on the GPU it was given, one line printed
    /// under the row; `None` for a row without a GPU.
    pub gpu: Option<String>,
    pub solution: S,
}

impl<S> Row<S> {
    /// A system that reports only its outer iteration count.
    pub fn new(solve_ms: f64, probe_first_ms: f64, iterations: usize, solution: S) -> Self {
        Row {
            solve_ms,
            probe_first_ms,
            iterations,
            accepted: None,
            full_ms: None,
            iters: Vec::new(),
            iter_rounds: Vec::new(),
            first_rounds: Vec::new(),
            peak_mb: None,
            inexact: false,
            report: None,
            gpu: None,
            solution,
        }
    }

    pub fn report(mut self, report: Option<String>) -> Self {
        self.report = report;
        self
    }

    pub fn gpu(mut self, gpu: Option<String>) -> Self {
        self.gpu = gpu;
        self
    }

    /// Mark the row as solved by an inexact (conjugate-gradient) route -- see
    /// [`Self::inexact`].
    pub fn inexact(mut self, inexact: bool) -> Self {
        self.inexact = inexact;
        self
    }

    pub fn accepted(mut self, accepted: usize) -> Self {
        self.accepted = Some(accepted);
        self
    }

    pub fn full_ms(mut self, full_ms: Option<f64>) -> Self {
        self.full_ms = full_ms;
        self
    }

    pub fn iters(mut self, iters: Vec<Iteration>) -> Self {
        self.iters = iters;
        self
    }

    /// One complete iteration as this round measured it.
    ///
    /// From the full solve's iteration times where the runner has them: the
    /// median of `span` iterations from the second on
    /// ([`crate::probe::iteration_ms`]), `None` when the first two were not
    /// both clean. Otherwise the probes' `t(2 iterations) - t(1 iteration)`,
    /// `None` where the pair cannot be differenced: no `t(2)`, or a first
    /// iteration that was not one clean accepted step.
    fn round_iter_ms(&self, span: usize) -> Option<f64> {
        if !self.iters.is_empty() {
            return crate::probe::iteration_ms(&self.iters, span);
        }
        match self.full_ms {
            Some(two) if self.probe_first_ms.is_finite() => Some(two - self.probe_first_ms),
            _ => None,
        }
    }

    /// What one COMPLETE iteration cost: the round's figure
    /// ([`Self::round_iter_ms`], the second iteration alone), and over the
    /// rounds a table recorded the median of theirs. A median does not
    /// depend on how many rounds there were -- a difference of two minima
    /// over the rounds does, each minimum falling at its own pace as rounds
    /// are added.
    ///
    /// `None` where no round has a figure, where it is not above zero -- a
    /// pair that does not difference is not a small number, it is no
    /// number -- and for an inexact route, whose iterations are not
    /// equal-cost ([`Self::inexact`]).
    pub fn full_iter_ms(&self) -> Option<f64> {
        if self.inexact {
            return None;
        }
        let ms = if self.iter_rounds.is_empty() {
            self.round_iter_ms(1)?
        } else {
            crate::probe::median(&self.iter_rounds)
        };
        (ms > 0.0).then_some(ms)
    }

    /// The standard error of [`Self::full_iter_ms`] as a fraction of it, from
    /// the spread of the rounds' differences
    /// ([`crate::probe::median_error`]). `None` without a full-iter, or with
    /// too few rounds to tell.
    pub fn full_iter_error(&self) -> Option<f64> {
        let ms = self.full_iter_ms()?;
        crate::probe::median_error(&self.iter_rounds).map(|e| e / ms)
    }

    /// The first iteration as this round measured it: one iteration plus the
    /// setup the later ones do not pay again.
    ///
    /// The first of the full solve's iteration times where the runner has
    /// them, `None` when it was not clean. Otherwise the one-iteration
    /// probe's time, `None` when that is NaN.
    fn round_first_ms(&self) -> Option<f64> {
        match self.iters.first() {
            Some(first) => first.clean.then_some(first.ms),
            None => self.probe_first_ms.is_finite().then_some(self.probe_first_ms),
        }
    }

    /// What the FIRST iteration cost: the round's figure
    /// ([`Self::round_first_ms`]), and over the rounds a table recorded the
    /// median of theirs. It is taken like [`Self::full_iter_ms`], from the
    /// same solves, so their difference is the setup.
    ///
    /// `None` where no round has a figure.
    pub fn first_iter_ms(&self) -> Option<f64> {
        if self.first_rounds.is_empty() {
            self.round_first_ms()
        } else {
            Some(crate::probe::median(&self.first_rounds))
        }
    }

    pub fn peak_mb(mut self, peak_mb: Option<f64>) -> Self {
        self.peak_mb = peak_mb;
        self
    }
}

/// The geometry of one benchmark: how to score a solution, and how far apart two
/// solutions are.
pub trait Geometry {
    type Solution: Clone;
    /// The one reference cost function every system's solution is scored by, so
    /// the costs in the table are directly comparable.
    fn cost(&self, solution: &Self::Solution) -> f64;
    /// Distance between two solutions. The cost surface has near-flat directions
    /// where a plateau under 1% above the optimum can sit far away, so cost alone
    /// cannot validate a row.
    fn distance(a: &Self::Solution, b: &Self::Solution) -> f64;
    /// How far apart two solutions may be and still count as the same optimum.
    /// The pose benchmarks measure metres against a fixed frame. Bundle
    /// adjustment cannot: it has a 7-DOF gauge and arbitrary units, so it aligns
    /// the two solutions first and measures a relative figure -- a different
    /// quantity, needing a different gate.
    const DISTANCE_GATE: f64 = 0.05;
    /// The gate in words, for the validation line.
    const DISTANCE_GATE_NAME: &'static str = "distance to best < 5 cm";
    /// The same gate for single-precision rows, which cannot be held to a
    /// double-precision one: f32 carries about 7 decimal digits, so on a
    /// large scene its solution stops a little short of the f64 optimum
    /// however long it iterates, and which side of the f64 gate it lands
    /// on is noise rather than a property of the solver. Ten times the
    /// slack, which covers the floors measured so far (0.2-0.3 m on
    /// pgo's parking-garage and on plane at 900 poses); a real f32
    /// regression is still far outside it.
    const DISTANCE_GATE_F32: f64 = Self::DISTANCE_GATE * 10.0;
    /// A quality figure for one solution, printed in a column after the cost.
    /// The cost alone does not say how good a result is: bundle adjustment
    /// reports reprojection-error percentiles in pixels and the camera-centre
    /// error against `best`, the lowest-cost solution in the table. `None`
    /// (the default) prints no column.
    fn quality(&self, _solution: &Self::Solution, _best: &Self::Solution) -> Option<String> {
        None
    }
    /// The header of the quality column.
    const QUALITY_HEAD: &'static str = "quality";
}

/// One round of one row for BENCH_ITER_DUMP: the probes' times, the full
/// solve's, and each of its iterations in milliseconds, an `r` after one
/// that was not clean.
///
/// ```text
/// ITERS arael LM f64 | t1 7.4489 | t2 9.0213 | solve 15.6836 | 7.3102 1.6411 1.6660 1.7050r 1.6480
/// ```
fn iter_dump_line<S>(label: &str, row: &Row<S>) -> String {
    let ms = |v: Option<f64>| v.filter(|v| v.is_finite()).map_or("-".to_string(), |v| format!("{:.4}", v));
    let iters: Vec<String> = row.iters.iter()
        .map(|i| format!("{:.4}{}", i.ms, if i.clean { "" } else { "r" }))
        .collect();
    format!("ITERS {} | t1 {} | t2 {} | solve {:.4} | {}",
        label, ms(Some(row.probe_first_ms)), ms(row.full_ms), row.solve_ms, iters.join(" "))
}

pub struct Table<'a, G: Geometry> {
    geometry: &'a G,
    cells: Vec<(String, Row<G::Solution>, f64)>, // label, row, cost
    /// Systems whose solve failed, label -> why. They still get a row, all
    /// dashes, and still count against the validation total: a system that
    /// could not run is a result, and dropping it silently hides it.
    failed: Vec<(String, String)>,
    /// Every label in the order it was first seen, across both of the above,
    /// so a failed row prints where it belongs rather than at the end.
    order: Vec<String>,
    /// Reported under the table: a system that crashed, a note about a row.
    pub notes: BTreeSet<String>,
    /// Which row full-iter is normalized against for the `full-norm` column
    /// (that row reads 1.000). Named rather than detected: a benchmark whose
    /// arael rows span several linear solvers has to say WHICH one is the
    /// reference, and the first one recorded is not always it. No reference,
    /// no column.
    reference: Option<String>,
    /// How many iterations of a full solve, from the second on, a round's
    /// full-iter is the median of.
    iter_span: usize,
}

impl<'a, G: Geometry> Table<'a, G> {
    /// An empty table; the iteration span is BENCH_ITER_SPAN's
    /// ([`crate::env::iter_span`]).
    pub fn new(geometry: &'a G) -> Self {
        Table {
            geometry,
            cells: Vec::new(),
            failed: Vec::new(),
            order: Vec::new(),
            notes: BTreeSet::new(),
            reference: None,
            iter_span: crate::env::iter_span(),
        }
    }

    /// Take a round's full-iter over `span` iterations of its full solve,
    /// from the second on, instead of BENCH_ITER_SPAN's count.
    pub fn with_iter_span(mut self, span: usize) -> Self {
        assert!(span >= 1, "an iteration span of at least 1");
        self.iter_span = span;
        self
    }

    /// Normalize `full-iter` against this row: it reads 1.000 and every other
    /// row reads its per-iteration cost in units of that one. Without this
    /// there is no `full-norm` column.
    ///
    /// The label need not have been recorded yet -- the column resolves when
    /// the table prints, and is dropped if the row never arrived or has no
    /// full-iter of its own.
    pub fn set_reference(&mut self, label: &str) {
        self.reference = Some(label.to_string());
    }

    /// The figure `full-norm` divides by: the reference row's full-iter.
    /// `None` when no reference was named, when that row never arrived (it
    /// failed, or was filtered out of this run), or when it has no full-iter
    /// of its own -- in which case the column is dropped rather than
    /// normalized against something arbitrary.
    fn reference_full_iter(&self) -> Option<f64> {
        let label = self.reference.as_ref()?;
        self.cells
            .iter()
            .find(|(l, _, _)| l == label)
            .and_then(|(_, r, _)| r.full_iter_ms())
    }

    /// The quality column: one entry per cell in cell order, and the column
    /// width, `None` when no row has a figure and the column is dropped.
    fn quality_column(&self, best: &G::Solution) -> (Vec<Option<String>>, Option<usize>) {
        let quality: Vec<Option<String>> = self.cells.iter()
            .map(|(_, r, _)| self.geometry.quality(&r.solution, best))
            .collect();
        let width = quality.iter().flatten().map(|q| q.len()).max()
            .map(|n| n.max(G::QUALITY_HEAD.len()));
        (quality, width)
    }

    fn note_order(&mut self, label: &str) {
        if !self.order.iter().any(|l| l == label) {
            self.order.push(label.to_string());
        }
    }

    /// Record whatever the arael runner came back with: a row, or why there
    /// isn't one.
    pub fn record_result(&mut self, label: &str, row: Result<Row<G::Solution>, String>) {
        match row {
            Ok(r) => self.record(label, r),
            Err(why) => self.record_failure(label, why),
        }
    }

    /// Record that this system could not produce a row, and why. Rounds after
    /// the first keep the first reason -- the solve is deterministic, so they
    /// all say the same thing.
    pub fn record_failure(&mut self, label: &str, why: impl std::fmt::Display) {
        self.note_order(label);
        if !self.failed.iter().any(|(l, _)| l == label) {
            self.failed.push((label.to_string(), why.to_string()));
        }
    }

    /// Record one round of one system. The solve time is the minimum over
    /// rounds -- contention only ever slows a run down. The first and the
    /// complete iteration are each round's, kept for their medians
    /// ([`Row::first_iter_ms`], [`Row::full_iter_ms`]).
    pub fn record(&mut self, label: &str, mut row: Row<G::Solution>) {
        self.note_order(label);
        let cost = self.geometry.cost(&row.solution);
        let round_iter = row.round_iter_ms(self.iter_span);
        let round_first = row.round_first_ms();
        if crate::env::iter_dump() {
            eprintln!("{}", iter_dump_line(label, &row));
        }
        if let Some((_, prev, _)) = self.cells.iter_mut().find(|(l, _, _)| l == label) {
            prev.iter_rounds.extend(round_iter);
            prev.first_rounds.extend(round_first);
            // The report goes with the solve time it describes.
            if row.solve_ms < prev.solve_ms {
                prev.report = row.report;
            }
            // The GPU line is the first round's.
            if prev.gpu.is_none() {
                prev.gpu = row.gpu;
            }
            prev.solve_ms = prev.solve_ms.min(row.solve_ms);
            prev.probe_first_ms = prev.probe_first_ms.min(row.probe_first_ms);
            // The fastest t(2), as probe_first_ms is the fastest t(1).
            prev.full_ms = match (prev.full_ms, row.full_ms) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            };
            prev.peak_mb = prev.peak_mb.or(row.peak_mb);
        } else {
            row.iter_rounds.extend(round_iter);
            row.first_rounds.extend(round_first);
            self.cells.push((label.to_string(), row, cost));
        }
    }

    /// Attach a peak-memory figure to a row already recorded. Memory is measured
    /// in a pass of its own, after the timing rounds.
    pub fn set_peak_mb(&mut self, label: &str, peak_mb: f64) {
        if let Some((_, row, _)) = self.cells.iter_mut().find(|(l, _, _)| l == label) {
            row.peak_mb = Some(peak_mb);
        }
    }

    /// Print the table, then validate it. A row counts as converged only when
    /// BOTH its cost is within 1% of the best AND its solution is within 5 cm of
    /// the best.
    ///
    /// Hard asserts: arael's f64 must converge, and at least one external system
    /// must agree on the optimum -- an independent-implementation anchor.
    pub fn print(&self) {
        if self.cells.is_empty() {
            // Nothing to compare against, so there is no optimum and no
            // validation -- but the failures are still the result.
            let w = self.order.iter().map(|l| l.len()).max().unwrap_or(18).max(6);
            for (label, why) in &self.failed {
                println!("{:<w$}  <- {}", label, why, w = w);
            }
            println!("validation: no system produced a row");
            return;
        }
        let best_i = (0..self.cells.len())
            .min_by(|&i, &j| self.cells[i].2.partial_cmp(&self.cells[j].2).unwrap())
            .expect("no rows recorded");
        let best = self.cells[best_i].2;
        let best_solution = self.cells[best_i].1.solution.clone();
        let converged = |label: &str, row: &Row<G::Solution>, cost: f64| {
            let gate = if label.contains("f32") { G::DISTANCE_GATE_F32 } else { G::DISTANCE_GATE };
            (cost - best) / best < 1e-2
                && G::distance(&best_solution, &row.solution) < gate
        };

        let w = self.order.iter().map(|l| l.len()).max().unwrap_or(18).max(6);
        let any_mem = self.cells.iter().any(|(_, r, _)| r.peak_mb.is_some());
        let mem_head = if any_mem { format!("{:>9}", "peak MB") } else { String::new() };
        // full-norm needs a reference row that itself has a full-iter; without
        // one there is nothing to divide by and the column is dropped whole.
        let reference = self.reference_full_iter();
        let norm_head = if reference.is_some() { format!(" {:>10}", "full-norm") } else { String::new() };
        // The quality column exists only where the geometry has a figure.
        let (quality, qw) = self.quality_column(&best_solution);
        let q_head = match qw {
            Some(qw) => format!(" {:>qw$}", G::QUALITY_HEAD, qw = qw),
            None => String::new(),
        };
        let q_cell = |text: &str| match qw {
            Some(qw) => format!(" {:>qw$}", text, qw = qw),
            None => String::new(),
        };
        // ms/iter divides the whole solve by every ATTEMPT, so it carries the
        // one-time setup amortized over however many iterations the solver took.
        // full-iter is what one COMPLETE iteration costs: the median over the
        // rounds of the full solve's second iteration. It is blank where the
        // first two iterations were not each one clean accepted step.
        // +-% is its standard error, in percent of it. 1st-iter is the median
        // of the same solves' first iteration, blank where that was not clean.
        println!("\n{:<w$} {:>10} {:>9} {:>10} {:>10} {:>5}{} {:>12}{} {:>14}{}",
            "system", "total ms", "iters", "ms/iter", "full-iter", "+-%", norm_head,
            "1st-iter ms", mem_head, "final cost", q_head, w = w);
        for label in &self.order {
            if let Some((_, why)) = self.failed.iter().find(|(l, _)| l == label) {
                let mem = if any_mem { format!("{:>9}", "-") } else { String::new() };
                let norm = if reference.is_some() { format!(" {:>10}", "-") } else { String::new() };
                println!("{:<w$} {:>10} {:>9} {:>10} {:>10} {:>5}{} {:>12}{} {:>14}{}  <- {}",
                    label, "-", "-", "-", "-", "-", norm, "-", mem, "-", q_cell("-"), why, w = w);
                continue;
            }
            let (i, (_, row, cost)) = self.cells.iter().enumerate().find(|(_, (l, _, _))| l == label)
                .expect("every ordered label is either a cell or a failure");
            let q = q_cell(quality[i].as_deref().unwrap_or("-"));
            let cost = *cost;
            let iters = match row.accepted {
                Some(a) => format!("{}({})", a, row.iterations),
                None => format!("{}", row.iterations),
            };
            let full = match row.full_iter_ms() {
                Some(ms) => format!("{:.2}", ms),
                None => "-".to_string(),
            };
            let error = match row.full_iter_error() {
                Some(e) => format!("{:.1}", 100.0 * e),
                None => "-".to_string(),
            };
            // A row with no full-iter has nothing to normalize, so it reads
            // "-" here too rather than borrowing another row's figure.
            let norm = match reference {
                Some(base) => match row.full_iter_ms() {
                    Some(ms) => format!(" {:>10.3}", ms / base),
                    None => format!(" {:>10}", "-"),
                },
                None => String::new(),
            };
            let mem = if any_mem {
                match row.peak_mb {
                    Some(mb) => format!("{:>9.1}", mb),
                    None => format!("{:>9}", "-"),
                }
            } else {
                String::new()
            };
            let dist = G::distance(&best_solution, &row.solution);
            let miss = if !converged(label, row, cost) {
                format!("  <- did not reach the common optimum (distance {:.2e})", dist)
            } else if dist >= G::DISTANCE_GATE {
                // Inside its own gate but outside the double-precision one:
                // it agrees, and it is worth seeing by how much it does not.
                format!("  <- single-precision floor (distance {:.2e})", dist)
            } else {
                String::new()
            };
            println!("{:<w$} {:>10.2} {:>9} {:>10.2} {:>10} {:>5}{} {:>12}{} {:>14.4}{}{}",
                label, row.solve_ms, iters,
                row.solve_ms / row.iterations.max(1) as f64,
                full, error, norm, fmt_ms(row.first_iter_ms().unwrap_or(f64::NAN)), mem, cost, q, miss, w = w);
            if let Some(gpu) = &row.gpu {
                println!("    gpu: {}", gpu);
            }
            if let Some(text) = &row.report {
                println!("{}", text);
            }
        }

        // A row that missed is marked on its own line above and counted in
        // the validation line below. That is the report; a measurement tool
        // should hand back what it measured rather than abort on it.
        let notes = self.notes.clone();
        let external_agree = self.cells.iter()
            .filter(|(l, r, c)| !l.starts_with("arael") && converged(l, r, *c))
            .count();
        if external_agree == 0 {
            println!("{:<w$} WARNING: no external system reached the best cost -- \
                      nothing independent confirms it", "", w = w);
        }

        for note in &notes {
            println!("{:<w$} {}", "", note, w = w);
        }
        // The denominator is every system asked for, failures included: a row
        // that could not run is one that did not reach the optimum.
        let conv = self.cells.iter().filter(|(l, r, c)| converged(l, r, *c)).count();
        println!("validation: {}/{} systems at the common optimum ({:.4}: cost within \
                  1%, {}; f32 rows {:.0}x that), anchored by {} external system(s)",
            conv, self.order.len(), best, G::DISTANCE_GATE_NAME,
            G::DISTANCE_GATE_F32 / G::DISTANCE_GATE, external_agree);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Scalar;
    impl Geometry for Scalar {
        type Solution = f64;
        fn cost(&self, s: &f64) -> f64 { *s }
        fn distance(a: &f64, b: &f64) -> f64 { (a - b).abs() }
    }

    /// t(1) and t(2) into a row; `two` of `None` is a system that never gave
    /// a two-iteration probe.
    fn row(one: f64, two: Option<f64>) -> Row<f64> {
        Row::new(one * 2.0, one, 2, 1.0).full_ms(two)
    }

    /// full-iter is t(2) - t(1), and undefined unless t(2) exceeds t(1) --
    /// a pair that does not difference is not a small number, it is no number.
    #[test]
    fn full_iter_needs_a_pair_that_differences() {
        assert_eq!(row(10.0, Some(18.0)).full_iter_ms(), Some(8.0));
        assert_eq!(row(10.0, None).full_iter_ms(), None);
        assert_eq!(row(10.0, Some(10.0)).full_iter_ms(), None);
        assert_eq!(row(10.0, Some(4.0)).full_iter_ms(), None);
        // A first iteration that was not one clean accepted step is NaN, and
        // every comparison against it is false, so it yields no full-iter.
        assert_eq!(row(f64::NAN, Some(18.0)).full_iter_ms(), None);
    }

    /// An inexact route has no full-iter even from a pair that differences
    /// cleanly: its iterations are not equal-cost, so the difference prices
    /// the second iteration and nothing else.
    #[test]
    fn an_inexact_route_has_no_full_iter() {
        assert_eq!(row(10.0, Some(18.0)).inexact(true).full_iter_ms(), None);
        assert_eq!(row(10.0, Some(18.0)).inexact(false).full_iter_ms(), Some(8.0));
    }

    /// Over the rounds full-iter is the median of each round's own
    /// t(2) - t(1), not the fastest t(2) minus the fastest t(1), which here
    /// come from different rounds; 1st-iter is the median of the rounds' t(1).
    #[test]
    fn full_iter_is_the_median_of_the_rounds_differences() {
        let g = Scalar;
        let mut t = Table::new(&g);
        t.record("arael LM f64", row(10.0, Some(12.0)));
        t.record("arael LM f64", row(9.0, Some(12.5)));
        t.record("arael LM f64", row(10.25, Some(12.0)));
        let (_, cell, _) = &t.cells[0];
        assert_eq!(cell.iter_rounds, [2.0, 3.5, 1.75]);
        assert_eq!(cell.full_iter_ms(), Some(2.0));
        assert_eq!((cell.probe_first_ms, cell.full_ms), (9.0, Some(12.0)));
        assert_eq!(cell.first_iter_ms(), Some(10.0));
    }

    /// A round without a pair that differences -- no t(2), or a first
    /// iteration that was not clean -- adds nothing; a round whose
    /// difference came out below zero is a sample like the others; and a
    /// median that is not above zero is no full-iter.
    #[test]
    fn rounds_that_do_not_difference_are_left_out() {
        let g = Scalar;
        let mut t = Table::new(&g);
        t.record("ceres LM", row(f64::NAN, Some(18.0)));
        t.record("ceres LM", row(10.0, None));
        t.record("ceres LM", row(10.0, Some(18.0)));
        assert_eq!(t.cells[0].1.iter_rounds, [8.0]);
        assert_eq!(t.cells[0].1.full_iter_ms(), Some(8.0));

        t.record("g2o LM", row(10.0, Some(9.0)));
        t.record("g2o LM", row(10.0, Some(12.0)));
        t.record("g2o LM", row(10.0, Some(13.0)));
        assert_eq!(t.cells[1].1.iter_rounds, [-1.0, 2.0, 3.0]);
        assert_eq!(t.cells[1].1.full_iter_ms(), Some(2.0));

        t.record("gtsam LM", row(10.0, Some(9.0)));
        t.record("gtsam LM", row(10.0, Some(10.0)));
        assert_eq!(t.cells[2].1.full_iter_ms(), None);
    }

    /// The error of full-iter is the standard error of the rounds' median as
    /// a fraction of it, and there is none from a few rounds or without a
    /// full-iter.
    #[test]
    fn full_iter_error_is_relative_and_needs_rounds() {
        let g = Scalar;
        let mut t = Table::new(&g);
        for two in [11.0, 12.0, 13.0] {
            t.record("arael LM f64", row(10.0, Some(two)));
        }
        assert_eq!(t.cells[0].1.full_iter_error(), None);
        for two in [14.0, 15.0] {
            t.record("arael LM f64", row(10.0, Some(two)));
        }
        // differences 1 2 3 4 5: median 3, median deviation 1
        let e = t.cells[0].1.full_iter_error().unwrap();
        assert!((e - 1.2533 * 1.4826 / 5f64.sqrt() / 3.0).abs() < 1e-12, "{e}");

        for _ in 0..5 {
            t.record("g2o PCG", row(10.0, Some(12.0)).inexact(true));
        }
        assert_eq!(t.cells[1].1.full_iter_error(), None);
    }

    /// A round with iteration times for its full solve; the probes read
    /// t(1) = 10 and t(2) = 18.
    fn timed_row(iters: &[(f64, bool)]) -> Row<f64> {
        row(10.0, Some(18.0)).iters(iters.iter().map(|&(ms, clean)| Iteration { ms, clean }).collect())
    }

    /// A row with iteration times takes its full-iter from them -- the
    /// second iteration, or the median of the span from the second on --
    /// and not from the probes' difference, which here is 8.
    #[test]
    fn iteration_times_come_before_the_probes() {
        let g = Scalar;
        let rounds = [
            [(9.0, true), (2.0, true), (4.0, true), (3.0, true)],
            [(9.0, true), (5.0, true), (1.0, true), (3.0, true)],
            [(9.0, true), (3.0, true), (5.0, true), (7.0, true)],
        ];
        let mut second = Table::new(&g).with_iter_span(1);
        let mut three = Table::new(&g).with_iter_span(3);
        for r in &rounds {
            second.record("arael LM f64", timed_row(r));
            three.record("arael LM f64", timed_row(r));
        }
        assert_eq!(second.cells[0].1.iter_rounds, [2.0, 5.0, 3.0]);
        assert_eq!(second.cells[0].1.full_iter_ms(), Some(3.0));
        assert_eq!(three.cells[0].1.iter_rounds, [3.0, 3.0, 5.0]);
        assert_eq!(three.cells[0].1.full_iter_ms(), Some(3.0));
    }

    /// A row with iteration times whose second iteration retried has no
    /// full-iter, whatever its probes read.
    #[test]
    fn a_retry_in_the_measured_iterations_leaves_no_full_iter() {
        let g = Scalar;
        let mut t = Table::new(&g).with_iter_span(1);
        t.record("ceres LM", timed_row(&[(9.0, true), (6.0, false), (2.0, true)]));
        assert_eq!(t.cells[0].1.iter_rounds, [] as [f64; 0]);
        assert_eq!(t.cells[0].1.full_iter_ms(), None);
    }

    /// A row with iteration times takes its 1st-iter from them -- the median
    /// over the rounds of the full solve's first iteration -- and not from
    /// the one-iteration probe, which here reads 10.
    #[test]
    fn first_iter_is_the_median_of_the_rounds_first_iterations() {
        let g = Scalar;
        let mut t = Table::new(&g);
        for first in [9.0, 7.0, 8.0] {
            t.record("arael LM f64", timed_row(&[(first, true), (2.0, true)]));
        }
        assert_eq!(t.cells[0].1.first_rounds, [9.0, 7.0, 8.0]);
        assert_eq!(t.cells[0].1.first_iter_ms(), Some(8.0));
    }

    /// A first iteration that retried is no 1st-iter, whatever the probe
    /// read. A row without iteration times takes the median of its probes,
    /// and has none where the probe gave no number.
    #[test]
    fn a_retry_in_the_first_iteration_leaves_no_first_iter() {
        let g = Scalar;
        let mut t = Table::new(&g);
        t.record("factrs LM", timed_row(&[(9.0, false), (2.0, true)]));
        for one in [10.0, 12.0, 11.0] {
            t.record("tiny LM", row(one, Some(18.0)));
        }
        t.record("gtsam LM", Row::new(20.0, f64::NAN, 2, 1.0));
        assert_eq!(t.cells[0].1.first_iter_ms(), None);
        assert_eq!(t.cells[1].1.first_iter_ms(), Some(11.0));
        assert_eq!(t.cells[2].1.first_iter_ms(), None);
    }

    /// The dump line lists the probes, the solve and every iteration, an
    /// `r` after one that was not clean, and a dash for a probe that gave
    /// no number.
    #[test]
    fn the_dump_line_lists_every_iteration() {
        let line = iter_dump_line("ceres LM", &timed_row(&[(9.5, true), (6.0, false), (2.25, true)]));
        assert_eq!(line, "ITERS ceres LM | t1 10.0000 | t2 18.0000 | solve 20.0000 | 9.5000 6.0000r 2.2500");
        let line = iter_dump_line("gtsam LM", &Row::new(20.0, f64::NAN, 2, 1.0));
        assert_eq!(line, "ITERS gtsam LM | t1 - | t2 - | solve 20.0000 | ");
    }

    /// Over the rounds a row keeps the report of the round its solve time
    /// came from.
    #[test]
    fn the_report_is_the_fastest_rounds() {
        let g = Scalar;
        let mut t = Table::new(&g);
        let round = |ms: f64, text: &str| Row::new(ms, 1.0, 2, 1.0).report(Some(text.to_string()));
        t.record("arael LM f64", round(30.0, "first"));
        t.record("arael LM f64", round(20.0, "second"));
        t.record("arael LM f64", round(25.0, "third"));
        let (_, row, _) = &t.cells[0];
        assert_eq!(row.solve_ms, 20.0);
        assert_eq!(row.report.as_deref(), Some("second"));
    }

    /// A row keeps what its solve did on the GPU over the rounds, and a
    /// row without a GPU has none.
    #[test]
    fn a_row_keeps_its_gpu_note_over_the_rounds() {
        let g = Scalar;
        let mut t = Table::new(&g);
        let round = |ms: f64, gpu: Option<&str>| Row::new(ms, 1.0, 2, 1.0).gpu(gpu.map(str::to_string));
        t.record("arael LM f64", round(30.0, Some("cuda:0 -- on the device")));
        t.record("arael LM f64", round(20.0, Some("cuda:0 -- on the device")));
        t.record("ceres LM", round(25.0, None));
        assert_eq!(t.cells[0].1.gpu.as_deref(), Some("cuda:0 -- on the device"));
        assert_eq!(t.cells[1].1.gpu, None);
    }

    /// The reference row is named, and normalizing against it makes that row
    /// read exactly 1.
    #[test]
    fn reference_normalizes_to_one() {
        let g = Scalar;
        let mut t = Table::new(&g);
        t.record("arael LM f64 schur", row(15.50, Some(25.77)));
        t.record("arael LM f64 sparse", row(34.52, Some(54.08)));
        t.set_reference("arael LM f64 schur");

        let base = t.reference_full_iter().expect("the reference row has a full-iter");
        assert!((base - 10.27).abs() < 1e-9, "base {}", base);
        // The reference reads 1.000, and a row twice its cost reads ~1.905 --
        // the figure the published tables carry for this pair.
        let sparse = t.cells.iter().find(|(l, _, _)| l == "arael LM f64 sparse")
            .and_then(|(_, r, _)| r.full_iter_ms()).unwrap();
        assert!(((sparse / base) - 1.905).abs() < 5e-4, "{}", sparse / base);
    }

    /// No reference named, a reference that never ran, and a reference with no
    /// full-iter of its own all drop the column rather than inventing a base.
    #[test]
    fn an_unusable_reference_drops_the_column() {
        let g = Scalar;

        let mut none_named = Table::new(&g);
        none_named.record("arael LM f64", row(10.0, Some(18.0)));
        assert_eq!(none_named.reference_full_iter(), None);

        let mut absent = Table::new(&g);
        absent.record("arael LM f64", row(10.0, Some(18.0)));
        absent.set_reference("a system that did not run");
        assert_eq!(absent.reference_full_iter(), None);

        let mut no_full = Table::new(&g);
        no_full.record("arael LM f64", row(10.0, None));
        no_full.set_reference("arael LM f64");
        assert_eq!(no_full.reference_full_iter(), None);
    }

    /// A geometry without a quality figure prints no quality column; one with
    /// a figure gets every row scored against the best (lowest-cost) solution,
    /// and the column is as wide as its widest entry or its header.
    #[test]
    fn the_quality_column_follows_the_geometry() {
        let g = Scalar;
        let mut t = Table::new(&g);
        t.record("a", Row::new(1.0, 1.0, 1, 3.0));
        t.record("b", Row::new(1.0, 1.0, 1, 1.0));
        let (q, w) = t.quality_column(&1.0);
        assert_eq!(q, vec![None, None]);
        assert_eq!(w, None);

        struct Scored;
        impl Geometry for Scored {
            type Solution = f64;
            fn cost(&self, s: &f64) -> f64 { *s }
            fn distance(a: &f64, b: &f64) -> f64 { (a - b).abs() }
            fn quality(&self, s: &f64, best: &f64) -> Option<String> {
                Some(format!("{:.1} above best", s - best))
            }
            const QUALITY_HEAD: &'static str = "gap";
        }
        let g = Scored;
        let mut t = Table::new(&g);
        t.record("a", Row::new(1.0, 1.0, 1, 3.0));
        t.record("b", Row::new(1.0, 1.0, 1, 1.0));
        let (q, w) = t.quality_column(&1.0);
        assert_eq!(q, vec![Some("2.0 above best".to_string()), Some("0.0 above best".to_string())]);
        assert_eq!(w, Some("2.0 above best".len()));
    }

    /// A reference that only FAILED is not a reference: the row exists in the
    /// table, but it has no timing to divide by.
    #[test]
    fn a_failed_reference_drops_the_column() {
        let g = Scalar;
        let mut t = Table::new(&g);
        t.record_failure("arael LM f64", "did not converge");
        t.record("factrs LM", row(10.0, Some(18.0)));
        t.set_reference("arael LM f64");
        assert_eq!(t.reference_full_iter(), None);
    }
}
