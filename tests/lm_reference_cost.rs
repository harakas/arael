//! A step is compared with the cost of the parameters the solve stands on,
//! as their linearization computed it, not with the cost the last accepted
//! trial point evaluated to. The two differ when the trial point is
//! re-centered before it is linearized: an f32 bundle adjustment rounds
//! its reference rotations then, which moves the cost by parts per
//! million. With the trial's cost as the reference, parameters whose cost
//! is above it reject every step, and the solve raises the damping to its
//! ceiling one attempt after another.

use arael::simple_lm::{
    self, CooMatrix, DeviceFailure, DiagonalFault, LmConfig, LmProblem, LmProblemInternals, LmSolver, LmStatus,
    ResidentAttempt, ResidentLoop, SolveFailureKind,
};

/// `cost(x) = 1000 + (x - 1)^2`, whose `advance` moves the first accepted
/// parameters by `nudge`: their cost is then above the cost their step was
/// accepted at. With `every` it moves the parameters of every accepted
/// step.
struct Nudged<T> {
    nudge: T,
    advanced: bool,
    every: bool,
}

macro_rules! nudged {
    ($scalar:ty) => {
        impl LmProblem<$scalar> for Nudged<$scalar> {
            fn calc_cost(&mut self, x: &[$scalar]) -> $scalar {
                1000.0 + (x[0] - 1.0) * (x[0] - 1.0)
            }
            fn calc_grad_hessian_dense(&mut self, x: &[$scalar], g: &mut [$scalar], h: &mut [$scalar]) -> $scalar {
                g[0] = 2.0 * (x[0] - 1.0);
                h[0] = 2.0;
                self.calc_cost(x)
            }
            fn calc_grad_hessian_sparse(&mut self, _x: &[$scalar], _g: &mut [$scalar], _coo: &mut CooMatrix<$scalar>) -> $scalar {
                unimplemented!()
            }
            fn advance(&mut self, x: &mut [$scalar]) {
                if self.every || !self.advanced {
                    x[0] += self.nudge;
                    self.advanced = true;
                }
            }
        }

        impl LmProblemInternals<$scalar> for Nudged<$scalar> {}
    };
}
nudged!(f32);
nudged!(f64);

#[test]
fn f32_parameters_above_their_trial_cost_do_not_exhaust_the_damping() {
    // The parameters end 1e-5 of the cost above the accepted trial: every
    // f32 trial cost from them rounds to the trial's 1000 or above it.
    let mut problem = Nudged::<f32> { nudge: 0.1, advanced: false, every: false };
    let r = simple_lm::lm_solve(&[3.0], &mut simple_lm::Dense, &mut problem, &LmConfig::<f32>::default())
        .expect("the solve");
    assert_eq!(r.status, LmStatus::Converged, "after {} attempts", r.iterations);
    // The step back to the minimum is an improvement on the parameters.
    assert_eq!(r.accepted_iterations, 2);
    assert!(r.iterations <= 3, "{} attempts", r.iterations);
    assert!((r.x[0] - 1.0).abs() < 1e-3, "ended at {}", r.x[0]);
    assert_eq!(r.end_cost, 1000.0);
}

#[test]
fn the_reference_follows_a_large_move_too() {
    // 1e-3 of the cost above the accepted trial.
    let mut problem = Nudged::<f32> { nudge: 1.0, advanced: false, every: false };
    let r = simple_lm::lm_solve(&[3.0], &mut simple_lm::Dense, &mut problem, &LmConfig::<f32>::default())
        .expect("the solve");
    assert_eq!(r.status, LmStatus::Converged, "after {} attempts", r.iterations);
    assert!((r.x[0] - 1.0).abs() < 1e-3, "ended at {}", r.x[0]);
}

#[test]
fn f64_ends_at_the_minimum() {
    let mut problem = Nudged::<f64> { nudge: 0.1, advanced: false, every: false };
    let r = simple_lm::lm_solve(&[3.0], &mut simple_lm::Dense, &mut problem, &LmConfig::<f64>::default())
        .expect("the solve");
    assert_eq!(r.status, LmStatus::Converged, "after {} attempts", r.iterations);
    assert!((r.x[0] - 1.0).abs() < 1e-6, "ended at {}", r.x[0]);
    assert!(r.iterations <= 4, "{} attempts", r.iterations);
}

/// Every accepted point ends above the cost its step was accepted at, and
/// the next step wins that rise back and nothing more. Such a step is
/// small whatever the tolerances, so `patience` of them end the solve:
/// with the gain measured from the parameters' cost, tolerances under the
/// rise accept such steps up to `max_iters`.
#[test]
fn a_step_that_only_wins_back_the_rise_is_small() {
    // 1e-5 and 1e-6 of the cost, over tolerances far under both.
    for nudge in [0.1f32, 0.03] {
        let mut problem = Nudged::<f32> { nudge, advanced: false, every: true };
        let cfg = LmConfig::<f32> { rel_precision: 1e-8, abs_precision: 1e-12, min_iters: 1, ..Default::default() };
        let r = simple_lm::lm_solve(&[3.0], &mut simple_lm::Dense, &mut problem, &cfg).expect("the solve");
        assert_eq!(r.status, LmStatus::Converged, "nudge {nudge}: after {} attempts", r.iterations);
        // The step from the start, then `patience` small ones.
        assert_eq!(r.accepted_iterations, 1 + cfg.patience, "nudge {nudge}");
        assert_eq!(r.iterations, r.accepted_iterations, "nudge {nudge}");
        assert_eq!(r.end_cost, problem.calc_cost(&r.x));
        assert_eq!(r.end_cost, 1000.0 + nudge * nudge, "nudge {nudge}");
    }
}

#[test]
fn a_step_that_only_wins_back_the_rise_is_small_in_f64() {
    let mut problem = Nudged::<f64> { nudge: 1e-3, advanced: false, every: true };
    let cfg = LmConfig::<f64> { rel_precision: 1e-12, abs_precision: 1e-14, min_iters: 1, ..Default::default() };
    let r = simple_lm::lm_solve(&[3.0], &mut simple_lm::Dense, &mut problem, &cfg).expect("the solve");
    assert_eq!(r.status, LmStatus::Converged, "after {} attempts", r.iterations);
    assert!(r.iterations <= 3 + cfg.patience, "{} attempts", r.iterations);
    assert_eq!(r.end_cost, problem.calc_cost(&r.x));
    assert!((r.end_cost - (1000.0 + problem.nudge.powi(2))).abs() < 1e-10);
}

/// A step that gains on the lowest cost so far is not small because the
/// parameters stood above that cost: the solve goes on to the minimum.
#[test]
fn a_real_gain_after_a_rise_is_not_small() {
    // One nudge, far from the minimum: the solve is still descending. The
    // nudge raises the cost by 0.75%, under MAX_COST_RISE.
    struct Slow {
        advanced: bool,
    }
    impl LmProblem<f64> for Slow {
        fn calc_cost(&mut self, x: &[f64]) -> f64 {
            1.0 + (x[0] - 1.0).powi(4)
        }
        fn calc_grad_hessian_dense(&mut self, x: &[f64], g: &mut [f64], h: &mut [f64]) -> f64 {
            g[0] = 4.0 * (x[0] - 1.0).powi(3);
            h[0] = 12.0 * (x[0] - 1.0).powi(2);
            self.calc_cost(x)
        }
        fn calc_grad_hessian_sparse(&mut self, _x: &[f64], _g: &mut [f64], _coo: &mut CooMatrix<f64>) -> f64 {
            unimplemented!()
        }
        fn advance(&mut self, x: &mut [f64]) {
            if !self.advanced {
                x[0] += 0.01;
                self.advanced = true;
            }
        }
    }
    impl LmProblemInternals<f64> for Slow {}

    let cfg = LmConfig::<f64> { patience: 1, ..Default::default() };
    let r = simple_lm::lm_solve(&[9.0], &mut simple_lm::Dense, &mut Slow { advanced: false }, &cfg).expect("the solve");
    assert_eq!(r.status, LmStatus::Converged, "after {} attempts", r.iterations);
    // The step after the nudge gains on the lowest cost so far, so it is
    // not small and the solve goes on.
    assert!(r.accepted_iterations > 4, "{} accepted", r.accepted_iterations);
    assert!(r.end_cost < 1.01, "ended at {}", r.end_cost);
}

/// `cost(x) = 1 + (x - 1)^2`, whose linearization number `nan_on` gives a
/// NaN cost (and with `nan_diagonal` a NaN Hessian diagonal), and whose
/// cost is infinite above `inf_above`.
struct BadCost {
    nan_on: usize,
    nan_diagonal: bool,
    inf_above: f64,
    linearizations: usize,
    cost_calls: usize,
}

impl BadCost {
    fn new(nan_on: usize) -> Self {
        BadCost { nan_on, nan_diagonal: false, inf_above: f64::INFINITY, linearizations: 0, cost_calls: 0 }
    }
    fn cost(&self, x: f64) -> f64 {
        if x > self.inf_above { f64::INFINITY } else { 1.0 + (x - 1.0) * (x - 1.0) }
    }
}

impl LmProblem<f64> for BadCost {
    fn calc_cost(&mut self, x: &[f64]) -> f64 {
        self.cost_calls += 1;
        self.cost(x[0])
    }
    fn calc_grad_hessian_dense(&mut self, x: &[f64], g: &mut [f64], h: &mut [f64]) -> f64 {
        self.linearizations += 1;
        let bad = self.linearizations == self.nan_on;
        g[0] = 2.0 * (x[0] - 1.0);
        h[0] = if bad && self.nan_diagonal { f64::NAN } else { 2.0 };
        if bad { f64::NAN } else { self.cost(x[0]) }
    }
    fn calc_grad_hessian_sparse(&mut self, _x: &[f64], _g: &mut [f64], _coo: &mut CooMatrix<f64>) -> f64 {
        unimplemented!()
    }
}
impl LmProblemInternals<f64> for BadCost {}

/// The lowest cost of a [`SolveFailureKind::NanCost`].
fn nan_lowest(kind: &SolveFailureKind) -> f64 {
    match kind {
        SolveFailureKind::NanCost { lowest } => *lowest,
        other => panic!("not a NaN cost: {other:?}"),
    }
}

#[test]
fn a_nan_cost_at_the_start_fails_the_solve_before_any_attempt() {
    let mut problem = BadCost::new(1);
    let failure = simple_lm::lm_solve(&[3.0], &mut simple_lm::Dense, &mut problem, &LmConfig::<f64>::default())
        .expect_err("a NaN cost");
    // No cost before it.
    assert!(nan_lowest(&failure.kind).is_nan());
    assert!(failure.partial.is_none());
    assert_eq!(failure.to_string(), "the cost is NaN (poisoned assembly) (nothing ran)");
    assert_eq!((problem.linearizations, problem.cost_calls), (1, 0));
}

#[test]
fn a_nan_cost_after_an_accepted_step_fails_the_solve_with_the_step_kept() {
    let mut problem = BadCost::new(2);
    let failure = simple_lm::lm_solve(&[3.0], &mut simple_lm::Dense, &mut problem, &LmConfig::<f64>::default())
        .expect_err("a NaN cost");
    let lowest = nan_lowest(&failure.kind);
    assert_eq!(failure.to_string(),
               format!("the cost went NaN after a lowest cost of {lowest:e} (poisoned assembly) (after 1 accepted steps)"));
    // No attempt from the NaN linearization.
    assert_eq!((problem.linearizations, problem.cost_calls), (2, 1));
    let partial = failure.into_partial().expect("the accepted step");
    assert_eq!(partial.status, LmStatus::Aborted);
    assert_eq!(partial.accepted_iterations, 1);
    // The accepted step's parameters, with the cost the solve computed
    // there: the NaN. The lowest cost is the accepted trial's.
    assert_eq!(lowest, problem.cost(partial.x[0]));
    assert!(lowest < partial.start_cost, "{} -> {lowest}", partial.start_cost);
    assert!(partial.end_cost.is_nan(), "end cost {}", partial.end_cost);
}

#[test]
fn a_nan_diagonal_under_a_nan_cost_names_its_parameter() {
    let mut problem = BadCost { nan_diagonal: true, ..BadCost::new(1) };
    let failure = simple_lm::lm_solve(&[3.0], &mut simple_lm::Dense, &mut problem, &LmConfig::<f64>::default())
        .expect_err("a NaN diagonal");
    assert_eq!(failure.kind, SolveFailureKind::DegenerateDiagonal { param: 0, fault: DiagonalFault::Nan });
}

/// An infinite cost is not the failure: a finite trial point is below it.
#[test]
fn an_infinite_start_cost_is_stepped_away_from() {
    let mut problem = BadCost { inf_above: 2.5, ..BadCost::new(0) };
    let r = simple_lm::lm_solve(&[3.0], &mut simple_lm::Dense, &mut problem, &LmConfig::<f64>::default())
        .expect("the solve");
    assert_eq!(r.status, LmStatus::Converged, "after {} attempts", r.iterations);
    assert!(r.start_cost.is_infinite());
    assert!((r.x[0] - 1.0).abs() < 1e-6, "ended at {}", r.x[0]);
}

fn quadratic(x: f64) -> f64 {
    1000.0 + (x - 1.0) * (x - 1.0)
}

/// The loop's device side for `cost(x) = 1000 + (x - 1)^2`, without a
/// device. Its linearization number `nan_on` reads back a NaN cost, and
/// `nudge` moves every accepted point, as a re-centering that rounds.
struct FakeDevice {
    x: f64,
    trial: f64,
    linearizations: usize,
    /// The linearization whose cost is `bad_cost` (NaN unless set).
    nan_on: usize,
    bad_cost: f64,
    nudge: f64,
}

impl ResidentLoop<f64> for FakeDevice {
    fn start(&mut self, x: &[f64], _floor: Option<f64>) -> Result<(), DeviceFailure> {
        self.x = x[0];
        Ok(())
    }
    fn linearize(&mut self) -> Result<(), DeviceFailure> {
        self.linearizations += 1;
        Ok(())
    }
    fn attempt(&mut self, lambda: f64) -> Result<ResidentAttempt, DeviceFailure> {
        let (g, h) = (2.0 * (self.x - 1.0), 2.0);
        let step = -g / (h * (1.0 + lambda));
        self.trial = self.x + step;
        let cost = if self.linearizations == self.nan_on { self.bad_cost } else { quadratic(self.x) };
        Ok(ResidentAttempt {
            solved: true,
            cost,
            new_cost: quadratic(self.trial),
            step2: step * step,
            try2: self.trial * self.trial,
            predicted: quadratic(self.x) - quadratic(self.trial),
            grad_max: g.abs(),
            grad_scaled: g.abs() / h.sqrt(),
            fault: None,
        })
    }
    fn accept(&mut self) {
        self.x = self.trial + self.nudge;
    }
    fn accepted_cost(&mut self) -> Result<f64, DeviceFailure> {
        Ok(quadratic(self.x))
    }
    fn params(&mut self, x: &mut [f64]) -> Result<(), DeviceFailure> {
        x[0] = self.x;
        Ok(())
    }
    fn vectors(&mut self, grad: &mut [f64], diagonal: &mut [f64], step: &mut [f64]) -> Result<(), DeviceFailure> {
        grad[0] = 2.0 * (self.x - 1.0);
        diagonal[0] = 2.0;
        step[0] = self.trial - self.x;
        Ok(())
    }
    fn nonfinite(&mut self) -> Result<[usize; 4], DeviceFailure> {
        Ok([0; 4])
    }
    fn finish(&mut self, _problem: &mut dyn LmProblemInternals<f64>, x: &mut [f64]) -> Result<(), DeviceFailure> {
        x[0] = self.x;
        Ok(())
    }
}

/// `Dense` for the first linearization, then the loop on [`FakeDevice`].
struct FakeDeviceSolver {
    host: simple_lm::Dense,
    device: FakeDevice,
}

impl FakeDeviceSolver {
    fn new(nan_on: usize, nudge: f64) -> Self {
        FakeDeviceSolver {
            host: simple_lm::Dense,
            device: FakeDevice { x: 0.0, trial: 0.0, linearizations: 0, nan_on, bad_cost: f64::NAN, nudge },
        }
    }
}

type DenseMatrix = <simple_lm::Dense as LmSolver<f64>>::Matrix;

impl LmSolver<f64> for FakeDeviceSolver {
    type Matrix = DenseMatrix;

    fn new_matrix(&self, n: usize) -> DenseMatrix {
        LmSolver::<f64>::new_matrix(&self.host, n)
    }
    fn compute(
        &mut self,
        problem: &mut dyn LmProblemInternals<f64>,
        params: &[f64],
        grad: &mut [f64],
        matrix: &mut DenseMatrix,
        ctx: &mut arael::threads::Context,
    ) -> Result<f64, SolveFailureKind> {
        self.host.compute(problem, params, grad, matrix, ctx)
    }
    fn extract_diagonal(&self, matrix: &DenseMatrix, diagonal: &mut [f64]) {
        LmSolver::<f64>::extract_diagonal(&self.host, matrix, diagonal)
    }
    fn solve_damped(
        &mut self,
        n: usize,
        matrix: &mut DenseMatrix,
        diagonal: &[f64],
        damp: &[f64],
        lambda: f64,
        grad: &[f64],
        delta: &mut [f64],
    ) -> Result<bool, SolveFailureKind> {
        self.host.solve_damped(n, matrix, diagonal, damp, lambda, grad, delta)
    }
    fn matrix_nonfinite_count(&self, matrix: &DenseMatrix) -> usize {
        LmSolver::<f64>::matrix_nonfinite_count(&self.host, matrix)
    }
    fn reset(&mut self) {
        LmSolver::<f64>::reset(&mut self.host)
    }
    fn resident(&mut self) -> Option<&mut dyn ResidentLoop<f64>> {
        Some(&mut self.device)
    }
}

/// The host's side of [`FakeDevice`]'s problem, for the first
/// linearization.
fn host_problem() -> Nudged<f64> {
    Nudged::<f64> { nudge: 0.0, advanced: true, every: false }
}

#[test]
fn a_nan_cost_read_back_from_the_device_fails_the_solve_with_the_step_kept() {
    let mut solver = FakeDeviceSolver::new(1, 0.0);
    let failure = simple_lm::lm_solve(&[3.0], &mut solver, &mut host_problem(), &LmConfig::<f64>::default())
        .expect_err("a NaN cost");
    let lowest = nan_lowest(&failure.kind);
    assert_eq!(solver.device.linearizations, 1);
    let partial = failure.into_partial().expect("the accepted step");
    assert_eq!(partial.status, LmStatus::Aborted);
    assert_eq!((partial.iterations, partial.accepted_iterations), (1, 1));
    // The device's parameters, with the cost it read back there: the NaN.
    // The lowest cost is the accepted trial's.
    assert_eq!(partial.x[0], solver.device.x);
    assert!(partial.end_cost.is_nan(), "end cost {}", partial.end_cost);
    assert_eq!(lowest, quadratic(partial.x[0]));
}

#[test]
fn an_infinite_cost_read_back_from_the_device_fails_the_solve_with_the_step_kept() {
    let mut solver = FakeDeviceSolver::new(1, 0.0);
    solver.device.bad_cost = f64::INFINITY;
    let failure = simple_lm::lm_solve(&[3.0], &mut solver, &mut host_problem(), &LmConfig::<f64>::default())
        .expect_err("a cost jump");
    let partial = failure.partial.as_deref().expect("the accepted step");
    assert_eq!(partial.status, LmStatus::Aborted);
    assert_eq!((partial.iterations, partial.accepted_iterations), (1, 1));
    // The device's parameters, with the cost it read back there; the
    // accepted trial's cost is the lowest.
    assert_eq!(partial.x[0], solver.device.x);
    assert_eq!(partial.end_cost, f64::INFINITY);
    assert_eq!(failure.kind, SolveFailureKind::CostJump { lowest: quadratic(partial.x[0]), cost: f64::INFINITY });
}

#[test]
fn a_device_step_that_only_wins_back_the_rise_is_small() {
    // Every accepted point is moved 1e-7 of the cost up, over tolerances
    // far under that.
    let mut solver = FakeDeviceSolver::new(0, 0.01);
    let cfg = LmConfig::<f64> { rel_precision: 1e-12, abs_precision: 1e-14, min_iters: 1, ..Default::default() };
    let r = simple_lm::lm_solve(&[3.0], &mut solver, &mut host_problem(), &cfg).expect("the solve");
    assert_eq!(r.status, LmStatus::Converged, "after {} attempts", r.iterations);
    assert!(r.accepted_iterations <= 2 + cfg.patience, "{} accepted", r.accepted_iterations);
    assert_eq!(r.end_cost, quadratic(r.x[0]));
    assert!((r.end_cost - (1000.0 + solver.device.nudge.powi(2))).abs() < 1e-9);
}

/// `cost(x) = 1 + (x - 2)^2` with a cliff at `cliff`: at and above it the
/// cost jumps by `trial_jump` in `calc_cost` (a trial point's cost) and by
/// `lin_jump` in the linearization's. `advance` moves the first accepted
/// point that ends within `reach` under the cliff to just above it.
///
/// A COLMAP bundle adjustment showed this (2026-12-13): a point just
/// behind a camera has a zero residual; the re-centering of an accepted
/// step moved it across the projection's depth threshold, and its
/// residual turned huge. In f32 the trial evaluated the jump to a finite
/// 87.5 (a Cauchy loss of a residual near the f32 maximum) and the
/// linearization to inf; in f64, without a loss, both to about 1e15.
struct Cliff<T> {
    cliff: T,
    reach: T,
    trial_jump: T,
    lin_jump: T,
    crossed: bool,
}

macro_rules! cliff {
    ($scalar:ty) => {
        impl LmProblem<$scalar> for Cliff<$scalar> {
            fn calc_cost(&mut self, x: &[$scalar]) -> $scalar {
                let jump = if x[0] >= self.cliff { self.trial_jump } else { 0.0 };
                1.0 + (x[0] - 2.0) * (x[0] - 2.0) + jump
            }
            fn calc_grad_hessian_dense(&mut self, x: &[$scalar], g: &mut [$scalar], h: &mut [$scalar]) -> $scalar {
                g[0] = 2.0 * (x[0] - 2.0);
                h[0] = 2.0;
                let jump = if x[0] >= self.cliff { self.lin_jump } else { 0.0 };
                1.0 + (x[0] - 2.0) * (x[0] - 2.0) + jump
            }
            fn calc_grad_hessian_sparse(&mut self, _x: &[$scalar], _g: &mut [$scalar], _coo: &mut CooMatrix<$scalar>) -> $scalar {
                unimplemented!()
            }
            fn advance(&mut self, x: &mut [$scalar]) {
                if !self.crossed && x[0] < self.cliff && x[0] >= self.cliff - self.reach {
                    x[0] = self.cliff;
                    self.crossed = true;
                }
            }
        }

        impl LmProblemInternals<$scalar> for Cliff<$scalar> {}
    };
}
cliff!(f32);
cliff!(f64);

/// The lowest and the jumped cost of a [`SolveFailureKind::CostJump`].
fn jump_costs(kind: &SolveFailureKind) -> (f64, f64) {
    match kind {
        SolveFailureKind::CostJump { lowest, cost } => (*lowest, *cost),
        other => panic!("not a cost jump: {other:?}"),
    }
}

/// A linearization's cost that jumped after an accepted step ends the
/// solve with [`SolveFailureKind::CostJump`]: no step is taken against it.
/// The partial result is the state across the cliff, with the cost the
/// linearization computed there; the failure has the lowest cost, the last
/// accepted trial's, under the cliff. f32: the linearization's cost is inf
/// while the trials beyond the cliff are finite.
#[test]
fn f32_an_infinite_cost_after_an_accepted_step_fails_the_solve() {
    let mut problem = Cliff::<f32> { cliff: 1.5, reach: 0.05, trial_jump: 87.5, lin_jump: f32::INFINITY, crossed: false };
    let failure = simple_lm::lm_solve(&[0.0], &mut simple_lm::Dense, &mut problem, &LmConfig::<f32>::default())
        .expect_err("a cost jump");
    assert!(problem.crossed, "the solve never came within reach of the cliff");
    let (lowest, cost) = jump_costs(&failure.kind);
    let partial = failure.into_partial().expect("the accepted steps");
    assert_eq!(partial.status, LmStatus::Aborted);
    assert_eq!(partial.x[0], 1.5);
    assert_eq!((cost, partial.end_cost), (f64::INFINITY, f32::INFINITY));
    // The last accepted trial was under the cliff, within reach of it.
    assert!(lowest <= 1.0 + 0.55 * 0.55 && lowest < partial.start_cost as f64,
            "cost {} -> {lowest}", partial.start_cost);
}

/// The same in f64 with a finite jump, the same in the trials and in the
/// linearization.
#[test]
fn f64_a_cost_jump_after_an_accepted_step_fails_the_solve() {
    let mut problem = Cliff::<f64> { cliff: 1.5, reach: 0.05, trial_jump: 1e10, lin_jump: 1e10, crossed: false };
    let failure = simple_lm::lm_solve(&[0.0], &mut simple_lm::Dense, &mut problem, &LmConfig::<f64>::default())
        .expect_err("a cost jump");
    assert!(problem.crossed, "the solve never came within reach of the cliff");
    let (lowest, cost) = jump_costs(&failure.kind);
    assert_eq!(failure.to_string(), format!(
        "the cost jumped from {lowest:e} to {cost:e} after an accepted step (the cost is not continuous there) \
         (after {} accepted steps)",
        failure.partial.as_ref().unwrap().accepted_iterations));
    let partial = failure.into_partial().expect("the accepted steps");
    assert_eq!(partial.x[0], 1.5);
    assert_eq!(cost, 1.0 + 0.25 + 1e10);
    assert_eq!(partial.end_cost, cost);
    assert!(lowest <= 1.0 + 0.55 * 0.55 && lowest < partial.start_cost, "cost {} -> {lowest}", partial.start_cost);
}

/// A re-centering rise under [`simple_lm::MAX_COST_RISE`] is followed: the
/// first accepted point, at the minimum's cost 1000, is moved half the
/// limit up.
#[test]
fn a_rise_under_the_jump_limit_is_followed() {
    let nudge = (0.5 * simple_lm::MAX_COST_RISE * 1000.0).sqrt();
    let mut problem = Nudged::<f64> { nudge, advanced: false, every: false };
    let r = simple_lm::lm_solve(&[3.0], &mut simple_lm::Dense, &mut problem, &LmConfig::<f64>::default())
        .expect("the solve");
    assert_eq!(r.status, LmStatus::Converged, "after {} attempts", r.iterations);
    assert!((r.x[0] - 1.0).abs() < 1e-6, "ended at {}", r.x[0]);
}

/// A re-centering rise over [`simple_lm::MAX_COST_RISE`] ends the solve:
/// twice the limit, from the minimum's cost 1000.
#[test]
fn a_rise_over_the_jump_limit_fails_the_solve() {
    let nudge = (2.0 * simple_lm::MAX_COST_RISE * 1000.0).sqrt();
    let mut problem = Nudged::<f64> { nudge, advanced: false, every: false };
    let failure = simple_lm::lm_solve(&[3.0], &mut simple_lm::Dense, &mut problem, &LmConfig::<f64>::default())
        .expect_err("a cost jump");
    let (lowest, cost) = jump_costs(&failure.kind);
    assert!((lowest - 1000.0).abs() < 1e-6, "lowest {lowest}");
    let partial = failure.into_partial().expect("the accepted step");
    assert_eq!(partial.accepted_iterations, 1);
    // The cost at the nudged parameters, twice the limit up.
    assert_eq!(cost, quadratic(partial.x[0]));
    assert!((cost - lowest - 2.0 * simple_lm::MAX_COST_RISE * 1000.0).abs() < 0.01, "jumped to {cost}");
    assert_eq!(partial.end_cost, cost);
}

// The accepted trial is the f32 value just below 2. Re-centering by
// one last bit crosses the cliff. Stopping here must see what the
// next assembly would see, even if the trial met the target.
#[test]
fn a_jump_on_the_last_accept_overrides_the_stop() {
    use simple_lm::{LambdaDriver, LambdaState, LambdaStep};

    #[derive(Clone)]
    struct Stop;
    impl LambdaDriver<f32> for Stop {
        fn start(&mut self, cfg: &LmConfig<f32>, _: &LambdaState<f32>) -> f32 { cfg.initial_lambda }
        fn accepted(&mut self, _: &LambdaStep<f32>) -> Option<f32> { None }
        fn rejected(&mut self, _: &LambdaStep<f32>) -> Option<f32> { unreachable!() }
        fn factorization_failed(&mut self, _: f32, _: &LambdaState<f32>) -> Option<f32> { unreachable!() }
    }

    let cfg = LmConfig::<f32>::well_conditioned().with_initial_lambda(2.4e-5);
    for (name, config) in [
        ("convergence", cfg.clone()),
        ("threshold", LmConfig { cost_threshold: 1.00001, ..cfg.clone() }),
        ("parameter tolerance", LmConfig { parameter_tolerance: Some(0.1), ..cfg.clone() }),
        ("attempt limit", LmConfig { max_iters: 1, min_iters: 2, ..cfg.clone() }),
        ("accepted limit", LmConfig { max_accepted_iters: Some(1), min_iters: 2, ..cfg.clone() }),
        ("observer", cfg.clone().with_observer(|_: &simple_lm::LmIter<'_, f32>| std::ops::ControlFlow::Break(()))),
        ("driver", cfg.with_driver(Stop)),
    ] {
        let mut p = Cliff::<f32> { cliff: 2.0, reach: f32::EPSILON, trial_jump: 1e6, lin_jump: 1e6, crossed: false };
        let failure = simple_lm::lm_solve(&[1.995], &mut simple_lm::Dense, &mut p, &config)
            .expect_err(name);
        assert_eq!(jump_costs(&failure.kind), (1.0, 1_000_001.0), "{name}");
        let partial = failure.into_partial().unwrap();
        assert_eq!(partial.accepted_iterations, 1);
        assert_eq!(partial.x, [2.0]);
        assert_eq!(partial.end_cost, p.calc_cost(&partial.x));
    }
}

#[test]
fn a_nonfinite_cost_on_the_last_accept_keeps_the_correct_failure() {
    let cfg = LmConfig::<f64>::default().with_max_accepted_iters(1);
    for jump in [f64::NAN, f64::INFINITY] {
        let mut p = Cliff::<f64> { cliff: 2.0, reach: 0.01, trial_jump: jump, lin_jump: jump, crossed: false };
        let failure = simple_lm::lm_solve(&[0.0], &mut simple_lm::Dense, &mut p, &cfg)
            .expect_err("the committed cost is not finite");
        let r = failure.partial.as_ref().unwrap();
        assert_eq!(r.x, [2.0]);
        if jump.is_nan() {
            assert!(nan_lowest(&failure.kind) < r.start_cost);
            assert!(r.end_cost.is_nan());
        } else {
            assert_eq!(jump_costs(&failure.kind).1, jump);
            assert_eq!(r.end_cost, jump);
        }
    }
}

#[test]
fn the_last_accept_reports_a_small_rise_and_rechecks_the_target() {
    let mut cfg = LmConfig::<f64>::well_conditioned();
    cfg.cost_threshold = 1000.25;
    for cap in [Some(1), None] {
        cfg.max_accepted_iters = cap;
        let mut p = Nudged::<f64> { nudge: 1.0, advanced: false, every: false };
        let r = simple_lm::lm_solve(&[3.0], &mut simple_lm::Dense, &mut p, &cfg).unwrap();
        assert_eq!(r.end_cost, p.calc_cost(&r.x));
        if cap.is_some() {
            assert_eq!(r.status, LmStatus::MaxIterations);
            assert!(r.end_cost > cfg.cost_threshold);
        } else {
            assert_eq!(r.status, LmStatus::CostThreshold);
            assert!(r.end_cost <= cfg.cost_threshold);
            assert_eq!(r.accepted_iterations, 2);
        }
    }
}

#[test]
fn the_resident_loop_checks_the_last_accept_without_another_attempt() {
    let mut cfg = LmConfig::<f64>::well_conditioned();
    cfg.max_iters = 1;
    let mut solver = FakeDeviceSolver::new(usize::MAX, 5.0);
    let failure = simple_lm::lm_solve(&[3.0], &mut solver, &mut host_problem(), &cfg)
        .expect_err("the device moved the last step across the jump limit");
    let (lowest, cost) = jump_costs(&failure.kind);
    let r = failure.into_partial().unwrap();
    assert_eq!(r.iterations, 1);
    assert_eq!(r.accepted_iterations, 1);
    assert_eq!(cost, quadratic(r.x[0]));
    assert_eq!(cost, r.end_cost);
    assert!(cost > lowest * 1.01);
    assert_eq!(solver.device.linearizations, 0);
}
