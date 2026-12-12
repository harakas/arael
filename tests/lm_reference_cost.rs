//! A step is compared with the cost of the parameters the solve stands on,
//! as their linearization computed it, not with the cost the last accepted
//! trial point evaluated to. The two differ when the trial point is
//! re-centered before it is linearized: an f32 bundle adjustment rounds
//! its reference rotations then, which moves the cost by parts per
//! million. With the trial's cost as the reference, parameters whose cost
//! is above it reject every step, and the solve raises the damping to its
//! ceiling one attempt after another.

use arael::simple_lm::{self, CooMatrix, LmConfig, LmProblem, LmProblemInternals, LmStatus};

/// `cost(x) = 1000 + (x - 1)^2`, whose `advance` moves the first accepted
/// parameters by `nudge`: their cost is then above the cost their step was
/// accepted at.
struct Nudged<T> {
    nudge: T,
    advanced: bool,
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
                if !self.advanced {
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
    let mut problem = Nudged::<f32> { nudge: 0.1, advanced: false };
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
    let mut problem = Nudged::<f32> { nudge: 1.0, advanced: false };
    let r = simple_lm::lm_solve(&[3.0], &mut simple_lm::Dense, &mut problem, &LmConfig::<f32>::default())
        .expect("the solve");
    assert_eq!(r.status, LmStatus::Converged, "after {} attempts", r.iterations);
    assert!((r.x[0] - 1.0).abs() < 1e-3, "ended at {}", r.x[0]);
}

#[test]
fn f64_ends_at_the_minimum() {
    let mut problem = Nudged::<f64> { nudge: 0.1, advanced: false };
    let r = simple_lm::lm_solve(&[3.0], &mut simple_lm::Dense, &mut problem, &LmConfig::<f64>::default())
        .expect("the solve");
    assert_eq!(r.status, LmStatus::Converged, "after {} attempts", r.iterations);
    assert!((r.x[0] - 1.0).abs() < 1e-6, "ended at {}", r.x[0]);
    assert!(r.iterations <= 4, "{} attempts", r.iterations);
}
