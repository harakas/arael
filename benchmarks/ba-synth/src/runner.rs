//! The arael rows: what one row is (`Problem`), the linear solver routes,
//! and the harness's `Model` for the f64 and f32 roots.

use std::rc::Rc;

use crate::{model, scene};

/// What one arael row is: the scene, the damping, the linear solver route.
pub struct Problem {
    pub scene: Rc<scene::Scene>,
    pub lambda0: f64,
    pub route: Route,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Route {
    /// The whole system, factorized as one.
    Sparse,
    /// The points marginalized, the reduced system factorized.
    Schur,
    /// The same reduction, solved by preconditioned conjugate gradients
    /// (Ceres's iterative_schur).
    SchurCg,
}

impl Route {
    pub fn label(self, precision: &str) -> String {
        let r = match self {
            Route::Sparse => "sparse",
            Route::Schur => "schur",
            Route::SchurCg => "schur-cg",
        };
        format!("arael LM {precision} {r}")
    }
}

/// The arael rows: the route and whether the model is the f32 one.
pub fn routes() -> Vec<(Route, bool)> {
    vec![
        (Route::Schur, false),
        (Route::Schur, true),
        (Route::SchurCg, false),
        (Route::SchurCg, true),
        (Route::Sparse, false),
    ]
}

pub fn label_of(route: Route, f32_row: bool) -> String {
    route.label(if f32_row { "f32" } else { "f64" })
}

/// The conjugate gradients' settings: ARAEL_CG_TOL and the others, the
/// tolerance 1e-3 when unset (bal's measured choice for bundle adjustment).
pub fn cg_options() -> arael::simple_lm::CgParams {
    bench_harness::arael::cg(1e-3)
}

type Solved<T> = Result<arael::simple_lm::LmResult<T>, arael::simple_lm::SolveFailure<T>>;

fn options(route: Route) -> arael::simple_lm::SparseFaerOptions {
    use arael::simple_lm::SchurPolicy;
    let o = bench_harness::arael::sparse_options()
        .with_mixed_precision(bench_harness::arael::mixed_precision())
        .with_gpu(bench_harness::arael::gpu());
    match route {
        Route::Sparse => o.with_policy(SchurPolicy::Never),
        Route::Schur => o.with_policy(bench_harness::arael::schur_policy().unwrap_or(SchurPolicy::Force))
            .with_ordering(bench_harness::arael::ordering().unwrap_or(arael::simple_lm::SolveOrdering::NestedDissection)),
        Route::SchurCg => o.with_policy(SchurPolicy::Force).with_iterative_schur(cg_options()),
    }
}

impl bench_harness::arael::Model for model::Scene {
    type Scalar = f64;
    type Input = Problem;
    type Solution = scene::Solution;
    // Bundle adjustment: the gain-ratio driver, as bal.
    const NIELSEN: bool = true;
    fn lambda0(p: &Problem) -> f64 { p.lambda0 }
    fn build(p: &Problem) -> Self { model::build_f64(&p.scene) }
    fn serialize(&mut self, out: &mut Vec<f64>) { arael::simple_lm::RootProblem::serialize(self, out); }
    fn deserialize(&mut self, x: &[f64]) { arael::simple_lm::RootProblem::deserialize(self, x); }
    fn solution(&self) -> scene::Solution { model::solution(&self.frames, &self.points, &self.cameras) }
    fn solve(p: &Problem, params: &[f64], m: &mut Self, cfg: &arael::simple_lm::LmConfig<f64>,
             ctx: &mut arael::threads::Context) -> Solved<f64> {
        let mut solver = arael::simple_lm::SparseFaer::from_options(&options(p.route));
        arael::simple_lm::lm_solve_with_context(params, &mut solver, m, cfg, ctx)
    }
    fn inexact(p: &Problem) -> bool { p.route == Route::SchurCg }
}

impl bench_harness::arael::Model for model::SceneF {
    type Scalar = f32;
    type Input = Problem;
    type Solution = scene::Solution;
    const NIELSEN: bool = true;
    fn lambda0(p: &Problem) -> f64 { p.lambda0 }
    fn build(p: &Problem) -> Self { model::build_f32(&p.scene) }
    fn serialize(&mut self, out: &mut Vec<f32>) { arael::simple_lm::RootProblem::serialize(self, out); }
    fn deserialize(&mut self, x: &[f32]) { arael::simple_lm::RootProblem::deserialize(self, x); }
    fn solution(&self) -> scene::Solution { model::solution(&self.frames, &self.points, &self.cameras) }
    fn solve(p: &Problem, params: &[f32], m: &mut Self, cfg: &arael::simple_lm::LmConfig<f32>,
             ctx: &mut arael::threads::Context) -> Solved<f32> {
        let mut solver = arael::simple_lm::SparseFaer::<f32>::from_options(&options(p.route));
        arael::simple_lm::lm_solve_with_context(params, &mut solver, m, cfg, ctx)
    }
    fn inexact(p: &Problem) -> bool { p.route == Route::SchurCg }
}

/// One solve capped at `iters` iterations, without the probes: the memory
/// pass.
pub fn capped<M: bench_harness::arael::Model<Input = Problem, Solution = scene::Solution>>(p: &Problem, iters: usize)
    -> Option<scene::Solution> {
    let mut m = M::build(p);
    let mut x = Vec::new();
    bench_harness::arael::Model::serialize(&mut m, &mut x);
    let cfg = bench_harness::arael::config::<M>(p, iters);
    let r = <M as bench_harness::arael::Model>::solve(p, &x, &mut m, &cfg, &mut Default::default()).ok()?;
    bench_harness::arael::Model::deserialize(&mut m, &r.x);
    Some(bench_harness::arael::Model::solution(&m))
}
