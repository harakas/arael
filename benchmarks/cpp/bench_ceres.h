// What every Ceres runner does the same way, on top of bench.h.
#ifndef ARAEL_BENCH_CERES_H
#define ARAEL_BENCH_CERES_H

#include <vector>

#include <ceres/ceres.h>

#include "bench.h"

namespace bench {

// The time of every iteration of one Ceres solve, read from its iteration
// callback. A Ceres iteration is one linear solve, so it is an attempt:
// a rejected step and the retry that follows make one iteration that is not
// clean. Iteration 0 is the initial evaluation and belongs to the first.
//
// Construct it right before the solve: it adds itself to the options and
// starts the clock.
//
//     bench::CeresIterations iterations(&options);
//     ceres::Solve(options, &problem, &summary);
//     result.iters = iterations.take();
class CeresIterations : public ceres::IterationCallback {
public:
    explicit CeresIterations(ceres::Solver::Options* options) {
        options->callbacks.push_back(this);
        clock_.start();
    }

    ceres::CallbackReturnType operator()(const ceres::IterationSummary& it) override {
        if (it.iteration > 0) clock_.attempt(it.step_is_successful);
        return ceres::SOLVER_CONTINUE;
    }

    std::vector<Iteration> take() { return clock_.take(); }

private:
    IterClock clock_;
};

}  // namespace bench

#endif  // ARAEL_BENCH_CERES_H
