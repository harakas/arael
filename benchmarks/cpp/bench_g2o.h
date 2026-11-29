// What every g2o runner does the same way, on top of bench.h.
#ifndef ARAEL_BENCH_G2O_H
#define ARAEL_BENCH_G2O_H

#include <g2o/core/hyper_graph_action.h>
#include <g2o/core/optimization_algorithm_levenberg.h>

#include "bench.h"

namespace bench {

// A post-iteration action that counts g2o's damping trials and reads the
// iteration clock.
//
// g2o keeps its damping retries inside OptimizationAlgorithmLevenberg::solve()
// and reports the count only for the round just finished (levenbergIteration()
// is reset every round), so summing them from a post-iteration action is the
// one way to see the attempts from outside. The alternative, g2o's batch
// statistics, costs measurable time and cannot run inside a timed solve. An
// iteration is clean when it took one trial. `lev` stays null under
// Gauss-Newton, which has no retries: `trials` then stays 0 and every
// iteration is clean.
//
// g2o also calls its post-iteration actions once before the first iteration,
// with iteration -1; that call is neither counted nor timed.
//
//     auto* iterations = new bench::G2oIterations();
//     iterations->lev = lev;
//     opt.addPostIterationAction(iterations);
//     iterations->clock.start();
//     opt.optimize(max_iters);
//     result.iters = iterations->clock.take();
struct G2oIterations : public g2o::HyperGraphAction {
    g2o::OptimizationAlgorithmLevenberg* lev = nullptr;
    int trials = 0;
    IterClock clock;
    g2o::HyperGraphAction* operator()(const g2o::HyperGraph*,
                                      Parameters* parameters = 0) override {
        const auto* at = static_cast<const ParametersIteration*>(parameters);
        if (at && at->iteration < 0) return this;
        const int n = lev ? lev->levenbergIteration() : 1;
        if (lev) trials += n;
        clock.iteration(n == 1);
        return this;
    }
};

}  // namespace bench

#endif  // ARAEL_BENCH_G2O_H
