// What every GTSAM runner does the same way, on top of bench.h.
#ifndef ARAEL_BENCH_GTSAM_H
#define ARAEL_BENCH_GTSAM_H

#include <vector>

#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>

#include "bench.h"

namespace bench {

// The time of every iteration of one GTSAM Levenberg-Marquardt solve, read
// from the optimizer's iteration hook. GTSAM keeps its damping retries inside
// an iteration; getInnerIterations() counts every trial, so an iteration is
// clean when the count went up by one.
//
// The hook lives in the params, which the optimizer copies: construct this
// before the optimizer and keep it alive through the solve.
//
//     bench::GtsamIterations iterations(&params);
//     iterations.start();                    // where the solve's timing starts
//     gtsam::LevenbergMarquardtOptimizer optimizer(graph, init, params);
//     iterations.watch(&optimizer);
//     optimizer.optimize();
//     result.iters = iterations.take();
class GtsamIterations {
public:
    explicit GtsamIterations(gtsam::LevenbergMarquardtParams* params) {
        params->iterationHook = [this](size_t, double, double) {
            const int trials = optimizer_ ? optimizer_->getInnerIterations() : trials_ + 1;
            clock_.iteration(trials - trials_ == 1);
            trials_ = trials;
        };
    }
    GtsamIterations(const GtsamIterations&) = delete;
    GtsamIterations& operator=(const GtsamIterations&) = delete;

    void start() {
        trials_ = 0;
        clock_.start();
    }

    // The optimizer whose trials are counted; without one every iteration
    // reads as clean.
    void watch(const gtsam::LevenbergMarquardtOptimizer* optimizer) { optimizer_ = optimizer; }

    std::vector<Iteration> take() { return clock_.take(); }

private:
    const gtsam::LevenbergMarquardtOptimizer* optimizer_ = nullptr;
    int trials_ = 0;
    IterClock clock_;
};

}  // namespace bench

#endif  // ARAEL_BENCH_GTSAM_H
