// What every SymForce runner does the same way, on top of bench.h.
#ifndef ARAEL_BENCH_SYMFORCE_H
#define ARAEL_BENCH_SYMFORCE_H

#include <algorithm>
#include <cstddef>
#include <vector>

#include "bench.h"

namespace bench {

// The iterations of one SymForce solve, from its stats. `start_ms` is
// now_ms() where the solve's timing started.
//
// SymForce has no iteration hook. symforce_iteration_times.patch, applied to
// the SymForce checkout the runners are built against, makes its solve loop
// record when each Iterate() call returned (stats.iteration_end_ms, on
// now_ms()'s clock). A call is one attempt: its record in stats.iterations,
// which begins with one entry for the initial state, says whether the update
// was accepted.
//
//     const double start_ms = bench::now_ms();
//     auto stats = optimizer.Optimize(values);
//     result.iters = bench::symforce_iterations(stats, start_ms);
template <typename Stats>
std::vector<Iteration> symforce_iterations(const Stats& stats, double start_ms) {
    IterClock clock;
    clock.start_at(start_ms);
    const size_t attempts =
        std::min(stats.iteration_end_ms.size(), stats.iterations.size() - std::min<size_t>(1, stats.iterations.size()));
    for (size_t i = 0; i < attempts; i++) {
        clock.attempt_at(stats.iteration_end_ms[i], stats.iterations[i + 1].update_accepted);
    }
    return clock.take();
}

}  // namespace bench

#endif  // ARAEL_BENCH_SYMFORCE_H
