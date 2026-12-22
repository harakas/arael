// What every Ceres runner does the same way, on top of bench.h.
#ifndef ARAEL_BENCH_CERES_H
#define ARAEL_BENCH_CERES_H

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <ceres/ceres.h>

#include "bench.h"

namespace bench {

// Removes a "_cuda" suffix from a runner's solver name and says whether it
// was there. A "_cuda" solver factors on the GPU: Ceres's CUDA_SPARSE
// (cuDSS), which needs a Ceres built with CUDA and cuDSS.
//
//     std::string s = "sparse_schur_cuda";
//     bool cuda = bench::strip_cuda(&s);  // true, s == "sparse_schur"
inline bool strip_cuda(std::string* solver) {
    const std::string suffix = "_cuda";
    if (solver->size() <= suffix.size() ||
        solver->compare(solver->size() - suffix.size(), suffix.size(), suffix) != 0)
        return false;
    solver->resize(solver->size() - suffix.size());
    return true;
}

// Whether Ceres's sparse direct solvers factor on the GPU here: Ceres's own
// option check of SPARSE_SCHUR and SPARSE_NORMAL_CHOLESKY with CUDA_SPARSE.
inline bool cuda_sparse_factor() {
    for (auto type : {ceres::SPARSE_SCHUR, ceres::SPARSE_NORMAL_CHOLESKY}) {
        ceres::Solver::Options options;
        options.linear_solver_type = type;
        options.sparse_linear_algebra_library_type = ceres::CUDA_SPARSE;
        std::string error;
        if (!options.IsValid(&error)) return false;
    }
    return true;
}

// The version of the Ceres library loaded at run time, from the first line of
// its report: "Solver Summary (v 2.2.0-eigen-(3.4.0)-..." gives "2.2.0".
// Empty when the report has no version.
inline std::string library_version() {
    const std::string report = ceres::Solver::Summary().FullReport();
    const size_t start = report.find("(v ");
    if (start == std::string::npos) return "";
    const size_t end = report.find_first_of("-)", start + 3);
    return report.substr(start + 3, end == std::string::npos ? std::string::npos : end - start - 3);
}

// Every Ceres runner's first call. Stops the runner when the Ceres library
// loaded is not the one its headers came from (LD_LIBRARY_PATH can swap it).
// `<runner> features` then prints the library's version and whether its
// sparse factorizations run on the GPU (cuda_sparse_factor), for the harness
// to choose its rows, and returns true; any other arguments return false.
//
//     {"ceres_version": "2.2.0", "cuda_sparse": false}
inline bool startup(int argc, char** argv) {
    const std::string loaded = library_version();
    if (loaded != CERES_VERSION_STRING) {
        fprintf(stderr, "%s: built against Ceres %s, but the Ceres library loaded is %s\n", argv[0],
                CERES_VERSION_STRING, loaded.empty() ? "of unknown version" : loaded.c_str());
        exit(1);
    }
    if (argc != 2 || std::string(argv[1]) != "features") return false;
    printf("{\"ceres_version\": \"%s\", \"cuda_sparse\": %s}\n", loaded.c_str(),
           cuda_sparse_factor() ? "true" : "false");
    return true;
}

inline bool sparse_direct(ceres::LinearSolverType solver) {
    return solver == ceres::SPARSE_SCHUR || solver == ceres::SPARSE_NORMAL_CHOLESKY;
}

// IsValid accepts CUDA_SPARSE on solvers that ignore the sparse library.
inline void check_options(ceres::Solver::Options& options, bool cuda) {
    if (cuda) {
        if (!sparse_direct(options.linear_solver_type)) {
            fprintf(stderr, "_cuda requires sparse_schur or sparse_normal_cholesky\n");
            exit(2);
        }
        options.sparse_linear_algebra_library_type = ceres::CUDA_SPARSE;
    }
    std::string error;
    if (!options.IsValid(&error)) {
        fprintf(stderr, "ceres rejects the options: %s\n", error.c_str());
        exit(1);
    }
}

// CERES_VERBOSE=1: Ceres prints each iteration (cost, |gradient|, |step|) on
// stdout. Every runner calls it before the solve.
inline void progress(ceres::Solver::Options* options) {
    if (getenv("CERES_VERBOSE")) options->minimizer_progress_to_stdout = true;
}

// Ceres can change the solver after inspecting the problem.
inline bool used_cuda_sparse(const ceres::Solver::Summary& summary) {
    return summary.IsSolutionUsable() && summary.num_linear_solves > 0 &&
           sparse_direct(summary.linear_solver_type_used) &&
           summary.linear_solver_type_used == summary.linear_solver_type_given &&
           summary.sparse_linear_algebra_library_type == ceres::CUDA_SPARSE;
}

// CERES_REPORT=1 (the harness sets it under TIMING and VERBOSE) or
// CERES_VERBOSE=1: Ceres's full report on stderr, with its own phase times
// and the termination criterion. Every runner calls it after the solve.
inline void report(const ceres::Solver::Summary& summary, bool cuda = false) {
    if (cuda && !used_cuda_sparse(summary)) {
        fprintf(stderr, "Ceres did not complete the requested CUDA sparse solve\n%s\n", summary.FullReport().c_str());
        exit(1);
    }
    if (getenv("CERES_REPORT") || getenv("CERES_VERBOSE")) fprintf(stderr, "%s\n", summary.FullReport().c_str());
}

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
