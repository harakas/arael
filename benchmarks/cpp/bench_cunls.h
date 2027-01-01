// What every cuNLS runner does the same way, on top of bench.h. cuNLS
// (https://github.com/nvidia-isaac/cuNLS) runs the whole solve on an NVIDIA
// GPU, in f32.
//
// A runner writes its residuals as the Ceres runners do, functors templated on
// the scalar, and wraps a vector of them in AutoDiffFactors:
//
//     struct Prior {
//         float x0[3], isigma;
//         template <typename T> __host__ __device__ void operator()(const T* x, T* r) const {
//             for (int i = 0; i < 3; i++) r[i] = (x[i] - x0[i]) * isigma;
//         }
//     };
//     bench::AutoDiffFactors<Prior, 3, 3> priors(std::vector<Prior>{...});
//     problem.AddFactorBatch(&priors, state_pointers);
#ifndef ARAEL_BENCH_CUNLS_H
#define ARAEL_BENCH_CUNLS_H

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "cunls/common/cuda_stream.h"
#include "cunls/common/device_vector.h"
#include "cunls/common/helper.h"
#include "cunls/factor/sized_factor_batch.h"
#include "cunls/minimizer/problem/problem.h"
#include "cunls/minimizer/unconstrained/levenberg_marquardt_minimizer.h"
#include "cunls/state/vector_state_batch.h"

#include "bench.h"

namespace bench {

// -- forward differentiation ------------------------------------------------

// A value and its N derivatives: Ceres's Jet, in f32 and for the GPU.
template <int N>
struct Jet {
    float a;
    float v[N];

    Jet() = default;
    __host__ __device__ Jet(float x) : a(x) {
        for (int i = 0; i < N; i++) v[i] = 0.0f;
    }
};

// f(x) with derivative df at x.
template <int N>
__host__ __device__ Jet<N> chain(const Jet<N>& x, float f, float df) {
    Jet<N> r;
    r.a = f;
    for (int i = 0; i < N; i++) r.v[i] = df * x.v[i];
    return r;
}

// f(x, y) with derivatives dx at x and dy at y.
template <int N>
__host__ __device__ Jet<N> chain(const Jet<N>& x, const Jet<N>& y, float f, float dx, float dy) {
    Jet<N> r;
    r.a = f;
    for (int i = 0; i < N; i++) r.v[i] = dx * x.v[i] + dy * y.v[i];
    return r;
}

template <int N> __host__ __device__ Jet<N> operator-(const Jet<N>& x) { return chain(x, -x.a, -1.0f); }
template <int N> __host__ __device__ Jet<N> operator+(const Jet<N>& x, const Jet<N>& y) { return chain(x, y, x.a + y.a, 1.0f, 1.0f); }
template <int N> __host__ __device__ Jet<N> operator-(const Jet<N>& x, const Jet<N>& y) { return chain(x, y, x.a - y.a, 1.0f, -1.0f); }
template <int N> __host__ __device__ Jet<N> operator*(const Jet<N>& x, const Jet<N>& y) { return chain(x, y, x.a * y.a, y.a, x.a); }
template <int N> __host__ __device__ Jet<N> operator/(const Jet<N>& x, const Jet<N>& y) {
    const float inv = 1.0f / y.a, f = x.a * inv;
    return chain(x, y, f, inv, -f * inv);
}
template <int N> __host__ __device__ Jet<N> operator+(const Jet<N>& x, float y) { return chain(x, x.a + y, 1.0f); }
template <int N> __host__ __device__ Jet<N> operator+(float x, const Jet<N>& y) { return y + x; }
template <int N> __host__ __device__ Jet<N> operator-(const Jet<N>& x, float y) { return chain(x, x.a - y, 1.0f); }
template <int N> __host__ __device__ Jet<N> operator-(float x, const Jet<N>& y) { return chain(y, x - y.a, -1.0f); }
template <int N> __host__ __device__ Jet<N> operator*(const Jet<N>& x, float y) { return chain(x, x.a * y, y); }
template <int N> __host__ __device__ Jet<N> operator*(float x, const Jet<N>& y) { return y * x; }

template <int N> __host__ __device__ Jet<N> sin(const Jet<N>& x) { return chain(x, sinf(x.a), cosf(x.a)); }
template <int N> __host__ __device__ Jet<N> cos(const Jet<N>& x) { return chain(x, cosf(x.a), -sinf(x.a)); }
template <int N> __host__ __device__ Jet<N> asin(const Jet<N>& x) { return chain(x, asinf(x.a), 1.0f / sqrtf(1.0f - x.a * x.a)); }
template <int N> __host__ __device__ Jet<N> sqrt(const Jet<N>& x) {
    const float s = sqrtf(x.a);
    return chain(x, s, 0.5f / s);
}
template <int N> __host__ __device__ Jet<N> atan2(const Jet<N>& y, const Jet<N>& x) {
    const float inv = 1.0f / (x.a * x.a + y.a * y.a);
    return chain(y, x, atan2f(y.a, x.a), x.a * inv, -y.a * inv);
}

__host__ __device__ inline float value(float x) { return x; }
template <int N> __host__ __device__ float value(const Jet<N>& x) { return x.a; }

// -- the time of every iteration --------------------------------------------

// The end of every iteration of one cuNLS solve. cuNLS has no iteration
// callback, but it calls the factors from the host: once with derivatives at
// the start and after every accepted step, and once without at every step it
// tries, each time after it has read the previous step's outcome back. So an
// iteration ends at the first call after its trial, or with the solve. One
// batch of the problem carries the clock (AutoDiffFactors::clock).
class CunlsIterations {
public:
    void start() {
        ends_.clear();
        linearized_ = trial_ = false;
        start_ = now_ms();
    }

    void evaluated(bool derivatives) {
        // The evaluations before the first linearization are setup.
        if (!linearized_) {
            linearized_ = derivatives;
            return;
        }
        if (trial_) ends_.push_back(now_ms());
        trial_ = !derivatives;
    }

    // The iterations of the solve that has just returned. A step was accepted
    // when the cost moved: a rejected one leaves the states, and their cost,
    // as they were.
    std::vector<Iteration> take(const cunls::MinimizerSummary& s) {
        if (trial_) ends_.push_back(now_ms());
        if (ends_.size() != s.num_iterations || s.iteration_costs.size() != s.num_iterations) {
            fprintf(stderr, "cuNLS reports %zu iterations and %zu costs, the factors saw %zu\n",
                    s.num_iterations, s.iteration_costs.size(), ends_.size());
            exit(1);
        }
        IterClock clock;
        clock.start_at(start_);
        accepted_ = 0;
        for (size_t k = 0; k < ends_.size(); k++) {
            const float after = k + 1 < ends_.size() ? s.iteration_costs[k + 1] : s.final_cost;
            const bool accepted = after != s.iteration_costs[k];
            accepted_ += accepted;
            clock.attempt_at(ends_[k], accepted);
        }
        return clock.take();
    }

    // Accepted steps of the solve last taken.
    int accepted() const { return accepted_; }

private:
    std::vector<double> ends_;
    double start_ = 0;
    bool linearized_ = false;
    bool trial_ = false;
    int accepted_ = 0;
};

// -- factors ----------------------------------------------------------------

// `f` at the states of one factor, laid out one after another in `x`.
template <int S0, int... Rest, typename F, typename T>
__host__ __device__ void apply(const F& f, const T* x, T* r) {
    static_assert(sizeof...(Rest) <= 1, "a factor of one or two states");
    if constexpr (sizeof...(Rest) == 0) {
        f(x, r);
    } else {
        f(x, x + S0, r);
    }
}

template <typename F, int R, int... S>
__global__ void autodiff_kernel(const F* factors, const int* ids, size_t n_factors,
                                float const* const* states, float* residuals,
                                float* jacobians, size_t n) {
    const size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= n) return;
    const F& f = factors[ids != nullptr ? ids[t] : t % n_factors];
    constexpr int K = sizeof...(S), N = (S + ...);
    constexpr int size[K] = {S...};
    if (jacobians == nullptr) {
        float x[N], r[R];
        for (int k = 0, at = 0; k < K; at += size[k++])
            for (int i = 0; i < size[k]; i++) x[at + i] = states[t * K + k][i];
        apply<S...>(f, x, r);
        for (int i = 0; i < R; i++) residuals[t * R + i] = r[i];
        return;
    }
    Jet<N> x[N], r[R];
    for (int k = 0, at = 0; k < K; at += size[k++])
        for (int i = 0; i < size[k]; i++) {
            x[at + i] = Jet<N>(states[t * K + k][i]);
            x[at + i].v[at + i] = 1.0f;
        }
    apply<S...>(f, x, r);
    for (int i = 0; i < R; i++) {
        if (residuals != nullptr) residuals[t * R + i] = r[i].a;
        for (int c = 0; c < N; c++) jacobians[(t * R + i) * N + c] = r[i].v[c];
    }
}

// A batch of the residual functors `F`, each of R residuals over states of
// sizes S, with the Jacobian by forward differentiation in the kernel. `F`
// holds its data by value.
template <typename F, int R, int... S>
class AutoDiffFactors : public cunls::SizedFactorBatch<R, S...> {
public:
    explicit AutoDiffFactors(const std::vector<F>& factors)
        : cunls::SizedFactorBatch<R, S...>(factors.size()), factors_(factors) {
        this->SetNumActiveFactors(factors.size());
    }

    // Times the solve's iterations by this batch's calls. Of one batch only.
    CunlsIterations* clock = nullptr;

    bool Evaluate(float* residuals, float* jacobians, float const* const* state_pointers,
                  cudaStream_t stream, const int* factor_ids = nullptr,
                  size_t num_factor_ids = 0) const final {
        if (clock) clock->evaluated(jacobians != nullptr);
        const size_t n_factors = this->NumActiveFactors();
        const size_t n = num_factor_ids == 0 ? n_factors : num_factor_ids;
        if (n == 0) return true;
        constexpr int BLOCK = 256;
        autodiff_kernel<F, R, S...><<<static_cast<int>((n + BLOCK - 1) / BLOCK), BLOCK, 0, stream>>>(
            factors_.data(), factor_ids, n_factors, state_pointers, residuals, jacobians, n);
        using cunls::LogError;  // the macro names it without its namespace
        THROW_ON_CUDA_ERROR(cudaGetLastError());
        return true;
    }

private:
    cunls::dvector<F> factors_;
};

// -- the solve ----------------------------------------------------------------

// Every cuNLS runner's first call: `<runner> features` prints the version of
// the cuNLS it was built with and the GPU, for the harness's header, and
// returns true; any other arguments return false.
//
//     {"cunls_version": "0.4.5", "gpu": "NVIDIA GeForce RTX 4090"}
inline bool cunls_startup(int argc, char** argv) {
    if (argc != 2 || std::string(argv[1]) != "features") return false;
    cudaDeviceProp gpu;
    if (cudaGetDeviceProperties(&gpu, 0) != cudaSuccess) {
        fprintf(stderr, "%s: no CUDA GPU\n", argv[0]);
        exit(1);
    }
    printf("{\"cunls_version\": \"%s\", \"gpu\": \"%s\"}\n", CUNLS_VERSION, gpu.name);
    return true;
}

// Whether the runner's solver name asks for the Schur complement ("schur") or
// for the whole system ("sparse"); any other name ends the runner.
inline bool cunls_schur(const std::string& solver) {
    if (solver == "schur") return true;
    if (solver == "sparse") return false;
    fprintf(stderr, "unknown solver %s: expected schur or sparse\n", solver.c_str());
    exit(1);
}

// The options of every runner: cuNLS's defaults but for the stopping rule,
// which is the other systems' relative reduction of 1e-5 alone, and the first
// damping, CUNLS_LAMBDA0 if set.
inline cunls::LevenbergMarquardtMinimizerOptions cunls_options(int max_iters, bool schur, float lambda0) {
    if (const char* l = getenv("CUNLS_LAMBDA0")) lambda0 = static_cast<float>(atof(l));
    cunls::LevenbergMarquardtMinimizerOptions o;
    o.base_options.max_num_iterations = max_iters;
    o.base_options.state_tolerance = 0.0f;
    o.base_options.cost_tolerance = 0.0f;
    o.base_options.linear_system =
        schur ? cunls::LinearSystemType::SchurComplement : cunls::LinearSystemType::Assembled;
    o.relative_reduction_tolerance = 1e-5f;
    o.initial_lambda = lambda0;
    o.lambda_min = std::min(o.lambda_min, lambda0);
    return o;
}

// One timed solve: the minimizer's setup and its iterations. `iterations` is
// the clock one of the problem's batches carries. CERES_REPORT=1 (the harness
// sets it under TIMING and VERBOSE) prints cuNLS's own account of it.
inline Result cunls_solve(const cunls::LevenbergMarquardtMinimizerOptions& options, cunls::Problem& problem,
                          CunlsIterations& iterations) {
    cunls::CudaStream stream;
    iterations.start();
    const double start = now_ms();
    cunls::LevenbergMarquardtMinimizer minimizer(options);
    const cunls::MinimizerSummary summary = minimizer.Minimize(stream.GetStream(), problem);
    Result result;
    result.ms = now_ms() - start;
    result.iters = iterations.take(summary);
    result.attempts = static_cast<int>(summary.num_iterations);
    result.accepted = iterations.accepted();
    result.initial_cost = 2.0 * summary.initial_cost;  // cuNLS halves the sum of squares
    if (getenv("CERES_REPORT"))
        fprintf(stderr, "cuNLS: %zu iterations, %d accepted, cost %.6g -> %.6g, %s: %s\n", summary.num_iterations,
                result.accepted, summary.initial_cost, summary.final_cost,
                cunls::ToString(summary.termination_reason), summary.message.c_str());
    return result;
}

}  // namespace bench

#endif  // ARAEL_BENCH_CUNLS_H
