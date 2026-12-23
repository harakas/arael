// No Rust library is needed. A stale library must never receive a pointer.
#include <fit.hpp>
#include <cstdlib>
#include <string>

// Sizes at the first checked revision on this target. Review the shared
// revision before accepting a new layout, even when the model is unchanged.
#if defined(__linux__) && defined(__x86_64__) && defined(__LP64__)
static_assert(arael::solver_abi_revision == 1);
static_assert(sizeof(cxx_fit::SparseOptions) == 128);
static_assert(sizeof(cxx_fit::SolveFailure) == 72);
static_assert(sizeof(cxx_fit::SchurPlan) == 128);
static_assert(sizeof(cxx_fit::GpuReport) == 80);
#endif

namespace cxx_fit::ffi {
extern "C" const char* fit_arael_abi() { return "incompatible"; }
extern "C" void fit_sparse_options(SparseOptions*) { std::abort(); }
extern "C" void fit_lm_config(uint32_t, LmConfig*) { std::abort(); }
extern "C" Fit* fit_new() { std::abort(); }
extern "C" void fit_free(Fit*) { std::abort(); }
extern "C" FitSession* fit_session_new(const SparseOptions*) { std::abort(); }
extern "C" void fit_session_free(FitSession*) { std::abort(); }
extern "C" bool fit_gpu_detect(GpuInfo*) { std::abort(); }
}

template<class F>
bool refused(F call) {
    try {
        call();
    } catch (const std::runtime_error& e) {
        const std::string message(e.what());
        return message.find("Fit") != std::string::npos &&
               message.find("incompatible") != std::string::npos;
    }
    return false;
}

// An options constructor can be the first call, even before main.
const bool before_main = refused([] { cxx_fit::SparseOptions opts; });

int main() {
    return before_main &&
           refused([] { cxx_fit::LmConfig cfg; }) &&
           refused([] { cxx_fit::Fit root; }) &&
           refused([] { cxx_fit::LmSession session; }) &&
           refused([] { cxx_fit::detect_gpu(); }) ? 0 : 1;
}
