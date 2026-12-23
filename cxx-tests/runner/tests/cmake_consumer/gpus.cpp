// The machine's GPUs through the generated C++ interface, built with
// ARAEL_GPU=cuda,hip. Detection takes the first GPU of the listing, and
// finds none on a machine without a GPU or its libraries.
#include <fit.hpp>
#include <cstdio>

using namespace cxx_fit;

int main() {
    std::vector<GpuInfo> gpus = available_gpus();
    for (const GpuInfo& gpu : gpus)
        std::printf("gpu %u:%u %s\n", unsigned(gpu.backend), gpu.index, gpu.name);
    auto detected = detect_gpu();
    bool first = gpus.empty() ? !detected
        : (detected && detected->backend == gpus[0].backend && detected->index == gpus[0].index);
    bool built_in = has_gpu_runtime(GpuBackend::Cuda) && has_gpu_runtime(GpuBackend::Hip);
    std::printf("gpus %zu\ndetect_first %d\nbuilt_in %d\n", gpus.size(), first ? 1 : 0, built_in ? 1 : 0);
    return first && built_in ? 0 : 1;
}
