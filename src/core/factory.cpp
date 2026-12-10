#include "core/solver_interface.hpp"

#include <stdexcept>
#include <string>
#include <vector>

#include "core/cpu/solver.hpp"
#ifdef AERO_RL_ENABLE_CUDA
#include "core/cuda/solver.hpp"
#endif

namespace aero_rl {

std::vector<std::string_view> available_backends() {
#ifdef AERO_RL_ENABLE_CUDA
    return {"cpu", "cuda"};
#else
    return {"cpu"};
#endif
}

std::unique_ptr<ISolver> create_solver(
    std::string_view backend,
    const SolverConfig& config) {
    if (backend == "cpu") {
        return cpu::create_cpu_solver(config);
    }
    if (backend == "cuda") {
#ifdef AERO_RL_ENABLE_CUDA
        return cuda::create_cuda_solver(config);
#else
        throw std::runtime_error(
            "CUDA backend is not enabled in this build (ENABLE_CUDA=OFF).");
#endif
    }
#ifdef AERO_RL_ENABLE_CUDA
    throw std::invalid_argument(
        "Unknown solver backend: '" + std::string(backend) +
        "'. Supported backends: 'cpu', 'cuda'.");
#else
    throw std::invalid_argument(
        "Unknown solver backend: '" + std::string(backend) +
        "'. Supported backends: 'cpu'.");
#endif
}

} // namespace aero_rl
