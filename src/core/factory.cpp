#include "core/solver_interface.hpp"

#include <stdexcept>
#include <string>
#include <vector>

#include "core/cpu/d2q9/solver.hpp"
#include "core/cpu/d3q19/solver.hpp"
#ifdef AERO_RL_ENABLE_CUDA
#include "core/cuda/d2q9/solver.hpp"
#include "core/cuda/d3q19/solver.hpp"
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
    if (config.nz == 0 || (config.nz > 1 && config.nz < 4)) {
        throw std::invalid_argument(
            "Grid dimension nz must be 1 (2D D2Q9) or >= 4 (3D D3Q19).");
    }
    const bool is_3d = (config.nz > 1);

    if (backend == "cpu") {
        return is_3d ? cpu::d3q19::create_cpu_solver_3d(config) : cpu::create_cpu_solver(config);
    }
    if (backend == "cuda") {
#ifdef AERO_RL_ENABLE_CUDA
        return is_3d ? cuda::d3q19::create_cuda_solver_3d(config)
                     : cuda::create_cuda_solver(config);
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
