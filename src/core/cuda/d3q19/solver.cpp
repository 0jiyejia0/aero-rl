#include "core/cuda/d3q19/solver.hpp"

#include <cmath>
#include <cstdio>
#include <stdexcept>

#include <cuda_runtime_api.h>

#include "core/cuda/cuda_utils.hpp"
#include "core/cuda/d3q19/kernels.cuh"

namespace aero_rl::cuda::d3q19 {

namespace {

// Check device divergence flag every 64 steps (and at end of step()) for early exit with <1% overhead.
constexpr std::size_t kDivergeCheckInterval = 64;

void validate_config_3d(const SolverConfig& cfg) {
    if (cfg.nx < 4 || cfg.ny < 4 || cfg.nz < 4) {
        throw std::invalid_argument(
            "3D grid dimensions must satisfy nx >= 4, ny >= 4, and nz >= 4.");
    }
    if (!std::isfinite(cfg.nu) || cfg.nu <= Scalar{0}) {
        throw std::invalid_argument("Kinematic viscosity nu must be finite and > 0.");
    }
    if (!std::isfinite(cfg.rho0) || cfg.rho0 <= Scalar{0}) {
        throw std::invalid_argument("Reference density rho0 must be finite and > 0.");
    }
    if (!std::isfinite(cfg.u_inlet) || std::abs(cfg.u_inlet) >= Scalar{1}) {
        throw std::invalid_argument("Inlet velocity u_inlet must be finite with |u_inlet| < 1.");
    }
    if (cfg.collision == CollisionModel::TRT &&
        (!std::isfinite(cfg.trt_magic) || cfg.trt_magic <= Scalar{0})) {
        throw std::invalid_argument("TRT magic parameter trt_magic must be finite and > 0.");
    }
}

} // namespace

CudaSolver3D::CudaSolver3D(const SolverConfig& config) : config_(config) {
    validate_config_3d(config_);

    const Scalar tau_plus = Scalar{3} * config_.nu + Scalar{0.5f};
    omega_plus_ = Scalar{1} / tau_plus;
    if (config_.collision == CollisionModel::TRT) {
        const Scalar tau_minus = config_.trt_magic / (Scalar{3} * config_.nu) + Scalar{0.5f};
        omega_minus_ = Scalar{1} / tau_minus;
    } else {
        omega_minus_ = omega_plus_;
    }

    buffers_.allocate(config_.nx, config_.ny, config_.nz);
    reset();
}

void CudaSolver3D::reset() {
    AERO_CUDA_CHECK(cudaMemsetAsync(buffers_.d_diverged, 0, sizeof(int), buffers_.stream));
    launch_init_equilibrium_3d(buffers_, config_.rho0, config_.u_inlet);
    AERO_CUDA_CHECK(cudaGetLastError());
    AERO_CUDA_CHECK(cudaStreamSynchronize(buffers_.stream));
    step_count_ = 0;
    diverged_ = false;
    host_fields_dirty_ = true;
}

void CudaSolver3D::set_obstacle_mask(const std::uint8_t* mask, std::size_t size) {
    if (mask == nullptr) {
        throw std::invalid_argument("Obstacle mask pointer must not be null.");
    }
    if (size != buffers_.num_cells) {
        throw std::invalid_argument("Obstacle mask size must equal nx * ny * nz.");
    }

    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buffers_.d_mask_staging, mask, size * sizeof(std::uint8_t),
        cudaMemcpyHostToDevice, buffers_.stream));
    launch_apply_mask_3d(buffers_, config_.rho0);
    AERO_CUDA_CHECK(cudaGetLastError());
    AERO_CUDA_CHECK(cudaStreamSynchronize(buffers_.stream));
    host_fields_dirty_ = true;
}

void CudaSolver3D::sync_diverged_flag() {
    AERO_CUDA_CHECK(cudaGetLastError());
    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buffers_.h_diverged, buffers_.d_diverged, sizeof(int),
        cudaMemcpyDeviceToHost, buffers_.stream));
    AERO_CUDA_CHECK(cudaStreamSynchronize(buffers_.stream));
    if (*buffers_.h_diverged != 0) {
        diverged_ = true;
    }
}

void CudaSolver3D::step(std::size_t n_steps) {
    if (diverged_ || n_steps == 0) {
        return;
    }
    const bool is_channel = (config_.boundary == BoundaryCondition::ChannelFreeSlip ||
                             config_.boundary == BoundaryCondition::ChannelNoSlip);
    std::size_t since_check = 0;

    for (std::size_t s = 0; s < n_steps; ++s) {
        launch_collide_3d(buffers_, omega_plus_, omega_minus_);
        launch_stream_and_macro_3d(buffers_, config_.boundary, config_.rho0);
        if (is_channel) {
            launch_channel_inlet_outlet_3d(buffers_, config_.u_inlet, config_.rho0);
        }
        buffers_.swap_populations();
        ++step_count_;
        ++since_check;

        if (since_check >= kDivergeCheckInterval) {
            sync_diverged_flag();
            since_check = 0;
            if (diverged_) {
                break;
            }
        }
    }
    if (!diverged_ && since_check > 0) {
        sync_diverged_flag();
    }
    host_fields_dirty_ = true;
}

bool CudaSolver3D::sync_host_fields_if_needed() const noexcept {
    if (!host_fields_dirty_) {
        return true;
    }
    const std::size_t bytes = buffers_.num_cells * sizeof(Scalar);
    cudaError_t err = cudaMemcpyAsync(
        buffers_.h_rho, buffers_.d_rho, bytes, cudaMemcpyDeviceToHost, buffers_.stream);
    if (err == cudaSuccess) {
        err = cudaMemcpyAsync(
            buffers_.h_ux, buffers_.d_ux, bytes, cudaMemcpyDeviceToHost, buffers_.stream);
    }
    if (err == cudaSuccess) {
        err = cudaMemcpyAsync(
            buffers_.h_uy, buffers_.d_uy, bytes, cudaMemcpyDeviceToHost, buffers_.stream);
    }
    if (err == cudaSuccess) {
        err = cudaMemcpyAsync(
            buffers_.h_uz, buffers_.d_uz, bytes, cudaMemcpyDeviceToHost, buffers_.stream);
    }
    if (err == cudaSuccess) {
        err = cudaStreamSynchronize(buffers_.stream);
    }
    if (err != cudaSuccess) {
        std::fprintf(stderr, "aero_rl 3D CUDA lazy field sync failed: %s\n",
                     cudaGetErrorString(err));
        diverged_ = true;
        return false;
    }
    host_fields_dirty_ = false;
    return true;
}

FieldView CudaSolver3D::density() const noexcept {
    if (!sync_host_fields_if_needed()) {
        return FieldView{nullptr, buffers_.nx, buffers_.ny, buffers_.nz, DeviceType::CPU};
    }
    return FieldView{buffers_.h_rho, buffers_.nx, buffers_.ny, buffers_.nz, DeviceType::CPU};
}

FieldView CudaSolver3D::velocity_x() const noexcept {
    if (!sync_host_fields_if_needed()) {
        return FieldView{nullptr, buffers_.nx, buffers_.ny, buffers_.nz, DeviceType::CPU};
    }
    return FieldView{buffers_.h_ux, buffers_.nx, buffers_.ny, buffers_.nz, DeviceType::CPU};
}

FieldView CudaSolver3D::velocity_y() const noexcept {
    if (!sync_host_fields_if_needed()) {
        return FieldView{nullptr, buffers_.nx, buffers_.ny, buffers_.nz, DeviceType::CPU};
    }
    return FieldView{buffers_.h_uy, buffers_.nx, buffers_.ny, buffers_.nz, DeviceType::CPU};
}

FieldView CudaSolver3D::velocity_z() const noexcept {
    if (!sync_host_fields_if_needed()) {
        return FieldView{nullptr, buffers_.nx, buffers_.ny, buffers_.nz, DeviceType::CPU};
    }
    return FieldView{buffers_.h_uz, buffers_.nx, buffers_.ny, buffers_.nz, DeviceType::CPU};
}

FieldView CudaSolver3D::density_device() const noexcept {
    return FieldView{buffers_.d_rho, buffers_.nx, buffers_.ny, buffers_.nz, DeviceType::CUDA};
}

FieldView CudaSolver3D::velocity_x_device() const noexcept {
    return FieldView{buffers_.d_ux, buffers_.nx, buffers_.ny, buffers_.nz, DeviceType::CUDA};
}

FieldView CudaSolver3D::velocity_y_device() const noexcept {
    return FieldView{buffers_.d_uy, buffers_.nx, buffers_.ny, buffers_.nz, DeviceType::CUDA};
}

FieldView CudaSolver3D::velocity_z_device() const noexcept {
    return FieldView{buffers_.d_uz, buffers_.nx, buffers_.ny, buffers_.nz, DeviceType::CUDA};
}

void CudaSolver3D::sync_for_external_stream(std::uintptr_t consumer_stream) const {
    if (consumer_stream == 0) {
        AERO_CUDA_CHECK(cudaStreamSynchronize(buffers_.stream));
        return;
    }
    // Map DLPack stream conventions (1=legacy, 2=per-thread, >2=raw cudaStream_t) onto a
    // device-side Event wait so our non-blocking solver stream finishes before consumer reads.
    cudaStream_t target = nullptr;
    if (consumer_stream == 1) {
        target = cudaStreamLegacy;
    } else if (consumer_stream == 2) {
        target = cudaStreamPerThread;
    } else {
        target = reinterpret_cast<cudaStream_t>(consumer_stream);
    }
    if (target == buffers_.stream) {
        return;
    }
    AERO_CUDA_CHECK(cudaEventRecord(buffers_.sync_event, buffers_.stream));
    AERO_CUDA_CHECK(cudaStreamWaitEvent(target, buffers_.sync_event, 0));
}

ForceResult CudaSolver3D::compute_forces() {
    if (diverged_ || step_count_ == 0) {
        return ForceResult{0.0, 0.0, 0.0};
    }
    AERO_CUDA_CHECK(
        cudaMemsetAsync(buffers_.d_force_accum, 0, 3 * sizeof(double), buffers_.stream));
    launch_momentum_exchange_forces_3d(buffers_, config_.boundary);
    AERO_CUDA_CHECK(cudaGetLastError());
    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buffers_.h_force_accum, buffers_.d_force_accum, 3 * sizeof(double),
        cudaMemcpyDeviceToHost, buffers_.stream));
    AERO_CUDA_CHECK(cudaStreamSynchronize(buffers_.stream));

    const double fx = buffers_.h_force_accum[0];
    const double fy = buffers_.h_force_accum[1];
    const double fz = buffers_.h_force_accum[2];
    if (!std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(fz)) {
        diverged_ = true;
        return ForceResult{0.0, 0.0, 0.0};
    }
    return ForceResult{fx, fy, fz};
}

double CudaSolver3D::total_mass() const {
    AERO_CUDA_CHECK(cudaMemsetAsync(buffers_.d_mass_accum, 0, sizeof(double), buffers_.stream));
    launch_total_mass_3d(buffers_);
    AERO_CUDA_CHECK(cudaGetLastError());
    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buffers_.h_mass_accum, buffers_.d_mass_accum, sizeof(double),
        cudaMemcpyDeviceToHost, buffers_.stream));
    AERO_CUDA_CHECK(cudaStreamSynchronize(buffers_.stream));
    return *buffers_.h_mass_accum;
}

std::unique_ptr<ISolver> create_cuda_solver_3d(const SolverConfig& config) {
    return std::make_unique<CudaSolver3D>(config);
}

} // namespace aero_rl::cuda::d3q19
