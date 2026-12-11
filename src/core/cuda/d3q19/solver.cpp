#include "core/cuda/d3q19/solver.hpp"

#include <algorithm>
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
// Precomputed 18 * sqrt(2) constant for LBM Smagorinsky eddy-viscosity quadratic root.
constexpr Scalar kSmagPrefactor = Scalar{25.45584412271571f};
// Maximum allowed moving-wall speed magnitude (subsonic LBM stability limit, Ma < 0.866).
constexpr Scalar kMaxWallSpeedSq = Scalar{0.25f};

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
    if (!std::isfinite(cfg.smagorinsky_cs) || cfg.smagorinsky_cs < Scalar{0}) {
        throw std::invalid_argument(
            "Smagorinsky constant smagorinsky_cs must be finite and >= 0.");
    }
    if (cfg.sponge_width >= cfg.nx) {
        throw std::invalid_argument("Sponge zone width sponge_width must be < nx.");
    }
    if (!std::isfinite(cfg.sponge_strength) || cfg.sponge_strength < Scalar{0}) {
        throw std::invalid_argument("Sponge strength sponge_strength must be finite and >= 0.");
    }
}

void validate_sampling_args(
    std::size_t total_steps,
    std::size_t sample_window,
    std::size_t sample_stride) {
    if (total_steps == 0) {
        throw std::invalid_argument("total_steps must be >= 1.");
    }
    if (sample_window == 0 || sample_window > total_steps) {
        throw std::invalid_argument("sample_window must be in [1, total_steps].");
    }
    if (sample_stride == 0 || sample_stride > sample_window) {
        throw std::invalid_argument("sample_stride must be in [1, sample_window].");
    }
}

} // namespace

CudaSolver3D::CudaSolver3D(const SolverConfig& config) : config_(config) {
    validate_config_3d(config_);

    tau0_ = Scalar{3} * config_.nu + Scalar{0.5f};
    omega_plus_ = Scalar{1} / tau0_;
    if (config_.collision == CollisionModel::TRT) {
        const Scalar tau_minus = config_.trt_magic / (Scalar{3} * config_.nu) + Scalar{0.5f};
        omega_minus_ = Scalar{1} / tau_minus;
    } else {
        omega_minus_ = omega_plus_;
    }
    smag_coeff_ = kSmagPrefactor * config_.smagorinsky_cs * config_.smagorinsky_cs;
    if (config_.sponge_width > 0 && config_.sponge_strength > Scalar{0}) {
        sponge_x0_ = config_.nx - config_.sponge_width;
        sponge_inv_w_ = Scalar{1} / static_cast<Scalar>(config_.sponge_width);
        sponge_strength_ = config_.sponge_strength;
    }

    buffers_.allocate(config_.nx, config_.ny, config_.nz);
    h_mask_.assign(buffers_.num_cells, std::uint8_t{0});
    reset();
}

void CudaSolver3D::reset() {
    clear_wall_velocities();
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
    clear_wall_velocities();
    for (std::size_t i = 0; i < size; ++i) {
        h_mask_[i] = (mask[i] != 0) ? std::uint8_t{1} : std::uint8_t{0};
    }

    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buffers_.d_mask_staging, mask, size * sizeof(std::uint8_t),
        cudaMemcpyHostToDevice, buffers_.stream));
    launch_apply_mask_3d(buffers_, config_.rho0);
    AERO_CUDA_CHECK(cudaGetLastError());
    AERO_CUDA_CHECK(cudaStreamSynchronize(buffers_.stream));
    host_fields_dirty_ = true;
}

void CudaSolver3D::clear_wall_velocities() {
    if (!has_wall_velocity_) {
        return;
    }
    launch_clear_wall_velocity_cells_3d(buffers_, active_wall_indices_.size());
    AERO_CUDA_CHECK(cudaGetLastError());
    active_wall_indices_.clear();
    active_wall_ux_.clear();
    active_wall_uy_.clear();
    active_wall_uz_.clear();
    has_wall_velocity_ = false;
}

void CudaSolver3D::upload_sparse_wall_velocities(
    const std::size_t* indices,
    const Scalar* ux,
    const Scalar* uy,
    const Scalar* uz,
    std::size_t count) {
    buffers_.ensure_wall_velocities_allocated();
    buffers_.ensure_sparse_wall_capacity(count);
    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buffers_.d_active_wall_idx, indices, count * sizeof(std::size_t),
        cudaMemcpyHostToDevice, buffers_.stream));
    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buffers_.d_sparse_wall_ux, ux, count * sizeof(Scalar),
        cudaMemcpyHostToDevice, buffers_.stream));
    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buffers_.d_sparse_wall_uy, uy, count * sizeof(Scalar),
        cudaMemcpyHostToDevice, buffers_.stream));
    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buffers_.d_sparse_wall_uz, uz, count * sizeof(Scalar),
        cudaMemcpyHostToDevice, buffers_.stream));
    launch_scatter_wall_velocity_cells_3d(buffers_, count);
    AERO_CUDA_CHECK(cudaGetLastError());
    AERO_CUDA_CHECK(cudaStreamSynchronize(buffers_.stream));

    active_wall_indices_.assign(indices, indices + count);
    active_wall_ux_.assign(ux, ux + count);
    active_wall_uy_.assign(uy, uy + count);
    active_wall_uz_.assign(uz, uz + count);
    has_wall_velocity_ = true;
}

void CudaSolver3D::set_wall_velocity_cells(
    const std::size_t* indices,
    const Scalar* ux,
    const Scalar* uy,
    const Scalar* uz,
    std::size_t count) {
    if (count == 0) {
        clear_wall_velocities();
        return;
    }
    if (indices == nullptr || ux == nullptr || uy == nullptr || uz == nullptr) {
        throw std::invalid_argument(
            "3D wall velocity indices, ux, uy, and uz pointers must not be null.");
    }

    bool any_nonzero = false;
    for (std::size_t k = 0; k < count; ++k) {
        const std::size_t idx = indices[k];
        if (idx >= buffers_.num_cells) {
            throw std::invalid_argument("Wall velocity cell index is out of bounds.");
        }
        if (h_mask_[idx] == 0) {
            throw std::invalid_argument(
                "Wall velocity cell index must refer to a solid obstacle cell (mask != 0).");
        }
        const Scalar vx = ux[k];
        const Scalar vy = uy[k];
        const Scalar vz = uz[k];
        if (!std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(vz)) {
            throw std::invalid_argument("Wall velocity components must be finite.");
        }
        if (vx * vx + vy * vy + vz * vz >= kMaxWallSpeedSq) {
            throw std::invalid_argument("Wall velocity magnitude must satisfy |u_w| < 0.5.");
        }
        if (vx != Scalar{0} || vy != Scalar{0} || vz != Scalar{0}) {
            any_nonzero = true;
        }
    }
    if (count > 1) {
        std::vector<std::size_t> sorted(indices, indices + count);
        std::sort(sorted.begin(), sorted.end());
        if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
            throw std::invalid_argument("Duplicate cell indices in set_wall_velocity_cells.");
        }
    }

    clear_wall_velocities();
    if (!any_nonzero) {
        return;
    }
    upload_sparse_wall_velocities(indices, ux, uy, uz, count);
}

void CudaSolver3D::save_snapshot() {
    if (diverged_) {
        throw std::runtime_error("Cannot save snapshot from a diverged solver state.");
    }
    buffers_.ensure_snapshot_allocated();
    buffers_.copy_state_to_snapshot();
    AERO_CUDA_CHECK(cudaGetLastError());

    snap_step_count_ = step_count_;
    snap_h_mask_ = h_mask_;
    snap_wall_indices_ = active_wall_indices_;
    snap_wall_ux_ = active_wall_ux_;
    snap_wall_uy_ = active_wall_uy_;
    snap_wall_uz_ = active_wall_uz_;
    has_snapshot_ = true;
}

void CudaSolver3D::restore_snapshot() {
    if (!has_snapshot_) {
        throw std::runtime_error("No snapshot has been saved yet.");
    }
    buffers_.copy_snapshot_to_state();
    AERO_CUDA_CHECK(cudaGetLastError());

    step_count_ = snap_step_count_;
    h_mask_ = snap_h_mask_;
    diverged_ = false;
    host_fields_dirty_ = true;

    clear_wall_velocities();
    if (!snap_wall_indices_.empty()) {
        upload_sparse_wall_velocities(
            snap_wall_indices_.data(), snap_wall_ux_.data(),
            snap_wall_uy_.data(), snap_wall_uz_.data(), snap_wall_indices_.size());
    }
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

void CudaSolver3D::launch_single_step(
    bool is_channel, bool use_les, bool use_sponge, bool is_trt) {
    if (use_les) {
        launch_collide_les_3d(
            buffers_, tau0_, Scalar{3} * config_.nu, smag_coeff_, config_.trt_magic, is_trt,
            sponge_x0_, sponge_inv_w_, sponge_strength_);
    } else if (use_sponge) {
        launch_collide_sponge_3d(
            buffers_, tau0_, Scalar{3} * config_.nu, omega_plus_, omega_minus_,
            config_.trt_magic, is_trt, sponge_x0_, sponge_inv_w_, sponge_strength_);
    } else {
        launch_collide_3d(buffers_, omega_plus_, omega_minus_);
    }
    launch_stream_and_macro_3d(buffers_, config_.boundary, config_.rho0, has_wall_velocity_);
    if (is_channel) {
        launch_channel_inlet_outlet_3d(buffers_, config_.u_inlet, config_.rho0);
    }
    buffers_.swap_populations();
}

void CudaSolver3D::step(std::size_t n_steps) {
    if (diverged_ || n_steps == 0) {
        return;
    }
    const bool is_channel = (config_.boundary == BoundaryCondition::ChannelFreeSlip ||
                             config_.boundary == BoundaryCondition::ChannelNoSlip);
    const bool use_les = (smag_coeff_ > Scalar{0});
    const bool use_sponge = (sponge_strength_ > Scalar{0});
    const bool is_trt = (config_.collision == CollisionModel::TRT);
    std::size_t since_check = 0;

    for (std::size_t s = 0; s < n_steps; ++s) {
        launch_single_step(is_channel, use_les, use_sponge, is_trt);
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
    launch_momentum_exchange_forces_3d(
        buffers_, config_.boundary, config_.rho0, has_wall_velocity_);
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

ForceStats CudaSolver3D::step_and_sample_forces(
    std::size_t total_steps,
    std::size_t sample_window,
    std::size_t sample_stride) {
    validate_sampling_args(total_steps, sample_window, sample_stride);
    if (diverged_) {
        return ForceStats{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, true};
    }

    const std::size_t n_samples = sample_window / sample_stride;
    const std::size_t settling = total_steps - n_samples * sample_stride;
    if (settling > 0) {
        step(settling);
        if (diverged_) {
            return ForceStats{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, true};
        }
    }

    const bool is_channel = (config_.boundary == BoundaryCondition::ChannelFreeSlip ||
                             config_.boundary == BoundaryCondition::ChannelNoSlip);
    const bool use_les = (smag_coeff_ > Scalar{0});
    const bool use_sponge = (sponge_strength_ > Scalar{0});
    const bool is_trt = (config_.collision == CollisionModel::TRT);

    AERO_CUDA_CHECK(
        cudaMemsetAsync(buffers_.d_force_stats, 0, 7 * sizeof(double), buffers_.stream));

    std::size_t since_check = 0;
    for (std::size_t k = 0; k < n_samples; ++k) {
        for (std::size_t s = 0; s < sample_stride; ++s) {
            launch_single_step(is_channel, use_les, use_sponge, is_trt);
            ++step_count_;
            ++since_check;
            if (since_check >= kDivergeCheckInterval) {
                sync_diverged_flag();
                since_check = 0;
                if (diverged_) {
                    host_fields_dirty_ = true;
                    return ForceStats{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, true};
                }
            }
        }
        AERO_CUDA_CHECK(
            cudaMemsetAsync(buffers_.d_force_accum, 0, 3 * sizeof(double), buffers_.stream));
        launch_momentum_exchange_forces_3d(
            buffers_, config_.boundary, config_.rho0, has_wall_velocity_);
        launch_accumulate_force_welford_3d(buffers_);
    }

    AERO_CUDA_CHECK(cudaGetLastError());
    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buffers_.h_diverged, buffers_.d_diverged, sizeof(int),
        cudaMemcpyDeviceToHost, buffers_.stream));
    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buffers_.h_force_stats, buffers_.d_force_stats, 7 * sizeof(double),
        cudaMemcpyDeviceToHost, buffers_.stream));
    AERO_CUDA_CHECK(cudaStreamSynchronize(buffers_.stream));
    host_fields_dirty_ = true;

    if (*buffers_.h_diverged != 0) {
        diverged_ = true;
        return ForceStats{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, true};
    }

    const double fx_mean = buffers_.h_force_stats[1];
    const double fy_mean = buffers_.h_force_stats[2];
    const double fz_mean = buffers_.h_force_stats[3];
    const double inv_n = 1.0 / static_cast<double>(n_samples);
    const double fx_rms = std::sqrt(std::max(0.0, buffers_.h_force_stats[4] * inv_n));
    const double fy_rms = std::sqrt(std::max(0.0, buffers_.h_force_stats[5] * inv_n));
    const double fz_rms = std::sqrt(std::max(0.0, buffers_.h_force_stats[6] * inv_n));
    if (!std::isfinite(fx_mean) || !std::isfinite(fy_mean) || !std::isfinite(fz_mean) ||
        !std::isfinite(fx_rms) || !std::isfinite(fy_rms) || !std::isfinite(fz_rms)) {
        diverged_ = true;
        return ForceStats{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, true};
    }
    return ForceStats{fx_mean, fy_mean, fz_mean, fx_rms, fy_rms, fz_rms, n_samples, false};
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
