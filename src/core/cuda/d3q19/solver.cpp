#include "core/cuda/d3q19/solver.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>

#include <cuda_runtime_api.h>

#include "core/cuda/cuda_utils.hpp"
#include "core/cuda/d3q19/kernels.cuh"
#include "core/validation.hpp"

namespace aero_rl::cuda::d3q19 {

namespace {

// Check device divergence flag every 64 steps (and at end of step()) for early exit with <1% overhead.
constexpr std::size_t kDivergeCheckInterval = 64;

} // namespace

CudaSolver3D::CudaSolver3D(const SolverConfig& config) : config_(config) {
    detail::validate_solver_config(config_, /*is_3d=*/true);
    const auto rp = detail::compute_relaxation_params(config_);

    collide_params_.tau0 = rp.tau0;
    collide_params_.three_nu = rp.three_nu;
    collide_params_.wp = rp.omega_plus;
    collide_params_.wm = rp.omega_minus;
    collide_params_.smag_coeff = rp.smag_coeff;
    collide_params_.trt_magic = config_.trt_magic;
    collide_params_.sponge_x0 = static_cast<int>(rp.sponge_x0);
    collide_params_.sponge_inv_w = rp.sponge_inv_w;
    collide_params_.sponge_strength = rp.sponge_strength;
    collide_params_.is_trt = rp.is_trt;

    grad_params_.tau0 = rp.tau0;
    grad_params_.three_nu = rp.three_nu;
    grad_params_.wp = rp.omega_plus;
    grad_params_.wm = rp.omega_minus;
    grad_params_.smag_coeff = rp.smag_coeff;
    grad_params_.vreman_cv = rp.vreman_cv;
    grad_params_.hrr_sigma = rp.hrr_sigma;
    grad_params_.trt_magic = config_.trt_magic;
    grad_params_.sponge_x0 = static_cast<int>(rp.sponge_x0);
    grad_params_.sponge_inv_w = rp.sponge_inv_w;
    grad_params_.sponge_strength = rp.sponge_strength;
    grad_params_.collision = config_.collision;
    grad_params_.is_trt = rp.is_trt;
    grad_params_.use_vreman = rp.use_vreman;
    use_custom_outlet_ = detail::uses_custom_east_outlet(config_);
    use_grad_step_ = rp.use_grad_step;

    if (rp.is_rr) {
        collision_mode_ = CollisionMode::RR;
    } else if (rp.use_les) {
        collision_mode_ = CollisionMode::Les;
    } else if (rp.use_sponge) {
        collision_mode_ = CollisionMode::Sponge;
    } else {
        collision_mode_ = CollisionMode::Laminar;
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
    curved_f_star_valid_ = false;
}

void CudaSolver3D::set_obstacle_mask(const std::uint8_t* mask, std::size_t size) {
    detail::validate_obstacle_mask(mask, size, buffers_.num_cells, /*is_3d=*/true);
    clear_wall_velocities();
    clear_curved_boundaries();
    std::copy(mask, mask + size, h_mask_.begin());
    detail::collect_active_body_ids(h_mask_.data(), size, present_body_ids_);

    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buffers_.d_mask_staging, mask, size * sizeof(std::uint8_t),
        cudaMemcpyHostToDevice, buffers_.stream));
    launch_apply_mask_3d(buffers_, config_.boundary, config_.rho0);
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
    const bool any_nonzero = detail::validate_wall_velocity_cells(
        h_mask_.data(), buffers_.num_cells, indices, ux, uy, uz, count, /*is_3d=*/true);
    clear_wall_velocities();
    if (!any_nonzero) {
        return;
    }
    upload_sparse_wall_velocities(indices, ux, uy, uz, count);
}

void CudaSolver3D::clear_curved_boundaries() {
    buffers_.curved_cell_count = 0;
    active_curved_cells_.clear();
    active_curved_q_.clear();
    curved_f_star_valid_ = false;
}

void CudaSolver3D::upload_curved_links(
    const std::vector<std::size_t>& cells, const std::vector<Scalar>& q_packed) {
    const std::size_t m = cells.size();
    if (m == 0) {
        clear_curved_boundaries();
        return;
    }
    buffers_.ensure_curved_capacity(m);
    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buffers_.d_curved_cells, cells.data(), m * sizeof(std::size_t),
        cudaMemcpyHostToDevice, buffers_.stream));
    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buffers_.d_curved_q, q_packed.data(), q_packed.size() * sizeof(Scalar),
        cudaMemcpyHostToDevice, buffers_.stream));
    AERO_CUDA_CHECK(cudaStreamSynchronize(buffers_.stream));
    buffers_.curved_cell_count = m;
    active_curved_cells_ = cells;
    active_curved_q_ = q_packed;
}

void CudaSolver3D::set_curved_boundary_links(
    const std::size_t* fluid_cells,
    const std::uint8_t* dirs,
    const Scalar* q_values,
    std::size_t count) {
    if (count == 0) {
        clear_curved_boundaries();
        return;
    }
    auto packed = detail::pack_and_validate_curved_links_3d(
        h_mask_.data(), buffers_.nx, buffers_.ny, buffers_.nz, config_.boundary,
        fluid_cells, dirs, q_values, count);
    upload_curved_links(packed.cells, packed.q);
    curved_f_star_valid_ = false;
}

void CudaSolver3D::save_snapshot() {
    if (diverged_) {
        throw std::runtime_error("Cannot save snapshot from a diverged solver state.");
    }
    buffers_.ensure_snapshot_allocated();
    buffers_.copy_state_to_snapshot();
    if (buffers_.curved_cell_count > 0 && curved_f_star_valid_) {
        buffers_.ensure_snap_curved_capacity(buffers_.curved_cell_count);
        const std::size_t bytes =
            buffers_.curved_cell_count * static_cast<std::size_t>(kQ - 1) * sizeof(Scalar);
        AERO_CUDA_CHECK(cudaMemcpyAsync(
            buffers_.d_snap_curved_f_star_out, buffers_.d_curved_f_star_out,
            bytes, cudaMemcpyDeviceToDevice, buffers_.stream));
    }
    AERO_CUDA_CHECK(cudaGetLastError());

    snap_step_count_ = step_count_;
    snap_h_mask_ = h_mask_;
    snap_wall_indices_ = active_wall_indices_;
    snap_wall_ux_ = active_wall_ux_;
    snap_wall_uy_ = active_wall_uy_;
    snap_wall_uz_ = active_wall_uz_;
    snap_curved_cells_ = active_curved_cells_;
    snap_curved_q_ = active_curved_q_;
    snap_curved_f_star_valid_ = curved_f_star_valid_;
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
    detail::collect_active_body_ids(h_mask_.data(), h_mask_.size(), present_body_ids_);
    diverged_ = false;
    host_fields_dirty_ = true;

    clear_wall_velocities();
    if (!snap_wall_indices_.empty()) {
        upload_sparse_wall_velocities(
            snap_wall_indices_.data(), snap_wall_ux_.data(),
            snap_wall_uy_.data(), snap_wall_uz_.data(), snap_wall_indices_.size());
    }
    if (snap_curved_cells_.empty()) {
        clear_curved_boundaries();
    } else {
        if (snap_curved_cells_ != active_curved_cells_ || snap_curved_q_ != active_curved_q_) {
            upload_curved_links(snap_curved_cells_, snap_curved_q_);
        }
        curved_f_star_valid_ = snap_curved_f_star_valid_;
        if (curved_f_star_valid_) {
            const std::size_t bytes =
                buffers_.curved_cell_count * static_cast<std::size_t>(kQ - 1) * sizeof(Scalar);
            AERO_CUDA_CHECK(cudaMemcpyAsync(
                buffers_.d_curved_f_star_out, buffers_.d_snap_curved_f_star_out,
                bytes, cudaMemcpyDeviceToDevice, buffers_.stream));
        }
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

void CudaSolver3D::step(std::size_t n_steps) {
    if (diverged_ || n_steps == 0) {
        return;
    }
    if (use_grad_step_) {
        std::size_t since_check = 0;
        for (std::size_t s = 0; s < n_steps; ++s) {
            launch_grad_collide_3d(
                buffers_, config_.boundary, has_wall_velocity_, config_.u_inlet, grad_params_);
            launch_epilogue_pull_macro_3d(
                buffers_, config_.boundary, has_wall_velocity_, config_.rho0, config_.u_inlet);
            if (buffers_.curved_cell_count > 0) {
                launch_curved_epilogue_pull_macro_3d(
                    buffers_, config_.boundary, has_wall_velocity_, config_.rho0, config_.u_inlet);
            }
            if (use_custom_outlet_) {
                launch_east_outlet_epilogue_3d(
                    buffers_, config_.boundary, has_wall_velocity_, config_.rho0, config_.u_inlet,
                    config_.outlet, config_.outlet_sigma);
            }
            buffers_.swap_populations();
            ++step_count_;
            ++since_check;
            if (since_check >= kDivergeCheckInterval && s + 1 < n_steps) {
                sync_diverged_flag();
                since_check = 0;
                if (diverged_) {
                    host_fields_dirty_ = true;
                    return;
                }
            }
        }
        sync_diverged_flag();
        host_fields_dirty_ = true;
        if (!diverged_ && buffers_.curved_cell_count > 0) {
            curved_f_star_valid_ = true;
        }
        return;
    }

    // Prologue: transition pre-collision d_f_curr -> post-collision f*(0).
    launch_prologue_collide_3d(buffers_, collision_mode_, collide_params_);

    // Single-pass fused hot loop for steps 1 .. n_steps - 1 (0 iterations when n_steps == 1).
    std::size_t since_check = 0;
    for (std::size_t s = 0; s + 1 < n_steps; ++s) {
        launch_fused_pull_collide_3d(
            buffers_, collision_mode_, config_.boundary, has_wall_velocity_,
            config_.rho0, config_.u_inlet, collide_params_);
        if (buffers_.curved_cell_count > 0) {
            launch_curved_fused_pull_collide_3d(
                buffers_, collision_mode_, config_.boundary, has_wall_velocity_,
                config_.rho0, config_.u_inlet, collide_params_);
        }
        if (use_custom_outlet_) {
            launch_east_outlet_fused_3d(
                buffers_, collision_mode_, config_.boundary, has_wall_velocity_,
                config_.rho0, config_.u_inlet, config_.outlet, config_.outlet_sigma,
                collide_params_);
        }
        buffers_.swap_populations();
        ++step_count_;
        ++since_check;

        if (since_check >= kDivergeCheckInterval) {
            sync_diverged_flag();
            since_check = 0;
            if (diverged_) {
                host_fields_dirty_ = true;
                return;
            }
        }
    }

    // Epilogue: stream last step, apply inline Hecht-Harting, write pre-collision f_next + macros.
    launch_epilogue_pull_macro_3d(
        buffers_, config_.boundary, has_wall_velocity_, config_.rho0, config_.u_inlet);
    if (buffers_.curved_cell_count > 0) {
        launch_curved_epilogue_pull_macro_3d(
            buffers_, config_.boundary, has_wall_velocity_, config_.rho0, config_.u_inlet);
    }
    if (use_custom_outlet_) {
        launch_east_outlet_epilogue_3d(
            buffers_, config_.boundary, has_wall_velocity_, config_.rho0, config_.u_inlet,
            config_.outlet, config_.outlet_sigma);
    }
    buffers_.swap_populations();
    ++step_count_;
    sync_diverged_flag();
    host_fields_dirty_ = true;
    if (!diverged_ && buffers_.curved_cell_count > 0) {
        curved_f_star_valid_ = true;
    }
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
        buffers_, config_.boundary, config_.rho0, has_wall_velocity_,
        /*from_post_collision=*/false);
    if (buffers_.curved_cell_count > 0 && curved_f_star_valid_) {
        launch_curved_force_delta_3d(
            buffers_, config_.boundary, config_.rho0, has_wall_velocity_,
            /*from_post_collision=*/false);
    }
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

WrenchResult CudaSolver3D::compute_wrench(double ref_x, double ref_y, double ref_z) {
    detail::validate_reference_point(ref_x, ref_y, ref_z);
    if (diverged_ || step_count_ == 0 || !detail::any_active_body_id(present_body_ids_)) {
        return WrenchResult{};
    }
    buffers_.ensure_wrench_allocated();
    AERO_CUDA_CHECK(
        cudaMemsetAsync(buffers_.d_wrench_accum, 0, 6 * sizeof(double), buffers_.stream));
    launch_momentum_exchange_wrench_3d(
        buffers_, config_.boundary, config_.rho0, has_wall_velocity_, ref_x, ref_y, ref_z);
    if (buffers_.curved_cell_count > 0 && curved_f_star_valid_) {
        launch_curved_wrench_delta_3d(
            buffers_, config_.boundary, config_.rho0, has_wall_velocity_, ref_x, ref_y, ref_z);
    }
    AERO_CUDA_CHECK(cudaGetLastError());
    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buffers_.h_wrench_accum, buffers_.d_wrench_accum, 6 * sizeof(double),
        cudaMemcpyDeviceToHost, buffers_.stream));
    AERO_CUDA_CHECK(cudaStreamSynchronize(buffers_.stream));

    const double* w = buffers_.h_wrench_accum;
    if (!std::isfinite(w[0]) || !std::isfinite(w[1]) || !std::isfinite(w[2]) ||
        !std::isfinite(w[3]) || !std::isfinite(w[4]) || !std::isfinite(w[5])) {
        diverged_ = true;
        return WrenchResult{};
    }
    return WrenchResult{w[0], w[1], w[2], w[3], w[4], w[5]};
}

std::vector<BodyWrenchResult> CudaSolver3D::compute_body_wrenches(
    double ref_x, double ref_y, double ref_z) {
    detail::validate_reference_point(ref_x, ref_y, ref_z);
    if (diverged_ || !detail::any_active_body_id(present_body_ids_)) {
        return {};
    }
    if (step_count_ == 0) {
        std::vector<BodyWrenchResult> zeros;
        for (std::size_t id = 1; id < present_body_ids_.size(); ++id) {
            if (present_body_ids_[id]) {
                zeros.push_back(BodyWrenchResult{static_cast<std::uint8_t>(id), WrenchResult{}});
            }
        }
        return zeros;
    }

    buffers_.ensure_body_wrenches_allocated();
    constexpr std::size_t kBodyBytes = 256 * 6 * sizeof(double);
    AERO_CUDA_CHECK(cudaMemsetAsync(buffers_.d_body_wrenches, 0, kBodyBytes, buffers_.stream));
    launch_momentum_exchange_body_wrenches_3d(
        buffers_, config_.boundary, config_.rho0, has_wall_velocity_, ref_x, ref_y, ref_z);
    if (buffers_.curved_cell_count > 0 && curved_f_star_valid_) {
        launch_curved_body_wrenches_delta_3d(
            buffers_, config_.boundary, config_.rho0, has_wall_velocity_, ref_x, ref_y, ref_z);
    }
    AERO_CUDA_CHECK(cudaGetLastError());
    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buffers_.h_body_wrenches, buffers_.d_body_wrenches, kBodyBytes,
        cudaMemcpyDeviceToHost, buffers_.stream));
    AERO_CUDA_CHECK(cudaStreamSynchronize(buffers_.stream));

    std::vector<BodyWrenchResult> out;
    for (std::size_t id = 1; id < present_body_ids_.size(); ++id) {
        if (!present_body_ids_[id]) {
            continue;
        }
        const double* w = buffers_.h_body_wrenches + id * 6;
        if (!std::isfinite(w[0]) || !std::isfinite(w[1]) || !std::isfinite(w[2]) ||
            !std::isfinite(w[3]) || !std::isfinite(w[4]) || !std::isfinite(w[5])) {
            diverged_ = true;
            return {};
        }
        out.push_back(BodyWrenchResult{
            static_cast<std::uint8_t>(id),
            WrenchResult{w[0], w[1], w[2], w[3], w[4], w[5]},
        });
    }
    return out;
}

ForceStats CudaSolver3D::step_and_sample_forces(
    std::size_t total_steps,
    std::size_t sample_window,
    std::size_t sample_stride) {
    detail::validate_sampling_args(total_steps, sample_window, sample_stride);
    if (diverged_) {
        return ForceStats{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, true};
    }

    const std::size_t n_samples = sample_window / sample_stride;
    const std::size_t settling = total_steps - n_samples * sample_stride;
    std::size_t next_sample = settling + sample_stride;

    AERO_CUDA_CHECK(
        cudaMemsetAsync(buffers_.d_force_stats, 0, 7 * sizeof(double), buffers_.stream));

    if (use_grad_step_) {
        std::size_t since_check = 0;
        for (std::size_t s = 1; s <= total_steps; ++s) {
            launch_grad_collide_3d(
                buffers_, config_.boundary, has_wall_velocity_, config_.u_inlet, grad_params_);
            launch_epilogue_pull_macro_3d(
                buffers_, config_.boundary, has_wall_velocity_, config_.rho0, config_.u_inlet);
            if (buffers_.curved_cell_count > 0) {
                launch_curved_epilogue_pull_macro_3d(
                    buffers_, config_.boundary, has_wall_velocity_, config_.rho0, config_.u_inlet);
            }
            if (use_custom_outlet_) {
                launch_east_outlet_epilogue_3d(
                    buffers_, config_.boundary, has_wall_velocity_, config_.rho0, config_.u_inlet,
                    config_.outlet, config_.outlet_sigma);
            }
            buffers_.swap_populations();
            ++step_count_;
            if (s == next_sample) {
                AERO_CUDA_CHECK(cudaMemsetAsync(
                    buffers_.d_force_accum, 0, 3 * sizeof(double), buffers_.stream));
                launch_momentum_exchange_forces_3d(
                    buffers_, config_.boundary, config_.rho0, has_wall_velocity_,
                    /*from_post_collision=*/false);
                if (buffers_.curved_cell_count > 0) {
                    launch_curved_force_delta_3d(
                        buffers_, config_.boundary, config_.rho0, has_wall_velocity_,
                        /*from_post_collision=*/false);
                }
                launch_accumulate_force_welford_3d(buffers_);
                next_sample += sample_stride;
            }
            ++since_check;
            if (since_check >= kDivergeCheckInterval && s < total_steps) {
                sync_diverged_flag();
                since_check = 0;
                if (diverged_) {
                    host_fields_dirty_ = true;
                    return ForceStats{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, true};
                }
            }
        }
    } else {
        // Single unbroken fused loop across settling + sampling window; intermediate samples evaluate
        // momentum exchange directly on post-collision f*(s-1) without breaking kernel fusion.
        launch_prologue_collide_3d(buffers_, collision_mode_, collide_params_);

        std::size_t since_check = 0;
        for (std::size_t s = 1; s < total_steps; ++s) {
            if (s == next_sample) {
                AERO_CUDA_CHECK(cudaMemsetAsync(
                    buffers_.d_force_accum, 0, 3 * sizeof(double), buffers_.stream));
                launch_momentum_exchange_forces_3d(
                    buffers_, config_.boundary, config_.rho0, has_wall_velocity_,
                    /*from_post_collision=*/true);
                if (buffers_.curved_cell_count > 0) {
                    launch_curved_force_delta_3d(
                        buffers_, config_.boundary, config_.rho0, has_wall_velocity_,
                        /*from_post_collision=*/true);
                }
                launch_accumulate_force_welford_3d(buffers_);
                next_sample += sample_stride;
            }
            launch_fused_pull_collide_3d(
                buffers_, collision_mode_, config_.boundary, has_wall_velocity_,
                config_.rho0, config_.u_inlet, collide_params_);
            if (buffers_.curved_cell_count > 0) {
                launch_curved_fused_pull_collide_3d(
                    buffers_, collision_mode_, config_.boundary, has_wall_velocity_,
                    config_.rho0, config_.u_inlet, collide_params_);
            }
            if (use_custom_outlet_) {
                launch_east_outlet_fused_3d(
                    buffers_, collision_mode_, config_.boundary, has_wall_velocity_,
                    config_.rho0, config_.u_inlet, config_.outlet, config_.outlet_sigma,
                    collide_params_);
            }
            buffers_.swap_populations();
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

        // Epilogue restores pre-collision state for step total_steps, then records the final sample.
        launch_epilogue_pull_macro_3d(
            buffers_, config_.boundary, has_wall_velocity_, config_.rho0, config_.u_inlet);
        if (buffers_.curved_cell_count > 0) {
            launch_curved_epilogue_pull_macro_3d(
                buffers_, config_.boundary, has_wall_velocity_, config_.rho0, config_.u_inlet);
        }
        if (use_custom_outlet_) {
            launch_east_outlet_epilogue_3d(
                buffers_, config_.boundary, has_wall_velocity_, config_.rho0, config_.u_inlet,
                config_.outlet, config_.outlet_sigma);
        }
        buffers_.swap_populations();
        ++step_count_;

        AERO_CUDA_CHECK(
            cudaMemsetAsync(buffers_.d_force_accum, 0, 3 * sizeof(double), buffers_.stream));
        launch_momentum_exchange_forces_3d(
            buffers_, config_.boundary, config_.rho0, has_wall_velocity_,
            /*from_post_collision=*/false);
        if (buffers_.curved_cell_count > 0) {
            launch_curved_force_delta_3d(
                buffers_, config_.boundary, config_.rho0, has_wall_velocity_,
                /*from_post_collision=*/false);
        }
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
    if (buffers_.curved_cell_count > 0) {
        curved_f_star_valid_ = true;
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
