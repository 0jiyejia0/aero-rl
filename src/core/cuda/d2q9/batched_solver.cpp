#include "core/cuda/d2q9/batched_solver.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include <cuda_runtime_api.h>

#include "core/cuda/cuda_utils.hpp"
#include "core/validation.hpp"

namespace aero_rl::cuda {

namespace {

constexpr std::size_t kDivergeCheckInterval = 64;

} // namespace

BatchedCudaSolver::BatchedCudaSolver(const SolverConfig& config, std::size_t batch_size)
    : config_(config), batch_size_(batch_size) {
    detail::validate_batch_size(batch_size_);
    detail::validate_solver_config(config_, /*is_3d=*/false);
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

    buffers_.allocate(config_.nx, config_.ny, batch_size_);
    h_mask_.assign(buffers_.total_cells, std::uint8_t{0});
    step_counts_.assign(batch_size_, std::size_t{0});
    env_has_wall_.assign(batch_size_, std::uint8_t{0});
    curved_f_star_valid_.assign(batch_size_, std::uint8_t{0});
    slot_nu_.assign(batch_size_, config_.nu);
    slot_u_inlet_.assign(batch_size_, config_.u_inlet);
    diverged_.assign(batch_size_, std::uint8_t{0});

    reset_all();
}

void BatchedCudaSolver::sync_diverged_flags() {
    AERO_CUDA_CHECK(cudaGetLastError());
    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buffers_.h_diverged, buffers_.d_diverged, batch_size_ * sizeof(int),
        cudaMemcpyDeviceToHost, buffers_.stream));
    AERO_CUDA_CHECK(cudaStreamSynchronize(buffers_.stream));
    for (std::size_t b = 0; b < batch_size_; ++b) {
        if (buffers_.h_diverged[b] != 0) {
            diverged_[b] = 1;
        }
    }
    refresh_any_diverged();
}

std::size_t BatchedCudaSolver::choose_l2_batch_chunk(std::size_t n_steps) const noexcept {
    // Tile along B when multi-step temporal reuse keeps each chunk resident in GPU L2 cache.
    if (n_steps < 4 || batch_size_ <= 1 || buffers_.l2_cache_bytes <= 0) {
        return batch_size_;
    }
    const std::size_t base_bytes = any_wall_velocity_ ? 82 : 74;
    const std::size_t bytes_per_cell = use_grad_step_ ? (base_bytes + 12) : base_bytes;
    const std::size_t env_bytes = buffers_.num_cells * bytes_per_cell;
    const std::size_t l2_budget =
        (static_cast<std::size_t>(buffers_.l2_cache_bytes) * 3) / 4;
    const std::size_t max_chunk =
        std::max<std::size_t>(1, l2_budget / std::max<std::size_t>(1, env_bytes));
    if (batch_size_ <= max_chunk) {
        return batch_size_;
    }
    const std::size_t num_chunks = (batch_size_ + max_chunk - 1) / max_chunk;
    return (batch_size_ + num_chunks - 1) / num_chunks;
}

void BatchedCudaSolver::step_impl(const std::uint8_t* active_mask, std::size_t n_steps) {
    if (n_steps == 0) {
        return;
    }
    auto range_has_healthy_active = [&](std::size_t b0, std::size_t b1) {
        for (std::size_t b = b0; b < b1; ++b) {
            if (diverged_[b] == 0 && (active_mask == nullptr || active_mask[b] != 0)) {
                return true;
            }
        }
        return false;
    };
    if (!range_has_healthy_active(0, batch_size_)) {
        return;
    }

    const bool use_mask = (active_mask != nullptr);
    if (use_mask) {
        buffers_.upload_env_mask(active_mask);
    }

    const bool odd_steps = (n_steps & 1U) != 0U;
    const bool copy_inactive = use_mask && odd_steps;
    const std::size_t chunk_size = choose_l2_batch_chunk(n_steps);

    for (std::size_t b0 = 0; b0 < batch_size_; b0 += chunk_size) {
        const std::size_t bc = std::min(chunk_size, batch_size_ - b0);
        const std::size_t b1 = b0 + bc;
        if (!range_has_healthy_active(b0, b1)) {
            if (copy_inactive) {
                launch_batched_epilogue_pull_macro(
                    buffers_, buffers_.d_f_curr, buffers_.d_f_next, config_.boundary,
                    any_wall_velocity_, config_.rho0, config_.u_inlet,
                    /*use_active_mask=*/true, /*copy_inactive=*/true, b0, bc);
            }
            continue;
        }

        Scalar* cur = buffers_.d_f_curr;
        Scalar* nxt = buffers_.d_f_next;
        if (use_grad_step_) {
            std::size_t since_check = 0;
            for (std::size_t s = 0; s < n_steps; ++s) {
                launch_batched_grad_collide(
                    buffers_, cur, config_.boundary, any_wall_velocity_, config_.u_inlet,
                    grad_params_, use_mask, b0, bc);
                // Copying inactive slots on s == 0 mirrors untouched slots into both buffers.
                launch_batched_epilogue_pull_macro(
                    buffers_, cur, nxt, config_.boundary, any_wall_velocity_,
                    config_.rho0, config_.u_inlet, use_mask, use_mask && (s == 0), b0, bc);
                if (buffers_.curved_cell_count > 0) {
                    launch_batched_curved_epilogue_pull_macro(
                        buffers_, cur, nxt, config_.boundary, any_wall_velocity_,
                        config_.rho0, config_.u_inlet, use_mask, b0, bc);
                }
                if (use_custom_outlet_) {
                    launch_batched_east_outlet_epilogue(
                        buffers_, cur, nxt, config_.boundary, any_wall_velocity_,
                        config_.rho0, config_.u_inlet, config_.outlet, config_.outlet_sigma,
                        use_mask, b0, bc);
                }
                std::swap(cur, nxt);
                for (std::size_t b = b0; b < b1; ++b) {
                    if (diverged_[b] == 0 && (!use_mask || active_mask[b] != 0)) {
                        ++step_counts_[b];
                    }
                }
                ++since_check;
                if (since_check >= kDivergeCheckInterval && s + 1 < n_steps) {
                    sync_diverged_flags();
                    since_check = 0;
                    if (!range_has_healthy_active(b0, b1)) {
                        break;
                    }
                }
            }
            continue;
        }

        launch_batched_prologue_collide(
            buffers_, cur, collision_mode_, collide_params_, use_mask, b0, bc);

        bool chunk_aborted = false;
        std::size_t since_check = 0;
        for (std::size_t s = 0; s + 1 < n_steps; ++s) {
            launch_batched_fused_pull_collide(
                buffers_, cur, nxt, collision_mode_, config_.boundary, any_wall_velocity_,
                config_.rho0, config_.u_inlet, collide_params_, use_mask, b0, bc);
            if (buffers_.curved_cell_count > 0) {
                launch_batched_curved_fused_pull_collide(
                    buffers_, cur, nxt, collision_mode_, config_.boundary, any_wall_velocity_,
                    config_.rho0, config_.u_inlet, collide_params_, use_mask, b0, bc);
            }
            if (use_custom_outlet_) {
                launch_batched_east_outlet_fused(
                    buffers_, cur, nxt, collision_mode_, config_.boundary, any_wall_velocity_,
                    config_.rho0, config_.u_inlet, config_.outlet, config_.outlet_sigma,
                    collide_params_, use_mask, b0, bc);
            }
            std::swap(cur, nxt);
            for (std::size_t b = b0; b < b1; ++b) {
                if (diverged_[b] == 0 && (!use_mask || active_mask[b] != 0)) {
                    ++step_counts_[b];
                }
            }
            ++since_check;
            if (since_check >= kDivergeCheckInterval) {
                sync_diverged_flags();
                since_check = 0;
                if (!range_has_healthy_active(b0, b1)) {
                    if (copy_inactive) {
                        launch_batched_epilogue_pull_macro(
                            buffers_, buffers_.d_f_curr, buffers_.d_f_next, config_.boundary,
                            any_wall_velocity_, config_.rho0, config_.u_inlet,
                            /*use_active_mask=*/true, /*copy_inactive=*/true, b0, bc);
                    }
                    chunk_aborted = true;
                    break;
                }
            }
        }
        if (chunk_aborted) {
            continue;
        }

        launch_batched_epilogue_pull_macro(
            buffers_, cur, nxt, config_.boundary, any_wall_velocity_,
            config_.rho0, config_.u_inlet, use_mask, copy_inactive, b0, bc);
        if (buffers_.curved_cell_count > 0) {
            launch_batched_curved_epilogue_pull_macro(
                buffers_, cur, nxt, config_.boundary, any_wall_velocity_,
                config_.rho0, config_.u_inlet, use_mask, b0, bc);
        }
        if (use_custom_outlet_) {
            launch_batched_east_outlet_epilogue(
                buffers_, cur, nxt, config_.boundary, any_wall_velocity_,
                config_.rho0, config_.u_inlet, config_.outlet, config_.outlet_sigma,
                use_mask, b0, bc);
        }
        for (std::size_t b = b0; b < b1; ++b) {
            if (diverged_[b] == 0 && (!use_mask || active_mask[b] != 0)) {
                ++step_counts_[b];
            }
        }
    }

    if (odd_steps) {
        buffers_.swap_populations();
    }
    sync_diverged_flags();
    if (buffers_.curved_cell_count > 0) {
        for (std::size_t b = 0; b < batch_size_; ++b) {
            if (diverged_[b] == 0 && (!use_mask || active_mask[b] != 0)) {
                curved_f_star_valid_[b] = 1;
            }
        }
    }
    host_fields_dirty_ = true;
}

void BatchedCudaSolver::step(std::size_t n_steps) {
    step_impl(nullptr, n_steps);
}

void BatchedCudaSolver::step_masked(
    const std::uint8_t* active_mask, std::size_t batch_size, std::size_t n_steps) {
    detail::validate_env_mask(active_mask, batch_size, batch_size_);
    step_impl(active_mask, n_steps);
}

bool BatchedCudaSolver::sync_host_fields_if_needed() const noexcept {
    if (!host_fields_dirty_) {
        return true;
    }
    const std::size_t bytes = buffers_.total_cells * sizeof(Scalar);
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
        err = cudaStreamSynchronize(buffers_.stream);
    }
    if (err != cudaSuccess) {
        std::fprintf(stderr, "aero_rl batched CUDA lazy field sync failed: %s\n",
                     cudaGetErrorString(err));
        std::fill(diverged_.begin(), diverged_.end(), std::uint8_t{1});
        any_diverged_ = true;
        return false;
    }
    host_fields_dirty_ = false;
    return true;
}

BatchedFieldView BatchedCudaSolver::density() const noexcept {
    if (!sync_host_fields_if_needed()) {
        return BatchedFieldView{nullptr, batch_size_, buffers_.nx, buffers_.ny, 1, DeviceType::CPU};
    }
    return BatchedFieldView{
        buffers_.h_rho, batch_size_, buffers_.nx, buffers_.ny, 1, DeviceType::CPU};
}

BatchedFieldView BatchedCudaSolver::velocity_x() const noexcept {
    if (!sync_host_fields_if_needed()) {
        return BatchedFieldView{nullptr, batch_size_, buffers_.nx, buffers_.ny, 1, DeviceType::CPU};
    }
    return BatchedFieldView{
        buffers_.h_ux, batch_size_, buffers_.nx, buffers_.ny, 1, DeviceType::CPU};
}

BatchedFieldView BatchedCudaSolver::velocity_y() const noexcept {
    if (!sync_host_fields_if_needed()) {
        return BatchedFieldView{nullptr, batch_size_, buffers_.nx, buffers_.ny, 1, DeviceType::CPU};
    }
    return BatchedFieldView{
        buffers_.h_uy, batch_size_, buffers_.nx, buffers_.ny, 1, DeviceType::CPU};
}

BatchedFieldView BatchedCudaSolver::density_device() const noexcept {
    return BatchedFieldView{
        buffers_.d_rho, batch_size_, buffers_.nx, buffers_.ny, 1, DeviceType::CUDA};
}

BatchedFieldView BatchedCudaSolver::velocity_x_device() const noexcept {
    return BatchedFieldView{
        buffers_.d_ux, batch_size_, buffers_.nx, buffers_.ny, 1, DeviceType::CUDA};
}

BatchedFieldView BatchedCudaSolver::velocity_y_device() const noexcept {
    return BatchedFieldView{
        buffers_.d_uy, batch_size_, buffers_.nx, buffers_.ny, 1, DeviceType::CUDA};
}

void BatchedCudaSolver::sync_for_external_stream(std::uintptr_t consumer_stream) const {
    if (consumer_stream == 0) {
        AERO_CUDA_CHECK(cudaStreamSynchronize(buffers_.stream));
        return;
    }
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

std::vector<ForceResult> BatchedCudaSolver::compute_forces() {
    std::vector<ForceResult> results(batch_size_, ForceResult{0.0, 0.0, 0.0});
    bool any_ready = false;
    for (std::size_t b = 0; b < batch_size_; ++b) {
        if (diverged_[b] == 0 && step_counts_[b] > 0) {
            any_ready = true;
            break;
        }
    }
    if (!any_ready) {
        return results;
    }

    AERO_CUDA_CHECK(cudaMemsetAsync(
        buffers_.d_force_accum, 0, 2 * batch_size_ * sizeof(double), buffers_.stream));
    launch_batched_momentum_exchange_forces(
        buffers_, buffers_.d_f_curr, config_.boundary, config_.rho0, any_wall_velocity_,
        /*from_post_collision=*/false, 0, batch_size_);
    if (buffers_.curved_cell_count > 0) {
        launch_batched_curved_force_delta(
            buffers_, buffers_.d_f_curr, config_.boundary, config_.rho0, any_wall_velocity_,
            /*from_post_collision=*/false, 0, batch_size_);
    }
    AERO_CUDA_CHECK(cudaGetLastError());
    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buffers_.h_force_accum, buffers_.d_force_accum, 2 * batch_size_ * sizeof(double),
        cudaMemcpyDeviceToHost, buffers_.stream));
    AERO_CUDA_CHECK(cudaStreamSynchronize(buffers_.stream));

    for (std::size_t b = 0; b < batch_size_; ++b) {
        if (diverged_[b] != 0 || step_counts_[b] == 0) {
            continue;
        }
        const double fx = buffers_.h_force_accum[2 * b + 0];
        const double fy = buffers_.h_force_accum[2 * b + 1];
        if (!std::isfinite(fx) || !std::isfinite(fy)) {
            mark_slot_diverged_on_device(b);
            continue;
        }
        results[b] = ForceResult{fx, fy, 0.0};
    }
    return results;
}

std::vector<ForceStats> BatchedCudaSolver::step_and_sample_forces(
    std::size_t total_steps,
    std::size_t sample_window,
    std::size_t sample_stride) {
    detail::validate_sampling_args(total_steps, sample_window, sample_stride);
    std::vector<ForceStats> results(
        batch_size_, ForceStats{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, true});

    auto range_has_healthy = [&](std::size_t b0, std::size_t b1) {
        for (std::size_t b = b0; b < b1; ++b) {
            if (diverged_[b] == 0) {
                return true;
            }
        }
        return false;
    };
    if (!range_has_healthy(0, batch_size_)) {
        return results;
    }

    const std::size_t n_samples = sample_window / sample_stride;
    const std::size_t settling = total_steps - n_samples * sample_stride;
    const bool odd_steps = (total_steps & 1U) != 0U;
    const std::size_t chunk_size = choose_l2_batch_chunk(total_steps);

    AERO_CUDA_CHECK(cudaMemsetAsync(
        buffers_.d_force_stats, 0, 5 * batch_size_ * sizeof(double), buffers_.stream));

    for (std::size_t b0 = 0; b0 < batch_size_; b0 += chunk_size) {
        const std::size_t bc = std::min(chunk_size, batch_size_ - b0);
        const std::size_t b1 = b0 + bc;
        if (!range_has_healthy(b0, b1)) {
            continue;
        }

        Scalar* cur = buffers_.d_f_curr;
        Scalar* nxt = buffers_.d_f_next;
        std::size_t next_sample = settling + sample_stride;

        if (use_grad_step_) {
            std::size_t since_check = 0;
            for (std::size_t s = 1; s <= total_steps; ++s) {
                launch_batched_grad_collide(
                    buffers_, cur, config_.boundary, any_wall_velocity_, config_.u_inlet,
                    grad_params_, /*use_active_mask=*/false, b0, bc);
                launch_batched_epilogue_pull_macro(
                    buffers_, cur, nxt, config_.boundary, any_wall_velocity_,
                    config_.rho0, config_.u_inlet, /*use_active_mask=*/false,
                    /*copy_inactive=*/false, b0, bc);
                if (buffers_.curved_cell_count > 0) {
                    launch_batched_curved_epilogue_pull_macro(
                        buffers_, cur, nxt, config_.boundary, any_wall_velocity_,
                        config_.rho0, config_.u_inlet, /*use_active_mask=*/false, b0, bc);
                }
                if (use_custom_outlet_) {
                    launch_batched_east_outlet_epilogue(
                        buffers_, cur, nxt, config_.boundary, any_wall_velocity_,
                        config_.rho0, config_.u_inlet, config_.outlet, config_.outlet_sigma,
                        /*use_active_mask=*/false, b0, bc);
                }
                std::swap(cur, nxt);
                for (std::size_t b = b0; b < b1; ++b) {
                    if (diverged_[b] == 0) {
                        ++step_counts_[b];
                    }
                }
                if (s == next_sample) {
                    AERO_CUDA_CHECK(cudaMemsetAsync(
                        buffers_.d_force_accum + 2 * b0, 0, 2 * bc * sizeof(double), buffers_.stream));
                    launch_batched_momentum_exchange_forces(
                        buffers_, cur, config_.boundary, config_.rho0, any_wall_velocity_,
                        /*from_post_collision=*/false, b0, bc);
                    if (buffers_.curved_cell_count > 0) {
                        launch_batched_curved_force_delta(
                            buffers_, cur, config_.boundary, config_.rho0, any_wall_velocity_,
                            /*from_post_collision=*/false, b0, bc);
                    }
                    launch_batched_accumulate_force_welford(buffers_, b0, bc);
                    next_sample += sample_stride;
                }
                ++since_check;
                if (since_check >= kDivergeCheckInterval && s < total_steps) {
                    sync_diverged_flags();
                    since_check = 0;
                    if (!range_has_healthy(b0, b1)) {
                        break;
                    }
                }
            }
            continue;
        }

        launch_batched_prologue_collide(
            buffers_, cur, collision_mode_, collide_params_, /*use_active_mask=*/false, b0, bc);

        bool chunk_aborted = false;
        std::size_t since_check = 0;
        for (std::size_t s = 1; s < total_steps; ++s) {
            if (s == next_sample) {
                AERO_CUDA_CHECK(cudaMemsetAsync(
                    buffers_.d_force_accum + 2 * b0, 0, 2 * bc * sizeof(double), buffers_.stream));
                launch_batched_momentum_exchange_forces(
                    buffers_, cur, config_.boundary, config_.rho0, any_wall_velocity_,
                    /*from_post_collision=*/true, b0, bc);
                if (buffers_.curved_cell_count > 0) {
                    launch_batched_curved_force_delta(
                        buffers_, cur, config_.boundary, config_.rho0, any_wall_velocity_,
                        /*from_post_collision=*/true, b0, bc);
                }
                launch_batched_accumulate_force_welford(buffers_, b0, bc);
                next_sample += sample_stride;
            }
            launch_batched_fused_pull_collide(
                buffers_, cur, nxt, collision_mode_, config_.boundary, any_wall_velocity_,
                config_.rho0, config_.u_inlet, collide_params_, /*use_active_mask=*/false, b0, bc);
            if (buffers_.curved_cell_count > 0) {
                launch_batched_curved_fused_pull_collide(
                    buffers_, cur, nxt, collision_mode_, config_.boundary, any_wall_velocity_,
                    config_.rho0, config_.u_inlet, collide_params_,
                    /*use_active_mask=*/false, b0, bc);
            }
            if (use_custom_outlet_) {
                launch_batched_east_outlet_fused(
                    buffers_, cur, nxt, collision_mode_, config_.boundary, any_wall_velocity_,
                    config_.rho0, config_.u_inlet, config_.outlet, config_.outlet_sigma,
                    collide_params_, /*use_active_mask=*/false, b0, bc);
            }
            std::swap(cur, nxt);
            for (std::size_t b = b0; b < b1; ++b) {
                if (diverged_[b] == 0) {
                    ++step_counts_[b];
                }
            }
            ++since_check;
            if (since_check >= kDivergeCheckInterval) {
                sync_diverged_flags();
                since_check = 0;
                if (!range_has_healthy(b0, b1)) {
                    chunk_aborted = true;
                    break;
                }
            }
        }
        if (chunk_aborted) {
            continue;
        }

        launch_batched_epilogue_pull_macro(
            buffers_, cur, nxt, config_.boundary, any_wall_velocity_,
            config_.rho0, config_.u_inlet, /*use_active_mask=*/false, /*copy_inactive=*/false,
            b0, bc);
        if (buffers_.curved_cell_count > 0) {
            launch_batched_curved_epilogue_pull_macro(
                buffers_, cur, nxt, config_.boundary, any_wall_velocity_,
                config_.rho0, config_.u_inlet, /*use_active_mask=*/false, b0, bc);
        }
        if (use_custom_outlet_) {
            launch_batched_east_outlet_epilogue(
                buffers_, cur, nxt, config_.boundary, any_wall_velocity_,
                config_.rho0, config_.u_inlet, config_.outlet, config_.outlet_sigma,
                /*use_active_mask=*/false, b0, bc);
        }
        std::swap(cur, nxt);
        for (std::size_t b = b0; b < b1; ++b) {
            if (diverged_[b] == 0) {
                ++step_counts_[b];
            }
        }

        AERO_CUDA_CHECK(cudaMemsetAsync(
            buffers_.d_force_accum + 2 * b0, 0, 2 * bc * sizeof(double), buffers_.stream));
        launch_batched_momentum_exchange_forces(
            buffers_, cur, config_.boundary, config_.rho0, any_wall_velocity_,
            /*from_post_collision=*/false, b0, bc);
        if (buffers_.curved_cell_count > 0) {
            launch_batched_curved_force_delta(
                buffers_, cur, config_.boundary, config_.rho0, any_wall_velocity_,
                /*from_post_collision=*/false, b0, bc);
        }
        launch_batched_accumulate_force_welford(buffers_, b0, bc);
    }

    if (odd_steps) {
        buffers_.swap_populations();
    }

    AERO_CUDA_CHECK(cudaGetLastError());
    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buffers_.h_diverged, buffers_.d_diverged, batch_size_ * sizeof(int),
        cudaMemcpyDeviceToHost, buffers_.stream));
    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buffers_.h_force_stats, buffers_.d_force_stats, 5 * batch_size_ * sizeof(double),
        cudaMemcpyDeviceToHost, buffers_.stream));
    AERO_CUDA_CHECK(cudaStreamSynchronize(buffers_.stream));
    host_fields_dirty_ = true;

    const double inv_n = 1.0 / static_cast<double>(n_samples);
    const bool has_curved = (buffers_.curved_cell_count > 0);
    for (std::size_t b = 0; b < batch_size_; ++b) {
        if (buffers_.h_diverged[b] != 0) {
            diverged_[b] = 1;
            continue;
        }
        const double* st = buffers_.h_force_stats + 5 * b;
        const double fx_mean = st[1];
        const double fy_mean = st[2];
        const double fx_rms = std::sqrt(std::max(0.0, st[3] * inv_n));
        const double fy_rms = std::sqrt(std::max(0.0, st[4] * inv_n));
        if (!std::isfinite(fx_mean) || !std::isfinite(fy_mean) ||
            !std::isfinite(fx_rms) || !std::isfinite(fy_rms)) {
            mark_slot_diverged_on_device(b);
            continue;
        }
        if (has_curved) {
            curved_f_star_valid_[b] = 1;
        }
        results[b] = ForceStats{fx_mean, fy_mean, 0.0, fx_rms, fy_rms, 0.0, n_samples, false};
    }
    refresh_any_diverged();
    return results;
}

std::vector<double> BatchedCudaSolver::total_masses() const {
    AERO_CUDA_CHECK(cudaMemsetAsync(
        buffers_.d_mass_accum, 0, batch_size_ * sizeof(double), buffers_.stream));
    launch_batched_total_mass(buffers_);
    AERO_CUDA_CHECK(cudaGetLastError());
    AERO_CUDA_CHECK(cudaMemcpyAsync(
        buffers_.h_mass_accum, buffers_.d_mass_accum, batch_size_ * sizeof(double),
        cudaMemcpyDeviceToHost, buffers_.stream));
    AERO_CUDA_CHECK(cudaStreamSynchronize(buffers_.stream));
    return std::vector<double>(buffers_.h_mass_accum, buffers_.h_mass_accum + batch_size_);
}

std::unique_ptr<IBatchedSolver> create_batched_cuda_solver(
    const SolverConfig& config, std::size_t batch_size) {
    return std::make_unique<BatchedCudaSolver>(config, batch_size);
}

} // namespace aero_rl::cuda
