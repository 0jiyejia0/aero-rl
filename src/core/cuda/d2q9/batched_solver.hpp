#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "core/batched_solver_interface.hpp"
#include "core/cuda/d2q9/batched_buffers.hpp"
#include "core/cuda/d2q9/batched_kernels.cuh"

namespace aero_rl::cuda {

class BatchedCudaSolver final : public IBatchedSolver {
public:
    BatchedCudaSolver(const SolverConfig& config, std::size_t batch_size);

    void reset_all() override;
    void reset_masked(const std::uint8_t* env_mask, std::size_t batch_size) override;

    void set_obstacle_mask_all(const std::uint8_t* mask, std::size_t cell_count) override;
    void set_obstacle_masks(const std::uint8_t* masks, std::size_t total_size) override;
    void set_obstacle_mask_env(
        std::size_t env_id, const std::uint8_t* mask, std::size_t cell_count) override;

    void set_wall_velocity_cells_batched(
        const std::size_t* shared_indices,
        const Scalar* ux,
        const Scalar* uy,
        const Scalar* uz,
        std::size_t count_per_env) override;
    void clear_wall_velocities() override;
    void clear_wall_velocities_masked(
        const std::uint8_t* env_mask, std::size_t batch_size) override;

    void set_curved_boundary_links_all(
        const std::size_t* fluid_cells,
        const std::uint8_t* dirs,
        const Scalar* q_values,
        std::size_t count) override;
    void clear_curved_boundaries() override;

    void set_slot_flow_params(
        const Scalar* nu_per_env,
        const Scalar* u_inlet_per_env,
        std::size_t batch_size) override;
    [[nodiscard]] std::vector<Scalar> slot_nu() const override { return slot_nu_; }
    [[nodiscard]] std::vector<Scalar> slot_u_inlet() const override { return slot_u_inlet_; }

    void save_snapshot_from_env(std::size_t src_env = 0) override { save_snapshot_slot(0, src_env); }
    void restore_snapshot_masked(
        const std::uint8_t* env_mask, std::size_t batch_size) override {
        restore_snapshot_slot_masked(0, env_mask, batch_size);
    }
    [[nodiscard]] bool has_snapshot() const noexcept override { return has_snapshot_slot(0); }
    void save_snapshot_slot(std::size_t snapshot_id, std::size_t src_env = 0) override;
    void restore_snapshot_slot_masked(
        std::size_t snapshot_id,
        const std::uint8_t* env_mask,
        std::size_t batch_size) override;
    [[nodiscard]] bool has_snapshot_slot(std::size_t snapshot_id) const noexcept override {
        return snapshot_id < snap_metas_.size() && snap_metas_[snapshot_id].valid;
    }

    void step(std::size_t n_steps = 1) override;
    void step_masked(
        const std::uint8_t* active_mask,
        std::size_t batch_size,
        std::size_t n_steps = 1) override;

    [[nodiscard]] BatchedFieldView density() const noexcept override;
    [[nodiscard]] BatchedFieldView velocity_x() const noexcept override;
    [[nodiscard]] BatchedFieldView velocity_y() const noexcept override;
    [[nodiscard]] BatchedFieldView density_device() const noexcept override;
    [[nodiscard]] BatchedFieldView velocity_x_device() const noexcept override;
    [[nodiscard]] BatchedFieldView velocity_y_device() const noexcept override;

    [[nodiscard]] std::vector<ForceResult> compute_forces() override;
    [[nodiscard]] std::vector<ForceStats> step_and_sample_forces(
        std::size_t total_steps,
        std::size_t sample_window,
        std::size_t sample_stride = 1) override;

    [[nodiscard]] std::vector<double> total_masses() const override;
    [[nodiscard]] std::vector<std::uint8_t> diverged_flags() const override { return diverged_; }
    [[nodiscard]] bool any_diverged() const noexcept override { return any_diverged_; }
    [[nodiscard]] std::vector<std::size_t> step_counts() const override { return step_counts_; }
    [[nodiscard]] std::size_t batch_size() const noexcept override { return batch_size_; }
    [[nodiscard]] const SolverConfig& config() const noexcept override { return config_; }
    [[nodiscard]] DeviceType device() const noexcept override { return DeviceType::CUDA; }
    [[nodiscard]] int device_id() const noexcept override { return buffers_.device_id; }
    void sync_for_external_stream(std::uintptr_t consumer_stream = 0) const override;

private:
    [[nodiscard]] std::size_t choose_l2_batch_chunk(std::size_t n_steps) const noexcept;
    void upload_curved_links(
        const std::vector<std::size_t>& cells, const std::vector<Scalar>& q_packed);
    void sync_diverged_flags();
    void mark_slot_diverged_on_device(std::size_t b);
    void refresh_any_diverged() const noexcept;
    void refresh_any_wall_velocity() noexcept;
    [[nodiscard]] bool sync_host_fields_if_needed() const noexcept;
    void step_impl(const std::uint8_t* active_mask, std::size_t n_steps);

    SolverConfig config_;
    std::size_t batch_size_ = 0;
    BatchedCudaBuffers buffers_;
    CollisionMode collision_mode_ = CollisionMode::Laminar;
    CollideParams collide_params_{};
    GradCollideParams grad_params_{};
    bool use_custom_outlet_ = false;
    bool use_grad_step_ = false;

    // Host mirrors of active per-slot flow parameters (defaulted to config_.nu / config_.u_inlet).
    std::vector<Scalar> slot_nu_;
    std::vector<Scalar> slot_u_inlet_;

    // Host mirror of [B][N] obstacle masks enables zero-GPU-sync validation of wall cells.
    std::vector<std::uint8_t> h_mask_;
    std::vector<std::size_t> step_counts_;
    std::vector<std::uint8_t> env_has_wall_;
    bool any_wall_velocity_ = false;
    std::vector<std::size_t> last_shared_wall_indices_;
    bool wall_indices_uniform_ = false;

    // Host mirrors of 1x shared curved topology and per-slot post-collision cache validity.
    std::vector<std::size_t> active_curved_cells_;
    std::vector<Scalar> active_curved_q_;
    std::vector<std::uint8_t> curved_f_star_valid_;

    // Lazy-allocated multi-slot shared snapshot metadata (bulk arrays live in VRAM inside buffers_).
    struct CudaSnapshotMeta {
        bool valid = false;
        bool has_wall = false;
        std::size_t step_count = 0;
        std::vector<std::uint8_t> h_mask;
        std::vector<std::size_t> curved_cells;
        std::vector<Scalar> curved_q;
        bool curved_f_star_valid = false;
    };
    std::vector<CudaSnapshotMeta> snap_metas_;

    // Mutable so const noexcept host views can lazily populate pinned staging and flag sync errors.
    mutable std::vector<std::uint8_t> diverged_;
    mutable bool any_diverged_ = false;
    mutable bool host_fields_dirty_ = true;
};

[[nodiscard]] std::unique_ptr<IBatchedSolver> create_batched_cuda_solver(
    const SolverConfig& config, std::size_t batch_size);

} // namespace aero_rl::cuda
