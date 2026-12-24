#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "core/batched_solver_interface.hpp"
#include "core/cpu/d2q9/collide.hpp"
#include "core/cpu/d2q9/grid.hpp"
#include "core/cpu/d2q9/step_grad.hpp"

namespace aero_rl::cpu {

class BatchedCpuSolver final : public IBatchedSolver {
public:
    BatchedCpuSolver(const SolverConfig& config, std::size_t batch_size);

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
        return snapshot_id < snapshots_.size() && snapshots_[snapshot_id].valid;
    }

    void step(std::size_t n_steps = 1) override;
    void step_masked(
        const std::uint8_t* active_mask,
        std::size_t batch_size,
        std::size_t n_steps = 1) override;

    [[nodiscard]] BatchedFieldView density() const noexcept override;
    [[nodiscard]] BatchedFieldView velocity_x() const noexcept override;
    [[nodiscard]] BatchedFieldView velocity_y() const noexcept override;
    [[nodiscard]] BatchedFieldView density_device() const noexcept override { return density(); }
    [[nodiscard]] BatchedFieldView velocity_x_device() const noexcept override {
        return velocity_x();
    }
    [[nodiscard]] BatchedFieldView velocity_y_device() const noexcept override {
        return velocity_y();
    }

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
    [[nodiscard]] DeviceType device() const noexcept override { return DeviceType::CPU; }
    [[nodiscard]] int device_id() const noexcept override { return 0; }
    void sync_for_external_stream(std::uintptr_t /*consumer_stream*/ = 0) const override {}

private:
    [[nodiscard]] CpuGridSlice slice_env(
        std::size_t b, bool include_curved_f_star = true) noexcept;
    void ensure_wall_velocities_allocated();
    void clear_wall_velocities_env(std::size_t b) noexcept;
    void reset_env(std::size_t b) noexcept;
    void apply_mask_env(std::size_t b, const std::uint8_t* mask_src);
    void refresh_any_diverged() noexcept;
    void step_impl(const std::uint8_t* active_mask, std::size_t n_steps) noexcept;

    SolverConfig config_;
    std::size_t batch_size_ = 0;
    std::size_t num_cells_ = 0;

    CollisionMode collision_mode_ = CollisionMode::Laminar;
    CollideParams collide_params_{};
    GradCollideParams2D grad_params_{};
    bool use_grad_step_ = false;

    // Per-slot physical flow parameter overrides (defaulted to config_.nu / config_.u_inlet).
    std::vector<Scalar> slot_nu_;
    std::vector<Scalar> slot_u_inlet_;
    std::vector<CollideParams> slot_collide_params_;
    std::vector<GradCollideParams2D> slot_grad_params_;

    // Per-slot population arrays (enables O(1) independent buffer swaps in step_masked and L2 locality).
    std::vector<PopArrays2D> f_curr_;
    std::vector<PopArrays2D> f_next_;

    // Contiguous [B][N] macro/mask/wall arrays -> true zero-copy (B, ny, nx) Host & DLPack views.
    std::vector<Scalar> rho_;
    std::vector<Scalar> ux_;
    std::vector<Scalar> uy_;
    std::vector<std::uint8_t> mask_;
    std::vector<std::uint8_t> row_near_solid_; // [B][ny]

    std::vector<Scalar> wall_ux_; // Lazy-allocated [B][N]
    std::vector<Scalar> wall_uy_; // Lazy-allocated [B][N]
    std::vector<std::vector<std::size_t>> env_wall_indices_;
    std::vector<std::uint8_t> env_has_wall_;

    // 1x shared Bouzidi curved boundary topology + per-slot post-collision outgoing cache.
    std::vector<std::size_t> curved_cells_;      // [M]
    std::vector<Scalar> curved_q_;               // [M * 8]
    std::vector<Scalar> curved_f_star_out_;      // [B * M * 8]
    std::vector<std::uint8_t> curved_f_star_valid_; // [B]

    std::vector<std::size_t> step_counts_;
    std::vector<std::uint8_t> diverged_;
    bool any_diverged_ = false;

    // Lazy-allocated multi-slot shared snapshots (each 1x env size; slot 0 is the default).
    std::vector<CpuSnapshot> snapshots_;
};

[[nodiscard]] std::unique_ptr<IBatchedSolver> create_batched_cpu_solver(
    const SolverConfig& config, std::size_t batch_size);

} // namespace aero_rl::cpu
