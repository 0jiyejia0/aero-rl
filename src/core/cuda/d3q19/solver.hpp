#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "core/cuda/d3q19/buffers.hpp"
#include "core/cuda/d3q19/kernels.cuh"
#include "core/solver_interface.hpp"

namespace aero_rl::cuda::d3q19 {

class CudaSolver3D final : public ISolver {
public:
    explicit CudaSolver3D(const SolverConfig& config);

    void reset() override;
    void set_obstacle_mask(const std::uint8_t* mask, std::size_t size) override;
    void set_wall_velocity_cells(
        const std::size_t* indices,
        const Scalar* ux,
        const Scalar* uy,
        const Scalar* uz,
        std::size_t count) override;
    void clear_wall_velocities() override;
    void set_curved_boundary_links(
        const std::size_t* fluid_cells,
        const std::uint8_t* dirs,
        const Scalar* q_values,
        std::size_t count) override;
    void clear_curved_boundaries() override;
    void save_snapshot() override;
    void restore_snapshot() override;
    [[nodiscard]] bool has_snapshot() const noexcept override { return has_snapshot_; }
    void step(std::size_t n_steps = 1) override;

    [[nodiscard]] FieldView density() const noexcept override;
    [[nodiscard]] FieldView velocity_x() const noexcept override;
    [[nodiscard]] FieldView velocity_y() const noexcept override;
    [[nodiscard]] FieldView velocity_z() const noexcept override;

    [[nodiscard]] FieldView density_device() const noexcept override;
    [[nodiscard]] FieldView velocity_x_device() const noexcept override;
    [[nodiscard]] FieldView velocity_y_device() const noexcept override;
    [[nodiscard]] FieldView velocity_z_device() const noexcept override;

    [[nodiscard]] ForceResult compute_forces() override;
    [[nodiscard]] WrenchResult compute_wrench(
        double ref_x,
        double ref_y,
        double ref_z = 0.0) override;
    [[nodiscard]] std::vector<BodyWrenchResult> compute_body_wrenches(
        double ref_x,
        double ref_y,
        double ref_z = 0.0) override;
    [[nodiscard]] ForceStats step_and_sample_forces(
        std::size_t total_steps,
        std::size_t sample_window,
        std::size_t sample_stride = 1) override;
    [[nodiscard]] double total_mass() const override;

    [[nodiscard]] bool is_diverged() const noexcept override { return diverged_; }
    [[nodiscard]] std::size_t step_count() const noexcept override { return step_count_; }
    [[nodiscard]] const SolverConfig& config() const noexcept override { return config_; }
    [[nodiscard]] DeviceType device() const noexcept override { return DeviceType::CUDA; }
    [[nodiscard]] int device_id() const noexcept override { return buffers_.device_id; }
    void sync_for_external_stream(std::uintptr_t consumer_stream = 0) const override;

private:
    void upload_sparse_wall_velocities(
        const std::size_t* indices,
        const Scalar* ux,
        const Scalar* uy,
        const Scalar* uz,
        std::size_t count);
    void upload_curved_links(
        const std::vector<std::size_t>& cells, const std::vector<Scalar>& q_packed);
    void sync_diverged_flag();
    [[nodiscard]] bool sync_host_fields_if_needed() const noexcept;

    SolverConfig config_;
    CudaBuffers3D buffers_;
    CollisionMode collision_mode_ = CollisionMode::Laminar;
    CollideParams3D collide_params_{};
    GradCollideParams3D grad_params_{};
    bool use_custom_outlet_ = false;
    bool use_grad_step_ = false;
    std::size_t step_count_ = 0;
    // Host mirror of obstacle mask (1 B/cell) enables synchronous solid-cell validation without GPU sync.
    std::vector<std::uint8_t> h_mask_;
    std::array<bool, 256> present_body_ids_{};
    bool has_wall_velocity_ = false;
    std::vector<std::size_t> active_wall_indices_;
    std::vector<Scalar> active_wall_ux_;
    std::vector<Scalar> active_wall_uy_;
    std::vector<Scalar> active_wall_uz_;
    std::vector<std::size_t> active_curved_cells_;
    std::vector<Scalar> active_curved_q_;
    bool curved_f_star_valid_ = false;
    // Single-slot snapshot metadata (bulk fields live in VRAM inside buffers_).
    bool has_snapshot_ = false;
    std::size_t snap_step_count_ = 0;
    std::vector<std::uint8_t> snap_h_mask_;
    std::vector<std::size_t> snap_wall_indices_;
    std::vector<Scalar> snap_wall_ux_;
    std::vector<Scalar> snap_wall_uy_;
    std::vector<Scalar> snap_wall_uz_;
    std::vector<std::size_t> snap_curved_cells_;
    std::vector<Scalar> snap_curved_q_;
    bool snap_curved_f_star_valid_ = false;
    // Mutable because const noexcept FieldView accessors lazily populate the pinned host cache
    // and flag divergence on CUDA sync failure without silently returning stale data.
    mutable bool diverged_ = false;
    mutable bool host_fields_dirty_ = true;
};

[[nodiscard]] std::unique_ptr<ISolver> create_cuda_solver_3d(const SolverConfig& config);

} // namespace aero_rl::cuda::d3q19
