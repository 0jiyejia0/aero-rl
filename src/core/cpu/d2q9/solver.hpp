#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "core/cpu/d2q9/collide.hpp"
#include "core/cpu/d2q9/grid.hpp"
#include "core/cpu/d2q9/step_grad.hpp"
#include "core/solver_interface.hpp"

namespace aero_rl::cpu {

class CpuSolver final : public ISolver {
public:
    explicit CpuSolver(const SolverConfig& config);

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
    [[nodiscard]] bool has_snapshot() const noexcept override { return snapshot_.valid; }
    void step(std::size_t n_steps = 1) override;

    [[nodiscard]] FieldView density() const noexcept override;
    [[nodiscard]] FieldView velocity_x() const noexcept override;
    [[nodiscard]] FieldView velocity_y() const noexcept override;
    [[nodiscard]] FieldView velocity_z() const noexcept override {
        return FieldView{nullptr, 0, 0, 0, DeviceType::CPU};
    }

    [[nodiscard]] FieldView density_device() const noexcept override { return density(); }
    [[nodiscard]] FieldView velocity_x_device() const noexcept override { return velocity_x(); }
    [[nodiscard]] FieldView velocity_y_device() const noexcept override { return velocity_y(); }
    [[nodiscard]] FieldView velocity_z_device() const noexcept override {
        return FieldView{nullptr, 0, 0, 0, DeviceType::CPU};
    }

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
    [[nodiscard]] DeviceType device() const noexcept override { return DeviceType::CPU; }
    [[nodiscard]] int device_id() const noexcept override { return 0; }
    void sync_for_external_stream(std::uintptr_t /*consumer_stream*/ = 0) const override {}

private:
    SolverConfig config_;
    CpuGrid grid_;
    CollisionMode collision_mode_ = CollisionMode::Laminar;
    CollideParams collide_params_{};
    GradCollideParams2D grad_params_{};
    bool use_grad_step_ = false;
    std::size_t step_count_ = 0;
    bool diverged_ = false;
    bool has_wall_velocity_ = false;
    bool curved_f_star_valid_ = false;
    std::array<bool, 256> present_body_ids_{};
    std::vector<std::size_t> active_wall_indices_;
    CpuSnapshot snapshot_;
};

[[nodiscard]] std::unique_ptr<ISolver> create_cpu_solver(const SolverConfig& config);

} // namespace aero_rl::cpu
