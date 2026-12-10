#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include "core/cpu/grid.hpp"
#include "core/solver_interface.hpp"

namespace aero_rl::cpu {

class CpuSolver final : public ISolver {
public:
    explicit CpuSolver(const SolverConfig& config);

    void reset() override;
    void set_obstacle_mask(const std::uint8_t* mask, std::size_t size) override;
    void step(std::size_t n_steps = 1) override;

    [[nodiscard]] FieldView density() const noexcept override;
    [[nodiscard]] FieldView velocity_x() const noexcept override;
    [[nodiscard]] FieldView velocity_y() const noexcept override;

    [[nodiscard]] ForceResult compute_forces() override;
    [[nodiscard]] double total_mass() const override;

    [[nodiscard]] bool is_diverged() const noexcept override { return diverged_; }
    [[nodiscard]] std::size_t step_count() const noexcept override { return step_count_; }
    [[nodiscard]] const SolverConfig& config() const noexcept override { return config_; }
    [[nodiscard]] DeviceType device() const noexcept override { return DeviceType::CPU; }

private:
    void collide_step() noexcept;
    void update_macroscopic() noexcept;

    SolverConfig config_;
    CpuGrid grid_;
    Scalar omega_plus_ = Scalar{1};
    Scalar omega_minus_ = Scalar{1};
    std::size_t step_count_ = 0;
    bool diverged_ = false;
};

[[nodiscard]] std::unique_ptr<ISolver> create_cpu_solver(const SolverConfig& config);

} // namespace aero_rl::cpu
