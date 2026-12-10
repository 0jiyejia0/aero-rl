#include <cmath>
#include <cstddef>
#include <iostream>
#include <string_view>

#include "core/solver_interface.hpp"
#include "test_utils.hpp"

namespace {

int check_fields_bounded(const aero_rl::ISolver& solver) {
    const auto rho = solver.density();
    const auto ux = solver.velocity_x();
    const auto uy = solver.velocity_y();
    for (std::size_t i = 0; i < rho.size(); ++i) {
        AERO_CHECK(std::isfinite(rho.data[i]));
        AERO_CHECK(rho.data[i] > 0.85f && rho.data[i] < 1.15f);
        AERO_CHECK(std::hypot(ux.data[i], uy.data[i]) < 0.35f);
    }
    return 0;
}

// Average forces over a sampling window to filter initial Zou-He acoustic reflections.
aero_rl::ForceResult sample_average_force(aero_rl::ISolver& solver, std::size_t sample_steps) {
    double fx_sum = 0.0;
    double fy_sum = 0.0;
    for (std::size_t s = 0; s < sample_steps; ++s) {
        solver.step(1);
        const auto f = solver.compute_forces();
        fx_sum += f.fx;
        fy_sum += f.fy;
    }
    const auto inv_n = 1.0 / static_cast<double>(sample_steps);
    return aero_rl::ForceResult{fx_sum * inv_n, fy_sum * inv_n};
}

int verify_cylinder_flow(
    std::string_view backend,
    const char* label,
    aero_rl::CollisionModel collision,
    aero_rl::BoundaryCondition boundary,
    std::size_t warmup_steps,
    std::size_t sample_steps,
    bool check_cd_range) {
    aero_rl::SolverConfig cfg;
    cfg.nx = 120;
    cfg.ny = 48;
    cfg.u_inlet = 0.05f;
    const double diameter = 10.0;
    cfg.nu = 0.0125f;
    cfg.collision = collision;
    cfg.boundary = boundary;

    auto solver = aero_rl::create_solver(backend, cfg);
    const auto mask = aero_rl::test::make_cylinder_mask(
        cfg.nx, cfg.ny, 30.0, 0.5 * static_cast<double>(cfg.ny - 1), 0.5 * diameter);
    solver->set_obstacle_mask(mask.data(), mask.size());
    solver->reset();
    solver->step(warmup_steps);

    const auto f_avg = sample_average_force(*solver, sample_steps);
    AERO_CHECK(!solver->is_diverged());
    if (check_fields_bounded(*solver) != 0) {
        return 1;
    }
    AERO_CHECK(f_avg.fx > 0.0);

    const double q_inf =
        0.5 * static_cast<double>(cfg.rho0) *
        static_cast<double>(cfg.u_inlet) * static_cast<double>(cfg.u_inlet) * diameter;
    const double cd = f_avg.fx / q_inf;
    const double cl = f_avg.fy / q_inf;
    std::cout << "[" << backend << "] " << label << ": avg_Cd=" << cd << ", avg_Cl=" << cl << '\n';

    if (check_cd_range) {
        AERO_CHECK(cd > 1.0 && cd < 3.2);
        AERO_CHECK(std::abs(f_avg.fy) / f_avg.fx < 0.05);
    }
    return 0;
}

} // namespace

int main() {
    for (const auto backend : aero_rl::available_backends()) {
        if (verify_cylinder_flow(
                backend, "TRT ChannelFreeSlip",
                aero_rl::CollisionModel::TRT, aero_rl::BoundaryCondition::ChannelFreeSlip,
                400, 400, true) != 0) {
            return 1;
        }
        if (verify_cylinder_flow(
                backend, "BGK ChannelFreeSlip",
                aero_rl::CollisionModel::BGK, aero_rl::BoundaryCondition::ChannelFreeSlip,
                400, 400, true) != 0) {
            return 1;
        }
        if (verify_cylinder_flow(
                backend, "TRT ChannelNoSlip",
                aero_rl::CollisionModel::TRT, aero_rl::BoundaryCondition::ChannelNoSlip,
                200, 200, false) != 0) {
            return 1;
        }
    }
    return 0;
}
