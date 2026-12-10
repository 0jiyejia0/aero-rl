#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string_view>

#include "core/solver_interface.hpp"
#include "test_utils.hpp"

namespace {

int verify_mass_conservation(
    std::string_view backend,
    aero_rl::BoundaryCondition bc,
    aero_rl::CollisionModel collision) {
    aero_rl::SolverConfig cfg;
    cfg.nx = 48;
    cfg.ny = 32;
    cfg.nu = 0.04f;
    cfg.u_inlet = 0.05f; // Non-zero initial velocity to actively exercise streaming & bounce-back
    cfg.rho0 = 1.0f;
    cfg.collision = collision;
    cfg.boundary = bc;

    auto solver = aero_rl::create_solver(backend, cfg);
    const auto mask = aero_rl::test::make_cylinder_mask(cfg.nx, cfg.ny, 20.0, 15.5, 4.5);
    solver->set_obstacle_mask(mask.data(), mask.size());
    solver->reset();

    const double initial_mass = solver->total_mass();
    AERO_CHECK(initial_mass > 0.0);

    solver->step(500);
    AERO_CHECK(!solver->is_diverged());

    const double final_mass = solver->total_mass();
    const double rel_error = std::abs(final_mass - initial_mass) / initial_mass;
    AERO_CHECK(rel_error < 1e-5);

    // Ensure the flow actually evolved (non-trivial dynamics, not stuck at initial state).
    const auto ux = solver->velocity_x();
    float max_ux_diff = 0.0f;
    for (std::size_t i = 0; i < ux.size(); ++i) {
        if (mask[i] == 0) {
            max_ux_diff = std::max(max_ux_diff, std::abs(ux.data[i] - cfg.u_inlet));
        }
    }
    AERO_CHECK(max_ux_diff > 1e-3f);
    return 0;
}

} // namespace

int main() {
    for (const auto backend : aero_rl::available_backends()) {
        if (verify_mass_conservation(
                backend, aero_rl::BoundaryCondition::Periodic, aero_rl::CollisionModel::TRT) != 0) {
            return 1;
        }
        if (verify_mass_conservation(
                backend, aero_rl::BoundaryCondition::Periodic, aero_rl::CollisionModel::BGK) != 0) {
            return 1;
        }
        if (verify_mass_conservation(
                backend, aero_rl::BoundaryCondition::ClosedBox, aero_rl::CollisionModel::TRT) != 0) {
            return 1;
        }
    }
    return 0;
}
