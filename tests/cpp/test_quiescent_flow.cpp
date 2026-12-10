#include <cmath>
#include <cstddef>
#include <string_view>

#include "core/solver_interface.hpp"
#include "test_utils.hpp"

namespace {

int verify_quiescent_mode(std::string_view backend, aero_rl::BoundaryCondition bc) {
    aero_rl::SolverConfig cfg;
    cfg.nx = 32;
    cfg.ny = 24;
    cfg.nu = 0.05f;
    cfg.u_inlet = 0.0f;
    cfg.rho0 = 1.0f;
    cfg.boundary = bc;

    auto solver = aero_rl::create_solver(backend, cfg);
    const auto mask = aero_rl::test::make_cylinder_mask(cfg.nx, cfg.ny, 14.0, 11.5, 4.0);
    solver->set_obstacle_mask(mask.data(), mask.size());
    solver->reset();
    solver->step(200);

    AERO_CHECK(!solver->is_diverged());
    AERO_CHECK(solver->step_count() == 200);

    const auto rho = solver->density();
    const auto ux = solver->velocity_x();
    const auto uy = solver->velocity_y();
    for (std::size_t i = 0; i < rho.size(); ++i) {
        AERO_CHECK(std::abs(rho.data[i] - cfg.rho0) < 1e-5f);
        AERO_CHECK(std::abs(ux.data[i]) < 1e-6f);
        AERO_CHECK(std::abs(uy.data[i]) < 1e-6f);
    }

    const auto force = solver->compute_forces();
    AERO_CHECK(std::abs(force.fx) < 1e-5);
    AERO_CHECK(std::abs(force.fy) < 1e-5);
    return 0;
}

int verify_uniform_plug_flow(std::string_view backend) {
    aero_rl::SolverConfig cfg;
    cfg.nx = 40;
    cfg.ny = 20;
    cfg.nu = 0.04f;
    cfg.u_inlet = 0.05f;
    cfg.rho0 = 1.0f;
    cfg.boundary = aero_rl::BoundaryCondition::ChannelFreeSlip;

    auto solver = aero_rl::create_solver(backend, cfg);
    solver->step(200);

    AERO_CHECK(!solver->is_diverged());
    const auto rho = solver->density();
    const auto ux = solver->velocity_x();
    const auto uy = solver->velocity_y();
    for (std::size_t i = 0; i < rho.size(); ++i) {
        AERO_CHECK(std::abs(rho.data[i] - cfg.rho0) < 1e-5f);
        AERO_CHECK(std::abs(ux.data[i] - cfg.u_inlet) < 1e-5f);
        AERO_CHECK(std::abs(uy.data[i]) < 1e-5f);
    }
    return 0;
}

} // namespace

int main() {
    for (const auto backend : aero_rl::available_backends()) {
        if (verify_quiescent_mode(backend, aero_rl::BoundaryCondition::ChannelFreeSlip) != 0) {
            return 1;
        }
        if (verify_quiescent_mode(backend, aero_rl::BoundaryCondition::ChannelNoSlip) != 0) {
            return 1;
        }
        if (verify_quiescent_mode(backend, aero_rl::BoundaryCondition::Periodic) != 0) {
            return 1;
        }
        if (verify_quiescent_mode(backend, aero_rl::BoundaryCondition::ClosedBox) != 0) {
            return 1;
        }
        if (verify_uniform_plug_flow(backend) != 0) {
            return 1;
        }
    }
    return 0;
}
