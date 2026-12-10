#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string_view>

#include "core/solver_interface.hpp"
#include "test_utils.hpp"

namespace {

int verify_quiescent_mode_3d(std::string_view backend, aero_rl::BoundaryCondition bc) {
    aero_rl::SolverConfig cfg;
    cfg.nx = 20;
    cfg.ny = 16;
    cfg.nz = 16;
    cfg.nu = 0.05f;
    cfg.u_inlet = 0.0f;
    cfg.rho0 = 1.0f;
    cfg.boundary = bc;

    auto solver = aero_rl::create_solver(backend, cfg);
    const auto mask = aero_rl::test::make_sphere_mask(20, 16, 16, 8.5, 7.5, 7.5, 3.0);
    solver->set_obstacle_mask(mask.data(), mask.size());
    solver->reset();
    solver->step(120);

    AERO_CHECK(!solver->is_diverged());
    AERO_CHECK(solver->step_count() == 120);

    const auto rho = solver->density();
    const auto ux = solver->velocity_x();
    const auto uy = solver->velocity_y();
    const auto uz = solver->velocity_z();
    AERO_CHECK(rho.nz == cfg.nz && uz.nz == cfg.nz && uz.data != nullptr);
    for (std::size_t i = 0; i < rho.size(); ++i) {
        AERO_CHECK(std::abs(rho.data[i] - cfg.rho0) < 1e-5f);
        AERO_CHECK(std::abs(ux.data[i]) < 1e-6f);
        AERO_CHECK(std::abs(uy.data[i]) < 1e-6f);
        AERO_CHECK(std::abs(uz.data[i]) < 1e-6f);
    }

    const auto f = solver->compute_forces();
    AERO_CHECK(std::abs(f.fx) < 1e-5 && std::abs(f.fy) < 1e-5 && std::abs(f.fz) < 1e-5);
    return 0;
}

int verify_uniform_plug_flow_3d(std::string_view backend) {
    aero_rl::SolverConfig cfg;
    cfg.nx = 24;
    cfg.ny = 16;
    cfg.nz = 16;
    cfg.nu = 0.04f;
    cfg.u_inlet = 0.05f;
    cfg.rho0 = 1.0f;
    cfg.boundary = aero_rl::BoundaryCondition::ChannelFreeSlip;

    auto solver = aero_rl::create_solver(backend, cfg);
    solver->step(120);
    AERO_CHECK(!solver->is_diverged());

    const auto rho = solver->density();
    const auto ux = solver->velocity_x();
    const auto uy = solver->velocity_y();
    const auto uz = solver->velocity_z();
    for (std::size_t i = 0; i < rho.size(); ++i) {
        AERO_CHECK(std::abs(rho.data[i] - cfg.rho0) < 1e-5f);
        AERO_CHECK(std::abs(ux.data[i] - cfg.u_inlet) < 1e-5f);
        AERO_CHECK(std::abs(uy.data[i]) < 1e-5f);
        AERO_CHECK(std::abs(uz.data[i]) < 1e-5f);
    }
    return 0;
}

int verify_mass_conservation_3d(
    std::string_view backend,
    aero_rl::BoundaryCondition bc,
    aero_rl::CollisionModel collision) {
    aero_rl::SolverConfig cfg;
    cfg.nx = 24;
    cfg.ny = 16;
    cfg.nz = 16;
    cfg.nu = 0.04f;
    cfg.u_inlet = 0.05f;
    cfg.rho0 = 1.0f;
    cfg.collision = collision;
    cfg.boundary = bc;

    auto solver = aero_rl::create_solver(backend, cfg);
    const auto mask = aero_rl::test::make_sphere_mask(24, 16, 16, 10.0, 7.5, 7.5, 3.0);
    solver->set_obstacle_mask(mask.data(), mask.size());
    solver->reset();

    const double initial_mass = solver->total_mass();
    AERO_CHECK(initial_mass > 0.0);
    solver->step(200);
    AERO_CHECK(!solver->is_diverged());

    const double rel_err = std::abs(solver->total_mass() - initial_mass) / initial_mass;
    AERO_CHECK(rel_err < 1e-5);

    const auto ux = solver->velocity_x();
    float max_diff = 0.0f;
    for (std::size_t i = 0; i < ux.size(); ++i) {
        if (mask[i] == 0) {
            max_diff = std::max(max_diff, std::abs(ux.data[i] - cfg.u_inlet));
        }
    }
    AERO_CHECK(max_diff > 1e-3f);
    return 0;
}

int verify_divergence_and_interface_3d(std::string_view backend) {
    for (const std::size_t bad_nz : {std::size_t{0}, std::size_t{2}, std::size_t{3}}) {
        aero_rl::SolverConfig bad_cfg;
        bad_cfg.nx = 16;
        bad_cfg.ny = 16;
        bad_cfg.nz = bad_nz;
        bool threw = false;
        try {
            (void)aero_rl::create_solver(backend, bad_cfg);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        AERO_CHECK(threw);
    }

    // 2D solvers must return empty velocity_z views with zero extra allocation.
    aero_rl::SolverConfig cfg_2d;
    cfg_2d.nx = 16;
    cfg_2d.ny = 12;
    auto solver_2d = aero_rl::create_solver(backend, cfg_2d);
    AERO_CHECK(solver_2d->velocity_z().data == nullptr && solver_2d->velocity_z().size() == 0);
    AERO_CHECK(solver_2d->velocity_z_device().data == nullptr &&
               solver_2d->velocity_z_device().size() == 0);
    AERO_CHECK(solver_2d->compute_forces().fz == 0.0);

    // Intentionally supersonic + near-zero viscosity regime triggers Release-safe divergence.
    aero_rl::SolverConfig unstable;
    unstable.nx = 20;
    unstable.ny = 16;
    unstable.nz = 16;
    unstable.nu = 1e-4f;
    unstable.u_inlet = 0.85f;
    unstable.collision = aero_rl::CollisionModel::BGK;
    auto solver = aero_rl::create_solver(backend, unstable);
    const auto mask = aero_rl::test::make_sphere_mask(20, 16, 16, 8.0, 7.5, 7.5, 3.0);
    solver->set_obstacle_mask(mask.data(), mask.size());
    solver->reset();
    solver->step(200);
    AERO_CHECK(solver->is_diverged() && solver->step_count() < 200);

    const std::size_t diverged_step = solver->step_count();
    solver->step(10);
    AERO_CHECK(solver->step_count() == diverged_step);
    const auto f = solver->compute_forces();
    AERO_CHECK(f.fx == 0.0 && f.fy == 0.0 && f.fz == 0.0);

    solver->reset();
    AERO_CHECK(!solver->is_diverged() && solver->step_count() == 0);
    return 0;
}

aero_rl::ForceResult sample_average_force_3d(aero_rl::ISolver& solver, std::size_t steps) {
    double fx = 0.0;
    double fy = 0.0;
    double fz = 0.0;
    for (std::size_t s = 0; s < steps; ++s) {
        solver.step(1);
        const auto f = solver.compute_forces();
        fx += f.fx;
        fy += f.fy;
        fz += f.fz;
    }
    const double inv_n = 1.0 / static_cast<double>(steps);
    return aero_rl::ForceResult{fx * inv_n, fy * inv_n, fz * inv_n};
}

int check_fields_bounded_3d(const aero_rl::ISolver& solver) {
    const auto rho = solver.density();
    const auto ux = solver.velocity_x();
    const auto uy = solver.velocity_y();
    const auto uz = solver.velocity_z();
    for (std::size_t i = 0; i < rho.size(); ++i) {
        AERO_CHECK(std::isfinite(rho.data[i]) && rho.data[i] > 0.85f && rho.data[i] < 1.15f);
        const float u_mag = std::sqrt(
            ux.data[i] * ux.data[i] + uy.data[i] * uy.data[i] + uz.data[i] * uz.data[i]);
        AERO_CHECK(u_mag < 0.35f);
    }
    return 0;
}

int verify_sphere_re40(
    std::string_view backend,
    const char* label,
    aero_rl::CollisionModel collision,
    aero_rl::BoundaryCondition boundary,
    std::size_t warmup,
    std::size_t sample,
    bool check_cd_range) {
    // Re = u_inlet * D / nu = 0.06 * 10.0 / 0.015 = 40.0 (tau = 0.545, stable for both TRT & BGK)
    aero_rl::SolverConfig cfg;
    cfg.nx = 64;
    cfg.ny = 36;
    cfg.nz = 36;
    cfg.u_inlet = 0.06f;
    cfg.nu = 0.015f;
    cfg.collision = collision;
    cfg.boundary = boundary;

    constexpr double kRadius = 5.0;
    auto solver = aero_rl::create_solver(backend, cfg);
    const auto mask = aero_rl::test::make_sphere_mask(
        cfg.nx, cfg.ny, cfg.nz, 18.0, 17.5, 17.5, kRadius);
    solver->set_obstacle_mask(mask.data(), mask.size());
    solver->reset();
    solver->step(warmup);

    const auto f_avg = sample_average_force_3d(*solver, sample);
    AERO_CHECK(!solver->is_diverged());
    if (check_fields_bounded_3d(*solver) != 0) {
        return 1;
    }

    constexpr double kPi = 3.14159265358979323846;
    const double area = kPi * kRadius * kRadius;
    const double q_inf = 0.5 * static_cast<double>(cfg.rho0) *
                         static_cast<double>(cfg.u_inlet) * static_cast<double>(cfg.u_inlet) * area;
    const double cd = f_avg.fx / q_inf;
    std::cout << "[3D " << backend << "] " << label << ": Cd=" << cd
              << ", |Fy|/Fx=" << std::abs(f_avg.fy) / f_avg.fx
              << ", |Fz|/Fx=" << std::abs(f_avg.fz) / f_avg.fx << '\n';

    AERO_CHECK(f_avg.fx > 0.0);
    AERO_CHECK(std::abs(f_avg.fy) / f_avg.fx < 1e-3);
    AERO_CHECK(std::abs(f_avg.fz) / f_avg.fx < 1e-3);
    if (check_cd_range) {
        AERO_CHECK(cd > 1.0 && cd < 3.5);
    }
    return 0;
}

} // namespace

int main() {
    for (const auto backend : aero_rl::available_backends()) {
        for (const auto bc : {aero_rl::BoundaryCondition::ChannelFreeSlip,
                              aero_rl::BoundaryCondition::ChannelNoSlip,
                              aero_rl::BoundaryCondition::Periodic,
                              aero_rl::BoundaryCondition::ClosedBox}) {
            if (verify_quiescent_mode_3d(backend, bc) != 0) return 1;
        }
        if (verify_uniform_plug_flow_3d(backend) != 0) return 1;
        if (verify_mass_conservation_3d(
                backend, aero_rl::BoundaryCondition::Periodic, aero_rl::CollisionModel::TRT) != 0) {
            return 1;
        }
        if (verify_mass_conservation_3d(
                backend, aero_rl::BoundaryCondition::Periodic, aero_rl::CollisionModel::BGK) != 0) {
            return 1;
        }
        if (verify_mass_conservation_3d(
                backend, aero_rl::BoundaryCondition::ClosedBox, aero_rl::CollisionModel::TRT) != 0) {
            return 1;
        }
        if (verify_divergence_and_interface_3d(backend) != 0) return 1;
        if (verify_sphere_re40(
                backend, "Sphere Re=40 TRT ChannelFreeSlip",
                aero_rl::CollisionModel::TRT, aero_rl::BoundaryCondition::ChannelFreeSlip,
                250, 150, true) != 0) {
            return 1;
        }
        if (verify_sphere_re40(
                backend, "Sphere Re=40 BGK ChannelFreeSlip",
                aero_rl::CollisionModel::BGK, aero_rl::BoundaryCondition::ChannelFreeSlip,
                250, 150, true) != 0) {
            return 1;
        }
        if (verify_sphere_re40(
                backend, "Sphere Re=40 TRT ChannelNoSlip",
                aero_rl::CollisionModel::TRT, aero_rl::BoundaryCondition::ChannelNoSlip,
                120, 80, false) != 0) {
            return 1;
        }
    }
    return 0;
}
