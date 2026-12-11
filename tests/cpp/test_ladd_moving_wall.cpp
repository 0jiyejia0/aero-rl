#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string_view>
#include <vector>

#include "core/solver_interface.hpp"
#include "test_utils.hpp"

namespace {

int verify_couette_2d(std::string_view backend) {
    // 2D Couette flow: stationary bottom wall (y=0), moving top wall (y=ny-1, u_w=+0.04).
    // H = 16, nu = 0.10, 3500 steps -> viscous decay exp(-nu*(pi/H)^2*t) ~ 1.4e-6 (steady state).
    aero_rl::SolverConfig cfg;
    cfg.nx = 24;
    cfg.ny = 18;
    cfg.nu = 0.10f;
    cfg.u_inlet = 0.0f;
    cfg.boundary = aero_rl::BoundaryCondition::Periodic;

    auto solver = aero_rl::create_solver(backend, cfg);
    std::vector<std::uint8_t> mask(cfg.nx * cfg.ny, 0);
    std::vector<std::size_t> top_idx;
    std::vector<aero_rl::Scalar> top_ux, top_uy;
    constexpr aero_rl::Scalar kUw = 0.04f;
    for (std::size_t x = 0; x < cfg.nx; ++x) {
        mask[x] = 1;
        const std::size_t idx_top = (cfg.ny - 1) * cfg.nx + x;
        mask[idx_top] = 1;
        top_idx.push_back(idx_top);
        top_ux.push_back(kUw);
        top_uy.push_back(0.0f);
    }
    solver->set_obstacle_mask(mask.data(), mask.size());
    solver->reset();
    solver->set_wall_velocity_cells(
        top_idx.data(), top_ux.data(), top_uy.data(), nullptr, top_idx.size());
    solver->step(3500);
    AERO_CHECK(!solver->is_diverged());

    const auto ux = solver->velocity_x();
    const auto uy = solver->velocity_y();
    const double height = static_cast<double>(cfg.ny - 2);
    double max_err = 0.0;
    for (std::size_t y = 1; y < cfg.ny - 1; ++y) {
        const double exact = static_cast<double>(kUw) * (static_cast<double>(y) - 0.5) / height;
        for (std::size_t x = 0; x < cfg.nx; ++x) {
            const std::size_t i = y * cfg.nx + x;
            max_err = std::max(max_err, std::abs(static_cast<double>(ux.data[i]) - exact));
            AERO_CHECK(std::abs(uy.data[i]) < 1e-5f);
        }
    }
    const auto f_tot = solver->compute_forces();
    std::cout << "[2D Couette " << backend << "] max_u_err=" << max_err
              << ", net_Fx=" << f_tot.fx << '\n';
    AERO_CHECK(max_err < 1e-4);
    AERO_CHECK(std::abs(f_tot.fx) < 1e-5 && std::abs(f_tot.fy) < 1e-5);

    // Discrete impulse-momentum theorem on a single moving plate in a Periodic box:
    //   sum_{t=1}^T (-Fx_solid(t)) == sum_{fluid} rho * ux(T), plus exact step-1 impulse.
    std::vector<std::uint8_t> plate_mask(cfg.nx * cfg.ny, 0);
    for (const std::size_t idx : top_idx) {
        plate_mask[idx] = 1;
    }
    solver->set_obstacle_mask(plate_mask.data(), plate_mask.size());
    solver->reset();
    solver->set_wall_velocity_cells(
        top_idx.data(), top_ux.data(), top_uy.data(), nullptr, top_idx.size());

    double impulse_on_fluid = 0.0;
    for (int t = 1; t <= 60; ++t) {
        solver->step(1);
        const auto f = solver->compute_forces();
        if (t == 1) {
            const double exact_f1 =
                -(2.0 / 3.0) * static_cast<double>(cfg.rho0) * static_cast<double>(kUw) *
                static_cast<double>(cfg.nx);
            AERO_CHECK(std::abs(f.fx - exact_f1) < 1e-5);
        }
        impulse_on_fluid += -f.fx;
    }
    double fluid_px = 0.0;
    const auto rho_p = solver->density();
    const auto ux_p = solver->velocity_x();
    for (std::size_t i = 0; i < rho_p.size(); ++i) {
        if (plate_mask[i] == 0) {
            fluid_px += static_cast<double>(rho_p.data[i]) * static_cast<double>(ux_p.data[i]);
        }
    }
    const double rel_mom_err = std::abs(impulse_on_fluid - fluid_px) / std::abs(fluid_px);
    std::cout << "[2D Impulse " << backend << "] impulse=" << impulse_on_fluid
              << ", fluid_px=" << fluid_px << ", rel_err=" << rel_mom_err << '\n';
    AERO_CHECK(fluid_px > 1.0 && rel_mom_err < 1e-4);
    return 0;
}

int verify_couette_3d(std::string_view backend) {
    // 3D oblique Couette shear: top wall (y=ny-1) moves at (ux=+0.04, uy=0, uz=+0.02).
    // H = 16, nu = 0.10, 3000 steps -> viscous decay exp(-nu*(pi/H)^2*t) ~ 9e-6.
    aero_rl::SolverConfig cfg;
    cfg.nx = 10;
    cfg.ny = 18;
    cfg.nz = 10;
    cfg.nu = 0.10f;
    cfg.u_inlet = 0.0f;
    cfg.boundary = aero_rl::BoundaryCondition::Periodic;

    auto solver = aero_rl::create_solver(backend, cfg);
    std::vector<std::uint8_t> mask(cfg.nx * cfg.ny * cfg.nz, 0);
    std::vector<std::size_t> top_idx;
    std::vector<aero_rl::Scalar> top_ux, top_uy, top_uz;
    constexpr aero_rl::Scalar kUwx = 0.04f;
    constexpr aero_rl::Scalar kUwz = 0.02f;
    for (std::size_t z = 0; z < cfg.nz; ++z) {
        for (std::size_t x = 0; x < cfg.nx; ++x) {
            mask[(z * cfg.ny + 0) * cfg.nx + x] = 1;
            const std::size_t idx_top = (z * cfg.ny + (cfg.ny - 1)) * cfg.nx + x;
            mask[idx_top] = 1;
            top_idx.push_back(idx_top);
            top_ux.push_back(kUwx);
            top_uy.push_back(0.0f);
            top_uz.push_back(kUwz);
        }
    }
    solver->set_obstacle_mask(mask.data(), mask.size());
    solver->reset();
    solver->set_wall_velocity_cells(
        top_idx.data(), top_ux.data(), top_uy.data(), top_uz.data(), top_idx.size());
    solver->step(3000);
    AERO_CHECK(!solver->is_diverged());

    const auto ux = solver->velocity_x();
    const auto uy = solver->velocity_y();
    const auto uz = solver->velocity_z();
    const double height = static_cast<double>(cfg.ny - 2);
    double max_err_x = 0.0;
    double max_err_z = 0.0;
    for (std::size_t z = 0; z < cfg.nz; ++z) {
        for (std::size_t y = 1; y < cfg.ny - 1; ++y) {
            const double frac = (static_cast<double>(y) - 0.5) / height;
            for (std::size_t x = 0; x < cfg.nx; ++x) {
                const std::size_t i = (z * cfg.ny + y) * cfg.nx + x;
                max_err_x = std::max(max_err_x, std::abs(ux.data[i] - kUwx * frac));
                max_err_z = std::max(max_err_z, std::abs(uz.data[i] - kUwz * frac));
                AERO_CHECK(std::abs(uy.data[i]) < 1e-5f);
            }
        }
    }
    const auto f_tot = solver->compute_forces();
    std::cout << "[3D Couette " << backend << "] max_err=(" << max_err_x << ", " << max_err_z
              << "), net_F=(" << f_tot.fx << ", " << f_tot.fz << ")\n";
    AERO_CHECK(max_err_x < 2e-4 && max_err_z < 2e-4);
    AERO_CHECK(std::abs(f_tot.fx) < 1e-4 && std::abs(f_tot.fz) < 1e-4);

    // 3D single moving plate impulse-momentum theorem over 40 steps.
    std::vector<std::uint8_t> plate_mask(cfg.nx * cfg.ny * cfg.nz, 0);
    for (const std::size_t idx : top_idx) {
        plate_mask[idx] = 1;
    }
    solver->set_obstacle_mask(plate_mask.data(), plate_mask.size());
    solver->reset();
    solver->set_wall_velocity_cells(
        top_idx.data(), top_ux.data(), top_uy.data(), top_uz.data(), top_idx.size());

    double imp_x = 0.0;
    double imp_z = 0.0;
    for (int t = 1; t <= 40; ++t) {
        solver->step(1);
        const auto f = solver->compute_forces();
        imp_x += -f.fx;
        imp_z += -f.fz;
    }
    double px = 0.0;
    double pz = 0.0;
    const auto r = solver->density();
    const auto vx = solver->velocity_x();
    const auto vz = solver->velocity_z();
    for (std::size_t i = 0; i < r.size(); ++i) {
        if (plate_mask[i] == 0) {
            px += static_cast<double>(r.data[i]) * static_cast<double>(vx.data[i]);
            pz += static_cast<double>(r.data[i]) * static_cast<double>(vz.data[i]);
        }
    }
    AERO_CHECK(px > 1.0 && std::abs(imp_x - px) / std::abs(px) < 1e-4);
    AERO_CHECK(pz > 0.5 && std::abs(imp_z - pz) / std::abs(pz) < 1e-4);
    return 0;
}

int verify_magnus_2d(std::string_view backend) {
    aero_rl::SolverConfig cfg;
    cfg.nx = 128;
    cfg.ny = 64;
    cfg.nu = 0.015f;
    cfg.u_inlet = 0.05f;
    cfg.boundary = aero_rl::BoundaryCondition::ChannelFreeSlip;

    constexpr double kCx = 36.0;
    constexpr double kCy = 31.5;
    constexpr double kRadius = 6.0;
    const auto mask = aero_rl::test::make_cylinder_mask(cfg.nx, cfg.ny, kCx, kCy, kRadius);

    auto run_spin = [&](double omega) {
        auto solver = aero_rl::create_solver(backend, cfg);
        solver->set_obstacle_mask(mask.data(), mask.size());
        solver->reset();
        std::vector<std::size_t> idx;
        std::vector<aero_rl::Scalar> ux, uy;
        for (std::size_t y = 0; y < cfg.ny; ++y) {
            for (std::size_t x = 0; x < cfg.nx; ++x) {
                const std::size_t i = y * cfg.nx + x;
                if (mask[i] != 0) {
                    const double dx = static_cast<double>(x) - kCx;
                    const double dy = static_cast<double>(y) - kCy;
                    idx.push_back(i);
                    ux.push_back(static_cast<aero_rl::Scalar>(-omega * dy));
                    uy.push_back(static_cast<aero_rl::Scalar>(omega * dx));
                }
            }
        }
        solver->set_wall_velocity_cells(idx.data(), ux.data(), uy.data(), nullptr, idx.size());
        return solver->step_and_sample_forces(500, 150, 5);
    };

    const auto ccw = run_spin(+0.012);
    const auto cw = run_spin(-0.012);
    AERO_CHECK(!ccw.diverged && !cw.diverged);
    std::cout << "[2D Magnus " << backend << "] CCW=(Fx=" << ccw.fx_mean << ", Fy=" << ccw.fy_mean
              << "), CW=(Fx=" << cw.fx_mean << ", Fy=" << cw.fy_mean << ")\n";
    // Kutta-Joukowski in +x freestream: CCW (+omega) -> Fy < 0; CW (-omega) -> Fy > 0.
    AERO_CHECK(ccw.fx_mean > 0.0 && cw.fx_mean > 0.0);
    AERO_CHECK(ccw.fy_mean < -0.02 * ccw.fx_mean);
    AERO_CHECK(cw.fy_mean > 0.02 * cw.fx_mean);
    AERO_CHECK(std::abs(ccw.fy_mean + cw.fy_mean) / std::abs(ccw.fy_mean) < 1e-3);
    AERO_CHECK(std::abs(ccw.fx_mean - cw.fx_mean) / std::abs(ccw.fx_mean) < 1e-3);
    return 0;
}

int verify_znmf_synthetic_jets(std::string_view backend) {
    // 2D ClosedBox symmetric blowing (+y on top slot) & suction (+y on bottom slot) -> exact ZNMF.
    {
        aero_rl::SolverConfig cfg;
        cfg.nx = 48;
        cfg.ny = 32;
        cfg.nu = 0.03f;
        cfg.u_inlet = 0.0f;
        cfg.boundary = aero_rl::BoundaryCondition::ClosedBox;
        const auto mask = aero_rl::test::make_cylinder_mask(48, 32, 23.5, 15.5, 5.0);

        auto solver = aero_rl::create_solver(backend, cfg);
        solver->set_obstacle_mask(mask.data(), mask.size());
        solver->reset();
        std::vector<std::size_t> idx;
        std::vector<aero_rl::Scalar> ux, uy;
        for (std::size_t y = 0; y < cfg.ny; ++y) {
            for (std::size_t x = 0; x < cfg.nx; ++x) {
                const std::size_t i = y * cfg.nx + x;
                if (mask[i] != 0 && std::abs(static_cast<double>(y) - 15.5) > 3.5) {
                    idx.push_back(i);
                    ux.push_back(0.0f);
                    uy.push_back(0.05f);
                }
            }
        }
        AERO_CHECK(idx.size() >= 4 && idx.size() % 2 == 0);
        const double m0 = solver->total_mass();
        solver->set_wall_velocity_cells(idx.data(), ux.data(), uy.data(), nullptr, idx.size());
        const auto st = solver->step_and_sample_forces(200, 60, 3);
        AERO_CHECK(!st.diverged && !solver->is_diverged());
        const double rel_mass = std::abs(solver->total_mass() - m0) / m0;
        float umax = 0.0f;
        const auto vx = solver->velocity_x();
        const auto vy = solver->velocity_y();
        for (std::size_t i = 0; i < vx.size(); ++i) {
            umax = std::max(umax, std::hypot(vx.data[i], vy.data[i]));
        }
        std::cout << "[2D ZNMF " << backend << "] rel_mass=" << rel_mass
                  << ", umax=" << umax << ", Fy=" << st.fy_mean << '\n';
        AERO_CHECK(rel_mass < 1e-5);
        AERO_CHECK(umax > 0.01f);
        AERO_CHECK(std::abs(st.fy_mean) > 1e-4);
    }

    // 3D ClosedBox symmetric blowing/suction sphere poles -> exact ZNMF.
    {
        aero_rl::SolverConfig cfg;
        cfg.nx = 32;
        cfg.ny = 24;
        cfg.nz = 24;
        cfg.nu = 0.03f;
        cfg.u_inlet = 0.0f;
        cfg.boundary = aero_rl::BoundaryCondition::ClosedBox;
        const auto mask = aero_rl::test::make_sphere_mask(32, 24, 24, 15.5, 11.5, 11.5, 4.0);

        auto solver = aero_rl::create_solver(backend, cfg);
        solver->set_obstacle_mask(mask.data(), mask.size());
        solver->reset();
        std::vector<std::size_t> idx;
        std::vector<aero_rl::Scalar> ux, uy, uz;
        for (std::size_t z = 0; z < cfg.nz; ++z) {
            for (std::size_t y = 0; y < cfg.ny; ++y) {
                for (std::size_t x = 0; x < cfg.nx; ++x) {
                    const std::size_t i = (z * cfg.ny + y) * cfg.nx + x;
                    if (mask[i] != 0 && std::abs(static_cast<double>(y) - 11.5) > 2.8) {
                        idx.push_back(i);
                        ux.push_back(0.0f);
                        uy.push_back(0.05f);
                        uz.push_back(0.0f);
                    }
                }
            }
        }
        AERO_CHECK(idx.size() >= 8 && idx.size() % 2 == 0);
        const double m0 = solver->total_mass();
        solver->set_wall_velocity_cells(idx.data(), ux.data(), uy.data(), uz.data(), idx.size());
        const auto st = solver->step_and_sample_forces(140, 40, 4);
        AERO_CHECK(!st.diverged && !solver->is_diverged());
        const double rel_mass = std::abs(solver->total_mass() - m0) / m0;
        float umax = 0.0f;
        const auto vx = solver->velocity_x();
        const auto vy = solver->velocity_y();
        const auto vz = solver->velocity_z();
        for (std::size_t i = 0; i < vx.size(); ++i) {
            umax = std::max(umax, std::sqrt(vx.data[i] * vx.data[i] +
                                            vy.data[i] * vy.data[i] + vz.data[i] * vz.data[i]));
        }
        std::cout << "[3D ZNMF " << backend << "] rel_mass=" << rel_mass
                  << ", umax=" << umax << ", Fy=" << st.fy_mean << '\n';
        AERO_CHECK(rel_mass < 1e-5);
        AERO_CHECK(umax > 0.01f);
        AERO_CHECK(std::abs(st.fy_mean) > 1e-4);
    }
    return 0;
}

} // namespace

int main() {
    for (const auto backend : aero_rl::available_backends()) {
        if (verify_couette_2d(backend) != 0) return 1;
        if (verify_couette_3d(backend) != 0) return 1;
        if (verify_magnus_2d(backend) != 0) return 1;
        if (verify_znmf_synthetic_jets(backend) != 0) return 1;
    }
    return 0;
}
