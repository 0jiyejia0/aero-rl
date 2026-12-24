#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "core/batched_solver_interface.hpp"
#include "core/solver_interface.hpp"

using aero_rl::BoundaryCondition;
using aero_rl::CollisionModel;
using aero_rl::create_batched_solver;
using aero_rl::create_solver;
using aero_rl::FieldView;
using aero_rl::ForceResult;
using aero_rl::ForceStats;
using aero_rl::OutletModel;
using aero_rl::Scalar;
using aero_rl::SolverConfig;
using aero_rl::SubgridModel;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        ++g_failures;
    }
}

double max_abs_diff(const FieldView& a, const FieldView& b) {
    const std::size_t n = a.size();
    double max_d = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        max_d = std::max(max_d, std::abs(static_cast<double>(a.data[i]) -
                                         static_cast<double>(b.data[i])));
    }
    return max_d;
}

double max_field_parity_2d(const aero_rl::ISolver& a, const aero_rl::ISolver& b) {
    return std::max({
        max_abs_diff(a.density(), b.density()),
        max_abs_diff(a.velocity_x(), b.velocity_x()),
        max_abs_diff(a.velocity_y(), b.velocity_y()),
    });
}

double max_field_parity_3d(const aero_rl::ISolver& a, const aero_rl::ISolver& b) {
    return std::max({
        max_abs_diff(a.density(), b.density()),
        max_abs_diff(a.velocity_x(), b.velocity_x()),
        max_abs_diff(a.velocity_y(), b.velocity_y()),
        max_abs_diff(a.velocity_z(), b.velocity_z()),
    });
}

std::vector<std::uint8_t> make_cyl_mask_2d(
    std::size_t nx, std::size_t ny, double cx, double cy, double r) {
    std::vector<std::uint8_t> mask(nx * ny, 0);
    for (std::size_t y = 0; y < ny; ++y) {
        for (std::size_t x = 0; x < nx; ++x) {
            const double dx = static_cast<double>(x) - cx;
            const double dy = static_cast<double>(y) - cy;
            if (dx * dx + dy * dy <= r * r) {
                mask[y * nx + x] = 1;
            }
        }
    }
    return mask;
}

std::vector<std::uint8_t> make_sphere_mask_3d(
    std::size_t nx, std::size_t ny, std::size_t nz,
    double cx, double cy, double cz, double r) {
    std::vector<std::uint8_t> mask(nx * ny * nz, 0);
    for (std::size_t z = 0; z < nz; ++z) {
        for (std::size_t y = 0; y < ny; ++y) {
            for (std::size_t x = 0; x < nx; ++x) {
                const double dx = static_cast<double>(x) - cx;
                const double dy = static_cast<double>(y) - cy;
                const double dz = static_cast<double>(z) - cz;
                if (dx * dx + dy * dy + dz * dz <= r * r) {
                    mask[(z * ny + y) * nx + x] = 1;
                }
            }
        }
    }
    return mask;
}

void build_curved_links_2d(
    const std::vector<std::uint8_t>& mask, std::size_t nx, std::size_t ny,
    std::vector<std::size_t>& cells, std::vector<std::uint8_t>& dirs, std::vector<Scalar>& qs) {
    constexpr int kCx[9] = {0, 1, 0, -1, 0, 1, -1, -1, 1};
    constexpr int kCy[9] = {0, 0, 1, 0, -1, 1, 1, -1, -1};
    cells.clear();
    dirs.clear();
    qs.clear();
    for (std::size_t y = 1; y + 1 < ny; ++y) {
        for (std::size_t x = 1; x + 1 < nx; ++x) {
            const std::size_t idx = y * nx + x;
            if (mask[idx] != 0) continue;
            for (int d = 1; d < 9; ++d) {
                const std::size_t nb = (y + kCy[d]) * nx + (x + kCx[d]);
                if (mask[nb] != 0) {
                    cells.push_back(idx);
                    dirs.push_back(static_cast<std::uint8_t>(d));
                    qs.push_back(((x + y + static_cast<std::size_t>(d)) % 2 == 0) ? 0.35f : 0.72f);
                }
            }
        }
    }
}

void build_curved_links_3d(
    const std::vector<std::uint8_t>& mask, std::size_t nx, std::size_t ny, std::size_t nz,
    std::vector<std::size_t>& cells, std::vector<std::uint8_t>& dirs, std::vector<Scalar>& qs) {
    constexpr int kCx[19] = {0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0};
    constexpr int kCy[19] = {0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1};
    constexpr int kCz[19] = {0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1};
    cells.clear();
    dirs.clear();
    qs.clear();
    for (std::size_t z = 1; z + 1 < nz; ++z) {
        for (std::size_t y = 1; y + 1 < ny; ++y) {
            for (std::size_t x = 1; x + 1 < nx; ++x) {
                const std::size_t idx = (z * ny + y) * nx + x;
                if (mask[idx] != 0) continue;
                for (int d = 1; d < 19; ++d) {
                    const std::size_t nb = ((z + kCz[d]) * ny + (y + kCy[d])) * nx + (x + kCx[d]);
                    if (mask[nb] != 0) {
                        cells.push_back(idx);
                        dirs.push_back(static_cast<std::uint8_t>(d));
                        qs.push_back(((x + y + z + static_cast<std::size_t>(d)) % 2 == 0) ? 0.32f : 0.78f);
                    }
                }
            }
        }
    }
}

void test_config_validation() {
    auto expect_invalid = [](const SolverConfig& cfg, const char* msg) {
        bool threw = false;
        try {
            (void)create_solver("cpu", cfg);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, msg);
    };

    {
        SolverConfig c;
        c.outlet_sigma = -0.05f;
        expect_invalid(c, "negative outlet_sigma rejected");
    }
    {
        SolverConfig c;
        c.outlet_sigma = std::numeric_limits<Scalar>::quiet_NaN();
        expect_invalid(c, "NaN outlet_sigma rejected");
    }
    {
        SolverConfig c;
        c.outlet_sigma = std::numeric_limits<Scalar>::infinity();
        expect_invalid(c, "Inf outlet_sigma rejected");
    }
    {
        SolverConfig c;
        c.hrr_sigma = -0.01f;
        expect_invalid(c, "negative hrr_sigma rejected");
    }
    {
        SolverConfig c;
        c.hrr_sigma = 1.05f;
        expect_invalid(c, "hrr_sigma > 1 rejected");
    }
    {
        SolverConfig c;
        c.hrr_sigma = std::numeric_limits<Scalar>::quiet_NaN();
        expect_invalid(c, "NaN hrr_sigma rejected");
    }
    // Non-channel boundary ignores custom outlet cleanly.
    {
        SolverConfig c;
        c.nx = 24;
        c.ny = 16;
        c.boundary = BoundaryCondition::Periodic;
        c.outlet = OutletModel::NSCBC;
        auto s = create_solver("cpu", c);
        const double m0 = s->total_mass();
        s->step(30);
        check(!s->is_diverged(), "Periodic with NSCBC setting stays healthy");
        check(std::abs(s->total_mass() - m0) / m0 < 1e-6, "Periodic mass conserved");
    }
}

void test_uniform_fixed_point(std::string_view backend) {
    for (const BoundaryCondition bc :
         {BoundaryCondition::ChannelFreeSlip, BoundaryCondition::ChannelMovingGround}) {
        for (const OutletModel om : {OutletModel::NSCBC, OutletModel::Convective}) {
            // 2D
            SolverConfig c2;
            c2.nx = 40;
            c2.ny = 16;
            c2.nu = 0.03f;
            c2.u_inlet = 0.06f;
            c2.boundary = bc;
            c2.outlet = om;
            auto s2 = create_solver(backend, c2);
            s2->step(80);
            check(!s2->is_diverged(), "2D uniform flow healthy");
            double err2 = 0.0;
            const auto r2 = s2->density();
            const auto u2 = s2->velocity_x();
            const auto v2 = s2->velocity_y();
            for (std::size_t i = 0; i < r2.size(); ++i) {
                err2 = std::max(err2, static_cast<double>(std::abs(r2.data[i] - c2.rho0)));
                err2 = std::max(err2, static_cast<double>(std::abs(u2.data[i] - c2.u_inlet)));
                err2 = std::max(err2, static_cast<double>(std::abs(v2.data[i])));
            }
            check(err2 < 1e-6, "2D uniform flow exact fixed point (< 1e-6)");

            // 3D
            SolverConfig c3 = c2;
            c3.nx = 28;
            c3.ny = 10;
            c3.nz = 10;
            auto s3 = create_solver(backend, c3);
            s3->step(60);
            check(!s3->is_diverged(), "3D uniform flow healthy");
            double err3 = 0.0;
            const auto r3 = s3->density();
            const auto ux3 = s3->velocity_x();
            const auto uy3 = s3->velocity_y();
            const auto uz3 = s3->velocity_z();
            for (std::size_t i = 0; i < r3.size(); ++i) {
                err3 = std::max(err3, static_cast<double>(std::abs(r3.data[i] - c3.rho0)));
                err3 = std::max(err3, static_cast<double>(std::abs(ux3.data[i] - c3.u_inlet)));
                err3 = std::max(err3, static_cast<double>(std::abs(uy3.data[i])));
                err3 = std::max(err3, static_cast<double>(std::abs(uz3.data[i])));
            }
            check(err3 < 1e-6, "3D uniform flow exact fixed point (< 1e-6)");
        }
    }
}

// Measure acoustic wave energy reflected from east outlet (x = nx - 1) by comparing against
// an identical piston wave in a long (2.5x) reflection-free reference channel.
void test_acoustic_pulse_reflection_2d(std::string_view backend) {
    constexpr std::size_t nx = 96;
    constexpr std::size_t nx_ref = 256;
    constexpr std::size_t ny = 12;
    constexpr std::size_t pulse_steps = 24;
    constexpr std::size_t meas_x0 = 40;
    constexpr std::size_t meas_x1 = nx - 2;
    constexpr std::size_t t_inc = 135;   // Wave centered inside [40, 94] before hitting east wall
    constexpr std::size_t t_refl = 210;  // After wave has passed x=95 and reflection returned to [40, 94]

    auto run_wave = [&](std::size_t dom_nx, OutletModel outlet, std::size_t target_t) {
        SolverConfig cfg;
        cfg.nx = dom_nx;
        cfg.ny = ny;
        cfg.nu = 0.02f;
        cfg.u_inlet = 0.0f;
        cfg.collision = CollisionModel::TRT;
        cfg.boundary = BoundaryCondition::ChannelFreeSlip;
        cfg.outlet = outlet;
        cfg.outlet_sigma = 0.25f;
        auto solver = create_solver(backend, cfg);

        std::vector<std::uint8_t> mask(dom_nx * ny, 0);
        std::vector<std::size_t> wall_idx;
        for (std::size_t y = 0; y < ny; ++y) {
            const std::size_t idx = y * dom_nx + 2;
            mask[idx] = 1;
            wall_idx.push_back(idx);
        }
        solver->set_obstacle_mask(mask.data(), mask.size());
        solver->reset();

        std::vector<Scalar> wux(wall_idx.size(), 0.0f);
        const std::vector<Scalar> wuy(wall_idx.size(), 0.0f);
        constexpr double kPi = 3.14159265358979323846;
        for (std::size_t t = 0; t < pulse_steps; ++t) {
            const double s = std::sin(kPi * (static_cast<double>(t) + 0.5) / static_cast<double>(pulse_steps));
            const Scalar amp = static_cast<Scalar>(0.025 * s * s);
            std::fill(wux.begin(), wux.end(), amp);
            solver->set_wall_velocity_cells(wall_idx.data(), wux.data(), wuy.data(), nullptr, wall_idx.size());
            solver->step(1);
        }
        solver->clear_wall_velocities();
        solver->step(target_t - pulse_steps);
        return solver;
    };

    auto ref_inc = run_wave(nx_ref, OutletModel::ZouHePressure, t_inc);
    auto ref_after = run_wave(nx_ref, OutletModel::ZouHePressure, t_refl);
    auto s_zouhe = run_wave(nx, OutletModel::ZouHePressure, t_refl);
    auto s_nscbc = run_wave(nx, OutletModel::NSCBC, t_refl);
    auto s_conv = run_wave(nx, OutletModel::Convective, t_refl);

    constexpr double kCs2 = 1.0 / 3.0;
    auto wave_energy_diff = [&](const aero_rl::ISolver& a, const aero_rl::ISolver& ref,
                                std::size_t a_nx, std::size_t r_nx, bool vs_quiescent) {
        const auto ra = a.density();
        const auto ua = a.velocity_x();
        const auto va = a.velocity_y();
        const auto rr = ref.density();
        const auto ur = ref.velocity_x();
        const auto vr = ref.velocity_y();
        double e = 0.0;
        for (std::size_t y = 0; y < ny; ++y) {
            for (std::size_t x = meas_x0; x <= meas_x1; ++x) {
                const std::size_t ia = y * a_nx + x;
                const std::size_t ir = y * r_nx + x;
                const double dr = vs_quiescent ? (ra.data[ia] - 1.0) : (ra.data[ia] - rr.data[ir]);
                const double du = vs_quiescent ? ua.data[ia] : (ua.data[ia] - ur.data[ir]);
                const double dv = vs_quiescent ? va.data[ia] : (va.data[ia] - vr.data[ir]);
                e += kCs2 * dr * dr + du * du + dv * dv;
            }
        }
        return e;
    };

    const double e_inc = wave_energy_diff(*ref_inc, *ref_inc, nx_ref, nx_ref, /*vs_quiescent=*/true);
    const double e_zouhe = wave_energy_diff(*s_zouhe, *ref_after, nx, nx_ref, false);
    const double e_nscbc = wave_energy_diff(*s_nscbc, *ref_after, nx, nx_ref, false);
    const double e_conv = wave_energy_diff(*s_conv, *ref_after, nx, nx_ref, false);
    const double ratio = e_zouhe / std::max(e_nscbc, 1e-30);
    const double amp_nscbc = std::sqrt(e_nscbc / std::max(e_inc, 1e-30));

    std::cout << "[2D acoustic " << backend << "] E_inc=" << e_inc
              << " E_zouhe=" << e_zouhe << " E_conv=" << e_conv
              << " E_nscbc=" << e_nscbc << " ratio=" << ratio
              << "x amp_nscbc=" << (100.0 * amp_nscbc) << "%\n";
    check(e_inc > 1e-4, "2D acoustic incident pulse non-trivial");
    check(ratio > 15.0, "2D NSCBC cuts reflected energy by > 15x vs ZouHe");
    check(amp_nscbc < 0.10, "2D NSCBC reflection amplitude < 10%");
    check(!s_conv->is_diverged() && e_conv < e_zouhe, "2D Convective reduces reflection vs ZouHe");
}

void test_acoustic_pulse_reflection_3d(std::string_view backend) {
    constexpr std::size_t nx = 80;
    constexpr std::size_t nx_ref = 200;
    constexpr std::size_t ny = 8;
    constexpr std::size_t nz = 8;
    constexpr std::size_t pulse_steps = 20;
    constexpr std::size_t meas_x0 = 32;
    constexpr std::size_t meas_x1 = nx - 2;
    constexpr std::size_t t_inc = 105;
    constexpr std::size_t t_refl = 175;

    auto run_wave = [&](std::size_t dom_nx, OutletModel outlet, std::size_t target_t) {
        SolverConfig cfg;
        cfg.nx = dom_nx;
        cfg.ny = ny;
        cfg.nz = nz;
        cfg.nu = 0.02f;
        cfg.u_inlet = 0.0f;
        cfg.collision = CollisionModel::TRT;
        cfg.boundary = BoundaryCondition::ChannelFreeSlip;
        cfg.outlet = outlet;
        cfg.outlet_sigma = 0.25f;
        auto solver = create_solver(backend, cfg);

        std::vector<std::uint8_t> mask(dom_nx * ny * nz, 0);
        std::vector<std::size_t> wall_idx;
        for (std::size_t z = 0; z < nz; ++z) {
            for (std::size_t y = 0; y < ny; ++y) {
                const std::size_t idx = (z * ny + y) * dom_nx + 2;
                mask[idx] = 1;
                wall_idx.push_back(idx);
            }
        }
        solver->set_obstacle_mask(mask.data(), mask.size());
        solver->reset();

        std::vector<Scalar> wux(wall_idx.size(), 0.0f);
        const std::vector<Scalar> wuy(wall_idx.size(), 0.0f);
        const std::vector<Scalar> wuz(wall_idx.size(), 0.0f);
        constexpr double kPi = 3.14159265358979323846;
        for (std::size_t t = 0; t < pulse_steps; ++t) {
            const double s = std::sin(kPi * (static_cast<double>(t) + 0.5) / static_cast<double>(pulse_steps));
            const Scalar amp = static_cast<Scalar>(0.025 * s * s);
            std::fill(wux.begin(), wux.end(), amp);
            solver->set_wall_velocity_cells(
                wall_idx.data(), wux.data(), wuy.data(), wuz.data(), wall_idx.size());
            solver->step(1);
        }
        solver->clear_wall_velocities();
        solver->step(target_t - pulse_steps);
        return solver;
    };

    auto ref_inc = run_wave(nx_ref, OutletModel::ZouHePressure, t_inc);
    auto ref_after = run_wave(nx_ref, OutletModel::ZouHePressure, t_refl);
    auto s_zouhe = run_wave(nx, OutletModel::ZouHePressure, t_refl);
    auto s_nscbc = run_wave(nx, OutletModel::NSCBC, t_refl);
    auto s_conv = run_wave(nx, OutletModel::Convective, t_refl);

    constexpr double kCs2 = 1.0 / 3.0;
    auto energy_3d = [&](const aero_rl::ISolver& a, const aero_rl::ISolver& ref,
                         std::size_t a_nx, std::size_t r_nx, bool vs_quiescent) {
        const auto ra = a.density();
        const auto uxa = a.velocity_x();
        const auto uya = a.velocity_y();
        const auto uza = a.velocity_z();
        const auto rr = ref.density();
        const auto uxr = ref.velocity_x();
        const auto uyr = ref.velocity_y();
        const auto uzr = ref.velocity_z();
        double e = 0.0;
        for (std::size_t z = 0; z < nz; ++z) {
            for (std::size_t y = 0; y < ny; ++y) {
                for (std::size_t x = meas_x0; x <= meas_x1; ++x) {
                    const std::size_t ia = (z * ny + y) * a_nx + x;
                    const std::size_t ir = (z * ny + y) * r_nx + x;
                    const double dr = vs_quiescent ? (ra.data[ia] - 1.0) : (ra.data[ia] - rr.data[ir]);
                    const double dux = vs_quiescent ? uxa.data[ia] : (uxa.data[ia] - uxr.data[ir]);
                    const double duy = vs_quiescent ? uya.data[ia] : (uya.data[ia] - uyr.data[ir]);
                    const double duz = vs_quiescent ? uza.data[ia] : (uza.data[ia] - uzr.data[ir]);
                    e += kCs2 * dr * dr + dux * dux + duy * duy + duz * duz;
                }
            }
        }
        return e;
    };

    const double e_inc = energy_3d(*ref_inc, *ref_inc, nx_ref, nx_ref, true);
    const double e_zouhe = energy_3d(*s_zouhe, *ref_after, nx, nx_ref, false);
    const double e_nscbc = energy_3d(*s_nscbc, *ref_after, nx, nx_ref, false);
    const double e_conv = energy_3d(*s_conv, *ref_after, nx, nx_ref, false);
    const double ratio = e_zouhe / std::max(e_nscbc, 1e-30);
    const double amp_nscbc = std::sqrt(e_nscbc / std::max(e_inc, 1e-30));

    std::cout << "[3D acoustic " << backend << "] E_inc=" << e_inc
              << " E_zouhe=" << e_zouhe << " E_conv=" << e_conv
              << " E_nscbc=" << e_nscbc << " ratio=" << ratio
              << "x amp_nscbc=" << (100.0 * amp_nscbc) << "%\n";
    check(e_inc > 1e-4, "3D acoustic incident pulse non-trivial");
    check(ratio > 15.0, "3D NSCBC cuts reflected energy by > 15x vs ZouHe");
    check(amp_nscbc < 0.10, "3D NSCBC reflection amplitude < 10%");
    check(!s_conv->is_diverged() && e_conv < e_zouhe, "3D Convective reduces reflection vs ZouHe");
}

void test_vreman_zero_wall_viscosity(std::string_view backend) {
    // 1) 2D Couette flow (exact linear profile u(y) = U_w * (y - 0.5) / H between solid plates y=0, y=ny-1)
    {
        constexpr std::size_t nx = 8;
        constexpr std::size_t ny = 12; // H = 10 fluid cells -> fast viscous convergence
        constexpr Scalar u_wall = 0.06f;
        std::vector<std::uint8_t> mask(nx * ny, 0);
        std::vector<std::size_t> top_idx;
        for (std::size_t x = 0; x < nx; ++x) {
            mask[x] = 1;                  // bottom stationary wall y = 0
            mask[(ny - 1) * nx + x] = 1;  // top moving wall y = ny - 1
            top_idx.push_back((ny - 1) * nx + x);
        }
        const std::vector<Scalar> wux(top_idx.size(), u_wall);
        const std::vector<Scalar> wuy(top_idx.size(), 0.0f);

        auto make_couette = [&](Scalar cs, SubgridModel sg) {
            SolverConfig cfg;
            cfg.nx = nx;
            cfg.ny = ny;
            cfg.nu = 0.04f;
            cfg.u_inlet = 0.0f;
            cfg.collision = CollisionModel::TRT;
            cfg.boundary = BoundaryCondition::Periodic;
            cfg.smagorinsky_cs = cs;
            cfg.subgrid = sg;
            auto s = create_solver(backend, cfg);
            s->set_obstacle_mask(mask.data(), mask.size());
            s->reset();
            s->set_wall_velocity_cells(top_idx.data(), wux.data(), wuy.data(), nullptr, top_idx.size());
            return s;
        };

        auto s_lam = make_couette(0.0f, SubgridModel::Smagorinsky);
        auto s_smag = make_couette(0.18f, SubgridModel::Smagorinsky);
        auto s_vrem = make_couette(0.18f, SubgridModel::Vreman);

        // Transient check (t=180): static Smagorinsky adds spurious turbulent diffusivity, Vreman == 0.
        s_lam->step(180);
        s_smag->step(180);
        s_vrem->step(180);
        const double trans_vrem = max_abs_diff(s_vrem->velocity_x(), s_lam->velocity_x());
        const double trans_smag = max_abs_diff(s_smag->velocity_x(), s_lam->velocity_x());

        // Steady-state check (t=3000, exp(-pi^2*nu*t/H^2) < 1e-5): exact linear Couette profile.
        s_lam->step(2820);
        s_smag->step(2820);
        s_vrem->step(2820);
        const double diff_vrem_lam = max_abs_diff(s_vrem->velocity_x(), s_lam->velocity_x());

        const auto ux_v = s_vrem->velocity_x();
        const double h = static_cast<double>(ny - 2);
        double max_analytic_err = 0.0;
        for (std::size_t y = 1; y + 1 < ny; ++y) {
            const double y_rel = (static_cast<double>(y) - 0.5) / h;
            const double u_exact = static_cast<double>(u_wall) * y_rel;
            max_analytic_err = std::max(
                max_analytic_err, std::abs(static_cast<double>(ux_v.data[y * nx + nx / 2]) - u_exact));
        }

        std::cout << "[2D Couette " << backend << "] trans(Vrem/Smag)=" << trans_vrem << "/" << trans_smag
                  << " steady_diff(Vrem,Lam)=" << diff_vrem_lam
                  << " analytic_err=" << max_analytic_err << "\n";
        check(trans_vrem < 1e-6 && diff_vrem_lam < 1e-6, "2D Couette: Vreman matches laminar Cs=0 (< 1e-6)");
        check(max_analytic_err < 1e-4, "2D Couette: Vreman analytic error < 1e-4");
        check(trans_smag > 1e-4, "2D Couette: static Smagorinsky adds spurious viscosity");
    }

    // 2) 2D Poiseuille channel flow (ChannelNoSlip, Cs=0.18, Re=80): Smagorinsky blunts parabola &
    //    inflates pressure drop (~+8%), while Vreman matches exact laminar solution (nu_t == 0).
    {
        constexpr std::size_t nx = 140;
        constexpr std::size_t ny = 12;
        constexpr Scalar nu = 0.0045f;
        auto run_pois_2d = [&](Scalar cs, SubgridModel sg) {
            SolverConfig cfg;
            cfg.nx = nx;
            cfg.ny = ny;
            cfg.nu = nu;
            cfg.u_inlet = 0.03f;
            cfg.collision = CollisionModel::TRT;
            cfg.trt_magic = 3.0f / 16.0f; // Exact half-way bounce-back wall location
            cfg.boundary = BoundaryCondition::ChannelNoSlip;
            cfg.outlet = OutletModel::NSCBC;
            cfg.smagorinsky_cs = cs;
            cfg.subgrid = sg;
            auto s = create_solver(backend, cfg);
            s->step(6000);
            return s;
        };

        auto s_lam = run_pois_2d(0.0f, SubgridModel::Smagorinsky);
        auto s_smag = run_pois_2d(0.18f, SubgridModel::Smagorinsky);
        auto s_vrem = run_pois_2d(0.18f, SubgridModel::Vreman);

        const auto ux_l = s_lam->velocity_x();
        const auto ux_s = s_smag->velocity_x();
        const auto ux_v = s_vrem->velocity_x();
        const auto r_l = s_lam->density();
        const auto r_s = s_smag->density();
        const auto r_v = s_vrem->density();
        const std::size_t x_probe = nx - 16;
        double u_bar_v = 0.0;
        double u_bar_s = 0.0;
        for (std::size_t y = 0; y < ny; ++y) {
            u_bar_v += static_cast<double>(ux_v.data[y * nx + x_probe]);
            u_bar_s += static_cast<double>(ux_s.data[y * nx + x_probe]);
        }
        u_bar_v /= static_cast<double>(ny);
        u_bar_s /= static_cast<double>(ny);

        // Exact discrete midpoint mean of eta*(1-eta) at eta=(y+0.5)/H is 1/6 + 1/(12*H^2).
        const double h = static_cast<double>(ny);
        const double disc_norm = (1.0 / 6.0) + 1.0 / (12.0 * h * h);
        double err_vrem_vs_lam = 0.0;
        double err_smag_vs_lam = 0.0;
        double err_vrem_analytic = 0.0;
        double err_smag_analytic = 0.0;
        for (std::size_t y = 0; y < ny; ++y) {
            const std::size_t idx = y * nx + x_probe;
            const double eta = (static_cast<double>(y) + 0.5) / h;
            const double shape = eta * (1.0 - eta) / disc_norm;
            const double u_ana_v = u_bar_v * shape;
            const double u_ana_s = u_bar_s * shape;
            err_vrem_vs_lam = std::max(err_vrem_vs_lam, static_cast<double>(std::abs(ux_v.data[idx] - ux_l.data[idx])));
            err_smag_vs_lam = std::max(err_smag_vs_lam, static_cast<double>(std::abs(ux_s.data[idx] - ux_l.data[idx])));
            err_vrem_analytic = std::max(err_vrem_analytic, std::abs(static_cast<double>(ux_v.data[idx]) - u_ana_v));
            err_smag_analytic = std::max(err_smag_analytic, std::abs(static_cast<double>(ux_s.data[idx]) - u_ana_s));
        }

        // Apparent viscosity from developed pressure gradient: -dp/dx = 12 * rho * nu_app * u_bar / H^2.
        const std::size_t x1 = nx - 40;
        const std::size_t x2 = nx - 12;
        auto measure_nu_ratio = [&](const FieldView& rho_f, double u_bar) {
            double r1 = 0.0;
            double r2 = 0.0;
            for (std::size_t y = 0; y < ny; ++y) {
                r1 += static_cast<double>(rho_f.data[y * nx + x1]);
                r2 += static_cast<double>(rho_f.data[y * nx + x2]);
            }
            r1 /= h;
            r2 /= h;
            const double dp_dx = (1.0 / 3.0) * (r1 - r2) / static_cast<double>(x2 - x1);
            const double rho_mid = 0.5 * (r1 + r2);
            const double nu_app = dp_dx * h * h / (12.0 * rho_mid * u_bar);
            return nu_app / static_cast<double>(nu);
        };
        const double nu_ratio_lam = measure_nu_ratio(r_l, u_bar_v);
        const double nu_ratio_vrem = measure_nu_ratio(r_v, u_bar_v);
        const double nu_ratio_smag = measure_nu_ratio(r_s, u_bar_s);

        std::cout << "[2D Poiseuille " << backend << "] vrem_vs_lam=" << err_vrem_vs_lam
                  << " smag_vs_lam=" << err_smag_vs_lam
                  << " vrem_ana=" << err_vrem_analytic
                  << " smag_ana=" << err_smag_analytic
                  << " nu_app/nu(lam/vrem/smag)=" << nu_ratio_lam << "/"
                  << nu_ratio_vrem << "/" << nu_ratio_smag << "\n";
        check(err_vrem_vs_lam < 2e-5, "2D Poiseuille: Vreman matches Cs=0 laminar profile");
        check(err_smag_vs_lam > 10.0 * std::max(err_vrem_vs_lam, 1e-6),
              "2D Poiseuille: Smagorinsky exhibits far larger distortion than Vreman");
        check(err_vrem_analytic < 1e-4 && err_smag_analytic > 4.0 * err_vrem_analytic,
              "2D Poiseuille: Vreman matches analytic parabola (< 1e-4) while Smagorinsky distorts it");
        check(std::abs(nu_ratio_vrem - nu_ratio_lam) < 1e-3 && nu_ratio_smag > nu_ratio_vrem + 0.02,
              "2D Poiseuille: Smagorinsky inflates apparent viscosity (> +2%), Vreman zero overhead");
    }

    // 3) 3D Couette flow (between y=0 and y=ny-1 walls): Vreman exact nu_t == 0, Smagorinsky distorts.
    {
        constexpr std::size_t nx = 6;
        constexpr std::size_t ny = 12; // H = 10 fluid cells
        constexpr std::size_t nz = 6;
        constexpr Scalar u_wall = 0.06f;
        std::vector<std::uint8_t> mask(nx * ny * nz, 0);
        std::vector<std::size_t> top_idx;
        for (std::size_t z = 0; z < nz; ++z) {
            for (std::size_t x = 0; x < nx; ++x) {
                mask[(z * ny + 0) * nx + x] = 1;
                const std::size_t ti = (z * ny + (ny - 1)) * nx + x;
                mask[ti] = 1;
                top_idx.push_back(ti);
            }
        }
        const std::vector<Scalar> wux(top_idx.size(), u_wall);
        const std::vector<Scalar> wuy(top_idx.size(), 0.0f);
        const std::vector<Scalar> wuz(top_idx.size(), 0.0f);

        auto make_couette_3d = [&](Scalar cs, SubgridModel sg) {
            SolverConfig cfg;
            cfg.nx = nx;
            cfg.ny = ny;
            cfg.nz = nz;
            cfg.nu = 0.05f;
            cfg.u_inlet = 0.0f;
            cfg.collision = CollisionModel::TRT;
            cfg.boundary = BoundaryCondition::Periodic;
            cfg.smagorinsky_cs = cs;
            cfg.subgrid = sg;
            auto s = create_solver(backend, cfg);
            s->set_obstacle_mask(mask.data(), mask.size());
            s->reset();
            s->set_wall_velocity_cells(
                top_idx.data(), wux.data(), wuy.data(), wuz.data(), top_idx.size());
            return s;
        };

        auto s_lam = make_couette_3d(0.0f, SubgridModel::Smagorinsky);
        auto s_smag = make_couette_3d(0.18f, SubgridModel::Smagorinsky);
        auto s_vrem = make_couette_3d(0.18f, SubgridModel::Vreman);

        s_lam->step(150);
        s_smag->step(150);
        s_vrem->step(150);
        const double trans_vrem = max_abs_diff(s_vrem->velocity_x(), s_lam->velocity_x());
        const double trans_smag = max_abs_diff(s_smag->velocity_x(), s_lam->velocity_x());

        s_lam->step(2250);
        s_smag->step(2250);
        s_vrem->step(2250);
        const double diff_vrem_lam = max_abs_diff(s_vrem->velocity_x(), s_lam->velocity_x());

        const auto ux_v = s_vrem->velocity_x();
        const double h = static_cast<double>(ny - 2);
        double max_ana = 0.0;
        for (std::size_t y = 1; y + 1 < ny; ++y) {
            const double u_exact = static_cast<double>(u_wall) * (static_cast<double>(y) - 0.5) / h;
            const std::size_t idx = ((nz / 2) * ny + y) * nx + nx / 2;
            max_ana = std::max(max_ana, std::abs(static_cast<double>(ux_v.data[idx]) - u_exact));
        }
        std::cout << "[3D Couette " << backend << "] trans(Vrem/Smag)=" << trans_vrem << "/" << trans_smag
                  << " steady_diff(Vrem,Lam)=" << diff_vrem_lam
                  << " analytic_err=" << max_ana << "\n";
        check(trans_vrem < 1e-6 && diff_vrem_lam < 1e-6, "3D Couette: Vreman matches laminar Cs=0 (< 1e-6)");
        check(max_ana < 1e-4, "3D Couette: Vreman analytic error < 1e-4");
        check(trans_smag > 1e-4, "3D Couette: Smagorinsky adds spurious shear distortion");
    }
}

void test_hrr_equivalence_stability_and_fusion(std::string_view backend) {
    // 1) HRR(sigma=1.0, Smagorinsky) == RR(Smagorinsky) in 2D and 3D.
    {
        SolverConfig c_rr;
        c_rr.nx = 32;
        c_rr.ny = 20;
        c_rr.nu = 0.015f;
        c_rr.u_inlet = 0.06f;
        c_rr.collision = CollisionModel::RR;
        c_rr.smagorinsky_cs = 0.14f;
        c_rr.subgrid = SubgridModel::Smagorinsky;
        c_rr.outlet = OutletModel::NSCBC;

        SolverConfig c_hrr = c_rr;
        c_hrr.collision = CollisionModel::HRR;
        c_hrr.hrr_sigma = 1.0f;

        auto mask = make_cyl_mask_2d(c_rr.nx, c_rr.ny, 10.0, 9.5, 3.2);
        auto s_rr = create_solver(backend, c_rr);
        auto s_hrr = create_solver(backend, c_hrr);
        s_rr->set_obstacle_mask(mask.data(), mask.size());
        s_hrr->set_obstacle_mask(mask.data(), mask.size());
        s_rr->reset();
        s_hrr->reset();
        s_rr->step(35);
        s_hrr->step(35);
        const double diff = max_field_parity_2d(*s_rr, *s_hrr);
        check(diff < 1e-5, "2D HRR(sigma=1.0, Smag) matches RR(Smag) (< 1e-5)");
    }
    {
        SolverConfig c_rr;
        c_rr.nx = 24;
        c_rr.ny = 14;
        c_rr.nz = 14;
        c_rr.nu = 0.015f;
        c_rr.u_inlet = 0.06f;
        c_rr.collision = CollisionModel::RR;
        c_rr.smagorinsky_cs = 0.14f;
        c_rr.subgrid = SubgridModel::Smagorinsky;
        c_rr.outlet = OutletModel::NSCBC;

        SolverConfig c_hrr = c_rr;
        c_hrr.collision = CollisionModel::HRR;
        c_hrr.hrr_sigma = 1.0f;

        auto mask = make_sphere_mask_3d(c_rr.nx, c_rr.ny, c_rr.nz, 8.0, 6.5, 6.5, 2.5);
        auto s_rr = create_solver(backend, c_rr);
        auto s_hrr = create_solver(backend, c_hrr);
        s_rr->set_obstacle_mask(mask.data(), mask.size());
        s_hrr->set_obstacle_mask(mask.data(), mask.size());
        s_rr->reset();
        s_hrr->reset();
        s_rr->step(25);
        s_hrr->step(25);
        const double diff = max_field_parity_3d(*s_rr, *s_hrr);
        check(diff < 1e-5, "3D HRR(sigma=1.0, Smag) matches RR(Smag) (< 1e-5)");
    }

    // 2) High-Re 2D cylinder (Re=1600) & 3D sphere (Re=600) stability with HRR + Vreman + NSCBC.
    {
        SolverConfig cfg;
        cfg.nx = 96;
        cfg.ny = 48;
        cfg.u_inlet = 0.08f;
        cfg.nu = cfg.u_inlet * 12.0f / 1600.0f; // Re = 1600
        cfg.collision = CollisionModel::HRR;
        cfg.hrr_sigma = 0.98f;
        cfg.smagorinsky_cs = 0.16f;
        cfg.subgrid = SubgridModel::Vreman;
        cfg.outlet = OutletModel::NSCBC;
        auto mask = make_cyl_mask_2d(cfg.nx, cfg.ny, 24.0, 23.5, 6.0);
        auto s = create_solver(backend, cfg);
        s->set_obstacle_mask(mask.data(), mask.size());
        s->reset();
        const auto stats = s->step_and_sample_forces(400, 100, 5);
        check(!s->is_diverged() && !stats.diverged, "2D Re=1600 HRR+Vreman+NSCBC stays stable");
        check(stats.fx_mean > 0.0 && std::isfinite(stats.fy_rms), "2D Re=1600 forces positive/finite");
    }
    {
        SolverConfig cfg;
        cfg.nx = 48;
        cfg.ny = 24;
        cfg.nz = 24;
        cfg.u_inlet = 0.08f;
        cfg.nu = cfg.u_inlet * 8.0f / 600.0f; // Re = 600
        cfg.collision = CollisionModel::HRR;
        cfg.hrr_sigma = 0.98f;
        cfg.smagorinsky_cs = 0.16f;
        cfg.subgrid = SubgridModel::Vreman;
        cfg.outlet = OutletModel::NSCBC;
        auto mask = make_sphere_mask_3d(cfg.nx, cfg.ny, cfg.nz, 14.0, 11.5, 11.5, 4.0);
        auto s = create_solver(backend, cfg);
        s->set_obstacle_mask(mask.data(), mask.size());
        s->reset();
        const auto stats = s->step_and_sample_forces(180, 60, 5);
        check(!s->is_diverged() && !stats.diverged, "3D Re=600 HRR+Vreman+NSCBC stays stable");
        check(stats.fx_mean > 0.0 && std::isfinite(stats.fz_rms), "3D Re=600 forces positive/finite");
    }

    // 3) step(1)*N == step(N) and step_and_sample_forces equivalence (2D & 3D, with Bouzidi!).
    auto check_fusion_2d = [&](const SolverConfig& cfg, const char* label) {
        auto mask = make_cyl_mask_2d(cfg.nx, cfg.ny, 11.0, 9.5, 3.2);
        std::vector<std::size_t> c_cells;
        std::vector<std::uint8_t> c_dirs;
        std::vector<Scalar> c_qs;
        build_curved_links_2d(mask, cfg.nx, cfg.ny, c_cells, c_dirs, c_qs);

        auto s1 = create_solver(backend, cfg);
        auto sn = create_solver(backend, cfg);
        for (auto* sp : {s1.get(), sn.get()}) {
            sp->set_obstacle_mask(mask.data(), mask.size());
            sp->set_curved_boundary_links(c_cells.data(), c_dirs.data(), c_qs.data(), c_cells.size());
            sp->reset();
        }
        constexpr std::size_t kTotal = 25;
        constexpr std::size_t kWin = 12;
        constexpr std::size_t kStride = 3;
        double fx_sum = 0.0;
        for (std::size_t t = 1; t <= kTotal; ++t) {
            s1->step(1);
            if (t > kTotal - kWin && ((t - (kTotal - kWin)) % kStride == 0)) {
                fx_sum += s1->compute_forces().fx;
            }
        }
        const ForceStats stats = sn->step_and_sample_forces(kTotal, kWin, kStride);
        const double diff = max_field_parity_2d(*s1, *sn);
        const double f_diff = std::abs(stats.fx_mean - fx_sum / 4.0);
        check(diff < 1e-6 && f_diff < 1e-6, label);
    };

    {
        SolverConfig c;
        c.nx = 32; c.ny = 20; c.nu = 0.02f; c.u_inlet = 0.06f;
        c.collision = CollisionModel::TRT;
        c.outlet = OutletModel::NSCBC;
        check_fusion_2d(c, "2D step(1)*N == step(N) TRT+NSCBC+Bouzidi");
        c.outlet = OutletModel::Convective;
        check_fusion_2d(c, "2D step(1)*N == step(N) TRT+Convective+Bouzidi");
        c.collision = CollisionModel::HRR;
        c.smagorinsky_cs = 0.16f;
        c.subgrid = SubgridModel::Vreman;
        c.outlet = OutletModel::NSCBC;
        check_fusion_2d(c, "2D step(1)*N == step(N) HRR+Vreman+NSCBC+Bouzidi");
    }

    auto check_fusion_3d = [&](const SolverConfig& cfg, const char* label) {
        auto mask = make_sphere_mask_3d(cfg.nx, cfg.ny, cfg.nz, 8.0, 6.5, 6.5, 2.4);
        std::vector<std::size_t> c_cells;
        std::vector<std::uint8_t> c_dirs;
        std::vector<Scalar> c_qs;
        build_curved_links_3d(mask, cfg.nx, cfg.ny, cfg.nz, c_cells, c_dirs, c_qs);

        auto s1 = create_solver(backend, cfg);
        auto sn = create_solver(backend, cfg);
        for (auto* sp : {s1.get(), sn.get()}) {
            sp->set_obstacle_mask(mask.data(), mask.size());
            sp->set_curved_boundary_links(c_cells.data(), c_dirs.data(), c_qs.data(), c_cells.size());
            sp->reset();
        }
        constexpr std::size_t kTotal = 17;
        constexpr std::size_t kWin = 8;
        constexpr std::size_t kStride = 2;
        double fx_sum = 0.0;
        for (std::size_t t = 1; t <= kTotal; ++t) {
            s1->step(1);
            if (t > kTotal - kWin && ((t - (kTotal - kWin)) % kStride == 0)) {
                fx_sum += s1->compute_forces().fx;
            }
        }
        const ForceStats stats = sn->step_and_sample_forces(kTotal, kWin, kStride);
        const double diff = max_field_parity_3d(*s1, *sn);
        const double f_diff = std::abs(stats.fx_mean - fx_sum / 4.0);
        check(diff < 1e-6 && f_diff < 1e-6, label);
    };

    {
        SolverConfig c;
        c.nx = 24; c.ny = 14; c.nz = 14; c.nu = 0.02f; c.u_inlet = 0.06f;
        c.collision = CollisionModel::RR;
        c.outlet = OutletModel::NSCBC;
        check_fusion_3d(c, "3D step(1)*N == step(N) RR+NSCBC+Bouzidi");
        c.outlet = OutletModel::Convective;
        check_fusion_3d(c, "3D step(1)*N == step(N) RR+Convective+Bouzidi");
        c.collision = CollisionModel::HRR;
        c.smagorinsky_cs = 0.16f;
        c.subgrid = SubgridModel::Vreman;
        c.outlet = OutletModel::NSCBC;
        check_fusion_3d(c, "3D step(1)*N == step(N) HRR+Vreman+NSCBC+Bouzidi");
    }
}

void test_batched_alignment(std::string_view backend) {
    constexpr std::size_t kB = 4;
    const std::vector<Scalar> slot_nu = {0.02f, 0.03f, 0.015f, 0.025f};
    const std::vector<Scalar> slot_u = {0.05f, 0.07f, 0.04f, 0.06f};

    auto run_case = [&](CollisionModel cm, SubgridModel sg, Scalar cs, OutletModel om, const char* label) {
        SolverConfig base_cfg;
        base_cfg.nx = 36;
        base_cfg.ny = 20;
        base_cfg.nu = 0.02f;
        base_cfg.u_inlet = 0.05f;
        base_cfg.collision = cm;
        base_cfg.subgrid = sg;
        base_cfg.smagorinsky_cs = cs;
        base_cfg.outlet = om;
        base_cfg.outlet_sigma = 0.30f;
        base_cfg.hrr_sigma = 0.96f;

        auto mask = make_cyl_mask_2d(base_cfg.nx, base_cfg.ny, 11.0, 9.5, 3.2);
        auto batched = create_batched_solver(backend, base_cfg, kB);
        batched->set_obstacle_mask_all(mask.data(), mask.size());
        batched->set_slot_flow_params(slot_nu.data(), slot_u.data(), kB);
        batched->reset_all();

        std::vector<std::unique_ptr<aero_rl::ISolver>> singles;
        for (std::size_t b = 0; b < kB; ++b) {
            SolverConfig c = base_cfg;
            c.nu = slot_nu[b];
            c.u_inlet = slot_u[b];
            auto s = create_solver(backend, c);
            s->set_obstacle_mask(mask.data(), mask.size());
            s->reset();
            singles.push_back(std::move(s));
        }

        // Test odd step_masked on subset {0, 2}, then full step_and_sample_forces.
        const std::uint8_t active[kB] = {1, 0, 1, 0};
        batched->step_masked(active, kB, 7);
        singles[0]->step(7);
        singles[2]->step(7);

        // Save snapshot from slot 0, advance all, restore slot 1 from slot 0 snapshot.
        batched->save_snapshot_from_env(0);
        const auto b_stats = batched->step_and_sample_forces(15, 6, 2);
        for (std::size_t b = 0; b < kB; ++b) {
            const auto s_stats = singles[b]->step_and_sample_forces(15, 6, 2);
            check(!b_stats[b].diverged && !s_stats.diverged, label);
            check(std::abs(b_stats[b].fx_mean - s_stats.fx_mean) < 1e-5, label);
            const std::size_t n = base_cfg.nx * base_cfg.ny;
            const auto br = batched->density();
            const auto bu = batched->velocity_x();
            const auto sr = singles[b]->density();
            const auto su = singles[b]->velocity_x();
            double max_d = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                max_d = std::max(max_d, static_cast<double>(std::abs(br.data[b * n + i] - sr.data[i])));
                max_d = std::max(max_d, static_cast<double>(std::abs(bu.data[b * n + i] - su.data[i])));
            }
            check(max_d < 1e-5, label);
        }

        // Verify masked snapshot restore works cleanly with custom outlet + Vreman/HRR.
        const std::uint8_t restore_m[kB] = {0, 1, 0, 0};
        batched->restore_snapshot_masked(restore_m, kB);
        check(batched->step_counts()[1] == 7, "Batched snapshot restore step count matches");
        batched->step(5);
        check(!batched->any_diverged(), "Batched post-snapshot evolution healthy");
    };

    run_case(CollisionModel::TRT, SubgridModel::Smagorinsky, 0.0f, OutletModel::NSCBC,
             "Batched TRT+NSCBC aligns with single-instance");
    run_case(CollisionModel::RR, SubgridModel::Smagorinsky, 0.14f, OutletModel::Convective,
             "Batched RR+Smag+Convective aligns with single-instance");
    run_case(CollisionModel::HRR, SubgridModel::Vreman, 0.16f, OutletModel::NSCBC,
             "Batched HRR+Vreman+NSCBC aligns with single-instance");
}

void test_nscbc_corners_and_hrr_wall_grad(std::string_view backend) {
    // 1) 2D Poiseuille east-outlet corner accuracy (ChannelNoSlip + NSCBC).
    {
        constexpr std::size_t nx = 96;
        constexpr std::size_t ny = 12;
        SolverConfig cfg;
        cfg.nx = nx;
        cfg.ny = ny;
        cfg.nu = 0.008f;
        cfg.u_inlet = 0.03f;
        cfg.collision = CollisionModel::TRT;
        cfg.trt_magic = 3.0f / 16.0f;
        cfg.boundary = BoundaryCondition::ChannelNoSlip;
        cfg.outlet = OutletModel::NSCBC;
        auto s = create_solver(backend, cfg);
        s->step(3000);
        check(!s->is_diverged(), "2D Poiseuille NSCBC corners healthy");
        const auto ux = s->velocity_x();
        const double u_out_bot = static_cast<double>(ux.data[0 * nx + (nx - 1)]);
        const double u_out_top = static_cast<double>(ux.data[(ny - 1) * nx + (nx - 1)]);
        const double u_out_mid = static_cast<double>(ux.data[(ny / 2) * nx + (nx - 1)]);
        const double u_int_bot = static_cast<double>(ux.data[0 * nx + (nx - 8)]);
        const double corner_jump = std::abs(u_out_bot - u_int_bot) / static_cast<double>(cfg.u_inlet);
        const double sym_diff = std::abs(u_out_bot - u_out_top);
        std::cout << "[2D Poiseuille NSCBC corner " << backend << "] u_out_bot=" << u_out_bot
                  << " u_int_bot=" << u_int_bot << " u_out_mid=" << u_out_mid
                  << " rel_jump=" << corner_jump << "\n";
        check(sym_diff < 1e-5, "2D Poiseuille NSCBC top/bottom east corners symmetric");
        check(corner_jump < 0.05, "2D Poiseuille NSCBC east corner matches interior wall layer (< 5%)");
        check(u_out_bot > 0.0 && u_out_bot < 0.35 * u_out_mid,
              "2D Poiseuille NSCBC east corner respects no-slip lateral wall");
    }

    // 2) 2D Couette-over-moving-ground east-outlet corner (ChannelMovingGround + solid top plate).
    {
        constexpr std::size_t nx = 64;
        constexpr std::size_t ny = 12;
        SolverConfig cfg;
        cfg.nx = nx;
        cfg.ny = ny;
        cfg.nu = 0.02f;
        cfg.u_inlet = 0.04f;
        cfg.collision = CollisionModel::TRT;
        cfg.trt_magic = 3.0f / 16.0f;
        cfg.boundary = BoundaryCondition::ChannelMovingGround;
        cfg.outlet = OutletModel::NSCBC;
        auto s = create_solver(backend, cfg);
        std::vector<std::uint8_t> mask(nx * ny, 0);
        for (std::size_t x = 0; x < nx; ++x) {
            mask[(ny - 1) * nx + x] = 1; // Stationary solid top wall
        }
        s->set_obstacle_mask(mask.data(), mask.size());
        s->reset();
        s->step(2500);
        check(!s->is_diverged(), "2D MovingGround Couette NSCBC healthy");
        const auto ux = s->velocity_x();
        const double u_out_bot = static_cast<double>(ux.data[0 * nx + (nx - 1)]);
        const double u_int_bot = static_cast<double>(ux.data[0 * nx + (nx - 8)]);
        const double u_out_top_fluid = static_cast<double>(ux.data[(ny - 2) * nx + (nx - 1)]);
        const double rel_jump = std::abs(u_out_bot - u_int_bot) / static_cast<double>(cfg.u_inlet);
        std::cout << "[2D MovingGround NSCBC corner " << backend << "] u_out_bot=" << u_out_bot
                  << " u_int_bot=" << u_int_bot << " u_out_top_fluid=" << u_out_top_fluid
                  << " rel_jump=" << rel_jump << "\n";
        check(rel_jump < 0.05, "2D MovingGround NSCBC bottom corner matches interior (< 5%)");
        check(u_out_bot > 4.0 * u_out_top_fluid && u_out_bot > 0.75 * static_cast<double>(cfg.u_inlet),
              "2D MovingGround NSCBC bottom corner preserves moving-ground momentum");
    }

    // 3) 3D Square-duct Poiseuille east-outlet edges & corners (ChannelNoSlip + NSCBC).
    {
        constexpr std::size_t nx = 48;
        constexpr std::size_t ny = 10;
        constexpr std::size_t nz = 10;
        SolverConfig cfg;
        cfg.nx = nx;
        cfg.ny = ny;
        cfg.nz = nz;
        cfg.nu = 0.02f;
        cfg.u_inlet = 0.04f;
        cfg.collision = CollisionModel::TRT;
        cfg.trt_magic = 3.0f / 16.0f;
        cfg.boundary = BoundaryCondition::ChannelNoSlip;
        cfg.outlet = OutletModel::NSCBC;
        auto s = create_solver(backend, cfg);
        s->step(1200);
        check(!s->is_diverged(), "3D Poiseuille NSCBC edges/corners healthy");
        const auto ux = s->velocity_x();
        auto at = [&](std::size_t x, std::size_t y, std::size_t z) {
            return static_cast<double>(ux.data[(z * ny + y) * nx + x]);
        };
        const double u_corner_out = at(nx - 1, 0, 0);
        const double u_corner_opp = at(nx - 1, ny - 1, nz - 1);
        const double u_corner_int = at(nx - 6, 0, 0);
        const double u_edge_out = at(nx - 1, 0, nz / 2);
        const double u_edge_int = at(nx - 6, 0, nz / 2);
        const double u_center_out = at(nx - 1, ny / 2, nz / 2);
        const double rel_edge = std::abs(u_edge_out - u_edge_int) / static_cast<double>(cfg.u_inlet);
        const double rel_corner =
            std::abs(u_corner_out - u_corner_int) / static_cast<double>(cfg.u_inlet);
        std::cout << "[3D Duct NSCBC edge/corner " << backend << "] corner=" << u_corner_out
                  << " (int=" << u_corner_int << ") edge=" << u_edge_out
                  << " (int=" << u_edge_int << ") center=" << u_center_out << "\n";
        check(std::abs(u_corner_out - u_corner_opp) < 1e-5,
              "3D Duct NSCBC opposite east corners symmetric");
        check(rel_edge < 0.06 && rel_corner < 0.06,
              "3D Duct NSCBC east edge/corner match developed interior (< 6%)");
        check(u_corner_out > 0.0 && u_corner_out < u_edge_out && u_edge_out < 0.5 * u_center_out,
              "3D Duct NSCBC corner < edge < center hierarchy preserved");
    }

    // 4) 2D & 3D HRR(hrr_sigma=0.5) near-wall 2nd-order half-step gradient accuracy on Couette.
    {
        constexpr std::size_t nx = 8;
        constexpr std::size_t ny = 12;
        constexpr Scalar u_wall = 0.06f;
        std::vector<std::uint8_t> mask(nx * ny, 0);
        std::vector<std::size_t> top_idx;
        for (std::size_t x = 0; x < nx; ++x) {
            mask[x] = 1;
            mask[(ny - 1) * nx + x] = 1;
            top_idx.push_back((ny - 1) * nx + x);
        }
        const std::vector<Scalar> wux(top_idx.size(), u_wall);
        const std::vector<Scalar> wuy(top_idx.size(), 0.0f);

        SolverConfig cfg;
        cfg.nx = nx;
        cfg.ny = ny;
        cfg.nu = 0.04f;
        cfg.u_inlet = 0.0f;
        cfg.collision = CollisionModel::HRR;
        cfg.hrr_sigma = 0.5f;
        cfg.boundary = BoundaryCondition::Periodic;
        auto s = create_solver(backend, cfg);
        s->set_obstacle_mask(mask.data(), mask.size());
        s->reset();
        s->set_wall_velocity_cells(top_idx.data(), wux.data(), wuy.data(), nullptr, top_idx.size());
        s->step(3000);
        check(!s->is_diverged(), "2D Couette HRR(sigma=0.5) healthy");
        const auto ux = s->velocity_x();
        const double h = static_cast<double>(ny - 2);
        double max_err = 0.0;
        for (std::size_t y = 1; y + 1 < ny; ++y) {
            const double u_exact = static_cast<double>(u_wall) * (static_cast<double>(y) - 0.5) / h;
            max_err = std::max(
                max_err, std::abs(static_cast<double>(ux.data[y * nx + nx / 2]) - u_exact));
        }
        std::cout << "[2D Couette HRR(0.5) " << backend << "] max_analytic_err=" << max_err << "\n";
        check(max_err < 1e-4, "2D Couette HRR(0.5) 2nd-order half-step wall gradient (< 1e-4)");
    }
    {
        constexpr std::size_t nx = 6;
        constexpr std::size_t ny = 12;
        constexpr std::size_t nz = 6;
        constexpr Scalar u_wall = 0.06f;
        std::vector<std::uint8_t> mask(nx * ny * nz, 0);
        std::vector<std::size_t> top_idx;
        for (std::size_t z = 0; z < nz; ++z) {
            for (std::size_t x = 0; x < nx; ++x) {
                mask[(z * ny + 0) * nx + x] = 1;
                const std::size_t ti = (z * ny + (ny - 1)) * nx + x;
                mask[ti] = 1;
                top_idx.push_back(ti);
            }
        }
        const std::vector<Scalar> wux(top_idx.size(), u_wall);
        const std::vector<Scalar> wuy(top_idx.size(), 0.0f);
        const std::vector<Scalar> wuz(top_idx.size(), 0.0f);

        SolverConfig cfg;
        cfg.nx = nx;
        cfg.ny = ny;
        cfg.nz = nz;
        cfg.nu = 0.05f;
        cfg.u_inlet = 0.0f;
        cfg.collision = CollisionModel::HRR;
        cfg.hrr_sigma = 0.5f;
        cfg.boundary = BoundaryCondition::Periodic;
        auto s = create_solver(backend, cfg);
        s->set_obstacle_mask(mask.data(), mask.size());
        s->reset();
        s->set_wall_velocity_cells(
            top_idx.data(), wux.data(), wuy.data(), wuz.data(), top_idx.size());
        s->step(2400);
        check(!s->is_diverged(), "3D Couette HRR(sigma=0.5) healthy");
        const auto ux = s->velocity_x();
        const double h = static_cast<double>(ny - 2);
        double max_err = 0.0;
        for (std::size_t y = 1; y + 1 < ny; ++y) {
            const double u_exact = static_cast<double>(u_wall) * (static_cast<double>(y) - 0.5) / h;
            const std::size_t idx = ((nz / 2) * ny + y) * nx + nx / 2;
            max_err = std::max(max_err, std::abs(static_cast<double>(ux.data[idx]) - u_exact));
        }
        std::cout << "[3D Couette HRR(0.5) " << backend << "] max_analytic_err=" << max_err << "\n";
        check(max_err < 1e-4, "3D Couette HRR(0.5) 2nd-order half-step wall gradient (< 1e-4)");
    }
}

#ifdef AERO_RL_ENABLE_CUDA
void test_cpu_cuda_parity_v09a() {
    auto check_2d = [](const SolverConfig& cfg, const char* label) {
        auto mask = make_cyl_mask_2d(cfg.nx, cfg.ny, 11.0, 9.5, 3.2);
        std::vector<std::size_t> c_cells;
        std::vector<std::uint8_t> c_dirs;
        std::vector<Scalar> c_qs;
        build_curved_links_2d(mask, cfg.nx, cfg.ny, c_cells, c_dirs, c_qs);

        auto sc = create_solver("cpu", cfg);
        auto sg = create_solver("cuda", cfg);
        for (auto* sp : {sc.get(), sg.get()}) {
            sp->set_obstacle_mask(mask.data(), mask.size());
            sp->set_curved_boundary_links(c_cells.data(), c_dirs.data(), c_qs.data(), c_cells.size());
            sp->reset();
        }
        const auto fc = sc->step_and_sample_forces(40, 12, 3);
        const auto fg = sg->step_and_sample_forces(40, 12, 3);
        const double diff = max_field_parity_2d(*sc, *sg);
        const double fdiff = std::abs(fc.fx_mean - fg.fx_mean) + std::abs(fc.fy_mean - fg.fy_mean);
        std::cout << "[2D CPU/CUDA parity " << label << "] max_field=" << diff
                  << " force_diff=" << fdiff << "\n";
        check(!sc->is_diverged() && !sg->is_diverged() && diff < 1e-5 && fdiff < 1e-5, label);
    };

    {
        SolverConfig c;
        c.nx = 36; c.ny = 20; c.nu = 0.02f; c.u_inlet = 0.06f;
        c.outlet = OutletModel::NSCBC;
        check_2d(c, "TRT+NSCBC+Bouzidi");
        c.outlet = OutletModel::Convective;
        check_2d(c, "TRT+Convective+Bouzidi");
        c.smagorinsky_cs = 0.16f;
        c.subgrid = SubgridModel::Vreman;
        c.outlet = OutletModel::NSCBC;
        check_2d(c, "TRT+Vreman+NSCBC+Bouzidi");
        c.collision = CollisionModel::RR;
        check_2d(c, "RR+Vreman+NSCBC+Bouzidi");
        c.collision = CollisionModel::HRR;
        c.hrr_sigma = 0.96f;
        check_2d(c, "HRR+Vreman+NSCBC+Bouzidi");
        c.boundary = BoundaryCondition::ChannelNoSlip;
        c.hrr_sigma = 0.5f;
        check_2d(c, "ChannelNoSlip+HRR(0.5)+Vreman+NSCBC+Bouzidi");
    }

    auto check_3d = [](const SolverConfig& cfg, const char* label) {
        auto mask = make_sphere_mask_3d(cfg.nx, cfg.ny, cfg.nz, 8.0, 6.5, 6.5, 2.4);
        std::vector<std::size_t> c_cells;
        std::vector<std::uint8_t> c_dirs;
        std::vector<Scalar> c_qs;
        build_curved_links_3d(mask, cfg.nx, cfg.ny, cfg.nz, c_cells, c_dirs, c_qs);

        auto sc = create_solver("cpu", cfg);
        auto sg = create_solver("cuda", cfg);
        for (auto* sp : {sc.get(), sg.get()}) {
            sp->set_obstacle_mask(mask.data(), mask.size());
            sp->set_curved_boundary_links(c_cells.data(), c_dirs.data(), c_qs.data(), c_cells.size());
            sp->reset();
        }
        const auto fc = sc->step_and_sample_forces(30, 10, 2);
        const auto fg = sg->step_and_sample_forces(30, 10, 2);
        const double diff = max_field_parity_3d(*sc, *sg);
        const double fdiff = std::abs(fc.fx_mean - fg.fx_mean) +
                             std::abs(fc.fy_mean - fg.fy_mean) +
                             std::abs(fc.fz_mean - fg.fz_mean);
        std::cout << "[3D CPU/CUDA parity " << label << "] max_field=" << diff
                  << " force_diff=" << fdiff << "\n";
        check(!sc->is_diverged() && !sg->is_diverged() && diff < 1e-5 && fdiff < 1e-5, label);
    };

    {
        SolverConfig c;
        c.nx = 24; c.ny = 14; c.nz = 14; c.nu = 0.02f; c.u_inlet = 0.06f;
        c.boundary = BoundaryCondition::ChannelMovingGround;
        c.outlet = OutletModel::NSCBC;
        check_3d(c, "3D TRT+MovingGround+NSCBC+Bouzidi");
        c.outlet = OutletModel::Convective;
        check_3d(c, "3D TRT+MovingGround+Convective+Bouzidi");
        c.collision = CollisionModel::HRR;
        c.smagorinsky_cs = 0.16f;
        c.subgrid = SubgridModel::Vreman;
        c.hrr_sigma = 0.96f;
        c.outlet = OutletModel::NSCBC;
        check_3d(c, "3D HRR+Vreman+MovingGround+NSCBC+Bouzidi");
        c.boundary = BoundaryCondition::ChannelNoSlip;
        c.hrr_sigma = 0.5f;
        check_3d(c, "3D HRR(0.5)+Vreman+ChannelNoSlip+NSCBC+Bouzidi");
    }
}
#endif

} // namespace

int main() {
    test_config_validation();
    test_uniform_fixed_point("cpu");
    test_acoustic_pulse_reflection_2d("cpu");
    test_acoustic_pulse_reflection_3d("cpu");
    test_vreman_zero_wall_viscosity("cpu");
    test_hrr_equivalence_stability_and_fusion("cpu");
    test_batched_alignment("cpu");
    test_nscbc_corners_and_hrr_wall_grad("cpu");

#ifdef AERO_RL_ENABLE_CUDA
    test_uniform_fixed_point("cuda");
    test_acoustic_pulse_reflection_2d("cuda");
    test_acoustic_pulse_reflection_3d("cuda");
    test_vreman_zero_wall_viscosity("cuda");
    test_hrr_equivalence_stability_and_fusion("cuda");
    test_batched_alignment("cuda");
    test_nscbc_corners_and_hrr_wall_grad("cuda");
    test_cpu_cuda_parity_v09a();
#endif

    if (g_failures == 0) {
        std::cout << "ALL v0.9a C++ numerics tests passed!\n";
        return 0;
    }
    std::cerr << g_failures << " v0.9a C++ numerics test(s) FAILED.\n";
    return 1;
}
