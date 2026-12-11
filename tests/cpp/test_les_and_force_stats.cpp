#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "core/solver_interface.hpp"
#include "test_utils.hpp"

namespace {

int verify_smagorinsky_validation(std::string_view backend) {
    const float nan_val = std::numeric_limits<float>::quiet_NaN();
    const float inf_val = std::numeric_limits<float>::infinity();
    for (const std::size_t nz : {std::size_t{1}, std::size_t{8}}) {
        for (const float bad_cs : {-0.01f, -1.0f, nan_val, inf_val, -inf_val}) {
            aero_rl::SolverConfig cfg;
            cfg.nx = 16;
            cfg.ny = 12;
            cfg.nz = nz;
            cfg.smagorinsky_cs = bad_cs;
            bool threw = false;
            try {
                (void)aero_rl::create_solver(backend, cfg);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            AERO_CHECK(threw);
        }
    }
    return 0;
}

int verify_zero_cs_exact_parity(std::string_view backend) {
    // 2D exact equality between default config and explicit smagorinsky_cs = 0.0f.
    aero_rl::SolverConfig cfg2;
    cfg2.nx = 40;
    cfg2.ny = 24;
    cfg2.nu = 0.02f;
    cfg2.u_inlet = 0.05f;
    auto cfg2_zero = cfg2;
    cfg2_zero.smagorinsky_cs = 0.0f;

    const auto mask2 = aero_rl::test::make_cylinder_mask(40, 24, 12.0, 11.5, 3.5);
    auto s2_a = aero_rl::create_solver(backend, cfg2);
    auto s2_b = aero_rl::create_solver(backend, cfg2_zero);
    s2_a->set_obstacle_mask(mask2.data(), mask2.size());
    s2_b->set_obstacle_mask(mask2.data(), mask2.size());
    s2_a->reset();
    s2_b->reset();
    s2_a->step(60);
    s2_b->step(60);

    const auto rho_a = s2_a->density();
    const auto rho_b = s2_b->density();
    const auto ux_a = s2_a->velocity_x();
    const auto ux_b = s2_b->velocity_x();
    for (std::size_t i = 0; i < rho_a.size(); ++i) {
        AERO_CHECK(rho_a.data[i] == rho_b.data[i]);
        AERO_CHECK(ux_a.data[i] == ux_b.data[i]);
    }

    // 3D exact equality between default config and explicit smagorinsky_cs = 0.0f.
    aero_rl::SolverConfig cfg3;
    cfg3.nx = 24;
    cfg3.ny = 16;
    cfg3.nz = 16;
    cfg3.nu = 0.02f;
    cfg3.u_inlet = 0.05f;
    auto cfg3_zero = cfg3;
    cfg3_zero.smagorinsky_cs = 0.0f;

    const auto mask3 = aero_rl::test::make_sphere_mask(24, 16, 16, 9.0, 7.5, 7.5, 3.0);
    auto s3_a = aero_rl::create_solver(backend, cfg3);
    auto s3_b = aero_rl::create_solver(backend, cfg3_zero);
    s3_a->set_obstacle_mask(mask3.data(), mask3.size());
    s3_b->set_obstacle_mask(mask3.data(), mask3.size());
    s3_a->reset();
    s3_b->reset();
    s3_a->step(40);
    s3_b->step(40);

    const auto uz_a = s3_a->velocity_z();
    const auto uz_b = s3_b->velocity_z();
    for (std::size_t i = 0; i < uz_a.size(); ++i) {
        AERO_CHECK(uz_a.data[i] == uz_b.data[i]);
    }
    return 0;
}

int verify_les_mass_conservation(std::string_view backend) {
    // Spatially varying local wp_eff must preserve exact cell-wise mass conservation.
    aero_rl::SolverConfig cfg2;
    cfg2.nx = 36;
    cfg2.ny = 24;
    cfg2.nu = 0.01f;
    cfg2.u_inlet = 0.06f;
    cfg2.boundary = aero_rl::BoundaryCondition::Periodic;
    cfg2.smagorinsky_cs = 0.15f;
    auto s2 = aero_rl::create_solver(backend, cfg2);
    const auto mask2 = aero_rl::test::make_cylinder_mask(36, 24, 14.0, 11.5, 4.0);
    s2->set_obstacle_mask(mask2.data(), mask2.size());
    s2->reset();
    const double m2_init = s2->total_mass();
    s2->step(150);
    AERO_CHECK(!s2->is_diverged());
    AERO_CHECK(std::abs(s2->total_mass() - m2_init) / m2_init < 1e-5);

    aero_rl::SolverConfig cfg3;
    cfg3.nx = 24;
    cfg3.ny = 16;
    cfg3.nz = 16;
    cfg3.nu = 0.01f;
    cfg3.u_inlet = 0.06f;
    cfg3.boundary = aero_rl::BoundaryCondition::Periodic;
    cfg3.smagorinsky_cs = 0.15f;
    auto s3 = aero_rl::create_solver(backend, cfg3);
    const auto mask3 = aero_rl::test::make_sphere_mask(24, 16, 16, 10.0, 7.5, 7.5, 3.0);
    s3->set_obstacle_mask(mask3.data(), mask3.size());
    s3->reset();
    const double m3_init = s3->total_mass();
    s3->step(120);
    AERO_CHECK(!s3->is_diverged());
    AERO_CHECK(std::abs(s3->total_mass() - m3_init) / m3_init < 1e-5);
    return 0;
}

int verify_high_re_2d_les(std::string_view backend) {
    // Re = u_inlet * D / nu = 0.06 * 12 / 0.00045 = 1600 (tau0 = 0.50135).
    aero_rl::SolverConfig cfg;
    cfg.nx = 128;
    cfg.ny = 64;
    cfg.u_inlet = 0.06f;
    cfg.nu = 0.00045f;
    cfg.boundary = aero_rl::BoundaryCondition::ChannelFreeSlip;
    const auto mask = aero_rl::test::make_cylinder_mask(cfg.nx, cfg.ny, 32.0, 31.5, 6.0);

    // Without LES, both BGK and TRT diverge at tau0 = 0.50135.
    for (const auto model : {aero_rl::CollisionModel::BGK, aero_rl::CollisionModel::TRT}) {
        cfg.collision = model;
        cfg.smagorinsky_cs = 0.0f;
        auto unstable = aero_rl::create_solver(backend, cfg);
        unstable->set_obstacle_mask(mask.data(), mask.size());
        unstable->reset();
        unstable->step(600);
        AERO_CHECK(unstable->is_diverged());
        std::cout << "[2D LES " << backend << "] Re=1600 "
                  << (model == aero_rl::CollisionModel::TRT ? "TRT" : "BGK")
                  << " Cs=0 diverged at step " << unstable->step_count() << '\n';
    }

    // With Smagorinsky LES, both BGK (Cs=0.16) and TRT (Cs=0.15) run 1000 steps stably.
    // Note: BGK has mild reflective acoustic jitter at the x=0..2 Zou-He inlet; TRT stays tight.
    const std::pair<aero_rl::CollisionModel, float> cases[2] = {
        {aero_rl::CollisionModel::BGK, 0.16f},
        {aero_rl::CollisionModel::TRT, 0.15f},
    };
    for (const auto& [model, cs] : cases) {
        cfg.collision = model;
        cfg.smagorinsky_cs = cs;
        auto solver = aero_rl::create_solver(backend, cfg);
        solver->set_obstacle_mask(mask.data(), mask.size());
        solver->reset();
        const auto stats = solver->step_and_sample_forces(1000, 500, 5);
        AERO_CHECK(!solver->is_diverged() && !stats.diverged);
        AERO_CHECK(stats.sample_count == 100);
        AERO_CHECK(stats.fx_mean > 0.0 && std::isfinite(stats.fy_rms));

        const float rho_tol = (model == aero_rl::CollisionModel::TRT) ? 0.10f : 0.40f;
        const auto rho = solver->density();
        const auto ux = solver->velocity_x();
        const auto uy = solver->velocity_y();
        for (std::size_t i = 0; i < rho.size(); ++i) {
            AERO_CHECK(std::isfinite(rho.data[i]) &&
                       rho.data[i] > (1.0f - rho_tol) && rho.data[i] < (1.0f + rho_tol));
            AERO_CHECK(std::hypot(ux.data[i], uy.data[i]) < 0.35f);
        }
        std::cout << "[2D LES " << backend << "] Re=1600 "
                  << (model == aero_rl::CollisionModel::TRT ? "TRT" : "BGK")
                  << " Cs=" << cs << " stable: fx_mean=" << stats.fx_mean
                  << ", fy_rms=" << stats.fy_rms << '\n';
    }
    return 0;
}

int verify_high_re_3d_les(std::string_view backend) {
    // Re = u_inlet * D / nu = 0.05 * 10 / 0.000625 = 800 (tau0 = 0.501875).
    aero_rl::SolverConfig cfg;
    cfg.nx = 64;
    cfg.ny = 32;
    cfg.nz = 32;
    cfg.u_inlet = 0.05f;
    cfg.nu = 0.000625f;
    cfg.boundary = aero_rl::BoundaryCondition::ChannelFreeSlip;
    const auto mask = aero_rl::test::make_sphere_mask(cfg.nx, cfg.ny, cfg.nz, 18.0, 15.5, 15.5, 5.0);

    // Without LES, both 3D BGK and TRT diverge at tau0 = 0.501875.
    for (const auto model : {aero_rl::CollisionModel::BGK, aero_rl::CollisionModel::TRT}) {
        cfg.collision = model;
        cfg.smagorinsky_cs = 0.0f;
        auto unstable = aero_rl::create_solver(backend, cfg);
        unstable->set_obstacle_mask(mask.data(), mask.size());
        unstable->reset();
        unstable->step(500);
        AERO_CHECK(unstable->is_diverged());
        std::cout << "[3D LES " << backend << "] Re=800 Channel "
                  << (model == aero_rl::CollisionModel::TRT ? "TRT" : "BGK")
                  << " Cs=0 diverged at step " << unstable->step_count() << '\n';
    }

    // With LES (Cs=0.16), both BGK and TRT stay stable in ChannelFreeSlip with positive drag.
    for (const auto model : {aero_rl::CollisionModel::BGK, aero_rl::CollisionModel::TRT}) {
        cfg.collision = model;
        cfg.smagorinsky_cs = 0.16f;
        auto solver = aero_rl::create_solver(backend, cfg);
        solver->set_obstacle_mask(mask.data(), mask.size());
        solver->reset();
        const auto stats = solver->step_and_sample_forces(500, 200, 5);
        AERO_CHECK(!solver->is_diverged() && !stats.diverged);
        AERO_CHECK(stats.sample_count == 40);
        AERO_CHECK(stats.fx_mean > 0.0 && std::isfinite(stats.fz_rms));

        const auto rho = solver->density();
        const auto ux = solver->velocity_x();
        const auto uy = solver->velocity_y();
        const auto uz = solver->velocity_z();
        for (std::size_t i = 0; i < rho.size(); ++i) {
            AERO_CHECK(std::isfinite(rho.data[i]) && rho.data[i] > 0.10f && rho.data[i] < 1.90f);
            const float u_mag = std::sqrt(
                ux.data[i] * ux.data[i] + uy.data[i] * uy.data[i] + uz.data[i] * uz.data[i]);
            AERO_CHECK(u_mag < 0.35f);
        }
        std::cout << "[3D LES " << backend << "] Re=800 Channel "
                  << (model == aero_rl::CollisionModel::TRT ? "TRT" : "BGK")
                  << " Cs=0.16 stable: fx_mean=" << stats.fx_mean << '\n';
    }

    // Pure bulk 3D sphere wake (Periodic, free of reflective Hecht-Harting inlet waves):
    // TRT Cs=0 diverges, while TRT Cs=0.15 stays tightly bounded (rho in [0.90, 1.10]).
    cfg.boundary = aero_rl::BoundaryCondition::Periodic;
    cfg.collision = aero_rl::CollisionModel::TRT;
    cfg.smagorinsky_cs = 0.0f;
    auto per_bad = aero_rl::create_solver(backend, cfg);
    per_bad->set_obstacle_mask(mask.data(), mask.size());
    per_bad->reset();
    per_bad->step(500);
    AERO_CHECK(per_bad->is_diverged());

    cfg.smagorinsky_cs = 0.15f;
    auto per_ok = aero_rl::create_solver(backend, cfg);
    per_ok->set_obstacle_mask(mask.data(), mask.size());
    per_ok->reset();
    const auto pst = per_ok->step_and_sample_forces(500, 200, 5);
    AERO_CHECK(!per_ok->is_diverged() && !pst.diverged && pst.fx_mean > 0.0);
    const auto prho = per_ok->density();
    const auto pux = per_ok->velocity_x();
    const auto puy = per_ok->velocity_y();
    const auto puz = per_ok->velocity_z();
    for (std::size_t i = 0; i < prho.size(); ++i) {
        AERO_CHECK(std::isfinite(prho.data[i]) && prho.data[i] > 0.90f && prho.data[i] < 1.10f);
        const float u_mag = std::sqrt(
            pux.data[i] * pux.data[i] + puy.data[i] * puy.data[i] + puz.data[i] * puz.data[i]);
        AERO_CHECK(u_mag < 0.20f);
    }
    std::cout << "[3D LES " << backend << "] Re=800 Periodic TRT Cs=0.15 stable: fx_mean="
              << pst.fx_mean << '\n';
    return 0;
}

aero_rl::ForceStats manual_sample_forces(
    aero_rl::ISolver& solver,
    std::size_t total_steps,
    std::size_t sample_window,
    std::size_t sample_stride) {
    const std::size_t n_samples = sample_window / sample_stride;
    const std::size_t settling = total_steps - n_samples * sample_stride;
    if (settling > 0) {
        solver.step(settling);
    }
    std::vector<double> fx(n_samples), fy(n_samples), fz(n_samples);
    double sx = 0.0, sy = 0.0, sz = 0.0;
    for (std::size_t k = 0; k < n_samples; ++k) {
        solver.step(sample_stride);
        const auto f = solver.compute_forces();
        fx[k] = f.fx;
        fy[k] = f.fy;
        fz[k] = f.fz;
        sx += f.fx;
        sy += f.fy;
        sz += f.fz;
    }
    const double inv_n = 1.0 / static_cast<double>(n_samples);
    const double mx = sx * inv_n;
    const double my = sy * inv_n;
    const double mz = sz * inv_n;
    double vx = 0.0, vy = 0.0, vz = 0.0;
    for (std::size_t k = 0; k < n_samples; ++k) {
        vx += (fx[k] - mx) * (fx[k] - mx);
        vy += (fy[k] - my) * (fy[k] - my);
        vz += (fz[k] - mz) * (fz[k] - mz);
    }
    return aero_rl::ForceStats{
        mx, my, mz, std::sqrt(vx * inv_n), std::sqrt(vy * inv_n), std::sqrt(vz * inv_n),
        n_samples, false};
}

int verify_force_stats_parity(
    std::string_view backend,
    const aero_rl::SolverConfig& cfg,
    const std::vector<std::uint8_t>& mask,
    std::size_t total_steps,
    std::size_t window,
    std::size_t stride) {
    auto s_auto = aero_rl::create_solver(backend, cfg);
    auto s_ref = aero_rl::create_solver(backend, cfg);
    s_auto->set_obstacle_mask(mask.data(), mask.size());
    s_ref->set_obstacle_mask(mask.data(), mask.size());
    s_auto->reset();
    s_ref->reset();

    // Verify invalid sampling arguments throw std::invalid_argument.
    for (const auto& [t, w, st] : std::vector<std::array<std::size_t, 3>>{
             {0, 1, 1}, {10, 0, 1}, {10, 11, 1}, {10, 5, 0}, {10, 5, 6}}) {
        bool threw = false;
        try {
            (void)s_auto->step_and_sample_forces(t, w, st);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        AERO_CHECK(threw);
    }

    const auto got = s_auto->step_and_sample_forces(total_steps, window, stride);
    const auto ref = manual_sample_forces(*s_ref, total_steps, window, stride);
    AERO_CHECK(!got.diverged && !s_auto->is_diverged());
    AERO_CHECK(s_auto->step_count() == total_steps);
    AERO_CHECK(got.sample_count == ref.sample_count);

    constexpr double kTol = 1e-11;
    AERO_CHECK(std::abs(got.fx_mean - ref.fx_mean) < kTol);
    AERO_CHECK(std::abs(got.fy_mean - ref.fy_mean) < kTol);
    AERO_CHECK(std::abs(got.fz_mean - ref.fz_mean) < kTol);
    AERO_CHECK(std::abs(got.fx_rms - ref.fx_rms) < kTol);
    AERO_CHECK(std::abs(got.fy_rms - ref.fy_rms) < kTol);
    AERO_CHECK(std::abs(got.fz_rms - ref.fz_rms) < kTol);
    return 0;
}

int verify_force_stats_divergence(std::string_view backend, std::size_t nz) {
    aero_rl::SolverConfig cfg;
    cfg.nx = 24;
    cfg.ny = 16;
    cfg.nz = nz;
    cfg.nu = 1e-4f;
    cfg.u_inlet = 0.85f;
    cfg.collision = aero_rl::CollisionModel::BGK;

    auto solver = aero_rl::create_solver(backend, cfg);
    const auto mask = (nz > 1)
        ? aero_rl::test::make_sphere_mask(24, 16, nz, 8.0, 7.5, 7.5, 3.0)
        : aero_rl::test::make_cylinder_mask(24, 16, 8.0, 7.5, 3.0);
    solver->set_obstacle_mask(mask.data(), mask.size());
    solver->reset();

    const auto stats = solver->step_and_sample_forces(200, 120, 2);
    AERO_CHECK(stats.diverged && solver->is_diverged());
    AERO_CHECK(stats.sample_count == 0);
    AERO_CHECK(stats.fx_mean == 0.0 && stats.fy_mean == 0.0 && stats.fz_mean == 0.0);
    AERO_CHECK(stats.fx_rms == 0.0 && stats.fy_rms == 0.0 && stats.fz_rms == 0.0);
    const std::size_t stopped = solver->step_count();
    AERO_CHECK(stopped < 200);

    // Calling again on an already-diverged solver exits immediately without stepping.
    const auto again = solver->step_and_sample_forces(20, 10, 2);
    AERO_CHECK(again.diverged && again.sample_count == 0);
    AERO_CHECK(solver->step_count() == stopped);
    return 0;
}

} // namespace

int main() {
    for (const auto backend : aero_rl::available_backends()) {
        if (verify_smagorinsky_validation(backend) != 0) return 1;
        if (verify_zero_cs_exact_parity(backend) != 0) return 1;
        if (verify_les_mass_conservation(backend) != 0) return 1;
        if (verify_high_re_2d_les(backend) != 0) return 1;
        if (verify_high_re_3d_les(backend) != 0) return 1;

        aero_rl::SolverConfig cfg2;
        cfg2.nx = 64;
        cfg2.ny = 32;
        cfg2.nu = 0.015f;
        cfg2.u_inlet = 0.06f;
        cfg2.smagorinsky_cs = 0.14f;
        // Slightly off-center cylinder creates non-zero fy_mean and fy_rms.
        const auto mask2 = aero_rl::test::make_cylinder_mask(64, 32, 18.0, 16.5, 4.0);
        if (verify_force_stats_parity(backend, cfg2, mask2, 120, 40, 4) != 0) return 1;
        if (verify_force_stats_parity(backend, cfg2, mask2, 55, 25, 4) != 0) return 1;

        aero_rl::SolverConfig cfg3;
        cfg3.nx = 32;
        cfg3.ny = 20;
        cfg3.nz = 20;
        cfg3.nu = 0.02f;
        cfg3.u_inlet = 0.06f;
        cfg3.smagorinsky_cs = 0.14f;
        const auto mask3 = aero_rl::test::make_sphere_mask(32, 20, 20, 10.0, 10.5, 9.0, 3.0);
        if (verify_force_stats_parity(backend, cfg3, mask3, 60, 25, 4) != 0) return 1;

        if (verify_force_stats_divergence(backend, 1) != 0) return 1;
        if (verify_force_stats_divergence(backend, 16) != 0) return 1;
    }
    return 0;
}
