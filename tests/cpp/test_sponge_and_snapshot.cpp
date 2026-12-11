#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "core/solver_interface.hpp"
#include "test_utils.hpp"

namespace {

int verify_validation_and_zero_regression(std::string_view backend) {
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();

    for (const std::size_t nz : {std::size_t{1}, std::size_t{8}}) {
        for (const std::size_t bad_w : {std::size_t{16}, std::size_t{20}}) {
            aero_rl::SolverConfig cfg;
            cfg.nx = 16;
            cfg.ny = 12;
            cfg.nz = nz;
            cfg.sponge_width = bad_w;
            cfg.sponge_strength = 0.5f;
            bool threw = false;
            try {
                (void)aero_rl::create_solver(backend, cfg);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            AERO_CHECK(threw);
        }
        for (const float bad_s : {-0.1f, nan_v, inf_v}) {
            aero_rl::SolverConfig cfg;
            cfg.nx = 16;
            cfg.ny = 12;
            cfg.nz = nz;
            cfg.sponge_width = 4;
            cfg.sponge_strength = bad_s;
            bool threw = false;
            try {
                (void)aero_rl::create_solver(backend, cfg);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            AERO_CHECK(threw);
        }

        aero_rl::SolverConfig cfg;
        cfg.nx = 16;
        cfg.ny = 12;
        cfg.nz = nz;
        auto solver = aero_rl::create_solver(backend, cfg);
        AERO_CHECK(!solver->has_snapshot());

        bool restore_threw = false;
        try {
            solver->restore_snapshot();
        } catch (const std::runtime_error&) {
            restore_threw = true;
        }
        AERO_CHECK(restore_threw);

        std::vector<std::uint8_t> mask(cfg.nx * cfg.ny * cfg.nz, 0);
        const std::size_t solid0 = 5;
        const std::size_t solid1 = 6;
        const std::size_t fluid_cell = 7;
        mask[solid0] = 1;
        mask[solid1] = 1;
        solver->set_obstacle_mask(mask.data(), mask.size());

        const aero_rl::Scalar z0 = 0.0f;
        const aero_rl::Scalar uz_arr[2] = {0.0f, 0.0f};
        const aero_rl::Scalar* uz_ptr = (nz > 1) ? &z0 : nullptr;

        auto expect_wall_err = [&](const std::size_t* idx, const aero_rl::Scalar* ux,
                                   const aero_rl::Scalar* uy, const aero_rl::Scalar* uz,
                                   std::size_t cnt) {
            bool threw = false;
            try {
                solver->set_wall_velocity_cells(idx, ux, uy, uz, cnt);
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            return threw;
        };

        const std::size_t oob = cfg.nx * cfg.ny * cfg.nz;
        const aero_rl::Scalar ok_u = 0.05f;
        const aero_rl::Scalar fast_u = 0.55f;
        AERO_CHECK(expect_wall_err(&oob, &ok_u, &z0, uz_ptr, 1));
        AERO_CHECK(expect_wall_err(&fluid_cell, &ok_u, &z0, uz_ptr, 1));
        AERO_CHECK(expect_wall_err(&solid0, &nan_v, &z0, uz_ptr, 1));
        AERO_CHECK(expect_wall_err(&solid0, &fast_u, &z0, uz_ptr, 1));
        AERO_CHECK(expect_wall_err(nullptr, &ok_u, &z0, uz_ptr, 1));
        const std::size_t dup_idx[2] = {solid0, solid0};
        const aero_rl::Scalar ok_pair[2] = {0.02f, 0.02f};
        AERO_CHECK(expect_wall_err(dup_idx, ok_pair, uz_arr, (nz > 1) ? uz_arr : nullptr, 2));
        if (nz == 1) {
            AERO_CHECK(expect_wall_err(&solid0, &ok_u, &z0, &ok_u, 1));
        } else {
            AERO_CHECK(expect_wall_err(&solid0, &ok_u, &z0, nullptr, 1));
        }
    }

    // Zero-sponge + stationary walls matches default config bit-for-bit.
    aero_rl::SolverConfig cfg_def;
    cfg_def.nx = 32;
    cfg_def.ny = 20;
    auto cfg_zero = cfg_def;
    cfg_zero.sponge_width = 0;
    cfg_zero.sponge_strength = 0.0f;
    auto s_a = aero_rl::create_solver(backend, cfg_def);
    auto s_b = aero_rl::create_solver(backend, cfg_zero);
    const auto mask = aero_rl::test::make_cylinder_mask(32, 20, 10.0, 9.5, 3.0);
    s_a->set_obstacle_mask(mask.data(), mask.size());
    s_b->set_obstacle_mask(mask.data(), mask.size());
    s_a->reset();
    s_b->reset();
    s_a->step(40);
    s_b->step(40);
    for (std::size_t i = 0; i < s_a->density().size(); ++i) {
        AERO_CHECK(s_a->density().data[i] == s_b->density().data[i]);
        AERO_CHECK(s_a->velocity_x().data[i] == s_b->velocity_x().data[i]);
    }
    return 0;
}

int verify_sponge_outlet(std::string_view backend) {
    // Quiescent and uniform plug flow must stay exact under east-outlet sponge (2D & 3D).
    for (const std::size_t nz : {std::size_t{1}, std::size_t{12}}) {
        for (const float u : {0.0f, 0.05f}) {
            aero_rl::SolverConfig cfg;
            cfg.nx = 32;
            cfg.ny = 16;
            cfg.nz = nz;
            cfg.nu = 0.02f;
            cfg.u_inlet = u;
            cfg.sponge_width = 10;
            cfg.sponge_strength = 0.6f;
            auto solver = aero_rl::create_solver(backend, cfg);
            solver->step(80);
            AERO_CHECK(!solver->is_diverged());
            const auto r = solver->density();
            const auto vx = solver->velocity_x();
            const auto vy = solver->velocity_y();
            for (std::size_t i = 0; i < r.size(); ++i) {
                AERO_CHECK(std::abs(r.data[i] - 1.0f) < 1e-5f);
                AERO_CHECK(std::abs(vx.data[i] - u) < 1e-5f);
                AERO_CHECK(std::abs(vy.data[i]) < 1e-5f);
            }
        }
    }

    // 2D unsteady cylinder wake with sponge (both laminar TRT and TRT + LES).
    const auto mask2 = aero_rl::test::make_cylinder_mask(128, 48, 28.0, 24.5, 5.0);
    for (const float cs : {0.0f, 0.14f}) {
        aero_rl::SolverConfig cfg;
        cfg.nx = 128;
        cfg.ny = 48;
        cfg.nu = 0.004f;
        cfg.u_inlet = 0.06f;
        cfg.smagorinsky_cs = cs;
        cfg.sponge_width = 20;
        cfg.sponge_strength = 0.8f;
        auto s = aero_rl::create_solver(backend, cfg);
        s->set_obstacle_mask(mask2.data(), mask2.size());
        s->reset();
        const auto st = s->step_and_sample_forces(400, 100, 5);
        AERO_CHECK(!st.diverged && !s->is_diverged() && st.fx_mean > 0.0);
        for (std::size_t i = 0; i < s->density().size(); ++i) {
            AERO_CHECK(s->density().data[i] > 0.85f && s->density().data[i] < 1.15f);
        }
    }

    // 3D sphere wake with sponge + LES.
    aero_rl::SolverConfig cfg3;
    cfg3.nx = 48;
    cfg3.ny = 24;
    cfg3.nz = 24;
    cfg3.nu = 0.008f;
    cfg3.u_inlet = 0.06f;
    cfg3.smagorinsky_cs = 0.14f;
    cfg3.sponge_width = 10;
    cfg3.sponge_strength = 0.6f;
    const auto mask3 = aero_rl::test::make_sphere_mask(48, 24, 24, 14.0, 11.5, 11.5, 3.5);
    auto s3 = aero_rl::create_solver(backend, cfg3);
    s3->set_obstacle_mask(mask3.data(), mask3.size());
    s3->reset();
    const auto st3 = s3->step_and_sample_forces(150, 50, 5);
    AERO_CHECK(!st3.diverged && !s3->is_diverged() && st3.fx_mean > 0.0);
    return 0;
}

int verify_snapshot_restore(std::string_view backend, std::size_t nz) {
    aero_rl::SolverConfig cfg;
    cfg.nx = 40;
    cfg.ny = 20;
    cfg.nz = nz;
    cfg.nu = 0.02f;
    cfg.u_inlet = 0.05f;
    cfg.sponge_width = 8;
    cfg.sponge_strength = 0.4f;

    auto solver = aero_rl::create_solver(backend, cfg);
    const auto mask = (nz > 1)
        ? aero_rl::test::make_sphere_mask(40, 20, nz, 12.0, 9.5, 9.5, 3.0)
        : aero_rl::test::make_cylinder_mask(40, 20, 12.0, 9.5, 3.0);
    solver->set_obstacle_mask(mask.data(), mask.size());
    solver->reset();

    std::vector<std::size_t> w_idx;
    std::vector<aero_rl::Scalar> w_ux, w_uy, w_uz;
    for (std::size_t i = 0; i < mask.size() && w_idx.size() < 6; ++i) {
        if (mask[i] != 0) {
            w_idx.push_back(i);
            w_ux.push_back(0.01f);
            w_uy.push_back(0.02f);
            w_uz.push_back(0.0f);
        }
    }
    solver->set_wall_velocity_cells(
        w_idx.data(), w_ux.data(), w_uy.data(), (nz > 1) ? w_uz.data() : nullptr, w_idx.size());
    solver->step(40);

    solver->save_snapshot();
    AERO_CHECK(solver->has_snapshot());

    const auto ref_stats = solver->step_and_sample_forces(30, 15, 3);
    const auto ref_r = solver->density();
    const auto ref_ux = solver->velocity_x();
    std::vector<aero_rl::Scalar> expected_rho(ref_r.data, ref_r.data + ref_r.size());
    std::vector<aero_rl::Scalar> expected_ux(ref_ux.data, ref_ux.data + ref_ux.size());

    solver->step(25);
    std::vector<std::uint8_t> empty_mask(mask.size(), 0);
    solver->set_obstacle_mask(empty_mask.data(), empty_mask.size());
    solver->step(10);

    solver->restore_snapshot();
    AERO_CHECK(!solver->is_diverged() && solver->step_count() == 40);

    const auto got_stats = solver->step_and_sample_forces(30, 15, 3);
    const auto got_r = solver->density();
    const auto got_ux = solver->velocity_x();
    for (std::size_t i = 0; i < expected_rho.size(); ++i) {
        AERO_CHECK(got_r.data[i] == expected_rho[i]);
        AERO_CHECK(got_ux.data[i] == expected_ux[i]);
    }
    AERO_CHECK(std::abs(got_stats.fx_mean - ref_stats.fx_mean) < 1e-12);
    AERO_CHECK(std::abs(got_stats.fy_mean - ref_stats.fy_mean) < 1e-12);

    // Divergence recovery: save_snapshot() throws when diverged; restore_snapshot() clears it.
    aero_rl::SolverConfig unstable;
    unstable.nx = 24;
    unstable.ny = 16;
    unstable.nz = nz;
    unstable.nu = 1e-4f;
    unstable.u_inlet = 0.85f;
    unstable.collision = aero_rl::CollisionModel::BGK;
    auto div_solver = aero_rl::create_solver(backend, unstable);
    const auto dmask = (nz > 1)
        ? aero_rl::test::make_sphere_mask(24, 16, nz, 8.0, 7.5, 7.5, 3.0)
        : aero_rl::test::make_cylinder_mask(24, 16, 8.0, 7.5, 3.0);
    div_solver->set_obstacle_mask(dmask.data(), dmask.size());
    div_solver->reset();
    div_solver->save_snapshot();
    div_solver->step(200);
    AERO_CHECK(div_solver->is_diverged());

    bool save_threw = false;
    try {
        div_solver->save_snapshot();
    } catch (const std::runtime_error&) {
        save_threw = true;
    }
    AERO_CHECK(save_threw);

    div_solver->restore_snapshot();
    AERO_CHECK(!div_solver->is_diverged() && div_solver->step_count() == 0);
    return 0;
}

} // namespace

int main() {
    for (const auto backend : aero_rl::available_backends()) {
        if (verify_validation_and_zero_regression(backend) != 0) return 1;
        if (verify_sponge_outlet(backend) != 0) return 1;
        if (verify_snapshot_restore(backend, 1) != 0) return 1;
        if (verify_snapshot_restore(backend, 20) != 0) return 1;
    }
    return 0;
}
