#include <algorithm>
#include <array>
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
#include "test_utils.hpp"

namespace {

using aero_rl::BodyWrenchResult;
using aero_rl::BoundaryCondition;
using aero_rl::CollisionModel;
using aero_rl::FieldView;
using aero_rl::Scalar;
using aero_rl::SolverConfig;
using aero_rl::WrenchResult;

double max_abs_diff(const FieldView& a, const FieldView& b) {
    double worst = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        worst = std::max(worst, std::abs(static_cast<double>(a.data[i]) - static_cast<double>(b.data[i])));
    }
    return worst;
}

double max_wrench_diff(const WrenchResult& a, const WrenchResult& b) {
    double d = 0.0;
    d = std::max(d, std::abs(a.fx - b.fx));
    d = std::max(d, std::abs(a.fy - b.fy));
    d = std::max(d, std::abs(a.fz - b.fz));
    d = std::max(d, std::abs(a.mx - b.mx));
    d = std::max(d, std::abs(a.my - b.my));
    d = std::max(d, std::abs(a.mz - b.mz));
    return d;
}

bool check_translation_identity(
    const WrenchResult& w1,
    const WrenchResult& w2,
    double x1, double y1, double z1,
    double x2, double y2, double z2,
    double tol) {
    // M(x2) = M(x1) - (x2 - x1) x F
    const double dx = x2 - x1;
    const double dy = y2 - y1;
    const double dz = z2 - z1;
    const double exp_mx = w1.mx - (dy * w1.fz - dz * w1.fy);
    const double exp_my = w1.my - (dz * w1.fx - dx * w1.fz);
    const double exp_mz = w1.mz - (dx * w1.fy - dy * w1.fx);
    return std::abs(w2.fx - w1.fx) < tol &&
           std::abs(w2.fy - w1.fy) < tol &&
           std::abs(w2.fz - w1.fz) < tol &&
           std::abs(w2.mx - exp_mx) < tol &&
           std::abs(w2.my - exp_my) < tol &&
           std::abs(w2.mz - exp_mz) < tol;
}

// ---------------------------------------------------------------------------
// 1. 6-DoF Wrench & Multi-Part uint8 Mask Verification (2D & 3D)
// ---------------------------------------------------------------------------

int verify_wrench_2d(std::string_view backend) {
    // (a) Centered symmetric cylinder in uniform flow -> |Mz| < 1e-6, translation identity < 1e-10.
    SolverConfig cfg;
    cfg.nx = 64;
    cfg.ny = 32;
    cfg.nu = 0.02f;
    cfg.u_inlet = 0.05f;
    cfg.boundary = BoundaryCondition::ChannelFreeSlip;

    const double cx = 18.0;
    const double cy = 0.5 * static_cast<double>(cfg.ny - 1);
    auto solver = aero_rl::create_solver(backend, cfg);
    const auto mask = aero_rl::test::make_cylinder_mask(cfg.nx, cfg.ny, cx, cy, 4.0);
    solver->set_obstacle_mask(mask.data(), mask.size());
    solver->reset();

    // Non-finite reference point must throw std::invalid_argument.
    const double nan_d = std::numeric_limits<double>::quiet_NaN();
    bool threw = false;
    try {
        (void)solver->compute_wrench(nan_d, 0.0);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    AERO_CHECK(threw);

    // step_count == 0 returns zero wrench and active body list [1] with zero wrench.
    const auto w0 = solver->compute_wrench(cx, cy);
    AERO_CHECK(w0.fx == 0.0 && w0.fy == 0.0 && w0.mz == 0.0);
    const auto bw0 = solver->compute_body_wrenches(cx, cy);
    AERO_CHECK(bw0.size() == 1 && bw0[0].body_id == 1);
    AERO_CHECK(bw0[0].wrench.fx == 0.0 && bw0[0].wrench.mz == 0.0);

    solver->step(120);
    AERO_CHECK(!solver->is_diverged());
    const auto f = solver->compute_forces();
    const auto w_center = solver->compute_wrench(cx, cy, 3.0);
    AERO_CHECK(w_center.fx > 0.0);
    AERO_CHECK(w_center.fz == 0.0 && w_center.mx == 0.0 && w_center.my == 0.0);
    AERO_CHECK(std::abs(w_center.fx - f.fx) < 1e-11);
    AERO_CHECK(std::abs(w_center.fy - f.fy) < 1e-11);
    AERO_CHECK(std::abs(w_center.mz) < 1e-6);

    const double ref2_x = 5.25;
    const double ref2_y = 2.75;
    const auto w_shifted = solver->compute_wrench(ref2_x, ref2_y);
    AERO_CHECK(check_translation_identity(w_center, w_shifted, cx, cy, 0.0, ref2_x, ref2_y, 0.0, 1e-10));

    // (b) Rotating cylinder (Ladd moving wall) -> angular impulse-momentum conservation,
    // negative steady viscous torque Mz opposing +Omega_z, and exact +/-Omega antisymmetry.
    SolverConfig rot_cfg = cfg;
    rot_cfg.nu = 0.10f;
    rot_cfg.u_inlet = 0.0f;
    rot_cfg.boundary = BoundaryCondition::ClosedBox;
    auto rot_pos = aero_rl::create_solver(backend, rot_cfg);
    auto rot_neg = aero_rl::create_solver(backend, rot_cfg);
    rot_pos->set_obstacle_mask(mask.data(), mask.size());
    rot_neg->set_obstacle_mask(mask.data(), mask.size());
    rot_pos->reset();
    rot_neg->reset();

    std::vector<std::size_t> wall_idx;
    std::vector<Scalar> wux_p, wuy_p, wux_n, wuy_n;
    const double omega = 0.015; // wall speed omega * R = 0.06
    for (std::size_t y = 0; y < cfg.ny; ++y) {
        for (std::size_t x = 0; x < cfg.nx; ++x) {
            const std::size_t idx = y * cfg.nx + x;
            if (mask[idx] != 0) {
                const double dx = static_cast<double>(x) - cx;
                const double dy = static_cast<double>(y) - cy;
                wall_idx.push_back(idx);
                wux_p.push_back(static_cast<Scalar>(-omega * dy));
                wuy_p.push_back(static_cast<Scalar>(+omega * dx));
                wux_n.push_back(static_cast<Scalar>(+omega * dy));
                wuy_n.push_back(static_cast<Scalar>(-omega * dx));
            }
        }
    }
    rot_pos->set_wall_velocity_cells(wall_idx.data(), wux_p.data(), wuy_p.data(), nullptr, wall_idx.size());
    rot_neg->set_wall_velocity_cells(wall_idx.data(), wux_n.data(), wuy_n.data(), nullptr, wall_idx.size());
    // Verify discrete angular impulse-momentum theorem over first 10 steps (before wall reflection).
    double ang_imp = 0.0;
    for (int t = 1; t <= 10; ++t) {
        rot_pos->step(1);
        ang_imp += -rot_pos->compute_wrench(cx, cy).mz;
    }
    double l_fluid = 0.0;
    const auto r_rot = rot_pos->density();
    const auto vx_rot = rot_pos->velocity_x();
    const auto vy_rot = rot_pos->velocity_y();
    for (std::size_t y = 0; y < cfg.ny; ++y) {
        for (std::size_t x = 0; x < cfg.nx; ++x) {
            const std::size_t idx = y * cfg.nx + x;
            if (mask[idx] == 0) {
                const double dx = static_cast<double>(x) - cx;
                const double dy = static_cast<double>(y) - cy;
                l_fluid += static_cast<double>(r_rot.data[idx]) *
                           (dx * static_cast<double>(vy_rot.data[idx]) -
                            dy * static_cast<double>(vx_rot.data[idx]));
            }
        }
    }
    AERO_CHECK(l_fluid > 1.0 && std::abs(ang_imp - l_fluid) / std::abs(l_fluid) < 1e-4);

    rot_pos->step(70);
    rot_neg->step(80);
    const auto wp = rot_pos->compute_wrench(cx, cy);
    const auto wn = rot_neg->compute_wrench(cx, cy);
    AERO_CHECK(!rot_pos->is_diverged() && !rot_neg->is_diverged());
    AERO_CHECK(wp.mz < -1e-2);
    AERO_CHECK(wn.mz > +1e-2);
    AERO_CHECK(std::abs(wp.mz + wn.mz) < 2e-6);
    AERO_CHECK(std::abs(wp.mz + wn.mz) / std::abs(wp.mz) < 1e-4);

    // (c) Multi-part uint8 mask (body_id = 1, 2, 7; parts 1 & 2 touch directly + snapshot test).
    std::vector<std::uint8_t> multi(cfg.nx * cfg.ny, 0);
    for (std::size_t y = 8; y < 14; ++y) {
        for (std::size_t x = 14; x < 18; ++x) multi[y * cfg.nx + x] = 1;
        for (std::size_t x = 18; x < 22; ++x) multi[y * cfg.nx + x] = 2; // touches body 1
    }
    for (std::size_t y = 18; y < 23; ++y) {
        for (std::size_t x = 28; x < 33; ++x) multi[y * cfg.nx + x] = 7;
    }

    auto ms = aero_rl::create_solver(backend, cfg);
    ms->set_obstacle_mask(multi.data(), multi.size());
    ms->reset();
    ms->step(140);
    ms->save_snapshot();
    ms->step(20);
    ms->restore_snapshot();
    ms->step(40);

    const auto total_w = ms->compute_wrench(10.5, 12.25);
    const auto total_f = ms->compute_forces();
    const auto parts = ms->compute_body_wrenches(10.5, 12.25);
    AERO_CHECK(parts.size() == 3);
    AERO_CHECK(parts[0].body_id == 1 && parts[1].body_id == 2 && parts[2].body_id == 7);

    WrenchResult sum_w{};
    for (const auto& p : parts) {
        sum_w.fx += p.wrench.fx;
        sum_w.fy += p.wrench.fy;
        sum_w.fz += p.wrench.fz;
        sum_w.mx += p.wrench.mx;
        sum_w.my += p.wrench.my;
        sum_w.mz += p.wrench.mz;
    }
    AERO_CHECK(max_wrench_diff(sum_w, total_w) < 1e-11);
    AERO_CHECK(std::abs(sum_w.fx - total_f.fx) < 1e-11);
    AERO_CHECK(std::abs(sum_w.fy - total_f.fy) < 1e-11);
    AERO_CHECK(parts[0].wrench.fx > 0.0 && parts[1].wrench.fx < 0.0);
    AERO_CHECK(parts[0].wrench.fx + parts[1].wrench.fx > 0.0 && parts[2].wrench.fx > 0.0);

    // Check translation identity on each individual body part.
    const auto parts_shifted = ms->compute_body_wrenches(25.0, 3.5);
    AERO_CHECK(parts_shifted.size() == 3);
    for (std::size_t k = 0; k < 3; ++k) {
        AERO_CHECK(check_translation_identity(
            parts[k].wrench, parts_shifted[k].wrench, 10.5, 12.25, 0.0, 25.0, 3.5, 0.0, 1e-10));
    }

    // Empty mask returns empty body list and zero wrench.
    std::vector<std::uint8_t> empty_mask(cfg.nx * cfg.ny, 0);
    ms->set_obstacle_mask(empty_mask.data(), empty_mask.size());
    AERO_CHECK(ms->compute_body_wrenches(0.0, 0.0).empty());
    AERO_CHECK(max_wrench_diff(ms->compute_wrench(0.0, 0.0), WrenchResult{}) == 0.0);
    return 0;
}

int verify_wrench_3d(std::string_view backend) {
    // (a) Centered symmetric 3D sphere -> |Mx|, |My|, |Mz| < 1e-6; translation identity < 1e-10.
    SolverConfig cfg;
    cfg.nx = 32;
    cfg.ny = 20;
    cfg.nz = 20;
    cfg.nu = 0.025f;
    cfg.u_inlet = 0.05f;
    cfg.boundary = BoundaryCondition::ChannelFreeSlip;

    const double cx = 11.0;
    const double cy = 0.5 * static_cast<double>(cfg.ny - 1);
    const double cz = 0.5 * static_cast<double>(cfg.nz - 1);
    const auto mask = aero_rl::test::make_sphere_mask(cfg.nx, cfg.ny, cfg.nz, cx, cy, cz, 3.5);

    auto solver = aero_rl::create_solver(backend, cfg);
    solver->set_obstacle_mask(mask.data(), mask.size());
    solver->reset();
    solver->step(60);
    AERO_CHECK(!solver->is_diverged());

    const auto f = solver->compute_forces();
    const auto w_center = solver->compute_wrench(cx, cy, cz);
    AERO_CHECK(w_center.fx > 0.0);
    AERO_CHECK(std::abs(w_center.fx - f.fx) < 1e-11);
    AERO_CHECK(std::abs(w_center.fy - f.fy) < 1e-11);
    AERO_CHECK(std::abs(w_center.fz - f.fz) < 1e-11);
    AERO_CHECK(std::abs(w_center.mx) < 1e-6);
    AERO_CHECK(std::abs(w_center.my) < 1e-6);
    AERO_CHECK(std::abs(w_center.mz) < 1e-6);

    const auto w_shifted = solver->compute_wrench(3.5, 1.25, 17.5);
    AERO_CHECK(check_translation_identity(w_center, w_shifted, cx, cy, cz, 3.5, 1.25, 17.5, 1e-10));

    // (b) Rotating 3D sphere about +y axis -> viscous torque My < 0 and exact antisymmetry.
    SolverConfig rot_cfg = cfg;
    rot_cfg.nu = 0.10f;
    rot_cfg.u_inlet = 0.0f;
    rot_cfg.boundary = BoundaryCondition::ClosedBox;
    auto rot_pos = aero_rl::create_solver(backend, rot_cfg);
    auto rot_neg = aero_rl::create_solver(backend, rot_cfg);
    rot_pos->set_obstacle_mask(mask.data(), mask.size());
    rot_neg->set_obstacle_mask(mask.data(), mask.size());
    rot_pos->reset();
    rot_neg->reset();

    std::vector<std::size_t> wall_idx;
    std::vector<Scalar> wux_p, wuy_p, wuz_p, wux_n, wuy_n, wuz_n;
    const double omega_y = 0.006; // Omega = (0, omega_y, 0) => u = Omega x r = (omega_y*dz, 0, -omega_y*dx)
    for (std::size_t z = 0; z < cfg.nz; ++z) {
        for (std::size_t y = 0; y < cfg.ny; ++y) {
            for (std::size_t x = 0; x < cfg.nx; ++x) {
                const std::size_t idx = (z * cfg.ny + y) * cfg.nx + x;
                if (mask[idx] != 0) {
                    const double dx = static_cast<double>(x) - cx;
                    const double dz = static_cast<double>(z) - cz;
                    wall_idx.push_back(idx);
                    wux_p.push_back(static_cast<Scalar>(+omega_y * dz));
                    wuy_p.push_back(0.0f);
                    wuz_p.push_back(static_cast<Scalar>(-omega_y * dx));
                    wux_n.push_back(static_cast<Scalar>(-omega_y * dz));
                    wuy_n.push_back(0.0f);
                    wuz_n.push_back(static_cast<Scalar>(+omega_y * dx));
                }
            }
        }
    }
    rot_pos->set_wall_velocity_cells(
        wall_idx.data(), wux_p.data(), wuy_p.data(), wuz_p.data(), wall_idx.size());
    rot_neg->set_wall_velocity_cells(
        wall_idx.data(), wux_n.data(), wuy_n.data(), wuz_n.data(), wall_idx.size());
    rot_pos->step(50);
    rot_neg->step(50);
    const auto wp = rot_pos->compute_wrench(cx, cy, cz);
    const auto wn = rot_neg->compute_wrench(cx, cy, cz);
    AERO_CHECK(wp.my < -1e-4 && wn.my > +1e-4);
    AERO_CHECK(std::abs(wp.my + wn.my) / std::abs(wp.my) < 1e-5);
    AERO_CHECK(std::abs(wp.mx) < 1e-6 && std::abs(wp.mz) < 1e-6);

    // (c) Multi-part 3D uint8 mask (body_id = 1, 2, 7; touching parts 1 & 2 + separate part 7).
    std::vector<std::uint8_t> multi(cfg.nx * cfg.ny * cfg.nz, 0);
    for (std::size_t z = 5; z < 11; ++z) {
        for (std::size_t y = 5; y < 10; ++y) {
            for (std::size_t x = 8; x < 11; ++x) multi[(z * cfg.ny + y) * cfg.nx + x] = 1;
            for (std::size_t x = 11; x < 14; ++x) multi[(z * cfg.ny + y) * cfg.nx + x] = 2;
        }
    }
    for (std::size_t z = 11; z < 16; ++z) {
        for (std::size_t y = 11; y < 15; ++y) {
            for (std::size_t x = 16; x < 20; ++x) multi[(z * cfg.ny + y) * cfg.nx + x] = 7;
        }
    }

    auto ms = aero_rl::create_solver(backend, cfg);
    ms->set_obstacle_mask(multi.data(), multi.size());
    ms->reset();
    ms->step(50);
    const auto total_w = ms->compute_wrench(12.5, 9.5, 9.5);
    const auto total_f = ms->compute_forces();
    const auto parts = ms->compute_body_wrenches(12.5, 9.5, 9.5);
    AERO_CHECK(parts.size() == 3);
    AERO_CHECK(parts[0].body_id == 1 && parts[1].body_id == 2 && parts[2].body_id == 7);

    WrenchResult sum_w{};
    for (const auto& p : parts) {
        sum_w.fx += p.wrench.fx;
        sum_w.fy += p.wrench.fy;
        sum_w.fz += p.wrench.fz;
        sum_w.mx += p.wrench.mx;
        sum_w.my += p.wrench.my;
        sum_w.mz += p.wrench.mz;
    }
    AERO_CHECK(max_wrench_diff(sum_w, total_w) < 1e-11);
    AERO_CHECK(std::abs(sum_w.fx - total_f.fx) < 1e-11);
    AERO_CHECK(std::abs(sum_w.fy - total_f.fy) < 1e-11);
    AERO_CHECK(std::abs(sum_w.fz - total_f.fz) < 1e-11);

    const auto parts_shifted = ms->compute_body_wrenches(1.0, 2.0, 3.0);
    for (std::size_t k = 0; k < 3; ++k) {
        AERO_CHECK(check_translation_identity(
            parts[k].wrench, parts_shifted[k].wrench, 12.5, 9.5, 9.5, 1.0, 2.0, 3.0, 1e-10));
    }
    return 0;
}

// ---------------------------------------------------------------------------
// 2. ChannelMovingGround Verification (2D, 3D, 2D Batched)
// ---------------------------------------------------------------------------

int verify_moving_ground(std::string_view backend) {
    // (a) 2D empty wind tunnel uniform flow fixed point over 200 steps (TRT and RR).
    for (const auto model : {CollisionModel::TRT, CollisionModel::RR}) {
        SolverConfig cfg2;
        cfg2.nx = 48;
        cfg2.ny = 24;
        cfg2.nu = 0.02f;
        cfg2.u_inlet = 0.06f;
        cfg2.rho0 = 1.0f;
        cfg2.collision = model;
        cfg2.boundary = BoundaryCondition::ChannelMovingGround;

        auto s2 = aero_rl::create_solver(backend, cfg2);
        s2->step(200);
        AERO_CHECK(!s2->is_diverged());
        const auto rho = s2->density();
        const auto ux = s2->velocity_x();
        const auto uy = s2->velocity_y();
        double max_drho = 0.0, max_dux = 0.0, max_duy = 0.0;
        for (std::size_t i = 0; i < rho.size(); ++i) {
            max_drho = std::max(max_drho, std::abs(static_cast<double>(rho.data[i] - cfg2.rho0)));
            max_dux = std::max(max_dux, std::abs(static_cast<double>(ux.data[i] - cfg2.u_inlet)));
            max_duy = std::max(max_duy, std::abs(static_cast<double>(uy.data[i])));
        }
        AERO_CHECK(max_drho < 5e-6);
        AERO_CHECK(max_dux < 5e-6);
        AERO_CHECK(max_duy < 5e-6);
    }

    // (b) 3D empty wind tunnel uniform flow fixed point over 200 steps (TRT and RR).
    for (const auto model : {CollisionModel::TRT, CollisionModel::RR}) {
        SolverConfig cfg3;
        cfg3.nx = 24;
        cfg3.ny = 12;
        cfg3.nz = 12;
        cfg3.nu = 0.025f;
        cfg3.u_inlet = 0.05f;
        cfg3.rho0 = 1.0f;
        cfg3.collision = model;
        cfg3.boundary = BoundaryCondition::ChannelMovingGround;

        auto s3 = aero_rl::create_solver(backend, cfg3);
        s3->step(200);
        AERO_CHECK(!s3->is_diverged());
        const auto rho = s3->density();
        const auto ux = s3->velocity_x();
        const auto uy = s3->velocity_y();
        const auto uz = s3->velocity_z();
        double max_drho = 0.0, max_dux = 0.0, max_duy = 0.0, max_duz = 0.0;
        for (std::size_t i = 0; i < rho.size(); ++i) {
            max_drho = std::max(max_drho, std::abs(static_cast<double>(rho.data[i] - cfg3.rho0)));
            max_dux = std::max(max_dux, std::abs(static_cast<double>(ux.data[i] - cfg3.u_inlet)));
            max_duy = std::max(max_duy, std::abs(static_cast<double>(uy.data[i])));
            max_duz = std::max(max_duz, std::abs(static_cast<double>(uz.data[i])));
        }
        AERO_CHECK(max_drho < 5e-6);
        AERO_CHECK(max_dux < 5e-6);
        AERO_CHECK(max_duy < 5e-6);
        AERO_CHECK(max_duz < 5e-6);
    }

    // (c) Physical contrast vs ChannelNoSlip for a near-ground obstacle (no upstream ground BL).
    SolverConfig mg_cfg;
    mg_cfg.nx = 64;
    mg_cfg.ny = 28;
    mg_cfg.nu = 0.02f;
    mg_cfg.u_inlet = 0.06f;
    mg_cfg.boundary = BoundaryCondition::ChannelMovingGround;
    auto ns_cfg = mg_cfg;
    ns_cfg.boundary = BoundaryCondition::ChannelNoSlip;

    // Obstacle positioned near the ground (y = 3..8, x = 26..36), far enough from x = 8 probe.
    std::vector<std::uint8_t> mask(mg_cfg.nx * mg_cfg.ny, 0);
    for (std::size_t y = 3; y <= 8; ++y) {
        for (std::size_t x = 26; x <= 36; ++x) {
            mask[y * mg_cfg.nx + x] = 1;
        }
    }
    auto s_mg = aero_rl::create_solver(backend, mg_cfg);
    auto s_ns = aero_rl::create_solver(backend, ns_cfg);
    s_mg->set_obstacle_mask(mask.data(), mask.size());
    s_ns->set_obstacle_mask(mask.data(), mask.size());
    s_mg->reset();
    s_ns->reset();
    s_mg->step(180);
    s_ns->step(180);
    AERO_CHECK(!s_mg->is_diverged() && !s_ns->is_diverged());

    const float ux_ground_mg = s_mg->velocity_x().data[0 * mg_cfg.nx + 10];
    const float ux_ground_ns = s_ns->velocity_x().data[0 * mg_cfg.nx + 10];
    AERO_CHECK(ux_ground_mg > 0.90f * mg_cfg.u_inlet);
    AERO_CHECK(ux_ground_ns < 0.65f * mg_cfg.u_inlet);
    AERO_CHECK(ux_ground_mg > ux_ground_ns + 0.015f);

    // (d) 2D Batched ChannelMovingGround + RR matches single-instance solver.
    SolverConfig bcfg = mg_cfg;
    bcfg.collision = CollisionModel::RR;
    bcfg.smagorinsky_cs = 0.12f;
    bcfg.sponge_width = 10;
    bcfg.sponge_strength = 0.4f;
    constexpr std::size_t kBatch = 3;
    auto batched = aero_rl::create_batched_solver(backend, bcfg, kBatch);
    std::vector<std::uint8_t> bmasks(kBatch * bcfg.nx * bcfg.ny, 0);
    for (std::size_t b = 0; b < kBatch; ++b) {
        for (std::size_t y = 2 + b; y <= 6 + b; ++y) {
            for (std::size_t x = 20; x <= 26; ++x) {
                bmasks[b * bcfg.nx * bcfg.ny + y * bcfg.nx + x] = static_cast<std::uint8_t>(b + 1);
            }
        }
    }
    batched->set_obstacle_masks(bmasks.data(), bmasks.size());
    batched->reset_all();
    batched->step(60);
    const auto bforces = batched->compute_forces();
    const auto bux = batched->velocity_x();
    for (std::size_t b = 0; b < kBatch; ++b) {
        auto single = aero_rl::create_solver(backend, bcfg);
        single->set_obstacle_mask(bmasks.data() + b * bcfg.nx * bcfg.ny, bcfg.nx * bcfg.ny);
        single->reset();
        single->step(60);
        const auto sf = single->compute_forces();
        AERO_CHECK(std::abs(bforces[b].fx - sf.fx) < 1e-10);
        AERO_CHECK(std::abs(bforces[b].fy - sf.fy) < 1e-10);
        const auto sux = single->velocity_x();
        const std::size_t off = b * bcfg.nx * bcfg.ny;
        for (std::size_t i = 0; i < bcfg.nx * bcfg.ny; ++i) {
            AERO_CHECK(std::abs(bux.data[off + i] - sux.data[i]) < 1e-6f);
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// 3. CollisionModel::RR Conservation, Fused Equivalence & High-Re Stability
// ---------------------------------------------------------------------------

int verify_rr_conservation_and_fusion(std::string_view backend) {
    // (a) 2D & 3D quiescent fixed point + Periodic & ClosedBox mass conservation.
    for (const std::size_t nz : {std::size_t{1}, std::size_t{12}}) {
        for (const auto bc : {BoundaryCondition::Periodic, BoundaryCondition::ClosedBox}) {
            SolverConfig cfg;
            cfg.nx = (nz == 1) ? 36 : 20;
            cfg.ny = (nz == 1) ? 20 : 12;
            cfg.nz = nz;
            cfg.nu = 0.015f;
            cfg.u_inlet = 0.0f;
            cfg.collision = CollisionModel::RR;
            cfg.boundary = bc;
            auto q = aero_rl::create_solver(backend, cfg);
            q->step(60);
            AERO_CHECK(!q->is_diverged());
            const auto rho = q->density();
            const auto ux = q->velocity_x();
            for (std::size_t i = 0; i < rho.size(); ++i) {
                AERO_CHECK(std::abs(rho.data[i] - 1.0f) < 1e-6f);
                AERO_CHECK(std::abs(ux.data[i]) < 1e-6f);
            }

            // Non-zero initial flow with obstacle + LES -> exact mass conservation.
            cfg.u_inlet = 0.06f;
            cfg.smagorinsky_cs = 0.14f;
            auto m = aero_rl::create_solver(backend, cfg);
            const auto mask = (nz == 1)
                ? aero_rl::test::make_cylinder_mask(cfg.nx, cfg.ny, 12.0, 9.5, 3.0)
                : aero_rl::test::make_sphere_mask(cfg.nx, cfg.ny, cfg.nz, 8.0, 5.5, 5.5, 2.5);
            m->set_obstacle_mask(mask.data(), mask.size());
            m->reset();
            const double m0 = m->total_mass();
            m->step(100);
            AERO_CHECK(!m->is_diverged());
            const double rel_mass = std::abs(m->total_mass() - m0) / m0;
            AERO_CHECK(rel_mass < 1e-5);
        }
    }

    // (b) 2D & 3D step(1)*N == step(N) with RR + LES + Sponge + MovingWall + ChannelMovingGround.
    for (const std::size_t nz : {std::size_t{1}, std::size_t{14}}) {
        SolverConfig cfg;
        cfg.nx = (nz == 1) ? 44 : 24;
        cfg.ny = (nz == 1) ? 24 : 14;
        cfg.nz = nz;
        cfg.nu = 0.012f;
        cfg.u_inlet = 0.06f;
        cfg.collision = CollisionModel::RR;
        cfg.boundary = BoundaryCondition::ChannelMovingGround;
        cfg.smagorinsky_cs = 0.14f;
        cfg.sponge_width = 8;
        cfg.sponge_strength = 0.5f;

        const auto mask = (nz == 1)
            ? aero_rl::test::make_cylinder_mask(cfg.nx, cfg.ny, 14.0, 9.0, 3.5)
            : aero_rl::test::make_sphere_mask(cfg.nx, cfg.ny, cfg.nz, 9.0, 6.5, 6.5, 2.5);

        std::vector<std::size_t> widx;
        std::vector<Scalar> wux, wuy, wuz;
        for (std::size_t i = 0; i < mask.size(); ++i) {
            if (mask[i] != 0) {
                widx.push_back(i);
                wux.push_back(0.01f);
                wuy.push_back(-0.015f);
                wuz.push_back(0.008f);
                if (widx.size() >= 12) break;
            }
        }

        for (const std::size_t n_steps : {std::size_t{15}, std::size_t{16}}) {
            auto s_fused = aero_rl::create_solver(backend, cfg);
            auto s_single = aero_rl::create_solver(backend, cfg);
            s_fused->set_obstacle_mask(mask.data(), mask.size());
            s_single->set_obstacle_mask(mask.data(), mask.size());
            s_fused->reset();
            s_single->reset();
            const Scalar* uz_ptr = (nz > 1) ? wuz.data() : nullptr;
            s_fused->set_wall_velocity_cells(widx.data(), wux.data(), wuy.data(), uz_ptr, widx.size());
            s_single->set_wall_velocity_cells(widx.data(), wux.data(), wuy.data(), uz_ptr, widx.size());

            s_fused->step(n_steps);
            for (std::size_t k = 0; k < n_steps; ++k) {
                s_single->step(1);
            }
            AERO_CHECK(!s_fused->is_diverged() && !s_single->is_diverged());
            AERO_CHECK(max_abs_diff(s_fused->density(), s_single->density()) < 1e-6);
            AERO_CHECK(max_abs_diff(s_fused->velocity_x(), s_single->velocity_x()) < 1e-6);
            AERO_CHECK(max_abs_diff(s_fused->velocity_y(), s_single->velocity_y()) < 1e-6);
            if (nz > 1) {
                AERO_CHECK(max_abs_diff(s_fused->velocity_z(), s_single->velocity_z()) < 1e-6);
            }
            const auto wf = s_fused->compute_wrench(10.0, 6.0, 6.0);
            const auto ws = s_single->compute_wrench(10.0, 6.0, 6.0);
            AERO_CHECK(max_wrench_diff(wf, ws) < 1e-6);
        }
    }
    return 0;
}

int verify_rr_high_re_stability(std::string_view backend) {
    // (a) 2D high-Re cylinder (Re = 1600, tau0 = 0.50135, low Smagorinsky Cs = 0.08):
    // BGK diverges rapidly while RR stays stably bounded with positive drag.
    {
        SolverConfig cfg;
        cfg.nx = 128;
        cfg.ny = 64;
        cfg.u_inlet = 0.06f;
        cfg.nu = 0.00045f; // Re = 0.06 * 12 / 0.00045 = 1600
        cfg.boundary = BoundaryCondition::ChannelFreeSlip;
        cfg.smagorinsky_cs = 0.08f;
        cfg.sponge_width = 12;
        cfg.sponge_strength = 0.5f;
        const auto mask = aero_rl::test::make_cylinder_mask(cfg.nx, cfg.ny, 32.0, 31.5, 6.0);

        cfg.collision = CollisionModel::BGK;
        auto bgk = aero_rl::create_solver(backend, cfg);
        bgk->set_obstacle_mask(mask.data(), mask.size());
        bgk->reset();
        bgk->step(600);
        AERO_CHECK(bgk->is_diverged());

        cfg.collision = CollisionModel::RR;
        auto rr = aero_rl::create_solver(backend, cfg);
        rr->set_obstacle_mask(mask.data(), mask.size());
        rr->reset();
        const auto stats = rr->step_and_sample_forces(600, 200, 5);
        AERO_CHECK(!rr->is_diverged() && !stats.diverged);
        AERO_CHECK(stats.fx_mean > 0.0 && std::isfinite(stats.fy_rms));
        std::cout << "[RR 2D " << backend << "] Re=1600 Cs=0.08 stable (BGK diverged at step "
                  << bgk->step_count() << "): fx_mean=" << stats.fx_mean << '\n';
    }

    // (b) 3D sphere at Re = 500 (D = 12, u = 0.06, nu = 0.00144, tau0 = 0.50432, low Cs = 0.08):
    // Both BGK and TRT diverge, while RR stays stable with symmetric zero torque and positive drag.
    {
        SolverConfig cfg;
        cfg.nx = 64;
        cfg.ny = 32;
        cfg.nz = 32;
        cfg.u_inlet = 0.06f;
        cfg.nu = 0.00144f; // Re = 0.06 * 12 / 0.00144 = 500
        cfg.boundary = BoundaryCondition::ChannelFreeSlip;
        cfg.smagorinsky_cs = 0.08f;
        cfg.sponge_width = 12;
        cfg.sponge_strength = 0.5f;
        const auto mask = aero_rl::test::make_sphere_mask(cfg.nx, cfg.ny, cfg.nz, 18.0, 15.5, 15.5, 6.0);

        for (const auto model : {CollisionModel::BGK, CollisionModel::TRT}) {
            cfg.collision = model;
            auto unstable = aero_rl::create_solver(backend, cfg);
            unstable->set_obstacle_mask(mask.data(), mask.size());
            unstable->reset();
            unstable->step(500);
            AERO_CHECK(unstable->is_diverged());
        }

        cfg.collision = CollisionModel::RR;
        auto rr = aero_rl::create_solver(backend, cfg);
        rr->set_obstacle_mask(mask.data(), mask.size());
        rr->reset();
        const auto stats = rr->step_and_sample_forces(500, 200, 5);
        AERO_CHECK(!rr->is_diverged() && !stats.diverged);
        std::cout << "[RR 3D " << backend << "] Re=500 Cs=0.08 sponge stable (BGK & TRT diverged): "
                  << "fx_mean=" << stats.fx_mean << '\n';
        AERO_CHECK(stats.fx_mean > 0.0 && std::isfinite(stats.fz_rms));
        const auto w = rr->compute_wrench(18.0, 15.5, 15.5);
        AERO_CHECK(std::isfinite(w.fx) && std::isfinite(w.mx) &&
                   std::isfinite(w.my) && std::isfinite(w.mz));
        AERO_CHECK(w.fx > 0.0);
    }
    return 0;
}

#ifdef AERO_RL_ENABLE_CUDA
int verify_cpu_cuda_parity() {
    // 2D parity: RR + LES + Sponge + ChannelMovingGround + MovingWall + Multi-part uint8 wrenches.
    {
        SolverConfig cfg;
        cfg.nx = 56;
        cfg.ny = 28;
        cfg.nu = 0.015f;
        cfg.u_inlet = 0.06f;
        cfg.collision = CollisionModel::RR;
        cfg.boundary = BoundaryCondition::ChannelMovingGround;
        cfg.smagorinsky_cs = 0.14f;
        cfg.sponge_width = 10;
        cfg.sponge_strength = 0.45f;

        std::vector<std::uint8_t> mask(cfg.nx * cfg.ny, 0);
        for (std::size_t y = 3; y < 8; ++y) {
            for (std::size_t x = 14; x < 18; ++x) mask[y * cfg.nx + x] = 1;
            for (std::size_t x = 18; x < 22; ++x) mask[y * cfg.nx + x] = 2;
        }
        for (std::size_t y = 12; y < 17; ++y) {
            for (std::size_t x = 26; x < 31; ++x) mask[y * cfg.nx + x] = 7;
        }

        std::vector<std::size_t> widx = {3 * cfg.nx + 15, 7 * cfg.nx + 20, 14 * cfg.nx + 28};
        std::vector<Scalar> wux = {0.01f, -0.008f, 0.012f};
        std::vector<Scalar> wuy = {0.005f, 0.012f, -0.01f};

        auto cpu = aero_rl::create_solver("cpu", cfg);
        auto gpu = aero_rl::create_solver("cuda", cfg);
        cpu->set_obstacle_mask(mask.data(), mask.size());
        gpu->set_obstacle_mask(mask.data(), mask.size());
        cpu->reset();
        gpu->reset();
        cpu->set_wall_velocity_cells(widx.data(), wux.data(), wuy.data(), nullptr, widx.size());
        gpu->set_wall_velocity_cells(widx.data(), wux.data(), wuy.data(), nullptr, widx.size());

        cpu->step(80);
        gpu->step(80);
        AERO_CHECK(!cpu->is_diverged() && !gpu->is_diverged());
        AERO_CHECK(max_abs_diff(cpu->density(), gpu->density()) < 1e-5);
        AERO_CHECK(max_abs_diff(cpu->velocity_x(), gpu->velocity_x()) < 1e-5);
        AERO_CHECK(max_abs_diff(cpu->velocity_y(), gpu->velocity_y()) < 1e-5);

        const auto wc = cpu->compute_wrench(16.0, 9.0);
        const auto wg = gpu->compute_wrench(16.0, 9.0);
        AERO_CHECK(max_wrench_diff(wc, wg) < 5e-5);

        const auto bc = cpu->compute_body_wrenches(16.0, 9.0);
        const auto bg = gpu->compute_body_wrenches(16.0, 9.0);
        AERO_CHECK(bc.size() == 3 && bg.size() == 3);
        for (std::size_t k = 0; k < 3; ++k) {
            AERO_CHECK(bc[k].body_id == bg[k].body_id);
            AERO_CHECK(max_wrench_diff(bc[k].wrench, bg[k].wrench) < 5e-5);
        }
    }

    // 3D parity: RR + LES + Sponge + ChannelMovingGround + MovingWall + Multi-part uint8 wrenches.
    {
        SolverConfig cfg;
        cfg.nx = 32;
        cfg.ny = 16;
        cfg.nz = 16;
        cfg.nu = 0.018f;
        cfg.u_inlet = 0.055f;
        cfg.collision = CollisionModel::RR;
        cfg.boundary = BoundaryCondition::ChannelMovingGround;
        cfg.smagorinsky_cs = 0.14f;
        cfg.sponge_width = 6;
        cfg.sponge_strength = 0.4f;

        std::vector<std::uint8_t> mask(cfg.nx * cfg.ny * cfg.nz, 0);
        for (std::size_t z = 4; z < 9; ++z) {
            for (std::size_t y = 2; y < 6; ++y) {
                for (std::size_t x = 8; x < 11; ++x) mask[(z * cfg.ny + y) * cfg.nx + x] = 1;
                for (std::size_t x = 11; x < 14; ++x) mask[(z * cfg.ny + y) * cfg.nx + x] = 2;
            }
        }
        for (std::size_t z = 9; z < 13; ++z) {
            for (std::size_t y = 7; y < 11; ++y) {
                for (std::size_t x = 14; x < 18; ++x) mask[(z * cfg.ny + y) * cfg.nx + x] = 7;
            }
        }

        std::vector<std::size_t> widx = {
            (5 * cfg.ny + 3) * cfg.nx + 9,
            (6 * cfg.ny + 4) * cfg.nx + 12,
            (10 * cfg.ny + 8) * cfg.nx + 16,
        };
        std::vector<Scalar> wux = {0.01f, -0.01f, 0.008f};
        std::vector<Scalar> wuy = {0.006f, 0.01f, -0.007f};
        std::vector<Scalar> wuz = {-0.005f, 0.008f, 0.009f};

        auto cpu = aero_rl::create_solver("cpu", cfg);
        auto gpu = aero_rl::create_solver("cuda", cfg);
        cpu->set_obstacle_mask(mask.data(), mask.size());
        gpu->set_obstacle_mask(mask.data(), mask.size());
        cpu->reset();
        gpu->reset();
        cpu->set_wall_velocity_cells(widx.data(), wux.data(), wuy.data(), wuz.data(), widx.size());
        gpu->set_wall_velocity_cells(widx.data(), wux.data(), wuy.data(), wuz.data(), widx.size());

        cpu->step(60);
        gpu->step(60);
        AERO_CHECK(!cpu->is_diverged() && !gpu->is_diverged());
        AERO_CHECK(max_abs_diff(cpu->density(), gpu->density()) < 1e-5);
        AERO_CHECK(max_abs_diff(cpu->velocity_x(), gpu->velocity_x()) < 1e-5);
        AERO_CHECK(max_abs_diff(cpu->velocity_y(), gpu->velocity_y()) < 1e-5);
        AERO_CHECK(max_abs_diff(cpu->velocity_z(), gpu->velocity_z()) < 1e-5);

        const auto wc = cpu->compute_wrench(11.5, 6.0, 7.5);
        const auto wg = gpu->compute_wrench(11.5, 6.0, 7.5);
        AERO_CHECK(max_wrench_diff(wc, wg) < 5e-5);

        const auto bc = cpu->compute_body_wrenches(11.5, 6.0, 7.5);
        const auto bg = gpu->compute_body_wrenches(11.5, 6.0, 7.5);
        AERO_CHECK(bc.size() == 3 && bg.size() == 3);
        for (std::size_t k = 0; k < 3; ++k) {
            AERO_CHECK(bc[k].body_id == bg[k].body_id);
            AERO_CHECK(max_wrench_diff(bc[k].wrench, bg[k].wrench) < 5e-5);
        }
    }
    return 0;
}
#endif

} // namespace

int main() {
    for (const auto backend : aero_rl::available_backends()) {
        if (verify_wrench_2d(backend) != 0) return 1;
        if (verify_wrench_3d(backend) != 0) return 1;
        if (verify_moving_ground(backend) != 0) return 1;
        if (verify_rr_conservation_and_fusion(backend) != 0) return 1;
        if (verify_rr_high_re_stability(backend) != 0) return 1;
    }
#ifdef AERO_RL_ENABLE_CUDA
    if (verify_cpu_cuda_parity() != 0) return 1;
#endif
    return 0;
}
