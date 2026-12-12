#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/batched_solver_interface.hpp"
#include "core/solver_interface.hpp"

namespace {

using aero_rl::BatchedFieldView;
using aero_rl::BoundaryCondition;
using aero_rl::CollisionModel;
using aero_rl::FieldView;
using aero_rl::ForceResult;
using aero_rl::ForceStats;
using aero_rl::IBatchedSolver;
using aero_rl::ISolver;
using aero_rl::Scalar;
using aero_rl::SolverConfig;

bool check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        return false;
    }
    return true;
}

template <typename Fn>
bool expect_throws_invalid_arg(Fn&& fn, const std::string& label) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return true;
    } catch (const std::exception& e) {
        std::cerr << "FAIL (" << label << "): wrong exception: " << e.what() << "\n";
        return false;
    }
    std::cerr << "FAIL (" << label << "): expected std::invalid_argument\n";
    return false;
}

template <typename Fn>
bool expect_throws_runtime_err(Fn&& fn, const std::string& label) {
    try {
        fn();
    } catch (const std::runtime_error&) {
        return true;
    } catch (const std::exception& e) {
        std::cerr << "FAIL (" << label << "): wrong exception: " << e.what() << "\n";
        return false;
    }
    std::cerr << "FAIL (" << label << "): expected std::runtime_error\n";
    return false;
}

std::vector<std::uint8_t> make_rect_mask(
    std::size_t nx, std::size_t ny,
    std::size_t x0, std::size_t x1, std::size_t y0, std::size_t y1) {
    std::vector<std::uint8_t> mask(nx * ny, 0);
    for (std::size_t y = y0; y < y1; ++y) {
        for (std::size_t x = x0; x < x1; ++x) {
            mask[y * nx + x] = 1;
        }
    }
    return mask;
}

double max_slice_diff(const BatchedFieldView& batched, std::size_t b, const FieldView& single) {
    const std::size_t n = single.nx * single.ny;
    const Scalar* bp = batched.data + b * n;
    double max_err = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        max_err = std::max(max_err, std::abs(static_cast<double>(bp[i]) - static_cast<double>(single.data[i])));
    }
    return max_err;
}

#ifdef AERO_RL_ENABLE_CUDA
double max_batched_diff(const BatchedFieldView& a, const BatchedFieldView& b_view) {
    const std::size_t total = a.size();
    double max_err = 0.0;
    for (std::size_t i = 0; i < total; ++i) {
        max_err = std::max(
            max_err,
            std::abs(static_cast<double>(a.data[i]) - static_cast<double>(b_view.data[i])));
    }
    return max_err;
}
#endif

bool test_factory_validation() {
    bool ok = true;
    SolverConfig cfg{};
    cfg.nx = 32;
    cfg.ny = 16;

    ok &= expect_throws_invalid_arg(
        [&]() { (void)aero_rl::create_batched_solver("cpu", cfg, 0); }, "batch_size==0");
    SolverConfig cfg3d = cfg;
    cfg3d.nz = 4;
    ok &= expect_throws_invalid_arg(
        [&]() { (void)aero_rl::create_batched_solver("cpu", cfg3d, 2); }, "3D batched rejected");
    SolverConfig cfg_bad_nz = cfg;
    cfg_bad_nz.nz = 0;
    ok &= expect_throws_invalid_arg(
        [&]() { (void)aero_rl::create_batched_solver("cpu", cfg_bad_nz, 2); }, "nz==0");
    ok &= expect_throws_invalid_arg(
        [&]() { (void)aero_rl::create_batched_solver("opencl", cfg, 2); }, "unknown backend");
#ifndef AERO_RL_ENABLE_CUDA
    ok &= expect_throws_runtime_err(
        [&]() { (void)aero_rl::create_batched_solver("cuda", cfg, 2); }, "cuda disabled");
#endif
    return ok;
}

bool test_heterogeneous_parity_against_single(
    const std::string& backend, BoundaryCondition bc, double field_tol, double force_tol) {
    constexpr std::size_t B = 4;
    SolverConfig cfg{};
    cfg.nx = 40;
    cfg.ny = 20;
    cfg.nu = 0.025f;
    cfg.u_inlet = (bc == BoundaryCondition::ClosedBox) ? 0.0f : 0.04f;
    cfg.collision = CollisionModel::TRT;
    cfg.boundary = bc;
    cfg.smagorinsky_cs = 0.14f;
    cfg.sponge_width = (bc == BoundaryCondition::ChannelFreeSlip || bc == BoundaryCondition::ChannelNoSlip) ? 8 : 0;
    cfg.sponge_strength = (cfg.sponge_width > 0) ? 0.4f : 0.0f;

    const std::size_t n = cfg.nx * cfg.ny;
    // All 4 masks share a 2x2 core block at x in [12, 14), y in [9, 11) so shared jet indices
    // are solid across every slot, while each slot adds distinct extra obstacle geometry.
    std::vector<std::vector<std::uint8_t>> masks(B);
    std::vector<std::uint8_t> flat_masks(B * n, 0);
    for (std::size_t b = 0; b < B; ++b) {
        masks[b] = make_rect_mask(cfg.nx, cfg.ny, 12, 14 + b, 9 - (b % 2), 11 + (b / 2));
        std::copy(masks[b].begin(), masks[b].end(), flat_masks.data() + b * n);
    }

    const std::vector<std::size_t> shared_idx = {
        9 * cfg.nx + 12, 9 * cfg.nx + 13, 10 * cfg.nx + 12, 10 * cfg.nx + 13};
    const std::size_t K = shared_idx.size();
    std::vector<Scalar> wall_ux(B * K, 0.0f);
    std::vector<Scalar> wall_uy(B * K, 0.0f);
    for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t k = 0; k < K; ++k) {
            wall_ux[b * K + k] = (b == 0) ? 0.0f : static_cast<Scalar>(0.015 * (b + 1));
            wall_uy[b * K + k] = (k < 2 ? 1.0f : -1.0f) * static_cast<Scalar>(0.02 * b);
        }
    }

    auto batched = aero_rl::create_batched_solver(backend, cfg, B);
    batched->set_obstacle_masks(flat_masks.data(), flat_masks.size());
    batched->set_wall_velocity_cells_batched(
        shared_idx.data(), wall_ux.data(), wall_uy.data(), nullptr, K);

    std::vector<std::unique_ptr<ISolver>> singles;
    for (std::size_t b = 0; b < B; ++b) {
        auto s = aero_rl::create_solver(backend, cfg);
        s->set_obstacle_mask(masks[b].data(), masks[b].size());
        s->set_wall_velocity_cells(
            shared_idx.data(), wall_ux.data() + b * K, wall_uy.data() + b * K, nullptr, K);
        singles.push_back(std::move(s));
    }

    // 1. Multi-step fused step() + compute_forces() + fields + total_masses().
    batched->step(25);
    for (auto& s : singles) {
        s->step(25);
    }

    bool ok = true;
    ok &= check(!batched->any_diverged(), backend + " heterogeneous parity diverged");
    const auto b_forces = batched->compute_forces();
    const auto b_masses = batched->total_masses();
    const auto b_rho = batched->density();
    const auto b_ux = batched->velocity_x();
    const auto b_uy = batched->velocity_y();
    for (std::size_t b = 0; b < B; ++b) {
        ok &= check(max_slice_diff(b_rho, b, singles[b]->density()) <= field_tol,
                    backend + " rho mismatch slot " + std::to_string(b));
        ok &= check(max_slice_diff(b_ux, b, singles[b]->velocity_x()) <= field_tol,
                    backend + " ux mismatch slot " + std::to_string(b));
        ok &= check(max_slice_diff(b_uy, b, singles[b]->velocity_y()) <= field_tol,
                    backend + " uy mismatch slot " + std::to_string(b));
        const auto sf = singles[b]->compute_forces();
        ok &= check(std::abs(b_forces[b].fx - sf.fx) <= force_tol &&
                        std::abs(b_forces[b].fy - sf.fy) <= force_tol,
                    backend + " force mismatch slot " + std::to_string(b));
        ok &= check(std::abs(b_masses[b] - singles[b]->total_mass()) <= force_tol,
                    backend + " mass mismatch slot " + std::to_string(b));
    }

    // 2. step_and_sample_forces with stride=1 and stride=5.
    for (const std::size_t stride : {std::size_t{1}, std::size_t{5}}) {
        const auto b_stats = batched->step_and_sample_forces(20, 15, stride);
        for (std::size_t b = 0; b < B; ++b) {
            const ForceStats ss = singles[b]->step_and_sample_forces(20, 15, stride);
            ok &= check(!b_stats[b].diverged && b_stats[b].sample_count == ss.sample_count,
                        backend + " ForceStats sample_count/diverged mismatch");
            ok &= check(std::abs(b_stats[b].fx_mean - ss.fx_mean) <= force_tol &&
                            std::abs(b_stats[b].fy_mean - ss.fy_mean) <= force_tol &&
                            std::abs(b_stats[b].fx_rms - ss.fx_rms) <= force_tol &&
                            std::abs(b_stats[b].fy_rms - ss.fy_rms) <= force_tol,
                        backend + " ForceStats values mismatch stride=" + std::to_string(stride));
        }
    }
    return ok;
}

bool test_divergence_isolation_and_snapshot_recovery(const std::string& backend) {
    constexpr std::size_t B = 4;
    SolverConfig cfg{};
    cfg.nx = 36;
    cfg.ny = 20;
    cfg.nu = 0.002f;
    cfg.u_inlet = 0.02f;
    cfg.collision = CollisionModel::BGK;
    cfg.boundary = BoundaryCondition::ChannelFreeSlip;

    // Put two solid blocks separated by a 1-cell fluid gap at x=17, y=10..11 so opposing
    // high-speed moving walls on slot 1 rapidly explode slot 1 while slots 0, 2, 3 remain healthy.
    std::vector<std::uint8_t> mask(cfg.nx * cfg.ny, 0);
    for (std::size_t y = 9; y <= 11; ++y) {
        mask[y * cfg.nx + 16] = 1;
        mask[y * cfg.nx + 18] = 1;
    }

    auto solver = aero_rl::create_batched_solver(backend, cfg, B);
    auto ref = aero_rl::create_batched_solver(backend, cfg, B);
    solver->set_obstacle_mask_all(mask.data(), mask.size());
    ref->set_obstacle_mask_all(mask.data(), mask.size());

    // Warm up cleanly and save a shared snapshot from slot 0 with a gentle active wall jet.
    const std::vector<std::size_t> jet_idx = {10 * cfg.nx + 16, 10 * cfg.nx + 18};
    std::vector<Scalar> gentle_ux(B * 2, 0.0f);
    std::vector<Scalar> gentle_uy(B * 2, 0.0f);
    for (std::size_t b = 0; b < B; ++b) {
        gentle_ux[b * 2 + 0] = 0.01f;
        gentle_ux[b * 2 + 1] = 0.01f;
    }
    solver->set_wall_velocity_cells_batched(
        jet_idx.data(), gentle_ux.data(), gentle_uy.data(), nullptr, 2);
    ref->set_wall_velocity_cells_batched(
        jet_idx.data(), gentle_ux.data(), gentle_uy.data(), nullptr, 2);
    solver->step(10);
    ref->step(10);
    solver->save_snapshot_from_env(0);

    bool ok = true;
    ok &= check(solver->has_snapshot(), backend + " has_snapshot should be true");
    ok &= check(!solver->any_diverged(), backend + " warmup diverged unexpectedly");

    // Inject extreme opposing jets (+0.49 vs -0.49) ONLY into slot 1.
    std::vector<Scalar> fault_ux = gentle_ux;
    fault_ux[1 * 2 + 0] = 0.49f;
    fault_ux[1 * 2 + 1] = -0.49f;
    solver->set_wall_velocity_cells_batched(
        jet_idx.data(), fault_ux.data(), gentle_uy.data(), nullptr, 2);

    // Advance until slot 1 diverges (typically < 30 steps).
    for (int round = 0; round < 10 && solver->diverged_flags()[1] == 0; ++round) {
        solver->step(25);
        ref->step(25);
    }

    const auto flags = solver->diverged_flags();
    ok &= check(flags == std::vector<std::uint8_t>({0, 1, 0, 0}),
                backend + " expected only slot 1 to diverge");
    ok &= check(solver->any_diverged(), backend + " any_diverged should be true");
    ok &= expect_throws_runtime_err(
        [&]() { solver->save_snapshot_from_env(1); },
        backend + " save_snapshot_from_env on diverged slot");

    // Verify slots 0, 2, 3 are bit-exact with uninterrupted reference `ref`.
    const auto s_rho = solver->density();
    const auto s_ux = solver->velocity_x();
    const auto s_uy = solver->velocity_y();
    const auto r_rho = ref->density();
    const auto r_ux = ref->velocity_x();
    const auto r_uy = ref->velocity_y();
    const std::size_t n = cfg.nx * cfg.ny;
    for (const std::size_t b : {std::size_t{0}, std::size_t{2}, std::size_t{3}}) {
        for (std::size_t i = 0; i < n; ++i) {
            if (s_rho.data[b * n + i] != r_rho.data[b * n + i] ||
                s_ux.data[b * n + i] != r_ux.data[b * n + i] ||
                s_uy.data[b * n + i] != r_uy.data[b * n + i]) {
                ok &= check(false, backend + " healthy slot " + std::to_string(b) +
                                       " perturbed by diverged slot 1");
                break;
            }
        }
    }

    // Verify step_and_sample_forces skips diverged slot 1 cleanly while sampling slots 0, 2, 3.
    const auto stats = solver->step_and_sample_forces(15, 10, 2);
    const auto ref_stats = ref->step_and_sample_forces(15, 10, 2);
    ok &= check(stats[1].diverged && stats[1].sample_count == 0,
                backend + " diverged slot ForceStats mismatch");
    for (const std::size_t b : {std::size_t{0}, std::size_t{2}, std::size_t{3}}) {
        ok &= check(!stats[b].diverged && stats[b].sample_count == ref_stats[b].sample_count,
                    backend + " healthy slot ForceStats count mismatch");
        ok &= check(std::abs(stats[b].fx_mean - ref_stats[b].fx_mean) < 1e-12 &&
                        std::abs(stats[b].fy_mean - ref_stats[b].fy_mean) < 1e-12,
                    backend + " healthy slot ForceStats diverged from ref");
    }

    // Capture slot 0 & 2 before selective restore of slots {1, 3}.
    const auto pre_counts = solver->step_counts();
    std::vector<Scalar> slot0_rho(solver->density().data, solver->density().data + n);
    std::vector<Scalar> slot2_ux(
        solver->velocity_x().data + 2 * n, solver->velocity_x().data + 3 * n);

    const std::vector<std::uint8_t> restore_mask = {0, 1, 0, 1};
    solver->restore_snapshot_masked(restore_mask.data(), B);

    ok &= check(!solver->any_diverged(), backend + " restore_snapshot_masked should heal slot 1");
    ok &= check(solver->diverged_flags() == std::vector<std::uint8_t>({0, 0, 0, 0}),
                backend + " diverged flags after restore");
    const auto post_counts = solver->step_counts();
    ok &= check(post_counts[0] == pre_counts[0] && post_counts[2] == pre_counts[2],
                backend + " unmasked slot step_counts changed");
    ok &= check(post_counts[1] == 10 && post_counts[3] == 10,
                backend + " restored slot step_counts != 10");

    // Unmasked slots 0 & 2 untouched; restored slots 1 & 3 identical to each other & healthy!
    const auto post_rho = solver->density();
    const auto post_ux = solver->velocity_x();
    for (std::size_t i = 0; i < n; ++i) {
        if (post_rho.data[i] != slot0_rho[i] || post_ux.data[2 * n + i] != slot2_ux[i]) {
            ok &= check(false, backend + " unmasked slot modified by restore_snapshot_masked");
            break;
        }
        if (post_rho.data[1 * n + i] != post_rho.data[3 * n + i] ||
            post_ux.data[1 * n + i] != post_ux.data[3 * n + i]) {
            ok &= check(false, backend + " restored slots 1 and 3 differ");
            break;
        }
    }

    // Verify restored slot 1 also restored the gentle snapshot wall velocity (does NOT re-diverge!).
    solver->step(20);
    ok &= check(!solver->any_diverged(), backend + " restored slot 1 still had stale fault wall");
    return ok;
}

bool test_masked_step_reset_and_single_env_mask(const std::string& backend) {
    constexpr std::size_t B = 4;
    SolverConfig cfg{};
    cfg.nx = 32;
    cfg.ny = 16;
    cfg.nu = 0.03f;
    cfg.u_inlet = 0.04f;
    cfg.boundary = BoundaryCondition::ChannelFreeSlip;

    const auto mask = make_rect_mask(cfg.nx, cfg.ny, 10, 12, 6, 10);
    auto batched = aero_rl::create_batched_solver(backend, cfg, B);
    auto single = aero_rl::create_solver(backend, cfg);
    batched->set_obstacle_mask_all(mask.data(), mask.size());
    single->set_obstacle_mask(mask.data(), mask.size());

    // Advance slot 0 by 1 (odd), 3 (odd), 4 (even) -> total 8; slot 1 by 8 via mask;
    // keep slots 2 & 3 inactive across odd and even step_masked calls, then advance slot 2 by 8.
    const std::vector<std::uint8_t> m01 = {1, 1, 0, 0};
    const std::vector<std::uint8_t> m0 = {1, 0, 0, 0};
    const std::vector<std::uint8_t> m1 = {0, 1, 0, 0};
    const std::vector<std::uint8_t> m2 = {0, 0, 1, 0};

    batched->step_masked(m01.data(), B, 1); // odd
    batched->step_masked(m0.data(), B, 3);  // odd > 1
    batched->step_masked(m1.data(), B, 7);  // odd
    batched->step_masked(m0.data(), B, 4);  // even -> slot 0 & 1 both at 8 steps
    batched->step_masked(m2.data(), B, 8);  // slot 2 advances from untouched t=0 -> 8 steps!
    single->step(8);

    bool ok = true;
    const auto counts = batched->step_counts();
    ok &= check(counts == std::vector<std::size_t>({8, 8, 8, 0}),
                backend + " step_masked counts mismatch");

    const auto b_rho = batched->density();
    const auto b_ux = batched->velocity_x();
    for (const std::size_t b : {std::size_t{0}, std::size_t{1}, std::size_t{2}}) {
        ok &= check(max_slice_diff(b_rho, b, single->density()) <= 1e-6,
                    backend + " step_masked rho mismatch slot " + std::to_string(b));
        ok &= check(max_slice_diff(b_ux, b, single->velocity_x()) <= 1e-6,
                    backend + " step_masked ux mismatch slot " + std::to_string(b));
    }

    // Slot 3 stayed at t=0: compute_forces()[3] must be {0, 0, 0}.
    const auto forces = batched->compute_forces();
    ok &= check(forces[3].fx == 0.0 && forces[3].fy == 0.0,
                backend + " zero-step slot 3 force should be zero");

    // reset_masked({1, 0, 0, 0}) resets only slot 0; set_obstacle_mask_env(2, ...) updates slot 2.
    batched->reset_masked(m0.data(), B);
    ok &= check(batched->step_counts() == std::vector<std::size_t>({0, 8, 8, 0}),
                backend + " reset_masked counts mismatch");
    ok &= check(max_slice_diff(batched->velocity_x(), 1, single->velocity_x()) <= 1e-6,
                backend + " reset_masked perturbed slot 1");

    const auto alt_mask = make_rect_mask(cfg.nx, cfg.ny, 14, 17, 5, 11);
    batched->set_obstacle_mask_env(2, alt_mask.data(), alt_mask.size());
    batched->clear_wall_velocities_masked(m1.data(), B);
    batched->step(5);
    ok &= check(!batched->any_diverged(), backend + " post-env-mask step diverged");
    return ok;
}

#ifdef AERO_RL_ENABLE_CUDA
bool test_cpu_vs_cuda_batched_parity() {
    constexpr std::size_t B = 4;
    SolverConfig cfg{};
    cfg.nx = 48;
    cfg.ny = 24;
    cfg.nu = 0.02f;
    cfg.u_inlet = 0.05f;
    cfg.collision = CollisionModel::TRT;
    cfg.boundary = BoundaryCondition::ChannelFreeSlip;
    cfg.smagorinsky_cs = 0.14f;
    cfg.sponge_width = 8;
    cfg.sponge_strength = 0.5f;

    const std::size_t n = cfg.nx * cfg.ny;
    std::vector<std::uint8_t> flat_masks(B * n, 0);
    for (std::size_t b = 0; b < B; ++b) {
        auto m = make_rect_mask(cfg.nx, cfg.ny, 12, 15 + b, 10, 14);
        std::copy(m.begin(), m.end(), flat_masks.data() + b * n);
    }
    const std::vector<std::size_t> jet_idx = {10 * cfg.nx + 13, 13 * cfg.nx + 13};
    std::vector<Scalar> wux(B * 2, 0.0f);
    std::vector<Scalar> wuy(B * 2, 0.0f);
    for (std::size_t b = 0; b < B; ++b) {
        wuy[b * 2 + 0] = static_cast<Scalar>(0.02 * (b + 1));
        wuy[b * 2 + 1] = -static_cast<Scalar>(0.02 * (b + 1));
    }

    auto cpu = aero_rl::create_batched_solver("cpu", cfg, B);
    auto gpu = aero_rl::create_batched_solver("cuda", cfg, B);
    cpu->set_obstacle_masks(flat_masks.data(), flat_masks.size());
    gpu->set_obstacle_masks(flat_masks.data(), flat_masks.size());
    cpu->set_wall_velocity_cells_batched(jet_idx.data(), wux.data(), wuy.data(), nullptr, 2);
    gpu->set_wall_velocity_cells_batched(jet_idx.data(), wux.data(), wuy.data(), nullptr, 2);

    const auto cpu_stats = cpu->step_and_sample_forces(40, 20, 2);
    const auto gpu_stats = gpu->step_and_sample_forces(40, 20, 2);

    bool ok = true;
    ok &= check(max_batched_diff(cpu->density(), gpu->density()) <= 2e-6,
                "CPU vs CUDA batched rho parity");
    ok &= check(max_batched_diff(cpu->velocity_x(), gpu->velocity_x()) <= 2e-6,
                "CPU vs CUDA batched ux parity");
    ok &= check(max_batched_diff(cpu->velocity_y(), gpu->velocity_y()) <= 2e-6,
                "CPU vs CUDA batched uy parity");
    for (std::size_t b = 0; b < B; ++b) {
        ok &= check(!cpu_stats[b].diverged && !gpu_stats[b].diverged,
                    "CPU vs CUDA batched ForceStats diverged");
        ok &= check(std::abs(cpu_stats[b].fx_mean - gpu_stats[b].fx_mean) <= 1e-5 &&
                        std::abs(cpu_stats[b].fy_mean - gpu_stats[b].fy_mean) <= 1e-5 &&
                        std::abs(cpu_stats[b].fx_rms - gpu_stats[b].fx_rms) <= 1e-5 &&
                        std::abs(cpu_stats[b].fy_rms - gpu_stats[b].fy_rms) <= 1e-5,
                    "CPU vs CUDA batched ForceStats mismatch slot " + std::to_string(b));
    }
    return ok;
}

bool test_cuda_l2_chunked_batch_parity() {
    // B=16 on 320x128 (~48 MB working set) exercises multi-chunk L2 batch tiling on odd & even steps.
    constexpr std::size_t B = 16;
    SolverConfig cfg{};
    cfg.nx = 320;
    cfg.ny = 128;
    cfg.nu = 0.02f;
    cfg.u_inlet = 0.05f;
    cfg.boundary = BoundaryCondition::ChannelFreeSlip;

    const auto mask = make_rect_mask(cfg.nx, cfg.ny, 78, 86, 60, 68);
    auto batched = aero_rl::create_batched_solver("cuda", cfg, B);
    auto single = aero_rl::create_solver("cuda", cfg);
    batched->set_obstacle_mask_all(mask.data(), mask.size());
    single->set_obstacle_mask(mask.data(), mask.size());

    // Odd-step masked advance across multiple L2 chunks (active slots even-indexed, inactive odd).
    std::vector<std::uint8_t> active(B, 0);
    for (std::size_t b = 0; b < B; b += 2) {
        active[b] = 1;
    }
    batched->step_masked(active.data(), B, 5);
    single->step(5);

    bool ok = true;
    const auto b_ux = batched->velocity_x();
    for (std::size_t b = 0; b < B; b += 2) {
        ok &= check(max_slice_diff(b_ux, b, single->velocity_x()) <= 1e-6,
                    "L2-chunked odd step_masked active slot mismatch");
    }
    // Inactive slots (odd indices) must still match t=0 uniform inlet/solid equilibrium.
    const std::size_t n = cfg.nx * cfg.ny;
    for (std::size_t b = 1; b < B; b += 2) {
        ok &= check(batched->step_counts()[b] == 0, "L2-chunked inactive count != 0");
        ok &= check(std::abs(b_ux.data[b * n + 10] - cfg.u_inlet) <= 1e-6,
                    "L2-chunked odd step_masked perturbed inactive slot");
    }

    // Now advance all B=16 slots with step_and_sample_forces (odd total_steps=7).
    const auto stats = batched->step_and_sample_forces(7, 6, 2);
    const auto single_stats = single->step_and_sample_forces(7, 6, 2);
    for (std::size_t b = 0; b < B; b += 2) {
        ok &= check(!stats[b].diverged && stats[b].sample_count == 3,
                    "L2-chunked step_and_sample_forces count mismatch");
        ok &= check(std::abs(stats[b].fx_mean - single_stats.fx_mean) <= 1e-5 &&
                        std::abs(stats[b].fy_mean - single_stats.fy_mean) <= 1e-5,
                    "L2-chunked step_and_sample_forces value mismatch");
    }
    return ok;
}
#endif

} // namespace

int main() {
    bool ok = true;
    ok &= test_factory_validation();

    const std::vector<BoundaryCondition> all_bcs = {
        BoundaryCondition::ChannelFreeSlip,
        BoundaryCondition::ChannelNoSlip,
        BoundaryCondition::Periodic,
        BoundaryCondition::ClosedBox,
    };

    for (const auto bc : all_bcs) {
        ok &= test_heterogeneous_parity_against_single("cpu", bc, 1e-6, 1e-6);
    }
    ok &= test_divergence_isolation_and_snapshot_recovery("cpu");
    ok &= test_masked_step_reset_and_single_env_mask("cpu");

#ifdef AERO_RL_ENABLE_CUDA
    for (const auto bc : all_bcs) {
        ok &= test_heterogeneous_parity_against_single("cuda", bc, 2e-6, 1e-5);
    }
    ok &= test_divergence_isolation_and_snapshot_recovery("cuda");
    ok &= test_masked_step_reset_and_single_env_mask("cuda");
    ok &= test_cpu_vs_cuda_batched_parity();
    ok &= test_cuda_l2_chunked_batch_parity();
#endif

    if (!ok) {
        return 1;
    }
    std::cout << "test_batched_solver PASSED\n";
    return 0;
}
