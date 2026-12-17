#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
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

constexpr std::array<int, 9> kCx = {0, 1, 0, -1, 0, 1, -1, -1, 1};
constexpr std::array<int, 9> kCy = {0, 0, 1, 0, -1, 1, 1, -1, -1};

struct CurvedLinks {
    std::vector<std::size_t> cells;
    std::vector<std::uint8_t> dirs;
    std::vector<Scalar> q;
};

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

double max_slice_diff(const BatchedFieldView& batched, std::size_t b, const FieldView& single) {
    const std::size_t n = single.nx * single.ny;
    const Scalar* bp = batched.data + b * n;
    double max_err = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        max_err = std::max(
            max_err, std::abs(static_cast<double>(bp[i]) - static_cast<double>(single.data[i])));
    }
    return max_err;
}

#ifdef AERO_RL_ENABLE_CUDA
double max_batched_diff(const BatchedFieldView& a, const BatchedFieldView& b) {
    const std::size_t total = a.size();
    double max_err = 0.0;
    for (std::size_t i = 0; i < total; ++i) {
        max_err = std::max(
            max_err, std::abs(static_cast<double>(a.data[i]) - static_cast<double>(b.data[i])));
    }
    return max_err;
}
#endif

// Build a 2D analytical cylinder mask and exact circle-ray sub-grid wall distances q in (0, 1].
void build_cylinder_mask_and_links(
    std::size_t nx,
    std::size_t ny,
    double cx,
    double cy,
    double radius,
    bool periodic,
    std::vector<std::uint8_t>& mask,
    CurvedLinks& links,
    std::vector<std::size_t>& jet_cells) {
    mask.assign(nx * ny, 0);
    for (std::size_t y = 0; y < ny; ++y) {
        for (std::size_t x = 0; x < nx; ++x) {
            const double dx = static_cast<double>(x) - cx;
            const double dy = static_cast<double>(y) - cy;
            if (dx * dx + dy * dy <= radius * radius) {
                mask[y * nx + x] = 1;
            }
        }
    }

    links.cells.clear();
    links.dirs.clear();
    links.q.clear();
    const auto nx_s = static_cast<std::ptrdiff_t>(nx);
    const auto ny_s = static_cast<std::ptrdiff_t>(ny);

    for (std::ptrdiff_t y = 0; y < ny_s; ++y) {
        for (std::ptrdiff_t x = 0; x < nx_s; ++x) {
            const auto xf = static_cast<std::size_t>(y * nx_s + x);
            if (mask[xf] != 0) {
                continue;
            }
            for (int d = 1; d < 9; ++d) {
                std::ptrdiff_t sx = x + kCx[d];
                std::ptrdiff_t sy = y + kCy[d];
                if (periodic) {
                    sx = (sx + nx_s) % nx_s;
                    sy = (sy + ny_s) % ny_s;
                } else if (sx < 0 || sx >= nx_s || sy < 0 || sy >= ny_s) {
                    continue;
                }
                const auto xs = static_cast<std::size_t>(sy * nx_s + sx);
                if (mask[xs] == 0) {
                    continue;
                }
                const double ox = static_cast<double>(x) - cx;
                const double oy = static_cast<double>(y) - cy;
                const double dx = static_cast<double>(kCx[d]);
                const double dy = static_cast<double>(kCy[d]);
                const double a = dx * dx + dy * dy;
                const double b = 2.0 * (ox * dx + oy * dy);
                const double c = ox * ox + oy * oy - radius * radius;
                const double disc = std::max(0.0, b * b - 4.0 * a * c);
                double q = (-b - std::sqrt(disc)) / (2.0 * a);
                q = std::clamp(q, 1e-3, 1.0);
                links.cells.push_back(xf);
                links.dirs.push_back(static_cast<std::uint8_t>(d));
                links.q.push_back(static_cast<Scalar>(q));
            }
        }
    }

    // Pick top and bottom solid surface cells near x = round(cx) for synthetic jets.
    jet_cells.clear();
    const auto cx_col = static_cast<std::size_t>(std::llround(cx));
    std::size_t y_min = ny;
    std::size_t y_max = 0;
    for (std::size_t y = 0; y < ny; ++y) {
        if (mask[y * nx + cx_col] != 0) {
            y_min = std::min(y_min, y);
            y_max = std::max(y_max, y);
        }
    }
    if (y_min < y_max) {
        jet_cells.push_back(y_max * nx + cx_col);
        jet_cells.push_back(y_min * nx + cx_col);
    }
}

bool test_parity_with_single_instances(const std::string& backend) {
    bool ok = true;
    struct CaseSpec {
        const char* name;
        CollisionModel collision;
        BoundaryCondition bc;
        Scalar smag_cs;
        std::size_t sponge_w;
        Scalar sponge_s;
        bool use_jets;
    };
    const std::array<CaseSpec, 5> cases = {{
        {"TRT+LES+Sponge+FreeSlip+Jets", CollisionModel::TRT, BoundaryCondition::ChannelFreeSlip, 0.14f, 8, 0.4f, true},
        {"BGK+NoSlip+Jets", CollisionModel::BGK, BoundaryCondition::ChannelNoSlip, 0.0f, 0, 0.0f, true},
        {"RR+LES+Sponge+MovingGround+Jets", CollisionModel::RR, BoundaryCondition::ChannelMovingGround, 0.14f, 8, 0.4f, true},
        {"TRT+Periodic", CollisionModel::TRT, BoundaryCondition::Periodic, 0.0f, 0, 0.0f, false},
        {"TRT+ClosedBox+Jets", CollisionModel::TRT, BoundaryCondition::ClosedBox, 0.0f, 0, 0.0f, true},
    }};

    constexpr std::size_t kBatch = 4;
    for (const auto& cs : cases) {
        SolverConfig cfg{};
        cfg.nx = 48;
        cfg.ny = 24;
        cfg.nu = 0.025f;
        cfg.u_inlet = (cs.bc == BoundaryCondition::ClosedBox) ? 0.0f : 0.04f;
        cfg.collision = cs.collision;
        cfg.boundary = cs.bc;
        cfg.smagorinsky_cs = cs.smag_cs;
        cfg.sponge_width = cs.sponge_w;
        cfg.sponge_strength = cs.sponge_s;

        std::vector<std::uint8_t> mask;
        CurvedLinks links;
        std::vector<std::size_t> jets;
        build_cylinder_mask_and_links(
            cfg.nx, cfg.ny, 16.35, 11.72, 3.65, cs.bc == BoundaryCondition::Periodic,
            mask, links, jets);
        ok &= check(!links.cells.empty(), std::string(cs.name) + ": non-empty curved links");

        auto batched = aero_rl::create_batched_solver(backend, cfg, kBatch);
        batched->set_obstacle_mask_all(mask.data(), mask.size());
        batched->set_curved_boundary_links_all(
            links.cells.data(), links.dirs.data(), links.q.data(), links.cells.size());

        std::vector<std::unique_ptr<ISolver>> singles;
        singles.reserve(kBatch);
        for (std::size_t b = 0; b < kBatch; ++b) {
            auto s = aero_rl::create_solver(backend, cfg);
            s->set_obstacle_mask(mask.data(), mask.size());
            s->set_curved_boundary_links(
                links.cells.data(), links.dirs.data(), links.q.data(), links.cells.size());
            singles.push_back(std::move(s));
        }

        if (cs.use_jets && !jets.empty()) {
            const std::size_t k = jets.size();
            std::vector<Scalar> wux(kBatch * k, 0.0f);
            std::vector<Scalar> wuy(kBatch * k, 0.0f);
            for (std::size_t b = 0; b < kBatch; ++b) {
                const Scalar amp = 0.01f * static_cast<Scalar>(b + 1);
                wux[b * k + 0] = 0.004f * static_cast<Scalar>(b);
                wuy[b * k + 0] = amp;
                wuy[b * k + 1] = -amp;
                singles[b]->set_wall_velocity_cells(
                    jets.data(), wux.data() + b * k, wuy.data() + b * k, nullptr, k);
            }
            batched->set_wall_velocity_cells_batched(
                jets.data(), wux.data(), wuy.data(), nullptr, k);
        }

        // Odd then even step counts to exercise parity buffer swaps.
        batched->step(17);
        batched->step(12);
        for (auto& s : singles) {
            s->step(17);
            s->step(12);
        }

        const auto b_rho = batched->density();
        const auto b_ux = batched->velocity_x();
        const auto b_uy = batched->velocity_y();
        const auto b_forces = batched->compute_forces();
        const auto b_masses = batched->total_masses();
        for (std::size_t b = 0; b < kBatch; ++b) {
            const std::string tag = backend + "/" + cs.name + "/slot" + std::to_string(b);
            ok &= check(max_slice_diff(b_rho, b, singles[b]->density()) < 1e-6, tag + " rho");
            ok &= check(max_slice_diff(b_ux, b, singles[b]->velocity_x()) < 1e-6, tag + " ux");
            ok &= check(max_slice_diff(b_uy, b, singles[b]->velocity_y()) < 1e-6, tag + " uy");
            const ForceResult sf = singles[b]->compute_forces();
            ok &= check(std::abs(b_forces[b].fx - sf.fx) < 1e-6, tag + " fx");
            ok &= check(std::abs(b_forces[b].fy - sf.fy) < 1e-6, tag + " fy");
            ok &= check(std::abs(b_masses[b] - singles[b]->total_mass()) < 1e-5, tag + " mass");
        }

        // Unbroken fused step_and_sample_forces with stride=1 and stride=5.
        for (const std::size_t stride : {std::size_t{1}, std::size_t{5}}) {
            const std::size_t total_steps = (stride == 1) ? 15 : 20;
            const std::size_t window = (stride == 1) ? 10 : 15;
            const auto b_stats = batched->step_and_sample_forces(total_steps, window, stride);
            for (std::size_t b = 0; b < kBatch; ++b) {
                const ForceStats ss = singles[b]->step_and_sample_forces(total_steps, window, stride);
                const std::string tag = backend + "/" + cs.name + "/stride" + std::to_string(stride) +
                                        "/slot" + std::to_string(b);
                ok &= check(!b_stats[b].diverged && !ss.diverged, tag + " not diverged");
                ok &= check(b_stats[b].sample_count == ss.sample_count, tag + " sample_count");
                ok &= check(std::abs(b_stats[b].fx_mean - ss.fx_mean) < 1e-6, tag + " fx_mean");
                ok &= check(std::abs(b_stats[b].fy_mean - ss.fy_mean) < 1e-6, tag + " fy_mean");
                ok &= check(std::abs(b_stats[b].fx_rms - ss.fx_rms) < 1e-6, tag + " fx_rms");
                ok &= check(std::abs(b_stats[b].fy_rms - ss.fy_rms) < 1e-6, tag + " fy_rms");
            }
        }
        const auto post_forces = batched->compute_forces();
        for (std::size_t b = 0; b < kBatch; ++b) {
            const ForceResult sf = singles[b]->compute_forces();
            ok &= check(std::abs(post_forces[b].fx - sf.fx) < 1e-6,
                        backend + "/" + cs.name + " post-sample compute_forces fx");
            ok &= check(std::abs(post_forces[b].fy - sf.fy) < 1e-6,
                        backend + "/" + cs.name + " post-sample compute_forces fy");
        }
    }

    // Sanity check that Bouzidi curved boundary differs measurably from staircase half-way BB.
    SolverConfig cfg{};
    cfg.nx = 48;
    cfg.ny = 24;
    cfg.nu = 0.03f;
    cfg.u_inlet = 0.04f;
    std::vector<std::uint8_t> mask;
    CurvedLinks links;
    std::vector<std::size_t> jets;
    build_cylinder_mask_and_links(cfg.nx, cfg.ny, 16.35, 11.72, 3.65, false, mask, links, jets);
    auto b_stair = aero_rl::create_batched_solver(backend, cfg, 2);
    auto b_curv = aero_rl::create_batched_solver(backend, cfg, 2);
    b_stair->set_obstacle_mask_all(mask.data(), mask.size());
    b_curv->set_obstacle_mask_all(mask.data(), mask.size());
    b_curv->set_curved_boundary_links_all(
        links.cells.data(), links.dirs.data(), links.q.data(), links.cells.size());
    b_stair->step(30);
    b_curv->step(30);
    const double fx_diff = std::abs(b_curv->compute_forces()[0].fx - b_stair->compute_forces()[0].fx);
    ok &= check(fx_diff > 1e-4, backend + ": curved force differs from staircase");
    return ok;
}

#ifdef AERO_RL_ENABLE_CUDA
bool test_cpu_cuda_batched_parity() {
    bool ok = true;
    constexpr std::size_t kBatch = 4;
    SolverConfig cfg{};
    cfg.nx = 56;
    cfg.ny = 28;
    cfg.nu = 0.02f;
    cfg.u_inlet = 0.045f;
    cfg.collision = CollisionModel::RR;
    cfg.boundary = BoundaryCondition::ChannelFreeSlip;
    cfg.smagorinsky_cs = 0.14f;
    cfg.sponge_width = 10;
    cfg.sponge_strength = 0.5f;

    std::vector<std::uint8_t> mask;
    CurvedLinks links;
    std::vector<std::size_t> jets;
    build_cylinder_mask_and_links(cfg.nx, cfg.ny, 18.25, 13.65, 4.15, false, mask, links, jets);

    auto cpu_s = aero_rl::create_batched_solver("cpu", cfg, kBatch);
    auto gpu_s = aero_rl::create_batched_solver("cuda", cfg, kBatch);
    cpu_s->set_obstacle_mask_all(mask.data(), mask.size());
    gpu_s->set_obstacle_mask_all(mask.data(), mask.size());
    cpu_s->set_curved_boundary_links_all(
        links.cells.data(), links.dirs.data(), links.q.data(), links.cells.size());
    gpu_s->set_curved_boundary_links_all(
        links.cells.data(), links.dirs.data(), links.q.data(), links.cells.size());

    const std::size_t k = jets.size();
    std::vector<Scalar> wux(kBatch * k, 0.0f);
    std::vector<Scalar> wuy(kBatch * k, 0.0f);
    for (std::size_t b = 0; b < kBatch; ++b) {
        const Scalar amp = 0.008f * static_cast<Scalar>(b + 1);
        wuy[b * k + 0] = amp;
        wuy[b * k + 1] = -amp;
    }
    cpu_s->set_wall_velocity_cells_batched(jets.data(), wux.data(), wuy.data(), nullptr, k);
    gpu_s->set_wall_velocity_cells_batched(jets.data(), wux.data(), wuy.data(), nullptr, k);

    cpu_s->step(25);
    gpu_s->step(25);
    ok &= check(max_batched_diff(cpu_s->density(), gpu_s->density()) < 1e-6, "CPU-CUDA curved rho");
    ok &= check(max_batched_diff(cpu_s->velocity_x(), gpu_s->velocity_x()) < 1e-6, "CPU-CUDA curved ux");
    ok &= check(max_batched_diff(cpu_s->velocity_y(), gpu_s->velocity_y()) < 1e-6, "CPU-CUDA curved uy");

    const auto cf = cpu_s->compute_forces();
    const auto gf = gpu_s->compute_forces();
    for (std::size_t b = 0; b < kBatch; ++b) {
        ok &= check(std::abs(cf[b].fx - gf[b].fx) < 1e-6, "CPU-CUDA curved fx");
        ok &= check(std::abs(cf[b].fy - gf[b].fy) < 1e-6, "CPU-CUDA curved fy");
    }

    const auto cs = cpu_s->step_and_sample_forces(20, 15, 5);
    const auto gs = gpu_s->step_and_sample_forces(20, 15, 5);
    for (std::size_t b = 0; b < kBatch; ++b) {
        ok &= check(std::abs(cs[b].fx_mean - gs[b].fx_mean) < 1e-6, "CPU-CUDA curved fx_mean");
        ok &= check(std::abs(cs[b].fy_mean - gs[b].fy_mean) < 1e-6, "CPU-CUDA curved fy_mean");
        ok &= check(std::abs(cs[b].fx_rms - gs[b].fx_rms) < 1e-6, "CPU-CUDA curved fx_rms");
        ok &= check(std::abs(cs[b].fy_rms - gs[b].fy_rms) < 1e-6, "CPU-CUDA curved fy_rms");
    }
    return ok;
}
#endif

bool test_divergence_isolation_and_step_masked(const std::string& backend) {
    bool ok = true;
    constexpr std::size_t kBatch = 4;
    SolverConfig cfg{};
    cfg.nx = 36;
    cfg.ny = 20;
    cfg.nu = 0.002f;
    cfg.u_inlet = 0.02f;
    cfg.collision = CollisionModel::BGK;
    cfg.boundary = BoundaryCondition::ChannelFreeSlip;

    // Two opposing walls separated by a 1-cell narrow gap (exercises narrow-gap safeguard + divergence).
    std::vector<std::uint8_t> mask(cfg.nx * cfg.ny, 0);
    for (std::size_t y = 8; y < 13; ++y) {
        mask[y * cfg.nx + 16] = 1;
        mask[y * cfg.nx + 18] = 1;
    }
    CurvedLinks links;
    const auto nx_s = static_cast<std::ptrdiff_t>(cfg.nx);
    const auto ny_s = static_cast<std::ptrdiff_t>(cfg.ny);
    for (std::ptrdiff_t y = 0; y < ny_s; ++y) {
        for (std::ptrdiff_t x = 0; x < nx_s; ++x) {
            const auto xf = static_cast<std::size_t>(y * nx_s + x);
            if (mask[xf] != 0) {
                continue;
            }
            for (int d = 1; d < 9; ++d) {
                const std::ptrdiff_t sx = x + kCx[d];
                const std::ptrdiff_t sy = y + kCy[d];
                if (sx < 0 || sx >= nx_s || sy < 0 || sy >= ny_s) {
                    continue;
                }
                if (mask[static_cast<std::size_t>(sy * nx_s + sx)] != 0) {
                    links.cells.push_back(xf);
                    links.dirs.push_back(static_cast<std::uint8_t>(d));
                    links.q.push_back((d % 2 == 0) ? 0.3f : 0.75f);
                }
            }
        }
    }

    auto batched = aero_rl::create_batched_solver(backend, cfg, kBatch);
    batched->set_obstacle_mask_all(mask.data(), mask.size());
    batched->set_curved_boundary_links_all(
        links.cells.data(), links.dirs.data(), links.q.data(), links.cells.size());
    batched->step(6);

    // Capture slot 1 and slot 3 before stepping only slots 0 and 2 by an odd step count (3).
    const std::size_t n = cfg.nx * cfg.ny;
    const auto ux_before_view = batched->velocity_x();
    std::vector<Scalar> slot1_ux(ux_before_view.data + 1 * n, ux_before_view.data + 2 * n);
    std::vector<Scalar> slot3_ux(ux_before_view.data + 3 * n, ux_before_view.data + 4 * n);
    const auto f_before = batched->compute_forces();

    const std::array<std::uint8_t, kBatch> m_odd = {1, 0, 1, 0};
    batched->step_masked(m_odd.data(), kBatch, 3);
    const auto counts_odd = batched->step_counts();
    ok &= check(counts_odd[0] == 9 && counts_odd[1] == 6 && counts_odd[2] == 9 && counts_odd[3] == 6,
                backend + ": step_masked odd step_counts");
    const auto ux_after_odd = batched->velocity_x();
    const auto f_after_odd = batched->compute_forces();
    ok &= check(std::equal(slot1_ux.begin(), slot1_ux.end(), ux_after_odd.data + 1 * n),
                backend + ": step_masked odd inactive slot 1 ux bit-exact");
    ok &= check(std::equal(slot3_ux.begin(), slot3_ux.end(), ux_after_odd.data + 3 * n),
                backend + ": step_masked odd inactive slot 3 ux bit-exact");
    ok &= check(f_after_odd[1].fx == f_before[1].fx && f_after_odd[1].fy == f_before[1].fy,
                backend + ": step_masked odd inactive slot 1 force bit-exact");

    // Step only slots 1 and 3 by even count (4), keeping slots 0 and 2 bit-exact.
    std::vector<Scalar> slot0_ux(ux_after_odd.data, ux_after_odd.data + n);
    const std::array<std::uint8_t, kBatch> m_even = {0, 1, 0, 1};
    batched->step_masked(m_even.data(), kBatch, 4);
    const auto ux_after_even = batched->velocity_x();
    const auto f_after_even = batched->compute_forces();
    ok &= check(std::equal(slot0_ux.begin(), slot0_ux.end(), ux_after_even.data),
                backend + ": step_masked even inactive slot 0 ux bit-exact");
    ok &= check(f_after_even[0].fx == f_after_odd[0].fx && f_after_even[0].fy == f_after_odd[0].fy,
                backend + ": step_masked even inactive slot 0 force bit-exact");

    // Reset all, drive slot 1 to diverge while matching healthy slots against single ISolver.
    batched->reset_all();
    auto ref_single = aero_rl::create_solver(backend, cfg);
    ref_single->set_obstacle_mask(mask.data(), mask.size());
    ref_single->set_curved_boundary_links(
        links.cells.data(), links.dirs.data(), links.q.data(), links.cells.size());

    const std::array<std::size_t, 2> jet_idx = {10 * cfg.nx + 16, 10 * cfg.nx + 18};
    std::vector<Scalar> wux(kBatch * 2, 0.0f);
    std::vector<Scalar> wuy(kBatch * 2, 0.0f);
    wux[1 * 2 + 0] = 0.49f;
    wux[1 * 2 + 1] = -0.49f;
    batched->set_wall_velocity_cells_batched(jet_idx.data(), wux.data(), wuy.data(), nullptr, 2);

    std::size_t steps_run = 0;
    for (int iter = 0; iter < 12; ++iter) {
        if (batched->diverged_flags()[1] != 0) {
            break;
        }
        batched->step(25);
        ref_single->step(25);
        steps_run += 25;
    }
    const auto dflags = batched->diverged_flags();
    ok &= check(dflags[0] == 0 && dflags[1] == 1 && dflags[2] == 0 && dflags[3] == 0,
                backend + ": single-slot curved divergence isolated to slot 1");
    ok &= check(batched->any_diverged(), backend + ": any_diverged true");
    ok &= check(steps_run > 0, backend + ": steps ran before slot 1 diverged");
    ok &= check(max_slice_diff(batched->velocity_x(), 0, ref_single->velocity_x()) < 1e-6,
                backend + ": healthy slot 0 matches ref after slot 1 diverged");
    ok &= check(max_slice_diff(batched->velocity_x(), 2, ref_single->velocity_x()) < 1e-6,
                backend + ": healthy slot 2 matches ref after slot 1 diverged");
    const auto f_div = batched->compute_forces();
    const ForceResult f_ref = ref_single->compute_forces();
    ok &= check(f_div[1].fx == 0.0 && f_div[1].fy == 0.0, backend + ": diverged slot force == 0");
    ok &= check(std::abs(f_div[0].fx - f_ref.fx) < 1e-6, backend + ": healthy slot 0 force matches");
    return ok;
}

bool test_large_batch_l2_chunking(const std::string& backend) {
    bool ok = true;
    constexpr std::size_t kBatch = 32;
    SolverConfig cfg{};
    // 320 x 128 x 32 exceeds 48 MB GPU L2 budget -> triggers multiple L2 chunks on CUDA.
    cfg.nx = 320;
    cfg.ny = 128;
    cfg.nu = 0.02f;
    cfg.u_inlet = 0.04f;
    cfg.collision = CollisionModel::TRT;
    cfg.boundary = BoundaryCondition::ChannelFreeSlip;
    cfg.smagorinsky_cs = 0.14f;
    cfg.sponge_width = 24;
    cfg.sponge_strength = 0.4f;

    std::vector<std::uint8_t> mask;
    CurvedLinks links;
    std::vector<std::size_t> jets;
    build_cylinder_mask_and_links(cfg.nx, cfg.ny, 80.3, 63.7, 10.25, false, mask, links, jets);

    auto batched = aero_rl::create_batched_solver(backend, cfg, kBatch);
    batched->set_obstacle_mask_all(mask.data(), mask.size());
    batched->set_curved_boundary_links_all(
        links.cells.data(), links.dirs.data(), links.q.data(), links.cells.size());

    const std::size_t k = jets.size();
    std::vector<Scalar> wux(kBatch * k, 0.0f);
    std::vector<Scalar> wuy(kBatch * k, 0.0f);
    for (std::size_t b = 0; b < kBatch; ++b) {
        const Scalar amp = 0.005f + 0.001f * static_cast<Scalar>(b % 7);
        wuy[b * k + 0] = amp;
        wuy[b * k + 1] = -amp;
    }
    batched->set_wall_velocity_cells_batched(jets.data(), wux.data(), wuy.data(), nullptr, k);

    // Check representative slots spanning first, middle, and last L2 batch chunks.
    const std::array<std::size_t, 4> check_slots = {0, 11, 21, 31};
    std::vector<std::unique_ptr<ISolver>> refs;
    for (const std::size_t b : check_slots) {
        auto s = aero_rl::create_solver(backend, cfg);
        s->set_obstacle_mask(mask.data(), mask.size());
        s->set_curved_boundary_links(
            links.cells.data(), links.dirs.data(), links.q.data(), links.cells.size());
        s->set_wall_velocity_cells(jets.data(), wux.data() + b * k, wuy.data() + b * k, nullptr, k);
        refs.push_back(std::move(s));
    }

    batched->step(7);
    for (auto& s : refs) {
        s->step(7);
    }
    const auto b_ux = batched->velocity_x();
    const auto b_forces = batched->compute_forces();
    for (std::size_t i = 0; i < check_slots.size(); ++i) {
        const std::size_t b = check_slots[i];
        ok &= check(max_slice_diff(b_ux, b, refs[i]->velocity_x()) < 1e-6,
                    backend + " L2 chunk step slot " + std::to_string(b) + " ux");
        const ForceResult sf = refs[i]->compute_forces();
        ok &= check(std::abs(b_forces[b].fx - sf.fx) < 1e-6,
                    backend + " L2 chunk step slot " + std::to_string(b) + " fx");
    }

    const auto b_stats = batched->step_and_sample_forces(8, 6, 2);
    for (std::size_t i = 0; i < check_slots.size(); ++i) {
        const std::size_t b = check_slots[i];
        const ForceStats ss = refs[i]->step_and_sample_forces(8, 6, 2);
        ok &= check(std::abs(b_stats[b].fx_mean - ss.fx_mean) < 1e-6,
                    backend + " L2 chunk stats slot " + std::to_string(b) + " fx_mean");
        ok &= check(std::abs(b_stats[b].fy_rms - ss.fy_rms) < 1e-6,
                    backend + " L2 chunk stats slot " + std::to_string(b) + " fy_rms");
    }
    return ok;
}

bool test_snapshot_reset_and_validation_lifecycle(const std::string& backend) {
    bool ok = true;
    constexpr std::size_t kBatch = 3;
    SolverConfig cfg{};
    cfg.nx = 40;
    cfg.ny = 20;
    cfg.nu = 0.03f;
    cfg.u_inlet = 0.04f;
    cfg.collision = CollisionModel::TRT;
    cfg.boundary = BoundaryCondition::ChannelFreeSlip;

    std::vector<std::uint8_t> mask_a;
    CurvedLinks links_a;
    std::vector<std::size_t> jets_a;
    build_cylinder_mask_and_links(cfg.nx, cfg.ny, 14.3, 9.7, 3.25, false, mask_a, links_a, jets_a);

    std::vector<std::uint8_t> mask_b;
    CurvedLinks links_b;
    std::vector<std::size_t> jets_b;
    build_cylinder_mask_and_links(cfg.nx, cfg.ny, 20.4, 9.7, 3.25, false, mask_b, links_b, jets_b);

    auto solver = aero_rl::create_batched_solver(backend, cfg, kBatch);
    solver->set_obstacle_mask_all(mask_a.data(), mask_a.size());
    solver->set_curved_boundary_links_all(
        links_a.cells.data(), links_a.dirs.data(), links_a.q.data(), links_a.cells.size());

    // Strong exception safety: invalid curved links throw invalid_argument and keep existing state.
    {
        const std::size_t oob_cell = cfg.nx * cfg.ny;
        const std::uint8_t d1 = 1;
        const Scalar q_ok = 0.5f;
        ok &= expect_throws_invalid_arg(
            [&]() { solver->set_curved_boundary_links_all(&oob_cell, &d1, &q_ok, 1); },
            backend + " oob cell");

        const std::uint8_t d_zero = 0;
        const std::uint8_t d_nine = 9;
        ok &= expect_throws_invalid_arg(
            [&]() { solver->set_curved_boundary_links_all(links_a.cells.data(), &d_zero, &q_ok, 1); },
            backend + " dir == 0");
        ok &= expect_throws_invalid_arg(
            [&]() { solver->set_curved_boundary_links_all(links_a.cells.data(), &d_nine, &q_ok, 1); },
            backend + " dir == 9");

        const Scalar q_zero = 0.0f;
        const Scalar q_big = 1.1f;
        const Scalar q_nan = std::numeric_limits<Scalar>::quiet_NaN();
        ok &= expect_throws_invalid_arg(
            [&]() { solver->set_curved_boundary_links_all(links_a.cells.data(), links_a.dirs.data(), &q_zero, 1); },
            backend + " q == 0");
        ok &= expect_throws_invalid_arg(
            [&]() { solver->set_curved_boundary_links_all(links_a.cells.data(), links_a.dirs.data(), &q_big, 1); },
            backend + " q > 1");
        ok &= expect_throws_invalid_arg(
            [&]() { solver->set_curved_boundary_links_all(links_a.cells.data(), links_a.dirs.data(), &q_nan, 1); },
            backend + " q NaN");

        const std::array<std::size_t, 2> dup_c = {links_a.cells[0], links_a.cells[0]};
        const std::array<std::uint8_t, 2> dup_d = {links_a.dirs[0], links_a.dirs[0]};
        const std::array<Scalar, 2> dup_q = {0.5f, 0.5f};
        ok &= expect_throws_invalid_arg(
            [&]() { solver->set_curved_boundary_links_all(dup_c.data(), dup_d.data(), dup_q.data(), 2); },
            backend + " duplicate link");
    }

    // Cross-slot incompatibility check: slot 1 has mask_b while slots 0, 2 have mask_a.
    {
        auto hetero = aero_rl::create_batched_solver(backend, cfg, kBatch);
        hetero->set_obstacle_mask_all(mask_a.data(), mask_a.size());
        hetero->set_obstacle_mask_env(1, mask_b.data(), mask_b.size());
        ok &= expect_throws_invalid_arg(
            [&]() {
                hetero->set_curved_boundary_links_all(
                    links_a.cells.data(), links_a.dirs.data(), links_a.q.data(), links_a.cells.size());
            },
            backend + " incompatible slot 1 mask rejected");
    }

    // Advance and verify original curved links survived all rejected calls above.
    auto ref = aero_rl::create_solver(backend, cfg);
    ref->set_obstacle_mask(mask_a.data(), mask_a.size());
    ref->set_curved_boundary_links(
        links_a.cells.data(), links_a.dirs.data(), links_a.q.data(), links_a.cells.size());
    solver->step(12);
    ref->step(12);
    const ForceResult f_snap = ref->compute_forces();
    const auto f_all_12 = solver->compute_forces();
    ok &= check(std::abs(f_all_12[0].fx - f_snap.fx) < 1e-6,
                backend + ": strong exception safety preserved curved links");

    // Save snapshot from slot 0 (with valid curved f* cache).
    solver->save_snapshot_from_env(0);

    // reset_masked resets only slot 0 (invalidating only slot 0's curved cache while preserving topology).
    const std::array<std::uint8_t, kBatch> reset0 = {1, 0, 0};
    solver->reset_masked(reset0.data(), kBatch);
    const auto f_after_reset0 = solver->compute_forces();
    ok &= check(f_after_reset0[0].fx == 0.0 && f_after_reset0[0].fy == 0.0,
                backend + ": reset_masked slot 0 force == 0");
    ok &= check(std::abs(f_after_reset0[1].fx - f_snap.fx) < 1e-10,
                backend + ": reset_masked slot 1 kept exact curved force");

    // Step slots 0 and 2 further so slots diverge from snapshot state.
    solver->step(8);
    const auto f_slot2_20 = solver->compute_forces()[2];

    // Same-topology partial restore into slot 1 only -> immediate compute_forces() matches snapshot!
    const std::array<std::uint8_t, kBatch> restore1 = {0, 1, 0};
    solver->restore_snapshot_masked(restore1.data(), kBatch);
    const auto f_after_partial = solver->compute_forces();
    ok &= check(std::abs(f_after_partial[1].fx - f_snap.fx) < 1e-10 &&
                std::abs(f_after_partial[1].fy - f_snap.fy) < 1e-10,
                backend + ": same-topology partial restore immediate curved force exact");
    ok &= check(std::abs(f_after_partial[2].fx - f_slot2_20.fx) < 1e-12 &&
                std::abs(f_after_partial[2].fy - f_slot2_20.fy) < 1e-12,
                backend + ": same-topology partial restore leaves untouched slot 2 exact");

    // Changed-topology partial restore: clear curved boundaries on same mask -> must throw runtime_error!
    solver->clear_curved_boundaries();
    ok &= expect_throws_runtime_err(
        [&]() { solver->restore_snapshot_masked(restore1.data(), kBatch); },
        backend + " partial restore after clear_curved_boundaries");

    // Changed-topology partial restore: different obstacle mask -> must throw runtime_error!
    solver->set_obstacle_mask_all(mask_b.data(), mask_b.size());
    ok &= expect_throws_runtime_err(
        [&]() { solver->restore_snapshot_masked(restore1.data(), kBatch); },
        backend + " partial restore with incompatible mask");

    // Changed-topology full restore -> succeeds, restores curved topology + cached forces!
    const std::array<std::uint8_t, kBatch> restore_all = {1, 1, 1};
    solver->restore_snapshot_masked(restore_all.data(), kBatch);
    const auto f_after_full = solver->compute_forces();
    for (std::size_t b = 0; b < kBatch; ++b) {
        ok &= check(std::abs(f_after_full[b].fx - f_snap.fx) < 1e-10 &&
                    std::abs(f_after_full[b].fy - f_snap.fy) < 1e-10,
                    backend + ": full topology restore immediate force exact slot " + std::to_string(b));
    }
    // Verify subsequent stepping after full topology restore still matches ref!
    solver->step(10);
    ref->step(10);
    const ForceResult f_ref_22 = ref->compute_forces();
    const auto f_sol_22 = solver->compute_forces();
    ok &= check(std::abs(f_sol_22[0].fx - f_ref_22.fx) < 1e-6 &&
                std::abs(f_sol_22[2].fy - f_ref_22.fy) < 1e-6,
                backend + ": post-full-restore curved evolution matches ref");

    // Snapshot saved WITHOUT curved boundaries: partial restore when curved active throws; full restores staircase.
    auto s2 = aero_rl::create_batched_solver(backend, cfg, kBatch);
    s2->set_obstacle_mask_all(mask_a.data(), mask_a.size());
    s2->step(10);
    const ForceResult f_stair_10 = s2->compute_forces()[0];
    s2->save_snapshot_from_env(0);
    s2->set_curved_boundary_links_all(
        links_a.cells.data(), links_a.dirs.data(), links_a.q.data(), links_a.cells.size());
    s2->step(5);
    ok &= expect_throws_runtime_err(
        [&]() { s2->restore_snapshot_masked(restore1.data(), kBatch); },
        backend + " partial restore of non-curved snapshot while curved active");
    s2->restore_snapshot_masked(restore_all.data(), kBatch);
    const auto f_back_stair = s2->compute_forces();
    ok &= check(std::abs(f_back_stair[0].fx - f_stair_10.fx) < 1e-10,
                backend + ": full restore of non-curved snapshot reverts to staircase");
    return ok;
}

} // namespace

int main() {
    bool ok = true;
    ok &= test_parity_with_single_instances("cpu");
    ok &= test_divergence_isolation_and_step_masked("cpu");
    ok &= test_large_batch_l2_chunking("cpu");
    ok &= test_snapshot_reset_and_validation_lifecycle("cpu");

#ifdef AERO_RL_ENABLE_CUDA
    ok &= test_parity_with_single_instances("cuda");
    ok &= test_cpu_cuda_batched_parity();
    ok &= test_divergence_isolation_and_step_masked("cuda");
    ok &= test_large_batch_l2_chunking("cuda");
    ok &= test_snapshot_reset_and_validation_lifecycle("cuda");
#endif

    if (!ok) {
        std::cerr << "test_batched_bouzidi FAILED\n";
        return 1;
    }
    std::cout << "test_batched_bouzidi PASSED\n";
    return 0;
}
