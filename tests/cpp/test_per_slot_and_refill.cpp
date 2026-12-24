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

bool check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        return false;
    }
    return true;
}

template <typename Fn>
bool expect_invalid_arg(Fn&& fn, const std::string& label) {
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

std::vector<std::uint8_t> make_rect_2d(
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

std::vector<std::uint8_t> make_box_3d(
    std::size_t nx, std::size_t ny, std::size_t nz,
    std::size_t x0, std::size_t x1,
    std::size_t y0, std::size_t y1,
    std::size_t z0, std::size_t z1) {
    std::vector<std::uint8_t> mask(nx * ny * nz, 0);
    for (std::size_t z = z0; z < z1; ++z) {
        for (std::size_t y = y0; y < y1; ++y) {
            for (std::size_t x = x0; x < x1; ++x) {
                mask[(z * ny + y) * nx + x] = 1;
            }
        }
    }
    return mask;
}

struct CurvedLinks2D {
    std::vector<std::size_t> cells;
    std::vector<std::uint8_t> dirs;
    std::vector<Scalar> q;
};

CurvedLinks2D build_curved_links_for_mask(
    const std::vector<std::uint8_t>& mask, std::size_t nx, std::size_t ny) {
    constexpr std::array<int, 9> kCx = {0, 1, 0, -1, 0, 1, -1, -1, 1};
    constexpr std::array<int, 9> kCy = {0, 0, 1, 0, -1, 1, 1, -1, -1};
    CurvedLinks2D out;
    for (std::size_t y = 1; y + 1 < ny; ++y) {
        for (std::size_t x = 1; x + 1 < nx; ++x) {
            const std::size_t xf = y * nx + x;
            if (mask[xf] != 0) {
                continue;
            }
            for (int d = 1; d < 9; ++d) {
                const std::size_t xs =
                    static_cast<std::size_t>(static_cast<int>(y) + kCy[d]) * nx +
                    static_cast<std::size_t>(static_cast<int>(x) + kCx[d]);
                if (mask[xs] != 0) {
                    out.cells.push_back(xf);
                    out.dirs.push_back(static_cast<std::uint8_t>(d));
                    // Deterministic mix of q < 0.5 and q >= 0.5 across links.
                    out.q.push_back(((xf + static_cast<std::size_t>(d)) % 2 == 0) ? 0.35f : 0.72f);
                }
            }
        }
    }
    return out;
}

double max_slice_diff(const BatchedFieldView& batched, std::size_t b, const FieldView& single) {
    const std::size_t n = single.nx * single.ny;
    const Scalar* bp = batched.data + b * n;
    double err = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        err = std::max(err, std::abs(static_cast<double>(bp[i]) - static_cast<double>(single.data[i])));
    }
    return err;
}

#ifdef AERO_RL_ENABLE_CUDA
double max_field_diff(const FieldView& a, const FieldView& b) {
    double err = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        err = std::max(err, std::abs(static_cast<double>(a.data[i]) - static_cast<double>(b.data[i])));
    }
    return err;
}

double max_batched_diff(const BatchedFieldView& a, const BatchedFieldView& b) {
    double err = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        err = std::max(err, std::abs(static_cast<double>(a.data[i]) - static_cast<double>(b.data[i])));
    }
    return err;
}
#endif

bool test_slot_params_validation_and_contract(const std::string& backend) {
    SolverConfig cfg;
    cfg.nx = 24;
    cfg.ny = 16;
    cfg.nu = 0.04f;
    cfg.u_inlet = 0.06f;
    constexpr std::size_t kB = 4;

    auto solver = aero_rl::create_batched_solver(backend, cfg, kB);
    auto mask = make_rect_2d(cfg.nx, cfg.ny, 6, 9, 6, 10);
    solver->set_obstacle_mask_all(mask.data(), mask.size());

    const std::vector<Scalar> valid_nu = {0.02f, 0.03f, 0.05f, 0.08f};
    const std::vector<Scalar> valid_u = {0.03f, 0.05f, 0.07f, 0.09f};
    solver->set_slot_flow_params(valid_nu.data(), valid_u.data(), kB);

    bool ok = true;
    ok &= check(solver->slot_nu() == valid_nu, backend + " slot_nu matches set values");
    ok &= check(solver->slot_u_inlet() == valid_u, backend + " slot_u_inlet matches set values");

    // Strong exception safety: invalid calls must throw and preserve existing per-slot state.
    const Scalar nan_v = std::numeric_limits<Scalar>::quiet_NaN();
    const std::vector<Scalar> bad_nu_zero = {0.02f, 0.0f, 0.05f, 0.08f};
    const std::vector<Scalar> bad_nu_nan = {0.02f, nan_v, 0.05f, 0.08f};
    const std::vector<Scalar> bad_u_neg = {0.03f, -0.01f, 0.07f, 0.09f};
    const std::vector<Scalar> bad_u_hi = {0.03f, 0.50f, 0.07f, 0.09f};
    ok &= expect_invalid_arg(
        [&]() { solver->set_slot_flow_params(valid_nu.data(), valid_u.data(), kB - 1); },
        backend + " wrong batch_size");
    ok &= expect_invalid_arg(
        [&]() { solver->set_slot_flow_params(bad_nu_zero.data(), valid_u.data(), kB); },
        backend + " nu <= 0");
    ok &= expect_invalid_arg(
        [&]() { solver->set_slot_flow_params(bad_nu_nan.data(), valid_u.data(), kB); },
        backend + " nu NaN");
    ok &= expect_invalid_arg(
        [&]() { solver->set_slot_flow_params(valid_nu.data(), bad_u_neg.data(), kB); },
        backend + " u_inlet < 0");
    ok &= expect_invalid_arg(
        [&]() { solver->set_slot_flow_params(valid_nu.data(), bad_u_hi.data(), kB); },
        backend + " u_inlet >= 0.5");
    ok &= check(solver->slot_nu() == valid_nu, backend + " strong guarantee preserved nu");
    ok &= check(solver->slot_u_inlet() == valid_u, backend + " strong guarantee preserved u_inlet");

    // reset_all and reset_masked must initialize each slot with its active u_inlet[b].
    solver->reset_all();
    const auto ux_view = solver->velocity_x();
    const std::size_t n = cfg.nx * cfg.ny;
    for (std::size_t b = 0; b < kB; ++b) {
        const Scalar ux_fluid = ux_view.data[b * n + 1];
        ok &= check(
            std::abs(ux_fluid - valid_u[b]) < 1e-6f,
            backend + " reset_all initializes slot u_inlet[b]");
    }

    // Snapshot restore must preserve per-slot nu[b] / u_inlet[b].
    solver->step(10);
    solver->save_snapshot_from_env(0);
    const std::vector<Scalar> new_nu = {0.015f, 0.025f, 0.045f, 0.065f};
    const std::vector<Scalar> new_u = {0.04f, 0.06f, 0.08f, 0.10f};
    solver->set_slot_flow_params(new_nu.data(), new_u.data(), kB);
    const std::vector<std::uint8_t> rmask = {1, 0, 1, 0};
    solver->restore_snapshot_masked(rmask.data(), kB);
    ok &= check(solver->slot_nu() == new_nu, backend + " restore_snapshot preserves nu");
    ok &= check(solver->slot_u_inlet() == new_u, backend + " restore_snapshot preserves u_inlet");

    // Nullptr reverts only the omitted parameter to config_ defaults.
    solver->set_slot_flow_params(nullptr, new_u.data(), kB);
    ok &= check(solver->slot_nu() == std::vector<Scalar>(kB, cfg.nu), backend + " nullptr nu reverts");
    ok &= check(solver->slot_u_inlet() == new_u, backend + " non-null u_inlet kept");
    solver->set_slot_flow_params(nullptr, nullptr, kB);
    ok &= check(
        solver->slot_u_inlet() == std::vector<Scalar>(kB, cfg.u_inlet),
        backend + " nullptr both reverts u_inlet");
    return ok;
}

bool test_per_slot_parity_against_single_solvers(
    const std::string& backend,
    BoundaryCondition bc,
    CollisionModel collision,
    Scalar smag_cs,
    std::size_t sponge_w,
    bool use_curved) {
    SolverConfig base_cfg;
    base_cfg.nx = 40;
    base_cfg.ny = 20;
    base_cfg.nu = 0.03f;
    base_cfg.u_inlet = 0.05f;
    base_cfg.boundary = bc;
    base_cfg.collision = collision;
    base_cfg.smagorinsky_cs = smag_cs;
    base_cfg.sponge_width = sponge_w;
    base_cfg.sponge_strength = (sponge_w > 0) ? 0.5f : 0.0f;

    constexpr std::size_t kB = 4;
    const std::vector<Scalar> slot_nu = {0.015f, 0.025f, 0.040f, 0.060f};
    const std::vector<Scalar> slot_u = {0.035f, 0.050f, 0.070f, 0.090f};
    auto mask = make_rect_2d(base_cfg.nx, base_cfg.ny, 10, 14, 7, 13);
    auto curved = build_curved_links_for_mask(mask, base_cfg.nx, base_cfg.ny);

    auto batched = aero_rl::create_batched_solver(backend, base_cfg, kB);
    batched->set_obstacle_mask_all(mask.data(), mask.size());
    if (use_curved) {
        batched->set_curved_boundary_links_all(
            curved.cells.data(), curved.dirs.data(), curved.q.data(), curved.cells.size());
    }
    batched->set_slot_flow_params(slot_nu.data(), slot_u.data(), kB);
    batched->reset_all();

    std::vector<std::unique_ptr<ISolver>> singles;
    for (std::size_t b = 0; b < kB; ++b) {
        SolverConfig cfg_b = base_cfg;
        cfg_b.nu = slot_nu[b];
        cfg_b.u_inlet = slot_u[b];
        auto s = aero_rl::create_solver(backend, cfg_b);
        s->set_obstacle_mask(mask.data(), mask.size());
        if (use_curved) {
            s->set_curved_boundary_links(
                curved.cells.data(), curved.dirs.data(), curved.q.data(), curved.cells.size());
        }
        s->reset();
        singles.push_back(std::move(s));
    }

    batched->step(35);
    for (auto& s : singles) {
        s->step(35);
    }

    const auto b_rho = batched->density();
    const auto b_ux = batched->velocity_x();
    const auto b_uy = batched->velocity_y();
    const auto b_forces = batched->compute_forces();

    bool ok = true;
    constexpr double kTol = 1e-6;
    for (std::size_t b = 0; b < kB; ++b) {
        const double er = max_slice_diff(b_rho, b, singles[b]->density());
        const double ex = max_slice_diff(b_ux, b, singles[b]->velocity_x());
        const double ey = max_slice_diff(b_uy, b, singles[b]->velocity_y());
        const ForceResult sf = singles[b]->compute_forces();
        const double efx = std::abs(b_forces[b].fx - sf.fx);
        const double efy = std::abs(b_forces[b].fy - sf.fy);
        ok &= check(er < kTol, backend + " rho parity slot " + std::to_string(b) + " err=" + std::to_string(er));
        ok &= check(ex < kTol, backend + " ux parity slot " + std::to_string(b) + " err=" + std::to_string(ex));
        ok &= check(ey < kTol, backend + " uy parity slot " + std::to_string(b) + " err=" + std::to_string(ey));
        ok &= check(efx < 1e-5, backend + " fx parity slot " + std::to_string(b) + " err=" + std::to_string(efx));
        ok &= check(efy < 1e-5, backend + " fy parity slot " + std::to_string(b) + " err=" + std::to_string(efy));
    }

    // Verify step_and_sample_forces with heterogeneous per-slot parameters.
    const auto b_stats = batched->step_and_sample_forces(20, 10, 2);
    for (std::size_t b = 0; b < kB; ++b) {
        const ForceStats ss = singles[b]->step_and_sample_forces(20, 10, 2);
        ok &= check(!b_stats[b].diverged, backend + " sampled slot not diverged");
        ok &= check(
            std::abs(b_stats[b].fx_mean - ss.fx_mean) < 1e-5,
            backend + " step_and_sample fx_mean parity");
        ok &= check(
            std::abs(b_stats[b].fy_mean - ss.fy_mean) < 1e-5,
            backend + " step_and_sample fy_mean parity");
    }
    return ok;
}

#ifdef AERO_RL_ENABLE_CUDA
bool test_dynamic_gust_cpu_cuda_parity() {
    SolverConfig cfg;
    cfg.nx = 40;
    cfg.ny = 20;
    cfg.nu = 0.02f;
    cfg.u_inlet = 0.06f;
    cfg.boundary = BoundaryCondition::ChannelMovingGround;
    cfg.collision = CollisionModel::RR;
    cfg.smagorinsky_cs = 0.14f;
    cfg.sponge_width = 8;
    cfg.sponge_strength = 0.5f;

    constexpr std::size_t kB = 4;
    auto mask = make_rect_2d(cfg.nx, cfg.ny, 10, 14, 7, 13);
    auto curved = build_curved_links_for_mask(mask, cfg.nx, cfg.ny);
    const std::vector<Scalar> nu = {0.012f, 0.020f, 0.035f, 0.055f};
    const std::vector<Scalar> u1 = {0.045f, 0.060f, 0.075f, 0.085f};
    const std::vector<Scalar> u2 = {0.080f, 0.042f, 0.095f, 0.050f};

    auto cpu = aero_rl::create_batched_solver("cpu", cfg, kB);
    auto gpu = aero_rl::create_batched_solver("cuda", cfg, kB);
    for (IBatchedSolver* s : {cpu.get(), gpu.get()}) {
        s->set_obstacle_mask_all(mask.data(), mask.size());
        s->set_curved_boundary_links_all(
            curved.cells.data(), curved.dirs.data(), curved.q.data(), curved.cells.size());
        s->set_slot_flow_params(nu.data(), u1.data(), kB);
        s->reset_all();
        s->step(25);
        // Mid-run gust update without reset.
        s->set_slot_flow_params(nu.data(), u2.data(), kB);
        s->step(25);
    }

    bool ok = true;
    ok &= check(max_batched_diff(cpu->density(), gpu->density()) < 1e-6, "gust rho CPU/CUDA parity");
    ok &= check(
        max_batched_diff(cpu->velocity_x(), gpu->velocity_x()) < 1e-6, "gust ux CPU/CUDA parity");
    ok &= check(
        max_batched_diff(cpu->velocity_y(), gpu->velocity_y()) < 1e-6, "gust uy CPU/CUDA parity");
    const auto cf = cpu->compute_forces();
    const auto gf = gpu->compute_forces();
    for (std::size_t b = 0; b < kB; ++b) {
        ok &= check(std::abs(cf[b].fx - gf[b].fx) < 1e-5, "gust fx CPU/CUDA parity");
        ok &= check(std::abs(cf[b].fy - gf[b].fy) < 1e-5, "gust fy CPU/CUDA parity");
    }
    return ok;
}
#endif

bool verify_refill_2d_exact(const std::string& backend) {
    SolverConfig cfg;
    cfg.nx = 32;
    cfg.ny = 18;
    cfg.nu = 0.03f;
    cfg.u_inlet = 0.07f;

    auto solver = aero_rl::create_solver(backend, cfg);
    // Solid block [8, 13) x [6, 12) + isolated 3x3 block [20, 23) x [7, 10) for fallback check.
    auto old_mask = make_rect_2d(cfg.nx, cfg.ny, 8, 13, 6, 12);
    for (std::size_t y = 7; y < 10; ++y) {
        for (std::size_t x = 20; x < 23; ++x) {
            old_mask[y * cfg.nx + x] = 1;
        }
    }
    solver->set_obstacle_mask(old_mask.data(), old_mask.size());
    solver->reset();
    solver->step(35);

    const std::size_t n = cfg.nx * cfg.ny;
    std::vector<Scalar> prev_rho(solver->density().data, solver->density().data + n);
    std::vector<Scalar> prev_ux(solver->velocity_x().data, solver->velocity_x().data + n);
    std::vector<Scalar> prev_uy(solver->velocity_y().data, solver->velocity_y().data + n);

    // Shift main block right by 1 cell (exposes x=8 column) and hollow out center (21, 8)
    // which has zero persistent-fluid neighbors -> must fall back cleanly to (rho0, 0, 0).
    auto new_mask = make_rect_2d(cfg.nx, cfg.ny, 9, 14, 6, 12);
    for (std::size_t y = 7; y < 10; ++y) {
        for (std::size_t x = 20; x < 23; ++x) {
            if (!(x == 21 && y == 8)) {
                new_mask[y * cfg.nx + x] = 1;
            }
        }
    }
    solver->set_obstacle_mask(new_mask.data(), new_mask.size());

    const auto rho = solver->density();
    const auto ux = solver->velocity_x();
    const auto uy = solver->velocity_y();
    constexpr std::array<int, 9> kCx = {0, 1, 0, -1, 0, 1, -1, -1, 1};
    constexpr std::array<int, 9> kCy = {0, 0, 1, 0, -1, 1, 1, -1, -1};

    bool ok = true;
    int exposed_nonzero = 0;
    for (std::size_t y = 0; y < cfg.ny; ++y) {
        for (std::size_t x = 0; x < cfg.nx; ++x) {
            const std::size_t idx = y * cfg.nx + x;
            if (new_mask[idx] != 0) {
                ok &= check(rho.data[idx] == cfg.rho0 && ux.data[idx] == 0.0f && uy.data[idx] == 0.0f,
                            backend + " 2D solid cell reset");
            } else if (old_mask[idx] == 0) {
                ok &= check(
                    rho.data[idx] == prev_rho[idx] && ux.data[idx] == prev_ux[idx] &&
                        uy.data[idx] == prev_uy[idx],
                    backend + " 2D persistent fluid unchanged");
            } else {
                double sr = 0.0, sx = 0.0, sy = 0.0;
                int cnt = 0;
                for (int i = 1; i < 9; ++i) {
                    const int nbx = static_cast<int>(x) + kCx[i];
                    const int nby = static_cast<int>(y) + kCy[i];
                    if (nbx < 0 || nbx >= static_cast<int>(cfg.nx) ||
                        nby < 0 || nby >= static_cast<int>(cfg.ny)) {
                        continue;
                    }
                    const std::size_t nb = static_cast<std::size_t>(nby) * cfg.nx +
                                           static_cast<std::size_t>(nbx);
                    if (old_mask[nb] == 0 && new_mask[nb] == 0) {
                        sr += prev_rho[nb];
                        sx += prev_ux[nb];
                        sy += prev_uy[nb];
                        ++cnt;
                    }
                }
                const double er = (cnt > 0) ? (sr / cnt) : static_cast<double>(cfg.rho0);
                const double ex = (cnt > 0) ? (sx / cnt) : 0.0;
                const double ey = (cnt > 0) ? (sy / cnt) : 0.0;
                if (cnt > 0 && std::abs(ex) > 1e-4) {
                    ++exposed_nonzero;
                }
                ok &= check(std::abs(rho.data[idx] - er) < 1e-6, backend + " 2D refill rho");
                ok &= check(std::abs(ux.data[idx] - ex) < 1e-6, backend + " 2D refill ux");
                ok &= check(std::abs(uy.data[idx] - ey) < 1e-6, backend + " 2D refill uy");
            }
        }
    }
    ok &= check(exposed_nonzero >= 4, backend + " 2D exposed cells received non-zero neighbor flow");
    // Isolated cavity cell (21, 8) must have fallen back to (rho0, 0, 0).
    const std::size_t iso = 8 * cfg.nx + 21;
    ok &= check(
        rho.data[iso] == cfg.rho0 && ux.data[iso] == 0.0f && uy.data[iso] == 0.0f,
        backend + " 2D isolated fallback");
    solver->step(20);
    ok &= check(!solver->is_diverged(), backend + " 2D post-refill evolution stable");
    return ok;
}

bool verify_refill_3d_exact(const std::string& backend) {
    SolverConfig cfg;
    cfg.nx = 20;
    cfg.ny = 14;
    cfg.nz = 14;
    cfg.nu = 0.04f;
    cfg.u_inlet = 0.06f;

    auto solver = aero_rl::create_solver(backend, cfg);
    auto old_mask = make_box_3d(cfg.nx, cfg.ny, cfg.nz, 6, 9, 5, 9, 5, 9);
    solver->set_obstacle_mask(old_mask.data(), old_mask.size());
    solver->reset();
    solver->step(20);

    const std::size_t n = cfg.nx * cfg.ny * cfg.nz;
    std::vector<Scalar> prev_rho(solver->density().data, solver->density().data + n);
    std::vector<Scalar> prev_ux(solver->velocity_x().data, solver->velocity_x().data + n);
    std::vector<Scalar> prev_uy(solver->velocity_y().data, solver->velocity_y().data + n);
    std::vector<Scalar> prev_uz(solver->velocity_z().data, solver->velocity_z().data + n);

    auto new_mask = make_box_3d(cfg.nx, cfg.ny, cfg.nz, 7, 10, 5, 9, 5, 9);
    solver->set_obstacle_mask(new_mask.data(), new_mask.size());

    const auto rho = solver->density();
    const auto ux = solver->velocity_x();
    const auto uy = solver->velocity_y();
    const auto uz = solver->velocity_z();
    constexpr std::array<int, 19> kCx = {
        0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0};
    constexpr std::array<int, 19> kCy = {
        0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1};
    constexpr std::array<int, 19> kCz = {
        0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1};

    bool ok = true;
    int exposed_nonzero = 0;
    for (std::size_t z = 0; z < cfg.nz; ++z) {
        for (std::size_t y = 0; y < cfg.ny; ++y) {
            for (std::size_t x = 0; x < cfg.nx; ++x) {
                const std::size_t idx = (z * cfg.ny + y) * cfg.nx + x;
                if (new_mask[idx] != 0 || old_mask[idx] == 0) {
                    continue;
                }
                double sr = 0.0, sx = 0.0, sy = 0.0, sz = 0.0;
                int cnt = 0;
                for (int i = 1; i < 19; ++i) {
                    const int nbx = static_cast<int>(x) + kCx[i];
                    const int nby = static_cast<int>(y) + kCy[i];
                    const int nbz = static_cast<int>(z) + kCz[i];
                    if (nbx < 0 || nbx >= static_cast<int>(cfg.nx) ||
                        nby < 0 || nby >= static_cast<int>(cfg.ny) ||
                        nbz < 0 || nbz >= static_cast<int>(cfg.nz)) {
                        continue;
                    }
                    const std::size_t nb =
                        (static_cast<std::size_t>(nbz) * cfg.ny + static_cast<std::size_t>(nby)) *
                            cfg.nx +
                        static_cast<std::size_t>(nbx);
                    if (old_mask[nb] == 0 && new_mask[nb] == 0) {
                        sr += prev_rho[nb];
                        sx += prev_ux[nb];
                        sy += prev_uy[nb];
                        sz += prev_uz[nb];
                        ++cnt;
                    }
                }
                const double er = (cnt > 0) ? (sr / cnt) : static_cast<double>(cfg.rho0);
                const double ex = (cnt > 0) ? (sx / cnt) : 0.0;
                const double ey = (cnt > 0) ? (sy / cnt) : 0.0;
                const double ez = (cnt > 0) ? (sz / cnt) : 0.0;
                if (cnt > 0 && std::abs(ex) > 1e-4) {
                    ++exposed_nonzero;
                }
                ok &= check(std::abs(rho.data[idx] - er) < 1e-6, backend + " 3D refill rho");
                ok &= check(std::abs(ux.data[idx] - ex) < 1e-6, backend + " 3D refill ux");
                ok &= check(std::abs(uy.data[idx] - ey) < 1e-6, backend + " 3D refill uy");
                ok &= check(std::abs(uz.data[idx] - ez) < 1e-6, backend + " 3D refill uz");
            }
        }
    }
    ok &= check(exposed_nonzero >= 8, backend + " 3D exposed cells received neighbor flow");
    solver->step(15);
    ok &= check(!solver->is_diverged(), backend + " 3D post-refill evolution stable");
    return ok;
}

bool test_refill_fneq_shear_preservation(const std::string& backend) {
    // In steady 2D Couette shear, temporarily solidifying and re-exposing an interior cell
    // transfers neighbor f_neq (the viscous shear stress) alongside (rho_bar, u_bar), so
    // post-refill evolution remains near-exact even at elevated viscosity (tau = 0.8).
    constexpr std::size_t nx = 10;
    constexpr std::size_t ny = 12;
    constexpr Scalar u_wall = 0.06f;
    std::vector<std::uint8_t> base_mask(nx * ny, 0);
    std::vector<std::size_t> top_idx;
    for (std::size_t x = 0; x < nx; ++x) {
        base_mask[x] = 1;
        base_mask[(ny - 1) * nx + x] = 1;
        top_idx.push_back((ny - 1) * nx + x);
    }
    const std::vector<Scalar> wux(top_idx.size(), u_wall);
    const std::vector<Scalar> wuy(top_idx.size(), 0.0f);

    SolverConfig cfg;
    cfg.nx = nx;
    cfg.ny = ny;
    cfg.nu = 0.10f; // tau = 0.8 -> substantial f_neq in steady shear
    cfg.u_inlet = 0.0f;
    cfg.collision = CollisionModel::TRT;
    cfg.boundary = BoundaryCondition::Periodic;

    auto s = aero_rl::create_solver(backend, cfg);
    s->set_obstacle_mask(base_mask.data(), base_mask.size());
    s->reset();
    s->set_wall_velocity_cells(top_idx.data(), wux.data(), wuy.data(), nullptr, top_idx.size());
    s->step(1200);

    const std::size_t probe = (ny / 2) * nx + (nx / 2);
    const Scalar rho_before = s->density().data[probe];
    const Scalar ux_before = s->velocity_x().data[probe];

    // Toggle probe solid then immediately fluid again (without advancing while solid):
    // persistent neighbors still hold the exact steady Couette f_eq + f_neq state.
    auto mask_with_hole = base_mask;
    mask_with_hole[probe] = 1;
    s->set_obstacle_mask(mask_with_hole.data(), mask_with_hole.size());
    s->set_obstacle_mask(base_mask.data(), base_mask.size());
    s->set_wall_velocity_cells(top_idx.data(), wux.data(), wuy.data(), nullptr, top_idx.size());

    bool ok = true;
    ok &= check(std::abs(s->density().data[probe] - rho_before) < 1e-5f,
                backend + " Couette f_neq refill preserves rho");
    ok &= check(std::abs(s->velocity_x().data[probe] - ux_before) < 1e-5f,
                backend + " Couette f_neq refill preserves ux");

    // Step 2 steps: with exact neighbor f_neq transferred, Couette stays an exact fixed point!
    // (Pure f_eq refill without f_neq produces O(1e-3) density/velocity acoustic kick.)
    s->step(2);
    const double post_drho = std::abs(static_cast<double>(s->density().data[probe] - rho_before));
    const double post_dux = std::abs(static_cast<double>(s->velocity_x().data[probe] - ux_before));
    ok &= check(post_drho < 1e-4 && post_dux < 1e-4,
                backend + " Couette f_neq refill suppresses post-refill shear transient (drho=" +
                    std::to_string(post_drho) + ", dux=" + std::to_string(post_dux) + ")");
    return ok;
}

bool test_multi_slot_snapshot_pool(const std::string& backend) {
    SolverConfig cfg;
    cfg.nx = 32;
    cfg.ny = 18;
    cfg.nu = 0.03f;
    cfg.u_inlet = 0.05f;
    constexpr std::size_t kB = 4;

    auto solver = aero_rl::create_batched_solver(backend, cfg, kB);
    auto mask = make_rect_2d(cfg.nx, cfg.ny, 8, 12, 6, 12);
    auto curved = build_curved_links_for_mask(mask, cfg.nx, cfg.ny);
    solver->set_obstacle_mask_all(mask.data(), mask.size());
    solver->set_curved_boundary_links_all(
        curved.cells.data(), curved.dirs.data(), curved.q.data(), curved.cells.size());

    const std::vector<Scalar> slot_nu = {0.015f, 0.025f, 0.040f, 0.060f};
    const std::vector<Scalar> slot_u = {0.040f, 0.055f, 0.070f, 0.085f};
    solver->set_slot_flow_params(slot_nu.data(), slot_u.data(), kB);
    solver->reset_all();

    bool ok = true;
    ok &= check(!solver->has_snapshot(), backend + " initial has_snapshot is false");
    ok &= check(!solver->has_snapshot_slot(0), backend + " initial slot 0 is false");
    ok &= check(!solver->has_snapshot_slot(7), backend + " initial slot 7 is false");
    ok &= check(!solver->has_snapshot_slot(32), backend + " out-of-range slot 32 is false");

    // Out-of-range snapshot_id must throw std::out_of_range; unsaved slot must throw runtime_error.
    bool threw_oor_save = false;
    try {
        solver->save_snapshot_slot(32, 0);
    } catch (const std::out_of_range&) {
        threw_oor_save = true;
    }
    ok &= check(threw_oor_save, backend + " save_snapshot_slot(32) throws out_of_range");

    const std::vector<std::uint8_t> m_all(kB, 1);
    bool threw_oor_rest = false;
    try {
        solver->restore_snapshot_slot_masked(32, m_all.data(), kB);
    } catch (const std::out_of_range&) {
        threw_oor_rest = true;
    }
    ok &= check(threw_oor_rest, backend + " restore_snapshot_slot_masked(32) throws out_of_range");

    bool threw_unsaved = false;
    try {
        solver->restore_snapshot_slot_masked(5, m_all.data(), kB);
    } catch (const std::runtime_error&) {
        threw_unsaved = true;
    }
    ok &= check(threw_unsaved, backend + " restore unsaved slot 5 throws runtime_error");

    solver->step(20);
    const std::size_t n = cfg.nx * cfg.ny;
    const auto ux_t20 = solver->velocity_x();
    std::vector<Scalar> snap0_ref(ux_t20.data + 0 * n, ux_t20.data + 1 * n);
    std::vector<Scalar> snap2_ref(ux_t20.data + 2 * n, ux_t20.data + 3 * n);
    std::vector<Scalar> snap3_ref(ux_t20.data + 3 * n, ux_t20.data + 4 * n);

    // Save legacy slot 0 from env 0, slot 3 from env 2, slot 7 from env 3.
    solver->save_snapshot_from_env(0);
    solver->save_snapshot_slot(3, 2);
    solver->save_snapshot_slot(7, 3);
    ok &= check(solver->has_snapshot() && solver->has_snapshot_slot(0),
                backend + " legacy save populates slot 0");
    ok &= check(solver->has_snapshot_slot(3) && solver->has_snapshot_slot(7),
                backend + " multi-slot saves populate slots 3 and 7");
    ok &= check(!solver->has_snapshot_slot(4), backend + " unsaved slot 4 remains false");

    // Advance further and capture env 3 untouched reference.
    solver->step(15);
    const auto ux_t35 = solver->velocity_x();
    std::vector<Scalar> env3_untouched(ux_t35.data + 3 * n, ux_t35.data + 4 * n);

    // Restore different snapshot slots into envs 0, 1, 2 while keeping env 3 untouched.
    const std::vector<std::uint8_t> m0 = {1, 0, 0, 0};
    const std::vector<std::uint8_t> m1 = {0, 1, 0, 0};
    const std::vector<std::uint8_t> m2 = {0, 0, 1, 0};
    solver->restore_snapshot_slot_masked(3, m0.data(), kB);
    solver->restore_snapshot_slot_masked(7, m1.data(), kB);
    solver->restore_snapshot_masked(m2.data(), kB); // legacy -> slot 0

    const auto counts = solver->step_counts();
    ok &= check(counts == std::vector<std::size_t>({20, 20, 20, 35}),
                backend + " multi-slot restore sets exact per-slot step counts");
    ok &= check(solver->slot_nu() == slot_nu && solver->slot_u_inlet() == slot_u,
                backend + " multi-slot restore preserves per-slot flow params");

    const auto ux_after = solver->velocity_x();
    auto slice_err = [&](std::size_t b, const std::vector<Scalar>& ref) {
        double err = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            err = std::max(err, std::abs(static_cast<double>(ux_after.data[b * n + i]) -
                                         static_cast<double>(ref[i])));
        }
        return err;
    };
    ok &= check(slice_err(0, snap2_ref) < 1e-6, backend + " env 0 matches snapshot slot 3 (env 2)");
    ok &= check(slice_err(1, snap3_ref) < 1e-6, backend + " env 1 matches snapshot slot 7 (env 3)");
    ok &= check(slice_err(2, snap0_ref) < 1e-6, backend + " env 2 matches legacy slot 0 (env 0)");
    ok &= check(slice_err(3, env3_untouched) < 1e-6, backend + " env 3 remained untouched");

    solver->step(10);
    ok &= check(!solver->any_diverged(), backend + " post multi-slot restore evolution healthy");
    return ok;
}

#ifdef AERO_RL_ENABLE_CUDA
bool test_refill_cpu_cuda_parity() {
    bool ok = true;
    // 2D single + 2D batched (broadcast, all, single_env) parity.
    SolverConfig cfg2d;
    cfg2d.nx = 32;
    cfg2d.ny = 18;
    cfg2d.nu = 0.03f;
    cfg2d.u_inlet = 0.07f;
    auto m1 = make_rect_2d(cfg2d.nx, cfg2d.ny, 8, 13, 6, 12);
    auto m2 = make_rect_2d(cfg2d.nx, cfg2d.ny, 9, 14, 7, 13);

    auto s_cpu = aero_rl::create_solver("cpu", cfg2d);
    auto s_gpu = aero_rl::create_solver("cuda", cfg2d);
    for (ISolver* s : {s_cpu.get(), s_gpu.get()}) {
        s->set_obstacle_mask(m1.data(), m1.size());
        s->reset();
        s->step(30);
        s->set_obstacle_mask(m2.data(), m2.size());
    }
    ok &= check(max_field_diff(s_cpu->density(), s_gpu->density()) < 5e-6, "2D refill immediate rho parity");
    ok &= check(max_field_diff(s_cpu->velocity_x(), s_gpu->velocity_x()) < 5e-6, "2D refill immediate ux parity");
    ok &= check(max_field_diff(s_cpu->velocity_y(), s_gpu->velocity_y()) < 5e-6, "2D refill immediate uy parity");
    s_cpu->step(20);
    s_gpu->step(20);
    ok &= check(max_field_diff(s_cpu->density(), s_gpu->density()) < 5e-6, "2D refill post-step rho parity");
    ok &= check(max_field_diff(s_cpu->velocity_x(), s_gpu->velocity_x()) < 5e-6, "2D refill post-step ux parity");
    ok &= check(max_field_diff(s_cpu->velocity_y(), s_gpu->velocity_y()) < 5e-6, "2D refill post-step uy parity");

    constexpr std::size_t kB = 3;
    auto b_cpu = aero_rl::create_batched_solver("cpu", cfg2d, kB);
    auto b_gpu = aero_rl::create_batched_solver("cuda", cfg2d, kB);
    std::vector<std::uint8_t> masks_all(kB * m1.size());
    auto m3 = make_rect_2d(cfg2d.nx, cfg2d.ny, 7, 12, 5, 11);
    std::copy(m2.begin(), m2.end(), masks_all.begin());
    std::copy(m3.begin(), m3.end(), masks_all.begin() + static_cast<std::ptrdiff_t>(m1.size()));
    std::copy(m1.begin(), m1.end(), masks_all.begin() + static_cast<std::ptrdiff_t>(2 * m1.size()));

    for (IBatchedSolver* b : {b_cpu.get(), b_gpu.get()}) {
        b->set_obstacle_mask_all(m1.data(), m1.size());
        b->reset_all();
        b->step(20);
        b->set_obstacle_mask_all(m2.data(), m2.size());
        b->step(10);
        b->set_obstacle_masks(masks_all.data(), masks_all.size());
        b->step(10);
        b->set_obstacle_mask_env(1, m2.data(), m2.size());
        b->step(15);
    }
    ok &= check(
        max_batched_diff(b_cpu->density(), b_gpu->density()) < 5e-6, "batched refill rho parity");
    ok &= check(
        max_batched_diff(b_cpu->velocity_x(), b_gpu->velocity_x()) < 5e-6, "batched refill ux parity");
    ok &= check(
        max_batched_diff(b_cpu->velocity_y(), b_gpu->velocity_y()) < 5e-6, "batched refill uy parity");

    // 3D single CPU vs CUDA parity.
    SolverConfig cfg3d;
    cfg3d.nx = 20;
    cfg3d.ny = 14;
    cfg3d.nz = 14;
    cfg3d.nu = 0.04f;
    cfg3d.u_inlet = 0.06f;
    auto m3d_1 = make_box_3d(cfg3d.nx, cfg3d.ny, cfg3d.nz, 6, 9, 5, 9, 5, 9);
    auto m3d_2 = make_box_3d(cfg3d.nx, cfg3d.ny, cfg3d.nz, 7, 10, 6, 10, 5, 9);
    auto c3 = aero_rl::create_solver("cpu", cfg3d);
    auto g3 = aero_rl::create_solver("cuda", cfg3d);
    for (ISolver* s : {c3.get(), g3.get()}) {
        s->set_obstacle_mask(m3d_1.data(), m3d_1.size());
        s->reset();
        s->step(20);
        s->set_obstacle_mask(m3d_2.data(), m3d_2.size());
        s->step(15);
    }
    ok &= check(max_field_diff(c3->density(), g3->density()) < 1e-6, "3D refill rho parity");
    ok &= check(max_field_diff(c3->velocity_x(), g3->velocity_x()) < 1e-6, "3D refill ux parity");
    ok &= check(max_field_diff(c3->velocity_y(), g3->velocity_y()) < 1e-6, "3D refill uy parity");
    ok &= check(max_field_diff(c3->velocity_z(), g3->velocity_z()) < 1e-6, "3D refill uz parity");

    // Multi-slot snapshot pool CPU vs CUDA parity (with Bouzidi curved links).
    auto ms_cpu = aero_rl::create_batched_solver("cpu", cfg2d, kB);
    auto ms_gpu = aero_rl::create_batched_solver("cuda", cfg2d, kB);
    auto curved = build_curved_links_for_mask(m1, cfg2d.nx, cfg2d.ny);
    const std::vector<Scalar> nu = {0.015f, 0.030f, 0.050f};
    const std::vector<Scalar> u = {0.045f, 0.065f, 0.085f};
    const std::vector<std::uint8_t> m_e0 = {1, 0, 0};
    const std::vector<std::uint8_t> m_e2 = {0, 0, 1};
    for (IBatchedSolver* b : {ms_cpu.get(), ms_gpu.get()}) {
        b->set_obstacle_mask_all(m1.data(), m1.size());
        b->set_curved_boundary_links_all(
            curved.cells.data(), curved.dirs.data(), curved.q.data(), curved.cells.size());
        b->set_slot_flow_params(nu.data(), u.data(), kB);
        b->reset_all();
        b->step(20);
        b->save_snapshot_slot(2, 1);
        b->save_snapshot_slot(5, 2);
        b->step(10);
        b->restore_snapshot_slot_masked(5, m_e0.data(), kB);
        b->restore_snapshot_slot_masked(2, m_e2.data(), kB);
        b->step(12);
    }
    const double dr = max_batched_diff(ms_cpu->density(), ms_gpu->density());
    const double dx = max_batched_diff(ms_cpu->velocity_x(), ms_gpu->velocity_x());
    const double dy = max_batched_diff(ms_cpu->velocity_y(), ms_gpu->velocity_y());
    ok &= check(dr < 2e-6, "multi-slot snapshot pool rho CPU/CUDA parity err=" + std::to_string(dr));
    ok &= check(dx < 2e-6, "multi-slot snapshot pool ux CPU/CUDA parity err=" + std::to_string(dx));
    ok &= check(dy < 2e-6, "multi-slot snapshot pool uy CPU/CUDA parity err=" + std::to_string(dy));
    return ok;
}
#endif

} // namespace

int main() {
    bool ok = true;
    ok &= test_slot_params_validation_and_contract("cpu");
    ok &= test_per_slot_parity_against_single_solvers(
        "cpu", BoundaryCondition::ChannelFreeSlip, CollisionModel::TRT, 0.0f, 0, true);
    ok &= test_per_slot_parity_against_single_solvers(
        "cpu", BoundaryCondition::ChannelMovingGround, CollisionModel::RR, 0.14f, 8, false);
    ok &= verify_refill_2d_exact("cpu");
    ok &= verify_refill_3d_exact("cpu");
    ok &= test_refill_fneq_shear_preservation("cpu");
    ok &= test_multi_slot_snapshot_pool("cpu");

#ifdef AERO_RL_ENABLE_CUDA
    ok &= test_slot_params_validation_and_contract("cuda");
    ok &= test_per_slot_parity_against_single_solvers(
        "cuda", BoundaryCondition::ChannelFreeSlip, CollisionModel::TRT, 0.0f, 0, true);
    ok &= test_per_slot_parity_against_single_solvers(
        "cuda", BoundaryCondition::ChannelMovingGround, CollisionModel::RR, 0.14f, 8, true);
    ok &= test_dynamic_gust_cpu_cuda_parity();
    ok &= verify_refill_2d_exact("cuda");
    ok &= verify_refill_3d_exact("cuda");
    ok &= test_refill_fneq_shear_preservation("cuda");
    ok &= test_multi_slot_snapshot_pool("cuda");
    ok &= test_refill_cpu_cuda_parity();
#endif

    if (!ok) {
        return 1;
    }
    std::cout << "PASS: test_per_slot_and_refill\n";
    return 0;
}
