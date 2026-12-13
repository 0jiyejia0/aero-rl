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

#include "core/solver_interface.hpp"
#include "test_utils.hpp"

namespace {

using aero_rl::BodyWrenchResult;
using aero_rl::BoundaryCondition;
using aero_rl::CollisionModel;
using aero_rl::FieldView;
using aero_rl::ForceResult;
using aero_rl::ISolver;
using aero_rl::Scalar;
using aero_rl::SolverConfig;
using aero_rl::WrenchResult;

constexpr std::array<int, 9> kCx2 = {0, 1, 0, -1, 0, 1, -1, -1, 1};
constexpr std::array<int, 9> kCy2 = {0, 0, 1, 0, -1, 1, 1, -1, -1};

constexpr std::array<int, 19> kCx3 = {
    0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0};
constexpr std::array<int, 19> kCy3 = {
    0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1};
constexpr std::array<int, 19> kCz3 = {
    0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1};

struct CurvedLinkList {
    std::vector<std::size_t> cells;
    std::vector<std::uint8_t> dirs;
    std::vector<Scalar> q;
};

double max_abs_diff(const FieldView& a, const FieldView& b) {
    double worst = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        worst = std::max(
            worst, std::abs(static_cast<double>(a.data[i]) - static_cast<double>(b.data[i])));
    }
    return worst;
}

double max_wrench_diff(const WrenchResult& a, const WrenchResult& b) {
    return std::max({
        std::abs(a.fx - b.fx),
        std::abs(a.fy - b.fy),
        std::abs(a.fz - b.fz),
        std::abs(a.mx - b.mx),
        std::abs(a.my - b.my),
        std::abs(a.mz - b.mz),
    });
}

CurvedLinkList make_constant_q_links_2d(
    const std::vector<std::uint8_t>& mask,
    std::size_t nx,
    std::size_t ny,
    Scalar q_val,
    bool periodic = false) {
    CurvedLinkList out;
    const auto nx_s = static_cast<std::ptrdiff_t>(nx);
    const auto ny_s = static_cast<std::ptrdiff_t>(ny);
    for (std::size_t y = 0; y < ny; ++y) {
        for (std::size_t x = 0; x < nx; ++x) {
            const std::size_t idx = y * nx + x;
            if (mask[idx] != 0) {
                continue;
            }
            for (int d = 1; d < 9; ++d) {
                std::ptrdiff_t nbx = static_cast<std::ptrdiff_t>(x) + kCx2[d];
                std::ptrdiff_t nby = static_cast<std::ptrdiff_t>(y) + kCy2[d];
                if (periodic) {
                    nbx = (nbx + nx_s) % nx_s;
                    nby = (nby + ny_s) % ny_s;
                } else if (nbx < 0 || nbx >= nx_s || nby < 0 || nby >= ny_s) {
                    continue;
                }
                const auto nb = static_cast<std::size_t>(nby * nx_s + nbx);
                if (mask[nb] != 0) {
                    out.cells.push_back(idx);
                    out.dirs.push_back(static_cast<std::uint8_t>(d));
                    out.q.push_back(q_val);
                }
            }
        }
    }
    return out;
}

CurvedLinkList make_constant_q_links_3d(
    const std::vector<std::uint8_t>& mask,
    std::size_t nx,
    std::size_t ny,
    std::size_t nz,
    Scalar q_val,
    bool periodic = false) {
    CurvedLinkList out;
    const auto nx_s = static_cast<std::ptrdiff_t>(nx);
    const auto ny_s = static_cast<std::ptrdiff_t>(ny);
    const auto nz_s = static_cast<std::ptrdiff_t>(nz);
    for (std::size_t z = 0; z < nz; ++z) {
        for (std::size_t y = 0; y < ny; ++y) {
            for (std::size_t x = 0; x < nx; ++x) {
                const std::size_t idx = (z * ny + y) * nx + x;
                if (mask[idx] != 0) {
                    continue;
                }
                for (int d = 1; d < 19; ++d) {
                    std::ptrdiff_t nbx = static_cast<std::ptrdiff_t>(x) + kCx3[d];
                    std::ptrdiff_t nby = static_cast<std::ptrdiff_t>(y) + kCy3[d];
                    std::ptrdiff_t nbz = static_cast<std::ptrdiff_t>(z) + kCz3[d];
                    if (periodic) {
                        nbx = (nbx + nx_s) % nx_s;
                        nby = (nby + ny_s) % ny_s;
                        nbz = (nbz + nz_s) % nz_s;
                    } else if (nbx < 0 || nbx >= nx_s || nby < 0 || nby >= ny_s ||
                               nbz < 0 || nbz >= nz_s) {
                        continue;
                    }
                    const auto nb = static_cast<std::size_t>((nbz * ny_s + nby) * nx_s + nbx);
                    if (mask[nb] != 0) {
                        out.cells.push_back(idx);
                        out.dirs.push_back(static_cast<std::uint8_t>(d));
                        out.q.push_back(q_val);
                    }
                }
            }
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// 1. Exact q == 0.5 Identity Equivalence (2D & 3D, with Moving Wall & RR)
// ---------------------------------------------------------------------------

int verify_q_half_equivalence_2d(std::string_view backend) {
    SolverConfig cfg;
    cfg.nx = 48;
    cfg.ny = 24;
    cfg.nu = 0.03f;
    cfg.u_inlet = 0.05f;
    cfg.collision = CollisionModel::RR;
    cfg.boundary = BoundaryCondition::ChannelFreeSlip;

    const double cx = 16.0;
    const double cy = 11.5;
    auto mask = aero_rl::test::make_cylinder_mask(cfg.nx, cfg.ny, cx, cy, 4.0);
    // Add a second body label on the upper half to verify multi-body wrenches too.
    for (std::size_t y = 12; y < cfg.ny; ++y) {
        for (std::size_t x = 0; x < cfg.nx; ++x) {
            if (mask[y * cfg.nx + x] != 0) {
                mask[y * cfg.nx + x] = 3;
            }
        }
    }

    std::vector<std::size_t> wall_idx;
    std::vector<Scalar> wux, wuy;
    for (std::size_t y = 0; y < cfg.ny; ++y) {
        for (std::size_t x = 0; x < cfg.nx; ++x) {
            const std::size_t idx = y * cfg.nx + x;
            if (mask[idx] != 0) {
                wall_idx.push_back(idx);
                wux.push_back(static_cast<Scalar>(-0.008 * (static_cast<double>(y) - cy)));
                wuy.push_back(static_cast<Scalar>(0.008 * (static_cast<double>(x) - cx)));
            }
        }
    }

    auto ref = aero_rl::create_solver(backend, cfg);
    auto curved = aero_rl::create_solver(backend, cfg);
    ref->set_obstacle_mask(mask.data(), mask.size());
    curved->set_obstacle_mask(mask.data(), mask.size());
    const auto links = make_constant_q_links_2d(mask, cfg.nx, cfg.ny, Scalar{0.5f});
    curved->set_curved_boundary_links(
        links.cells.data(), links.dirs.data(), links.q.data(), links.cells.size());

    ref->reset();
    curved->reset();
    ref->set_wall_velocity_cells(wall_idx.data(), wux.data(), wuy.data(), nullptr, wall_idx.size());
    curved->set_wall_velocity_cells(
        wall_idx.data(), wux.data(), wuy.data(), nullptr, wall_idx.size());
    ref->step(40);
    curved->step(40);

    AERO_CHECK(max_abs_diff(ref->density(), curved->density()) < 2e-6);
    AERO_CHECK(max_abs_diff(ref->velocity_x(), curved->velocity_x()) < 2e-6);
    AERO_CHECK(max_abs_diff(ref->velocity_y(), curved->velocity_y()) < 2e-6);

    const auto f_ref = ref->compute_forces();
    const auto f_cur = curved->compute_forces();
    AERO_CHECK(std::abs(f_ref.fx - f_cur.fx) < 1e-6);
    AERO_CHECK(std::abs(f_ref.fy - f_cur.fy) < 1e-6);

    const auto w_ref = ref->compute_wrench(cx, cy);
    const auto w_cur = curved->compute_wrench(cx, cy);
    AERO_CHECK(max_wrench_diff(w_ref, w_cur) < 1e-5);

    const auto bw_ref = ref->compute_body_wrenches(cx, cy);
    const auto bw_cur = curved->compute_body_wrenches(cx, cy);
    AERO_CHECK(bw_ref.size() == bw_cur.size() && bw_ref.size() == 2);
    for (std::size_t i = 0; i < bw_ref.size(); ++i) {
        AERO_CHECK(bw_ref[i].body_id == bw_cur[i].body_id);
        AERO_CHECK(max_wrench_diff(bw_ref[i].wrench, bw_cur[i].wrench) < 1e-5);
    }

    for (std::size_t stride : {std::size_t{1}, std::size_t{5}}) {
        const auto s_ref = ref->step_and_sample_forces(20, 10, stride);
        const auto s_cur = curved->step_and_sample_forces(20, 10, stride);
        AERO_CHECK(!s_ref.diverged && !s_cur.diverged);
        AERO_CHECK(s_ref.sample_count == s_cur.sample_count);
        AERO_CHECK(std::abs(s_ref.fx_mean - s_cur.fx_mean) < 2e-6);
        AERO_CHECK(std::abs(s_ref.fy_mean - s_cur.fy_mean) < 2e-6);
        AERO_CHECK(std::abs(s_ref.fx_rms - s_cur.fx_rms) < 2e-6);
        AERO_CHECK(std::abs(s_ref.fy_rms - s_cur.fy_rms) < 2e-6);
    }
    return 0;
}

int verify_q_half_equivalence_3d(std::string_view backend) {
    SolverConfig cfg;
    cfg.nx = 28;
    cfg.ny = 18;
    cfg.nz = 18;
    cfg.nu = 0.04f;
    cfg.u_inlet = 0.04f;
    cfg.collision = CollisionModel::RR;
    cfg.boundary = BoundaryCondition::ChannelMovingGround;

    const double cx = 10.0;
    const double cy = 8.5;
    const double cz = 8.5;
    std::vector<std::uint8_t> mask(cfg.nx * cfg.ny * cfg.nz, 0);
    std::vector<std::size_t> wall_idx;
    std::vector<Scalar> wux, wuy, wuz;
    for (std::size_t z = 0; z < cfg.nz; ++z) {
        for (std::size_t y = 0; y < cfg.ny; ++y) {
            for (std::size_t x = 0; x < cfg.nx; ++x) {
                const double dx = static_cast<double>(x) - cx;
                const double dy = static_cast<double>(y) - cy;
                const double dz = static_cast<double>(z) - cz;
                if (dx * dx + dy * dy + dz * dz <= 3.1 * 3.1) {
                    const std::size_t idx = (z * cfg.ny + y) * cfg.nx + x;
                    mask[idx] = (z < cfg.nz / 2) ? 1 : 4;
                    wall_idx.push_back(idx);
                    wux.push_back(static_cast<Scalar>(-0.006 * dy));
                    wuy.push_back(static_cast<Scalar>(0.006 * dx));
                    wuz.push_back(Scalar{0});
                }
            }
        }
    }

    auto ref = aero_rl::create_solver(backend, cfg);
    auto curved = aero_rl::create_solver(backend, cfg);
    ref->set_obstacle_mask(mask.data(), mask.size());
    curved->set_obstacle_mask(mask.data(), mask.size());
    const auto links = make_constant_q_links_3d(mask, cfg.nx, cfg.ny, cfg.nz, Scalar{0.5f});
    curved->set_curved_boundary_links(
        links.cells.data(), links.dirs.data(), links.q.data(), links.cells.size());

    ref->reset();
    curved->reset();
    ref->set_wall_velocity_cells(
        wall_idx.data(), wux.data(), wuy.data(), wuz.data(), wall_idx.size());
    curved->set_wall_velocity_cells(
        wall_idx.data(), wux.data(), wuy.data(), wuz.data(), wall_idx.size());
    ref->step(24);
    curved->step(24);

    AERO_CHECK(max_abs_diff(ref->density(), curved->density()) < 2e-6);
    AERO_CHECK(max_abs_diff(ref->velocity_x(), curved->velocity_x()) < 2e-6);
    AERO_CHECK(max_abs_diff(ref->velocity_y(), curved->velocity_y()) < 2e-6);
    AERO_CHECK(max_abs_diff(ref->velocity_z(), curved->velocity_z()) < 2e-6);

    const auto w_ref = ref->compute_wrench(cx, cy, cz);
    const auto w_cur = curved->compute_wrench(cx, cy, cz);
    AERO_CHECK(max_wrench_diff(w_ref, w_cur) < 1e-5);

    const auto bw_ref = ref->compute_body_wrenches(cx, cy, cz);
    const auto bw_cur = curved->compute_body_wrenches(cx, cy, cz);
    AERO_CHECK(bw_ref.size() == bw_cur.size() && bw_ref.size() == 2);
    for (std::size_t i = 0; i < bw_ref.size(); ++i) {
        AERO_CHECK(bw_ref[i].body_id == bw_cur[i].body_id);
        AERO_CHECK(max_wrench_diff(bw_ref[i].wrench, bw_cur[i].wrench) < 1e-5);
    }

    for (std::size_t stride : {std::size_t{1}, std::size_t{5}}) {
        const auto s_ref = ref->step_and_sample_forces(15, 10, stride);
        const auto s_cur = curved->step_and_sample_forces(15, 10, stride);
        AERO_CHECK(!s_ref.diverged && !s_cur.diverged);
        AERO_CHECK(std::abs(s_ref.fx_mean - s_cur.fx_mean) < 2e-6);
        AERO_CHECK(std::abs(s_ref.fy_mean - s_cur.fy_mean) < 2e-6);
        AERO_CHECK(std::abs(s_ref.fz_mean - s_cur.fz_mean) < 2e-6);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// 2. 2D Sub-Grid Offset Poiseuille 2nd-Order Convergence Verification
// ---------------------------------------------------------------------------

double run_offset_poiseuille_2d(
    std::string_view backend,
    std::size_t ny,
    double q_bot,
    double q_top,
    bool use_bouzidi) {
    const double h_eff = static_cast<double>(ny - 3) + q_bot + q_top;
    const double y_bot = 1.0 - q_bot;
    const double y_top = static_cast<double>(ny - 2) + q_top;

    SolverConfig cfg;
    cfg.nx = 4 * ny;
    cfg.ny = ny;
    cfg.nu = 0.12f;
    cfg.u_inlet = 0.02f;
    cfg.collision = CollisionModel::TRT;
    cfg.trt_magic = 0.1875f; // Lambda = 3/16 eliminates TRT bounce-back slip error.
    cfg.boundary = BoundaryCondition::ChannelFreeSlip;

    std::vector<std::uint8_t> mask(cfg.nx * cfg.ny, 0);
    for (std::size_t x = 0; x < cfg.nx; ++x) {
        mask[x] = 1;
        mask[(cfg.ny - 1) * cfg.nx + x] = 1;
    }

    auto solver = aero_rl::create_solver(backend, cfg);
    solver->set_obstacle_mask(mask.data(), mask.size());

    if (use_bouzidi) {
        CurvedLinkList links;
        const auto nx_s = static_cast<std::ptrdiff_t>(cfg.nx);
        for (std::size_t x = 0; x < cfg.nx; ++x) {
            for (int d = 1; d < 9; ++d) {
                const std::ptrdiff_t nbx = static_cast<std::ptrdiff_t>(x) + kCx2[d];
                if (nbx < 0 || nbx >= nx_s) {
                    continue;
                }
                if (kCy2[d] == -1) {
                    links.cells.push_back(1 * cfg.nx + x);
                    links.dirs.push_back(static_cast<std::uint8_t>(d));
                    links.q.push_back(static_cast<Scalar>(q_bot));
                } else if (kCy2[d] == 1) {
                    links.cells.push_back((cfg.ny - 2) * cfg.nx + x);
                    links.dirs.push_back(static_cast<std::uint8_t>(d));
                    links.q.push_back(static_cast<Scalar>(q_top));
                }
            }
        }
        solver->set_curved_boundary_links(
            links.cells.data(), links.dirs.data(), links.q.data(), links.cells.size());
    }

    solver->reset();
    // Diffusive relaxation time ~ 2.5 * H^2 / nu ensures full steady-state convergence.
    const auto steps = static_cast<std::size_t>(std::ceil(3.0 * h_eff * h_eff / cfg.nu));
    solver->step(steps);

    const auto rho = solver->density();
    const auto ux = solver->velocity_x();
    const std::size_t xm = cfg.nx / 2;
    const std::size_t yc = cfg.ny / 2;
    const std::size_t span_x = std::max<std::size_t>(4, cfg.nx / 8);
    const double dp_dx =
        (static_cast<double>(rho.data[yc * cfg.nx + (xm + span_x)]) -
         static_cast<double>(rho.data[yc * cfg.nx + (xm - span_x)])) /
        (3.0 * static_cast<double>(2 * span_x));
    const double grad_p = -dp_dx;

    const double rho_local = static_cast<double>(rho.data[yc * cfg.nx + xm]);
    double err_sq = 0.0;
    double ref_sq = 0.0;
    for (std::size_t y = 1; y + 1 < cfg.ny; ++y) {
        const double yf = static_cast<double>(y);
        const double u_exact =
            grad_p / (2.0 * rho_local * static_cast<double>(cfg.nu)) *
            (yf - y_bot) * (y_top - yf);
        const double u_num = static_cast<double>(ux.data[y * cfg.nx + xm]);
        err_sq += (u_num - u_exact) * (u_num - u_exact);
        ref_sq += u_exact * u_exact;
    }
    return std::sqrt(err_sq / ref_sq);
}

int verify_2d_offset_poiseuille_convergence(std::string_view backend) {
    constexpr double kQBot = 0.25;
    constexpr double kQTop = 0.35;
    constexpr std::array<std::size_t, 3> kNys = {11, 19, 35};

    std::array<double, 3> err_stair{};
    std::array<double, 3> err_bouzidi{};
    std::array<double, 3> h_vals{};
    for (std::size_t i = 0; i < kNys.size(); ++i) {
        h_vals[i] = static_cast<double>(kNys[i] - 3) + kQBot + kQTop;
        err_stair[i] = run_offset_poiseuille_2d(backend, kNys[i], kQBot, kQTop, false);
        err_bouzidi[i] = run_offset_poiseuille_2d(backend, kNys[i], kQBot, kQTop, true);
    }

    const double order_stair =
        std::log(err_stair[0] / err_stair[2]) / std::log(h_vals[2] / h_vals[0]);
    const double order_bouzidi =
        std::log(err_bouzidi[0] / err_bouzidi[2]) / std::log(h_vals[2] / h_vals[0]);

    std::cout << "[" << backend << "] 2D offset Poiseuille: "
              << "stair_err={" << err_stair[0] << ", " << err_stair[1] << ", " << err_stair[2]
              << "} (order=" << order_stair << "), "
              << "bouzidi_err={" << err_bouzidi[0] << ", " << err_bouzidi[1] << ", "
              << err_bouzidi[2] << "} (order=" << order_bouzidi << ")\n";

    AERO_CHECK(order_stair < 1.25);
    AERO_CHECK(order_bouzidi >= 1.85);
    AERO_CHECK(err_bouzidi[2] < 0.05 * err_stair[2]);
    return 0;
}

// ---------------------------------------------------------------------------
// 3. 3D Non-Integer Circular Pipe Hagen-Poiseuille Accuracy Verification
// ---------------------------------------------------------------------------

double run_circular_pipe_3d(std::string_view backend, double radius, bool use_bouzidi) {
    const auto span = static_cast<std::size_t>(std::ceil(2.0 * radius)) + 4;
    SolverConfig cfg;
    cfg.nx = 2 * span;
    cfg.ny = span;
    cfg.nz = span;
    cfg.nu = 0.12f;
    cfg.u_inlet = static_cast<Scalar>(0.012 * (6.3 / radius));
    cfg.collision = CollisionModel::TRT;
    cfg.trt_magic = 0.1875f;
    cfg.boundary = BoundaryCondition::ChannelFreeSlip;

    const double cy = 0.5 * static_cast<double>(cfg.ny - 1);
    const double cz = 0.5 * static_cast<double>(cfg.nz - 1);
    const double r2 = radius * radius;
    std::vector<std::uint8_t> mask(cfg.nx * cfg.ny * cfg.nz, 0);
    for (std::size_t z = 0; z < cfg.nz; ++z) {
        const double dz = static_cast<double>(z) - cz;
        for (std::size_t y = 0; y < cfg.ny; ++y) {
            const double dy = static_cast<double>(y) - cy;
            const std::uint8_t solid = (dy * dy + dz * dz >= r2) ? 1 : 0;
            for (std::size_t x = 0; x < cfg.nx; ++x) {
                mask[(z * cfg.ny + y) * cfg.nx + x] = solid;
            }
        }
    }

    auto solver = aero_rl::create_solver(backend, cfg);
    solver->set_obstacle_mask(mask.data(), mask.size());

    if (use_bouzidi) {
        CurvedLinkList links;
        const auto nx_s = static_cast<std::ptrdiff_t>(cfg.nx);
        const auto ny_s = static_cast<std::ptrdiff_t>(cfg.ny);
        const auto nz_s = static_cast<std::ptrdiff_t>(cfg.nz);
        for (std::size_t z = 0; z < cfg.nz; ++z) {
            const double dz0 = static_cast<double>(z) - cz;
            for (std::size_t y = 0; y < cfg.ny; ++y) {
                const double dy0 = static_cast<double>(y) - cy;
                for (std::size_t x = 0; x < cfg.nx; ++x) {
                    const std::size_t idx = (z * cfg.ny + y) * cfg.nx + x;
                    if (mask[idx] != 0) {
                        continue;
                    }
                    for (int d = 1; d < 19; ++d) {
                        const std::ptrdiff_t nbx = static_cast<std::ptrdiff_t>(x) + kCx3[d];
                        const std::ptrdiff_t nby = static_cast<std::ptrdiff_t>(y) + kCy3[d];
                        const std::ptrdiff_t nbz = static_cast<std::ptrdiff_t>(z) + kCz3[d];
                        if (nbx < 0 || nbx >= nx_s || nby < 0 || nby >= ny_s ||
                            nbz < 0 || nbz >= nz_s) {
                            continue;
                        }
                        const auto nb =
                            static_cast<std::size_t>((nbz * ny_s + nby) * nx_s + nbx);
                        if (mask[nb] == 0) {
                            continue;
                        }
                        // Ray (dy0 + q*cy_d)^2 + (dz0 + q*cz_d)^2 = R^2
                        const double a = static_cast<double>(kCy3[d] * kCy3[d] + kCz3[d] * kCz3[d]);
                        const double b = 2.0 * (dy0 * kCy3[d] + dz0 * kCz3[d]);
                        const double c = dy0 * dy0 + dz0 * dz0 - r2;
                        const double disc = std::max(0.0, b * b - 4.0 * a * c);
                        double q = (-b + std::sqrt(disc)) / (2.0 * a);
                        q = std::clamp(q, 1e-4, 1.0);
                        links.cells.push_back(idx);
                        links.dirs.push_back(static_cast<std::uint8_t>(d));
                        links.q.push_back(static_cast<Scalar>(q));
                    }
                }
            }
        }
        solver->set_curved_boundary_links(
            links.cells.data(), links.dirs.data(), links.q.data(), links.cells.size());
    }

    solver->reset();
    const auto steps = static_cast<std::size_t>(std::ceil(4.0 * radius * radius / cfg.nu));
    solver->step(steps);

    const auto rho = solver->density();
    const auto ux = solver->velocity_x();
    const std::size_t xm = cfg.nx / 2;
    const std::size_t ym = cfg.ny / 2;
    const std::size_t zm = cfg.nz / 2;
    const double dp_dx =
        (static_cast<double>(rho.data[(zm * cfg.ny + ym) * cfg.nx + (xm + 2)]) -
         static_cast<double>(rho.data[(zm * cfg.ny + ym) * cfg.nx + (xm - 2)])) /
        (3.0 * 4.0);
    const double grad_p = -dp_dx;

    const double rho_local = static_cast<double>(rho.data[(zm * cfg.ny + ym) * cfg.nx + xm]);
    double err_sq = 0.0;
    double ref_sq = 0.0;
    for (std::size_t z = 0; z < cfg.nz; ++z) {
        const double dz = static_cast<double>(z) - cz;
        for (std::size_t y = 0; y < cfg.ny; ++y) {
            const double dy = static_cast<double>(y) - cy;
            const std::size_t idx = (z * cfg.ny + y) * cfg.nx + xm;
            if (mask[idx] != 0) {
                continue;
            }
            const double u_exact =
                grad_p / (4.0 * rho_local * static_cast<double>(cfg.nu)) *
                (r2 - (dy * dy + dz * dz));
            const double u_num = static_cast<double>(ux.data[idx]);
            err_sq += (u_num - u_exact) * (u_num - u_exact);
            ref_sq += u_exact * u_exact;
        }
    }
    return std::sqrt(err_sq / ref_sq);
}

int verify_3d_circular_pipe_accuracy(std::string_view backend) {
    const double e_stair_6 = run_circular_pipe_3d(backend, 6.3, false);
    const double e_bouz_6 = run_circular_pipe_3d(backend, 6.3, true);
    const double e_stair_9 = run_circular_pipe_3d(backend, 9.3, false);
    const double e_bouz_9 = run_circular_pipe_3d(backend, 9.3, true);
    const double order_bouz = std::log(e_bouz_6 / e_bouz_9) / std::log(9.3 / 6.3);

    std::cout << "[" << backend << "] 3D circular pipe: R=6.3 stair=" << e_stair_6
              << " bouz=" << e_bouz_6 << " | R=9.3 stair=" << e_stair_9
              << " bouz=" << e_bouz_9 << " (bouz_order=" << order_bouz << ")\n";

    AERO_CHECK(e_bouz_6 < 0.30 * e_stair_6);
    AERO_CHECK(e_bouz_9 < 0.25 * e_stair_9);
    AERO_CHECK(order_bouz >= 1.6);
    return 0;
}

// ---------------------------------------------------------------------------
// 4. Narrow-Gap Automatic Degradation & Sub-Grid Moving-Wall Couette
// ---------------------------------------------------------------------------

int verify_narrow_gap_and_couette(std::string_view backend) {
    // (a) 1-cell narrow gap: fluid only at y == 2, solid at y == 0,1,3,4 -> xff is solid.
    {
        SolverConfig cfg;
        cfg.nx = 24;
        cfg.ny = 5;
        cfg.nu = 0.05f;
        cfg.u_inlet = 0.02f;
        cfg.boundary = BoundaryCondition::ChannelFreeSlip;

        std::vector<std::uint8_t> mask(cfg.nx * cfg.ny, 1);
        for (std::size_t x = 0; x < cfg.nx; ++x) {
            mask[2 * cfg.nx + x] = 0;
        }
        CurvedLinkList links;
        for (std::size_t x = 1; x + 1 < cfg.nx; ++x) {
            links.cells.push_back(2 * cfg.nx + x);
            links.dirs.push_back(4); // -y -> y=1 (solid)
            links.q.push_back(0.15f);
            links.cells.push_back(2 * cfg.nx + x);
            links.dirs.push_back(2); // +y -> y=3 (solid)
            links.q.push_back(0.85f);
        }
        auto solver = aero_rl::create_solver(backend, cfg);
        solver->set_obstacle_mask(mask.data(), mask.size());
        solver->set_curved_boundary_links(
            links.cells.data(), links.dirs.data(), links.q.data(), links.cells.size());
        solver->reset();
        solver->step(120);
        AERO_CHECK(!solver->is_diverged());
    }

    // (b) 2D sub-grid moving-wall Couette flow: q_bot = 0.2 (static), q_top = 0.8 (u_w = 0.04).
    {
        constexpr double kQBot = 0.2;
        constexpr double kQTop = 0.8;
        constexpr double kUw = 0.04;
        SolverConfig cfg;
        cfg.nx = 12;
        cfg.ny = 16;
        cfg.nu = 0.1f;
        cfg.u_inlet = 0.0f;
        cfg.collision = CollisionModel::TRT;
        cfg.trt_magic = 0.1875f;
        cfg.boundary = BoundaryCondition::Periodic;

        std::vector<std::uint8_t> mask(cfg.nx * cfg.ny, 0);
        std::vector<std::size_t> wall_idx;
        std::vector<Scalar> wux, wuy;
        for (std::size_t x = 0; x < cfg.nx; ++x) {
            mask[x] = 1;
            const std::size_t top_i = (cfg.ny - 1) * cfg.nx + x;
            mask[top_i] = 1;
            wall_idx.push_back(top_i);
            wux.push_back(static_cast<Scalar>(kUw));
            wuy.push_back(Scalar{0});
        }
        CurvedLinkList links;
        for (std::size_t x = 0; x < cfg.nx; ++x) {
            for (int d = 1; d < 9; ++d) {
                if (kCy2[d] == -1) {
                    links.cells.push_back(1 * cfg.nx + x);
                    links.dirs.push_back(static_cast<std::uint8_t>(d));
                    links.q.push_back(static_cast<Scalar>(kQBot));
                } else if (kCy2[d] == 1) {
                    links.cells.push_back((cfg.ny - 2) * cfg.nx + x);
                    links.dirs.push_back(static_cast<std::uint8_t>(d));
                    links.q.push_back(static_cast<Scalar>(kQTop));
                }
            }
        }
        auto solver = aero_rl::create_solver(backend, cfg);
        solver->set_obstacle_mask(mask.data(), mask.size());
        solver->set_curved_boundary_links(
            links.cells.data(), links.dirs.data(), links.q.data(), links.cells.size());
        solver->reset();
        solver->set_wall_velocity_cells(
            wall_idx.data(), wux.data(), wuy.data(), nullptr, wall_idx.size());
        solver->step(4000);
        AERO_CHECK(!solver->is_diverged());

        const double y_bot = 1.0 - kQBot;
        const double h_eff = static_cast<double>(cfg.ny - 3) + kQBot + kQTop;
        const auto ux = solver->velocity_x();
        double max_err = 0.0;
        for (std::size_t y = 1; y + 1 < cfg.ny; ++y) {
            const double u_exact = kUw * (static_cast<double>(y) - y_bot) / h_eff;
            max_err = std::max(max_err, std::abs(static_cast<double>(ux.data[y * cfg.nx + 6]) - u_exact));
        }
        AERO_CHECK(max_err < 1e-4);
    }

    // (c) 3D sub-grid moving-wall Couette flow (exercises 3D q < 0.5 & q >= 0.5 + Ladd terms).
    {
        constexpr double kQBot = 0.2;
        constexpr double kQTop = 0.8;
        constexpr double kUw = 0.04;
        SolverConfig cfg;
        cfg.nx = 6;
        cfg.ny = 14;
        cfg.nz = 6;
        cfg.nu = 0.1f;
        cfg.u_inlet = 0.0f;
        cfg.collision = CollisionModel::TRT;
        cfg.trt_magic = 0.1875f;
        cfg.boundary = BoundaryCondition::Periodic;

        std::vector<std::uint8_t> mask(cfg.nx * cfg.ny * cfg.nz, 0);
        std::vector<std::size_t> wall_idx;
        std::vector<Scalar> wux, wuy, wuz;
        for (std::size_t z = 0; z < cfg.nz; ++z) {
            for (std::size_t x = 0; x < cfg.nx; ++x) {
                mask[(z * cfg.ny + 0) * cfg.nx + x] = 1;
                const std::size_t top_i = (z * cfg.ny + (cfg.ny - 1)) * cfg.nx + x;
                mask[top_i] = 1;
                wall_idx.push_back(top_i);
                wux.push_back(static_cast<Scalar>(kUw));
                wuy.push_back(Scalar{0});
                wuz.push_back(Scalar{0});
            }
        }
        CurvedLinkList links;
        for (std::size_t z = 0; z < cfg.nz; ++z) {
            for (std::size_t x = 0; x < cfg.nx; ++x) {
                for (int d = 1; d < 19; ++d) {
                    if (kCy3[d] == -1) {
                        links.cells.push_back((z * cfg.ny + 1) * cfg.nx + x);
                        links.dirs.push_back(static_cast<std::uint8_t>(d));
                        links.q.push_back(static_cast<Scalar>(kQBot));
                    } else if (kCy3[d] == 1) {
                        links.cells.push_back((z * cfg.ny + (cfg.ny - 2)) * cfg.nx + x);
                        links.dirs.push_back(static_cast<std::uint8_t>(d));
                        links.q.push_back(static_cast<Scalar>(kQTop));
                    }
                }
            }
        }
        auto solver = aero_rl::create_solver(backend, cfg);
        solver->set_obstacle_mask(mask.data(), mask.size());
        solver->set_curved_boundary_links(
            links.cells.data(), links.dirs.data(), links.q.data(), links.cells.size());
        solver->reset();
        solver->set_wall_velocity_cells(
            wall_idx.data(), wux.data(), wuy.data(), wuz.data(), wall_idx.size());
        solver->step(3000);
        AERO_CHECK(!solver->is_diverged());

        const double y_bot = 1.0 - kQBot;
        const double h_eff = static_cast<double>(cfg.ny - 3) + kQBot + kQTop;
        const auto ux = solver->velocity_x();
        double max_err = 0.0;
        for (std::size_t y = 1; y + 1 < cfg.ny; ++y) {
            const double u_exact = kUw * (static_cast<double>(y) - y_bot) / h_eff;
            const std::size_t idx = (3 * cfg.ny + y) * cfg.nx + 3;
            max_err = std::max(max_err, std::abs(static_cast<double>(ux.data[idx]) - u_exact));
        }
        AERO_CHECK(max_err < 1e-4);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// 5. Validation, Lifecycle, Fused Equivalence, Snapshot & CPU/CUDA Parity
// ---------------------------------------------------------------------------

int verify_validation_and_lifecycle(std::string_view backend) {
    SolverConfig cfg;
    cfg.nx = 24;
    cfg.ny = 16;
    cfg.nu = 0.03f;
    cfg.u_inlet = 0.04f;
    cfg.boundary = BoundaryCondition::ChannelFreeSlip;

    auto solver = aero_rl::create_solver(backend, cfg);
    auto mask = aero_rl::test::make_cylinder_mask(cfg.nx, cfg.ny, 10.0, 7.5, 3.0);
    solver->set_obstacle_mask(mask.data(), mask.size());

    auto expect_throw = [&](std::size_t cell, std::uint8_t dir, Scalar q) {
        bool threw = false;
        try {
            solver->set_curved_boundary_links(&cell, &dir, &q, 1);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        return threw;
    };

    const std::size_t solid_cell = 7 * cfg.nx + 10;
    const std::size_t far_fluid = 1 * cfg.nx + 1;
    const auto valid_links = make_constant_q_links_2d(mask, cfg.nx, cfg.ny, Scalar{0.35f});
    AERO_CHECK(!valid_links.cells.empty());

    AERO_CHECK(expect_throw(cfg.nx * cfg.ny, 1, 0.5f));                 // OOB cell
    AERO_CHECK(expect_throw(solid_cell, 1, 0.5f));                      // solid xf
    AERO_CHECK(expect_throw(valid_links.cells[0], 0, 0.5f));            // dir == 0
    AERO_CHECK(expect_throw(valid_links.cells[0], 9, 0.5f));            // dir >= Q
    AERO_CHECK(expect_throw(valid_links.cells[0], valid_links.dirs[0], 0.0f));  // q <= 0
    AERO_CHECK(expect_throw(valid_links.cells[0], valid_links.dirs[0], 1.01f)); // q > 1
    AERO_CHECK(expect_throw(
        valid_links.cells[0], valid_links.dirs[0], std::numeric_limits<Scalar>::quiet_NaN()));
    AERO_CHECK(expect_throw(far_fluid, 1, 0.5f));                       // fluid neighbor xs

    // Duplicate (cell, dir) must throw.
    {
        const std::array<std::size_t, 2> dup_c = {valid_links.cells[0], valid_links.cells[0]};
        const std::array<std::uint8_t, 2> dup_d = {valid_links.dirs[0], valid_links.dirs[0]};
        const std::array<Scalar, 2> dup_q = {0.3f, 0.7f};
        bool threw = false;
        try {
            solver->set_curved_boundary_links(dup_c.data(), dup_d.data(), dup_q.data(), 2);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        AERO_CHECK(threw);
    }

    // set_obstacle_mask clears active curved links; reset preserves them.
    solver->set_curved_boundary_links(
        valid_links.cells.data(), valid_links.dirs.data(), valid_links.q.data(),
        valid_links.cells.size());
    solver->reset();
    AERO_CHECK(solver->compute_forces().fx == 0.0);
    solver->step(12);
    const auto f_curved = solver->compute_forces();

    // Setting mask clears curved links -> must now match plain half-way bounce-back.
    solver->set_obstacle_mask(mask.data(), mask.size());
    solver->reset();
    solver->step(12);
    const auto f_plain = solver->compute_forces();
    AERO_CHECK(std::abs(f_curved.fx - f_plain.fx) > 1e-4);
    return 0;
}

void setup_all_features_3d(
    ISolver& solver,
    const SolverConfig& cfg,
    const std::vector<std::uint8_t>& mask,
    const std::vector<std::size_t>& wall_idx,
    const std::vector<Scalar>& wux,
    const std::vector<Scalar>& wuy,
    const std::vector<Scalar>& wuz,
    const CurvedLinkList& links) {
    (void)cfg;
    solver.set_obstacle_mask(mask.data(), mask.size());
    solver.set_curved_boundary_links(
        links.cells.data(), links.dirs.data(), links.q.data(), links.cells.size());
    solver.reset();
    solver.set_wall_velocity_cells(
        wall_idx.data(), wux.data(), wuy.data(), wuz.data(), wall_idx.size());
}

int verify_full_features_and_parity() {
    SolverConfig cfg;
    cfg.nx = 24;
    cfg.ny = 16;
    cfg.nz = 16;
    cfg.nu = 0.03f;
    cfg.u_inlet = 0.04f;
    cfg.collision = CollisionModel::RR;
    cfg.boundary = BoundaryCondition::ChannelMovingGround;
    cfg.smagorinsky_cs = 0.14f;
    cfg.sponge_width = 5;
    cfg.sponge_strength = 0.35f;

    const double cx = 9.2;
    const double cy = 7.7;
    const double cz = 7.6;
    const double radius = 2.85;
    std::vector<std::uint8_t> mask(cfg.nx * cfg.ny * cfg.nz, 0);
    std::vector<std::size_t> wall_idx;
    std::vector<Scalar> wux, wuy, wuz;
    for (std::size_t z = 0; z < cfg.nz; ++z) {
        for (std::size_t y = 0; y < cfg.ny; ++y) {
            for (std::size_t x = 0; x < cfg.nx; ++x) {
                const double dx = static_cast<double>(x) - cx;
                const double dy = static_cast<double>(y) - cy;
                const double dz = static_cast<double>(z) - cz;
                if (dx * dx + dy * dy + dz * dz <= radius * radius) {
                    const std::size_t idx = (z * cfg.ny + y) * cfg.nx + x;
                    mask[idx] = (y < cfg.ny / 2) ? 1 : 2;
                    wall_idx.push_back(idx);
                    wux.push_back(static_cast<Scalar>(-0.005 * dy));
                    wuy.push_back(static_cast<Scalar>(0.005 * dx));
                    wuz.push_back(Scalar{0});
                }
            }
        }
    }

    // Build varying sub-grid q links for the sphere.
    CurvedLinkList links;
    const auto nx_s = static_cast<std::ptrdiff_t>(cfg.nx);
    const auto ny_s = static_cast<std::ptrdiff_t>(cfg.ny);
    const auto nz_s = static_cast<std::ptrdiff_t>(cfg.nz);
    for (std::size_t z = 0; z < cfg.nz; ++z) {
        for (std::size_t y = 0; y < cfg.ny; ++y) {
            for (std::size_t x = 0; x < cfg.nx; ++x) {
                const std::size_t idx = (z * cfg.ny + y) * cfg.nx + x;
                if (mask[idx] != 0) {
                    continue;
                }
                const double dx0 = static_cast<double>(x) - cx;
                const double dy0 = static_cast<double>(y) - cy;
                const double dz0 = static_cast<double>(z) - cz;
                for (int d = 1; d < 19; ++d) {
                    const std::ptrdiff_t nbx = static_cast<std::ptrdiff_t>(x) + kCx3[d];
                    const std::ptrdiff_t nby = static_cast<std::ptrdiff_t>(y) + kCy3[d];
                    const std::ptrdiff_t nbz = static_cast<std::ptrdiff_t>(z) + kCz3[d];
                    if (nbx < 0 || nbx >= nx_s || nby < 0 || nby >= ny_s ||
                        nbz < 0 || nbz >= nz_s) {
                        continue;
                    }
                    const auto nb = static_cast<std::size_t>((nbz * ny_s + nby) * nx_s + nbx);
                    if (mask[nb] == 0) {
                        continue;
                    }
                    const double a = static_cast<double>(
                        kCx3[d] * kCx3[d] + kCy3[d] * kCy3[d] + kCz3[d] * kCz3[d]);
                    const double b = 2.0 * (dx0 * kCx3[d] + dy0 * kCy3[d] + dz0 * kCz3[d]);
                    const double c = dx0 * dx0 + dy0 * dy0 + dz0 * dz0 - radius * radius;
                    const double disc = std::max(0.0, b * b - 4.0 * a * c);
                    const double q = std::clamp((-b - std::sqrt(disc)) / (2.0 * a), 1e-3, 1.0);
                    links.cells.push_back(idx);
                    links.dirs.push_back(static_cast<std::uint8_t>(d));
                    links.q.push_back(static_cast<Scalar>(q));
                }
            }
        }
    }

    // Fused step(1)*10 == step(10) + snapshot same-topology & changed-topology restore on CPU.
    auto cpu_batch = aero_rl::create_solver("cpu", cfg);
    auto cpu_single = aero_rl::create_solver("cpu", cfg);
    setup_all_features_3d(*cpu_batch, cfg, mask, wall_idx, wux, wuy, wuz, links);
    setup_all_features_3d(*cpu_single, cfg, mask, wall_idx, wux, wuy, wuz, links);

    cpu_batch->step(10);
    for (int s = 0; s < 10; ++s) {
        cpu_single->step(1);
    }
    AERO_CHECK(max_abs_diff(cpu_batch->density(), cpu_single->density()) < 1e-5);
    AERO_CHECK(max_abs_diff(cpu_batch->velocity_x(), cpu_single->velocity_x()) < 1e-5);
    AERO_CHECK(max_wrench_diff(
                   cpu_batch->compute_wrench(cx, cy, cz),
                   cpu_single->compute_wrench(cx, cy, cz)) < 1e-5);

    // Snapshot test: save at step 10, advance 6, restore (same & changed topology), advance 6.
    cpu_batch->save_snapshot();
    cpu_batch->step(6);
    const auto w_after6 = cpu_batch->compute_wrench(cx, cy, cz);
    const auto bw_after6 = cpu_batch->compute_body_wrenches(cx, cy, cz);
    // Verify body wrenches sum strictly equals total wrench.
    WrenchResult bw_sum{};
    for (const auto& bw : bw_after6) {
        bw_sum.fx += bw.wrench.fx;
        bw_sum.fy += bw.wrench.fy;
        bw_sum.fz += bw.wrench.fz;
        bw_sum.mx += bw.wrench.mx;
        bw_sum.my += bw.wrench.my;
        bw_sum.mz += bw.wrench.mz;
    }
    AERO_CHECK(max_wrench_diff(w_after6, bw_sum) < 1e-11);

    // Same-topology restore
    cpu_batch->restore_snapshot();
    cpu_batch->step(6);
    AERO_CHECK(max_wrench_diff(w_after6, cpu_batch->compute_wrench(cx, cy, cz)) < 1e-11);

    // Changed-topology restore (clear mask & curved links, then restore snapshot)
    std::vector<std::uint8_t> empty_mask(mask.size(), 0);
    cpu_batch->set_obstacle_mask(empty_mask.data(), empty_mask.size());
    cpu_batch->restore_snapshot();
    cpu_batch->step(6);
    AERO_CHECK(max_wrench_diff(w_after6, cpu_batch->compute_wrench(cx, cy, cz)) < 1e-11);

#ifdef AERO_RL_ENABLE_CUDA
    auto gpu = aero_rl::create_solver("cuda", cfg);
    setup_all_features_3d(*gpu, cfg, mask, wall_idx, wux, wuy, wuz, links);
    gpu->step(10);
    gpu->save_snapshot();
    gpu->step(6);
    AERO_CHECK(!gpu->is_diverged());
    AERO_CHECK(max_abs_diff(cpu_batch->density(), gpu->density()) < 2e-5);
    AERO_CHECK(max_abs_diff(cpu_batch->velocity_x(), gpu->velocity_x()) < 2e-5);
    AERO_CHECK(max_abs_diff(cpu_batch->velocity_y(), gpu->velocity_y()) < 2e-5);
    AERO_CHECK(max_abs_diff(cpu_batch->velocity_z(), gpu->velocity_z()) < 2e-5);
    AERO_CHECK(max_wrench_diff(w_after6, gpu->compute_wrench(cx, cy, cz)) < 2e-5);

    const auto bw_gpu = gpu->compute_body_wrenches(cx, cy, cz);
    AERO_CHECK(bw_gpu.size() == bw_after6.size());
    for (std::size_t i = 0; i < bw_gpu.size(); ++i) {
        AERO_CHECK(bw_gpu[i].body_id == bw_after6[i].body_id);
        AERO_CHECK(max_wrench_diff(bw_gpu[i].wrench, bw_after6[i].wrench) < 2e-5);
    }

    // GPU same-topology & changed-topology snapshot restore parity.
    gpu->restore_snapshot();
    gpu->step(6);
    AERO_CHECK(max_wrench_diff(w_after6, gpu->compute_wrench(cx, cy, cz)) < 2e-5);
    gpu->set_obstacle_mask(empty_mask.data(), empty_mask.size());
    gpu->restore_snapshot();
    gpu->step(6);
    AERO_CHECK(max_wrench_diff(w_after6, gpu->compute_wrench(cx, cy, cz)) < 2e-5);
#endif
    return 0;
}

int verify_full_features_2d_parity() {
    SolverConfig cfg;
    cfg.nx = 40;
    cfg.ny = 20;
    cfg.nu = 0.03f;
    cfg.u_inlet = 0.04f;
    cfg.collision = CollisionModel::RR;
    cfg.boundary = BoundaryCondition::ChannelMovingGround;
    cfg.smagorinsky_cs = 0.14f;
    cfg.sponge_width = 6;
    cfg.sponge_strength = 0.35f;

    const double cx = 14.3;
    const double cy = 9.7;
    const double radius = 3.35;
    std::vector<std::uint8_t> mask(cfg.nx * cfg.ny, 0);
    std::vector<std::size_t> wall_idx;
    std::vector<Scalar> wux, wuy;
    for (std::size_t y = 0; y < cfg.ny; ++y) {
        for (std::size_t x = 0; x < cfg.nx; ++x) {
            const double dx = static_cast<double>(x) - cx;
            const double dy = static_cast<double>(y) - cy;
            if (dx * dx + dy * dy <= radius * radius) {
                const std::size_t idx = y * cfg.nx + x;
                mask[idx] = (y < cfg.ny / 2) ? 1 : 5;
                wall_idx.push_back(idx);
                wux.push_back(static_cast<Scalar>(-0.006 * dy));
                wuy.push_back(static_cast<Scalar>(0.006 * dx));
            }
        }
    }

    CurvedLinkList links;
    const auto nx_s = static_cast<std::ptrdiff_t>(cfg.nx);
    const auto ny_s = static_cast<std::ptrdiff_t>(cfg.ny);
    for (std::size_t y = 0; y < cfg.ny; ++y) {
        for (std::size_t x = 0; x < cfg.nx; ++x) {
            const std::size_t idx = y * cfg.nx + x;
            if (mask[idx] != 0) {
                continue;
            }
            const double dx0 = static_cast<double>(x) - cx;
            const double dy0 = static_cast<double>(y) - cy;
            for (int d = 1; d < 9; ++d) {
                const std::ptrdiff_t nbx = static_cast<std::ptrdiff_t>(x) + kCx2[d];
                const std::ptrdiff_t nby = static_cast<std::ptrdiff_t>(y) + kCy2[d];
                if (nbx < 0 || nbx >= nx_s || nby < 0 || nby >= ny_s) {
                    continue;
                }
                if (mask[static_cast<std::size_t>(nby * nx_s + nbx)] == 0) {
                    continue;
                }
                const double a = static_cast<double>(kCx2[d] * kCx2[d] + kCy2[d] * kCy2[d]);
                const double b = 2.0 * (dx0 * kCx2[d] + dy0 * kCy2[d]);
                const double c = dx0 * dx0 + dy0 * dy0 - radius * radius;
                const double disc = std::max(0.0, b * b - 4.0 * a * c);
                const double q = std::clamp((-b - std::sqrt(disc)) / (2.0 * a), 1e-3, 1.0);
                links.cells.push_back(idx);
                links.dirs.push_back(static_cast<std::uint8_t>(d));
                links.q.push_back(static_cast<Scalar>(q));
            }
        }
    }

    auto setup = [&](ISolver& s) {
        s.set_obstacle_mask(mask.data(), mask.size());
        s.set_curved_boundary_links(
            links.cells.data(), links.dirs.data(), links.q.data(), links.cells.size());
        s.reset();
        s.set_wall_velocity_cells(wall_idx.data(), wux.data(), wuy.data(), nullptr, wall_idx.size());
    };

    auto cpu_batch = aero_rl::create_solver("cpu", cfg);
    auto cpu_single = aero_rl::create_solver("cpu", cfg);
    setup(*cpu_batch);
    setup(*cpu_single);
    cpu_batch->step(12);
    for (int s = 0; s < 12; ++s) {
        cpu_single->step(1);
    }
    AERO_CHECK(max_abs_diff(cpu_batch->density(), cpu_single->density()) < 1e-5);
    AERO_CHECK(max_wrench_diff(
                   cpu_batch->compute_wrench(cx, cy), cpu_single->compute_wrench(cx, cy)) < 1e-5);

    cpu_batch->save_snapshot();
    cpu_batch->step(8);
    const auto w_ref = cpu_batch->compute_wrench(cx, cy);
    const auto bw_ref = cpu_batch->compute_body_wrenches(cx, cy);
    cpu_batch->restore_snapshot();
    cpu_batch->step(8);
    AERO_CHECK(max_wrench_diff(w_ref, cpu_batch->compute_wrench(cx, cy)) < 1e-11);

#ifdef AERO_RL_ENABLE_CUDA
    auto gpu = aero_rl::create_solver("cuda", cfg);
    setup(*gpu);
    gpu->step(12);
    gpu->save_snapshot();
    gpu->step(8);
    AERO_CHECK(max_abs_diff(cpu_batch->density(), gpu->density()) < 2e-5);
    AERO_CHECK(max_abs_diff(cpu_batch->velocity_x(), gpu->velocity_x()) < 2e-5);
    AERO_CHECK(max_abs_diff(cpu_batch->velocity_y(), gpu->velocity_y()) < 2e-5);
    AERO_CHECK(max_wrench_diff(w_ref, gpu->compute_wrench(cx, cy)) < 2e-5);
    const auto bw_gpu = gpu->compute_body_wrenches(cx, cy);
    AERO_CHECK(bw_gpu.size() == bw_ref.size());
    for (std::size_t i = 0; i < bw_gpu.size(); ++i) {
        AERO_CHECK(bw_gpu[i].body_id == bw_ref[i].body_id);
        AERO_CHECK(max_wrench_diff(bw_gpu[i].wrench, bw_ref[i].wrench) < 2e-5);
    }
    std::vector<std::uint8_t> empty_mask(mask.size(), 0);
    gpu->set_obstacle_mask(empty_mask.data(), empty_mask.size());
    gpu->restore_snapshot();
    gpu->step(8);
    AERO_CHECK(max_wrench_diff(w_ref, gpu->compute_wrench(cx, cy)) < 2e-5);
#endif
    return 0;
}

} // namespace

int main() {
    std::vector<std::string_view> backends = {"cpu"};
#ifdef AERO_RL_ENABLE_CUDA
    backends.push_back("cuda");
#endif
    for (const auto backend : backends) {
        if (verify_q_half_equivalence_2d(backend) != 0) return 1;
        if (verify_q_half_equivalence_3d(backend) != 0) return 1;
        if (verify_2d_offset_poiseuille_convergence(backend) != 0) return 1;
        if (verify_3d_circular_pipe_accuracy(backend) != 0) return 1;
        if (verify_narrow_gap_and_couette(backend) != 0) return 1;
        if (verify_validation_and_lifecycle(backend) != 0) return 1;
    }
    if (verify_full_features_2d_parity() != 0) return 1;
    if (verify_full_features_and_parity() != 0) return 1;
    std::cout << "test_bouzidi_curved_boundary passed.\n";
    return 0;
}
