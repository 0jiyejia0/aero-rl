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

struct WallSetup {
    std::vector<std::size_t> idx;
    std::vector<aero_rl::Scalar> ux;
    std::vector<aero_rl::Scalar> uy;
    std::vector<aero_rl::Scalar> uz;
};

WallSetup make_wall_setup_2d(
    const std::vector<std::uint8_t>& mask, std::size_t nx, std::size_t ny, double cx, double cy) {
    WallSetup w;
    for (std::size_t y = 0; y < ny; ++y) {
        for (std::size_t x = 0; x < nx; ++x) {
            const std::size_t i = y * nx + x;
            if (mask[i] != 0) {
                w.idx.push_back(i);
                w.ux.push_back(static_cast<aero_rl::Scalar>(-0.008 * (static_cast<double>(y) - cy)));
                w.uy.push_back(static_cast<aero_rl::Scalar>(+0.008 * (static_cast<double>(x) - cx)));
            }
        }
    }
    return w;
}

WallSetup make_wall_setup_3d(
    const std::vector<std::uint8_t>& mask,
    std::size_t nx,
    std::size_t ny,
    std::size_t nz,
    double cy) {
    WallSetup w;
    for (std::size_t z = 0; z < nz; ++z) {
        for (std::size_t y = 0; y < ny; ++y) {
            for (std::size_t x = 0; x < nx; ++x) {
                const std::size_t i = (z * ny + y) * nx + x;
                if (mask[i] != 0 && std::abs(static_cast<double>(y) - cy) > 2.2) {
                    w.idx.push_back(i);
                    w.ux.push_back(0.01f);
                    w.uy.push_back(0.03f);
                    w.uz.push_back(-0.01f);
                }
            }
        }
    }
    return w;
}

void init_solver(
    aero_rl::ISolver& solver,
    const std::vector<std::uint8_t>& mask,
    const WallSetup* wall,
    bool is_3d) {
    solver.set_obstacle_mask(mask.data(), mask.size());
    solver.reset();
    if (wall != nullptr && !wall->idx.empty()) {
        solver.set_wall_velocity_cells(
            wall->idx.data(), wall->ux.data(), wall->uy.data(),
            is_3d ? wall->uz.data() : nullptr, wall->idx.size());
    }
}

int assert_fields_close(
    const aero_rl::ISolver& a,
    const aero_rl::ISolver& b,
    bool is_3d,
    float tol,
    const char* label) {
    const auto ra = a.density();
    const auto rb = b.density();
    const auto xa = a.velocity_x();
    const auto xb = b.velocity_x();
    const auto ya = a.velocity_y();
    const auto yb = b.velocity_y();
    float max_err = 0.0f;
    for (std::size_t i = 0; i < ra.size(); ++i) {
        max_err = std::max(max_err, std::abs(ra.data[i] - rb.data[i]));
        max_err = std::max(max_err, std::abs(xa.data[i] - xb.data[i]));
        max_err = std::max(max_err, std::abs(ya.data[i] - yb.data[i]));
    }
    if (is_3d) {
        const auto za = a.velocity_z();
        const auto zb = b.velocity_z();
        for (std::size_t i = 0; i < za.size(); ++i) {
            max_err = std::max(max_err, std::abs(za.data[i] - zb.data[i]));
        }
    }
    if (max_err >= tol) {
        std::cerr << "[FAIL] " << label << " max_field_err=" << max_err << " >= " << tol << '\n';
        return 1;
    }
    return 0;
}

int verify_split_case(
    std::string_view backend,
    const char* label,
    const aero_rl::SolverConfig& cfg,
    const std::vector<std::uint8_t>& mask,
    const WallSetup* wall,
    std::size_t n_steps) {
    const bool is_3d = (cfg.nz > 1);
    auto s_fused = aero_rl::create_solver(backend, cfg);
    auto s_single = aero_rl::create_solver(backend, cfg);
    auto s_chunked = aero_rl::create_solver(backend, cfg);

    init_solver(*s_fused, mask, wall, is_3d);
    init_solver(*s_single, mask, wall, is_3d);
    init_solver(*s_chunked, mask, wall, is_3d);

    s_fused->step(n_steps);
    for (std::size_t s = 0; s < n_steps; ++s) {
        s_single->step(1);
    }
    s_chunked->step(1);
    s_chunked->step(2);
    s_chunked->step(5);
    s_chunked->step(n_steps - 8);

    AERO_CHECK(!s_fused->is_diverged() && !s_single->is_diverged() && !s_chunked->is_diverged());
    AERO_CHECK(s_fused->step_count() == n_steps);
    AERO_CHECK(s_single->step_count() == n_steps);
    AERO_CHECK(s_chunked->step_count() == n_steps);

    if (assert_fields_close(*s_fused, *s_single, is_3d, 1e-6f, label) != 0) return 1;
    if (assert_fields_close(*s_fused, *s_chunked, is_3d, 1e-6f, label) != 0) return 1;

    const auto ff = s_fused->compute_forces();
    const auto fs = s_single->compute_forces();
    const auto fc = s_chunked->compute_forces();
    AERO_CHECK(std::abs(ff.fx - fs.fx) < 1e-6 && std::abs(ff.fy - fs.fy) < 1e-6);
    AERO_CHECK(std::abs(ff.fz - fs.fz) < 1e-6);
    AERO_CHECK(std::abs(ff.fx - fc.fx) < 1e-6 && std::abs(ff.fy - fc.fy) < 1e-6);
    AERO_CHECK(std::abs(ff.fz - fc.fz) < 1e-6);
    return 0;
}

int verify_step_split_equivalence(std::string_view backend) {
    // 2D matrix: all 4 BCs, TRT & BGK, laminar / sponge / LES+sponge / moving-wall+LES+sponge.
    const auto mask2 = aero_rl::test::make_cylinder_mask(48, 28, 14.0, 14.5, 4.0);
    const auto wall2 = make_wall_setup_2d(mask2, 48, 28, 14.0, 14.5);

    const aero_rl::BoundaryCondition all_bcs[4] = {
        aero_rl::BoundaryCondition::ChannelFreeSlip,
        aero_rl::BoundaryCondition::ChannelNoSlip,
        aero_rl::BoundaryCondition::Periodic,
        aero_rl::BoundaryCondition::ClosedBox,
    };
    for (const auto bc : all_bcs) {
        aero_rl::SolverConfig cfg;
        cfg.nx = 48;
        cfg.ny = 28;
        cfg.nu = 0.02f;
        cfg.u_inlet = 0.05f;
        cfg.boundary = bc;
        if (verify_split_case(backend, "2D BC laminar TRT", cfg, mask2, nullptr, 24) != 0) return 1;
    }

    for (const auto model : {aero_rl::CollisionModel::TRT, aero_rl::CollisionModel::BGK}) {
        aero_rl::SolverConfig cfg;
        cfg.nx = 48;
        cfg.ny = 28;
        cfg.nu = 0.015f;
        cfg.u_inlet = 0.05f;
        cfg.collision = model;
        cfg.sponge_width = 10;
        cfg.sponge_strength = 0.5f;
        if (verify_split_case(backend, "2D sponge", cfg, mask2, nullptr, 24) != 0) return 1;

        cfg.smagorinsky_cs = 0.15f;
        if (verify_split_case(backend, "2D LES+sponge+wall", cfg, mask2, &wall2, 24) != 0) return 1;
    }

    // 3D matrix: all 4 BCs, TRT & BGK, sponge, LES+sponge+moving-wall.
    const auto mask3 = aero_rl::test::make_sphere_mask(28, 16, 16, 9.0, 8.2, 7.5, 3.0);
    const auto wall3 = make_wall_setup_3d(mask3, 28, 16, 16, 8.2);
    for (const auto bc : all_bcs) {
        aero_rl::SolverConfig cfg;
        cfg.nx = 28;
        cfg.ny = 16;
        cfg.nz = 16;
        cfg.nu = 0.025f;
        cfg.u_inlet = 0.05f;
        cfg.boundary = bc;
        if (verify_split_case(backend, "3D BC laminar TRT", cfg, mask3, nullptr, 16) != 0) return 1;
    }

    for (const auto model : {aero_rl::CollisionModel::TRT, aero_rl::CollisionModel::BGK}) {
        aero_rl::SolverConfig cfg;
        cfg.nx = 28;
        cfg.ny = 16;
        cfg.nz = 16;
        cfg.nu = 0.02f;
        cfg.u_inlet = 0.05f;
        cfg.collision = model;
        cfg.sponge_width = 6;
        cfg.sponge_strength = 0.5f;
        if (verify_split_case(backend, "3D sponge", cfg, mask3, nullptr, 16) != 0) return 1;

        cfg.smagorinsky_cs = 0.15f;
        if (verify_split_case(backend, "3D LES+sponge+wall", cfg, mask3, &wall3, 16) != 0) return 1;
    }

    // OpenMP-threshold grids (>= 8192 cells) to exercise multi-threaded persistent CPU stepping.
    {
        aero_rl::SolverConfig cfg_omp2;
        cfg_omp2.nx = 128;
        cfg_omp2.ny = 72;
        cfg_omp2.nu = 0.015f;
        cfg_omp2.u_inlet = 0.05f;
        cfg_omp2.smagorinsky_cs = 0.14f;
        cfg_omp2.sponge_width = 16;
        cfg_omp2.sponge_strength = 0.5f;
        const auto m2 = aero_rl::test::make_cylinder_mask(128, 72, 32.0, 36.5, 6.0);
        const auto w2 = make_wall_setup_2d(m2, 128, 72, 32.0, 36.5);
        if (verify_split_case(backend, "2D OMP LES+sponge+wall", cfg_omp2, m2, &w2, 16) != 0) return 1;

        aero_rl::SolverConfig cfg_omp3;
        cfg_omp3.nx = 36;
        cfg_omp3.ny = 20;
        cfg_omp3.nz = 20;
        cfg_omp3.nu = 0.02f;
        cfg_omp3.u_inlet = 0.05f;
        cfg_omp3.smagorinsky_cs = 0.14f;
        cfg_omp3.sponge_width = 8;
        cfg_omp3.sponge_strength = 0.5f;
        const auto m3 = aero_rl::test::make_sphere_mask(36, 20, 20, 10.0, 10.2, 9.5, 3.0);
        const auto w3 = make_wall_setup_3d(m3, 36, 20, 20, 10.2);
        if (verify_split_case(backend, "3D OMP LES+sponge+wall", cfg_omp3, m3, &w3, 12) != 0) return 1;
    }
    return 0;
}

int verify_force_sampling_case(
    std::string_view backend,
    const char* label,
    const aero_rl::SolverConfig& cfg,
    const std::vector<std::uint8_t>& mask,
    const WallSetup* wall,
    std::size_t total_steps,
    std::size_t window,
    std::size_t stride) {
    const bool is_3d = (cfg.nz > 1);
    const bool has_wall = (wall != nullptr && !wall->idx.empty());

    auto s_fused = aero_rl::create_solver(backend, cfg);
    auto s_ref = aero_rl::create_solver(backend, cfg);
    init_solver(*s_fused, mask, wall, is_3d);
    init_solver(*s_ref, mask, wall, is_3d);

    const auto got = s_fused->step_and_sample_forces(total_steps, window, stride);

    // Reference: explicit step(1) loop sampling at the exact trailing window indices.
    const std::size_t n_samples = window / stride;
    const std::size_t settling = total_steps - n_samples * stride;
    std::size_t next_sample = settling + stride;
    std::vector<double> fx_v, fy_v, fz_v;
    fx_v.reserve(n_samples);
    fy_v.reserve(n_samples);
    fz_v.reserve(n_samples);

    for (std::size_t s = 1; s <= total_steps; ++s) {
        s_ref->step(1);
        if (s == next_sample) {
            const auto f = s_ref->compute_forces();
            fx_v.push_back(f.fx);
            fy_v.push_back(f.fy);
            fz_v.push_back(f.fz);
            next_sample += stride;
        }
    }
    AERO_CHECK(!got.diverged && !s_fused->is_diverged() && !s_ref->is_diverged());
    AERO_CHECK(got.sample_count == n_samples && fx_v.size() == n_samples);
    AERO_CHECK(s_fused->step_count() == total_steps);

    const double inv_n = 1.0 / static_cast<double>(n_samples);
    double mx = 0.0, my = 0.0, mz = 0.0;
    for (std::size_t k = 0; k < n_samples; ++k) {
        mx += fx_v[k];
        my += fy_v[k];
        mz += fz_v[k];
    }
    mx *= inv_n;
    my *= inv_n;
    mz *= inv_n;
    double vx = 0.0, vy = 0.0, vz = 0.0;
    for (std::size_t k = 0; k < n_samples; ++k) {
        vx += (fx_v[k] - mx) * (fx_v[k] - mx);
        vy += (fy_v[k] - my) * (fy_v[k] - my);
        vz += (fz_v[k] - mz) * (fz_v[k] - mz);
    }
    const double rx = std::sqrt(vx * inv_n);
    const double ry = std::sqrt(vy * inv_n);
    const double rz = std::sqrt(vz * inv_n);

    // Stationary walls match to double-reduction precision (< 1e-11); moving walls differ by
    // at most 1 float32 ULP in the bounced population roundtrip (< 1e-5).
    const double tol = has_wall ? 1e-5 : 1e-11;
    AERO_CHECK(std::abs(got.fx_mean - mx) < tol);
    AERO_CHECK(std::abs(got.fy_mean - my) < tol);
    AERO_CHECK(std::abs(got.fz_mean - mz) < tol);
    AERO_CHECK(std::abs(got.fx_rms - rx) < tol);
    AERO_CHECK(std::abs(got.fy_rms - ry) < tol);
    AERO_CHECK(std::abs(got.fz_rms - rz) < tol);

    return assert_fields_close(*s_fused, *s_ref, is_3d, 1e-6f, label);
}

int verify_force_sampling_alignment(std::string_view backend) {
    const auto mask2 = aero_rl::test::make_cylinder_mask(48, 28, 14.0, 14.5, 4.0);
    const auto wall2 = make_wall_setup_2d(mask2, 48, 28, 14.0, 14.5);

    aero_rl::SolverConfig cfg2;
    cfg2.nx = 48;
    cfg2.ny = 28;
    cfg2.nu = 0.015f;
    cfg2.u_inlet = 0.05f;
    cfg2.sponge_width = 10;
    cfg2.sponge_strength = 0.5f;

    // Edge cases: total_steps == 1, settling == 0 with stride == 1, plus stride == 1 & 5.
    if (verify_force_sampling_case(backend, "2D s=1 edge", cfg2, mask2, nullptr, 1, 1, 1) != 0) return 1;
    if (verify_force_sampling_case(backend, "2D no-settle s=1", cfg2, mask2, nullptr, 10, 10, 1) != 0) return 1;
    if (verify_force_sampling_case(backend, "2D stat s=1", cfg2, mask2, nullptr, 30, 15, 1) != 0) return 1;
    if (verify_force_sampling_case(backend, "2D stat s=5", cfg2, mask2, nullptr, 35, 20, 5) != 0) return 1;

    cfg2.smagorinsky_cs = 0.14f;
    if (verify_force_sampling_case(backend, "2D LES+wall s=1", cfg2, mask2, &wall2, 25, 15, 1) != 0) return 1;
    if (verify_force_sampling_case(backend, "2D LES+wall s=5", cfg2, mask2, &wall2, 35, 20, 5) != 0) return 1;

    const auto mask3 = aero_rl::test::make_sphere_mask(28, 16, 16, 9.0, 8.2, 7.5, 3.0);
    const auto wall3 = make_wall_setup_3d(mask3, 28, 16, 16, 8.2);

    aero_rl::SolverConfig cfg3;
    cfg3.nx = 28;
    cfg3.ny = 16;
    cfg3.nz = 16;
    cfg3.nu = 0.02f;
    cfg3.u_inlet = 0.05f;
    cfg3.sponge_width = 6;
    cfg3.sponge_strength = 0.5f;

    if (verify_force_sampling_case(backend, "3D s=1 edge", cfg3, mask3, nullptr, 1, 1, 1) != 0) return 1;
    if (verify_force_sampling_case(backend, "3D stat s=1", cfg3, mask3, nullptr, 18, 10, 1) != 0) return 1;
    if (verify_force_sampling_case(backend, "3D stat s=5", cfg3, mask3, nullptr, 25, 15, 5) != 0) return 1;

    cfg3.smagorinsky_cs = 0.14f;
    if (verify_force_sampling_case(backend, "3D LES+wall s=1", cfg3, mask3, &wall3, 18, 10, 1) != 0) return 1;
    if (verify_force_sampling_case(backend, "3D LES+wall s=5", cfg3, mask3, &wall3, 25, 15, 5) != 0) return 1;

    // Multi-threaded OpenMP-sized grids (>= 8192 cells) for stride=1 force sampling.
    {
        aero_rl::SolverConfig cfg_omp2;
        cfg_omp2.nx = 128;
        cfg_omp2.ny = 72;
        cfg_omp2.nu = 0.015f;
        cfg_omp2.u_inlet = 0.05f;
        const auto m2 = aero_rl::test::make_cylinder_mask(128, 72, 32.0, 36.5, 6.0);
        if (verify_force_sampling_case(backend, "2D OMP stat s=1", cfg_omp2, m2, nullptr, 15, 8, 1) != 0) return 1;

        aero_rl::SolverConfig cfg_omp3;
        cfg_omp3.nx = 36;
        cfg_omp3.ny = 20;
        cfg_omp3.nz = 20;
        cfg_omp3.nu = 0.02f;
        cfg_omp3.u_inlet = 0.05f;
        const auto m3 = aero_rl::test::make_sphere_mask(36, 20, 20, 10.0, 10.2, 9.5, 3.0);
        if (verify_force_sampling_case(backend, "3D OMP stat s=1", cfg_omp3, m3, nullptr, 12, 6, 1) != 0) return 1;
    }

    return 0;
}

} // namespace

int main() {
    for (const auto backend : aero_rl::available_backends()) {
        std::cout << "[Fused Equivalence] Backend: " << backend << '\n';
        if (verify_step_split_equivalence(backend) != 0) return 1;
        if (verify_force_sampling_alignment(backend) != 0) return 1;
    }
    std::cout << "[Fused Equivalence] All 2D/3D step-split and stride=1/5 force tests passed.\n";
    return 0;
}
