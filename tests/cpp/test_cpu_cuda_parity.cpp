#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>

#include "core/solver_interface.hpp"
#include "test_utils.hpp"

namespace {

int compare_fields(
    const aero_rl::ISolver& cpu,
    const aero_rl::ISolver& cuda,
    float max_field_tol) {
    const auto c_rho = cpu.density();
    const auto g_rho = cuda.density();
    const auto c_ux = cpu.velocity_x();
    const auto g_ux = cuda.velocity_x();
    const auto c_uy = cpu.velocity_y();
    const auto g_uy = cuda.velocity_y();

    float err_rho = 0.0f;
    float err_ux = 0.0f;
    float err_uy = 0.0f;
    for (std::size_t i = 0; i < c_rho.size(); ++i) {
        err_rho = std::max(err_rho, std::abs(c_rho.data[i] - g_rho.data[i]));
        err_ux = std::max(err_ux, std::abs(c_ux.data[i] - g_ux.data[i]));
        err_uy = std::max(err_uy, std::abs(c_uy.data[i] - g_uy.data[i]));
    }

    const double m_cpu = cpu.total_mass();
    const double m_cuda = cuda.total_mass();
    const double rel_mass_err = std::abs(m_cpu - m_cuda) / std::max(std::abs(m_cpu), 1.0);

    std::cout << "  max_err(rho, ux, uy)=(" << err_rho << ", " << err_ux << ", " << err_uy
              << "), rel_mass_err=" << rel_mass_err << '\n';
    AERO_CHECK(err_rho < max_field_tol);
    AERO_CHECK(err_ux < max_field_tol);
    AERO_CHECK(err_uy < max_field_tol);
    AERO_CHECK(rel_mass_err < 1e-5);
    return 0;
}

int compare_case(
    const char* name,
    const aero_rl::SolverConfig& cfg,
    const std::vector<std::uint8_t>& mask,
    std::size_t steps) {
    auto cpu = aero_rl::create_solver("cpu", cfg);
    auto cuda = aero_rl::create_solver("cuda", cfg);
    cpu->set_obstacle_mask(mask.data(), mask.size());
    cuda->set_obstacle_mask(mask.data(), mask.size());
    cpu->reset();
    cuda->reset();

    cpu->step(steps);
    cuda->step(steps);
    AERO_CHECK(!cpu->is_diverged() && !cuda->is_diverged());

    std::cout << "[Parity] " << name << '\n';
    if (compare_fields(*cpu, *cuda, 1e-4f) != 0) {
        return 1;
    }
    const auto fc = cpu->compute_forces();
    const auto fg = cuda->compute_forces();
    const double dfx = std::abs(fc.fx - fg.fx);
    const double dfy = std::abs(fc.fy - fg.fy);
    const double scale = std::max(std::abs(fc.fx), 1e-3);
    std::cout << "  force CPU=(" << fc.fx << ", " << fc.fy
              << "), CUDA=(" << fg.fx << ", " << fg.fy << ")\n";
    AERO_CHECK(dfx < 1e-4 || dfx / scale < 1e-3);
    AERO_CHECK(dfy < 1e-4 || dfy / scale < 1e-3);
    return 0;
}

int verify_warm_start_morph_parity() {
    aero_rl::SolverConfig cfg;
    cfg.nx = 80;
    cfg.ny = 40;
    cfg.nu = 0.02f;
    cfg.u_inlet = 0.05f;

    auto cpu = aero_rl::create_solver("cpu", cfg);
    auto cuda = aero_rl::create_solver("cuda", cfg);
    const auto mask1 = aero_rl::test::make_cylinder_mask(cfg.nx, cfg.ny, 24.0, 19.5, 4.0);
    const auto mask2 = aero_rl::test::make_cylinder_mask(cfg.nx, cfg.ny, 25.0, 20.5, 4.5);

    cpu->set_obstacle_mask(mask1.data(), mask1.size());
    cuda->set_obstacle_mask(mask1.data(), mask1.size());
    cpu->reset();
    cuda->reset();
    cpu->step(120);
    cuda->step(120);

    // Swap obstacle mask WITHOUT reset() to verify warm-start morphing matches CPU.
    cpu->set_obstacle_mask(mask2.data(), mask2.size());
    cuda->set_obstacle_mask(mask2.data(), mask2.size());
    cpu->step(120);
    cuda->step(120);

    std::cout << "[Parity] Warm-start obstacle morph\n";
    if (compare_fields(*cpu, *cuda, 1e-4f) != 0) {
        return 1;
    }
    const auto fc = cpu->compute_forces();
    const auto fg = cuda->compute_forces();
    AERO_CHECK(std::abs(fc.fx - fg.fx) < 1e-4);
    AERO_CHECK(std::abs(fc.fy - fg.fy) < 1e-4);
    return 0;
}

int verify_cuda_device_views_stability() {
    aero_rl::SolverConfig cfg;
    cfg.nx = 32;
    cfg.ny = 16;
    auto cuda = aero_rl::create_solver("cuda", cfg);
    const auto rho_before = cuda->density_device();
    const auto ux_before = cuda->velocity_x_device();
    const auto uy_before = cuda->velocity_y_device();
    AERO_CHECK(rho_before.device == aero_rl::DeviceType::CUDA);
    AERO_CHECK(ux_before.device == aero_rl::DeviceType::CUDA);
    AERO_CHECK(uy_before.device == aero_rl::DeviceType::CUDA);
    AERO_CHECK(cuda->device_id() >= 0);

    cuda->step(20);
    cuda->sync_for_external_stream(1);
    cuda->sync_for_external_stream(2);
    cuda->sync_for_external_stream(0);

    // Pre-allocated VRAM addresses must stay fixed across step() for zero-copy DLPack export.
    AERO_CHECK(cuda->density_device().data == rho_before.data);
    AERO_CHECK(cuda->velocity_x_device().data == ux_before.data);
    AERO_CHECK(cuda->velocity_y_device().data == uy_before.data);
    return 0;
}

int verify_les_and_force_stats_parity() {
    // Slight offset breaks symmetry so fy_mean and fy_rms are non-trivial.
    const auto mask = aero_rl::test::make_cylinder_mask(96, 48, 24.0, 24.5, 5.0);
    struct LesCase {
        const char* label;
        aero_rl::BoundaryCondition bc;
        float nu;
    };
    const LesCase cases[2] = {
        {"ChannelFreeSlip", aero_rl::BoundaryCondition::ChannelFreeSlip, 0.015f},
        {"Periodic low-nu", aero_rl::BoundaryCondition::Periodic, 0.002f},
    };

    for (const auto& c : cases) {
        for (const auto model : {aero_rl::CollisionModel::TRT, aero_rl::CollisionModel::BGK}) {
            aero_rl::SolverConfig cfg;
            cfg.nx = 96;
            cfg.ny = 48;
            cfg.nu = c.nu;
            cfg.u_inlet = 0.06f;
            cfg.collision = model;
            cfg.boundary = c.bc;
            cfg.smagorinsky_cs = 0.15f;

            auto cpu = aero_rl::create_solver("cpu", cfg);
            auto cuda = aero_rl::create_solver("cuda", cfg);
            cpu->set_obstacle_mask(mask.data(), mask.size());
            cuda->set_obstacle_mask(mask.data(), mask.size());
            cpu->reset();
            cuda->reset();

            const auto sc = cpu->step_and_sample_forces(250, 100, 5);
            const auto sg = cuda->step_and_sample_forces(250, 100, 5);
            AERO_CHECK(!sc.diverged && !sg.diverged);
            AERO_CHECK(sc.sample_count == 20 && sg.sample_count == 20);

            std::cout << "[Parity] 2D LES " << c.label << " "
                      << (model == aero_rl::CollisionModel::TRT ? "TRT" : "BGK")
                      << " (Cs=0.15) + ForceStats\n";
            if (compare_fields(*cpu, *cuda, 2e-5f) != 0) {
                return 1;
            }
            std::cout << "  fx_mean CPU=" << sc.fx_mean << " CUDA=" << sg.fx_mean
                      << ", fy_rms CPU=" << sc.fy_rms << " CUDA=" << sg.fy_rms << '\n';
            AERO_CHECK(std::abs(sc.fx_mean - sg.fx_mean) < 1e-4);
            AERO_CHECK(std::abs(sc.fy_mean - sg.fy_mean) < 1e-4);
            AERO_CHECK(std::abs(sc.fx_rms - sg.fx_rms) < 1e-4);
            AERO_CHECK(std::abs(sc.fy_rms - sg.fy_rms) < 1e-4);
        }
    }
    return 0;
}

int verify_moving_wall_sponge_les_parity() {
    const auto mask = aero_rl::test::make_cylinder_mask(96, 48, 24.0, 23.5, 5.0);
    std::vector<std::size_t> w_idx;
    std::vector<aero_rl::Scalar> w_ux, w_uy;
    for (std::size_t y = 0; y < 48; ++y) {
        for (std::size_t x = 0; x < 96; ++x) {
            const std::size_t i = y * 96 + x;
            if (mask[i] != 0) {
                w_idx.push_back(i);
                w_ux.push_back(static_cast<aero_rl::Scalar>(-0.008 * (static_cast<double>(y) - 23.5)));
                w_uy.push_back(static_cast<aero_rl::Scalar>(+0.008 * (static_cast<double>(x) - 24.0)));
            }
        }
    }

    for (const auto model : {aero_rl::CollisionModel::TRT, aero_rl::CollisionModel::BGK}) {
        aero_rl::SolverConfig cfg;
        cfg.nx = 96;
        cfg.ny = 48;
        cfg.nu = 0.015f;
        cfg.u_inlet = 0.05f;
        cfg.collision = model;
        cfg.smagorinsky_cs = 0.14f;
        cfg.sponge_width = 16;
        cfg.sponge_strength = 0.6f;

        auto cpu = aero_rl::create_solver("cpu", cfg);
        auto cuda = aero_rl::create_solver("cuda", cfg);
        cpu->set_obstacle_mask(mask.data(), mask.size());
        cuda->set_obstacle_mask(mask.data(), mask.size());
        cpu->reset();
        cuda->reset();
        cpu->set_wall_velocity_cells(w_idx.data(), w_ux.data(), w_uy.data(), nullptr, w_idx.size());
        cuda->set_wall_velocity_cells(w_idx.data(), w_ux.data(), w_uy.data(), nullptr, w_idx.size());

        cpu->step(80);
        cuda->step(80);
        cpu->save_snapshot();
        cuda->save_snapshot();
        cpu->step(20);
        cuda->step(20);
        cpu->restore_snapshot();
        cuda->restore_snapshot();

        const auto sc = cpu->step_and_sample_forces(140, 50, 5);
        const auto sg = cuda->step_and_sample_forces(140, 50, 5);
        AERO_CHECK(!sc.diverged && !sg.diverged);
        std::cout << "[Parity] 2D Ladd+Sponge+LES+Snapshot "
                  << (model == aero_rl::CollisionModel::TRT ? "TRT" : "BGK") << '\n';
        if (compare_fields(*cpu, *cuda, 2e-5f) != 0) {
            return 1;
        }
        std::cout << "  fx_mean CPU=" << sc.fx_mean << " CUDA=" << sg.fx_mean
                  << ", fy_mean CPU=" << sc.fy_mean << " CUDA=" << sg.fy_mean << '\n';
        AERO_CHECK(std::abs(sc.fx_mean - sg.fx_mean) < 1e-4);
        AERO_CHECK(std::abs(sc.fy_mean - sg.fy_mean) < 1e-4);
        AERO_CHECK(std::abs(sc.fy_rms - sg.fy_rms) < 1e-4);
    }
    return 0;
}

} // namespace

int main() {
    aero_rl::SolverConfig cyl_trt;
    cyl_trt.nx = 120;
    cyl_trt.ny = 48;
    cyl_trt.nu = 0.0125f;
    cyl_trt.u_inlet = 0.05f;
    const auto cyl_mask = aero_rl::test::make_cylinder_mask(120, 48, 30.0, 23.5, 5.0);
    if (compare_case("Cylinder TRT ChannelFreeSlip", cyl_trt, cyl_mask, 400) != 0) return 1;

    auto cyl_bgk = cyl_trt;
    cyl_bgk.collision = aero_rl::CollisionModel::BGK;
    if (compare_case("Cylinder BGK ChannelFreeSlip", cyl_bgk, cyl_mask, 400) != 0) return 1;

    auto cyl_noslip = cyl_trt;
    cyl_noslip.boundary = aero_rl::BoundaryCondition::ChannelNoSlip;
    if (compare_case("Cylinder TRT ChannelNoSlip", cyl_noslip, cyl_mask, 250) != 0) return 1;

    aero_rl::SolverConfig closed_cfg;
    closed_cfg.nx = 48;
    closed_cfg.ny = 32;
    closed_cfg.nu = 0.04f;
    closed_cfg.u_inlet = 0.05f;
    closed_cfg.boundary = aero_rl::BoundaryCondition::ClosedBox;
    const auto small_mask = aero_rl::test::make_cylinder_mask(48, 32, 20.0, 15.5, 4.5);
    if (compare_case("ClosedBox TRT", closed_cfg, small_mask, 300) != 0) return 1;

    closed_cfg.boundary = aero_rl::BoundaryCondition::Periodic;
    if (compare_case("Periodic TRT", closed_cfg, small_mask, 300) != 0) return 1;

    if (verify_warm_start_morph_parity() != 0) return 1;
    if (verify_cuda_device_views_stability() != 0) return 1;
    if (verify_les_and_force_stats_parity() != 0) return 1;
    if (verify_moving_wall_sponge_les_parity() != 0) return 1;
    return 0;
}
