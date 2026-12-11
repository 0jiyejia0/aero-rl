#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <vector>

#include "core/solver_interface.hpp"
#include "test_utils.hpp"

namespace {

int compare_fields_3d(
    const aero_rl::ISolver& cpu,
    const aero_rl::ISolver& cuda,
    float max_field_tol) {
    const auto c_rho = cpu.density();
    const auto g_rho = cuda.density();
    const auto c_ux = cpu.velocity_x();
    const auto g_ux = cuda.velocity_x();
    const auto c_uy = cpu.velocity_y();
    const auto g_uy = cuda.velocity_y();
    const auto c_uz = cpu.velocity_z();
    const auto g_uz = cuda.velocity_z();

    float err_rho = 0.0f;
    float err_ux = 0.0f;
    float err_uy = 0.0f;
    float err_uz = 0.0f;
    for (std::size_t i = 0; i < c_rho.size(); ++i) {
        err_rho = std::max(err_rho, std::abs(c_rho.data[i] - g_rho.data[i]));
        err_ux = std::max(err_ux, std::abs(c_ux.data[i] - g_ux.data[i]));
        err_uy = std::max(err_uy, std::abs(c_uy.data[i] - g_uy.data[i]));
        err_uz = std::max(err_uz, std::abs(c_uz.data[i] - g_uz.data[i]));
    }

    const double m_cpu = cpu.total_mass();
    const double m_cuda = cuda.total_mass();
    const double rel_mass_err = std::abs(m_cpu - m_cuda) / std::max(std::abs(m_cpu), 1.0);

    std::cout << "  max_err(rho, ux, uy, uz)=(" << err_rho << ", " << err_ux << ", "
              << err_uy << ", " << err_uz << "), rel_mass_err=" << rel_mass_err << '\n';
    AERO_CHECK(err_rho < max_field_tol);
    AERO_CHECK(err_ux < max_field_tol);
    AERO_CHECK(err_uy < max_field_tol);
    AERO_CHECK(err_uz < max_field_tol);
    AERO_CHECK(rel_mass_err < 1e-5);
    return 0;
}

int compare_case_3d(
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

    std::cout << "[3D Parity] " << name << '\n';
    if (compare_fields_3d(*cpu, *cuda, 1e-4f) != 0) {
        return 1;
    }
    const auto fc = cpu->compute_forces();
    const auto fg = cuda->compute_forces();
    const double dfx = std::abs(fc.fx - fg.fx);
    const double dfy = std::abs(fc.fy - fg.fy);
    const double dfz = std::abs(fc.fz - fg.fz);
    const double scale = std::max(std::abs(fc.fx), 1e-3);
    std::cout << "  force CPU=(" << fc.fx << ", " << fc.fy << ", " << fc.fz
              << "), CUDA=(" << fg.fx << ", " << fg.fy << ", " << fg.fz << ")\n";
    AERO_CHECK(dfx < 1e-4 || dfx / scale < 1e-3);
    AERO_CHECK(dfy < 1e-4 || dfy / scale < 1e-3);
    AERO_CHECK(dfz < 1e-4 || dfz / scale < 1e-3);
    return 0;
}

int verify_warm_start_morph_parity_3d() {
    aero_rl::SolverConfig cfg;
    cfg.nx = 36;
    cfg.ny = 20;
    cfg.nz = 20;
    cfg.nu = 0.02f;
    cfg.u_inlet = 0.05f;

    auto cpu = aero_rl::create_solver("cpu", cfg);
    auto cuda = aero_rl::create_solver("cuda", cfg);
    const auto mask1 = aero_rl::test::make_sphere_mask(36, 20, 20, 12.0, 9.5, 9.5, 3.0);
    const auto mask2 = aero_rl::test::make_sphere_mask(36, 20, 20, 13.0, 10.5, 9.0, 3.5);

    cpu->set_obstacle_mask(mask1.data(), mask1.size());
    cuda->set_obstacle_mask(mask1.data(), mask1.size());
    cpu->reset();
    cuda->reset();
    cpu->step(60);
    cuda->step(60);

    cpu->set_obstacle_mask(mask2.data(), mask2.size());
    cuda->set_obstacle_mask(mask2.data(), mask2.size());
    cpu->step(60);
    cuda->step(60);

    std::cout << "[3D Parity] Warm-start obstacle morph\n";
    if (compare_fields_3d(*cpu, *cuda, 1e-4f) != 0) {
        return 1;
    }
    const auto fc = cpu->compute_forces();
    const auto fg = cuda->compute_forces();
    AERO_CHECK(std::abs(fc.fx - fg.fx) < 1e-4);
    AERO_CHECK(std::abs(fc.fy - fg.fy) < 1e-4);
    AERO_CHECK(std::abs(fc.fz - fg.fz) < 1e-4);
    return 0;
}

int verify_cuda_3d_device_views_stability() {
    aero_rl::SolverConfig cfg;
    cfg.nx = 24;
    cfg.ny = 16;
    cfg.nz = 16;
    auto cuda = aero_rl::create_solver("cuda", cfg);
    const auto rho_before = cuda->density_device();
    const auto ux_before = cuda->velocity_x_device();
    const auto uy_before = cuda->velocity_y_device();
    const auto uz_before = cuda->velocity_z_device();
    AERO_CHECK(rho_before.device == aero_rl::DeviceType::CUDA && rho_before.nz == 16);
    AERO_CHECK(ux_before.device == aero_rl::DeviceType::CUDA && ux_before.nz == 16);
    AERO_CHECK(uy_before.device == aero_rl::DeviceType::CUDA && uy_before.nz == 16);
    AERO_CHECK(uz_before.device == aero_rl::DeviceType::CUDA && uz_before.nz == 16);
    AERO_CHECK(cuda->device_id() >= 0);

    cuda->step(20);
    cuda->sync_for_external_stream(1);
    cuda->sync_for_external_stream(2);
    cuda->sync_for_external_stream(0);

    AERO_CHECK(cuda->density_device().data == rho_before.data);
    AERO_CHECK(cuda->velocity_x_device().data == ux_before.data);
    AERO_CHECK(cuda->velocity_y_device().data == uy_before.data);
    AERO_CHECK(cuda->velocity_z_device().data == uz_before.data);
    return 0;
}

int verify_les_and_force_stats_parity_3d() {
    const auto mask = aero_rl::test::make_sphere_mask(40, 24, 24, 12.0, 12.5, 11.0, 4.0);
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
            cfg.nx = 40;
            cfg.ny = 24;
            cfg.nz = 24;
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

            const auto sc = cpu->step_and_sample_forces(140, 40, 4);
            const auto sg = cuda->step_and_sample_forces(140, 40, 4);
            AERO_CHECK(!sc.diverged && !sg.diverged);
            AERO_CHECK(sc.sample_count == 10 && sg.sample_count == 10);

            std::cout << "[3D Parity] 3D LES " << c.label << " "
                      << (model == aero_rl::CollisionModel::TRT ? "TRT" : "BGK")
                      << " (Cs=0.15) + ForceStats\n";
            if (compare_fields_3d(*cpu, *cuda, 2e-5f) != 0) {
                return 1;
            }
            std::cout << "  fx_mean CPU=" << sc.fx_mean << " CUDA=" << sg.fx_mean
                      << ", fz_rms CPU=" << sc.fz_rms << " CUDA=" << sg.fz_rms << '\n';
            AERO_CHECK(std::abs(sc.fx_mean - sg.fx_mean) < 1e-4);
            AERO_CHECK(std::abs(sc.fy_mean - sg.fy_mean) < 1e-4);
            AERO_CHECK(std::abs(sc.fz_mean - sg.fz_mean) < 1e-4);
            AERO_CHECK(std::abs(sc.fx_rms - sg.fx_rms) < 1e-4);
            AERO_CHECK(std::abs(sc.fy_rms - sg.fy_rms) < 1e-4);
            AERO_CHECK(std::abs(sc.fz_rms - sg.fz_rms) < 1e-4);
        }
    }
    return 0;
}

int verify_moving_wall_sponge_les_parity_3d() {
    const auto mask = aero_rl::test::make_sphere_mask(44, 24, 24, 12.0, 11.5, 11.5, 4.0);
    std::vector<std::size_t> w_idx;
    std::vector<aero_rl::Scalar> w_ux, w_uy, w_uz;
    for (std::size_t z = 0; z < 24; ++z) {
        for (std::size_t y = 0; y < 24; ++y) {
            for (std::size_t x = 0; x < 44; ++x) {
                const std::size_t i = (z * 24 + y) * 44 + x;
                if (mask[i] != 0 && std::abs(static_cast<double>(y) - 11.5) > 2.8) {
                    w_idx.push_back(i);
                    w_ux.push_back(0.0f);
                    w_uy.push_back(0.04f);
                    w_uz.push_back(0.01f);
                }
            }
        }
    }

    for (const auto model : {aero_rl::CollisionModel::TRT, aero_rl::CollisionModel::BGK}) {
        aero_rl::SolverConfig cfg;
        cfg.nx = 44;
        cfg.ny = 24;
        cfg.nz = 24;
        cfg.nu = 0.015f;
        cfg.u_inlet = 0.05f;
        cfg.collision = model;
        cfg.smagorinsky_cs = 0.14f;
        cfg.sponge_width = 10;
        cfg.sponge_strength = 0.6f;

        auto cpu = aero_rl::create_solver("cpu", cfg);
        auto cuda = aero_rl::create_solver("cuda", cfg);
        cpu->set_obstacle_mask(mask.data(), mask.size());
        cuda->set_obstacle_mask(mask.data(), mask.size());
        cpu->reset();
        cuda->reset();
        cpu->set_wall_velocity_cells(
            w_idx.data(), w_ux.data(), w_uy.data(), w_uz.data(), w_idx.size());
        cuda->set_wall_velocity_cells(
            w_idx.data(), w_ux.data(), w_uy.data(), w_uz.data(), w_idx.size());

        cpu->step(50);
        cuda->step(50);
        cpu->save_snapshot();
        cuda->save_snapshot();
        cpu->step(15);
        cuda->step(15);
        cpu->restore_snapshot();
        cuda->restore_snapshot();

        const auto sc = cpu->step_and_sample_forces(80, 30, 5);
        const auto sg = cuda->step_and_sample_forces(80, 30, 5);
        AERO_CHECK(!sc.diverged && !sg.diverged);
        std::cout << "[3D Parity] 3D Ladd+Sponge+LES+Snapshot "
                  << (model == aero_rl::CollisionModel::TRT ? "TRT" : "BGK") << '\n';
        if (compare_fields_3d(*cpu, *cuda, 2e-5f) != 0) {
            return 1;
        }
        std::cout << "  fx_mean CPU=" << sc.fx_mean << " CUDA=" << sg.fx_mean
                  << ", fy_mean CPU=" << sc.fy_mean << " CUDA=" << sg.fy_mean
                  << ", fz_mean CPU=" << sc.fz_mean << " CUDA=" << sg.fz_mean << '\n';
        AERO_CHECK(std::abs(sc.fx_mean - sg.fx_mean) < 1e-4);
        AERO_CHECK(std::abs(sc.fy_mean - sg.fy_mean) < 1e-4);
        AERO_CHECK(std::abs(sc.fz_mean - sg.fz_mean) < 1e-4);
    }
    return 0;
}

} // namespace

int main() {
    aero_rl::SolverConfig sph_trt;
    sph_trt.nx = 48;
    sph_trt.ny = 24;
    sph_trt.nz = 24;
    sph_trt.nu = 0.015f;
    sph_trt.u_inlet = 0.05f;
    const auto sph_mask = aero_rl::test::make_sphere_mask(48, 24, 24, 14.0, 11.5, 11.5, 4.0);
    if (compare_case_3d("Sphere TRT ChannelFreeSlip", sph_trt, sph_mask, 150) != 0) return 1;

    auto sph_bgk = sph_trt;
    sph_bgk.collision = aero_rl::CollisionModel::BGK;
    if (compare_case_3d("Sphere BGK ChannelFreeSlip", sph_bgk, sph_mask, 150) != 0) return 1;

    auto sph_noslip = sph_trt;
    sph_noslip.boundary = aero_rl::BoundaryCondition::ChannelNoSlip;
    if (compare_case_3d("Sphere TRT ChannelNoSlip", sph_noslip, sph_mask, 120) != 0) return 1;

    aero_rl::SolverConfig box_cfg;
    box_cfg.nx = 24;
    box_cfg.ny = 16;
    box_cfg.nz = 16;
    box_cfg.nu = 0.04f;
    box_cfg.u_inlet = 0.05f;
    box_cfg.boundary = aero_rl::BoundaryCondition::ClosedBox;
    const auto small_mask = aero_rl::test::make_sphere_mask(24, 16, 16, 10.0, 7.5, 7.5, 3.0);
    if (compare_case_3d("ClosedBox TRT", box_cfg, small_mask, 120) != 0) return 1;

    box_cfg.boundary = aero_rl::BoundaryCondition::Periodic;
    if (compare_case_3d("Periodic TRT", box_cfg, small_mask, 120) != 0) return 1;

    if (verify_warm_start_morph_parity_3d() != 0) return 1;
    if (verify_cuda_3d_device_views_stability() != 0) return 1;
    if (verify_les_and_force_stats_parity_3d() != 0) return 1;
    if (verify_moving_wall_sponge_les_parity_3d() != 0) return 1;
    return 0;
}
