#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "core/solver_interface.hpp"
#include "test_utils.hpp"

namespace {

int verify_divergence_detection(std::string_view backend) {
    // Intentionally unstable regime (supersonic lattice velocity + near-zero viscosity)
    // to verify Release-safe divergence detection.
    aero_rl::SolverConfig cfg;
    cfg.nx = 32;
    cfg.ny = 24;
    cfg.nu = 1e-4f;
    cfg.u_inlet = 0.85f;
    cfg.collision = aero_rl::CollisionModel::BGK;
    cfg.boundary = aero_rl::BoundaryCondition::ChannelFreeSlip;

    auto solver = aero_rl::create_solver(backend, cfg);
    const auto mask = aero_rl::test::make_cylinder_mask(cfg.nx, cfg.ny, 12.0, 11.5, 4.0);
    solver->set_obstacle_mask(mask.data(), mask.size());
    solver->reset();

    solver->step(200);
    AERO_CHECK(solver->is_diverged());
    const std::size_t diverged_step = solver->step_count();
    AERO_CHECK(diverged_step < 200);

    // Subsequent step() must exit immediately without advancing or crashing.
    solver->step(10);
    AERO_CHECK(solver->step_count() == diverged_step);
    const auto force = solver->compute_forces();
    AERO_CHECK(force.fx == 0.0 && force.fy == 0.0);

    // reset() clears divergence flag and step counter.
    solver->reset();
    AERO_CHECK(!solver->is_diverged());
    AERO_CHECK(solver->step_count() == 0);
    return 0;
}

int verify_factory_and_validation() {
    aero_rl::SolverConfig valid_cfg;
    valid_cfg.nx = 16;
    valid_cfg.ny = 12;

    const auto backends = aero_rl::available_backends();
    const bool has_cuda = std::find(backends.begin(), backends.end(), "cuda") != backends.end();
    if (!has_cuda) {
        bool threw_cuda = false;
        try {
            (void)aero_rl::create_solver("cuda", valid_cfg);
        } catch (const std::runtime_error&) {
            threw_cuda = true;
        }
        AERO_CHECK(threw_cuda);
    }

    bool threw_unknown = false;
    try {
        (void)aero_rl::create_solver("tpu", valid_cfg);
    } catch (const std::invalid_argument&) {
        threw_unknown = true;
    }
    AERO_CHECK(threw_unknown);

    for (const auto backend : backends) {
        auto bad_cfg = valid_cfg;
        bad_cfg.nu = 0.0f;
        bool threw_bad_nu = false;
        try {
            (void)aero_rl::create_solver(backend, bad_cfg);
        } catch (const std::invalid_argument&) {
            threw_bad_nu = true;
        }
        AERO_CHECK(threw_bad_nu);

        auto solver = aero_rl::create_solver(backend, valid_cfg);
        std::vector<std::uint8_t> wrong_size(10, 0);
        bool threw_bad_mask = false;
        try {
            solver->set_obstacle_mask(wrong_size.data(), wrong_size.size());
        } catch (const std::invalid_argument&) {
            threw_bad_mask = true;
        }
        AERO_CHECK(threw_bad_mask);
    }
    return 0;
}

int verify_device_views(
    const aero_rl::ISolver& s1,
    const aero_rl::ISolver& s2,
    std::string_view backend) {
    const auto expected_dev =
        (backend == "cuda") ? aero_rl::DeviceType::CUDA : aero_rl::DeviceType::CPU;
    AERO_CHECK(s1.device() == expected_dev);
    AERO_CHECK(s1.device_id() >= 0);
    if (backend == "cpu") {
        AERO_CHECK(s1.device_id() == 0);
    }

    const auto v1 = s1.velocity_x();
    const auto d1 = s1.velocity_x_device();
    const auto d2 = s2.velocity_x_device();
    AERO_CHECK(d1.nx == s1.config().nx && d1.ny == s1.config().ny && d1.nz == 1);
    AERO_CHECK(d1.device == expected_dev && d2.device == expected_dev);
    AERO_CHECK(d1.data != nullptr && d2.data != nullptr && d1.data != d2.data);
    AERO_CHECK(s1.density_device().device == expected_dev);
    AERO_CHECK(s1.velocity_y_device().device == expected_dev);
    if (backend == "cpu") {
        AERO_CHECK(d1.data == v1.data);
    } else {
        AERO_CHECK(d1.data != v1.data);
    }
    s1.sync_for_external_stream(0);
    s1.sync_for_external_stream(1);
    s1.sync_for_external_stream(2);
    return 0;
}

int verify_instance_isolation_and_views(std::string_view backend) {
    aero_rl::SolverConfig cfg;
    cfg.nx = 32;
    cfg.ny = 20;
    cfg.nu = 0.03f;
    cfg.u_inlet = 0.05f;

    auto s1 = aero_rl::create_solver(backend, cfg);
    auto s2 = aero_rl::create_solver(backend, cfg);

    const auto mask = aero_rl::test::make_cylinder_mask(cfg.nx, cfg.ny, 10.0, 9.5, 3.0);
    s1->set_obstacle_mask(mask.data(), mask.size());
    s1->reset();

    s1->step(40);
    s2->step(40);

    const auto v1 = s1->velocity_x();
    const auto v2 = s2->velocity_x();
    AERO_CHECK(v1.nx == cfg.nx && v1.ny == cfg.ny && v1.nz == 1);
    // Both CPU and CUDA pinned staging expose host-accessible CPU FieldView buffers.
    AERO_CHECK(v1.device == aero_rl::DeviceType::CPU);
    AERO_CHECK(v1.data != nullptr && v2.data != nullptr && v1.data != v2.data);

    if (verify_device_views(*s1, *s2, backend) != 0) {
        return 1;
    }
    AERO_CHECK(s1->compute_forces().fx > 0.0);
    AERO_CHECK(s2->compute_forces().fx == 0.0);
    return 0;
}

} // namespace

int main() {
    if (verify_factory_and_validation() != 0) return 1;
    for (const auto backend : aero_rl::available_backends()) {
        if (verify_divergence_detection(backend) != 0) return 1;
        if (verify_instance_isolation_and_views(backend) != 0) return 1;
    }
    return 0;
}
