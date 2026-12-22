#include <cstddef>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

// STRICT ARCHITECTURE BOUNDARY: bindings depend ONLY on public solver interfaces.
#include "bindings/batched_bridge.hpp"
#include "bindings/curved_boundary_bridge.hpp"
#include "bindings/dlpack_bridge.hpp"
#include "bindings/wall_velocity_bridge.hpp"
#include "core/batched_solver_interface.hpp"
#include "core/solver_interface.hpp"

namespace py = pybind11;

namespace {

using aero_rl::BodyWrenchResult;
using aero_rl::BoundaryCondition;
using aero_rl::CollisionModel;
using aero_rl::DeviceType;
using aero_rl::FieldView;
using aero_rl::ForceResult;
using aero_rl::ForceStats;
using aero_rl::ISolver;
using aero_rl::OutletModel;
using aero_rl::Scalar;
using aero_rl::SolverConfig;
using aero_rl::SubgridModel;
using aero_rl::WrenchResult;

py::array_t<Scalar> make_readonly_view(const FieldView& view, py::handle owner) {
    if (view.device != DeviceType::CPU) {
        throw py::value_error("NumPy zero-copy view is only supported for CPU FieldView.");
    }
    if (view.data == nullptr) {
        throw std::runtime_error("FieldView data pointer is null.");
    }

    constexpr auto itemsize = static_cast<py::ssize_t>(sizeof(Scalar));
    const auto nx = static_cast<py::ssize_t>(view.nx);
    const auto ny = static_cast<py::ssize_t>(view.ny);
    const auto nz = static_cast<py::ssize_t>(view.nz);

    std::vector<py::ssize_t> shape;
    std::vector<py::ssize_t> strides;
    if (nz > 1) {
        shape = {nz, ny, nx};
        strides = {ny * nx * itemsize, nx * itemsize, itemsize};
    } else {
        shape = {ny, nx};
        strides = {nx * itemsize, itemsize};
    }

    // Bind NumPy's `base` to the Python ISolver wrapper (`owner`).
    // NumPy increments `owner`'s refcount for the lifetime of this view (and any derived slices),
    // keeping the C++ solver and its field buffers alive even after `del solver`.
    py::array_t<Scalar> arr(shape, strides, view.data, owner);
    // Mark view read-only via public NumPy API so Python callers cannot mutate solver buffers.
    arr.attr("setflags")(py::arg("write") = false);
    return arr;
}

void validate_and_set_mask(ISolver& solver, const py::array& mask) {
    if (!mask.dtype().equal(py::dtype::of<std::uint8_t>())) {
        throw py::type_error("Obstacle mask must have dtype uint8.");
    }
    const auto& cfg = solver.config();
    const auto expected_nx = static_cast<py::ssize_t>(cfg.nx);
    const auto expected_ny = static_cast<py::ssize_t>(cfg.ny);
    const auto expected_nz = static_cast<py::ssize_t>(cfg.nz);

    if (cfg.nz > 1) {
        if (mask.ndim() != 3) {
            throw py::value_error("Obstacle mask must be a 3D array with shape (nz, ny, nx).");
        }
        if (mask.shape(0) != expected_nz || mask.shape(1) != expected_ny ||
            mask.shape(2) != expected_nx) {
            std::ostringstream oss;
            oss << "Obstacle mask shape mismatch: expected (" << expected_nz << ", "
                << expected_ny << ", " << expected_nx << "), got (" << mask.shape(0) << ", "
                << mask.shape(1) << ", " << mask.shape(2) << ").";
            throw py::value_error(oss.str());
        }
    } else {
        if (mask.ndim() != 2) {
            throw py::value_error("Obstacle mask must be a 2D array with shape (ny, nx).");
        }
        if (mask.shape(0) != expected_ny || mask.shape(1) != expected_nx) {
            std::ostringstream oss;
            oss << "Obstacle mask shape mismatch: expected (" << expected_ny << ", "
                << expected_nx << "), got (" << mask.shape(0) << ", " << mask.shape(1) << ").";
            throw py::value_error(oss.str());
        }
    }
    if ((mask.flags() & py::array::c_style) == 0) {
        throw py::value_error("Obstacle mask must be C-contiguous (row-major).");
    }

    const auto* data = static_cast<const std::uint8_t*>(mask.data());
    solver.set_obstacle_mask(data, static_cast<std::size_t>(mask.size()));
}

void bind_enums(py::module_& m) {
    py::enum_<DeviceType>(m, "DeviceType")
        .value("CPU", DeviceType::CPU)
        .value("CUDA", DeviceType::CUDA);

    py::enum_<CollisionModel>(m, "CollisionModel")
        .value("BGK", CollisionModel::BGK)
        .value("TRT", CollisionModel::TRT)
        .value("RR", CollisionModel::RR)
        .value("HRR", CollisionModel::HRR);

    py::enum_<OutletModel>(m, "OutletModel")
        .value("ZouHePressure", OutletModel::ZouHePressure)
        .value("NSCBC", OutletModel::NSCBC)
        .value("Convective", OutletModel::Convective);

    py::enum_<SubgridModel>(m, "SubgridModel")
        .value("Smagorinsky", SubgridModel::Smagorinsky)
        .value("Vreman", SubgridModel::Vreman);

    py::enum_<BoundaryCondition>(m, "BoundaryCondition")
        .value("ChannelFreeSlip", BoundaryCondition::ChannelFreeSlip)
        .value("ChannelNoSlip", BoundaryCondition::ChannelNoSlip)
        .value("Periodic", BoundaryCondition::Periodic)
        .value("ClosedBox", BoundaryCondition::ClosedBox)
        .value("ChannelMovingGround", BoundaryCondition::ChannelMovingGround);
}

void bind_structs(py::module_& m) {
    const SolverConfig defaults{};
    py::class_<SolverConfig>(m, "SolverConfig")
        .def(
            py::init([](std::size_t nx, std::size_t ny, Scalar nu, Scalar u_inlet, Scalar rho0,
                        CollisionModel collision, Scalar trt_magic, BoundaryCondition boundary,
                        std::size_t nz, Scalar smagorinsky_cs,
                        std::size_t sponge_width, Scalar sponge_strength,
                        OutletModel outlet, Scalar outlet_sigma,
                        SubgridModel subgrid, Scalar hrr_sigma) {
                return SolverConfig{
                    nx, ny, nu, u_inlet, rho0, collision, trt_magic, boundary,
                    nz, smagorinsky_cs, sponge_width, sponge_strength,
                    outlet, outlet_sigma, subgrid, hrr_sigma};
            }),
            py::arg("nx") = defaults.nx,
            py::arg("ny") = defaults.ny,
            py::arg("nu") = defaults.nu,
            py::arg("u_inlet") = defaults.u_inlet,
            py::arg("rho0") = defaults.rho0,
            py::arg("collision") = defaults.collision,
            py::arg("trt_magic") = defaults.trt_magic,
            py::arg("boundary") = defaults.boundary,
            py::arg("nz") = defaults.nz,
            py::arg("smagorinsky_cs") = defaults.smagorinsky_cs,
            py::arg("sponge_width") = defaults.sponge_width,
            py::arg("sponge_strength") = defaults.sponge_strength,
            py::arg("outlet") = defaults.outlet,
            py::arg("outlet_sigma") = defaults.outlet_sigma,
            py::arg("subgrid") = defaults.subgrid,
            py::arg("hrr_sigma") = defaults.hrr_sigma)
        .def_readwrite("nx", &SolverConfig::nx)
        .def_readwrite("ny", &SolverConfig::ny)
        .def_readwrite("nz", &SolverConfig::nz)
        .def_readwrite("nu", &SolverConfig::nu)
        .def_readwrite("u_inlet", &SolverConfig::u_inlet)
        .def_readwrite("rho0", &SolverConfig::rho0)
        .def_readwrite("collision", &SolverConfig::collision)
        .def_readwrite("trt_magic", &SolverConfig::trt_magic)
        .def_readwrite("boundary", &SolverConfig::boundary)
        .def_readwrite("smagorinsky_cs", &SolverConfig::smagorinsky_cs)
        .def_readwrite("sponge_width", &SolverConfig::sponge_width)
        .def_readwrite("sponge_strength", &SolverConfig::sponge_strength)
        .def_readwrite("outlet", &SolverConfig::outlet)
        .def_readwrite("outlet_sigma", &SolverConfig::outlet_sigma)
        .def_readwrite("subgrid", &SolverConfig::subgrid)
        .def_readwrite("hrr_sigma", &SolverConfig::hrr_sigma)
        .def("__repr__", [](const SolverConfig& cfg) {
            std::ostringstream oss;
            oss << "SolverConfig(nx=" << cfg.nx << ", ny=" << cfg.ny << ", nz=" << cfg.nz
                << ", nu=" << cfg.nu << ", u_inlet=" << cfg.u_inlet << ", rho0=" << cfg.rho0
                << ", smagorinsky_cs=" << cfg.smagorinsky_cs
                << ", sponge_width=" << cfg.sponge_width
                << ", sponge_strength=" << cfg.sponge_strength
                << ", outlet_sigma=" << cfg.outlet_sigma
                << ", hrr_sigma=" << cfg.hrr_sigma << ")";
            return oss.str();
        });

    py::class_<ForceResult>(m, "ForceResult")
        .def(py::init<double, double, double>(),
             py::arg("fx") = 0.0, py::arg("fy") = 0.0, py::arg("fz") = 0.0)
        .def_readonly("fx", &ForceResult::fx)
        .def_readonly("fy", &ForceResult::fy)
        .def_readonly("fz", &ForceResult::fz)
        .def("__repr__", [](const ForceResult& f) {
            std::ostringstream oss;
            oss << "ForceResult(fx=" << f.fx << ", fy=" << f.fy << ", fz=" << f.fz << ")";
            return oss.str();
        });

    py::class_<WrenchResult>(m, "WrenchResult")
        .def(py::init<double, double, double, double, double, double>(),
             py::arg("fx") = 0.0, py::arg("fy") = 0.0, py::arg("fz") = 0.0,
             py::arg("mx") = 0.0, py::arg("my") = 0.0, py::arg("mz") = 0.0)
        .def_readonly("fx", &WrenchResult::fx)
        .def_readonly("fy", &WrenchResult::fy)
        .def_readonly("fz", &WrenchResult::fz)
        .def_readonly("mx", &WrenchResult::mx)
        .def_readonly("my", &WrenchResult::my)
        .def_readonly("mz", &WrenchResult::mz)
        .def("__repr__", [](const WrenchResult& w) {
            std::ostringstream oss;
            oss << "WrenchResult(fx=" << w.fx << ", fy=" << w.fy << ", fz=" << w.fz
                << ", mx=" << w.mx << ", my=" << w.my << ", mz=" << w.mz << ")";
            return oss.str();
        });

    py::class_<BodyWrenchResult>(m, "BodyWrenchResult")
        .def(
            py::init([](std::uint8_t body_id, const WrenchResult& wrench) {
                return BodyWrenchResult{body_id, wrench};
            }),
            py::arg("body_id") = std::uint8_t{0},
            py::arg("wrench") = WrenchResult{})
        .def_readonly("body_id", &BodyWrenchResult::body_id)
        .def_readonly("wrench", &BodyWrenchResult::wrench)
        .def("__repr__", [](const BodyWrenchResult& bw) {
            std::ostringstream oss;
            oss << "BodyWrenchResult(body_id=" << static_cast<int>(bw.body_id)
                << ", fx=" << bw.wrench.fx << ", fy=" << bw.wrench.fy << ", fz=" << bw.wrench.fz
                << ", mx=" << bw.wrench.mx << ", my=" << bw.wrench.my << ", mz=" << bw.wrench.mz
                << ")";
            return oss.str();
        });

    py::class_<ForceStats>(m, "ForceStats")
        .def(py::init<double, double, double, double, double, double, std::size_t, bool>(),
             py::arg("fx_mean") = 0.0, py::arg("fy_mean") = 0.0, py::arg("fz_mean") = 0.0,
             py::arg("fx_rms") = 0.0, py::arg("fy_rms") = 0.0, py::arg("fz_rms") = 0.0,
             py::arg("sample_count") = 0, py::arg("diverged") = false)
        .def_readonly("fx_mean", &ForceStats::fx_mean)
        .def_readonly("fy_mean", &ForceStats::fy_mean)
        .def_readonly("fz_mean", &ForceStats::fz_mean)
        .def_readonly("fx_rms", &ForceStats::fx_rms)
        .def_readonly("fy_rms", &ForceStats::fy_rms)
        .def_readonly("fz_rms", &ForceStats::fz_rms)
        .def_readonly("sample_count", &ForceStats::sample_count)
        .def_readonly("diverged", &ForceStats::diverged)
        .def("__repr__", [](const ForceStats& s) {
            std::ostringstream oss;
            oss << "ForceStats(fx_mean=" << s.fx_mean << ", fy_mean=" << s.fy_mean
                << ", fz_mean=" << s.fz_mean << ", fx_rms=" << s.fx_rms
                << ", fy_rms=" << s.fy_rms << ", fz_rms=" << s.fz_rms
                << ", sample_count=" << s.sample_count
                << ", diverged=" << (s.diverged ? "True" : "False") << ")";
            return oss.str();
        });
}

void bind_device_field_view(py::module_& m) {
    using aero_rl::bindings::DeviceFieldView;
    py::class_<DeviceFieldView>(m, "DeviceFieldView")
        .def_property_readonly("shape", &DeviceFieldView::shape)
        .def_property_readonly("device", &DeviceFieldView::device)
        .def_property_readonly("device_id", &DeviceFieldView::device_id)
        .def_property_readonly("data_ptr", &DeviceFieldView::data_ptr)
        .def("__dlpack_device__", &DeviceFieldView::dlpack_device)
        .def("__dlpack__", &DeviceFieldView::dlpack,
             py::kw_only(),
             py::arg("stream") = py::none(),
             py::arg("max_version") = py::none(),
             py::arg("dl_device") = py::none(),
             py::arg("copy") = py::none())
        .def("__repr__", [](const DeviceFieldView& v) {
            std::ostringstream oss;
            oss << "DeviceFieldView(device="
                << (v.device() == DeviceType::CUDA ? "CUDA" : "CPU")
                << ", device_id=" << v.device_id()
                << ", shape=" << py::str(v.shape()).cast<std::string>() << ")";
            return oss.str();
        });
}

void bind_solver_views(py::class_<ISolver>& cls) {
    using aero_rl::bindings::DeviceFieldView;
    cls.def("density", [](const py::object& self) {
           return make_readonly_view(self.cast<const ISolver&>().density(), self);
       })
        .def("velocity_x", [](const py::object& self) {
            return make_readonly_view(self.cast<const ISolver&>().velocity_x(), self);
        })
        .def("velocity_y", [](const py::object& self) {
            return make_readonly_view(self.cast<const ISolver&>().velocity_y(), self);
        })
        .def("velocity_z", [](const py::object& self) {
            const auto& s = self.cast<const ISolver&>();
            if (s.config().nz <= 1) {
                throw py::value_error(
                    "velocity_z() is only available for 3D solvers (config.nz >= 4).");
            }
            return make_readonly_view(s.velocity_z(), self);
        })
        .def("density_device", [](const py::object& self) {
            const auto& s = self.cast<const ISolver&>();
            return DeviceFieldView(s.density_device(), s.device_id(), self);
        })
        .def("velocity_x_device", [](const py::object& self) {
            const auto& s = self.cast<const ISolver&>();
            return DeviceFieldView(s.velocity_x_device(), s.device_id(), self);
        })
        .def("velocity_y_device", [](const py::object& self) {
            const auto& s = self.cast<const ISolver&>();
            return DeviceFieldView(s.velocity_y_device(), s.device_id(), self);
        })
        .def("velocity_z_device", [](const py::object& self) {
            const auto& s = self.cast<const ISolver&>();
            if (s.config().nz <= 1) {
                throw py::value_error(
                    "velocity_z_device() is only available for 3D solvers (config.nz >= 4).");
            }
            return DeviceFieldView(s.velocity_z_device(), s.device_id(), self);
        });
}

void bind_solver(py::module_& m) {
    py::class_<ISolver> cls(m, "ISolver");
    cls.def("reset", &ISolver::reset)
        .def("set_obstacle_mask", &validate_and_set_mask, py::arg("mask"))
        .def("set_wall_velocity_cells", &aero_rl::bindings::validate_and_set_wall_velocities,
             py::arg("indices"), py::arg("ux"), py::arg("uy"), py::arg("uz") = py::none())
        .def("clear_wall_velocities", &ISolver::clear_wall_velocities)
        .def("set_curved_boundary_links", &aero_rl::bindings::validate_and_set_curved_links,
             py::arg("fluid_cells"), py::arg("dirs"), py::arg("q_values"))
        .def("clear_curved_boundaries", &ISolver::clear_curved_boundaries)
        .def("save_snapshot", &ISolver::save_snapshot, py::call_guard<py::gil_scoped_release>())
        .def("restore_snapshot", &ISolver::restore_snapshot,
             py::call_guard<py::gil_scoped_release>())
        .def("has_snapshot", &ISolver::has_snapshot)
        // Release GIL during pure C++/OpenMP compute so vectorized Python threads scale cleanly.
        .def("step", &ISolver::step, py::arg("n_steps") = 1,
             py::call_guard<py::gil_scoped_release>())
        .def("compute_forces", &ISolver::compute_forces,
             py::call_guard<py::gil_scoped_release>())
        .def("compute_wrench", &ISolver::compute_wrench,
             py::arg("ref_x"), py::arg("ref_y"), py::arg("ref_z") = 0.0,
             py::call_guard<py::gil_scoped_release>())
        .def(
            "compute_body_wrenches",
            [](ISolver& s, double ref_x, double ref_y, double ref_z) {
                std::vector<BodyWrenchResult> wrenches;
                {
                    py::gil_scoped_release release;
                    wrenches = s.compute_body_wrenches(ref_x, ref_y, ref_z);
                }
                py::list out(wrenches.size());
                for (std::size_t i = 0; i < wrenches.size(); ++i) {
                    out[i] = wrenches[i];
                }
                return out;
            },
            py::arg("ref_x"), py::arg("ref_y"), py::arg("ref_z") = 0.0)
        .def("step_and_sample_forces", &ISolver::step_and_sample_forces,
             py::arg("total_steps"), py::arg("sample_window"), py::arg("sample_stride") = 1,
             py::call_guard<py::gil_scoped_release>())
        .def("total_mass", &ISolver::total_mass)
        .def("is_diverged", &ISolver::is_diverged)
        .def("step_count", &ISolver::step_count)
        .def("config", [](const ISolver& solver) { return solver.config(); })
        .def("device", &ISolver::device)
        .def("device_id", &ISolver::device_id);
    bind_solver_views(cls);
}

void bind_factory(py::module_& m) {
    m.def("available_backends", []() {
        const auto backends = aero_rl::available_backends();
        py::tuple result(backends.size());
        for (std::size_t i = 0; i < backends.size(); ++i) {
            result[i] = py::str(backends[i].data(), backends[i].size());
        }
        return result;
    });

    m.def(
        "create_solver",
        [](const std::string& backend, const SolverConfig& config) {
            try {
                return aero_rl::create_solver(backend, config);
            } catch (const std::invalid_argument& e) {
                throw py::value_error(e.what());
            } catch (const std::runtime_error& e) {
                // Map unavailable compiled backends (e.g., "cuda" when ENABLE_CUDA=OFF)
                // to Python ValueError per python-env.md guidelines.
                throw py::value_error(e.what());
            }
        },
        py::arg("backend") = "cpu",
        py::arg("config") = SolverConfig());
}

} // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() = "Thin pybind11 zero-copy bindings for aero_rl C++23 LBM core.";
    bind_enums(m);
    bind_structs(m);
    bind_device_field_view(m);
    bind_solver(m);
    aero_rl::bindings::bind_batched_solver(m);
    bind_factory(m);
    aero_rl::bindings::bind_batched_factory(m);
}
