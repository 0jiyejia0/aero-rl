#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

// STRICT ARCHITECTURE BOUNDARY: depend only on public solver interfaces (zero CUDA/backend headers).
#include "bindings/curved_boundary_bridge.hpp"
#include "bindings/dlpack_bridge.hpp"
#include "bindings/wall_velocity_bridge.hpp"
#include "core/batched_solver_interface.hpp"
#include "core/solver_interface.hpp"

namespace aero_rl::bindings {

namespace py = pybind11;

inline py::array_t<Scalar> make_readonly_batched_view(
    const BatchedFieldView& view, py::handle owner) {
    if (view.device != DeviceType::CPU) {
        throw py::value_error("NumPy zero-copy view is only supported for CPU BatchedFieldView.");
    }
    if (view.data == nullptr) {
        throw std::runtime_error("BatchedFieldView data pointer is null.");
    }

    constexpr auto itemsize = static_cast<py::ssize_t>(sizeof(Scalar));
    const auto b = static_cast<py::ssize_t>(view.batch_size);
    const auto nx = static_cast<py::ssize_t>(view.nx);
    const auto ny = static_cast<py::ssize_t>(view.ny);
    const auto nz = static_cast<py::ssize_t>(view.nz);

    std::vector<py::ssize_t> shape;
    std::vector<py::ssize_t> strides;
    if (nz > 1) {
        shape = {b, nz, ny, nx};
        strides = {nz * ny * nx * itemsize, ny * nx * itemsize, nx * itemsize, itemsize};
    } else {
        shape = {b, ny, nx};
        strides = {ny * nx * itemsize, nx * itemsize, itemsize};
    }

    // Bind NumPy's `base` to the Python IBatchedSolver so buffers outlive `del solver`.
    py::array_t<Scalar> arr(shape, strides, view.data, owner);
    arr.attr("setflags")(py::arg("write") = false);
    return arr;
}

inline std::vector<std::uint8_t> extract_env_mask(
    const py::object& mask_obj, std::size_t expected_batch) {
    py::array arr = py::array::ensure(mask_obj);
    if (!arr) {
        throw py::type_error("env_mask must be a 1D boolean or integer array/sequence.");
    }
    const char kind = arr.dtype().kind();
    if (kind != 'b' && kind != 'u' && kind != 'i') {
        throw py::type_error("env_mask must have boolean or integer dtype.");
    }
    if (arr.ndim() != 1 || static_cast<std::size_t>(arr.shape(0)) != expected_batch) {
        std::ostringstream oss;
        oss << "env_mask shape mismatch: expected (" << expected_batch << ",), got ndim="
            << arr.ndim();
        if (arr.ndim() == 1) {
            oss << " length=" << arr.shape(0);
        }
        oss << ".";
        throw py::value_error(oss.str());
    }

    std::vector<std::uint8_t> out(expected_batch, std::uint8_t{0});
    if (kind == 'b') {
        auto bools = py::array_t<bool, py::array::c_style | py::array::forcecast>::ensure(arr);
        const bool* ptr = bools.data();
        for (std::size_t b = 0; b < expected_batch; ++b) {
            out[b] = ptr[b] ? std::uint8_t{1} : std::uint8_t{0};
        }
    } else {
        auto ints =
            py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>::ensure(arr);
        const std::int64_t* ptr = ints.data();
        for (std::size_t b = 0; b < expected_batch; ++b) {
            out[b] = (ptr[b] != 0) ? std::uint8_t{1} : std::uint8_t{0};
        }
    }
    return out;
}

inline void validate_single_2d_mask_array(
    const py::array& mask, const SolverConfig& cfg, const char* context) {
    if (!mask.dtype().equal(py::dtype::of<std::uint8_t>())) {
        throw py::type_error(std::string(context) + " must have dtype uint8.");
    }
    const auto expected_ny = static_cast<py::ssize_t>(cfg.ny);
    const auto expected_nx = static_cast<py::ssize_t>(cfg.nx);
    if (mask.ndim() != 2 || mask.shape(0) != expected_ny || mask.shape(1) != expected_nx) {
        std::ostringstream oss;
        oss << context << " shape mismatch: expected (" << expected_ny << ", " << expected_nx
            << "), got ndim=" << mask.ndim() << ".";
        throw py::value_error(oss.str());
    }
    if ((mask.flags() & py::array::c_style) == 0) {
        throw py::value_error(std::string(context) + " must be C-contiguous (row-major).");
    }
}

inline void validate_and_set_mask_all(IBatchedSolver& solver, const py::array& mask) {
    validate_single_2d_mask_array(mask, solver.config(), "Obstacle mask");
    const auto* data = static_cast<const std::uint8_t*>(mask.data());
    solver.set_obstacle_mask_all(data, static_cast<std::size_t>(mask.size()));
}

inline void validate_and_set_masks(IBatchedSolver& solver, const py::array& masks) {
    if (!masks.dtype().equal(py::dtype::of<std::uint8_t>())) {
        throw py::type_error("Batched obstacle masks must have dtype uint8.");
    }
    const auto& cfg = solver.config();
    const auto expected_b = static_cast<py::ssize_t>(solver.batch_size());
    const auto expected_ny = static_cast<py::ssize_t>(cfg.ny);
    const auto expected_nx = static_cast<py::ssize_t>(cfg.nx);
    if (masks.ndim() != 3 || masks.shape(0) != expected_b ||
        masks.shape(1) != expected_ny || masks.shape(2) != expected_nx) {
        std::ostringstream oss;
        oss << "Batched obstacle masks shape mismatch: expected (" << expected_b << ", "
            << expected_ny << ", " << expected_nx << "), got ndim=" << masks.ndim() << ".";
        throw py::value_error(oss.str());
    }
    if ((masks.flags() & py::array::c_style) == 0) {
        throw py::value_error("Batched obstacle masks must be C-contiguous (row-major).");
    }
    const auto* data = static_cast<const std::uint8_t*>(masks.data());
    solver.set_obstacle_masks(data, static_cast<std::size_t>(masks.size()));
}

inline void validate_and_set_mask_env(
    IBatchedSolver& solver, std::size_t env_id, const py::array& mask) {
    validate_single_2d_mask_array(mask, solver.config(), "Obstacle mask");
    const auto* data = static_cast<const std::uint8_t*>(mask.data());
    solver.set_obstacle_mask_env(env_id, data, static_cast<std::size_t>(mask.size()));
}

inline py::array_t<Scalar, py::array::c_style | py::array::forcecast> extract_velocity_2d(
    const py::array& arr,
    std::size_t expected_batch,
    std::size_t expected_count,
    const char* name) {
    if (arr.dtype().kind() != 'f') {
        throw py::type_error(std::string(name) + " must be a floating-point array.");
    }
    if (arr.ndim() != 2 ||
        static_cast<std::size_t>(arr.shape(0)) != expected_batch ||
        static_cast<std::size_t>(arr.shape(1)) != expected_count) {
        std::ostringstream oss;
        oss << name << " must have shape (" << expected_batch << ", " << expected_count << ").";
        throw py::value_error(oss.str());
    }
    return py::array_t<Scalar, py::array::c_style | py::array::forcecast>::ensure(arr);
}

inline void validate_and_set_wall_velocities_batched(
    IBatchedSolver& solver,
    const py::array& shared_indices,
    const py::array& ux,
    const py::array& uy,
    const py::object& uz_obj) {
    const auto& cfg = solver.config();
    const auto flat_idx = extract_flat_indices(shared_indices, cfg);
    const std::size_t count = flat_idx.size();
    const std::size_t batch = solver.batch_size();

    const auto ux_arr = extract_velocity_2d(ux, batch, count, "ux");
    const auto uy_arr = extract_velocity_2d(uy, batch, count, "uy");

    if (uz_obj.is_none()) {
        solver.set_wall_velocity_cells_batched(
            flat_idx.data(), ux_arr.data(), uy_arr.data(), nullptr, count);
        return;
    }
    if (!py::isinstance<py::array>(uz_obj)) {
        throw py::type_error("uz must be a floating-point NumPy array or None.");
    }
    const auto uz_arr = extract_velocity_2d(uz_obj.cast<py::array>(), batch, count, "uz");
    solver.set_wall_velocity_cells_batched(
        flat_idx.data(), ux_arr.data(), uy_arr.data(), uz_arr.data(), count);
}

inline void validate_and_set_curved_links_all(
    IBatchedSolver& solver,
    const py::array& fluid_cells,
    const py::array& dirs,
    const py::array& q_values) {
    const auto extracted = extract_curved_links(solver.config(), fluid_cells, dirs, q_values);
    const std::size_t count = extracted.flat_indices.size();
    const std::size_t* idx_ptr = count > 0 ? extracted.flat_indices.data() : nullptr;
    const std::uint8_t* dir_ptr = count > 0 ? extracted.dirs.data() : nullptr;
    const Scalar* q_ptr = count > 0 ? extracted.q_values.data() : nullptr;
    {
        py::gil_scoped_release release;
        solver.set_curved_boundary_links_all(idx_ptr, dir_ptr, q_ptr, count);
    }
}

inline py::array_t<Scalar, py::array::c_style | py::array::forcecast> extract_slot_param_1d(
    const py::object& obj, std::size_t expected_batch, const char* name) {
    py::array arr = py::array::ensure(obj);
    if (!arr) {
        throw py::type_error(std::string(name) + " must be a 1D numeric array/sequence or None.");
    }
    const char kind = arr.dtype().kind();
    if (kind != 'f' && kind != 'i' && kind != 'u') {
        throw py::type_error(std::string(name) + " must have floating-point or integer dtype.");
    }
    if (arr.ndim() != 1 || static_cast<std::size_t>(arr.shape(0)) != expected_batch) {
        std::ostringstream oss;
        oss << name << " shape mismatch: expected (" << expected_batch << ",), got ndim="
            << arr.ndim() << ".";
        throw py::value_error(oss.str());
    }
    return py::array_t<Scalar, py::array::c_style | py::array::forcecast>::ensure(arr);
}

inline void validate_and_set_slot_flow_params(
    IBatchedSolver& solver, const py::object& nu_obj, const py::object& u_inlet_obj) {
    const std::size_t batch = solver.batch_size();
    py::array_t<Scalar, py::array::c_style | py::array::forcecast> nu_arr;
    py::array_t<Scalar, py::array::c_style | py::array::forcecast> u_arr;
    const Scalar* nu_ptr = nullptr;
    const Scalar* u_ptr = nullptr;
    if (!nu_obj.is_none()) {
        nu_arr = extract_slot_param_1d(nu_obj, batch, "nu");
        nu_ptr = nu_arr.data();
    }
    if (!u_inlet_obj.is_none()) {
        u_arr = extract_slot_param_1d(u_inlet_obj, batch, "u_inlet");
        u_ptr = u_arr.data();
    }
    try {
        py::gil_scoped_release release;
        solver.set_slot_flow_params(nu_ptr, u_ptr, batch);
    } catch (const std::invalid_argument& e) {
        throw py::value_error(e.what());
    }
}

inline void bind_batched_solver(py::module_& m) {
    py::class_<IBatchedSolver> cls(m, "IBatchedSolver");
    cls.def("reset_all", &IBatchedSolver::reset_all, py::call_guard<py::gil_scoped_release>())
        .def(
            "reset_masked",
            [](IBatchedSolver& s, const py::object& env_mask) {
                const auto mask = extract_env_mask(env_mask, s.batch_size());
                py::gil_scoped_release release;
                s.reset_masked(mask.data(), mask.size());
            },
            py::arg("env_mask"))
        .def("set_obstacle_mask_all", &validate_and_set_mask_all, py::arg("mask"))
        .def("set_obstacle_masks", &validate_and_set_masks, py::arg("masks"))
        .def("set_obstacle_mask_env", &validate_and_set_mask_env,
             py::arg("env_id"), py::arg("mask"))
        .def("set_wall_velocity_cells_batched", &validate_and_set_wall_velocities_batched,
             py::arg("shared_indices"), py::arg("ux"), py::arg("uy"),
             py::arg("uz") = py::none())
        .def("clear_wall_velocities", &IBatchedSolver::clear_wall_velocities)
        .def(
            "clear_wall_velocities_masked",
            [](IBatchedSolver& s, const py::object& env_mask) {
                const auto mask = extract_env_mask(env_mask, s.batch_size());
                py::gil_scoped_release release;
                s.clear_wall_velocities_masked(mask.data(), mask.size());
            },
            py::arg("env_mask"))
        .def("set_curved_boundary_links_all", &validate_and_set_curved_links_all,
             py::arg("fluid_cells"), py::arg("dirs"), py::arg("q_values"))
        .def("clear_curved_boundaries", &IBatchedSolver::clear_curved_boundaries)
        .def("set_slot_flow_params", &validate_and_set_slot_flow_params,
             py::arg("nu") = py::none(), py::arg("u_inlet") = py::none())
        .def("slot_nu", [](const IBatchedSolver& s) {
            const auto vals = s.slot_nu();
            py::array_t<Scalar> out(static_cast<py::ssize_t>(vals.size()));
            std::copy(vals.begin(), vals.end(), out.mutable_data());
            return out;
        })
        .def("slot_u_inlet", [](const IBatchedSolver& s) {
            const auto vals = s.slot_u_inlet();
            py::array_t<Scalar> out(static_cast<py::ssize_t>(vals.size()));
            std::copy(vals.begin(), vals.end(), out.mutable_data());
            return out;
        })
        .def("save_snapshot_from_env", &IBatchedSolver::save_snapshot_from_env,
             py::arg("src_env") = 0, py::call_guard<py::gil_scoped_release>())
        .def(
            "restore_snapshot_masked",
            [](IBatchedSolver& s, const py::object& env_mask) {
                const auto mask = extract_env_mask(env_mask, s.batch_size());
                py::gil_scoped_release release;
                s.restore_snapshot_masked(mask.data(), mask.size());
            },
            py::arg("env_mask"))
        .def("has_snapshot", &IBatchedSolver::has_snapshot)
        .def("save_snapshot_slot", &IBatchedSolver::save_snapshot_slot,
             py::arg("snapshot_id"), py::arg("src_env") = 0,
             py::call_guard<py::gil_scoped_release>())
        .def(
            "restore_snapshot_slot_masked",
            [](IBatchedSolver& s, std::size_t snapshot_id, const py::object& env_mask) {
                const auto mask = extract_env_mask(env_mask, s.batch_size());
                py::gil_scoped_release release;
                s.restore_snapshot_slot_masked(snapshot_id, mask.data(), mask.size());
            },
            py::arg("snapshot_id"), py::arg("env_mask"))
        .def("has_snapshot_slot", &IBatchedSolver::has_snapshot_slot, py::arg("snapshot_id"))
        .def("step", &IBatchedSolver::step, py::arg("n_steps") = 1,
             py::call_guard<py::gil_scoped_release>())
        .def(
            "step_masked",
            [](IBatchedSolver& s, const py::object& active_mask, std::size_t n_steps) {
                const auto mask = extract_env_mask(active_mask, s.batch_size());
                py::gil_scoped_release release;
                s.step_masked(mask.data(), mask.size(), n_steps);
            },
            py::arg("active_mask"), py::arg("n_steps") = 1)
        .def(
            "compute_forces",
            [](IBatchedSolver& s) {
                std::vector<ForceResult> forces;
                {
                    py::gil_scoped_release release;
                    forces = s.compute_forces();
                }
                py::list out(forces.size());
                for (std::size_t b = 0; b < forces.size(); ++b) {
                    out[b] = forces[b];
                }
                return out;
            })
        .def(
            "step_and_sample_forces",
            [](IBatchedSolver& s, std::size_t total_steps, std::size_t sample_window,
               std::size_t sample_stride) {
                std::vector<ForceStats> stats;
                {
                    py::gil_scoped_release release;
                    stats = s.step_and_sample_forces(total_steps, sample_window, sample_stride);
                }
                py::list out(stats.size());
                for (std::size_t b = 0; b < stats.size(); ++b) {
                    out[b] = stats[b];
                }
                return out;
            },
            py::arg("total_steps"), py::arg("sample_window"), py::arg("sample_stride") = 1)
        .def("density", [](const py::object& self) {
            return make_readonly_batched_view(
                self.cast<const IBatchedSolver&>().density(), self);
        })
        .def("velocity_x", [](const py::object& self) {
            return make_readonly_batched_view(
                self.cast<const IBatchedSolver&>().velocity_x(), self);
        })
        .def("velocity_y", [](const py::object& self) {
            return make_readonly_batched_view(
                self.cast<const IBatchedSolver&>().velocity_y(), self);
        })
        .def("density_device", [](const py::object& self) {
            const auto& s = self.cast<const IBatchedSolver&>();
            return DeviceFieldView(s.density_device(), s.device_id(), self);
        })
        .def("velocity_x_device", [](const py::object& self) {
            const auto& s = self.cast<const IBatchedSolver&>();
            return DeviceFieldView(s.velocity_x_device(), s.device_id(), self);
        })
        .def("velocity_y_device", [](const py::object& self) {
            const auto& s = self.cast<const IBatchedSolver&>();
            return DeviceFieldView(s.velocity_y_device(), s.device_id(), self);
        })
        .def("total_masses", [](const IBatchedSolver& s) {
            const auto masses = s.total_masses();
            py::array_t<double> out(static_cast<py::ssize_t>(masses.size()));
            auto* dst = out.mutable_data();
            for (std::size_t b = 0; b < masses.size(); ++b) {
                dst[b] = masses[b];
            }
            return out;
        })
        .def("diverged_flags", [](const IBatchedSolver& s) {
            const auto flags = s.diverged_flags();
            py::array_t<bool> out(static_cast<py::ssize_t>(flags.size()));
            auto* dst = out.mutable_data();
            for (std::size_t b = 0; b < flags.size(); ++b) {
                dst[b] = (flags[b] != 0);
            }
            return out;
        })
        .def("any_diverged", &IBatchedSolver::any_diverged)
        .def("step_counts", [](const IBatchedSolver& s) {
            const auto counts = s.step_counts();
            py::array_t<std::int64_t> out(static_cast<py::ssize_t>(counts.size()));
            auto* dst = out.mutable_data();
            for (std::size_t b = 0; b < counts.size(); ++b) {
                dst[b] = static_cast<std::int64_t>(counts[b]);
            }
            return out;
        })
        .def("batch_size", &IBatchedSolver::batch_size)
        .def("config", [](const IBatchedSolver& s) { return s.config(); })
        .def("device", &IBatchedSolver::device)
        .def("device_id", &IBatchedSolver::device_id);
}

inline void bind_batched_factory(py::module_& m) {
    m.def(
        "create_batched_solver",
        [](const std::string& backend, const SolverConfig& config, std::size_t batch_size) {
            try {
                return aero_rl::create_batched_solver(backend, config, batch_size);
            } catch (const std::invalid_argument& e) {
                throw py::value_error(e.what());
            } catch (const std::runtime_error& e) {
                throw py::value_error(e.what());
            }
        },
        py::arg("backend") = "cpu",
        py::arg("config") = SolverConfig(),
        py::arg("batch_size") = 1);
}

} // namespace aero_rl::bindings
