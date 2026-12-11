#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

// STRICT ARCHITECTURE BOUNDARY: bindings depend ONLY on solver_interface.hpp.
#include "core/solver_interface.hpp"

namespace aero_rl::bindings {

namespace py = pybind11;

inline std::vector<std::size_t> extract_flat_indices(
    const py::array& indices,
    const SolverConfig& cfg) {
    const char kind = indices.dtype().kind();
    if (kind != 'i' && kind != 'u') {
        throw py::type_error("indices must be an integer array (not bool or float).");
    }

    const bool is_3d = (cfg.nz > 1);
    const std::size_t num_cells = cfg.nx * cfg.ny * cfg.nz;
    const auto ndim = indices.ndim();

    auto read_bounds_checked = [&](std::int64_t val, std::size_t limit, const char* axis) {
        if (val < 0 || static_cast<std::size_t>(val) >= limit) {
            throw py::value_error(std::string("Index out of bounds along ") + axis + ".");
        }
        return static_cast<std::size_t>(val);
    };

    if (ndim == 1) {
        const auto count = static_cast<std::size_t>(indices.shape(0));
        std::vector<std::size_t> flat(count);
        if (kind == 'u') {
            auto arr = py::array_t<std::uint64_t, py::array::c_style | py::array::forcecast>::ensure(
                indices);
            const auto* ptr = arr.data();
            for (std::size_t k = 0; k < count; ++k) {
                if (ptr[k] >= num_cells) {
                    throw py::value_error("Flat wall velocity index is out of bounds.");
                }
                flat[k] = static_cast<std::size_t>(ptr[k]);
            }
        } else {
            auto arr = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>::ensure(
                indices);
            const auto* ptr = arr.data();
            for (std::size_t k = 0; k < count; ++k) {
                flat[k] = read_bounds_checked(ptr[k], num_cells, "flat index");
            }
        }
        return flat;
    }

    if (ndim == 2) {
        const py::ssize_t expected_cols = is_3d ? 3 : 2;
        if (indices.shape(1) != expected_cols) {
            throw py::value_error(
                is_3d ? "3D coordinate indices must have shape (K, 3) as (z, y, x)."
                      : "2D coordinate indices must have shape (K, 2) as (y, x).");
        }
        const auto count = static_cast<std::size_t>(indices.shape(0));
        std::vector<std::size_t> flat(count);
        if (kind == 'u') {
            auto arr = py::array_t<std::uint64_t, py::array::c_style | py::array::forcecast>::ensure(
                indices);
            const auto* ptr = arr.data();
            for (std::size_t k = 0; k < count; ++k) {
                if (is_3d) {
                    const std::uint64_t z = ptr[3 * k];
                    const std::uint64_t y = ptr[3 * k + 1];
                    const std::uint64_t x = ptr[3 * k + 2];
                    if (z >= cfg.nz || y >= cfg.ny || x >= cfg.nx) {
                        throw py::value_error("3D coordinate index (z, y, x) is out of bounds.");
                    }
                    flat[k] = static_cast<std::size_t>((z * cfg.ny + y) * cfg.nx + x);
                } else {
                    const std::uint64_t y = ptr[2 * k];
                    const std::uint64_t x = ptr[2 * k + 1];
                    if (y >= cfg.ny || x >= cfg.nx) {
                        throw py::value_error("2D coordinate index (y, x) is out of bounds.");
                    }
                    flat[k] = static_cast<std::size_t>(y * cfg.nx + x);
                }
            }
        } else {
            auto arr = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>::ensure(
                indices);
            const auto* ptr = arr.data();
            for (std::size_t k = 0; k < count; ++k) {
                if (is_3d) {
                    const std::size_t z = read_bounds_checked(ptr[3 * k], cfg.nz, "z");
                    const std::size_t y = read_bounds_checked(ptr[3 * k + 1], cfg.ny, "y");
                    const std::size_t x = read_bounds_checked(ptr[3 * k + 2], cfg.nx, "x");
                    flat[k] = (z * cfg.ny + y) * cfg.nx + x;
                } else {
                    const std::size_t y = read_bounds_checked(ptr[2 * k], cfg.ny, "y");
                    const std::size_t x = read_bounds_checked(ptr[2 * k + 1], cfg.nx, "x");
                    flat[k] = y * cfg.nx + x;
                }
            }
        }
        return flat;
    }

    throw py::value_error(
        "indices must be 1D flat indices (K,) or 2D coordinates (K, 2)/(K, 3).");
}

inline py::array_t<Scalar, py::array::c_style | py::array::forcecast> extract_velocity_1d(
    const py::array& arr,
    std::size_t expected_count,
    const char* name) {
    if (arr.dtype().kind() != 'f') {
        throw py::type_error(std::string(name) + " must be a floating-point array.");
    }
    if (arr.ndim() != 1) {
        throw py::value_error(std::string(name) + " must be a 1D array.");
    }
    if (static_cast<std::size_t>(arr.shape(0)) != expected_count) {
        throw py::value_error(
            std::string(name) + " length must match the number of wall velocity indices.");
    }
    return py::array_t<Scalar, py::array::c_style | py::array::forcecast>::ensure(arr);
}

inline void validate_and_set_wall_velocities(
    ISolver& solver,
    const py::array& indices,
    const py::array& ux,
    const py::array& uy,
    const py::object& uz_obj) {
    const auto& cfg = solver.config();
    const auto flat_idx = extract_flat_indices(indices, cfg);
    const std::size_t count = flat_idx.size();
    const auto ux_arr = extract_velocity_1d(ux, count, "ux");
    const auto uy_arr = extract_velocity_1d(uy, count, "uy");

    const bool is_3d = (cfg.nz > 1);
    if (uz_obj.is_none()) {
        if (is_3d && count > 0) {
            throw py::value_error("uz is required for 3D solvers when count > 0.");
        }
        solver.set_wall_velocity_cells(
            flat_idx.data(), ux_arr.data(), uy_arr.data(), nullptr, count);
        return;
    }

    if (!py::isinstance<py::array>(uz_obj)) {
        throw py::type_error("uz must be a floating-point NumPy array or None.");
    }
    const auto uz_arr = extract_velocity_1d(uz_obj.cast<py::array>(), count, "uz");
    solver.set_wall_velocity_cells(
        flat_idx.data(), ux_arr.data(), uy_arr.data(), uz_arr.data(), count);
}

} // namespace aero_rl::bindings
