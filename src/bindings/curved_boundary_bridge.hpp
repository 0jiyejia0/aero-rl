#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

// STRICT ARCHITECTURE BOUNDARY: bindings depend ONLY on solver_interface.hpp.
#include "bindings/wall_velocity_bridge.hpp"
#include "core/solver_interface.hpp"

namespace aero_rl::bindings {

namespace py = pybind11;

inline std::vector<std::uint8_t> extract_dirs_1d(
    const py::array& dirs,
    std::size_t expected_count) {
    const char kind = dirs.dtype().kind();
    if (kind != 'i' && kind != 'u') {
        throw py::type_error("dirs must be an integer array (not bool or float).");
    }
    if (dirs.ndim() != 1) {
        throw py::value_error("dirs must be a 1D array.");
    }
    if (static_cast<std::size_t>(dirs.shape(0)) != expected_count) {
        throw py::value_error("dirs length must match the number of curved boundary fluid_cells.");
    }

    std::vector<std::uint8_t> out(expected_count);
    if (kind == 'u') {
        auto arr = py::array_t<std::uint64_t, py::array::c_style | py::array::forcecast>::ensure(
            dirs);
        const auto* ptr = arr.data();
        for (std::size_t k = 0; k < expected_count; ++k) {
            if (ptr[k] > 255) {
                throw py::value_error("Curved boundary lattice direction is out of uint8 range.");
            }
            out[k] = static_cast<std::uint8_t>(ptr[k]);
        }
    } else {
        auto arr = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>::ensure(
            dirs);
        const auto* ptr = arr.data();
        for (std::size_t k = 0; k < expected_count; ++k) {
            if (ptr[k] < 0 || ptr[k] > 255) {
                throw py::value_error("Curved boundary lattice direction is out of uint8 range.");
            }
            out[k] = static_cast<std::uint8_t>(ptr[k]);
        }
    }
    return out;
}

inline py::array_t<Scalar, py::array::c_style | py::array::forcecast> extract_q_1d(
    const py::array& arr,
    std::size_t expected_count) {
    if (arr.dtype().kind() != 'f') {
        throw py::type_error("q_values must be a floating-point array.");
    }
    if (arr.ndim() != 1) {
        throw py::value_error("q_values must be a 1D array.");
    }
    if (static_cast<std::size_t>(arr.shape(0)) != expected_count) {
        throw py::value_error(
            "q_values length must match the number of curved boundary fluid_cells.");
    }
    return py::array_t<Scalar, py::array::c_style | py::array::forcecast>::ensure(arr);
}

struct ExtractedCurvedLinks {
    std::vector<std::size_t> flat_indices;
    std::vector<std::uint8_t> dirs;
    py::array_t<Scalar, py::array::c_style | py::array::forcecast> q_values;
};

inline ExtractedCurvedLinks extract_curved_links(
    const SolverConfig& cfg,
    const py::array& fluid_cells,
    const py::array& dirs,
    const py::array& q_values) {
    auto flat_idx = extract_flat_indices(fluid_cells, cfg);
    const std::size_t count = flat_idx.size();
    auto dirs_u8 = extract_dirs_1d(dirs, count);
    auto q_arr = extract_q_1d(q_values, count);
    return ExtractedCurvedLinks{std::move(flat_idx), std::move(dirs_u8), std::move(q_arr)};
}

inline void validate_and_set_curved_links(
    ISolver& solver,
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
        solver.set_curved_boundary_links(idx_ptr, dir_ptr, q_ptr, count);
    }
}

} // namespace aero_rl::bindings
