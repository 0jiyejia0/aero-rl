#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "core/solver_interface.hpp"

namespace aero_rl::detail {

// Precomputed 18 * sqrt(2) constant for LBM Smagorinsky eddy-viscosity quadratic root.
inline constexpr Scalar kSmagPrefactor = Scalar{25.45584412271571f};
// Maximum allowed moving-wall speed magnitude squared (|u_w| < 0.5, Ma < 0.866).
inline constexpr Scalar kMaxWallSpeedSq = Scalar{0.25f};

// Derived relaxation, Smagorinsky LES, and east-outlet sponge parameters shared by all backends.
struct RelaxationParams {
    Scalar tau0 = Scalar{1};
    Scalar three_nu = Scalar{0};
    Scalar omega_plus = Scalar{1};
    Scalar omega_minus = Scalar{1};
    Scalar smag_coeff = Scalar{0};
    std::size_t sponge_x0 = 0;
    Scalar sponge_inv_w = Scalar{0};
    Scalar sponge_strength = Scalar{0};
    bool is_trt = true;
    bool is_rr = false;
    bool use_les = false;
    bool use_sponge = false;
};

[[nodiscard]] inline RelaxationParams compute_relaxation_params(const SolverConfig& cfg) noexcept {
    RelaxationParams p;
    p.three_nu = Scalar{3} * cfg.nu;
    p.tau0 = p.three_nu + Scalar{0.5f};
    p.omega_plus = Scalar{1} / p.tau0;
    p.is_trt = (cfg.collision == CollisionModel::TRT);
    p.is_rr = (cfg.collision == CollisionModel::RR);
    if (p.is_trt) {
        const Scalar tau_minus = cfg.trt_magic / p.three_nu + Scalar{0.5f};
        p.omega_minus = Scalar{1} / tau_minus;
    } else {
        p.omega_minus = p.omega_plus;
    }
    p.smag_coeff = kSmagPrefactor * cfg.smagorinsky_cs * cfg.smagorinsky_cs;
    p.use_les = (p.smag_coeff > Scalar{0});
    if (cfg.sponge_width > 0 && cfg.sponge_strength > Scalar{0}) {
        p.sponge_x0 = cfg.nx - cfg.sponge_width;
        p.sponge_inv_w = Scalar{1} / static_cast<Scalar>(cfg.sponge_width);
        p.sponge_strength = cfg.sponge_strength;
        p.use_sponge = true;
    }
    return p;
}

inline void validate_solver_config(const SolverConfig& cfg, bool is_3d) {
    if (is_3d) {
        if (cfg.nx < 4 || cfg.ny < 4 || cfg.nz < 4) {
            throw std::invalid_argument(
                "3D grid dimensions must satisfy nx >= 4, ny >= 4, and nz >= 4.");
        }
    } else {
        if (cfg.nx < 4 || cfg.ny < 4) {
            throw std::invalid_argument("Grid dimensions must satisfy nx >= 4 and ny >= 4.");
        }
        if (cfg.nz != 1) {
            throw std::invalid_argument("2D D2Q9 solver requires nz == 1.");
        }
    }
    if (!std::isfinite(cfg.nu) || cfg.nu <= Scalar{0}) {
        throw std::invalid_argument("Kinematic viscosity nu must be finite and > 0.");
    }
    if (!std::isfinite(cfg.rho0) || cfg.rho0 <= Scalar{0}) {
        throw std::invalid_argument("Reference density rho0 must be finite and > 0.");
    }
    if (!std::isfinite(cfg.u_inlet) || std::abs(cfg.u_inlet) >= Scalar{1}) {
        throw std::invalid_argument("Inlet velocity u_inlet must be finite with |u_inlet| < 1.");
    }
    if (cfg.collision == CollisionModel::TRT &&
        (!std::isfinite(cfg.trt_magic) || cfg.trt_magic <= Scalar{0})) {
        throw std::invalid_argument("TRT magic parameter trt_magic must be finite and > 0.");
    }
    if (!std::isfinite(cfg.smagorinsky_cs) || cfg.smagorinsky_cs < Scalar{0}) {
        throw std::invalid_argument(
            "Smagorinsky constant smagorinsky_cs must be finite and >= 0.");
    }
    if (cfg.sponge_width >= cfg.nx) {
        throw std::invalid_argument("Sponge zone width sponge_width must be < nx.");
    }
    if (!std::isfinite(cfg.sponge_strength) || cfg.sponge_strength < Scalar{0}) {
        throw std::invalid_argument("Sponge strength sponge_strength must be finite and >= 0.");
    }
}

inline void validate_obstacle_mask(
    const std::uint8_t* mask,
    std::size_t size,
    std::size_t num_cells,
    bool is_3d) {
    if (mask == nullptr) {
        throw std::invalid_argument("Obstacle mask pointer must not be null.");
    }
    if (size != num_cells) {
        throw std::invalid_argument(
            is_3d ? "Obstacle mask size must equal nx * ny * nz."
                  : "Obstacle mask size must equal nx * ny.");
    }
}

inline void validate_reference_point(double ref_x, double ref_y, double ref_z) {
    if (!std::isfinite(ref_x) || !std::isfinite(ref_y) || !std::isfinite(ref_z)) {
        throw std::invalid_argument("Reference point coordinates must be finite.");
    }
}

inline void collect_active_body_ids(
    const std::uint8_t* mask,
    std::size_t num_cells,
    std::array<bool, 256>& present_body_ids) noexcept {
    present_body_ids.fill(false);
    for (std::size_t idx = 0; idx < num_cells; ++idx) {
        const std::uint8_t label = mask[idx];
        if (label != 0) {
            present_body_ids[label] = true;
        }
    }
}

[[nodiscard]] inline bool any_active_body_id(
    const std::array<bool, 256>& present_body_ids) noexcept {
    for (std::size_t id = 1; id < present_body_ids.size(); ++id) {
        if (present_body_ids[id]) {
            return true;
        }
    }
    return false;
}

inline void validate_sampling_args(
    std::size_t total_steps,
    std::size_t sample_window,
    std::size_t sample_stride) {
    if (total_steps == 0) {
        throw std::invalid_argument("total_steps must be >= 1.");
    }
    if (sample_window == 0 || sample_window > total_steps) {
        throw std::invalid_argument("sample_window must be in [1, total_steps].");
    }
    if (sample_stride == 0 || sample_stride > sample_window) {
        throw std::invalid_argument("sample_stride must be in [1, sample_window].");
    }
}

// Validate sparse moving-wall / synthetic-jet cell indices and velocity vectors against the
// current solid obstacle mask. Returns true if at least one specified velocity component is != 0.
[[nodiscard]] inline bool validate_wall_velocity_cells(
    const std::uint8_t* mask,
    std::size_t num_cells,
    const std::size_t* indices,
    const Scalar* ux,
    const Scalar* uy,
    const Scalar* uz,
    std::size_t count,
    bool is_3d) {
    if (is_3d) {
        if (indices == nullptr || ux == nullptr || uy == nullptr || uz == nullptr) {
            throw std::invalid_argument(
                "3D wall velocity indices, ux, uy, and uz pointers must not be null.");
        }
    } else if (indices == nullptr || ux == nullptr || uy == nullptr) {
        throw std::invalid_argument(
            "Wall velocity indices, ux, and uy pointers must not be null.");
    }

    bool any_nonzero = false;
    for (std::size_t k = 0; k < count; ++k) {
        const std::size_t idx = indices[k];
        if (idx >= num_cells) {
            throw std::invalid_argument("Wall velocity cell index is out of bounds.");
        }
        if (mask[idx] == 0) {
            throw std::invalid_argument(
                "Wall velocity cell index must refer to a solid obstacle cell (mask != 0).");
        }
        const Scalar vx = ux[k];
        const Scalar vy = uy[k];
        if (!std::isfinite(vx) || !std::isfinite(vy)) {
            throw std::invalid_argument("Wall velocity components must be finite.");
        }
        Scalar vz = Scalar{0};
        if (is_3d) {
            vz = uz[k];
            if (!std::isfinite(vz)) {
                throw std::invalid_argument("Wall velocity components must be finite.");
            }
        } else if (uz != nullptr && (!std::isfinite(uz[k]) || uz[k] != Scalar{0})) {
            throw std::invalid_argument("2D solver requires uz to be null or all zeros.");
        }
        if (vx * vx + vy * vy + vz * vz >= kMaxWallSpeedSq) {
            throw std::invalid_argument("Wall velocity magnitude must satisfy |u_w| < 0.5.");
        }
        if (vx != Scalar{0} || vy != Scalar{0} || vz != Scalar{0}) {
            any_nonzero = true;
        }
    }

    if (count > 1) {
        std::vector<std::size_t> sorted(indices, indices + count);
        std::sort(sorted.begin(), sorted.end());
        if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
            throw std::invalid_argument("Duplicate cell indices in set_wall_velocity_cells.");
        }
    }
    return any_nonzero;
}

inline void validate_batch_size(std::size_t batch_size) {
    if (batch_size == 0) {
        throw std::invalid_argument("batch_size must be >= 1.");
    }
}

inline void validate_env_mask(
    const std::uint8_t* env_mask,
    std::size_t mask_size,
    std::size_t expected_batch_size) {
    if (env_mask == nullptr) {
        throw std::invalid_argument("Environment mask pointer must not be null.");
    }
    if (mask_size != expected_batch_size) {
        throw std::invalid_argument("Environment mask length must equal batch_size.");
    }
}

inline void validate_env_index(std::size_t env_id, std::size_t batch_size) {
    if (env_id >= batch_size) {
        throw std::out_of_range("Environment index env_id is out of bounds for batch_size.");
    }
}

// Validate batched sparse moving-wall indices (shared across all B slots) and row-major (B, K)
// velocity arrays against the contiguous [B][N] obstacle mask. Returns per-slot nonzero flags.
[[nodiscard]] inline std::vector<std::uint8_t> validate_batched_wall_velocity_cells(
    const std::uint8_t* batched_mask,
    std::size_t batch_size,
    std::size_t num_cells,
    const std::size_t* shared_indices,
    const Scalar* ux,
    const Scalar* uy,
    const Scalar* uz,
    std::size_t count_per_env,
    bool is_3d) {
    if (is_3d) {
        if (shared_indices == nullptr || ux == nullptr || uy == nullptr || uz == nullptr) {
            throw std::invalid_argument(
                "3D batched wall velocity indices, ux, uy, and uz pointers must not be null.");
        }
    } else if (shared_indices == nullptr || ux == nullptr || uy == nullptr) {
        throw std::invalid_argument(
            "Batched wall velocity shared_indices, ux, and uy pointers must not be null.");
    }

    for (std::size_t k = 0; k < count_per_env; ++k) {
        if (shared_indices[k] >= num_cells) {
            throw std::invalid_argument("Wall velocity cell index is out of bounds.");
        }
    }
    if (count_per_env > 1) {
        std::vector<std::size_t> sorted(shared_indices, shared_indices + count_per_env);
        std::sort(sorted.begin(), sorted.end());
        if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
            throw std::invalid_argument(
                "Duplicate cell indices in set_wall_velocity_cells_batched.");
        }
    }

    std::vector<std::uint8_t> env_nonzero(batch_size, std::uint8_t{0});
    for (std::size_t b = 0; b < batch_size; ++b) {
        const std::uint8_t* mask_b = batched_mask + b * num_cells;
        const std::size_t row = b * count_per_env;
        for (std::size_t k = 0; k < count_per_env; ++k) {
            const std::size_t idx = shared_indices[k];
            if (mask_b[idx] == 0) {
                throw std::invalid_argument(
                    "Wall velocity cell index must refer to a solid obstacle cell "
                    "(mask != 0) in every environment slot.");
            }
            const Scalar vx = ux[row + k];
            const Scalar vy = uy[row + k];
            if (!std::isfinite(vx) || !std::isfinite(vy)) {
                throw std::invalid_argument("Wall velocity components must be finite.");
            }
            Scalar vz = Scalar{0};
            if (is_3d) {
                vz = uz[row + k];
                if (!std::isfinite(vz)) {
                    throw std::invalid_argument("Wall velocity components must be finite.");
                }
            } else if (uz != nullptr && (!std::isfinite(uz[row + k]) || uz[row + k] != Scalar{0})) {
                throw std::invalid_argument("2D solver requires uz to be null or all zeros.");
            }
            if (vx * vx + vy * vy + vz * vz >= kMaxWallSpeedSq) {
                throw std::invalid_argument("Wall velocity magnitude must satisfy |u_w| < 0.5.");
            }
            if (vx != Scalar{0} || vy != Scalar{0} || vz != Scalar{0}) {
                env_nonzero[b] = 1;
            }
        }
    }
    return env_nonzero;
}

} // namespace aero_rl::detail
