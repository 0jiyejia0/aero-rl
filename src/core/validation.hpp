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

[[nodiscard]] inline constexpr bool is_channel_boundary(BoundaryCondition bc) noexcept {
    return bc == BoundaryCondition::ChannelFreeSlip ||
           bc == BoundaryCondition::ChannelNoSlip ||
           bc == BoundaryCondition::ChannelMovingGround;
}

[[nodiscard]] inline constexpr bool uses_custom_east_outlet(const SolverConfig& cfg) noexcept {
    return is_channel_boundary(cfg.boundary) && cfg.outlet != OutletModel::ZouHePressure;
}

// Derived relaxation, LES (Smagorinsky / Vreman), HRR, and east-outlet sponge parameters.
struct RelaxationParams {
    Scalar tau0 = Scalar{1};
    Scalar three_nu = Scalar{0};
    Scalar omega_plus = Scalar{1};
    Scalar omega_minus = Scalar{1};
    Scalar smag_coeff = Scalar{0};
    Scalar vreman_cv = Scalar{0};
    Scalar hrr_sigma = Scalar{0.98f};
    std::size_t sponge_x0 = 0;
    Scalar sponge_inv_w = Scalar{0};
    Scalar sponge_strength = Scalar{0};
    bool is_trt = true;
    bool is_rr = false;
    bool is_hrr = false;
    bool use_les = false;
    bool use_vreman = false;
    bool use_grad_step = false;
    bool use_sponge = false;
};

[[nodiscard]] inline RelaxationParams compute_relaxation_params(const SolverConfig& cfg) noexcept {
    RelaxationParams p;
    p.three_nu = Scalar{3} * cfg.nu;
    p.tau0 = p.three_nu + Scalar{0.5f};
    p.omega_plus = Scalar{1} / p.tau0;
    p.is_trt = (cfg.collision == CollisionModel::TRT);
    p.is_rr = (cfg.collision == CollisionModel::RR);
    p.is_hrr = (cfg.collision == CollisionModel::HRR);
    if (p.is_trt) {
        const Scalar tau_minus = cfg.trt_magic / p.three_nu + Scalar{0.5f};
        p.omega_minus = Scalar{1} / tau_minus;
    } else {
        p.omega_minus = p.omega_plus;
    }
    p.smag_coeff = kSmagPrefactor * cfg.smagorinsky_cs * cfg.smagorinsky_cs;
    p.vreman_cv = Scalar{2.5f} * cfg.smagorinsky_cs * cfg.smagorinsky_cs;
    p.hrr_sigma = cfg.hrr_sigma;
    p.use_les = (p.smag_coeff > Scalar{0});
    p.use_vreman = (cfg.subgrid == SubgridModel::Vreman && cfg.smagorinsky_cs > Scalar{0});
    p.use_grad_step = (p.is_hrr || p.use_vreman);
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
    if (!std::isfinite(cfg.outlet_sigma) || cfg.outlet_sigma < Scalar{0}) {
        throw std::invalid_argument(
            "Outlet pressure anchor outlet_sigma must be finite and >= 0.");
    }
    if (!std::isfinite(cfg.hrr_sigma) || cfg.hrr_sigma < Scalar{0} || cfg.hrr_sigma > Scalar{1}) {
        throw std::invalid_argument(
            "HRR blending factor hrr_sigma must be finite and in [0, 1].");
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

inline constexpr std::size_t kMaxBatchedSnapshotSlots = 32;

inline void validate_env_index(std::size_t env_id, std::size_t batch_size) {
    if (env_id >= batch_size) {
        throw std::out_of_range("Environment index env_id is out of bounds for batch_size.");
    }
}

inline void validate_snapshot_slot(std::size_t snapshot_id) {
    if (snapshot_id >= kMaxBatchedSnapshotSlots) {
        throw std::out_of_range("Snapshot slot snapshot_id must be in [0, 32).");
    }
}

// Validate per-slot flow parameter overrides (nu_per_env, u_inlet_per_env) with strong exception
// safety before mutating any solver state. Either pointer may be nullptr to indicate config default.
inline void validate_slot_flow_params(
    const Scalar* nu_per_env,
    const Scalar* u_inlet_per_env,
    std::size_t batch_size,
    std::size_t expected_batch_size) {
    if (batch_size != expected_batch_size) {
        throw std::invalid_argument(
            "Per-slot flow parameter batch_size must equal solver batch_size.");
    }
    if (nu_per_env != nullptr) {
        for (std::size_t b = 0; b < batch_size; ++b) {
            if (!std::isfinite(nu_per_env[b]) || nu_per_env[b] <= Scalar{0}) {
                throw std::invalid_argument(
                    "Per-slot kinematic viscosity nu must be finite and > 0.");
            }
        }
    }
    if (u_inlet_per_env != nullptr) {
        for (std::size_t b = 0; b < batch_size; ++b) {
            if (!std::isfinite(u_inlet_per_env[b]) ||
                u_inlet_per_env[b] < Scalar{0} || u_inlet_per_env[b] >= Scalar{0.5f}) {
                throw std::invalid_argument(
                    "Per-slot inlet velocity u_inlet must be finite and in [0, 0.5).");
            }
        }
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

// Compact packed sparse Bouzidi (2001) curved boundary links grouped by unique fluid cell:
//   cells[m]: flat row-major index of the m-th unique curved near-wall fluid cell (ascending)
//   q[m * (Q - 1) + (dir - 1)]: sub-grid wall distance in (0, 1] for outgoing dir in [1, Q - 1],
//                               or 0.0f when link (cells[m], dir) uses regular pull / half-way BB.
struct PackedCurvedLinks {
    std::vector<std::size_t> cells;
    std::vector<Scalar> q;
};

namespace curved_detail {

struct RawCurvedLink {
    std::size_t cell = 0;
    std::uint8_t dir = 0;
    Scalar q = Scalar{0};
};

// Shared validator & packer for 2D (Q=9) and 3D (Q=19) Bouzidi links (strong exception safety).
template <int kQ>
[[nodiscard]] inline PackedCurvedLinks pack_and_validate_curved_links(
    const std::uint8_t* mask,
    std::size_t nx,
    std::size_t ny,
    std::size_t nz,
    BoundaryCondition boundary,
    const std::array<int, kQ>& cx,
    const std::array<int, kQ>& cy,
    const std::array<int, kQ>& cz,
    const std::size_t* fluid_cells,
    const std::uint8_t* dirs,
    const Scalar* q_values,
    std::size_t count) {
    PackedCurvedLinks out;
    if (count == 0) {
        return out;
    }
    if (fluid_cells == nullptr || dirs == nullptr || q_values == nullptr) {
        throw std::invalid_argument(
            "Curved boundary fluid_cells, dirs, and q_values pointers must not be null.");
    }

    const std::size_t num_cells = nx * ny * nz;
    const std::size_t plane = nx * ny;
    const auto nx_s = static_cast<std::ptrdiff_t>(nx);
    const auto ny_s = static_cast<std::ptrdiff_t>(ny);
    const auto nz_s = static_cast<std::ptrdiff_t>(nz);
    const bool periodic = (boundary == BoundaryCondition::Periodic);

    std::vector<RawCurvedLink> entries;
    entries.reserve(count);
    for (std::size_t k = 0; k < count; ++k) {
        const std::size_t xf = fluid_cells[k];
        if (xf >= num_cells) {
            throw std::invalid_argument("Curved boundary fluid cell index is out of bounds.");
        }
        if (mask[xf] != 0) {
            throw std::invalid_argument(
                "Curved boundary fluid cell must refer to a fluid cell (mask == 0).");
        }
        const std::uint8_t dir = dirs[k];
        if (dir < 1 || dir >= kQ) {
            throw std::invalid_argument(
                "Curved boundary lattice direction must be in [1, Q - 1].");
        }
        const Scalar q = q_values[k];
        if (!std::isfinite(q) || q <= Scalar{0} || q > Scalar{1}) {
            throw std::invalid_argument(
                "Curved boundary wall distance q must be finite and in (0, 1].");
        }

        const auto z = static_cast<std::ptrdiff_t>(xf / plane);
        const std::size_t rem = xf - static_cast<std::size_t>(z) * plane;
        const auto y = static_cast<std::ptrdiff_t>(rem / nx);
        const auto x = static_cast<std::ptrdiff_t>(rem - static_cast<std::size_t>(y) * nx);

        std::ptrdiff_t nbx = x + cx[dir];
        std::ptrdiff_t nby = y + cy[dir];
        std::ptrdiff_t nbz = z + cz[dir];
        if (periodic) {
            nbx = (nbx + nx_s) % nx_s;
            nby = (nby + ny_s) % ny_s;
            nbz = (nbz + nz_s) % nz_s;
        } else if (nbx < 0 || nbx >= nx_s || nby < 0 || nby >= ny_s ||
                   nbz < 0 || nbz >= nz_s) {
            throw std::invalid_argument(
                "Curved boundary solid neighbor (xf + c_dir) is out of domain bounds.");
        }
        const auto xs = static_cast<std::size_t>((nbz * ny_s + nby) * nx_s + nbx);
        if (mask[xs] == 0) {
            throw std::invalid_argument(
                "Curved boundary neighbor (xf + c_dir) must be a solid obstacle cell (mask != 0).");
        }
        entries.push_back(RawCurvedLink{xf, dir, q});
    }

    std::sort(entries.begin(), entries.end(), [](const RawCurvedLink& a, const RawCurvedLink& b) {
        return (a.cell != b.cell) ? (a.cell < b.cell) : (a.dir < b.dir);
    });
    for (std::size_t k = 1; k < entries.size(); ++k) {
        if (entries[k].cell == entries[k - 1].cell && entries[k].dir == entries[k - 1].dir) {
            throw std::invalid_argument(
                "Duplicate (fluid_cell, dir) pair in set_curved_boundary_links.");
        }
    }

    constexpr std::size_t kStride = static_cast<std::size_t>(kQ - 1);
    std::size_t unique_cells = 0;
    for (std::size_t k = 0; k < entries.size(); ++k) {
        if (k == 0 || entries[k].cell != entries[k - 1].cell) {
            ++unique_cells;
        }
    }
    out.cells.reserve(unique_cells);
    out.q.assign(unique_cells * kStride, Scalar{0});

    std::size_t cur_slot = 0;
    for (std::size_t k = 0; k < entries.size(); ++k) {
        if (k == 0 || entries[k].cell != entries[k - 1].cell) {
            cur_slot = out.cells.size();
            out.cells.push_back(entries[k].cell);
        }
        out.q[cur_slot * kStride + static_cast<std::size_t>(entries[k].dir - 1)] = entries[k].q;
    }
    return out;
}

} // namespace curved_detail

[[nodiscard]] inline PackedCurvedLinks pack_and_validate_curved_links_2d(
    const std::uint8_t* mask,
    std::size_t nx,
    std::size_t ny,
    BoundaryCondition boundary,
    const std::size_t* fluid_cells,
    const std::uint8_t* dirs,
    const Scalar* q_values,
    std::size_t count) {
    constexpr std::array<int, 9> kCx2 = {0, 1, 0, -1, 0, 1, -1, -1, 1};
    constexpr std::array<int, 9> kCy2 = {0, 0, 1, 0, -1, 1, 1, -1, -1};
    constexpr std::array<int, 9> kCz2 = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    return curved_detail::pack_and_validate_curved_links<9>(
        mask, nx, ny, 1, boundary, kCx2, kCy2, kCz2, fluid_cells, dirs, q_values, count);
}

[[nodiscard]] inline PackedCurvedLinks pack_and_validate_curved_links_2d_batched(
    const std::uint8_t* batched_mask,
    std::size_t batch_size,
    std::size_t nx,
    std::size_t ny,
    BoundaryCondition boundary,
    const std::size_t* fluid_cells,
    const std::uint8_t* dirs,
    const Scalar* q_values,
    std::size_t count) {
    if (batched_mask == nullptr || batch_size == 0) {
        throw std::invalid_argument(
            "Batched obstacle mask must be non-null with batch_size >= 1.");
    }
    // Validate and pack against slot 0 first for strong exception safety.
    PackedCurvedLinks packed = pack_and_validate_curved_links_2d(
        batched_mask, nx, ny, boundary, fluid_cells, dirs, q_values, count);
    if (packed.cells.empty() || batch_size <= 1) {
        return packed;
    }

    constexpr std::array<int, 9> kCx2 = {0, 1, 0, -1, 0, 1, -1, -1, 1};
    constexpr std::array<int, 9> kCy2 = {0, 0, 1, 0, -1, 1, 1, -1, -1};
    constexpr std::size_t kStride = 8;
    const std::size_t num_cells = nx * ny;
    const auto nx_s = static_cast<std::ptrdiff_t>(nx);
    const auto ny_s = static_cast<std::ptrdiff_t>(ny);
    const bool periodic = (boundary == BoundaryCondition::Periodic);

    // Verify fluid/solid compatibility of every active link across slots b = 1 .. B - 1.
    for (std::size_t b = 1; b < batch_size; ++b) {
        const std::uint8_t* mask_b = batched_mask + b * num_cells;
        for (std::size_t m = 0; m < packed.cells.size(); ++m) {
            const std::size_t xf = packed.cells[m];
            if (mask_b[xf] != 0) {
                throw std::invalid_argument(
                    "Curved boundary fluid cell must be fluid (mask == 0) in every slot.");
            }
            const auto x = static_cast<std::ptrdiff_t>(xf % nx);
            const auto y = static_cast<std::ptrdiff_t>(xf / nx);
            const Scalar* q_row = packed.q.data() + m * kStride;
            for (int dir = 1; dir < 9; ++dir) {
                if (q_row[dir - 1] <= Scalar{0}) {
                    continue;
                }
                std::ptrdiff_t nbx = x + kCx2[dir];
                std::ptrdiff_t nby = y + kCy2[dir];
                if (periodic) {
                    nbx = (nbx + nx_s) % nx_s;
                    nby = (nby + ny_s) % ny_s;
                }
                const auto xs = static_cast<std::size_t>(nby * nx_s + nbx);
                if (mask_b[xs] == 0) {
                    throw std::invalid_argument(
                        "Curved boundary neighbor (xf + c_dir) must be solid (mask != 0) "
                        "in every slot.");
                }
            }
        }
    }
    return packed;
}

[[nodiscard]] inline PackedCurvedLinks pack_and_validate_curved_links_3d(
    const std::uint8_t* mask,
    std::size_t nx,
    std::size_t ny,
    std::size_t nz,
    BoundaryCondition boundary,
    const std::size_t* fluid_cells,
    const std::uint8_t* dirs,
    const Scalar* q_values,
    std::size_t count) {
    constexpr std::array<int, 19> kCx3 = {
        0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0};
    constexpr std::array<int, 19> kCy3 = {
        0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1};
    constexpr std::array<int, 19> kCz3 = {
        0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1};
    return curved_detail::pack_and_validate_curved_links<19>(
        mask, nx, ny, nz, boundary, kCx3, kCy3, kCz3, fluid_cells, dirs, q_values, count);
}

} // namespace aero_rl::detail
