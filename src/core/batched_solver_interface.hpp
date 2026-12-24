#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

#include "core/solver_interface.hpp"

namespace aero_rl {

// Lightweight read-only view over a contiguous batched row-major scalar field:
// 2D batched index = (b * ny + y) * nx + x -> shape (B, ny, nx).
// 3D batched index (future) = ((b * nz + z) * ny + y) * nx + x -> shape (B, nz, ny, nx).
struct BatchedFieldView {
    const Scalar* data = nullptr;
    std::size_t batch_size = 0;
    std::size_t nx = 0;
    std::size_t ny = 0;
    std::size_t nz = 1;
    DeviceType device = DeviceType::CPU;

    [[nodiscard]] std::size_t size() const noexcept { return batch_size * nx * ny * nz; }
};

class IBatchedSolver {
public:
    virtual ~IBatchedSolver() = default;

    // Reset all B slots to uniform equilibrium (rho0, u_inlet[b], 0), clearing step counts,
    // divergence flags, and moving-wall velocities while preserving each slot's obstacle mask,
    // per-slot flow parameters (nu[b], u_inlet[b]), shared curved boundaries (invalidating
    // per-slot post-collision caches), and saved snapshot.
    virtual void reset_all() = 0;

    // Reset only slots where env_mask[b] != 0 (including step_count[b], diverged[b], slot b
    // moving-wall velocities, and slot b curved post-collision cache), initializing each reset
    // slot with its active u_inlet[b] while preserving per-slot flow parameters.
    virtual void reset_masked(const std::uint8_t* env_mask, std::size_t batch_size) = 0;

    // Broadcast a single obstacle mask (size == nx * ny * nz) to all B slots.
    // Clears all moving-wall velocities and shared curved boundaries while preserving snapshots.
    virtual void set_obstacle_mask_all(const std::uint8_t* mask, std::size_t cell_count) = 0;

    // Set independent obstacle masks for all B slots (total_size == B * nx * ny * nz).
    // Clears all moving-wall velocities and shared curved boundaries while preserving snapshots.
    virtual void set_obstacle_masks(const std::uint8_t* masks, std::size_t total_size) = 0;

    // Update the obstacle mask of a single slot env_id (size == nx * ny * nz).
    // Clears moving-wall velocities for slot env_id and shared curved boundaries while preserving
    // saved snapshots.
    virtual void set_obstacle_mask_env(
        std::size_t env_id,
        const std::uint8_t* mask,
        std::size_t cell_count) = 0;

    // Sparsely replace moving-wall / synthetic-jet velocities across all B slots at shared
    // solid cell indices shared_indices[0 .. count_per_env).
    // ux, uy (and optional uz; nullptr or all-zero in 2D) are row-major (B, count_per_env).
    // Every (b, k) must reference a solid cell (mask[b, idx] != 0) with |u_w| < 0.5.
    // Passing count_per_env == 0 clears all moving-wall velocities.
    virtual void set_wall_velocity_cells_batched(
        const std::size_t* shared_indices,
        const Scalar* ux,
        const Scalar* uy,
        const Scalar* uz,
        std::size_t count_per_env) = 0;

    // Clear moving-wall velocities across all slots and revert to the stationary-wall fast path.
    virtual void clear_wall_velocities() = 0;

    // Clear moving-wall velocities only for slots where env_mask[b] != 0.
    virtual void clear_wall_velocities_masked(
        const std::uint8_t* env_mask, std::size_t batch_size) = 0;

    // Sparsely replace shared Bouzidi (2001) 2nd-order curved boundary links across all B slots.
    // Every link (fluid_cells[k], dirs[k]) must satisfy mask[b, xf] == 0 and
    // mask[b, xf + c_dir] != 0 in every slot b in [0, B), with q_values[k] in (0, 1] and
    // no duplicate (fluid_cell, dir) pairs. Passing count == 0 clears active curved boundaries.
    virtual void set_curved_boundary_links_all(
        const std::size_t* fluid_cells,
        const std::uint8_t* dirs,
        const Scalar* q_values,
        std::size_t count) = 0;

    // Clear shared curved boundaries across all slots and revert to half-way bounce-back.
    virtual void clear_curved_boundaries() = 0;

    // Override per-slot kinematic viscosity nu[b] and/or inlet velocity u_inlet[b] (length B).
    // Passing nullptr for either pointer reverts that parameter to config().nu / config().u_inlet
    // across all slots; passing both as nullptr restores defaults for all slots.
    // Strong exception guarantee: throws std::invalid_argument if batch_size != B, any nu[b]
    // is non-finite or <= 0, or any u_inlet[b] is non-finite or outside [0, 0.5).
    virtual void set_slot_flow_params(
        const Scalar* nu_per_env,
        const Scalar* u_inlet_per_env,
        std::size_t batch_size) = 0;

    // Read-only copies of active per-slot kinematic viscosity nu[b] and inlet velocity u_inlet[b].
    [[nodiscard]] virtual std::vector<Scalar> slot_nu() const = 0;
    [[nodiscard]] virtual std::vector<Scalar> slot_u_inlet() const = 0;

    // Lazy-allocated 1x single-slot shared state snapshot (VRAM D2D on CUDA, not B x memory),
    // including shared curved boundary topology and slot src_env's post-collision curved cache.
    // Equivalent to operating on snapshot_id = 0 of the multi-slot snapshot pool.
    // Throws std::out_of_range if src_env >= B, or std::runtime_error if slot src_env is diverged.
    virtual void save_snapshot_from_env(std::size_t src_env = 0) = 0;

    // Restore the shared snapshot (snapshot_id = 0) in parallel into every slot where env_mask[b] != 0
    // (clearing diverged[b], restoring step_count[b], mask, fluid state, wall velocities, and
    // curved post-collision cache while preserving each slot's active nu[b] / u_inlet[b]).
    // Slots with env_mask[b] == 0 remain untouched.
    // Throws std::runtime_error if no snapshot exists, or if a partial restore has a snapshot
    // curved boundary topology differing from the currently active shared curved topology.
    virtual void restore_snapshot_masked(
        const std::uint8_t* env_mask, std::size_t batch_size) = 0;
    [[nodiscard]] virtual bool has_snapshot() const noexcept = 0;

    // Lightweight lazy-allocated multi-slot snapshot pool (snapshot_id in [0, 32), e.g., for
    // storing multiple pre-warmed Reynolds-number regimes during domain randomization).
    // Throws std::out_of_range if snapshot_id >= 32 or src_env >= B.
    virtual void save_snapshot_slot(std::size_t snapshot_id, std::size_t src_env = 0) = 0;
    virtual void restore_snapshot_slot_masked(
        std::size_t snapshot_id,
        const std::uint8_t* env_mask,
        std::size_t batch_size) = 0;
    [[nodiscard]] virtual bool has_snapshot_slot(std::size_t snapshot_id) const noexcept = 0;

    // Advance all non-diverged slots by n_steps without heap allocations.
    // Diverged slots are skipped cleanly without affecting healthy slots.
    virtual void step(std::size_t n_steps = 1) = 0;

    // Advance only non-diverged slots where active_mask[b] != 0 by n_steps.
    // Inactive healthy slots remain bit-exact across odd and even step counts.
    virtual void step_masked(
        const std::uint8_t* active_mask,
        std::size_t batch_size,
        std::size_t n_steps = 1) = 0;

    // Read-only zero-copy host views of batched macroscopic fields with shape (B, ny, nx).
    // On CUDA, lazily synchronizes device buffers into fixed-address pinned host staging.
    [[nodiscard]] virtual BatchedFieldView density() const noexcept = 0;
    [[nodiscard]] virtual BatchedFieldView velocity_x() const noexcept = 0;
    [[nodiscard]] virtual BatchedFieldView velocity_y() const noexcept = 0;

    // Read-only native-device views of batched macroscopic fields (zero D2H copy on GPU).
    [[nodiscard]] virtual BatchedFieldView density_device() const noexcept = 0;
    [[nodiscard]] virtual BatchedFieldView velocity_x_device() const noexcept = 0;
    [[nodiscard]] virtual BatchedFieldView velocity_y_device() const noexcept = 0;

    // Compute hydrodynamic force on solid obstacle cells for every slot (length B).
    // Diverged or zero-step slots return ForceResult{0, 0, 0}.
    [[nodiscard]] virtual std::vector<ForceResult> compute_forces() = 0;

    // Advance total_steps and aggregate obstacle forces every sample_stride steps over the
    // trailing sample_window for every healthy slot (length B, unbroken kernel fusion).
    // Slots that are diverged before or during execution return zeroed stats with diverged == true.
    [[nodiscard]] virtual std::vector<ForceStats> step_and_sample_forces(
        std::size_t total_steps,
        std::size_t sample_window,
        std::size_t sample_stride = 1) = 0;

    // Per-slot diagnostics and solver metadata.
    [[nodiscard]] virtual std::vector<double> total_masses() const = 0;
    [[nodiscard]] virtual std::vector<std::uint8_t> diverged_flags() const = 0;
    [[nodiscard]] virtual bool any_diverged() const noexcept = 0;
    [[nodiscard]] virtual std::vector<std::size_t> step_counts() const = 0;
    [[nodiscard]] virtual std::size_t batch_size() const noexcept = 0;
    [[nodiscard]] virtual const SolverConfig& config() const noexcept = 0;
    [[nodiscard]] virtual DeviceType device() const noexcept = 0;
    [[nodiscard]] virtual int device_id() const noexcept = 0;

    // Synchronize pending solver work for an external consumer stream (e.g., DLPack / PyTorch).
    // Uses the same pure C++ stream handle convention as ISolver::sync_for_external_stream.
    virtual void sync_for_external_stream(std::uintptr_t consumer_stream = 0) const = 0;
};

[[nodiscard]] std::unique_ptr<IBatchedSolver> create_batched_solver(
    std::string_view backend,
    const SolverConfig& config,
    std::size_t batch_size);

} // namespace aero_rl
