#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

namespace aero_rl {

// Unified scalar precision for field storage and hot-loop LBM arithmetic.
// Global scalar reductions (total mass, hydrodynamic forces) use double to avoid drift.
using Scalar = float;

enum class DeviceType : std::uint8_t {
    CPU,
    CUDA,
};

enum class CollisionModel : std::uint8_t {
    BGK, // Single-relaxation-time (omega_minus == omega_plus)
    TRT, // Two-relaxation-time with tunable magic parameter Lambda
    RR,  // Local 3rd-order Recursive Regularized collision (compatible with LES & sponge)
    HRR, // Hybrid Recursive Regularized (Jacob et al. 2018): sigma*Pi_LBM + (1-sigma)*Pi_FD
};

enum class OutletModel : std::uint8_t {
    ZouHePressure, // Default constant-pressure Zou-He / Hecht-Harting east outlet
    NSCBC,         // 1D LODI non-reflecting characteristic east outlet (Poinsot & Lele 1992)
    Convective,    // Explicit convective outflow east outlet (Lou et al. 2013)
};

enum class SubgridModel : std::uint8_t {
    Smagorinsky, // Static local strain-rate Smagorinsky eddy viscosity (default)
    Vreman,      // Vreman (2004) velocity-gradient eddy viscosity (exact zero in laminar shear)
};

enum class BoundaryCondition : std::uint8_t {
    ChannelFreeSlip,     // West velocity inlet, East pressure outlet, top/bottom/side free-slip
    ChannelNoSlip,       // West velocity inlet, East pressure outlet, top/bottom/side no-slip
    Periodic,            // Periodic wrap on all outer boundaries
    ClosedBox,           // Half-way bounce-back no-slip walls on all outer boundaries
    ChannelMovingGround, // West inlet, East outlet, moving ground (y=0) at u_inlet, free-slip top/sides
};

// Lightweight read-only view over a row-major scalar field:
// 2D index = y * nx + x (NumPy (ny, nx)); 3D index = (z * ny + y) * nx + x (NumPy (nz, ny, nx)).
struct FieldView {
    const Scalar* data = nullptr;
    std::size_t nx = 0;
    std::size_t ny = 0;
    std::size_t nz = 1;
    DeviceType device = DeviceType::CPU;

    [[nodiscard]] std::size_t size() const noexcept { return nx * ny * nz; }
};

struct SolverConfig {
    std::size_t nx = 128;
    std::size_t ny = 64;
    Scalar nu = 0.02f;       // Lattice kinematic viscosity: nu = (tau_plus - 0.5) / 3
    Scalar u_inlet = 0.05f;  // Prescribed West inlet velocity in lattice units (Ma << 1)
    Scalar rho0 = 1.0f;      // Reference fluid density
    CollisionModel collision = CollisionModel::TRT;
    Scalar trt_magic = 0.25f; // Magic parameter Lambda = (tau_plus - 0.5) * (tau_minus - 0.5)
    BoundaryCondition boundary = BoundaryCondition::ChannelFreeSlip;
    std::size_t nz = 1;       // Grid depth: nz == 1 selects 2D D2Q9; nz >= 4 selects 3D D3Q19
    Scalar smagorinsky_cs = 0.0f; // Subgrid LES constant C_s (0.0 disables subgrid model)
    std::size_t sponge_width = 0; // East outlet sponge zone width in cells (0 disables)
    Scalar sponge_strength = 0.0f; // Peak quadratic viscosity boost Delta_tau at east outlet
    OutletModel outlet = OutletModel::ZouHePressure; // East outlet model (active on Channel* BCs)
    Scalar outlet_sigma = 0.25f; // Pressure anchor relaxation sigma >= 0 (NSCBC & Convective)
    SubgridModel subgrid = SubgridModel::Smagorinsky; // Subgrid model when smagorinsky_cs > 0
    Scalar hrr_sigma = 0.98f; // HRR blending weight sigma in [0, 1] (used when collision == HRR)
};

// Raw hydrodynamic force acting on solid obstacle cells (mask != 0) in lattice units.
// Dimensionless Cd / Cl normalization is intentionally left to callers who own L_ref.
struct ForceResult {
    double fx = 0.0; // Drag force along +x
    double fy = 0.0; // Lift force along +y
    double fz = 0.0; // Spanwise force along +z (always 0.0 for 2D solvers)
};

// Raw 6-DoF hydrodynamic force and right-hand-rule torque about a reference point (ref_x, ref_y, ref_z).
// Moments use exact half-way bounce-back wall midpoints x_w = x_f + 0.5 * c_i and r = x_w - x_ref.
// On 2D solvers, fz = mx = my = 0.0 and mz = sum(r_x * dFy - r_y * dFx).
struct WrenchResult {
    double fx = 0.0;
    double fy = 0.0;
    double fz = 0.0;
    double mx = 0.0;
    double my = 0.0;
    double mz = 0.0;
};

// Per-part 6-DoF wrench for a single non-zero uint8 obstacle label in [1, 255].
struct BodyWrenchResult {
    std::uint8_t body_id = 0; // Non-zero mask label in [1, 255]
    WrenchResult wrench{};
};

// Aggregated hydrodynamic force statistics over a trailing sampling window.
// f*_rms are mean-centered (fluctuating) RMS values: sqrt(mean((f_k - f_mean)^2)).
struct ForceStats {
    double fx_mean = 0.0;
    double fy_mean = 0.0;
    double fz_mean = 0.0;
    double fx_rms = 0.0;
    double fy_rms = 0.0;
    double fz_rms = 0.0;
    std::size_t sample_count = 0;
    bool diverged = false;
};

class ISolver {
public:
    virtual ~ISolver() = default;

    // Reset fluid state to uniform equilibrium (rho0, u_inlet, 0), reset step counter
    // and divergence flag, while preserving the current obstacle mask.
    virtual void reset() = 0;

    // Set obstacle mask as a flat row-major byte buffer (size == nx * ny * nz;
    // 0 = fluid, 1..255 = solid part label preserved for per-body force/torque integration).
    // Clears any active moving-wall velocities while preserving saved snapshots.
    virtual void set_obstacle_mask(const std::uint8_t* mask, std::size_t size) = 0;

    // Sparsely replace moving-wall / synthetic-jet velocities on solid obstacle cells (mask != 0).
    // Indices are unique flat row-major cell indices in [0, nx * ny * nz); |u_w| < 0.5.
    // On 2D solvers (nz == 1), uz may be nullptr. Passing count == 0 clears wall velocities.
    virtual void set_wall_velocity_cells(
        const std::size_t* indices,
        const Scalar* ux,
        const Scalar* uy,
        const Scalar* uz,
        std::size_t count) = 0;

    // Clear all moving-wall velocities and revert to the stationary-wall fast path.
    virtual void clear_wall_velocities() = 0;

    // Set sparse Bouzidi (2001) sub-grid wall distances q in (0, 1] for fluid-to-solid links.
    // Entry k specifies fluid cell fluid_cells[k] (mask == 0), lattice direction dirs[k] in [1, Q-1]
    // pointing to solid neighbor (xf + c_dir, mask != 0), and fractional distance q_values[k] in (0, 1].
    // Unspecified solid links default to half-way bounce-back (q = 0.5). count == 0 clears curved links.
    virtual void set_curved_boundary_links(
        const std::size_t* fluid_cells,
        const std::uint8_t* dirs,
        const Scalar* q_values,
        std::size_t count) = 0;

    // Clear all curved boundary links and revert to the standard half-way bounce-back fast path.
    virtual void clear_curved_boundaries() = 0;

    // Single-slot opaque state snapshot (lazy-allocated; VRAM D2D copy on CUDA).
    // save_snapshot() throws std::runtime_error if diverged; restore_snapshot() throws if empty.
    virtual void save_snapshot() = 0;
    virtual void restore_snapshot() = 0;
    [[nodiscard]] virtual bool has_snapshot() const noexcept = 0;

    // Advance simulation by n_steps LBM iterations without heap allocations.
    // Exits early if divergence is detected.
    virtual void step(std::size_t n_steps = 1) = 0;

    // Read-only zero-copy host views of minimal macroscopic fields.
    // velocity_z() returns an empty FieldView (data == nullptr, size() == 0) on 2D solvers (nz == 1).
    [[nodiscard]] virtual FieldView density() const noexcept = 0;
    [[nodiscard]] virtual FieldView velocity_x() const noexcept = 0;
    [[nodiscard]] virtual FieldView velocity_y() const noexcept = 0;
    [[nodiscard]] virtual FieldView velocity_z() const noexcept = 0;

    // Read-only native-device views of macroscopic fields (zero D2H copy on GPU).
    // On CPU, these match host views; on CUDA, data points directly to VRAM.
    // velocity_z_device() returns an empty FieldView (data == nullptr, size() == 0) on 2D solvers.
    [[nodiscard]] virtual FieldView density_device() const noexcept = 0;
    [[nodiscard]] virtual FieldView velocity_x_device() const noexcept = 0;
    [[nodiscard]] virtual FieldView velocity_y_device() const noexcept = 0;
    [[nodiscard]] virtual FieldView velocity_z_device() const noexcept = 0;

    // Compute hydrodynamic force on obstacle cells via the momentum-exchange method.
    // Non-const so implementations can flag divergence on non-finite values or use scratch buffers.
    [[nodiscard]] virtual ForceResult compute_forces() = 0;

    // Compute total 6-DoF hydrodynamic force and torque about (ref_x, ref_y, ref_z) across all solid cells.
    // On 2D solvers, fz = mx = my = 0.0 and only (fx, fy, mz) are populated.
    [[nodiscard]] virtual WrenchResult compute_wrench(
        double ref_x,
        double ref_y,
        double ref_z = 0.0) = 0;

    // Compute per-part 6-DoF wrenches grouped by non-zero uint8 mask label (1..255).
    // Returns active labels present in the current mask sorted by ascending body_id;
    // their sum matches compute_wrench(ref_x, ref_y, ref_z). Returns empty if diverged.
    [[nodiscard]] virtual std::vector<BodyWrenchResult> compute_body_wrenches(
        double ref_x,
        double ref_y,
        double ref_z = 0.0) = 0;

    // Advance total_steps iterations and aggregate obstacle forces every sample_stride steps
    // over the trailing sample_window (n_samples = sample_window / sample_stride, zero heap alloc).
    // Exits early on divergence and returns zeroed stats with diverged == true.
    [[nodiscard]] virtual ForceStats step_and_sample_forces(
        std::size_t total_steps,
        std::size_t sample_window,
        std::size_t sample_stride = 1) = 0;

    // Global diagnostics and solver metadata.
    [[nodiscard]] virtual double total_mass() const = 0;
    [[nodiscard]] virtual bool is_diverged() const noexcept = 0;
    [[nodiscard]] virtual std::size_t step_count() const noexcept = 0;
    [[nodiscard]] virtual const SolverConfig& config() const noexcept = 0;
    [[nodiscard]] virtual DeviceType device() const noexcept = 0;
    [[nodiscard]] virtual int device_id() const noexcept = 0;

    // Synchronize pending solver work for an external consumer stream (e.g., DLPack / PyTorch).
    // Uses a pure C++ integer handle to keep CUDA types strictly isolated inside src/core/cuda/:
    //   0  -> host-side synchronize (cudaStreamSynchronize)
    //   1  -> GPU-side event wait on CUDA legacy default stream (cudaStreamLegacy)
    //   2  -> GPU-side event wait on CUDA per-thread default stream (cudaStreamPerThread)
    //   >2 -> GPU-side event wait on raw cudaStream_t handle (zero host stall)
    // No-op on CPU.
    virtual void sync_for_external_stream(std::uintptr_t consumer_stream = 0) const = 0;
};

[[nodiscard]] std::vector<std::string_view> available_backends();

[[nodiscard]] std::unique_ptr<ISolver> create_solver(
    std::string_view backend,
    const SolverConfig& config);

} // namespace aero_rl
