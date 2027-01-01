"""aero-rl: Lightweight C++23 / Python 2D & 3D LBM CFD environment for Reinforcement Learning."""

from aero_rl._core import (
    BodyWrenchResult,
    BoundaryCondition,
    CollisionModel,
    DeviceFieldView,
    DeviceType,
    ForceResult,
    ForceStats,
    IBatchedSolver,
    ISolver,
    OutletModel,
    SolverConfig,
    SubgridModel,
    WrenchResult,
    available_backends,
    create_batched_solver,
    create_solver,
)
from aero_rl.airfoil_stall_afc_env import AirfoilStallAFCEnv
from aero_rl.cst import (
    CSTAirfoilParams,
    CSTSurface,
    cst_airfoil_mask,
    cst_curved_links,
    cst_surface_coords,
    fit_naca4_to_cst,
)
from aero_rl.curved_boundary import (
    box_channel_curved_links,
    cylinder_curved_links,
    mesh_curved_links,
    naca4_curved_links,
    sphere_curved_links,
    wing3d_curved_links,
)
from aero_rl.cylinder_afc_env import CylinderAFCEnv
from aero_rl.env import AirfoilOptEnv
from aero_rl.ffd_3d import (
    FFDLattice3D,
    FFDParameterization,
    make_fastback_body_meshes,
)
from aero_rl.geometry import (
    AirfoilParams,
    SplitterParams,
    cylinder_mask,
    cylinder_splitter_mask,
    naca4_mask,
)
from aero_rl.geometry_3d import Wing3DParams, sphere_mask, wing3d_mask
from aero_rl.io_vtk import export_solver_vti, export_vti, export_vtp
from aero_rl.mesh_3d import (
    TriangleMesh,
    TunnelPlacement,
    load_stl,
    place_mesh_in_tunnel,
    sample_surface_cp,
    save_stl_binary,
    voxelize_assembly,
    voxelize_mesh,
)
from aero_rl.probes import (
    ProbeArray,
    ProbeHistoryBuffer,
    airfoil_surface_probes,
    airfoil_wake_probes,
    cylinder_surface_probes,
    cylinder_wake_probes,
)
from aero_rl.probes_3d import ProbeArray3D, sphere_wake_probes
from aero_rl.registry import REGISTERED_ENV_IDS, list_registered_envs, register_envs
from aero_rl.render import compute_vorticity, render_afc_frame, render_flow_frame, save_gif
from aero_rl.render_3d import (
    compute_slice_speed_xz,
    compute_slice_vorticity_xy,
    compute_slice_vorticity_yz,
    render_3d_comparison_frame,
    render_3d_triview_frame,
)
from aero_rl.sphere3d_afc_env import Sphere3DAFCEnv
from aero_rl.stl_opt_env import STLShapeOptEnv
from aero_rl.vec_airfoil_stall_afc_env import VectorizedAirfoilStallAFCEnv
from aero_rl.vec_cylinder_afc_env import VectorizedCylinderAFCEnv
from aero_rl.wake_env import WakeControlEnv
from aero_rl.wing3d_env import Wing3DOptEnv

__version__ = "1.0.0"

register_envs()

__all__ = [
    "AirfoilOptEnv",
    "AirfoilParams",
    "AirfoilStallAFCEnv",
    "BodyWrenchResult",
    "BoundaryCondition",
    "CSTAirfoilParams",
    "CSTSurface",
    "CollisionModel",
    "CylinderAFCEnv",
    "DeviceFieldView",
    "DeviceType",
    "FFDLattice3D",
    "FFDParameterization",
    "ForceResult",
    "ForceStats",
    "IBatchedSolver",
    "ISolver",
    "OutletModel",
    "ProbeArray",
    "ProbeArray3D",
    "ProbeHistoryBuffer",
    "REGISTERED_ENV_IDS",
    "STLShapeOptEnv",
    "SolverConfig",
    "Sphere3DAFCEnv",
    "SplitterParams",
    "SubgridModel",
    "TriangleMesh",
    "TunnelPlacement",
    "VectorizedAirfoilStallAFCEnv",
    "VectorizedCylinderAFCEnv",
    "WakeControlEnv",
    "Wing3DOptEnv",
    "Wing3DParams",
    "WrenchResult",
    "__version__",
    "airfoil_surface_probes",
    "airfoil_wake_probes",
    "available_backends",
    "box_channel_curved_links",
    "compute_slice_speed_xz",
    "compute_slice_vorticity_xy",
    "compute_slice_vorticity_yz",
    "compute_vorticity",
    "create_batched_solver",
    "create_solver",
    "cst_airfoil_mask",
    "cst_curved_links",
    "cst_surface_coords",
    "cylinder_curved_links",
    "cylinder_mask",
    "cylinder_splitter_mask",
    "cylinder_surface_probes",
    "cylinder_wake_probes",
    "export_solver_vti",
    "export_vti",
    "export_vtp",
    "fit_naca4_to_cst",
    "list_registered_envs",
    "load_stl",
    "make_fastback_body_meshes",
    "mesh_curved_links",
    "naca4_curved_links",
    "naca4_mask",
    "place_mesh_in_tunnel",
    "register_envs",
    "render_3d_comparison_frame",
    "render_3d_triview_frame",
    "render_afc_frame",
    "render_flow_frame",
    "sample_surface_cp",
    "save_gif",
    "save_stl_binary",
    "sphere_curved_links",
    "sphere_mask",
    "sphere_wake_probes",
    "voxelize_assembly",
    "voxelize_mesh",
    "wing3d_curved_links",
    "wing3d_mask",
]
