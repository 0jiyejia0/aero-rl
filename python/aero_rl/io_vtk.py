"""Zero-dependency standard VTK XML (.vti ImageData & .vtp PolyData) exporters for ParaView.

Writes Little-Endian inline Base64 binary DataArrays with UInt32 byte-length headers using only
Python stdlib + NumPy. Compatible with ParaView, VisIt, and PyVista (pyvista.read()).
"""

from __future__ import annotations

import base64
import struct
from collections.abc import Mapping, Sequence
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
from numpy.typing import ArrayLike, NDArray

from aero_rl._core import ISolver
from aero_rl.mesh_3d import TriangleMesh

_MAX_UINT32 = (1 << 32) - 1


def _vtk_type_and_dtype(arr: NDArray[np.generic]) -> tuple[str, np.dtype[np.generic]]:
    dt = arr.dtype
    if dt == np.uint8 or dt == np.bool_:
        return "UInt8", np.dtype("<u1")
    if dt == np.int32:
        return "Int32", np.dtype("<i4")
    if dt == np.int64:
        return "Int64", np.dtype("<i8")
    if dt == np.float64:
        return "Float64", np.dtype("<f8")
    return "Float32", np.dtype("<f4")


def _encode_data_array(
    name: str,
    array: ArrayLike,
    *,
    num_components: int = 1,
    force_vtk_type: tuple[str, np.dtype[np.generic]] | None = None,
) -> str:
    arr = np.asarray(array)
    vtk_type, le_dtype = (
        _vtk_type_and_dtype(arr) if force_vtk_type is None else force_vtk_type
    )
    raw = np.ascontiguousarray(arr, dtype=le_dtype).tobytes()
    if len(raw) > _MAX_UINT32:
        raise ValueError(
            f"DataArray '{name}' exceeds UInt32 binary block limit ({len(raw)} bytes)."
        )
    payload = base64.b64encode(struct.pack("<I", len(raw)) + raw).decode("ascii")
    safe_name = escape(name, {'"': "&quot;"})
    comp_attr = f' NumberOfComponents="{num_components}"' if num_components != 1 else ""
    return (
        f'<DataArray type="{vtk_type}" Name="{safe_name}"{comp_attr} '
        f'format="binary">{payload}</DataArray>'
    )


def _normalize_scalar(arr: ArrayLike, name: str) -> NDArray[np.generic]:
    a = np.asarray(arr)
    if a.ndim == 2:
        a = a[None, :, :]
    elif a.ndim != 3:
        raise ValueError(f"Scalar '{name}' must be 2D (ny, nx) or 3D (nz, ny, nx), got {a.shape}.")
    return a


def _normalize_vector(
    vec: Sequence[ArrayLike] | ArrayLike, name: str
) -> NDArray[np.float32]:
    if isinstance(vec, Sequence) and not isinstance(vec, np.ndarray):
        if len(vec) not in (2, 3):
            raise ValueError(f"Vector '{name}' must have 2 or 3 components, got {len(vec)}.")
        comps = [_normalize_scalar(c, f"{name}[{i}]") for i, c in enumerate(vec)]
        shape0 = comps[0].shape
        if any(c.shape != shape0 for c in comps[1:]):
            shapes = [c.shape for c in comps]
            raise ValueError(f"Vector '{name}' component shapes mismatch: {shapes}.")
        if len(comps) == 2:
            comps.append(np.zeros(shape0, dtype=np.float32))
        return np.ascontiguousarray(np.stack(comps, axis=-1), dtype="<f4")

    arr = np.asarray(vec)
    if arr.ndim == 3 and arr.shape[-1] in (2, 3):
        arr = arr[None, :, :, :]
    elif arr.ndim != 4 or arr.shape[-1] != 3:
        raise ValueError(
            f"Vector '{name}' must have shape (ny, nx, 2|3) or (nz, ny, nx, 3), got {arr.shape}."
        )
    if arr.shape[-1] == 2:
        zeros = np.zeros((*arr.shape[:-1], 1), dtype=np.float32)
        arr = np.concatenate([arr.astype(np.float32, copy=False), zeros], axis=-1)
    return np.ascontiguousarray(arr, dtype="<f4")


def _validate_triple(vals: tuple[float, float, float], name: str, positive: bool) -> str:
    if len(vals) != 3 or not all(np.isfinite(v) for v in vals):
        raise ValueError(f"{name} must be 3 finite numbers, got {vals}.")
    if positive and any(v <= 0.0 for v in vals):
        raise ValueError(f"{name} must be strictly positive, got {vals}.")
    return f"{vals[0]:.9g} {vals[1]:.9g} {vals[2]:.9g}"


def export_vti(
    path: str | Path,
    *,
    scalars: Mapping[str, ArrayLike] | None = None,
    vectors: Mapping[str, Sequence[ArrayLike] | ArrayLike] | None = None,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Path:
    """Export 2D (ny, nx) or 3D (nz, ny, nx) structured grid fields to VTK XML ImageData (.vti)."""
    if not scalars and not vectors:
        raise ValueError("export_vti requires at least one entry in scalars or vectors.")
    spacing_str = _validate_triple(spacing, "spacing", positive=True)
    origin_str = _validate_triple(origin, "origin", positive=False)

    norm_scalars: dict[str, NDArray[np.generic]] = {}
    norm_vectors: dict[str, NDArray[np.float32]] = {}
    grid_shape: tuple[int, int, int] | None = None

    for name, arr in (scalars or {}).items():
        a = _normalize_scalar(arr, name)
        if grid_shape is None:
            grid_shape = (int(a.shape[0]), int(a.shape[1]), int(a.shape[2]))
        elif a.shape != grid_shape:
            raise ValueError(f"Scalar '{name}' shape {a.shape} does not match {grid_shape}.")
        norm_scalars[name] = a

    for name, vec in (vectors or {}).items():
        v = _normalize_vector(vec, name)
        v_shape = (int(v.shape[0]), int(v.shape[1]), int(v.shape[2]))
        if grid_shape is None:
            grid_shape = v_shape
        elif v_shape != grid_shape:
            raise ValueError(f"Vector '{name}' shape {v_shape} does not match {grid_shape}.")
        norm_vectors[name] = v

    assert grid_shape is not None
    nz, ny, nx = grid_shape
    extent = f"0 {nx - 1} 0 {ny - 1} 0 {nz - 1}"
    attrs: list[str] = []
    if norm_scalars:
        attrs.append(f'Scalars="{escape(next(iter(norm_scalars)), {chr(34): "&quot;"})}"')
    if norm_vectors:
        attrs.append(f'Vectors="{escape(next(iter(norm_vectors)), {chr(34): "&quot;"})}"')
    pd_attrs = (" " + " ".join(attrs)) if attrs else ""

    # C-contiguous (nz, ny, nx) flattens with x fastest, matching VTK ImageData PointData order.
    blocks = [
        '<?xml version="1.0"?>',
        '<VTKFile type="ImageData" version="0.1" byte_order="LittleEndian" header_type="UInt32">',
        f'  <ImageData WholeExtent="{extent}" Origin="{origin_str}" Spacing="{spacing_str}">',
        f'    <Piece Extent="{extent}">',
        f"      <PointData{pd_attrs}>",
    ]
    for name, arr in norm_scalars.items():
        blocks.append("        " + _encode_data_array(name, arr))
    for name, vec in norm_vectors.items():
        blocks.append(
            "        "
            + _encode_data_array(
                name, vec, num_components=3, force_vtk_type=("Float32", np.dtype("<f4"))
            )
        )
    blocks.extend(
        ["      </PointData>", "      <CellData/>", "    </Piece>", "  </ImageData>", "</VTKFile>"]
    )

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(blocks) + "\n", encoding="utf-8")
    return out_path


def _compute_3d_vorticity_and_q(
    ux: NDArray[np.float32], uy: NDArray[np.float32], uz: NDArray[np.float32]
) -> dict[str, NDArray[np.float32]]:
    dux_dz, dux_dy, dux_dx = np.gradient(ux)
    duy_dz, duy_dy, duy_dx = np.gradient(uy)
    duz_dz, duz_dy, duz_dx = np.gradient(uz)

    s_xy, s_xz, s_yz = 0.5 * (dux_dy + duy_dx), 0.5 * (dux_dz + duz_dx), 0.5 * (duy_dz + duz_dy)
    o_xy, o_xz, o_yz = 0.5 * (dux_dy - duy_dx), 0.5 * (dux_dz - duz_dx), 0.5 * (duy_dz - duz_dy)
    s_sq = dux_dx**2 + duy_dy**2 + duz_dz**2 + 2.0 * (s_xy**2 + s_xz**2 + s_yz**2)
    o_sq = 2.0 * (o_xy**2 + o_xz**2 + o_yz**2)
    return {
        "omega_x": np.ascontiguousarray(duz_dy - duy_dz, dtype=np.float32),
        "omega_y": np.ascontiguousarray(dux_dz - duz_dx, dtype=np.float32),
        "omega_z": np.ascontiguousarray(duy_dx - dux_dy, dtype=np.float32),
        "q_criterion": np.ascontiguousarray(0.5 * (o_sq - s_sq), dtype=np.float32),
    }


def export_solver_vti(
    path: str | Path,
    solver: ISolver,
    *,
    mask: NDArray[np.uint8] | None = None,
    include_cp: bool = True,
    include_vorticity: bool = False,
) -> Path:
    """Convenience wrapper exporting a 2D or 3D ISolver state directly to ParaView .vti."""
    cfg = solver.config()
    rho = solver.density()
    ux = solver.velocity_x()
    uy = solver.velocity_y()
    scalars: dict[str, NDArray[np.generic]] = {"rho": rho}

    if include_cp and cfg.u_inlet > 0.0:
        q_inf = 0.5 * float(cfg.rho0) * float(cfg.u_inlet) ** 2
        scalars["cp"] = ((rho - np.float32(cfg.rho0)) / np.float32(3.0 * q_inf)).astype(np.float32)

    if mask is not None:
        m = np.asarray(mask, dtype=np.uint8)
        if m.shape != rho.shape:
            raise ValueError(f"mask shape {m.shape} does not match solver field shape {rho.shape}.")
        scalars["mask"] = m

    if cfg.nz == 1:
        vectors = {"velocity": (ux, uy)}
        if include_vorticity:
            duy_dx = np.gradient(uy, axis=1)
            dux_dy = np.gradient(ux, axis=0)
            scalars["omega_z"] = np.ascontiguousarray(duy_dx - dux_dy, dtype=np.float32)
    else:
        uz = solver.velocity_z()
        vectors = {"velocity": (ux, uy, uz)}
        if include_vorticity:
            scalars.update(_compute_3d_vorticity_and_q(ux, uy, uz))

    return export_vti(path, scalars=scalars, vectors=vectors)


def export_vtp(
    path: str | Path,
    mesh: TriangleMesh,
    *,
    cell_scalars: Mapping[str, ArrayLike] | None = None,
    point_scalars: Mapping[str, ArrayLike] | None = None,
) -> Path:
    """Export a TriangleMesh and surface scalars (e.g. Cp, body_id) to VTK PolyData (.vtp)."""
    n_tris = mesh.n_triangles
    n_pts = 3 * n_tris
    pts = np.ascontiguousarray(mesh.vertices.reshape(n_pts, 3), dtype="<f4")
    conn = np.arange(n_pts, dtype="<i4")
    offsets = np.arange(3, n_pts + 1, 3, dtype="<i4")

    pd_lines: list[str] = []
    for name, raw in (point_scalars or {}).items():
        arr = np.asarray(raw)
        if arr.shape == (n_tris, 3):
            arr = arr.reshape(n_pts)
        elif arr.shape != (n_pts,):
            raise ValueError(
                f"Point scalar '{name}' expects shape ({n_pts},) or ({n_tris}, 3), got {arr.shape}."
            )
        pd_lines.append("        " + _encode_data_array(name, arr))

    cd_lines: list[str] = []
    for name, raw in (cell_scalars or {}).items():
        arr = np.asarray(raw)
        if arr.shape != (n_tris,):
            raise ValueError(f"Cell scalar '{name}' must have shape ({n_tris},), got {arr.shape}.")
        cd_lines.append("        " + _encode_data_array(name, arr))

    blocks = [
        '<?xml version="1.0"?>',
        '<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian" header_type="UInt32">',
        "  <PolyData>",
        f'    <Piece NumberOfPoints="{n_pts}" NumberOfVerts="0" NumberOfLines="0"'
        f' NumberOfStrips="0" NumberOfPolys="{n_tris}">',
    ]
    if pd_lines:
        first_p = escape(next(iter(point_scalars or {})), {'"': "&quot;"})
        blocks.append(f'      <PointData Scalars="{first_p}">')
        blocks.extend(pd_lines)
        blocks.append("      </PointData>")
    else:
        blocks.append("      <PointData/>")

    if cd_lines:
        first_c = escape(next(iter(cell_scalars or {})), {'"': "&quot;"})
        blocks.append(f'      <CellData Scalars="{first_c}">')
        blocks.extend(cd_lines)
        blocks.append("      </CellData>")
    else:
        blocks.append("      <CellData/>")

    blocks.extend(
        [
            "      <Points>",
            "        "
            + _encode_data_array(
                "Points", pts, num_components=3, force_vtk_type=("Float32", np.dtype("<f4"))
            ),
            "      </Points>",
            "      <Polys>",
            "        "
            + _encode_data_array("connectivity", conn, force_vtk_type=("Int32", np.dtype("<i4"))),
            "        "
            + _encode_data_array("offsets", offsets, force_vtk_type=("Int32", np.dtype("<i4"))),
            "      </Polys>",
            "    </Piece>",
            "  </PolyData>",
            "</VTKFile>",
        ]
    )

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(blocks) + "\n", encoding="utf-8")
    return out_path
