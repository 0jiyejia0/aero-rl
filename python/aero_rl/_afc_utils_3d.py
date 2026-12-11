"""Internal 3D spherical synthetic-jet geometry and force-statistics helpers for 3D AFC."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from aero_rl._core import ForceStats

JetProfile3D = Literal["cosine", "uniform"]

# D3Q19 non-zero neighbor offsets (6 face + 12 edge directions; excludes 8 unused 3D corners).
_D3Q19_OFFSETS: tuple[tuple[int, int, int], ...] = (
    (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
    (0, 1, 1), (0, 1, -1), (0, -1, 1), (0, -1, -1),
    (1, 0, 1), (1, 0, -1), (-1, 0, 1), (-1, 0, -1),
    (1, 1, 0), (1, -1, 0), (-1, 1, 0), (-1, -1, 0),
)


@dataclass(frozen=True, slots=True)
class SyntheticJet3DSpec:
    """Precomputed 4-nozzle (+-y, +-z) spherical jet caps and unit discrete-ZNMF velocities."""

    pos_y_coords: NDArray[np.intp]
    neg_y_coords: NDArray[np.intp]
    pos_z_coords: NDArray[np.intp]
    neg_z_coords: NDArray[np.intp]
    flat_indices: NDArray[np.int64]
    ux_y_unit: NDArray[np.float32]
    uy_y_unit: NDArray[np.float32]
    uz_y_unit: NDArray[np.float32]
    ux_z_unit: NDArray[np.float32]
    uy_z_unit: NDArray[np.float32]
    uz_z_unit: NDArray[np.float32]


def _extract_d3q19_surface(mask: NDArray[np.uint8]) -> NDArray[np.bool_]:
    nz, ny, nx = mask.shape
    solid = mask != 0
    fluid = ~solid
    has_fluid_nb = np.zeros_like(solid)
    for dz, dy, dx in _D3Q19_OFFSETS:
        z_dst = slice(max(0, -dz), nz - max(0, dz))
        y_dst = slice(max(0, -dy), ny - max(0, dy))
        x_dst = slice(max(0, -dx), nx - max(0, dx))
        z_src = slice(max(0, dz), nz - max(0, -dz))
        y_src = slice(max(0, dy), ny - max(0, -dy))
        x_src = slice(max(0, dx), nx - max(0, -dx))
        has_fluid_nb[z_dst, y_dst, x_dst] |= fluid[z_src, y_src, x_src]
    return solid & has_fluid_nb


def _build_orthogonal_cap_pair(
    zs: NDArray[np.intp],
    ys: NDArray[np.intp],
    xs: NDArray[np.intp],
    normals: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    grid_shape: tuple[int, int, int],
    axis: Literal["y", "z"],
    half_rad: float,
    v_jet_max: float,
    jet_profile: JetProfile3D,
) -> tuple[
    NDArray[np.intp],
    NDArray[np.intp],
    NDArray[np.int64],
    NDArray[np.float32],
    NDArray[np.float32],
    NDArray[np.float32],
]:
    nz, ny, nx = grid_shape
    nxv, nyv, nzv = normals
    axis_val = nyv if axis == "y" else nzv
    cos_lim = np.cos(half_rad) - 1e-9

    p_sel = axis_val >= cos_lim
    m_sel = (-axis_val) >= cos_lim
    pz, py, px = zs[p_sel], ys[p_sel], xs[p_sel]
    pnx, pny, pnz = nxv[p_sel], nyv[p_sel], nzv[p_sel]
    mz, my, mx = zs[m_sel], ys[m_sel], xs[m_sel]

    if axis == "y":
        p_ord = np.lexsort((pz, py, px))
        m_ord = np.lexsort((mz, (ny - 1) - my, mx))
    else:
        p_ord = np.lexsort((pz, py, px))
        m_ord = np.lexsort(((nz - 1) - mz, my, mx))

    pz, py, px = pz[p_ord], py[p_ord], px[p_ord]
    pnx, pny, pnz = pnx[p_ord], pny[p_ord], pnz[p_ord]
    mz, my, mx = mz[m_ord], my[m_ord], mx[m_ord]

    if pz.size == 0:
        raise ValueError(f"No sphere surface jet cells found on +-{axis} cap; increase D or angle.")
    if axis == "y":
        mirrored = (
            pz.size == mz.size
            and np.array_equal(pz, mz)
            and np.array_equal(px, mx)
            and np.array_equal(my, (ny - 1) - py)
        )
    else:
        mirrored = (
            pz.size == mz.size
            and np.array_equal(py, my)
            and np.array_equal(px, mx)
            and np.array_equal(mz, (nz - 1) - pz)
        )
    if not mirrored:
        raise ValueError(f"Sphere +-{axis} jet caps must be exact vertical/spanwise mirrors.")

    ang = np.arccos(np.clip(pny if axis == "y" else pnz, -1.0, 1.0))
    weights = (
        np.cos(0.5 * np.pi * np.clip(ang / half_rad, 0.0, 1.0))
        if jet_profile == "cosine"
        else np.ones_like(ang)
    )
    spd = v_jet_max * weights
    ux_p = (spd * pnx).astype(np.float32)
    uy_p = (spd * pny).astype(np.float32)
    uz_p = (spd * pnz).astype(np.float32)

    # Mirror velocity cancels every opposite-cap D3Q19 link flux c_i . u_+ + c_i' . u_- == 0.
    if axis == "y":
        ux_m, uy_m, uz_m = (-ux_p).astype(np.float32), uy_p.copy(), (-uz_p).astype(np.float32)
    else:
        ux_m, uy_m, uz_m = (-ux_p).astype(np.float32), (-uy_p).astype(np.float32), uz_p.copy()

    pos_coords = np.column_stack((pz, py, px)).astype(np.intp)
    neg_coords = np.column_stack((mz, my, mx)).astype(np.intp)
    flat_pos = (pz * ny + py) * nx + px
    flat_neg = (mz * ny + my) * nx + mx
    flat_idx = np.concatenate((flat_pos, flat_neg)).astype(np.int64)
    return (
        pos_coords,
        neg_coords,
        flat_idx,
        np.concatenate((ux_p, ux_m)),
        np.concatenate((uy_p, uy_m)),
        np.concatenate((uz_p, uz_m)),
    )


def build_znmf_sphere_jets(
    mask: NDArray[np.uint8],
    cx: float,
    cy: float,
    cz: float,
    half_angle_deg: float,
    v_jet_max: float,
    jet_profile: JetProfile3D,
) -> SyntheticJet3DSpec:
    """Build 4 disjoint mirror-symmetric spherical jet caps (+-y, +-z) with exact 3D ZNMF."""
    if not (0.0 < half_angle_deg <= 44.0):
        raise ValueError(f"half_angle_deg must be in (0, 44], got {half_angle_deg}.")
    surface = _extract_d3q19_surface(mask)
    zs, ys, xs = np.nonzero(surface)
    dx = xs.astype(np.float64) - cx
    dy = ys.astype(np.float64) - cy
    dz = zs.astype(np.float64) - cz
    rad = np.maximum(np.sqrt(dx * dx + dy * dy + dz * dz), 1e-12)
    normals = (dx / rad, dy / rad, dz / rad)
    half_rad = np.deg2rad(half_angle_deg)

    pos_y, neg_y, idx_y, uxy, uyy, uzy = _build_orthogonal_cap_pair(
        zs, ys, xs, normals, mask.shape, "y", half_rad, v_jet_max, jet_profile
    )
    pos_z, neg_z, idx_z, uxz, uyz, uzz = _build_orthogonal_cap_pair(
        zs, ys, xs, normals, mask.shape, "z", half_rad, v_jet_max, jet_profile
    )
    if np.intersect1d(idx_y, idx_z).size > 0:
        raise ValueError("Sphere +-y and +-z jet caps overlap; reduce jet_half_angle_deg.")

    return SyntheticJet3DSpec(
        pos_y_coords=pos_y,
        neg_y_coords=neg_y,
        pos_z_coords=pos_z,
        neg_z_coords=neg_z,
        flat_indices=np.concatenate((idx_y, idx_z)),
        ux_y_unit=uxy,
        uy_y_unit=uyy,
        uz_y_unit=uzy,
        ux_z_unit=uxz,
        uy_z_unit=uyz,
        uz_z_unit=uzz,
    )


def merge_force_stats_3d(chunks: list[ForceStats]) -> tuple[float, float, float, float, float]:
    """Exactly combine per-chunk 3D ForceStats via parallel variance merging."""
    total_n = sum(c.sample_count for c in chunks)
    if total_n == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    fx_mean = sum(c.sample_count * c.fx_mean for c in chunks) / total_n
    fy_mean = sum(c.sample_count * c.fy_mean for c in chunks) / total_n
    fz_mean = sum(c.sample_count * c.fz_mean for c in chunks) / total_n
    fy_var = (
        sum(
            c.sample_count * (c.fy_rms * c.fy_rms + (c.fy_mean - fy_mean) ** 2)
            for c in chunks
        )
        / total_n
    )
    fz_var = (
        sum(
            c.sample_count * (c.fz_rms * c.fz_rms + (c.fz_mean - fz_mean) ** 2)
            for c in chunks
        )
        / total_n
    )
    return (
        float(fx_mean),
        float(fy_mean),
        float(fz_mean),
        float(np.sqrt(max(0.0, fy_var))),
        float(np.sqrt(max(0.0, fz_var))),
    )
