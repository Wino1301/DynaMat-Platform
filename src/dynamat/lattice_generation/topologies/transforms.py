"""Crystallographic transforms for lattice generation.

Provides basis-matrix construction, reciprocal-lattice computation,
hkl orientation rotation (Rodrigues), bounding-box helpers, and
center-crop utilities.  All functions are pure numpy — no internal
package dependencies.

Per-axis resolution
-------------------
Since the rewrite to isotropic-voxel mode, ``resolution`` is always a
3-tuple ``(rx, ry, rz)`` of voxels-per-unit-cell-edge per axis. Callers
that still have a scalar should pass ``(r, r, r)``.
"""

from itertools import product as _product
from typing import Optional, Sequence, Tuple

import numpy as np

#: Threshold below which an hkl-derived plane normal is treated as
#: zero (degenerate input). Catches numerical noise from
#: ``reciprocal_vectors`` for ill-conditioned hkl triples.
_HKL_NORMAL_ZERO_TOLERANCE: float = 1e-12

#: Threshold for the parallel / antiparallel branches of the rotation
#: construction in :func:`orientation_rotation`. Avoids dividing by a
#: vanishing ``sin(angle)`` when the plane normal is nearly aligned
#: with Z.
_ROTATION_DEGENERACY_TOLERANCE: float = 1e-10


def crystal_basis_matrix(
    a: float,
    b: float,
    c: float,
    beta_deg: float = 90.0,
) -> np.ndarray:
    """3x3 matrix mapping fractional crystal coords to Cartesian.

    Convention (monoclinic, unique axis b):
        - a along X
        - b along Y
        - c in the XZ plane, tilted by beta from a

    When beta=90 the result is diag(a, b, c).
    """
    beta = np.radians(beta_deg)
    return np.array([
        [a, 0.0, c * np.cos(beta)],
        [0.0, b, 0.0],
        [0.0, 0.0, c * np.sin(beta)],
    ])


def reciprocal_vectors(M: np.ndarray) -> np.ndarray:
    """Reciprocal lattice vectors from a direct basis matrix."""
    return 2.0 * np.pi * np.linalg.inv(M).T


def orientation_rotation(
    hkl: Tuple[int, int, int],
    M: np.ndarray,
) -> np.ndarray:
    """Rotation matrix aligning the (hkl) plane normal with Z=[0,0,1]."""
    G = reciprocal_vectors(M)
    h, k, l = hkl
    n = h * G[:, 0] + k * G[:, 1] + l * G[:, 2]
    norm = np.linalg.norm(n)
    if norm < _HKL_NORMAL_ZERO_TOLERANCE:
        raise ValueError(f"hkl={hkl} produces a zero-length normal vector.")
    n_hat = n / norm

    z_hat = np.array([0.0, 0.0, 1.0])
    dot = np.dot(n_hat, z_hat)

    if dot > 1.0 - _ROTATION_DEGENERACY_TOLERANCE:
        return np.eye(3)
    if dot < -1.0 + _ROTATION_DEGENERACY_TOLERANCE:
        return np.diag([1.0, -1.0, -1.0])

    axis = np.cross(n_hat, z_hat)
    axis /= np.linalg.norm(axis)
    cos_a = dot
    sin_a = np.sqrt(1.0 - cos_a * cos_a)

    K = np.array([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ])
    return np.eye(3) + sin_a * K + (1.0 - cos_a) * (K @ K)


def _as_res_tuple(resolution) -> Tuple[int, int, int]:
    """Normalize resolution to a 3-tuple of ints."""
    if isinstance(resolution, (int, np.integer)):
        r = int(resolution)
        return (r, r, r)
    if isinstance(resolution, (tuple, list, np.ndarray)):
        if len(resolution) != 3:
            raise ValueError(f"resolution must have 3 elements, got {len(resolution)}")
        return (int(resolution[0]), int(resolution[1]), int(resolution[2]))
    raise TypeError(
        f"resolution must be int or 3-tuple, got {type(resolution).__name__}"
    )


def build_total_transform(
    cell_lengths_mm: Tuple[float, float, float],
    resolution,
    beta_deg: float = 90.0,
    orientation_hkl: Optional[Tuple[int, int, int]] = None,
) -> np.ndarray:
    """Compose crystal basis with optional hkl rotation.

    The voxel grid gives each unit cell ``resolution[i]`` voxels along
    axis ``i`` — when the axes differ, voxels remain isotropic in
    physical mm because ``cell_lengths_mm[i] / resolution[i]`` is the
    same for every axis (by construction in LatticeConfig).

    The returned M_total maps crystal-fractional coordinates scaled by
    ``resolution`` into voxel indices.

    Parameters
    ----------
    cell_lengths_mm : (a, b, c)
        Physical cell dimensions (mm). Used only for the hkl rotation
        via reciprocal lattice vectors.
    resolution : int or (rx, ry, rz)
        Voxels per unit cell edge, per axis (scalar broadcasts to all).
    beta_deg : float
        Monoclinic angle (degrees).
    orientation_hkl : (h, k, l) or None
        If given, rotate so this plane normal aligns with Z.

    Returns
    -------
    np.ndarray, shape (3, 3)
        M_total that maps crystal-scaled coordinates to voxel indices.
    """
    _as_res_tuple(resolution)  # validate shape only; scaling is external

    # Unit-norm basis — resolution scaling is applied externally at the
    # `extents` / `ijk` / `scale` level so per-axis resolution composes
    # cleanly without doubling the scale factor.
    M_voxel = crystal_basis_matrix(1.0, 1.0, 1.0, beta_deg)

    if orientation_hkl is None:
        return M_voxel

    a, b, c = cell_lengths_mm
    M_physical = crystal_basis_matrix(a, b, c, beta_deg)
    R = orientation_rotation(orientation_hkl, M_physical)
    return R @ M_voxel


def compute_n_build(
    n_cells: Tuple[float, float, float],
    M_total: np.ndarray,
    resolution,
    origin_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Tuple[int, int, int]:
    """Determine how many cells to build per axis so the target region
    is fully covered after center-cropping.

    ``origin_offset`` (fractional cell units in [0, 1)) shifts the lattice
    within the build grid; an extra cell is added per axis when the
    offset on that axis is non-zero to prevent edge clipping.
    """
    rx, ry, rz = _as_res_tuple(resolution)
    target = np.array(
        [round(n_cells[0] * rx), round(n_cells[1] * ry), round(n_cells[2] * rz)],
        dtype=float,
    )
    M_inv = np.linalg.inv(M_total)

    corners = np.array(list(_product(*[[0, t] for t in target])))
    fractional = (M_inv @ corners.T).T
    extent = fractional.max(axis=0) - fractional.min(axis=0)

    # extent is in crystal-fractional-units-times-resolution (i.e. voxels
    # along each crystal axis). Divide by that axis's resolution to get
    # cell counts, round up, add 1 for shear safety, and one more per
    # axis whose origin_offset shifts the lattice (prevents clipping).
    res_per_axis = np.array([rx, ry, rz], dtype=float)
    extra = tuple(1 if o > 0.0 else 0 for o in origin_offset)
    n_build = tuple(
        int(np.ceil(e / r)) + 1 + ex
        for e, r, ex in zip(extent, res_per_axis, extra)
    )
    return n_build


def compute_build_shape(
    M_total: np.ndarray,
    n_build: Tuple[int, int, int],
    resolution,
) -> Tuple[int, int, int]:
    """Axis-aligned bounding box of the transformed super-cell."""
    rx, ry, rz = _as_res_tuple(resolution)
    extents = np.array(
        [n_build[0] * rx, n_build[1] * ry, n_build[2] * rz],
        dtype=float,
    )
    corners = np.array(list(_product(*[[0, e] for e in extents])))
    transformed = (M_total @ corners.T).T
    lo = transformed.min(axis=0)
    hi = transformed.max(axis=0)
    shape = np.ceil(hi - lo).astype(int)
    return (int(shape[0]), int(shape[1]), int(shape[2]))


def compute_crop_slices(
    build_shape: Tuple[int, int, int],
    target_shape: Tuple[int, int, int],
) -> Tuple[slice, slice, slice]:
    """Center-crop slices from *build_shape* to *target_shape*."""
    slices = []
    for b, t in zip(build_shape, target_shape):
        start = max(0, (b - t) // 2)
        slices.append(slice(start, start + t))
    return tuple(slices)
