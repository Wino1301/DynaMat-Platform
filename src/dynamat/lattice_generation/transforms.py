"""Crystallographic transforms for lattice generation.

Provides basis-matrix construction, reciprocal-lattice computation,
hkl orientation rotation (Rodrigues), bounding-box helpers, and
center-crop utilities.  All functions are pure numpy — no internal
package dependencies.
"""

from itertools import product as _product
from typing import Optional, Tuple

import numpy as np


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

    Parameters
    ----------
    a, b, c : float
        Lattice parameters (any consistent unit — mm, voxels, etc.).
    beta_deg : float
        Angle between *a* and *c* axes in degrees.

    Returns
    -------
    np.ndarray, shape (3, 3)
    """
    beta = np.radians(beta_deg)
    return np.array([
        [a, 0.0, c * np.cos(beta)],
        [0.0, b, 0.0],
        [0.0, 0.0, c * np.sin(beta)],
    ])


def reciprocal_vectors(M: np.ndarray) -> np.ndarray:
    """Reciprocal lattice vectors from a direct basis matrix.

    Returns G such that ``G[:, i]`` is the i-th reciprocal vector.
    Standard crystallographic convention: ``G = 2*pi * inv(M).T``.
    """
    return 2.0 * np.pi * np.linalg.inv(M).T


def orientation_rotation(
    hkl: Tuple[int, int, int],
    M: np.ndarray,
) -> np.ndarray:
    """Rotation matrix aligning the (hkl) plane normal with Z=[0,0,1].

    Uses the Rodrigues rotation formula.  Degenerate cases (n already
    parallel or anti-parallel to Z) are handled explicitly.

    Parameters
    ----------
    hkl : (h, k, l)
        Miller indices of the target plane.
    M : np.ndarray (3, 3)
        Direct basis matrix (crystal_basis_matrix output).

    Returns
    -------
    np.ndarray, shape (3, 3)
        Rotation matrix R such that ``R @ n_hat ≈ [0, 0, 1]``.
    """
    G = reciprocal_vectors(M)
    h, k, l = hkl
    n = h * G[:, 0] + k * G[:, 1] + l * G[:, 2]
    norm = np.linalg.norm(n)
    if norm < 1e-12:
        raise ValueError(f"hkl={hkl} produces a zero-length normal vector.")
    n_hat = n / norm

    z_hat = np.array([0.0, 0.0, 1.0])
    dot = np.dot(n_hat, z_hat)

    if dot > 1.0 - 1e-10:
        return np.eye(3)
    if dot < -1.0 + 1e-10:
        return np.diag([1.0, -1.0, -1.0])

    # Rodrigues formula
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


def build_total_transform(
    cell_lengths_mm: Tuple[float, float, float],
    resolution: int,
    beta_deg: float = 90.0,
    orientation_hkl: Optional[Tuple[int, int, int]] = None,
) -> np.ndarray:
    """Compose crystal basis with optional hkl rotation.

    The voxel grid gives each unit cell ``resolution`` voxels per axis,
    regardless of ``cell_lengths_mm``.  Physical non-cubic scaling is
    handled by the per-axis ``voxel_to_mm`` in exporters.

    The returned M_total maps coordinates of the form
    ``(cell_index + frac_pos) * resolution`` to voxel positions.

    Parameters
    ----------
    cell_lengths_mm : (a, b, c)
        Physical cell dimensions (mm).  Used only to compute the
        orientation rotation via reciprocal lattice vectors.
    resolution : int
        Voxels per unit cell edge.
    beta_deg : float
        Monoclinic angle (degrees).
    orientation_hkl : (h, k, l) or None
        If given, the lattice is rotated so this plane normal aligns
        with Z.

    Returns
    -------
    np.ndarray, shape (3, 3)
        M_total that maps crystal-scaled coordinates to voxel indices.
    """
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
    resolution: int,
) -> Tuple[int, int, int]:
    """Determine how many cells to build per axis so the target region
    is fully covered after center-cropping.

    For orthogonal transforms (beta=90, no rotation) this returns
    ``ceil(n) + 1`` — the simple N+1 rule.  For highly skewed or
    rotated lattices the padding increases automatically so that the
    axis-aligned bounding box of the *target* region is fully contained
    within the built super-cell.

    Parameters
    ----------
    n_cells : (nx, ny, nz)
        Desired (possibly fractional) cell counts.
    M_total : (3, 3)
        Total transform matrix (voxel-scale).
    resolution : int
        Voxels per unit-cell edge.

    Returns
    -------
    (int, int, int)
        Number of cells to build in each crystal-axis direction.
    """
    target = np.array([round(c * resolution) for c in n_cells], dtype=float)
    M_inv = np.linalg.inv(M_total)

    # Map the 8 corners of the target *voxel box* back into crystal
    # fractional space to find the required extent per crystal axis.
    corners = np.array(list(_product(*[[0, t] for t in target])))
    fractional = (M_inv @ corners.T).T  # (8, 3)
    extent = fractional.max(axis=0) - fractional.min(axis=0)

    # Convert to cell counts, round up, then add 1 for safe margin.
    n_build = tuple(int(np.ceil(e / resolution)) + 1 for e in extent)
    return n_build


def compute_build_shape(
    M_total: np.ndarray,
    n_build: Tuple[int, int, int],
    resolution: int,
) -> Tuple[int, int, int]:
    """Axis-aligned bounding box of the transformed super-cell.

    Maps all 8 corners of the fractional super-cell through *M_total*
    and returns the enclosing integer grid dimensions.

    Parameters
    ----------
    M_total : (3, 3)
        Total transform (from build_total_transform).
    n_build : (nx, ny, nz)
        Number of cells to build per axis (from compute_n_build).
    resolution : int
        Voxels per unit-cell edge.

    Returns
    -------
    (int, int, int)
    """
    extents = np.array([n * resolution for n in n_build], dtype=float)
    corners = np.array(list(_product(*[[0, e] for e in extents])))
    transformed = (M_total @ corners.T).T  # (8, 3)
    lo = transformed.min(axis=0)
    hi = transformed.max(axis=0)
    shape = np.ceil(hi - lo).astype(int)
    return (int(shape[0]), int(shape[1]), int(shape[2]))


def compute_crop_slices(
    build_shape: Tuple[int, int, int],
    target_shape: Tuple[int, int, int],
) -> Tuple[slice, slice, slice]:
    """Center-crop slices from *build_shape* to *target_shape*.

    Replaces the duplicated ``_center_clip`` helpers in tpms.py and
    strut.py.
    """
    slices = []
    for b, t in zip(build_shape, target_shape):
        start = max(0, (b - t) // 2)
        slices.append(slice(start, start + t))
    return tuple(slices)
