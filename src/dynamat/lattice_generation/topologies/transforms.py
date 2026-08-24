"""
Crystallographic transforms supporting non-orthorhombic and rotated lattices.

Role
----
Pure-numpy helpers consumed by :class:`TPMSTopology` and
:class:`StrutTopology`: basis-matrix construction (monoclinic with
unique axis ``b``), reciprocal-lattice computation, Rodrigues-style
hkl plane-normal rotation, axis-aligned bounding box of a transformed
super-cell, and center-crop slices for trimming oversized build grids
back to the target voxel shape.

No internal package dependencies — the file is leaf-level and safe to
import from anywhere.

Per-axis resolution
-------------------
Since the rewrite to isotropic-voxel mode, ``resolution`` is always a
3-tuple ``(rx, ry, rz)`` of voxels-per-unit-cell-edge per axis.
Callers that still hold a scalar should normalise via
:func:`_as_res_tuple` (which accepts both forms).

Ontology Terms
--------------
None — pure mathematics. The inputs (``cell_lengths_mm``, ``beta_deg``,
``orientation_hkl``, ``origin_offset``) are bound to ontology
properties on :class:`LatticeConfig`, not here.

Related Modules
---------------
- :mod:`dynamat.lattice_generation.topologies.tpms` — primary consumer
- :mod:`dynamat.lattice_generation.topologies.strut` — primary consumer
- :mod:`dynamat.lattice_generation.voxelization.builder` — uses
  :func:`compute_crop_slices` to crop the bulk grid to
  ``config.lattice_region_voxels``
"""
from __future__ import annotations

from itertools import product as _product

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
    """
    Build the 3x3 matrix mapping fractional crystal coords to Cartesian.

    Uses the monoclinic convention with unique axis ``b``:

    * ``a`` lies along the X axis,
    * ``b`` lies along the Y axis,
    * ``c`` lies in the XZ plane, tilted by ``beta`` from ``a``.

    When ``beta_deg == 90`` the result reduces to ``diag(a, b, c)``
    (orthorhombic).

    Parameters
    ----------
    a, b, c : float
        Cell edge lengths along the three crystal axes.
    beta_deg : float, optional
        Monoclinic angle between ``a`` and ``c`` in degrees. Default 90.

    Returns
    -------
    np.ndarray, shape (3, 3)
        The direct-space basis matrix.
    """
    beta = np.radians(beta_deg)
    return np.array([
        [a, 0.0, c * np.cos(beta)],
        [0.0, b, 0.0],
        [0.0, 0.0, c * np.sin(beta)],
    ])


def reciprocal_vectors(M: np.ndarray) -> np.ndarray:
    """
    Compute the reciprocal lattice vectors from a direct basis matrix.

    Parameters
    ----------
    M : np.ndarray, shape (3, 3)
        Direct-space basis matrix from :func:`crystal_basis_matrix`.

    Returns
    -------
    np.ndarray, shape (3, 3)
        Columns are the reciprocal vectors ``b*``, scaled by ``2π``
        following the physics convention.
    """
    return 2.0 * np.pi * np.linalg.inv(M).T


def orientation_rotation(
    hkl: tuple[int, int, int],
    M: np.ndarray,
) -> np.ndarray:
    """
    Build the rotation matrix aligning the ``(hkl)`` plane normal with Z.

    Uses the Rodrigues formula on the cross product between the
    normalised plane normal and ``[0, 0, 1]``. Handles the parallel
    and antiparallel degenerate cases (``dot ≈ ±1``) without dividing
    by a vanishing ``sin(angle)``.

    Parameters
    ----------
    hkl : tuple[int, int, int]
        Miller indices of the target plane.
    M : np.ndarray, shape (3, 3)
        Direct-space basis matrix (used only to derive the reciprocal
        vectors).

    Returns
    -------
    np.ndarray, shape (3, 3)
        Rotation matrix that, when applied to the basis, maps the
        ``(hkl)`` plane normal onto ``[0, 0, 1]``.

    Raises
    ------
    ValueError
        If ``hkl`` produces a zero-length normal (``|n| <``
        :data:`_HKL_NORMAL_ZERO_TOLERANCE`).
    """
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


def _as_res_tuple(resolution) -> tuple[int, int, int]:
    """Normalize a resolution input to a 3-tuple of ints."""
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
    cell_lengths_mm: tuple[float, float, float],
    resolution: int | tuple[int, int, int],
    beta_deg: float = 90.0,
    orientation_hkl: tuple[int, int, int] | None = None,
) -> np.ndarray:
    """
    Compose the crystal basis with the optional hkl orientation rotation.

    The voxel grid gives each unit cell ``resolution[i]`` voxels along
    axis ``i`` — when the axes differ, voxels remain isotropic in
    physical mm because ``cell_lengths_mm[i] / resolution[i]`` is the
    same for every axis (by construction in :class:`LatticeConfig`).
    The returned matrix maps crystal-fractional coordinates scaled by
    ``resolution`` into voxel indices.

    Parameters
    ----------
    cell_lengths_mm : tuple[float, float, float]
        Physical cell dimensions (mm). Used only for the hkl rotation
        via the reciprocal lattice vectors.
    resolution : int or tuple[int, int, int]
        Voxels per unit cell edge, per axis (scalar broadcasts to all).
    beta_deg : float, optional
        Monoclinic angle in degrees. Default 90.
    orientation_hkl : tuple[int, int, int] or None, optional
        If given, the basis is rotated so this plane normal aligns
        with Z. Both ``None`` and ``(0, 0, 0)`` mean "no rotation" —
        they are aliases for the identity transform. The TTL always
        emits hkl as explicit integers (per the lattice-design always-
        emit policy), so the loader passes ``(0, 0, 0)`` for "no
        rotation"; treating it identically to ``None`` here avoids
        the zero-length-normal raise without forcing every caller to
        normalise before invoking.

    Returns
    -------
    np.ndarray, shape (3, 3)
        ``M_total`` mapping crystal-scaled coordinates to voxel indices.

    Notes
    -----
    The basis returned here is unit-norm — actual per-axis resolution
    scaling is applied externally at the ``extents`` / ``ijk`` /
    ``scale`` level inside the topology evaluators. Doing the scaling
    twice (here and again externally) would over-stretch the lattice;
    see the inline comment for the historical rationale.
    """
    _as_res_tuple(resolution)  # validate shape only; scaling is external

    # Unit-norm basis — resolution scaling is applied externally at the
    # `extents` / `ijk` / `scale` level so per-axis resolution composes
    # cleanly without doubling the scale factor.
    M_voxel = crystal_basis_matrix(1.0, 1.0, 1.0, beta_deg)

    if orientation_hkl is None or all(int(v) == 0 for v in orientation_hkl):
        return M_voxel

    a, b, c = cell_lengths_mm
    M_physical = crystal_basis_matrix(a, b, c, beta_deg)
    R = orientation_rotation(orientation_hkl, M_physical)
    return R @ M_voxel


def compute_n_build(
    n_cells: tuple[float, float, float],
    M_total: np.ndarray,
    resolution: int | tuple[int, int, int],
    origin_offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
    *,
    pad_for_offset: bool = True,
) -> tuple[int, int, int]:
    """
    Determine how many cells to build per axis to cover the target region.

    The transformed super-cell may not be axis-aligned (shear, hkl
    rotation), so the build region is chosen large enough that the
    target voxel box fits entirely inside after center-cropping.

    Parameters
    ----------
    n_cells : tuple[float, float, float]
        Target cell count per axis.
    M_total : np.ndarray, shape (3, 3)
        Total transform from :func:`build_total_transform`.
    resolution : int or tuple[int, int, int]
        Voxels per unit cell edge.
    origin_offset : tuple[float, float, float], optional
        Fractional-cell shift in ``[0, 1)``. An extra cell is added
        per axis whose offset is non-zero to prevent edge clipping
        during the lattice evaluation.
    pad_for_offset : bool, keyword-only, optional
        Whether to add the per-axis extra build cell when
        ``origin_offset`` is non-zero. Default True (correct for strut
        topologies, whose discrete nodes would clip at the grid edge
        once shifted). TPMS callers pass ``False``: their field is
        periodic so nothing clips, and the extra cell would shift the
        center-crop window by half a cell — biasing every requested
        offset by +0.5 cell and silently cancelling a 0.5-cell shift
        to a full period (invisible). The offset itself is applied in
        the field coordinate regardless; this flag only governs the
        build-region padding.

    Returns
    -------
    tuple[int, int, int]
        Cell counts to tile in the build grid (before crop).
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
    extra = tuple(
        1 if (pad_for_offset and o > 0.0) else 0 for o in origin_offset
    )
    n_build = tuple(
        int(np.ceil(e / r)) + 1 + ex
        for e, r, ex in zip(extent, res_per_axis, extra)
    )
    return n_build


def compute_build_shape(
    M_total: np.ndarray,
    n_build: tuple[int, int, int],
    resolution: int | tuple[int, int, int],
) -> tuple[int, int, int]:
    """
    Axis-aligned bounding box (in voxels) of the transformed super-cell.

    Parameters
    ----------
    M_total : np.ndarray, shape (3, 3)
        Total transform from :func:`build_total_transform`.
    n_build : tuple[int, int, int]
        Build-region cell counts from :func:`compute_n_build`.
    resolution : int or tuple[int, int, int]
        Voxels per unit cell edge.

    Returns
    -------
    tuple[int, int, int]
        Voxel-space bounding box of the transformed super-cell
        ``(nx, ny, nz)`` — used to size the build grid.
    """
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
    build_shape: tuple[int, int, int],
    target_shape: tuple[int, int, int],
) -> tuple[slice, slice, slice]:
    """
    Build center-crop slices from ``build_shape`` down to ``target_shape``.

    Used to trim the oversized transformed super-cell back to the
    requested voxel grid after the lattice has been evaluated. Slices
    are clipped to ``start >= 0`` so a build grid smaller than the
    target (rare, but possible with degenerate transforms) safely
    returns the full available range.

    Parameters
    ----------
    build_shape : tuple[int, int, int]
        Current grid shape (typically larger than target).
    target_shape : tuple[int, int, int]
        Desired final shape.

    Returns
    -------
    tuple[slice, slice, slice]
        Slices suitable for ``grid[s[0], s[1], s[2]]`` indexing.
    """
    slices = []
    for b, t in zip(build_shape, target_shape):
        start = max(0, (b - t) // 2)
        slices.append(slice(start, start + t))
    return tuple(slices)
