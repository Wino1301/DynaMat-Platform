"""
TPMS (Triply Periodic Minimal Surface) topology.

Role
----
Concrete :class:`TopologyBase` implementation that evaluates an
implicit-surface formula at every voxel of the build grid, producing a
continuous scalar field. ``LatticeConfig.thickness`` controls where
the iso-surface lies, partitioning the field into phase 1 / phase 2 /
void (the latter only as the thin equality slice).

Four surfaces are supported: ``gyroid`` (Schoen's), ``schwarz_p`` (P
surface), ``bcc`` and ``fcc`` (sphere-packing approximations). Each is
a fixed module-level function in :data:`SURFACES`; ``TPMSTopology``
stores a reference at construction.

Supports non-cubic cells, monoclinic shear, hkl plane orientation, and
fractional origin offsets via an inverse-transform evaluation strategy:
the build grid is over-sized through the transformed super-cell box,
voxel indices are mapped back to crystal-fractional coordinates, the
TPMS function is sampled, and the result is center-cropped to the
target voxel shape.

Per-axis resolution
-------------------
``resolution`` may be an ``int`` or a 3-tuple; internally normalised
to ``(rx, ry, rz)`` so voxels stay isotropic in physical mm when
``cell_lengths_mm`` are anisotropic.

Ontology Terms
--------------
pending — module-level ontology-schema pass scheduled. Surface names
will likely become ``dyn:LatticeTopology`` individuals (gyroid,
schwarz_p, bcc, fcc).

Related Modules
---------------
- :mod:`dynamat.lattice_generation.topologies.base` — owns
  :class:`TopologyBase`, :data:`ResolutionLike`,
  :func:`_unpack_topology_config`
- :mod:`dynamat.lattice_generation.topologies.transforms` — crystal
  basis + crop helpers consumed in :meth:`TPMSTopology.evaluate`
- :mod:`dynamat.lattice_generation.config.lattice` — ``thickness``,
  ``beta_deg``, ``orientation_hkl``, ``origin_offset_frac`` source
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import numpy as np

from dynamat.lattice_generation.topologies.base import (
    ResolutionLike,
    TopologyBase,
    _unpack_topology_config,
)
from dynamat.lattice_generation.topologies.transforms import (
    _as_res_tuple,
    build_total_transform,
    compute_build_shape,
    compute_crop_slices,
    compute_n_build,
)

if TYPE_CHECKING:
    from dynamat.lattice_generation.config.lattice import LatticeConfig


def _gyroid(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Schoen's gyroid: ``sin(x)cos(y) + sin(y)cos(z) + sin(z)cos(x)``."""
    return np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x)


def _schwarz_p(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Schwarz primitive (P) surface: ``cos(x) + cos(y) + cos(z)``."""
    return np.cos(x) + np.cos(y) + np.cos(z)


def _bcc(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """
    BCC sphere-packing TPMS approximation.

    Formula: ``Σ_perm sin(a) cos(b) cos(c) + sin(x) sin(y) sin(z)`` —
    the cyclic-sum of one sine and two cosines plus the triple-sine
    term gives a body-centred-cubic style symmetry.
    """
    return (
        np.sin(x) * np.sin(y) * np.sin(z)
        + np.sin(x) * np.cos(y) * np.cos(z)
        + np.cos(x) * np.sin(y) * np.cos(z)
        + np.cos(x) * np.cos(y) * np.sin(z)
    )


def _fcc(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """
    FCC sphere-packing TPMS approximation.

    Formula: ``2(cos(x)cos(y) + cos(y)cos(z) + cos(z)cos(x)) -
    (cos(2x) + cos(2y) + cos(2z))`` — gives a face-centred-cubic
    pattern of voids.
    """
    return 2 * (
        np.cos(x) * np.cos(y)
        + np.cos(y) * np.cos(z)
        + np.cos(z) * np.cos(x)
    ) - (np.cos(2 * x) + np.cos(2 * y) + np.cos(2 * z))


#: Registry mapping surface-name string to the implicit-function
#: callable. Used by :class:`TPMSTopology` to resolve
#: ``surface_name`` at construction.
SURFACES: dict[str, Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]] = {
    "gyroid": _gyroid,
    "schwarz_p": _schwarz_p,
    "bcc": _bcc,
    "fcc": _fcc,
}


class TPMSTopology(TopologyBase):
    """
    TPMS topology parameterised by one of four implicit-surface formulas.

    The chosen surface function is sampled at every voxel of an
    inverse-transform-mapped build grid; the resulting continuous field
    is later thresholded by :meth:`assign_phases` using
    ``LatticeConfig.thickness`` to produce the phase grid.

    Parameters
    ----------
    surface_name : str
        One of ``"gyroid"``, ``"schwarz_p"``, ``"bcc"``, ``"fcc"`` (see
        :data:`SURFACES` for the registry).

    Attributes
    ----------
    name : str
        Read-only echo of ``surface_name``.

    See Also
    --------
    StrutTopology : node-edge-graph alternative.

    Examples
    --------
    >>> topo = TPMSTopology("gyroid")
    >>> field = topo.evaluate((10, 10, 10), n_cells=(2, 2, 2))
    >>> field.shape
    (20, 20, 20)
    """

    def __init__(self, surface_name: str):
        if surface_name not in SURFACES:
            raise ValueError(
                f"Unknown TPMS surface: {surface_name!r}. "
                f"Available: {sorted(SURFACES)}"
            )
        self._surface_name = surface_name
        self._func = SURFACES[surface_name]

    @property
    def name(self) -> str:
        """The active TPMS surface name.

        See Also
        --------
        Topology.name : Base contract.
        """
        return self._surface_name

    def evaluate(
        self,
        resolution: ResolutionLike,
        n_cells: tuple[float, float, float],
        **kwargs,
    ) -> np.ndarray:
        """
        Evaluate the implicit-surface function via inverse-transform mapping.

        Parameters
        ----------
        resolution : int or tuple[int, int, int]
            Voxels per unit cell edge (scalar broadcasts to all axes).
        n_cells : tuple[float, float, float]
            Cell tile count along each axis.
        **kwargs
            Accepts ``config`` (a ``LatticeConfig`` or ``None``); other
            keys are ignored. With ``config=None`` the call falls back
            to unit cell + orthorhombic + no orientation + no offset
            via :func:`_unpack_topology_config`.

        Returns
        -------
        np.ndarray
            Continuous scalar field shaped to
            ``(round(n_cells[i] * res[i]) for i in 0..2)``.

        Notes
        -----
        The TPMS wavelength is matched to the unit cell by scaling each
        crystal axis by ``2π / resolution[axis]`` — that way one full
        period of sine/cosine spans exactly one cell along its axis
        regardless of anisotropy.
        """
        cell_lengths, beta_deg, orientation_hkl, origin_offset = (
            _unpack_topology_config(kwargs.get("config"))
        )

        rx, ry, rz = _as_res_tuple(resolution)

        M_total = build_total_transform(
            cell_lengths, (rx, ry, rz), beta_deg, orientation_hkl,
        )

        # TPMS field is periodic — no node clips at the build edge, so the
        # offset-padding cell is skipped. Padding it would shift the
        # center-crop window by half a cell and cancel a 0.5-cell offset to
        # a full (invisible) period. The offset still applies via `frac`.
        n_build = compute_n_build(
            n_cells, M_total, (rx, ry, rz), origin_offset,
            pad_for_offset=False,
        )
        build_shape = compute_build_shape(M_total, n_build, (rx, ry, rz))
        target_shape = (
            round(n_cells[0] * rx),
            round(n_cells[1] * ry),
            round(n_cells[2] * rz),
        )

        M_inv = np.linalg.inv(M_total)

        I, J, K = np.indices(build_shape, dtype=np.float32)
        ijk = np.stack([I.ravel(), J.ravel(), K.ravel()], axis=0)
        frac = M_inv.astype(np.float32) @ ijk

        # Origin offset is in fractional cell units on each crystal axis;
        # multiply by that axis's resolution to convert to the same units
        # as `frac` (crystal-fractional-units * resolution).
        ox, oy, oz = origin_offset
        frac[0] += np.float32(ox * rx)
        frac[1] += np.float32(oy * ry)
        frac[2] += np.float32(oz * rz)

        # Per-axis scale: each crystal axis has period 2π after division
        # by its own resolution, so the TPMS wavelength matches the cell.
        sx = np.float32(2.0 * np.pi / rx)
        sy = np.float32(2.0 * np.pi / ry)
        sz = np.float32(2.0 * np.pi / rz)
        x = frac[0] * sx
        y = frac[1] * sy
        z = frac[2] * sz

        x = x.reshape(build_shape)
        y = y.reshape(build_shape)
        z = z.reshape(build_shape)

        field = self._func(x, y, z)

        slices = compute_crop_slices(build_shape, target_shape)
        return field[slices[0], slices[1], slices[2]]

    def assign_phases(
        self, field: np.ndarray, config: LatticeConfig,
    ) -> np.ndarray:
        """
        Threshold the scalar field into two material phases.

        Parameters
        ----------
        field : np.ndarray
            Continuous field from :meth:`evaluate`.
        config : LatticeConfig
            Reads ``config.thickness`` for the iso-surface threshold.

        Returns
        -------
        np.ndarray of dtype uint8
            ``1`` where ``field > thickness``, ``2`` where
            ``field < thickness``. The infinite-thin equality slice
            (``field == thickness``) remains ``0`` (void) — usually
            empty for floating-point fields, occasionally non-empty
            for highly-quantised inputs.
        """
        grid = np.zeros(field.shape, dtype=np.uint8)
        grid[field > config.thickness] = 1
        grid[field < config.thickness] = 2
        return grid

    def get_interface_mask(
        self,
        field: np.ndarray,
        config: LatticeConfig,
        interface_width_pct: float = 0.05,
    ) -> np.ndarray:
        """
        Identify the interface shell — voxels closest to the iso-surface.

        Parameters
        ----------
        field : np.ndarray
            Continuous field from :meth:`evaluate`.
        config : LatticeConfig
            Reads ``config.thickness``.
        interface_width_pct : float, optional
            Fractional shell width — the ``interface_width_pct * 100``
            percentile of ``|field - thickness|`` is used as the
            inclusion threshold. Default 0.05 (innermost 5 %).

        Returns
        -------
        np.ndarray of dtype bool
            ``True`` where the field is within the shell threshold.
        """
        distance = np.abs(field - config.thickness)
        threshold = np.percentile(distance, interface_width_pct * 100)
        return distance <= threshold
