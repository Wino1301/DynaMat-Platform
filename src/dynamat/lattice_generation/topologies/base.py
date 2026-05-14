"""
Abstract base class + shared helpers for lattice topologies.

Role
----
Defines the :class:`TopologyBase` interface that every topology must
implement (TPMS, strut, future variants) plus two cross-subclass
helpers — the :data:`ResolutionLike` type alias and
:func:`_unpack_topology_config` — used by both concrete topologies to
keep their ``evaluate`` / ``_voxelize`` bodies DRY.

The contract is intentionally minimal: three abstract methods cover
field generation, phase assignment, and interface mask extraction for
porosity injection. Concrete subclasses do their own kwargs handling
on top of :func:`_unpack_topology_config`.

Ontology Terms
--------------
pending — module-level ontology-schema pass scheduled. The topology
type enumeration will likely become ``dyn:LatticeTopology`` individuals
referenced by ``LatticeConfig.topology_type``.

Related Modules
---------------
- :mod:`dynamat.lattice_generation.topologies.tpms` — TPMS subclass
- :mod:`dynamat.lattice_generation.topologies.strut` — strut subclass
- :mod:`dynamat.lattice_generation.topologies.transforms` — crystal
  basis matrices + crop helpers consumed by both subclasses
- :mod:`dynamat.lattice_generation.config.lattice` — ``LatticeConfig``
  holds the topology selector + crystal transform inputs read here
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from dynamat.lattice_generation.config import LatticeConfig

#: Resolution input accepted by every topology's ``evaluate``. A bare
#: ``int`` broadcasts isotropically; a 3-tuple sets per-axis voxels.
#: Concrete topologies normalise via
#: :func:`dynamat.lattice_generation.topologies.transforms._as_res_tuple`.
ResolutionLike = int | tuple[int, int, int]


def _unpack_topology_config(
    config: LatticeConfig | None,
) -> tuple[
    tuple[float, float, float],
    float,
    tuple[int, int, int] | None,
    tuple[float, float, float],
]:
    """
    Pull the four geometry fields off a ``LatticeConfig`` or return defaults.

    Shared by :class:`TPMSTopology` and :class:`StrutTopology` to keep
    the ``config=None`` test path (used by bare-defaults notebooks and
    direct topology instantiation in unit tests) DRY. Strut-specific
    fields like ``strut_rasterizer`` are read by the caller, not
    unpacked here, because TPMS does not need them.

    Parameters
    ----------
    config : LatticeConfig or None
        Full lattice configuration, or ``None`` to fall back to neutral
        defaults (unit cell, orthorhombic, no orientation rotation, no
        origin offset).

    Returns
    -------
    cell_lengths_mm : tuple[float, float, float]
    beta_deg : float
    orientation_hkl : tuple[int, int, int] or None
    origin_offset_frac : tuple[float, float, float]
    """
    if config is not None:
        return (
            config.cell_lengths_mm,
            config.beta_deg,
            config.orientation_hkl,
            config.origin_offset_frac,
        )
    return ((1.0, 1.0, 1.0), 90.0, None, (0.0, 0.0, 0.0))


class TopologyBase(ABC):
    """
    Abstract base class for lattice unit cell topologies.

    Concrete subclasses (:class:`TPMSTopology`, :class:`StrutTopology`)
    implement three methods that cleanly separate the three concerns of
    field generation, phase assignment, and interface identification
    for porosity injection.

    Subclasses are expected to:

    1. Normalise ``resolution`` (which may be a scalar ``int`` or a
       3-tuple) via :func:`_as_res_tuple` from
       :mod:`~dynamat.lattice_generation.topologies.transforms`.
    2. Unpack ``kwargs["config"]`` via :func:`_unpack_topology_config`
       to handle the optional-config code path.
    3. Apply the crystal transform via :func:`build_total_transform` +
       :func:`compute_n_build` so the per-axis cell-length / monoclinic-
       shear / hkl-orientation / origin-offset inputs all compose into
       voxel-grid construction.

    See Also
    --------
    TPMSTopology : implicit-surface (gyroid / schwarz_p / bcc / fcc)
        subclass producing a continuous scalar field.
    StrutTopology : node-edge-graph subclass producing a binary
        (1=solid, 0=void) voxel grid.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable topology name (matches ``LatticeConfig.topology_type``)."""

    @abstractmethod
    def evaluate(
        self,
        resolution: ResolutionLike,
        n_cells: tuple[float, float, float],
        **kwargs,
    ) -> np.ndarray:
        """
        Generate the raw 3D field for this topology.

        TPMS subclasses return a continuous scalar field (the implicit
        surface evaluated at every voxel); strut subclasses return a
        binary voxel grid (1 = solid, 0 = void).

        Parameters
        ----------
        resolution : int or tuple[int, int, int]
            Voxels per unit-cell edge. Scalar broadcasts to all axes.
        n_cells : tuple[float, float, float]
            Number of unit cells to tile along each axis.
        **kwargs
            Topology-specific extras. By convention the call site may
            pass ``config`` (a ``LatticeConfig`` or ``None``) and the
            strut topology additionally pulls ``rod_thickness`` and
            ``node_radius`` (both voxel-space ints). Unrecognised keys
            are ignored.

        Returns
        -------
        np.ndarray
            Field array shaped to the target voxel grid (after
            transform-aware center-crop).
        """

    @abstractmethod
    def assign_phases(
        self,
        field: np.ndarray,
        config: LatticeConfig,
    ) -> np.ndarray:
        """
        Convert the raw field to a ``uint8`` phase grid.

        Parameters
        ----------
        field : np.ndarray
            Field returned by :meth:`evaluate` — continuous (TPMS) or
            binary (strut).
        config : LatticeConfig
            Full lattice configuration. TPMS subclasses read
            ``config.thickness`` for the iso-surface threshold; strut
            subclasses ignore it.

        Returns
        -------
        np.ndarray of dtype uint8
            ``0`` = void, ``1`` = Phase 1, ``2`` = Phase 2.
        """

    @abstractmethod
    def get_interface_mask(
        self,
        field: np.ndarray,
        config: LatticeConfig,
        interface_width_pct: float = 0.05,
    ) -> np.ndarray:
        """
        Return a boolean mask of interface voxels for porosity injection.

        Used by :class:`PorosityInjector` to identify the voxels
        straddling the phase 1 / phase 2 boundary so interface voids
        can be carved selectively.

        Parameters
        ----------
        field : np.ndarray
            Field returned by :meth:`evaluate`.
        config : LatticeConfig
            Full lattice configuration; TPMS uses ``config.thickness``,
            strut uses ``config.rod_thickness_voxels`` and
            ``config.interface_depth_voxels``.
        interface_width_pct : float, optional
            Half-width of the interface shell as a fraction (despite
            the historical ``_pct`` name) in ``(0, 1]``. Default 0.05.

        Returns
        -------
        np.ndarray of dtype bool
            ``True`` for interface voxels.
        """
