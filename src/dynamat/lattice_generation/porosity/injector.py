"""
``PorosityInjector`` — optional pipeline stage that carves voids into the phase grid.

Role
----
Second behaviour-bearing stage of the lattice-generation pipeline,
applied between :class:`VoxelGridBuilder` and :class:`SpecimenClipper`.
Two independent void-carving mechanisms layered on top of the dense
phase grid:

- **Interface porosity** — removes voxels in a thin shell around the
  phase 1 / phase 2 boundary (the shell is sourced from the
  topology's ``get_interface_mask`` — TPMS uses a percentile of
  ``|field - thickness|``; strut uses the 3-lattice trick of
  outer-minus-inner re-voxelisation at ``rod_thickness ±
  interface_depth``).
- **Bulk porosity** — uniformly removes voxels from each phase's
  interior, independently parameterised per phase.

Fully optional — omit the :class:`PorosityConfig` argument on
:class:`LatticeGenerator`, or leave every fraction at 0, to keep the
lattice dense. Selection is reproducible when seeds are set
(``np.random.default_rng(seed)``).

Ontology Terms
--------------
pending — module-level ontology-schema pass scheduled. The
:class:`PorosityConfig` fields read here are candidate
``dyn:hasLatticePorosity*`` properties.

Related Modules
---------------
- :mod:`dynamat.lattice_generation.config.porosity` —
  :class:`PorosityConfig` data source
- :mod:`dynamat.lattice_generation.voxelization.result` — accepts
  :class:`VoxelResult` in, returns :class:`VoxelResult` out via
  :meth:`VoxelResult.replaced`
- :mod:`dynamat.lattice_generation.topologies.base` — calls
  :meth:`TopologyBase.get_interface_mask` for interface porosity
- :mod:`scipy.ndimage.gaussian_filter` — drives cluster-size-aware
  selection when ``cluster_size > 0``
"""
from __future__ import annotations

import logging

import numpy as np
from scipy.ndimage import gaussian_filter

from dynamat.lattice_generation.config import PorosityConfig
from dynamat.lattice_generation.topologies.base import TopologyBase
from dynamat.lattice_generation.voxelization import VoxelResult

logger = logging.getLogger(__name__)


class PorosityInjector:
    """
    Inject interface and/or bulk porosity into an existing voxel grid.

    Configure-once, compute-many: the same injector instance can be
    applied to multiple :class:`VoxelResult` inputs (typically a
    single pipeline run). Returns a new :class:`VoxelResult` via
    :meth:`VoxelResult.replaced` rather than mutating the input.

    Parameters
    ----------
    config : PorosityConfig
        Interface + bulk porosity settings. Validated by
        :class:`PorosityConfig.__post_init__` at construction.

    Attributes
    ----------
    config : PorosityConfig
        The provided configuration (held by reference).

    See Also
    --------
    PorosityConfig : input dataclass with field-level documentation.
    VoxelResult.replaced : the immutability-preserving return path.

    Examples
    --------
    >>> injector = PorosityInjector(PorosityConfig(interface_fraction=0.2))
    >>> result = injector.inject(voxel_result, builder.topology)
    """

    def __init__(self, config: PorosityConfig):
        self.config = config

    def inject(
        self,
        voxel_result: VoxelResult,
        topology: TopologyBase,
    ) -> VoxelResult:
        """
        Apply interface and/or bulk porosity, returning a new VoxelResult.

        Order of operations: interface first (sourcing the mask from
        ``topology.get_interface_mask``), then bulk phase 1, then bulk
        phase 2. Each step is gated on its fraction being > 0, so
        with all fractions at zero this is effectively a copy +
        ``replaced`` no-op.

        Parameters
        ----------
        voxel_result : VoxelResult
            Dense input grid. ``raw_field`` is read by the topology
            for the interface mask; ``phases`` is the void-carving
            target.
        topology : TopologyBase
            Same topology instance that produced ``voxel_result``.
            Used to compute the interface shell.

        Returns
        -------
        VoxelResult
            New result with the void-carved phase grid. ``raw_field``,
            ``config``, and ``voxel_to_mm`` are carried over unchanged.
        """
        grid = voxel_result.phases.copy()

        # Interface porosity — sources its mask from the topology's
        # interface-shell helper, parameterised by the field-distance
        # percentile (TPMS) or the 3-lattice difference (strut).
        if self.config.interface_fraction > 0:
            mask = topology.get_interface_mask(
                voxel_result.raw_field,
                voxel_result.config,
                interface_width_pct=self.config.interface_width_pct,
            )
            grid = self._inject_voids(
                grid,
                mask=mask,
                fraction=self.config.interface_fraction,
                cluster_size=self.config.interface_cluster_size,
                seed=self.config.interface_seed,
                label="interface",
            )

        # Bulk porosity per phase — the source mask is the phase
        # membership itself (each phase's interior).
        if self.config.bulk_fraction_phase1 > 0:
            grid = self._inject_voids(
                grid,
                mask=(grid == 1),
                fraction=self.config.bulk_fraction_phase1,
                cluster_size=self.config.bulk_cluster_size,
                seed=self.config.bulk_seed_phase1,
                label="bulk phase 1",
            )
        if self.config.bulk_fraction_phase2 > 0:
            grid = self._inject_voids(
                grid,
                mask=(grid == 2),
                fraction=self.config.bulk_fraction_phase2,
                cluster_size=self.config.bulk_cluster_size,
                seed=self.config.bulk_seed_phase2,
                label="bulk phase 2",
            )

        return voxel_result.replaced(phases=grid)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _inject_voids(
        grid: np.ndarray,
        *,
        mask: np.ndarray,
        fraction: float,
        cluster_size: float,
        seed: int | None,
        label: str,
    ) -> np.ndarray:
        """
        Carve voids inside ``mask`` according to ``fraction`` and ``cluster_size``.

        Single shared body for both interface (mask comes from the
        topology) and bulk per-phase (mask is the phase-membership
        boolean) porosity. The two callers differ only in how they
        construct ``mask`` and in the log label.

        Selection strategy:

        - ``cluster_size <= 0``: uniform-random selection of exactly
          ``int(n_total * fraction)`` voxels via ``rng.choice``.
        - ``cluster_size > 0``: gaussian-filtered random field with
          ``sigma=cluster_size``; the masked region's ``fraction``-th
          percentile becomes the void threshold. Realised count
          tracks the target but may differ by one or two voxels due
          to percentile quantisation.

        Parameters
        ----------
        grid : np.ndarray
            Phase grid to modify (mutated in place).
        mask : np.ndarray of bool
            Boolean mask selecting voxels eligible for void carving.
        fraction : float
            Target fraction of masked voxels to convert to void, in
            ``[0, 1]``.
        cluster_size : float
            Gaussian sigma for clustered selection; ``<= 0`` selects
            uniformly.
        seed : int or None
            RNG seed; ``None`` means non-deterministic.
        label : str
            Human-readable region label for the log line.

        Returns
        -------
        np.ndarray
            The same ``grid`` array, voids stamped as ``0``. Returned
            for chaining; the input is mutated in place.

        Notes
        -----
        Logs a single ``logger.info`` line summarising target vs
        realised void fraction. Emits a ``logger.warning`` and
        short-circuits if the mask selects zero voxels.
        """
        rng = np.random.default_rng(seed)
        indices = np.where(mask)
        n_total = len(indices[0])
        if n_total == 0:
            logger.warning("No %s voxels found for porosity injection.", label)
            return grid

        n_voids = int(n_total * fraction)
        if n_voids == 0:
            return grid

        if cluster_size <= 0:
            selection = rng.choice(n_total, size=n_voids, replace=False)
            void_idx = tuple(idx[selection] for idx in indices)
        else:
            random_field = rng.random(grid.shape)
            smoothed = gaussian_filter(random_field, sigma=cluster_size)
            values = smoothed[mask]
            threshold = np.percentile(values, fraction * 100)
            void_mask = values < threshold
            void_idx = tuple(idx[void_mask] for idx in indices)
            n_voids = int(np.sum(void_mask))

        grid[void_idx] = 0
        actual = np.sum(grid[mask] == 0) / n_total
        logger.info(
            "%s porosity: %d voids (%.2f%% target, %.2f%% actual)",
            label.capitalize(), n_voids, fraction * 100, actual * 100,
        )
        return grid
