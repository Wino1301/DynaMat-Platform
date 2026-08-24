"""
``MonolithicPorosityInjector`` — bulk-phase-1-only void carving.

Role
----
Optional second stage of the monolithic pipeline. Carves voids into
the dense phase-1 grid produced by :class:`MonolithicVoxelBuilder`,
modelling the cast / AM porosity that real monolithic specimens
exhibit. Single-mechanism (bulk only — no interface, since
monolithic has no phase boundary), single-phase (phase 1 only).

Internally delegates to
:meth:`PorosityInjector._inject_voids` — the same shared void-carving
helper the lattice pipeline uses for its bulk-phase-N branches.
Reuse keeps the gaussian-cluster + uniform-random selection semantics
identical across pipelines so observed-porosity targets propagate
faithfully between Lattice and Monolithic FEA instances at the
:class:`dyn:SpecimenBatchID` level.

Ontology Terms
--------------
- ``dyn:SpecimenBatchID`` — the level at which an observed-porosity
  target propagates between Lattice and Monolithic FEA instances

Related Modules
---------------
- :mod:`dynamat.lattice_generation.porosity.injector` — borrows
  :meth:`PorosityInjector._inject_voids` for the carving algorithm
- :mod:`dynamat.lattice_generation.monolithic.config` —
  :class:`MonolithicPorosityConfig` source
"""
from __future__ import annotations

import logging

from dynamat.lattice_generation.monolithic.config import MonolithicPorosityConfig
from dynamat.lattice_generation.porosity.injector import PorosityInjector
from dynamat.lattice_generation.voxelization import VoxelResult

logger = logging.getLogger(__name__)


class MonolithicPorosityInjector:
    """
    Inject bulk porosity into a single-material voxel grid.

    Parameters
    ----------
    config : MonolithicPorosityConfig
        Bulk porosity settings. ``bulk_fraction <= 0`` makes
        :meth:`inject` a no-op pass-through.

    Examples
    --------
    >>> injector = MonolithicPorosityInjector(
    ...     MonolithicPorosityConfig(bulk_fraction=0.05, bulk_seed=42)
    ... )
    >>> result = injector.inject(voxel_result)
    """

    def __init__(self, config: MonolithicPorosityConfig):
        self.config = config

    def inject(self, voxel_result: VoxelResult) -> VoxelResult:
        """
        Apply bulk-phase-1 porosity, returning a new :class:`VoxelResult`.

        ``bulk_fraction <= 0`` short-circuits and returns the input
        unchanged. Otherwise delegates to
        :meth:`PorosityInjector._inject_voids` with the phase-1
        boolean mask.

        Parameters
        ----------
        voxel_result : VoxelResult
            Output of :class:`MonolithicVoxelBuilder`. Treated as
            immutable; modifications go on a copy.

        Returns
        -------
        VoxelResult
            New result with voids carved per the configured fraction.
            ``raw_field`` is carried over unchanged.
        """
        if self.config.bulk_fraction <= 0:
            return voxel_result

        grid = voxel_result.phases.copy()
        # Reuse the shared void-carving helper. The phase 1 mask is the
        # entire non-void region of a monolithic grid.
        PorosityInjector._inject_voids(
            grid,
            mask=(grid == 1),
            fraction=self.config.bulk_fraction,
            cluster_size=self.config.bulk_cluster_size,
            seed=self.config.bulk_seed,
            label="monolithic bulk",
        )
        return voxel_result.replaced(phases=grid)
