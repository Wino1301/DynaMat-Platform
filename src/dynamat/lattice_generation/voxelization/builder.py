"""
``VoxelGridBuilder`` — pipeline stage 1, topology + config → phase grid.

Role
----
First behaviour-bearing stage in the lattice-generation pipeline.
Resolves the topology selector on a :class:`LatticeConfig` to a
concrete :class:`TopologyBase` subclass at construction, then in
:meth:`VoxelGridBuilder.build` evaluates the topology field over the
oversized build region, assigns phases, and center-crops to
``config.lattice_region_voxels`` (the exact voxel count corresponding
to the physical ``lattice_region_mm`` — ``specimen_size_mm`` minus
ring extension in Z). Ring extension and outer ring are added later
in :class:`SpecimenClipper`; this stage produces the lattice region
only.

Follows the configure-once, compute-many pattern from SHPB core —
:meth:`build` is idempotent and the same builder instance can be
reused across runs.

Ontology Terms
--------------
pending — module-level ontology-schema pass scheduled. The
configuration fields ``topology_type``, ``cell_lengths_mm``,
``voxel_size_mm``, ``specimen_size_mm``, ``beta_deg``,
``orientation_hkl``, ``origin_offset_frac`` are all candidate
``dyn:hasLattice*`` properties consumed here.

Related Modules
---------------
- :mod:`dynamat.lattice_generation.topologies` — :func:`get_topology`
  factory + :class:`TopologyBase` subclasses
- :mod:`dynamat.lattice_generation.topologies.transforms` — provides
  :func:`compute_crop_slices`
- :mod:`dynamat.lattice_generation.voxelization.result` — sibling
  ``VoxelResult`` producer / consumer
- :mod:`dynamat.lattice_generation.config.lattice` —
  ``LatticeConfig`` (annotation-only here)
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from dynamat.lattice_generation.topologies import TopologyBase, get_topology
from dynamat.lattice_generation.topologies.transforms import compute_crop_slices
from dynamat.lattice_generation.voxelization.result import VoxelResult

if TYPE_CHECKING:
    # Annotation-only — runtime usage of LatticeConfig in this module is
    # attribute access only. Avoids a cycle through shaping/clipper.py
    # when imported transitively from config/export.py.
    from dynamat.lattice_generation.config import LatticeConfig

logger = logging.getLogger(__name__)


class VoxelGridBuilder:
    """
    Configure-once, compute-many builder for the lattice region voxel grid.

    Resolves the topology at construction (so a config mistake on the
    topology name raises early) and re-runs the three-step build on
    every :meth:`build` call: evaluate field → assign phases →
    center-crop to the target lattice region.

    Parameters
    ----------
    config : LatticeConfig
        Lattice configuration. Read at construction for
        ``topology_type`` (resolved via :func:`get_topology`) and on
        every :meth:`build` call for the geometry inputs.

    Attributes
    ----------
    config : LatticeConfig
        The provided configuration (held by reference; mutate at your
        own risk).
    topology : TopologyBase
        Concrete topology instance resolved at construction.

    Notes
    -----
    The topology resolution is one-shot — changing
    ``config.topology_type`` after construction has no effect on
    :attr:`topology`. Build a fresh ``VoxelGridBuilder`` for a
    different topology.

    Examples
    --------
    >>> builder = VoxelGridBuilder(config)
    >>> result = builder.build()
    >>> print(result.summary())
    """

    def __init__(self, config: LatticeConfig):
        self.config = config
        self.topology: TopologyBase = get_topology(config.topology_type)

    def build(self) -> VoxelResult:
        """
        Run the three-step build: evaluate field → assign phases → crop.

        Returns
        -------
        VoxelResult
            Phase-assigned voxel grid bundled with the originating
            ``config`` and the actual ``voxel_to_mm`` pitch.

        Notes
        -----
        ``config.max_workers`` is passed through to the topology's
        ``evaluate`` for future parallelisation hooks; the live
        topologies currently ignore the kwarg (silent drop, no error).
        Workers-aware topologies will land alongside the planned
        workflow refactor.
        """
        cfg = self.config
        scale = cfg.voxel_to_mm
        resolution = cfg.resolution_per_axis

        logger.info(
            "Building %s lattice: n_cells=%s resolution_per_axis=%s",
            cfg.topology_type, cfg.n_cells, resolution,
        )

        field = self.topology.evaluate(
            resolution,
            cfg.n_cells,
            config=cfg,
            rod_thickness=cfg.rod_thickness_voxels,
            node_radius=cfg.node_radius_voxels,
            max_workers=cfg.max_workers,
        )
        phases = self.topology.assign_phases(field, cfg)

        # Center-crop to exact physical extent.
        target = cfg.lattice_region_voxels
        if phases.shape != tuple(target):
            slices = compute_crop_slices(phases.shape, target)
            phases = phases[slices[0], slices[1], slices[2]]
            field = field[slices[0], slices[1], slices[2]]

        result = VoxelResult(
            phases=phases,
            raw_field=field,
            config=cfg,
            voxel_to_mm=scale,
        )
        logger.info(result.summary())
        return result
