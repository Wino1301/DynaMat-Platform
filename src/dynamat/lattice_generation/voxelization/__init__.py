"""
Pipeline stage 1 — topology evaluation + phase assignment → voxel grid.

Role
----
First behaviour-bearing stage of the lattice-generation pipeline.
Exposes :class:`VoxelGridBuilder` (the topology + config → phase grid
orchestrator) and :class:`VoxelResult` (the dataclass currency
threaded through every downstream stage).

Related Modules
---------------
- :mod:`dynamat.lattice_generation.topologies` — upstream topology
  layer; :func:`get_topology` is called by :class:`VoxelGridBuilder`
- :mod:`dynamat.lattice_generation.porosity`,
  :mod:`dynamat.lattice_generation.shaping`,
  :mod:`dynamat.lattice_generation.io` — downstream stages consuming
  the ``VoxelResult`` produced here
"""
from __future__ import annotations

from dynamat.lattice_generation.voxelization.builder import VoxelGridBuilder
from dynamat.lattice_generation.voxelization.result import VoxelResult

__all__ = ["VoxelGridBuilder", "VoxelResult"]
