"""
Pipeline stage 2 — optional porosity injection (interface + bulk void carving).

Role
----
Optional pipeline stage applied between :class:`VoxelGridBuilder` and
:class:`SpecimenClipper`. Exposes :class:`PorosityInjector`, which
consumes a :class:`PorosityConfig` and carves voids from either the
phase-1/phase-2 interface shell or each phase's interior (or both).
Fully optional — omitting the injector keeps the lattice dense.

Related Modules
---------------
- :mod:`dynamat.lattice_generation.config.porosity` — input dataclass
- :mod:`dynamat.lattice_generation.voxelization.result` — consumes
  the :class:`VoxelResult` input, returns a modified copy via
  :meth:`VoxelResult.replaced`
- :mod:`dynamat.lattice_generation.topologies.base` — sourced for
  the interface mask via :meth:`TopologyBase.get_interface_mask`
"""
from __future__ import annotations

from dynamat.lattice_generation.porosity.injector import PorosityInjector

__all__ = ["PorosityInjector"]
