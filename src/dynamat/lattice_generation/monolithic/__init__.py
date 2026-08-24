"""
Monolithic single-material pipeline — sibling of the lattice pipeline.

Role
----
The single-material counterpart to the lattice pipeline: a dense fill,
optional bulk porosity, and a specimen-shape clip, with no cell topology
and no ring features.  It is a sibling rather than a special case
because a monolithic run shares none of the lattice pipeline's
cell-generation stages, and its SHACL shape forbids the ring properties
outright — folding it in would mean branching every stage on a flag that
is false for the whole pipeline.

Public API
----------
- :class:`MonolithicConfig` — geometry inputs
- :class:`MonolithicPorosityConfig` — optional bulk-phase-1 porosity
- :class:`MonolithicVoxelBuilder` — stage 1 (uniform fill)
- :class:`MonolithicPorosityInjector` — stage 2 (optional)
- :class:`MonolithicClipper` — stage 3 (shape clip, no rings)
- :class:`MonolithicGenerator` — orchestrator + per-stage entry points
- :class:`MonolithicResult` — value returned by :meth:`generate`

The :class:`ExportConfig` and :class:`SymmetryCropper` from the
lattice pipeline are reused unchanged.

Ontology Terms
--------------
- :class:`dyn:MonolithicDesign` — reusable design (single material)
- :class:`dyn:MonolithicManufacturingInstance` — per-batch
  realisation
- :class:`dyn:ModelInstance` — per-specimen realisation (family-agnostic;
  monolithic-design runs consult bulk-phase-1 porosity only)

Related Modules
---------------
- :mod:`dynamat.lattice_generation.shaping.clipper` — the lattice
  sibling of :class:`MonolithicClipper`, which does carry ring features
- :mod:`dynamat.lattice_generation.config.export` — :class:`ExportConfig`,
  reused unchanged
- :mod:`dynamat.lattice_generation.shaping.symmetry` —
  :class:`SymmetryCropper`, reused unchanged
- :mod:`dynamat.gui.parsers.model_writer` — writes the TTL bundle for a
  run produced here
"""
from __future__ import annotations

from dynamat.lattice_generation.monolithic.builder import MonolithicVoxelBuilder
from dynamat.lattice_generation.monolithic.clipper import MonolithicClipper
from dynamat.lattice_generation.monolithic.config import (
    MonolithicConfig,
    MonolithicPorosityConfig,
)
from dynamat.lattice_generation.monolithic.generator import (
    MonolithicGenerator,
    MonolithicResult,
)
from dynamat.lattice_generation.monolithic.porosity import MonolithicPorosityInjector

__all__ = [
    "MonolithicConfig",
    "MonolithicPorosityConfig",
    "MonolithicVoxelBuilder",
    "MonolithicPorosityInjector",
    "MonolithicClipper",
    "MonolithicGenerator",
    "MonolithicResult",
]
