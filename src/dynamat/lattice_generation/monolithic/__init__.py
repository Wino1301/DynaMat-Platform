"""
Monolithic single-material pipeline — sibling of the lattice pipeline.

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
