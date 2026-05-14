"""
Pipeline stage 3 — specimen shaping (cylindrical clip, outer ring, symmetry).

Role
----
Two independent shaping operations grouped under one subpackage:

- :class:`SpecimenClipper` applies the *intrinsic* specimen shape:
  cylindrical clip + optional structural outer ring + optional axial
  ring extension. Runs as part of the main pipeline between
  :class:`PorosityInjector` (or :class:`VoxelGridBuilder` when
  porosity is disabled) and the export stage.
- :class:`SymmetryCropper` applies an *export-specific* half /
  quarter / octant crop for FEA symmetry meshes. Invoked by
  :meth:`LatticeGenerator._export` rather than the main pipeline so
  the geometry stays full-extent for diagnostics + non-symmetric
  output formats.

:data:`VALID_SYMMETRY_MODES` is the canonical tuple of symmetry-mode
strings — also imported by ``ExportConfig`` validation via the leaf
submodule path to avoid an init-time cycle.

Related Modules
---------------
- :mod:`dynamat.lattice_generation.config.lattice` — drives
  :class:`SpecimenClipper`
- :mod:`dynamat.lattice_generation.config.export` — drives
  :class:`SymmetryCropper`; consumes :data:`VALID_SYMMETRY_MODES`
- :mod:`dynamat.lattice_generation.voxelization.result` — consumed
  and returned (via :meth:`VoxelResult.replaced`) by both classes
"""
from __future__ import annotations

from dynamat.lattice_generation.shaping.clipper import SpecimenClipper
from dynamat.lattice_generation.shaping.symmetry import (
    VALID_SYMMETRY_MODES,
    SymmetryCropper,
)

__all__ = ["VALID_SYMMETRY_MODES", "SpecimenClipper", "SymmetryCropper"]
