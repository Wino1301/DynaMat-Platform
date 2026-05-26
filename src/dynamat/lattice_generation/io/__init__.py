"""
Serialization layer — LS-DYNA keyword + STL/OBJ mesh + NPZ voxel I/O.

Role
----
Final pipeline stage. Bundles every external-format writer the
lattice-generation pipeline ships with:

- :class:`KFileExporter` — Lagrangian LS-DYNA solid-element keyword
  file (one hex per non-void voxel; void voxels skipped). Phase
  boundaries share interface nodes via a coordinate→node-id lookup
  so the mesh is conforming at the interface.
- :class:`AleKFileExporter` — MMALE LS-DYNA keyword file (every
  voxel becomes a hex; void voxels participate as AMMG 3 air).
  Specialised for FSI / impact workflows. **Not** eagerly re-exported
  from this subpackage — import via the submodule path
  ``dynamat.lattice_generation.io.ale_kfile`` when needed.
- :class:`MeshExporter` — per-phase STL / OBJ surface mesh via
  ``skimage.measure.marching_cubes`` + optional QEM simplification
  through ``trimesh``.
- :func:`save_voxels`, :func:`load_voxels` — compressed NPZ
  round-trip with format-version metadata.

Related Modules
---------------
- :mod:`dynamat.lattice_generation.voxelization.result` — input type
- :mod:`dynamat.lattice_generation.config.export` — drives the
  exporter selection via ``ExportConfig.formats``
- :mod:`dynamat.lattice_generation.generator` —
  :meth:`LatticeGenerator._export` dispatches over the format list
"""
from __future__ import annotations

from dynamat.lattice_generation.io.kfile import KFileExporter
from dynamat.lattice_generation.io.mesh import MeshExporter
from dynamat.lattice_generation.io.mesh_stats import MeshStats
from dynamat.lattice_generation.io.voxel_io import load_voxels, save_voxels

# AleKFileExporter is intentionally not eagerly re-exported — it's a
# specialized MMALE format used only by the FSI workflow. Import via
# `from dynamat.lattice_generation.io.ale_kfile import AleKFileExporter`
# when needed.

__all__ = [
    "KFileExporter", "MeshExporter", "MeshStats",
    "load_voxels", "save_voxels",
]
