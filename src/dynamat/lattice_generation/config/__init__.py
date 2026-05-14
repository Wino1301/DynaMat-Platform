"""
Configuration dataclasses for the lattice-generation pipeline.

Role
----
Three independent dataclasses, one per pipeline concern:

- :class:`LatticeConfig` — primary geometry + topology inputs and the
  derived voxel-space quantities (resolution, grid shape, n_cells).
- :class:`PorosityConfig` — optional interface + bulk porosity
  injection settings (omit for dense lattices).
- :class:`ExportConfig` — output formats, symmetry crop, STL/OBJ
  decimation tuning.

Each config validates its inputs in ``__post_init__`` and is consumed
by exactly one pipeline stage; orchestration (composing the three) is
handled by :class:`LatticeGenerator`.

Related Modules
---------------
- :mod:`dynamat.lattice_generation.generator` — composes the three configs
- :mod:`dynamat.lattice_generation.voxelization`,
  :mod:`dynamat.lattice_generation.porosity`,
  :mod:`dynamat.lattice_generation.shaping`,
  :mod:`dynamat.lattice_generation.io` — per-stage consumers
"""
from __future__ import annotations

from dynamat.lattice_generation.config.export import ExportConfig
from dynamat.lattice_generation.config.lattice import LatticeConfig
from dynamat.lattice_generation.config.porosity import PorosityConfig

__all__ = ["ExportConfig", "LatticeConfig", "PorosityConfig"]
