"""
Lattice generation pipeline for the DynaMat Platform.

Role
----
Reusable end-to-end pipeline for generating voxel-based TPMS and
strut lattice specimens with optional porosity injection, specimen
shaping, symmetry cropping, and multi-format export (LS-DYNA ``.k``,
STL/OBJ surface meshes, NPZ voxel round-trip).

Subpackages mirror the pipeline stages:

- :mod:`.config`        — :class:`LatticeConfig`, :class:`PorosityConfig`,
  :class:`ExportConfig`
- :mod:`.topologies`    — :class:`TPMSTopology`, :class:`StrutTopology`,
  :func:`get_topology`
- :mod:`.voxelization`  — :class:`VoxelGridBuilder`, :class:`VoxelResult`
- :mod:`.porosity`      — :class:`PorosityInjector`
- :mod:`.shaping`       — :class:`SpecimenClipper`, :class:`SymmetryCropper`
- :mod:`.io`            — :class:`KFileExporter`, :class:`MeshExporter`,
  :func:`save_voxels`, :func:`load_voxels`
- :mod:`.monolithic`    — :class:`MonolithicConfig`,
  :class:`MonolithicPorosityConfig`, :class:`MonolithicGenerator`,
  :class:`MonolithicResult` (single-material cast / AM sibling
  pipeline; same per-stage method shape, no topology / no rings,
  bulk-phase-1 porosity only)

The top-level :class:`LatticeGenerator` orchestrator is the canonical
entry point — each pipeline stage is exposed as its own method
(:meth:`LatticeGenerator.build_voxels`,
:meth:`LatticeGenerator.inject_porosity`, etc.) and
:meth:`LatticeGenerator.generate` composes them. Individual stage
classes remain importable for direct use, but consumers should
prefer the orchestrator for new code so visualisation between stages
+ a future GUI implementation share a single pipeline surface.

Ontology Terms
--------------
pending — module-level ontology-schema pass scheduled. Every
configuration field across the three configs is a candidate
``dyn:hasLattice*`` property; the future ``dyn:LatticeRun`` (or
similar) class is a candidate binding for :class:`LatticeResult`.

Related Modules
---------------
- :mod:`dynamat.config` — supplies path defaults that the export
  stage layers on top of ``ExportConfig.output_dir``
- :mod:`numpy`, :mod:`scipy.ndimage` — universal numerical backends
- :mod:`trimesh`, :mod:`skimage.measure` — surface-mesh export
  (lazy-imported inside :meth:`MeshExporter.export`)

See Also
--------
- ``README.md`` in this package — narrative pipeline overview,
  notebook reference, and per-subpackage entry points.
- ``notebooks/lattice/Lattice_Pipeline_Run.ipynb`` — canonical
  stage-by-stage pipeline notebook.
"""
from __future__ import annotations

from dynamat.lattice_generation.config import (
    ExportConfig,
    LatticeConfig,
    PorosityConfig,
)
from dynamat.lattice_generation.generator import LatticeGenerator, LatticeResult
from dynamat.lattice_generation.io import (
    KFileExporter,
    MeshExporter,
    load_voxels,
    save_voxels,
)
from dynamat.lattice_generation.monolithic import (
    MonolithicClipper,
    MonolithicConfig,
    MonolithicGenerator,
    MonolithicPorosityConfig,
    MonolithicPorosityInjector,
    MonolithicResult,
    MonolithicVoxelBuilder,
)
from dynamat.lattice_generation.porosity import PorosityInjector
from dynamat.lattice_generation.shaping import SpecimenClipper, SymmetryCropper
from dynamat.lattice_generation.topologies import (
    StrutTopology,
    TopologyBase,
    TPMSTopology,
    get_topology,
)
from dynamat.lattice_generation.voxelization import VoxelGridBuilder, VoxelResult

__all__ = [
    # Config
    "ExportConfig",
    "LatticeConfig",
    "PorosityConfig",
    # Orchestrator
    "LatticeGenerator",
    "LatticeResult",
    # Topologies
    "StrutTopology",
    "TopologyBase",
    "TPMSTopology",
    "get_topology",
    # Voxelization
    "VoxelGridBuilder",
    "VoxelResult",
    # Porosity
    "PorosityInjector",
    # Shaping
    "SpecimenClipper",
    "SymmetryCropper",
    # I/O
    "KFileExporter",
    "MeshExporter",
    "load_voxels",
    "save_voxels",
    # Monolithic sibling pipeline
    "MonolithicConfig",
    "MonolithicPorosityConfig",
    "MonolithicVoxelBuilder",
    "MonolithicPorosityInjector",
    "MonolithicClipper",
    "MonolithicGenerator",
    "MonolithicResult",
]
