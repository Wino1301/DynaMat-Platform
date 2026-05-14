"""Lattice generation module for DynaMat Platform.

Reusable pipeline for TPMS- and strut-based lattice structures with
optional porosity injection, specimen clipping, symmetry cropping, and
multi-format export (LS-DYNA ``.k``, STL/OBJ, NPZ).

Subpackages mirror the pipeline stages:

- :mod:`.config`        — `LatticeConfig`, `PorosityConfig`, `ExportConfig`
- :mod:`.topologies`    — `TPMSTopology`, `StrutTopology`, `get_topology`
- :mod:`.voxelization`  — `VoxelGridBuilder`, `VoxelResult`
- :mod:`.porosity`      — `PorosityInjector`
- :mod:`.shaping`       — `SpecimenClipper`, `SymmetryCropper`
- :mod:`.io`            — `KFileExporter`, `MeshExporter`, `save_voxels`,
  `load_voxels`

The top-level :class:`LatticeGenerator` orchestrator runs the full
pipeline end-to-end; individual stages can also be invoked directly.
"""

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
]
