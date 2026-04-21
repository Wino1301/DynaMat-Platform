"""Lattice generation module for DynaMat Platform.

Provides reusable classes for generating TPMS and strut-based lattice
structures with optional porosity injection, specimen clipping, and
multi-format export (LS-DYNA K-file, STL, OBJ, NPZ).

Config classes are always available. Heavy-dependency classes (numpy,
scipy, trimesh) are lazily imported on first access.
"""

# Eager imports (no heavy deps)
from dynamat.lattice_generation.config import (
    ExportConfig,
    LatticeConfig,
    PorosityConfig,
)


def __getattr__(name):
    """Lazy import for numpy/scipy/trimesh-dependent classes."""
    _lazy = {
        # Topologies
        "TopologyBase": ".topologies.base",
        "TPMSTopology": ".topologies.tpms",
        "StrutTopology": ".topologies.strut",
        "get_topology": ".topologies",
        # Transforms
        "crystal_basis_matrix": ".transforms",
        "build_total_transform": ".transforms",
        "orientation_rotation": ".transforms",
        "compute_n_build": ".transforms",
        "compute_build_shape": ".transforms",
        "compute_crop_slices": ".transforms",
        # Voxelizer
        "VoxelGridBuilder": ".voxelizer",
        "VoxelResult": ".voxelizer",
        # Porosity
        "PorosityInjector": ".porosity",
        # Post-processing
        "SpecimenClipper": ".postprocessing",
        "SymmetryCropper": ".postprocessing",
        # Exporters
        "KFileExporter": ".exporters.kfile",
        "MeshExporter": ".exporters.mesh",
        "save_voxels": ".exporters.voxel_io",
        "load_voxels": ".exporters.voxel_io",
        # Orchestrator
        "LatticeGenerator": ".generator",
        "LatticeResult": ".generator",
    }
    if name in _lazy:
        import importlib
        mod = importlib.import_module(_lazy[name], __package__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
