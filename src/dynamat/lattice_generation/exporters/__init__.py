"""Lattice export utilities."""

from dynamat.lattice_generation.exporters.kfile import KFileExporter
from dynamat.lattice_generation.exporters.voxel_io import load_voxels, save_voxels

# MeshExporter is not eagerly imported because it requires trimesh.
# Access it via: from dynamat.lattice_generation.exporters.mesh import MeshExporter


def __getattr__(name):
    if name == "MeshExporter":
        from dynamat.lattice_generation.exporters.mesh import MeshExporter
        return MeshExporter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "KFileExporter",
    "MeshExporter",
    "save_voxels",
    "load_voxels",
]
