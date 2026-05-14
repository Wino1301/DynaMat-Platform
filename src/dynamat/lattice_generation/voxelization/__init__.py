"""Pipeline stage: topology evaluation + phase assignment -> voxel grid."""

from dynamat.lattice_generation.voxelization.builder import VoxelGridBuilder
from dynamat.lattice_generation.voxelization.result import VoxelResult

__all__ = ["VoxelGridBuilder", "VoxelResult"]
