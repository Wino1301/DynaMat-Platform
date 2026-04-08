"""Save and load voxel grids as .npz files with metadata."""

import json
import logging
from dataclasses import asdict
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def save_voxels(voxel_result, path) -> Path:
    """Save a VoxelResult to a compressed .npz file.

    Parameters
    ----------
    voxel_result : VoxelResult
        The voxel grid and metadata to save.
    path : str or Path
        Output file path (should end in .npz).

    Returns
    -------
    Path
        The written file path.
    """
    from dynamat.lattice_generation.config import LatticeConfig

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    config = voxel_result.config
    meta = {
        "topology_type": config.topology_type,
        "n_cells": list(config.n_cells),
        "resolution": config.resolution,
        "cell_size_mm": config.cell_size_mm,
        "voxel_to_mm": voxel_result.voxel_to_mm,
    }

    np.savez_compressed(
        path,
        phases=voxel_result.phases,
        raw_field=voxel_result.raw_field,
        metadata=json.dumps(meta),
    )
    logger.info("Saved voxel grid to %s", path)
    return path


def load_voxels(path) -> "VoxelResult":
    """Load a VoxelResult from a .npz file.

    Parameters
    ----------
    path : str or Path
        Path to the .npz file.

    Returns
    -------
    VoxelResult
    """
    from dynamat.lattice_generation.config import LatticeConfig
    from dynamat.lattice_generation.voxelizer import VoxelResult

    path = Path(path)
    data = np.load(path, allow_pickle=False)

    meta = json.loads(str(data["metadata"]))
    config = LatticeConfig(
        topology_type=meta["topology_type"],
        n_cells=tuple(meta["n_cells"]),
        resolution=meta["resolution"],
        cell_size_mm=meta["cell_size_mm"],
    )

    result = VoxelResult(
        phases=data["phases"],
        raw_field=data["raw_field"],
        config=config,
        voxel_to_mm=meta["voxel_to_mm"],
    )
    logger.info("Loaded voxel grid from %s: %s", path, result.shape_voxels)
    return result
