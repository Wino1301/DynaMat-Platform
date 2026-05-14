"""Save and load voxel grids as .npz files with metadata."""

import json
import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


def save_voxels(voxel_result, path) -> Path:
    """Save a VoxelResult to a compressed .npz file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    config = voxel_result.config
    meta = {
        "topology_type": config.topology_type,
        "cell_lengths_mm": list(config.cell_lengths_mm),
        "voxel_size_mm": config.voxel_size_mm,
        "specimen_size_mm": list(config.specimen_size_mm),
        "beta_deg": config.beta_deg,
        "voxel_to_mm": list(voxel_result.voxel_to_mm),
        "format_version": 3,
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

    Supports format versions 1, 2, and 3. Older versions are upgraded
    into the current LatticeConfig shape (voxel_size_mm + specimen_size_mm
    are inferred from the stored grid and voxel_to_mm).
    """
    from dynamat.lattice_generation.config import LatticeConfig
    from dynamat.lattice_generation.voxelization import VoxelResult

    path = Path(path)
    data = np.load(path, allow_pickle=False)

    meta = json.loads(str(data["metadata"]))
    version = meta.get("format_version", 1)
    phases = data["phases"]

    if version == 1:
        s = meta["cell_size_mm"]
        cell_lengths = (s, s, s)
        vtm_scalar = meta["voxel_to_mm"]
        vtm = (vtm_scalar, vtm_scalar, vtm_scalar)
        beta = 90.0
    elif version == 2:
        cell_lengths = tuple(meta["cell_lengths_mm"])
        vtm = tuple(meta["voxel_to_mm"])
        beta = meta.get("beta_deg", 90.0)
    else:  # version == 3
        cell_lengths = tuple(meta["cell_lengths_mm"])
        vtm = tuple(meta["voxel_to_mm"])
        beta = meta.get("beta_deg", 90.0)

    voxel_size_mm = meta.get("voxel_size_mm", min(vtm))
    specimen_size_mm = meta.get(
        "specimen_size_mm",
        [s * v for s, v in zip(phases.shape, vtm)],
    )

    config = LatticeConfig(
        topology_type=meta["topology_type"],
        cell_lengths_mm=cell_lengths,
        voxel_size_mm=voxel_size_mm,
        specimen_size_mm=tuple(specimen_size_mm),
        beta_deg=beta,
    )

    result = VoxelResult(
        phases=phases,
        raw_field=data["raw_field"],
        config=config,
        voxel_to_mm=vtm,
    )
    logger.info("Loaded voxel grid from %s: %s", path, result.shape_voxels)
    return result
