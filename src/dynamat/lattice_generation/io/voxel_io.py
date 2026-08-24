"""
Save / load voxel grids as compressed ``.npz`` files with reproducibility metadata.

Role
----
Round-trip persistence for :class:`VoxelResult` — saves the phase
grid and raw topology field plus a JSON metadata blob describing the
originating :class:`LatticeConfig`. Used by the export stage when
``"npz"`` appears in ``ExportConfig.formats`` and by user code that
wants to skip the (possibly expensive) topology evaluation on
subsequent runs.

The metadata blob carries a ``format_version`` integer; the loader
upgrades older payloads (v1, v2) into the current v3 shape so legacy
artefacts continue to load.

Format-version evolution:

- **v1** — pre-anisotropic-voxel era. Stored a scalar
  ``cell_size_mm`` and a scalar ``voxel_to_mm``. Loaded by
  broadcasting the scalar to all three axes.
- **v2** — added per-axis ``cell_lengths_mm`` + ``voxel_to_mm``
  tuples and a ``beta_deg`` field for monoclinic shear.
- **v3** (current) — added explicit ``voxel_size_mm`` +
  ``specimen_size_mm`` so the loader can rebuild a faithful
  :class:`LatticeConfig` without inference from grid shape.

Ontology Terms
--------------
pending — module-level ontology-schema pass scheduled. The metadata
blob carries the same fields that the future ``dyn:VoxelResult``
class will bind.

Related Modules
---------------
- :mod:`dynamat.lattice_generation.voxelization.result` —
  :class:`VoxelResult` is the input + output type
- :mod:`dynamat.lattice_generation.config.lattice` —
  :class:`LatticeConfig` is reconstructed from the metadata blob at
  load time
- :mod:`dynamat.lattice_generation.generator` —
  :class:`LatticeGenerator._export` invokes :func:`save_voxels` when
  ``"npz"`` is in ``ExportConfig.formats``
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from dynamat.lattice_generation.voxelization import VoxelResult

logger = logging.getLogger(__name__)

#: Current NPZ payload schema version. Bumped when a non-trivial
#: backward-incompatible metadata change lands; :func:`load_voxels`
#: keeps handling older versions.
_FORMAT_VERSION: int = 3


def save_voxels(voxel_result: VoxelResult, path: str | Path) -> Path:
    """
    Persist a :class:`VoxelResult` to a compressed ``.npz`` file.

    The output bundles three keys:

    - ``phases`` — the phase grid (``uint8``).
    - ``raw_field`` — the topology field, preserved so reloads can
      replay interface-mask computations without re-evaluating the
      topology.
    - ``metadata`` — a JSON-encoded blob holding ``topology_type``,
      ``cell_lengths_mm``, ``voxel_size_mm``, ``specimen_size_mm``,
      ``beta_deg``, ``voxel_to_mm``, and the format version.

    Parameters
    ----------
    voxel_result : VoxelResult
        The grid to persist.
    path : str or Path
        Output ``.npz`` file path. Parent directory is created if
        missing.

    Returns
    -------
    Path
        The written file path.
    """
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
        "format_version": _FORMAT_VERSION,
    }

    np.savez_compressed(
        path,
        phases=voxel_result.phases,
        raw_field=voxel_result.raw_field,
        metadata=json.dumps(meta),
    )
    logger.info("Saved voxel grid to %s", path)
    return path


def load_voxels(path: str | Path) -> VoxelResult:
    """
    Load a :class:`VoxelResult` from a compressed ``.npz`` file.

    Supports format versions 1, 2, and 3. Older versions are upgraded
    into the current :class:`LatticeConfig` shape: ``voxel_size_mm``
    falls back to ``min(voxel_to_mm)`` and ``specimen_size_mm`` is
    inferred from the stored grid shape × pitch when missing.

    Parameters
    ----------
    path : str or Path
        Input ``.npz`` file produced by :func:`save_voxels` (this
        version or any prior).

    Returns
    -------
    VoxelResult
        Reconstructed grid + metadata. The rebuilt :class:`LatticeConfig`
        carries the persisted geometry fields but not the
        derived-at-load-time fields (e.g. rod thickness fraction for
        strut topologies) — those defaults to :class:`LatticeConfig`
        defaults and are not round-trip safe.

    Notes
    -----
    Imports :class:`LatticeConfig` and :class:`VoxelResult` lazily
    inside the function body. The deferred-import is defensive
    against an init-time cycle (loading ``io/__init__.py`` mid-config-
    load would otherwise trigger config / voxelization re-entry).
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
