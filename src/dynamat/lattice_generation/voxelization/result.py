"""
``VoxelResult`` dataclass — the unit of currency across pipeline stages.

Role
----
Bundles the phase-assigned voxel grid produced by
:class:`VoxelGridBuilder` together with the raw topology field, the
originating :class:`LatticeConfig`, and the per-axis voxel pitch.
Every downstream stage (porosity, shaping, export) accepts and returns
``VoxelResult`` so the metadata travels alongside the phase grid
without separate threading.

Treated as immutable: stages that modify the phase array do so via
:meth:`VoxelResult.replaced`, which produces a new instance through
:func:`dataclasses.replace` semantics. Direct mutation of
``.phases`` / ``.raw_field`` is technically possible but breaks the
contract relied on by callers that hold earlier references.

Ontology Terms
--------------
pending — module-level ontology-schema pass scheduled. The
serialisation in :func:`save_voxels` already encodes the configuration
metadata into the NPZ payload; the matching ontology binding will
attach the same fields to a future ``dyn:VoxelResult`` class.

Related Modules
---------------
- :mod:`dynamat.lattice_generation.voxelization.builder` — producer
- :mod:`dynamat.lattice_generation.porosity.injector`,
  :mod:`dynamat.lattice_generation.shaping.clipper`,
  :mod:`dynamat.lattice_generation.shaping.symmetry` — consumers that
  return modified copies via :meth:`replaced`
- :mod:`dynamat.lattice_generation.io.voxel_io` — NPZ persistence
- :mod:`dynamat.lattice_generation.config.lattice` — provides
  ``LatticeConfig`` (annotation-only here)
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    # Field annotation only — runtime usage is attribute access. Avoids
    # a cycle when result.py is transitively loaded from config/export.py
    # through shaping → voxelization.
    from dynamat.lattice_generation.config import LatticeConfig


@dataclass
class VoxelResult:
    """
    Phase-assigned voxel grid + the metadata needed to reproduce / export it.

    Treated as immutable: see :meth:`replaced` for the proper mutation
    pattern. The instance is freely passed across pipeline stages, each
    of which returns a fresh ``VoxelResult`` rather than mutating the
    one received.

    Parameters
    ----------
    phases : np.ndarray
        Phase grid of dtype ``uint8``: ``0`` = void, ``1`` = phase 1,
        ``2`` = phase 2.
    raw_field : np.ndarray
        Topology field before phase assignment — continuous scalar for
        TPMS, binary for strut. Kept alongside ``phases`` so
        downstream stages (porosity interface masks, debug
        visualisation) can re-threshold without re-running the
        topology evaluator.
    config : LatticeConfig
        The configuration that produced this result. Used by
        :func:`save_voxels` to encode reproducibility metadata into
        the NPZ payload, and read by post-processing stages
        (clipper / symmetry / exporters) for downstream geometry.
    voxel_to_mm : tuple[float, float, float]
        Per-axis voxel pitch in millimetres. Cached so downstream
        stages that crop or pad the grid can recompute physical extents
        without re-deriving from ``config``.

    Attributes
    ----------
    shape_voxels : tuple[int, int, int]
        Convenience alias for ``self.phases.shape``.
    shape_mm : tuple[float, float, float]
        Per-axis physical extent in mm — ``shape_voxels`` times
        ``voxel_to_mm`` component-wise.
    phase1_count, phase2_count, void_count : int
        Voxel counts for each label.
    volume_fraction : float
        ``(phase1 + phase2) / total`` — the solid fraction of the grid.

    See Also
    --------
    VoxelGridBuilder : producer of ``VoxelResult`` instances.
    save_voxels, load_voxels : NPZ persistence round-trip.
    """

    phases: np.ndarray
    raw_field: np.ndarray
    config: LatticeConfig
    voxel_to_mm: tuple[float, float, float]

    @property
    def shape_voxels(self) -> tuple[int, int, int]:
        """Voxel-space shape of the phase grid ``(nx, ny, nz)``."""
        return self.phases.shape

    @property
    def shape_mm(self) -> tuple[float, float, float]:
        """Physical-space extent of the phase grid in millimetres."""
        return tuple(s * v for s, v in zip(self.phases.shape, self.voxel_to_mm))

    @property
    def phase1_count(self) -> int:
        """Number of voxels labelled phase 1."""
        return int(np.sum(self.phases == 1))

    @property
    def phase2_count(self) -> int:
        """Number of voxels labelled phase 2."""
        return int(np.sum(self.phases == 2))

    @property
    def void_count(self) -> int:
        """Number of voxels labelled void (``phases == 0``)."""
        return int(np.sum(self.phases == 0))

    @property
    def volume_fraction(self) -> float:
        """Solid fraction — ``(phase1 + phase2) / total`` in ``[0, 1]``."""
        total = self.phases.size
        return (total - self.void_count) / total if total > 0 else 0.0

    def summary(self) -> str:
        """
        Return a multi-line string describing the grid + phase counts.

        Used by :class:`VoxelGridBuilder` and :class:`LatticeGenerator`
        for end-of-stage logging. Mirrors the format expected by the
        notebook's stage-by-stage print helpers.

        Returns
        -------
        str
            Grid extent in voxels and millimetres, followed by the
            per-phase counts and the volume fraction.
        """
        sx, sy, sz = self.shape_mm
        return (
            f"VoxelResult: {self.shape_voxels} voxels "
            f"({sx:.2f} x {sy:.2f} x {sz:.2f} mm)\n"
            f"  Phase 1: {self.phase1_count:,} voxels\n"
            f"  Phase 2: {self.phase2_count:,} voxels\n"
            f"  Void:    {self.void_count:,} voxels\n"
            f"  Volume fraction: {self.volume_fraction:.2%}"
        )

    def replaced(self, **changes) -> VoxelResult:
        """
        Return a new ``VoxelResult`` with the specified fields overridden.

        Thin wrapper around :func:`dataclasses.replace` — semantics are
        identical (the keyword names must match dataclass field names;
        unspecified fields are carried over). Pipeline stages use this
        to update the phase grid (porosity injection / clipping /
        symmetry crop) without mutating the prior instance.

        Parameters
        ----------
        **changes
            Field name → new value mapping. Recognised keys are
            ``phases``, ``raw_field``, ``config``, ``voxel_to_mm``.

        Returns
        -------
        VoxelResult
            New instance with the specified overrides applied.

        Examples
        --------
        >>> updated = voxel_result.replaced(phases=new_grid)
        """
        return replace(self, **changes)
