"""
Configuration for optional porosity injection into the voxel grid.

Role
----
Drives :class:`PorosityInjector`, which carves voids out of the
phase-assigned voxel grid produced by :class:`VoxelGridBuilder`. Two
independent mechanisms layered on top of the dense phase grid:

- **Interface porosity** removes voxels in a thin shell straddling the
  phase 1 / phase 2 boundary (controls inter-phase debonding).
- **Bulk porosity** uniformly removes voxels from each phase's
  interior (controls per-phase mass loss).

Both are fully optional — omit the config or leave all ``*_fraction``
fields at 0 to keep the lattice dense.

Ontology Terms
--------------
pending — module-level ontology-schema pass scheduled. Each field is
a candidate ``dyn:hasLatticePorosity*`` property.

Related Modules
---------------
- :mod:`dynamat.lattice_generation.config.lattice` — sibling
  :class:`LatticeConfig`
- :mod:`dynamat.lattice_generation.porosity.injector` — primary
  consumer
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PorosityConfig:
    """
    Two-mechanism porosity injection configuration (fully optional).

    Attributes
    ----------
    interface_fraction : float
        Target fraction of interface voxels to convert to void, in
        ``[0, 1]``. 0 disables interface porosity entirely.
    interface_width_pct : float
        Half-width of the interface shell as a fraction of the
        topology field's value range — name is historical; the value
        is a fraction, not a percent. The topology's
        ``get_interface_mask`` reads it in ``(0, 1]``.
    interface_cluster_size : float
        Sigma for the :func:`scipy.ndimage.gaussian_filter` that
        clusters interface voids. ``0`` selects voids uniformly at
        random; larger values produce spatially-correlated void
        clusters.
    interface_seed : int | None
        RNG seed for interface void selection. ``None`` means
        non-deterministic (a fresh ``np.random.default_rng()`` each
        call).
    bulk_fraction_phase1 : float
        Target bulk-void fraction within phase 1 voxels, in ``[0, 1]``.
    bulk_fraction_phase2 : float
        Target bulk-void fraction within phase 2 voxels, in ``[0, 1]``.
    bulk_cluster_size : float
        Sigma for bulk-void gaussian clustering. ``0`` = uniform
        random. Shared across phase 1 and phase 2.
    bulk_seed_phase1 : int | None
        RNG seed for phase 1 bulk-void selection. ``None`` =
        non-deterministic.
    bulk_seed_phase2 : int | None
        RNG seed for phase 2 bulk-void selection. ``None`` =
        non-deterministic.

    Notes
    -----
    The fractions are *targets* — the actual realised fraction can
    differ slightly when ``*_cluster_size > 0`` because the gaussian
    thresholding selects on a percentile of the smoothed field.
    """

    # --- Interface porosity ---
    interface_fraction: float = 0.0
    interface_width_pct: float = 0.05
    interface_cluster_size: float = 0.0
    interface_seed: int | None = None

    # --- Bulk porosity (per phase) ---
    bulk_fraction_phase1: float = 0.0
    bulk_fraction_phase2: float = 0.0
    bulk_cluster_size: float = 0.0
    bulk_seed_phase1: int | None = None
    bulk_seed_phase2: int | None = None

    def __post_init__(self) -> None:
        """Validate fractions and cluster sizes; raise on out-of-range inputs."""
        for name in (
            "interface_fraction", "bulk_fraction_phase1", "bulk_fraction_phase2",
        ):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")

        if not 0.0 < self.interface_width_pct <= 1.0:
            raise ValueError(
                f"interface_width_pct must be in (0, 1], got {self.interface_width_pct}"
            )

        for name in ("interface_cluster_size", "bulk_cluster_size"):
            value = getattr(self, name)
            if value < 0.0:
                raise ValueError(f"{name} must be >= 0, got {value}")
