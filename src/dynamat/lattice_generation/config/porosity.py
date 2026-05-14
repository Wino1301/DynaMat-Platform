"""PorosityConfig: configuration for optional porosity injection.

Two independent mechanisms layered on top of the dense phase grid:
- **Interface porosity** removes voxels in a thin shell around the
  phase1/phase2 boundary.
- **Bulk porosity** uniformly removes voxels from each phase's interior.

Both are fully optional — omit the config or leave all fractions at 0
to keep the lattice dense.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class PorosityConfig:
    """Porosity injection configuration. Fully optional -- omit for dense structures."""

    # --- Interface porosity ---
    interface_fraction: float = 0.0
    interface_width_pct: float = 0.05
    interface_cluster_size: float = 0.0
    interface_seed: Optional[int] = None

    # --- Bulk porosity (per phase) ---
    bulk_fraction_phase1: float = 0.0
    bulk_fraction_phase2: float = 0.0
    bulk_cluster_size: float = 0.0
    bulk_seed_phase1: Optional[int] = None
    bulk_seed_phase2: Optional[int] = None
