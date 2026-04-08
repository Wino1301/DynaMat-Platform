"""Configuration dataclasses for lattice generation.

All length parameters are in millimeters (mm).
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass
class LatticeConfig:
    """Configuration for lattice generation. All lengths in mm."""

    # --- Topology ---
    topology_type: str = "gyroid"
    n_cells: Tuple[float, float, float] = (4.0, 4.0, 4.0)
    resolution: int = 30
    cell_size_mm: float = 1.0

    # --- TPMS-specific ---
    thickness: float = 1.5

    # --- Strut-specific ---
    rod_thickness_fraction: float = 0.55
    node_radius_fraction: float = 0.0
    interface_depth_voxels: int = 3

    # --- Specimen shape ---
    specimen_shape: str = "block"
    cylinder_radius_mm: float = 3.0

    # --- Outer ring ---
    add_outer_ring: bool = False
    outer_ring_thickness_mm: float = 0.2
    add_ring_extension: bool = False
    ring_extension_mm: float = 0.67

    # --- Parallelization ---
    max_workers: int = 1

    # --- Reproducibility ---
    seed: int = 42

    @property
    def voxel_to_mm(self) -> float:
        """Scale factor converting voxel indices to mm."""
        return self.cell_size_mm / self.resolution

    @property
    def rod_thickness_voxels(self) -> int:
        """Strut diameter in voxel units."""
        return max(1, int(self.resolution * self.rod_thickness_fraction))

    @property
    def node_radius_voxels(self) -> int:
        """Junction sphere radius in voxel units."""
        return max(0, int(self.resolution * self.node_radius_fraction))

    @property
    def cylinder_radius_voxels(self) -> float:
        """Cylinder radius in voxel units."""
        return self.cylinder_radius_mm / self.voxel_to_mm

    @property
    def outer_ring_thickness_voxels(self) -> int:
        """Outer ring thickness in voxel units."""
        return max(1, int(self.outer_ring_thickness_mm / self.voxel_to_mm))

    @property
    def ring_extension_voxels(self) -> int:
        """Ring extension distance in voxel units."""
        return max(1, int(self.ring_extension_mm / self.voxel_to_mm))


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


@dataclass
class ExportConfig:
    """Export configuration."""

    formats: Tuple[str, ...] = ("kfile",)
    output_dir: str = "."
    project_name: str = "lattice"
    specimen_name: str = "specimen_001"
    phase_names: Tuple[str, str] = ("Phase1", "Phase2")
