"""Abstract base class for lattice topologies."""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Tuple

import numpy as np

if TYPE_CHECKING:
    from dynamat.lattice_generation.config import LatticeConfig


class TopologyBase(ABC):
    """Base class for lattice unit cell topologies.

    Subclasses must implement three methods that cleanly separate the
    concerns of field generation, phase assignment, and interface
    identification (for porosity injection).
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable topology name."""

    @abstractmethod
    def evaluate(
        self,
        resolution: int,
        n_cells: Tuple[float, float, float],
        **kwargs,
    ) -> np.ndarray:
        """Generate the raw 3D field.

        For TPMS topologies this is a continuous scalar field.
        For strut topologies this is a binary voxel grid (1=solid, 0=void).
        """

    @abstractmethod
    def assign_phases(
        self,
        field: np.ndarray,
        config: "LatticeConfig",
    ) -> np.ndarray:
        """Convert the raw field to a uint8 phase grid.

        Returns
        -------
        np.ndarray (uint8)
            0 = void, 1 = Phase 1, 2 = Phase 2.
        """

    @abstractmethod
    def get_interface_mask(
        self,
        field: np.ndarray,
        config: "LatticeConfig",
        interface_width_pct: float = 0.05,
    ) -> np.ndarray:
        """Return a boolean mask of interface voxels for porosity injection."""
