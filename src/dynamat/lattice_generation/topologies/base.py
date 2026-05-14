"""Abstract base class for lattice topologies."""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Tuple, Union

import numpy as np

if TYPE_CHECKING:
    from dynamat.lattice_generation.config import LatticeConfig

#: Resolution input accepted by every topology's ``evaluate``. A bare
#: ``int`` broadcasts isotropically; a 3-tuple sets per-axis voxels.
#: Concrete topologies normalise via
#: :func:`dynamat.lattice_generation.topologies.transforms._as_res_tuple`.
ResolutionLike = Union[int, Tuple[int, int, int]]


def _unpack_topology_config(
    config,
) -> Tuple[
    Tuple[float, float, float],
    float,
    Union[Tuple[int, int, int], None],
    Tuple[float, float, float],
]:
    """Pull the four geometry fields off a ``LatticeConfig`` or return defaults.

    Shared by :class:`TPMSTopology` and :class:`StrutTopology` to keep the
    ``config=None`` test path (used by the bare-defaults notebooks) DRY.
    Strut-specific fields like ``strut_rasterizer`` are read by the
    caller, not unpacked here.

    Returns
    -------
    cell_lengths_mm, beta_deg, orientation_hkl, origin_offset_frac
    """
    if config is not None:
        return (
            config.cell_lengths_mm,
            config.beta_deg,
            config.orientation_hkl,
            config.origin_offset_frac,
        )
    return ((1.0, 1.0, 1.0), 90.0, None, (0.0, 0.0, 0.0))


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
