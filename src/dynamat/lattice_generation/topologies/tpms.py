"""TPMS (Triply Periodic Minimal Surface) topology.

Refactored from ref/notebooks/database_function.py.
Phase assignment separated from porosity injection.
"""

from typing import Callable, Dict, Tuple

import numpy as np

from dynamat.lattice_generation.topologies.base import TopologyBase


def _gyroid(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x)


def _schwarz_p(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    return np.cos(x) + np.cos(y) + np.cos(z)


def _bcc(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    return (
        np.sin(x) * np.sin(y) * np.sin(z)
        + np.sin(x) * np.cos(y) * np.cos(z)
        + np.cos(x) * np.sin(y) * np.cos(z)
        + np.cos(x) * np.cos(y) * np.sin(z)
    )


def _fcc(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
    return 2 * (
        np.cos(x) * np.cos(y)
        + np.cos(y) * np.cos(z)
        + np.cos(z) * np.cos(x)
    ) - (np.cos(2 * x) + np.cos(2 * y) + np.cos(2 * z))


SURFACES: Dict[str, Callable] = {
    "gyroid": _gyroid,
    "schwarz_p": _schwarz_p,
    "bcc": _bcc,
    "fcc": _fcc,
}


def _center_clip(
    array: np.ndarray,
    resolution: int,
    n_cells: Tuple[float, float, float],
) -> np.ndarray:
    """Extract a centered sub-block for fractional cell counts."""
    targets = [int(c * resolution) for c in n_cells]
    slices = []
    for dim, target in zip(array.shape, targets):
        start = (dim - target) // 2
        slices.append(slice(start, start + target))
    return array[slices[0], slices[1], slices[2]]


class TPMSTopology(TopologyBase):
    """TPMS topology parameterized by an implicit surface function.

    Supported surfaces: gyroid, schwarz_p, bcc, fcc.
    """

    def __init__(self, surface_name: str):
        if surface_name not in SURFACES:
            raise ValueError(
                f"Unknown TPMS surface: {surface_name!r}. "
                f"Available: {sorted(SURFACES)}"
            )
        self._surface_name = surface_name
        self._func = SURFACES[surface_name]

    @property
    def name(self) -> str:
        return self._surface_name

    def evaluate(
        self,
        resolution: int,
        n_cells: Tuple[float, float, float],
        **kwargs,
    ) -> np.ndarray:
        """Evaluate the implicit function over a tiled meshgrid.

        Returns the continuous scalar field (not yet thresholded).
        """
        n_ceil = tuple(int(np.ceil(c)) for c in n_cells)
        lin = np.linspace(0, 2 * np.pi, resolution, endpoint=False)
        x, y, z = np.meshgrid(lin, lin, lin, indexing="ij")
        unit_field = self._func(x, y, z)
        tiled = np.tile(unit_field, n_ceil)
        return _center_clip(tiled, resolution, n_cells)

    def assign_phases(self, field: np.ndarray, config) -> np.ndarray:
        """Threshold the scalar field into two material phases.

        Phase 1: field > thickness (e.g., matrix material).
        Phase 2: field < thickness (e.g., infill material).
        Voxels exactly at threshold remain void (0).
        """
        grid = np.zeros(field.shape, dtype=np.uint8)
        grid[field > config.thickness] = 1
        grid[field < config.thickness] = 2
        return grid

    def get_interface_mask(
        self,
        field: np.ndarray,
        config,
        interface_width_pct: float = 0.05,
    ) -> np.ndarray:
        """Identify interface voxels near the iso-surface.

        Interface is defined as voxels whose distance from the thickness
        threshold falls within the ``interface_width_pct`` percentile of
        the full distance distribution.
        """
        distance = np.abs(field - config.thickness)
        threshold = np.percentile(distance, interface_width_pct * 100)
        return distance <= threshold
