"""TPMS (Triply Periodic Minimal Surface) topology.

Refactored from ref/notebooks/database_function.py.
Phase assignment separated from porosity injection.

Supports non-cubic cells, monoclinic shear, crystal orientation, and
origin offsets via an inverse-transform evaluation strategy.
"""

from typing import Callable, Dict, Tuple

import numpy as np

from dynamat.lattice_generation.topologies.base import TopologyBase
from dynamat.lattice_generation.transforms import (
    build_total_transform,
    compute_build_shape,
    compute_crop_slices,
    compute_n_build,
)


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
        """Evaluate the implicit function via inverse-transform mapping.

        Voxel indices are mapped back through the crystal basis (and
        optional rotation) into fractional crystal coordinates, then
        scaled to the [0, 2*pi] TPMS domain.  Periodicity is automatic.
        An adaptive N+k build region ensures full coverage even for
        highly skewed transforms.
        """
        config = kwargs.get("config")

        if config is not None:
            cell_lengths = config.cell_lengths_mm
            beta_deg = config.beta_deg
            orientation_hkl = config.orientation_hkl
            origin_offset = config.origin_offset_frac
        else:
            cell_lengths = (1.0, 1.0, 1.0)
            beta_deg = 90.0
            orientation_hkl = None
            origin_offset = (0.0, 0.0, 0.0)

        M_total = build_total_transform(
            cell_lengths, resolution, beta_deg, orientation_hkl,
        )

        n_build = compute_n_build(n_cells, M_total, resolution)
        build_shape = compute_build_shape(M_total, n_build, resolution)
        target_shape = tuple(round(c * resolution) for c in n_cells)

        M_inv = np.linalg.inv(M_total)

        I, J, K = np.indices(build_shape, dtype=np.float32)
        ijk = np.stack([I.ravel(), J.ravel(), K.ravel()], axis=0)
        frac = M_inv.astype(np.float32) @ ijk

        ox, oy, oz = origin_offset
        frac[0] += ox * resolution
        frac[1] += oy * resolution
        frac[2] += oz * resolution

        scale = 2.0 * np.pi / resolution
        x = frac[0] * scale
        y = frac[1] * scale
        z = frac[2] * scale

        x = x.reshape(build_shape)
        y = y.reshape(build_shape)
        z = z.reshape(build_shape)

        field = self._func(x, y, z)

        slices = compute_crop_slices(build_shape, target_shape)
        return field[slices[0], slices[1], slices[2]]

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
