"""
Incident-velocity initial condition for an SHPB simulation.

Role
----
Reads the prescribed-motion boundary curve — the specimen loading-face
velocity vs time — from a specimen's processed SHPB parquet. This is the
``input_face_velocity`` column (``(eps_incident - eps_reflected) * C``,
i.e. the 3-wave loading-face velocity) over ``time_windowed``; it is
applied to the loading (max-Z) segment set via
``*BOUNDARY_PRESCRIBED_MOTION_SET_SEGMENT``.

No re-derivation is needed — the SHPB processing already produced both
columns. NaN-padded rows (the window may extend past the recorded pulse)
are dropped so the load curve is monotone-clean.

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.core.stress_strain` — produced the
  ``input_face_velocity`` / ``time_windowed`` columns
- :mod:`dynamat.mechanical.shpb.sim.deck_builder` — builds the
  ``*DEFINE_CURVE`` from this IC
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: Processed-parquet column names the IC is read from.
_TIME_COLUMN = "time_windowed"
_VELOCITY_COLUMN = "input_face_velocity"


@dataclass(frozen=True)
class IncidentVelocity:
    """
    Loading-face velocity vs time for the prescribed-motion BC.

    Attributes
    ----------
    time : numpy.ndarray
        Time base (the parquet's ``time_windowed``), strictly increasing
        after NaN rows are dropped.
    velocity : numpy.ndarray
        Loading-face velocity (the parquet's ``input_face_velocity``),
        same length as ``time``. Numerically m/s = mm/ms; the deck's
        prescribed-motion ``sf`` handles the compression sign.
    source : pathlib.Path
        The processed parquet the curve was read from (provenance).
    """

    time: np.ndarray
    velocity: np.ndarray
    source: Path

    def __len__(self) -> int:
        return int(len(self.time))


def read_incident_velocity(processed_parquet: str | Path) -> IncidentVelocity:
    """
    Read the incident-velocity IC from a processed SHPB parquet.

    Parameters
    ----------
    processed_parquet : str or Path
        Path to ``{SpecimenID}_SHPBTest_processed.parquet``.

    Returns
    -------
    IncidentVelocity
        The ``(time_windowed, input_face_velocity)`` curve with NaN rows
        dropped.

    Raises
    ------
    FileNotFoundError
        If the parquet does not exist.
    KeyError
        If either required column is absent (the test was processed by an
        older pipeline that predates the face-velocity columns).
    ValueError
        If no finite samples remain after dropping NaNs.
    """
    import pandas as pd

    path = Path(processed_parquet)
    if not path.exists():
        raise FileNotFoundError(f"Processed parquet not found: {path}")

    df = pd.read_parquet(path)
    for column in (_TIME_COLUMN, _VELOCITY_COLUMN):
        if column not in df.columns:
            raise KeyError(
                f"Processed parquet {path.name} has no '{column}' column — "
                f"re-process the test to produce the face-velocity series."
            )

    time = df[_TIME_COLUMN].to_numpy(dtype=np.float64)
    velocity = df[_VELOCITY_COLUMN].to_numpy(dtype=np.float64)
    finite = np.isfinite(time) & np.isfinite(velocity)
    if not finite.any():
        raise ValueError(
            f"Processed parquet {path.name} has no finite "
            f"({_TIME_COLUMN}, {_VELOCITY_COLUMN}) samples."
        )
    return IncidentVelocity(
        time=time[finite], velocity=velocity[finite], source=path,
    )
