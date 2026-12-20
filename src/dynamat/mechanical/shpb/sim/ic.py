"""
Incident-velocity initial condition for an SHPB simulation.

Role
----
Reads the prescribed-motion boundary curve — the specimen *compression*
velocity vs time — from a specimen's processed SHPB CSV. This is the
``deformation_velocity`` column (``input_face_velocity -
output_face_velocity``, i.e. the relative velocity across the specimen)
over ``time_windowed``; it is applied to the loading (max-Z) segment set
via ``*BOUNDARY_PRESCRIBED_MOTION_SET_SEGMENT`` while the back (min-Z)
face is held fixed.

Why the deformation velocity (not the input-face velocity): with the back
face SPC-fixed, the net specimen compression equals the integral of the
prescribed loading-face velocity. Driving it with the raw
``input_face_velocity`` (the input-bar-end velocity) over-compresses the
specimen by the transmitted/output-face displacement. The deformation
velocity (``input - output``) is the true relative-compression curve, so
a fixed-back model reproduces the experimental strain. (Equivalent to
prescribing the input velocity on the front and the output velocity
``eps_t * C`` on the back.)

No re-derivation is needed — the SHPB processing already produced the
column. NaN-padded rows (the window may extend past the recorded pulse)
are dropped so the load curve is monotone-clean.

The CSV rather than its Parquet twin, as the calibrations do: it is the
file kept for a saved run (:mod:`dynamat.ontology.kept_analyses`).  Its 7
digits move the curve by less than 1e-6 of its peak.

**The response end** (2026-12-10). When the test record beside the
CSV holds the operator's ``dyn:hasResponseEndIndex``, the curve stops
there (the rows before the exclusive index): the experiment's response
ends there, so the boundary condition does too, and
:func:`~dynamat.mechanical.shpb.sim.deck_builder.build_deck` ends the run
at the curve's last time (LS-DYNA would extrapolate a curve past its last
point). :attr:`IncidentVelocity.response_end` records the index applied.

Ontology Terms
--------------
- ``dyn:hasResponseEndIndex`` — read from the test TTL beside the
  CSV (:func:`~dynamat.mechanical.shpb.io.response_end.response_end_for_processed`)

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.core.stress_strain` — produced the
  ``input_face_velocity`` / ``time_windowed`` columns
- :mod:`dynamat.mechanical.shpb.sim.deck_builder` — builds the
  ``*DEFINE_CURVE`` from this IC
- :mod:`dynamat.mechanical.shpb.io.response_end` — the response end
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: Processed-CSV column names the IC is read from.
_TIME_COLUMN = "time_windowed"
#: Relative specimen-compression velocity (input_face - output_face). The
#: fixed-back deck integrates this to the true compression; the raw
#: input_face_velocity would over-compress by the output-face motion.
_VELOCITY_COLUMN = "deformation_velocity"
#: Both, in the order a missing one is reported.
IC_COLUMNS = (_TIME_COLUMN, _VELOCITY_COLUMN)


@dataclass(frozen=True)
class IncidentVelocity:
    """
    Loading-face velocity vs time for the prescribed-motion BC.

    Attributes
    ----------
    time : numpy.ndarray
        Time base (the CSV's ``time_windowed``), strictly increasing
        after NaN rows are dropped.
    velocity : numpy.ndarray
        Relative specimen-compression velocity (the CSV's
        ``deformation_velocity`` = input-face minus output-face), same
        length as ``time``. Numerically m/s = mm/ms; the deck's
        prescribed-motion ``sf`` handles the compression sign.
    source : pathlib.Path
        The processed CSV the curve was read from (provenance).
    response_end : int or None
        The operator's response end the curve was cut at (an exclusive
        row index of the CSV), ``None`` when the test records none
        (the whole segment).
    """

    time: np.ndarray
    velocity: np.ndarray
    source: Path
    response_end: int | None = None

    @property
    def end_time(self) -> float | None:
        """The curve's last time (ms) when it was cut at a response end, else ``None``."""
        if self.response_end is None or not len(self.time):
            return None
        return float(self.time[-1])

    def __len__(self) -> int:
        return int(len(self.time))


def read_incident_velocity(processed_csv: str | Path) -> IncidentVelocity:
    """
    Read the incident-velocity IC from a processed SHPB CSV.

    Parameters
    ----------
    processed_csv : str or Path
        Path to ``{SpecimenID}_SHPBTest_processed.csv``.

    Returns
    -------
    IncidentVelocity
        The ``(time_windowed, deformation_velocity)`` curve with NaN rows
        dropped, up to the test's response end when its record holds one.

    Raises
    ------
    FileNotFoundError
        If the CSV does not exist.
    KeyError
        If either required column is absent (the test was processed by an
        older pipeline that predates the face-velocity columns).
    ValueError
        If no finite samples remain after dropping NaNs.
    """
    import pandas as pd

    from dynamat.mechanical.shpb.io import response_end as RE
    from dynamat.ontology.payload_checksum import check_saved_file

    path = Path(processed_csv)
    if not path.exists():
        raise FileNotFoundError(f"Processed CSV not found: {path}")
    check_saved_file(path, RE.test_ttl_of_processed(path))

    df = pd.read_csv(path, usecols=lambda name: name in IC_COLUMNS)
    for column in IC_COLUMNS:
        if column not in df.columns:
            raise KeyError(
                f"Processed CSV {path.name} has no '{column}' column — "
                f"re-process the test to produce the face-velocity series."
            )

    end = RE.response_end_for_processed(path)
    df = RE.cut_frame(df, end)
    time = df[_TIME_COLUMN].to_numpy(dtype=np.float64)
    velocity = df[_VELOCITY_COLUMN].to_numpy(dtype=np.float64)
    finite = np.isfinite(time) & np.isfinite(velocity)
    if not finite.any():
        raise ValueError(
            f"Processed CSV {path.name} has no finite "
            f"({_TIME_COLUMN}, {_VELOCITY_COLUMN}) samples."
        )
    return IncidentVelocity(
        time=time[finite], velocity=velocity[finite], source=path, response_end=end,
    )
