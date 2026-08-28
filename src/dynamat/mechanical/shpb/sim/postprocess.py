"""
Post-process an LS-DYNA SHPB simulation into a stress-strain curve.

Role
----
Turns the raw solver output of a specimen-only, BC-driven SHPB sim into
the engineering + true stress-strain response, mirroring the reference
notebook:

- displacement = mean of the loading-face (max-Z) node Z-displacements
  (``nodout``), over the loading-face node set;
- force = sum of the fixed back-face (min-Z) node Z-reaction forces
  (``nodfor``), over the force group;
- engineering strain = -displacement / specimen_height;
- engineering stress = force / specimen_area (scaled to MPa);
- true strain = -ln(1 - eng_strain), true stress = eng_stress * (1 - eng_strain).

The numeric core (:func:`compute_stress_strain`) is pure NumPy and
fully testable. Reading the displacement / force series out of a
``binout`` (:func:`read_binout_series`) needs a real solver output plus
``lasso.dyna.Binout`` (or ``ansys.dpf.core`` and a DPF server), and is
imported lazily / gated.

Units
-----
Deck unit system is mm-ms-kg: displacement mm, force kN, so
force / area is kN/mm^2 = GPa; ``stress_unit_scale`` (default 1000)
converts to MPa to match the experimental processed curve.

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.sim.deck_builder` — produced the sim
- :mod:`dynamat.mechanical.shpb.sim.runner` — orchestrates run + this
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    # pandas is imported lazily inside ``to_dataframe``.
    import pandas as pd

#: kN/mm^2 (GPa) -> MPa, matching the experimental processed stress unit.
_GPA_TO_MPA: float = 1000.0


@dataclass(frozen=True)
class SimStressStrain:
    """
    Post-processed simulation stress-strain response.

    Attributes
    ----------
    time : numpy.ndarray
        Output time base (ms).
    displacement : numpy.ndarray
        Mean loading-face Z displacement (mm).
    force : numpy.ndarray
        Summed back-face Z reaction force (kN).
    strain, stress : numpy.ndarray
        Engineering strain (-) and stress (MPa).
    true_strain, true_stress : numpy.ndarray
        True strain (-) and stress (MPa).
    """

    time: np.ndarray
    displacement: np.ndarray
    force: np.ndarray
    strain: np.ndarray
    stress: np.ndarray
    true_strain: np.ndarray
    true_stress: np.ndarray

    def to_dataframe(self) -> "pd.DataFrame":
        """
        Return the response as a pandas DataFrame (for CSV export).

        Returns
        -------
        pandas.DataFrame
            One column per series on this record, in emission order.
        """
        import pandas as pd
        return pd.DataFrame({
            "time": self.time,
            "displacement": self.displacement,
            "force": self.force,
            "strain": self.strain,
            "stress": self.stress,
            "true_strain": self.true_strain,
            "true_stress": self.true_stress,
        })


def compute_stress_strain(
    time: np.ndarray,
    displacement_z: np.ndarray,
    force_z: np.ndarray,
    *,
    specimen_height_mm: float,
    specimen_area_mm2: float,
    stress_unit_scale: float = _GPA_TO_MPA,
) -> SimStressStrain:
    """
    Reduce loading-face displacement + back-face force to stress-strain.

    Pure NumPy — no solver dependency. Mirrors the reference notebook's
    reduction.

    Parameters
    ----------
    time : numpy.ndarray
        Output time base.
    displacement_z : numpy.ndarray
        Mean loading-face Z displacement per output state (mm). Negative
        in compression (the loading face moves into the specimen).
    force_z : numpy.ndarray
        Summed back-face Z reaction force per output state (kN).
    specimen_height_mm : float
        Original specimen height along the loading (Z) axis (mm).
    specimen_area_mm2 : float
        Original specimen cross-sectional area (mm^2).
    stress_unit_scale : float, optional
        Multiplier applied to ``force / area`` (default 1000 = GPa->MPa).

    Returns
    -------
    SimStressStrain

    Raises
    ------
    ValueError
        If ``specimen_height_mm`` or ``specimen_area_mm2`` is non-positive,
        or the three input arrays differ in length.
    """
    if specimen_height_mm <= 0:
        raise ValueError(f"specimen_height_mm must be positive, got {specimen_height_mm}")
    if specimen_area_mm2 <= 0:
        raise ValueError(f"specimen_area_mm2 must be positive, got {specimen_area_mm2}")

    time = np.asarray(time, dtype=np.float64)
    displacement_z = np.asarray(displacement_z, dtype=np.float64)
    force_z = np.asarray(force_z, dtype=np.float64)
    if not (len(time) == len(displacement_z) == len(force_z)):
        raise ValueError(
            "time, displacement_z, force_z must be the same length "
            f"({len(time)}, {len(displacement_z)}, {len(force_z)})"
        )

    # Engineering strain: compressive displacement is negative, so -disp/H
    # yields positive compressive strain.
    strain = -displacement_z / specimen_height_mm
    stress = (force_z / specimen_area_mm2) * stress_unit_scale

    # True strain/stress (valid while 1 - strain > 0; clip to avoid log of
    # a non-positive argument once the specimen has compressed past unity
    # strain, which is unphysical but can appear in late, diverged states).
    one_minus = np.clip(1.0 - strain, 1.0e-12, None)
    true_strain = -np.log(one_minus)
    true_stress = stress * one_minus

    return SimStressStrain(
        time=time,
        displacement=displacement_z,
        force=force_z,
        strain=strain,
        stress=stress,
        true_strain=true_strain,
        true_stress=true_stress,
    )


def read_binout_series(
    binout_path: str | Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Read ``(time, mean loading-face disp_z, summed back-face force_z)``.

    Gated: needs a real ``binout`` plus a reader. Prefers ``lasso.dyna.
    Binout``, which parses the LSDA file in-process; falls back to
    ``ansys.dpf.core`` (:func:`_read_binout_series_dpf`) when lasso is
    absent. DPF needs a *server* — a unified Ansys install or the
    ``ansys-dpf-server-*`` wheels — which a standalone LS-DYNA
    workstation does not have, so the lasso path is the one that works
    there. Both return the same three series.

    Parameters
    ----------
    binout_path : str or Path
        Path to the solver ``binout``.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
        ``(time, displacement_z, force_z)`` — feed to
        :func:`compute_stress_strain`.
    """
    try:
        from lasso.dyna import Binout
    except ImportError:
        return _read_binout_series_dpf(binout_path)

    binout = Binout(str(binout_path))
    branches = set(binout.read())
    missing = {"nodout", "nodfor"} - branches
    if missing:
        raise ValueError(
            f"binout {binout_path} has no {'/'.join(sorted(missing))} branch "
            f"(present: {sorted(branches)}). The deck must request "
            "*DATABASE_NODOUT and *DATABASE_NODFOR."
        )

    # nodout: the *DATABASE_HISTORY_NODE_SET loading face. Mean over its
    # nodes — the face is driven as a rigid plane, so the mean is the
    # face displacement rather than a smoothing of dissimilar values.
    time = np.asarray(binout.read("nodout", "time"), dtype=np.float64)
    disp_z = np.asarray(
        binout.read("nodout", "z_displacement"), dtype=np.float64,
    ).mean(axis=1)

    # nodfor: the *DATABASE_NODAL_FORCE_GROUP back face. ``z_total`` is
    # the solver's own per-state sum over the group, so it is read
    # directly instead of re-summing ``z_force``.
    force_z = np.asarray(binout.read("nodfor", "z_total"), dtype=np.float64)

    if not (len(time) == len(disp_z) == len(force_z)):
        raise ValueError(
            "binout nodout/nodfor states are misaligned "
            f"(time {len(time)}, disp {len(disp_z)}, force {len(force_z)}); "
            "both databases must share one output interval."
        )
    _reject_diverged(binout_path, time, disp_z, force_z)
    return time, disp_z, force_z


def _reject_diverged(
    binout_path: str | Path,
    time: np.ndarray,
    disp_z: np.ndarray,
    force_z: np.ndarray,
) -> None:
    """
    Raise when the solver output carries a numerical divergence.

    LS-DYNA does not always fail loudly on one. A material whose sound
    speed collapses sends the element time step running away (observed:
    1.1e-5 -> 1.7e-2 ms, so the job "finishes" in 616 cycles instead of
    ~10900), and the nodal forces go NaN — yet the solver still prints
    ``Normal termination`` and ``*** termination time reached ***``,
    because its own NaN trap (``*CONTROL_SOLUTION`` ``ISNAN``) is off by
    default. Without this check the runner reduces the NaN into a
    stress-strain CSV, writes a ``Completed`` bundle, and the garbage is
    indistinguishable from a good run downstream.

    Parameters
    ----------
    binout_path : str or Path
        Only used to name the offending run in the message.
    time, disp_z, force_z : numpy.ndarray
        The three reduced series.

    Raises
    ------
    ValueError
        When any series holds a NaN or infinity.
    """
    for name, series in (("time", time), ("displacement", disp_z), ("force", force_z)):
        bad = int((~np.isfinite(series)).sum())
        if bad:
            raise ValueError(
                f"Solver output diverged: {bad}/{len(series)} non-finite "
                f"{name} values in {binout_path}. LS-DYNA reports normal "
                "termination for these, so treat the run as failed and "
                "check the cycle count in `messag` against a healthy run."
            )


def _read_binout_series_dpf(
    binout_path: str | Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    ``read_binout_series`` via ``ansys.dpf.core`` (needs a DPF server).

    The original reader, kept for machines with a unified Ansys install.
    DPF concatenates the two branches into a single time-frequency
    support, so the nodout and nodfor states arrive interleaved and the
    ``[::2]`` de-interleaves them — an artefact of that flattening, not
    of the two databases running at different intervals.

    Parameters
    ----------
    binout_path : str or Path
        Path to the solver ``binout``.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
        ``(time, displacement_z, force_z)``.
    """
    import ansys.dpf.core as dpf

    ds = dpf.DataSources(str(binout_path))
    model = dpf.Model(ds)

    time_values = model.metadata.time_freq_support.time_frequencies.data
    time = np.asarray(time_values)[::2]

    disp = model.results.nodout_displacement_z().eval()
    disp_z = np.mean(
        np.column_stack([disp[i].data for i in range(len(disp))]), axis=1,
    )

    force = model.results.nodfor_force_z().eval()
    force_z = np.sum(
        np.column_stack([force[i].data for i in range(len(force))]), axis=1,
    )
    return time, disp_z, force_z
