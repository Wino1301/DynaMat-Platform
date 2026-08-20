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
``binout`` (:func:`read_binout_series`) needs ``ansys.dpf.core`` + a real
solver output and is imported lazily / gated.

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

    Gated: needs ``ansys.dpf.core`` and a real ``binout``. Mirrors the
    reference notebook — ``nodout_displacement_z`` averaged across the
    loading-face history nodes, ``nodfor_force_z`` summed across the
    back-face force group.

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
    import ansys.dpf.core as dpf

    ds = dpf.DataSources(str(binout_path))
    model = dpf.Model(ds)

    time_values = model.metadata.time_freq_support.time_frequencies.data
    # nodout writes at 2x the nodfor cadence in the reference setup; take
    # every other state so the series align (kept faithful to the notebook).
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
