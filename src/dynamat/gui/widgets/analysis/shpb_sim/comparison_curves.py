"""
Experiment vs. simulation true stress-strain curves for one specimen.

Role
----
The Qt-free data layer behind the FEA Batch Runner's comparison plot.
Loads a specimen's experimental true stress-strain curve (from the
processed SHPB parquet) and its simulated one (from the latest completed
SimRun's stress-strain CSV) so the plot panel can overlay them. Keeping
this Qt-free makes the loading + column logic unit-testable.

Curve sources
-------------
- Experiment: ``processed/*_SHPBTest_processed.parquet`` columns
  ``true_strain_3w`` (x) + ``true_stress_1w`` (y) — the canonical SHPB
  pairing used elsewhere in the platform.
- Simulation: the highest-numbered ``{id}_SimRun_NNN/processed/
  *_stress_strain.csv`` (a CSV exists only for a Completed run) columns
  ``true_strain`` (x) + ``true_stress`` (y).

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.sim.postprocess` — wrote the sim CSV
- :mod:`dynamat.gui.widgets.analysis.shpb_sim.fea_batch_runner_widget` —
  the Qt consumer that plots these curves
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)

#: Experiment parquet columns (x, y) — true strain (3-wave) + stress (1-wave).
_EXP_STRAIN_COL = "true_strain_3w"
_EXP_STRESS_COL = "true_stress_1w"
#: Simulation CSV columns (x, y).
_SIM_STRAIN_COL = "true_strain"
_SIM_STRESS_COL = "true_stress"


@dataclass(frozen=True)
class ComparisonCurves:
    """
    One specimen's experiment + (optional) simulation true stress-strain.

    Attributes
    ----------
    specimen_id : str
        The specimen these curves belong to.
    exp_strain, exp_stress : numpy.ndarray
        Experimental true strain / stress (MPa), NaN rows dropped.
    sim_strain, sim_stress : numpy.ndarray or None
        Simulated true strain / stress (MPa) from the latest completed run,
        or ``None`` when the specimen has no completed SimRun.
    sim_run_name : str or None
        The SimRun folder name the sim curve came from (e.g.
        ``DYNML-SS316-0001_SimRun_001``).
    """

    specimen_id: str
    exp_strain: np.ndarray
    exp_stress: np.ndarray
    sim_strain: np.ndarray | None
    sim_stress: np.ndarray | None
    sim_run_name: str | None

    @property
    def has_sim(self) -> bool:
        """True when a simulated curve is present."""
        return self.sim_strain is not None


def _finite_xy(x, y) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    m = np.isfinite(x) & np.isfinite(y)
    return x[m], y[m]


def _load_experiment(specimen_dir) -> tuple[np.ndarray, np.ndarray] | None:
    """Read the experimental true stress-strain from the processed parquet."""
    parquet = next(specimen_dir.glob("processed/*_SHPBTest_processed.parquet"), None)
    if parquet is None:
        return None
    try:
        import pandas as pd
        df = pd.read_parquet(parquet)
    except Exception as exc:
        logger.warning("Could not read experiment parquet %s: %s", parquet, exc)
        return None
    if _EXP_STRAIN_COL not in df.columns or _EXP_STRESS_COL not in df.columns:
        return None
    x, y = _finite_xy(df[_EXP_STRAIN_COL], df[_EXP_STRESS_COL])
    return (x, y) if len(x) else None


def _latest_sim_csv(specimen_dir):
    """Highest-numbered SimRun's stress-strain CSV (Completed run), or None."""
    candidates = sorted(
        specimen_dir.glob("*_SimRun_*/processed/*_stress_strain.csv")
    )
    return candidates[-1] if candidates else None


def _load_simulation(specimen_dir) -> tuple[np.ndarray, np.ndarray, str] | None:
    """Read the latest completed sim curve + its SimRun folder name."""
    csv = _latest_sim_csv(specimen_dir)
    if csv is None:
        return None
    try:
        import pandas as pd
        df = pd.read_csv(csv)
    except Exception as exc:
        logger.warning("Could not read sim CSV %s: %s", csv, exc)
        return None
    if _SIM_STRAIN_COL not in df.columns or _SIM_STRESS_COL not in df.columns:
        return None
    x, y = _finite_xy(df[_SIM_STRAIN_COL], df[_SIM_STRESS_COL])
    if not len(x):
        return None
    # csv -> .../{SimRun_NNN}/processed/file.csv ; the run folder is parents[1]
    run_name = csv.parents[1].name
    return x, y, run_name


def load_comparison_curves(specimen_id: str) -> ComparisonCurves | None:
    """
    Load a specimen's experiment + latest-sim true stress-strain curves.

    Parameters
    ----------
    specimen_id : str
        Specimen folder id (e.g. ``DYNML-SS316-0001``).

    Returns
    -------
    ComparisonCurves or None
        ``None`` when the specimen folder is absent or has no experimental
        curve (nothing to plot). ``has_sim`` is ``False`` when there is an
        experiment but no completed SimRun yet.
    """
    from dynamat.config import config

    specimen_dir = config.resolve_specimen_dir(specimen_id)
    if not specimen_dir.exists():
        return None
    exp = _load_experiment(specimen_dir)
    if exp is None:
        return None
    sim = _load_simulation(specimen_dir)
    return ComparisonCurves(
        specimen_id=specimen_id,
        exp_strain=exp[0], exp_stress=exp[1],
        sim_strain=sim[0] if sim else None,
        sim_stress=sim[1] if sim else None,
        sim_run_name=sim[2] if sim else None,
    )
