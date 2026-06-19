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
- Simulation: **every** completed ``{id}_SimRun_NNN/processed/
  *_stress_strain.csv`` (a CSV exists only for a Completed run) columns
  ``true_strain`` (x) + ``true_stress`` (y). Each is labelled by the mesh
  model it used (``prov:used`` in the SimRun bundle) — the model's user-set
  ``rdfs:label`` when present, else the model URI local-name — so overlaying
  them shows which model best matches the experiment.

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.sim.postprocess` — wrote the sim CSV
- :mod:`dynamat.gui.widgets.analysis.shpb_sim.fea_batch_runner_widget` —
  the Qt consumer that plots these curves
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)

#: Experiment parquet columns (x, y) — true strain (3-wave) + stress (1-wave).
_EXP_STRAIN_COL = "true_strain_3w"
_EXP_STRESS_COL = "true_stress_1w"
#: Simulation CSV columns (x, y).
_SIM_STRAIN_COL = "true_strain"
_SIM_STRESS_COL = "true_stress"


@dataclass(frozen=True)
class SimCurve:
    """One completed SimRun's true stress-strain, labelled by its mesh model.

    Attributes
    ----------
    strain, stress : numpy.ndarray
        Simulated true strain / stress (MPa), NaN rows dropped.
    label : str
        Legend label — the mesh model's user-set ``rdfs:label`` when
        present, else the model local-name (``prov:used`` in the bundle),
        else the SimRun folder name when the model can't be resolved.
    run_name : str
        The SimRun folder the curve came from.
    """

    strain: np.ndarray
    stress: np.ndarray
    label: str
    run_name: str


@dataclass(frozen=True)
class ComparisonCurves:
    """
    One specimen's experiment + all completed simulation true stress-strains.

    Attributes
    ----------
    specimen_id : str
        The specimen these curves belong to.
    exp_strain, exp_stress : numpy.ndarray
        Experimental true strain / stress (MPa), NaN rows dropped.
    sims : list of SimCurve
        One per completed SimRun on the specimen (model-labelled), sorted by
        SimRun folder name; empty when no completed sim exists yet.
    """

    specimen_id: str
    exp_strain: np.ndarray
    exp_stress: np.ndarray
    sims: list[SimCurve] = field(default_factory=list)

    @property
    def has_sim(self) -> bool:
        """True when at least one simulated curve is present."""
        return bool(self.sims)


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


def _model_label_from_bundle(specimen_dir, model_uri) -> str | None:
    """Read a model's user label (``rdfs:label``) from its ModelGen bundle.

    Live lookup: scans the specimen folder's ``*_ModelGen_*/*_ModelGen_*.ttl``
    bundles for the one that carries *model_uri* as a subject and returns its
    ``rdfs:label`` literal.  Returns ``None`` when no bundle names the model
    or none carries a (non-empty) label — the caller then falls back to the
    model local-name.  Reading from the model node (rather than a value
    denormalised onto the SimRun) keeps the model instance the single source
    of truth, so a later rename is reflected on existing SimRun legends.
    """
    from rdflib import Graph
    from rdflib.namespace import RDFS

    for bundle in sorted(specimen_dir.glob("*_ModelGen_*/*_ModelGen_*.ttl")):
        try:
            g = Graph().parse(bundle, format="turtle")
        except Exception as exc:
            logger.warning("Could not read model bundle %s: %s", bundle, exc)
            continue
        for _, _, lbl in g.triples((model_uri, RDFS.label, None)):
            text = str(lbl).strip()
            if text:
                return text
    return None


def _sim_model_label(run_dir, fallback: str) -> str:
    """Legend label for a SimRun — its mesh model's user label or local-name.

    Parses the run's ``*_SimRun_*.ttl`` bundle for the ``prov:used`` object
    that names a mesh model (``_Model_`` in its local-name), then live-looks-up
    that model's ``rdfs:label`` (the user-set label authored on the FEA model
    form) from the model's ModelGen bundle in the same specimen folder.  Falls
    back to the model URI local-name when the model has no label, then to
    *fallback* (the run folder name) when no model can be resolved at all.
    """
    ttl = next(run_dir.glob("*_SimRun_*.ttl"), None)
    if ttl is None:
        return fallback
    try:
        from rdflib import Graph, Namespace
        prov = Namespace("http://www.w3.org/ns/prov#")
        g = Graph().parse(ttl, format="turtle")
    except Exception as exc:
        logger.warning("Could not read SimRun bundle %s: %s", ttl, exc)
        return fallback
    for _, _, obj in g.triples((None, prov.used, None)):
        local = str(obj).rsplit("#", 1)[-1].rsplit("/", 1)[-1]
        if "_Model_" in local:
            # run_dir is .../{specimen}/{specimen}_SimRun_NNN; the model's
            # ModelGen bundle lives one level up alongside the SimRun folder.
            label = _model_label_from_bundle(run_dir.parent, obj)
            return label or local
    return fallback


def _load_simulations(specimen_dir) -> list[SimCurve]:
    """Every completed SimRun's curve on the specimen, model-labelled, sorted."""
    import pandas as pd

    sims: list[SimCurve] = []
    for csv in sorted(specimen_dir.glob("*_SimRun_*/processed/*_stress_strain.csv")):
        try:
            df = pd.read_csv(csv)
        except Exception as exc:
            logger.warning("Could not read sim CSV %s: %s", csv, exc)
            continue
        if _SIM_STRAIN_COL not in df.columns or _SIM_STRESS_COL not in df.columns:
            continue
        x, y = _finite_xy(df[_SIM_STRAIN_COL], df[_SIM_STRESS_COL])
        if not len(x):
            continue
        # csv -> .../{SimRun_NNN}/processed/file.csv ; run folder is parents[1]
        run_dir = csv.parents[1]
        run_name = run_dir.name
        sims.append(SimCurve(
            strain=x, stress=y,
            label=_sim_model_label(run_dir, run_name), run_name=run_name,
        ))
    return sims


def load_comparison_curves(specimen_id: str) -> ComparisonCurves | None:
    """
    Load a specimen's experiment + all completed simulation curves.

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
    return ComparisonCurves(
        specimen_id=specimen_id,
        exp_strain=exp[0], exp_stress=exp[1],
        sims=_load_simulations(specimen_dir),
    )
