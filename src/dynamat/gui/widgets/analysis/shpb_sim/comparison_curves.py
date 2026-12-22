"""
Experiment vs. simulation true stress-strain curves for one specimen.

Role
----
The Qt-free data layer behind the FEA Batch Runner's comparison plot.
Loads a specimen's experimental true stress-strain curve (from the
processed SHPB CSV) and its simulated one (from the latest completed
SimRun's stress-strain CSV) so the plot panel can overlay them. Keeping
this Qt-free makes the loading + column logic unit-testable.

Curve sources
-------------
- Experiment: ``processed/*_SHPBTest_processed.csv`` columns
  ``true_strain_3w`` (x) + ``true_stress_1w`` (y) — the canonical SHPB
  pairing used elsewhere in the platform — up to the operator's response
  end (``dyn:hasResponseEndIndex`` in the test TTL beside the CSV;
  2026-12-10), as far as the simulation's boundary curve goes.
- Simulation: **every** completed ``{id}_SimRun_NNN/processed/
  *_stress_strain.csv`` (a CSV exists only for a Completed run) columns
  ``true_strain`` (x) + ``true_stress`` (y).

Legend labels are **adaptive**: a curve is named by whichever of its two
identities actually varies across the overlay. Two dimensions travel with
a SimRun, both recorded as ``prov:used`` on its bundle:

- the **mesh model** — numerics; the model's user-set ``rdfs:label`` when
  present, else the model URI local-name;
- the **calibration card** — physics; rendered from the card URI's run
  name (``dyn:JCPINN_SS316_003_CalibCard`` → ``JC-PINN 003``).

A mesh sweep against one card therefore reads ``Mesh-A`` / ``Mesh-B``
exactly as it did before this became two-dimensional; a card comparison
on one mesh reads ``JC-PINN 003`` / ``ZA-Fit 001``; and only when both
vary does a label carry both parts. The alternative — always printing
both — spends legend width on a component that is constant in the plot
and therefore carries no information.

The dimension count is what made this necessary: two methods (PINN,
Fit) times two constitutive models (Johnson-Cook, Zerilli-Armstrong)
puts four physically distinct curves under one mesh, which the old
mesh-only label collapsed into four identical legend entries.

Ontology Terms
--------------
- ``prov:used`` — the two identities that travel with a SimRun bundle
  (mesh model and calibration card), read to build the adaptive label
- ``rdfs:label`` — the mesh model's user-set name, preferred over the
  URI local-name

Calibration-card individuals are referenced by URI only, never by class;
their local names (``dyn:JCPINN_SS316_003_CalibCard``) are parsed for the
run name rather than looked up.

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.sim.postprocess` — wrote the sim CSV
- :mod:`dynamat.gui.parsers.simulation_writer` — wrote the SimRun bundle
  whose ``prov:used`` links both identities are read from
- :mod:`dynamat.models.calibration.io.run_names` — owns the run-name
  token and its display spelling
- :mod:`dynamat.gui.widgets.analysis.shpb_sim.fea_batch_runner_widget` —
  the Qt consumer that plots these curves
"""
from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)

#: Experiment CSV columns (x, y) — true strain (3-wave) + stress (1-wave).
_EXP_STRAIN_COL = "true_strain_3w"
_EXP_STRESS_COL = "true_stress_1w"
#: Simulation CSV columns (x, y).
_SIM_STRAIN_COL = "true_strain"
_SIM_STRESS_COL = "true_stress"

# A mesh model's local name ends with its number; its files' nodes add a suffix.
_MODEL_NAME = re.compile(r"_Model_\d{3}$")

#: Separator between the card part and the mesh part of a two-part label.
_LABEL_SEP = " · "


@dataclass(frozen=True)
class SimCurve:
    """One completed SimRun's true stress-strain and its legend identity.

    Attributes
    ----------
    strain, stress : numpy.ndarray
        Simulated true strain / stress (MPa), NaN rows dropped.
    label : str
        Legend label, assigned adaptively across the whole overlay — see
        :func:`_assign_labels`. Never empty: it degrades to the SimRun
        folder name when neither identity resolves.
    run_name : str
        The SimRun folder the curve came from.
    card_label : str or None
        Display form of the calibration card this run used
        (``"JC-PINN 003"``), or ``None`` when the bundle records no card
        URI or the URI doesn't parse. Kept alongside ``label`` because
        the label is context-dependent — it omits whatever is constant
        in the overlay — so the unabridged identity would otherwise be
        unrecoverable from the curve alone.
    mesh_label : str or None
        Display form of the mesh model, on the same terms.
    """

    strain: np.ndarray
    stress: np.ndarray
    label: str
    run_name: str
    card_label: str | None = None
    mesh_label: str | None = None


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
        One per completed SimRun on the specimen, sorted by SimRun folder
        name and labelled adaptively across the set (see
        :func:`_assign_labels`); empty when no completed sim exists yet.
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
    """Read the experimental true stress-strain from the processed CSV, up to the response end."""
    path = next(specimen_dir.glob("processed/*_SHPBTest_processed.csv"), None)
    if path is None:
        return None
    try:
        import pandas as pd

        from dynamat.mechanical.shpb.io import response_end as RE
        from dynamat.ontology.payload_checksum import check_saved_file
        check_saved_file(path, RE.test_ttl_of_processed(path))
        df = pd.read_csv(path, usecols=lambda name: name in (_EXP_STRAIN_COL, _EXP_STRESS_COL))
        df = RE.cut_frame(df, RE.response_end_for_processed(path))
    except Exception as exc:
        logger.warning("Could not read experiment CSV %s: %s", path, exc)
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


def _sim_identities(run_dir) -> tuple[str | None, str | None]:
    """Read a SimRun's (mesh label, card label) from its bundle.

    One parse of the run's ``*_SimRun_*.ttl`` yields both ``prov:used``
    objects that matter for the legend:

    - the **mesh model** (local-name ending ``_Model_NNN``; its k-file's
      node, ``..._Model_NNN_KFile``, is used too and is not it), whose display
      form is its user-set ``rdfs:label`` live-looked-up from the
      model's ModelGen bundle in the same specimen folder, falling back
      to the URI local-name.  Reading the label from the model node
      rather than a value denormalised onto the SimRun keeps the model
      instance the single source of truth, so a later rename is
      reflected on existing legends.
    - the **calibration card** (``*_CalibCard``), whose display form
      comes from the run name embedded in its URI.

    Either is ``None`` when the bundle is missing, unparseable, or
    records no such link — a pre-card bundle, or a run written before
    this pairing existed.  Never raises.
    """
    ttl = next(run_dir.glob("*_SimRun_*.ttl"), None)
    if ttl is None:
        return None, None
    try:
        from rdflib import Graph, Namespace
        prov = Namespace("http://www.w3.org/ns/prov#")
        g = Graph().parse(ttl, format="turtle")
    except Exception as exc:
        logger.warning("Could not read SimRun bundle %s: %s", ttl, exc)
        return None, None

    from dynamat.models.calibration.io.run_names import (
        run_display_label, run_name_from_card_uri,
    )
    from dynamat.ontology.core.namespace_manager import NamespaceManager

    mesh_label: str | None = None
    card_label: str | None = None
    for _, _, obj in g.triples((None, prov.used, None)):
        local = NamespaceManager.extract_local_name(str(obj))
        if mesh_label is None and _MODEL_NAME.search(local):
            # run_dir is .../{specimen}/{specimen}_SimRun_NNN; the model's
            # ModelGen bundle lives one level up alongside the SimRun folder.
            mesh_label = _model_label_from_bundle(run_dir.parent, obj) or local
        elif card_label is None:
            run_name = run_name_from_card_uri(local)
            if run_name is not None:
                # A run name that doesn't parse still identifies the card
                # better than nothing — fall back to it raw.
                card_label = run_display_label(run_name) or run_name
    return mesh_label, card_label


def _assign_labels(
    identities: list[tuple[str, str | None, str | None]],
) -> list[str]:
    """Adaptive legend labels for one specimen's overlay.

    A component is printed only when it *varies* across the overlay:
    the mesh part is dropped from a single-mesh comparison, the card
    part from a single-card mesh sweep.  When neither varies — a lone
    curve, or several re-solves of the same pair — the card is preferred
    as the base name because it says what physics was solved; the mesh
    is the fallback, and the SimRun folder name the last resort.

    Labels that would still collide (re-solves of one pair) are
    disambiguated with the SimRun sequence, so no two curves in a legend
    ever read alike.

    Parameters
    ----------
    identities : list of (run_name, mesh_label, card_label)
        One entry per curve, in the order the curves will be returned.

    Returns
    -------
    list of str
        Labels aligned with *identities*.
    """
    if not identities:
        return []

    meshes = {mesh for _run, mesh, _card in identities}
    cards = {card for _run, _mesh, card in identities}
    show_mesh = len(meshes) > 1
    show_card = len(cards) > 1
    if not show_mesh and not show_card:
        # Nothing distinguishes these; name them by what they are.
        show_card = any(card is not None for _r, _m, card in identities)
        show_mesh = not show_card

    labels: list[str] = []
    for run_name, mesh, card in identities:
        parts = []
        if show_card and card:
            parts.append(card)
        if show_mesh and mesh:
            parts.append(mesh)
        labels.append(_LABEL_SEP.join(parts) if parts else run_name)

    # Disambiguate duplicates with the SimRun sequence (…_SimRun_003 →
    # "#003").  Only touches labels that actually repeat, so a unique
    # legend stays clean.
    counts = Counter(labels)
    for i, (run_name, _mesh, _card) in enumerate(identities):
        if counts[labels[i]] > 1:
            seq = run_name.rsplit("_", 1)[-1]
            labels[i] = f"{labels[i]} #{seq}"
    return labels


def _load_simulations(specimen_dir) -> list[SimCurve]:
    """Every completed SimRun's curve on the specimen, labelled, sorted.

    Two passes: read each run's curve + identities, then assign labels
    across the whole set — the adaptive rule can only be applied once
    every curve's identities are known.
    """
    import pandas as pd

    rows: list[tuple] = []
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
        mesh_label, card_label = _sim_identities(run_dir)
        rows.append((run_dir.name, mesh_label, card_label, x, y))

    labels = _assign_labels([(r[0], r[1], r[2]) for r in rows])
    return [
        SimCurve(
            strain=x, stress=y, label=label, run_name=run_name,
            card_label=card_label, mesh_label=mesh_label,
        )
        for (run_name, mesh_label, card_label, x, y), label in zip(rows, labels)
    ]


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
