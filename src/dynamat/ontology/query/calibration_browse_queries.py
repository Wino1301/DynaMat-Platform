"""CalibrationBrowseQueries — Model Browser run discovery.

Role
----
Production ``query_fn`` for :class:`CalibrationLauncherPage` /
:class:`CalibrationBrowsePanel`.  Walks ``Config.CALIBRATION_DIR/
<material>/{single_seed,ensemble}/`` and parses each run's
parameter-card + activity TTL into a :class:`CalibrationRunSummary`.

Why isolated parsing
--------------------
Calibration TTLs live under ``user_data/calibration/`` and are not
loaded into the central :class:`OntologyManager` RDF graph at startup
(they're run-time outputs, not catalog individuals).  Each summary
parses two small TTL files into per-call :class:`rdflib.Graph`
instances — the same approach
:mod:`...strength_model_calibration.state._run_folder_loader` uses for
single-run reconstruction, applied at directory-listing scale.

Material directory resolution mirrors the writer's slug rule
(:func:`...state.calibration_writer.resolve_calibration_destination`):
``rdfs:label`` of the material URI is sluggified the same way the
writer does at export time.  Duplicated locally (5 lines) to keep
``ontology/`` free of imports from ``gui/``.

Ontology Terms
--------------
- ``dyn:JCParameterCard`` / ``dyn:ZAParameterCard`` and the ensemble
  siblings ``dyn:EnsembleParameterCard`` / ``dyn:ZAEnsembleParameterCard``
  — parameter-card root types (``rdf:type`` filter).
- ``dyn:JCCalibrationActivity`` / ``dyn:ZACalibrationActivity`` and the
  ensemble siblings ``dyn:EnsembleCalibrationActivity`` /
  ``dyn:ZAEnsembleCalibrationActivity`` — activity root types (the family
  variant is resolved per run from its card).
- ``dyn:forMaterial`` — material filter on the card.
- ``dyn:hasMethod`` — calibration method on the activity.
- ``dyn:hasEnsembleSize`` — seed count on ensemble cards.
- ``dyn:isActive`` — active-flag glyph in the Active column.
- ``dyn:SHA256_ValueDigest`` — the checksum of the card's values, computed
  from the card as parsed here (:mod:`dynamat.ontology.card_digest`).
- ``dyn:hasApplicableStrainRange`` / ``dyn:hasApplicableStrainRateRange`` /
  ``dyn:hasApplicableTstarRange`` — the ranges the card applies over,
  read by :func:`~dynamat.models.calibration.io.applicability.read_ranges`
  into ``applicability``.
- ``dyn:hasSeed`` — seed integer on single-seed cards
  (informational; not surfaced in the table).
- the resolved model's parameter predicates — JC
  (``dyn:hasJCYieldStrength`` / ``dyn:hasHardeningConstant`` / …) or ZA
  (``dyn:hasZAYieldStrength`` / ``dyn:hasZA_C2`` / …) QV BNodes.  The model
  is resolved per card by :func:`resolve_card_model` (ZA detected by
  ``dyn:hasZAYieldStrength``; FCC vs BCC by ``dyn:hasZA_C6``).
- ``qudt:numericValue`` — scalar extraction from each parameter QV BNode.
- ``qudt:standardUncertainty`` — per-parameter uncertainty on the same
  QV BNode; Hessian SE on a single-seed card, across-seed IQR on an
  ensemble consensus card.  Rendered as the ``± u`` term in the
  launcher's parameter table.
- ``prov:startedAtTime`` — drives the Timestamp column.
- ``prov:wasInformedBy`` / ``prov:used`` — the run's tests, counted as
  ``n_tests`` (:func:`~dynamat.ontology.run_inputs.run_tests`).
- ``dqv:computedOn`` — skipped: a card's values over its validation set.
- ``dqv:hasQualityMeasurement`` / ``dqv:isMeasurementOf`` /
  ``dqv:value`` — walked on the parameter card to extract the metrics
  in :data:`_BROWSE_METRIC_MAP`: the six model-agnostic fit metrics
  (``dyn:RMSEMetric`` / ``dyn:NRMSEMetric`` / ``dyn:CCCMetric`` /
  ``dyn:MeanBiasMetric`` / ``dyn:MaxAbsErrorMetric`` /
  ``dyn:ResidualAutocorrDataMetric``) plus the seven
  ``dyn:Surface*Metric`` Surface Physicality gate values PINN runs
  write (absent on older cards).  Ensemble consensus cards carry the
  same six fit metrics directly (written from ``assess_consensus``),
  so both run types are read the same way — see the ``metric_basis``
  note in :func:`_parse_run` for what each set actually scored.

Related Modules
---------------
- :mod:`...strength_model_calibration.widgets.calibration_browse_panel`
  — declares :class:`CalibrationRunSummary`; consumed by
  :class:`CalibrationBrowsePanel`.
- :mod:`...strength_model_calibration.state._run_folder_loader` —
  single-run reconstruction parser; this module is the cohort-listing
  counterpart.
- :mod:`...models.calibration_io.ttl_writer` /
  :mod:`...models.calibration_io.ensemble_writer` — the writers
  whose output this module parses.

Public API
----------
- :class:`CalibrationBrowseQueries`
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING

from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, RDFS

from ...models.constitutive import ConstitutiveModel, get_model
from ..card_digest import card_value_digest
from ..core.namespace_manager import NamespaceManager
from ..run_inputs import run_tests

if TYPE_CHECKING:
    from ..manager import OntologyManager
    from ...gui.widgets.analysis.strength_model_calibration.widgets.calibration_browse_panel import (
        CalibrationRunSummary,
    )

logger = logging.getLogger(__name__)


DYN = Namespace("https://dynamat.utep.edu/ontology#")
QUDT = Namespace("http://qudt.org/schema/qudt/")
PROV = Namespace("http://www.w3.org/ns/prov#")
DQV = Namespace("http://www.w3.org/ns/dqv#")

#: ``dyn:*Metric`` local name -> browse-table metric key.  The six
#: model-agnostic fit metrics every parameter card writes — the same
#: set (and the same keys) as
#: :data:`...calibration.io.quality_metrics.QUALITY_METRICS` writes on
#: every card (fit, PINN and consensus), minus
#: the ``_median`` suffix the summary dicts carry — plus the seven
#: Surface Physicality gate metrics PINN runs write.  The first six
#: keys must match
#: :data:`...widgets.calibration_browse_panel.METRIC_COLUMNS`; the
#: gate keys are read by the ensemble merge's member screening and
#: carried (not rendered) by the browse table.
_BROWSE_METRIC_MAP: dict[str, str] = {
    "RMSEMetric":                  "RMSE",
    "NRMSEMetric":                 "NRMSE",
    "CCCMetric":                   "CCC",
    "MeanBiasMetric":              "mean_bias",
    "MaxAbsErrorMetric":           "max_abs_error",
    "ResidualAutocorrDataMetric":  "rho_e",
    # Surface Physicality gate (PINN runs exported after the gate
    # landed; absent on older cards).  ``surface_gate`` is the 1.0/0.0
    # ensemble-merge acceptance flag.
    "SurfaceRateInversionMetric":  "surface_rate_inversions",
    "SurfaceInversionDepthMetric": "surface_max_inversion_depth_mpa",
    "SurfaceRateSpreadMetric":     "surface_rate_spread_frac",
    "SurfaceFEpsMonotoneMetric":   "surface_f_eps_monotone",
    "SurfaceFRateMonotoneMetric":  "surface_f_rate_fall",
    "SurfaceFTempDirectionMetric": "surface_f_temp_ratio",
    "SurfaceFTempReboundMetric":   "surface_f_temp_rebound",
    "SurfaceDeltaSwingMetric":     "surface_delta_swing_mpa",
    "SurfaceDeltaDominanceMetric": "surface_delta_dominance",
    "SurfaceDeltaNonlinearityMetric": "surface_delta_nonlinearity",
    "SurfaceDeltaRateOrderMetric": "surface_delta_rate_order",
    "SurfaceDeltaStrainReversalMetric": "surface_delta_strain_reversal",
    "SurfaceDeltaBandCrossingMetric":   "surface_delta_band_crossings",
    "SurfaceDeltaKneeShareMetric":      "surface_delta_knee_share",
    "SurfaceBackboneRateShareMetric":   "surface_backbone_rate_share",
    "SurfaceBackboneStrainShareMetric": "surface_backbone_strain_share",
    "SurfaceForwardBiasShareMetric":    "surface_forward_bias_share",
    "SurfaceForwardBiasMetric":         "surface_forward_bias_mpa",
    "SurfaceSolverRMSEMetric":          "surface_solver_rmse_mpa",
    "SurfaceSolverFastRMSERatioMetric": "surface_solver_fast_rmse_ratio",
    "SurfaceSolverEarlyRateTrendMetric": "surface_solver_early_rate_trend",
    "SurfaceSolverLateRateTrendMetric": "surface_solver_late_rate_trend",
    "SurfacePhase1ThermalRatioMetric":  "surface_phase1_thermal_ratio",
    "SurfaceGateMetric":           "surface_gate",
}

#: QUDT's dimensionless unit.  Parameters mapped to it (JC ``n``/``C``/
#: ``m``, ZA ``m``/``n``) render with no unit — see :func:`_unit_symbol`
#: for why the check is symbol-based rather than URI-equality only.
_DIMENSIONLESS_UNIT = "unit:UNITLESS"

#: ``dyn:hasMethod`` local name of the PINN calibration method.  A
#: single-seed run of this method is the one case where the card's fit
#: metrics score the trained network rather than the analytic model —
#: see the ``metric_basis`` note in :func:`_parse_run`.
_PINN_METHOD_LOCAL = "PINN"


def resolve_card_model(card_graph: Graph, card_uri: URIRef) -> ConstitutiveModel:
    """Resolve the constitutive model a parameter card was written with.

    Detects by **predicate presence** (not the card RDF class, so it also
    works for an ``EnsembleParameterCard`` carrying ZA params): a ZA card
    carries ``dyn:hasZAYieldStrength``; the FCC/BCC variant is then
    distinguished by the BCC-only ``dyn:hasZA_C6`` (FCC omits C6).  Falls
    back to Johnson-Cook.

    Shared with the wizard-reload parser
    (:mod:`...strength_model_calibration.state._run_folder_loader`), which
    only needs the resolved model's ``family`` to re-load the dataset under
    the right model; this is the single predicate-detection rule for both
    the cohort listing and single-run reconstruction.

    Parameters
    ----------
    card_graph : rdflib.Graph
        Parsed parameter-card TTL.
    card_uri : rdflib.URIRef
        The card individual within that graph.

    Returns
    -------
    ConstitutiveModel
        The registry descriptor matching the card's predicates —
        ``zerilli_armstrong_bcc`` / ``zerilli_armstrong_fcc`` for a ZA
        card, otherwise Johnson-Cook as the fallback.
    """
    is_za = _first_object(card_graph, card_uri, DYN.hasZAYieldStrength) is not None
    if not is_za:
        return get_model("johnson_cook")
    has_c6 = _first_object(card_graph, card_uri, DYN.hasZA_C6) is not None
    return get_model(
        "zerilli_armstrong_bcc" if has_c6 else "zerilli_armstrong_fcc"
    )


def _material_slug(name: str | None) -> str:
    """Sluggify a material display name for the on-disk directory.

    Mirrors ``calibration_writer._material_slug`` byte-for-byte;
    duplicated here so :mod:`ontology.query` doesn't import from
    :mod:`gui.widgets`.
    """
    if not name:
        return "unknown"
    cleaned = re.sub(r"\s+", "_", name.strip())
    cleaned = re.sub(r"[^A-Za-z0-9_\-]", "", cleaned)
    return cleaned or "unknown"


class CalibrationBrowseQueries:
    """Discover calibration runs on disk and emit Model Browser rows.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Used to resolve prefixed material URIs and look up the
        material's ``rdfs:label`` for slug derivation.
    calibration_root : pathlib.Path or None, optional
        Override for the calibration output root.  Defaults to both
        roots from :meth:`dynamat.config.Config.calibration_roots`
        (the syncable tree plus the restricted export-controlled twin)
        so runs on flagged materials are listed like any other.

    Notes
    -----
    The instance is stateless beyond its two construction arguments —
    every call to :meth:`list_runs_for_material` re-walks the disk.
    The wizard's launcher only calls this on material-combo changes
    so the I/O cost is bounded by user interaction, not redraws.
    """

    def __init__(
        self,
        ontology_manager: "OntologyManager",
        calibration_root: "Path | None" = None,
    ):
        self._om = ontology_manager
        if calibration_root is None:
            from dynamat.config import config
            self._calibration_roots: tuple[Path, ...] = tuple(
                Path(p) for p in config.calibration_roots()
            )
        else:
            self._calibration_roots = (Path(calibration_root),)

    def list_runs_for_material(
        self, material_uri: str,
    ) -> list["CalibrationRunSummary"]:
        """Return every calibration run on disk for ``material_uri``.

        Walks ``<root>/<slug>/single_seed/*/`` then
        ``<root>/<slug>/ensemble/*/`` and parses each run's
        parameter-card + activity TTL.  Runs whose
        ``dyn:forMaterial`` does not match the resolved URI are
        skipped (defensive — the directory tree is keyed by slug so
        cross-material contamination shouldn't happen, but a manual
        copy could put a foreign card under the wrong slug).

        Failures parsing any individual run are logged at WARNING and
        the row is dropped — one corrupt TTL must not blank the
        whole table.

        Parameters
        ----------
        material_uri : str
            Material URI in prefixed (``dyn:A356``) or full form.

        Returns
        -------
        list[CalibrationRunSummary]
            Insertion-ordered list (single-seed runs first, then
            ensemble); the panel re-sorts via the user-selected
            column header.  Empty when the material has no runs or
            the calibration root is absent.
        """
        from ...gui.widgets.analysis.strength_model_calibration.widgets.calibration_browse_panel import (
            CalibrationRunSummary,
        )

        if not material_uri:
            return []
        try:
            resolved = str(
                self._om.namespace_manager.resolve_prefixed_uri(material_uri)
            )
        except Exception as exc:
            logger.warning("Could not resolve material URI %s: %s", material_uri, exc)
            return []

        slug = self._slug_for_material(resolved)
        summaries: list[CalibrationRunSummary] = []
        for calibration_root in self._calibration_roots:
            material_root = calibration_root / slug
            if not material_root.is_dir():
                logger.debug(
                    "No calibration runs at %s for material %s",
                    material_root, resolved,
                )
                continue

            for sub_name, is_ensemble in (("single_seed", False), ("ensemble", True)):
                sub = material_root / sub_name
                if not sub.is_dir():
                    continue
                for run_dir in sorted(sub.iterdir()):
                    if not run_dir.is_dir():
                        continue
                    summary = _parse_run(
                        run_dir, resolved, is_ensemble,
                        qudt_manager=getattr(self._om, "qudt_manager", None),
                    )
                    if summary is not None:
                        summaries.append(summary)
        return summaries

    def _slug_for_material(self, material_uri: str) -> str:
        """Derive the on-disk slug from a resolved material URI.

        Prefers the platform's ``rdfs:label`` (matches the writer's
        ``state.material_name`` source).  Falls back to the URI's
        local name when no label is bound — common for ad-hoc
        materials authored without an ``rdfs:label``.
        """
        graph = getattr(self._om, "graph", None)
        label: str | None = None
        if graph is not None:
            for obj in graph.objects(URIRef(material_uri), RDFS.label):
                label = str(obj)
                break
        if not label:
            label = NamespaceManager.extract_local_name(material_uri)
        return _material_slug(label)


def _parse_run(
    run_dir: Path,
    material_uri: str,
    is_ensemble: bool,
    qudt_manager=None,
) -> "CalibrationRunSummary | None":
    """Build one :class:`CalibrationRunSummary` from a run directory.

    Returns ``None`` (silently) when the directory is missing either
    artefact, the parameter card's ``dyn:forMaterial`` doesn't match,
    or either TTL fails to parse — the listing tolerates partial /
    corrupt runs and surfaces the rest of the cohort.

    Parameters
    ----------
    run_dir : pathlib.Path
        One run folder under ``<material>/{single_seed,ensemble}/``.
    material_uri : str
        Resolved material URI; a card whose ``dyn:forMaterial``
        disagrees is skipped.
    is_ensemble : bool
        Which subtree the folder came from.  Selects the card /
        activity RDF classes and the metric basis.
    qudt_manager : QUDTManager or None, optional
        Used to resolve each parameter's unit symbol for the launcher's
        parameter table.  ``None`` leaves ``param_units`` empty and the
        table renders an em-dash in the Unit column.

    Notes
    -----
    **Metric basis.**  All three run flavours write the same six DQV
    fit metrics, but they do not score the same predictor.  A PINN
    single-seed card's metrics come from
    :meth:`ModelAssessor.assess`, which scores the trained *network
    surface* against the experiments.  A SimplifiedFit card scores its
    analytic parameter vector, and an ensemble consensus card scores
    the aggregated analytic vector (``assess_consensus``).  The
    ``metric_basis`` field records which, so the launcher's comparison
    table can say so rather than implying the numbers are
    interchangeable.
    """
    from ...gui.widgets.analysis.strength_model_calibration.widgets.calibration_browse_panel import (
        BASIS_MODEL,
        BASIS_NN_SURFACE,
        CalibrationRunSummary,
    )
    from ...models.calibration.io.applicability import read_ranges

    # Both single-seed and ensemble runs use ``*_calibration_activity.ttl``
    # on disk — the ensemble runner emits ``calibration_activity.ttl``
    # and the GUI finalize step prefix-renames to
    # ``<run_name>_calibration_activity.ttl``.  Dispatch is by the
    # parent directory (``single_seed/`` vs ``ensemble/``), not the
    # filename suffix.
    activity_files = sorted(run_dir.glob("*_calibration_activity.ttl"))
    card_files = sorted(run_dir.glob("*_parameter_card.ttl"))
    if not activity_files or not card_files:
        return None

    try:
        activity_graph = Graph().parse(activity_files[0], format="turtle")
        card_graph = Graph().parse(card_files[0], format="turtle")
    except Exception as exc:
        logger.warning("Could not parse calibration TTL in %s: %s", run_dir, exc)
        return None

    # Single-seed and ensemble cards are each JC *or* ZA (sibling classes);
    # the predicate-based model resolution below works on either.
    if is_ensemble:
        card_uri = (
            _first_subject_of_type(card_graph, DYN.EnsembleParameterCard)
            or _first_subject_of_type(card_graph, DYN.ZAEnsembleParameterCard)
        )
    else:
        card_uri = (
            _first_subject_of_type(card_graph, DYN.JCParameterCard)
            or _first_subject_of_type(card_graph, DYN.ZAParameterCard)
        )
    if card_uri is None:
        return None

    for_material = _first_object(card_graph, card_uri, DYN.forMaterial)
    if for_material is not None and str(for_material) != material_uri:
        return None

    # Resolve the model from the card (predicate-based) so the activity-type
    # lookup picks the matching family — JC and ZA write sibling activity
    # classes (dyn:JCCalibrationActivity / dyn:ZACalibrationActivity, and the
    # ensemble parallels).
    card_model = resolve_card_model(card_graph, card_uri)
    activity_class = (
        card_model.ensemble_activity_class if is_ensemble
        else card_model.activity_class
    )
    activity_uri = _first_subject_of_type(
        activity_graph, _dyn_uri(activity_class),
    )

    method_uri = (
        _first_object(activity_graph, activity_uri, DYN.hasMethod)
        if activity_uri is not None else None
    )
    method_label = (
        NamespaceManager.extract_local_name(str(method_uri))
        if method_uri is not None else "—"
    )

    is_active_lit = _first_object(card_graph, card_uri, DYN.isActive)
    is_active = (
        bool(is_active_lit.toPython()) if isinstance(is_active_lit, Literal) else False
    )

    timestamp = ""
    if activity_uri is not None:
        ts_lit = _first_object(activity_graph, activity_uri, PROV.startedAtTime)
        if isinstance(ts_lit, Literal):
            timestamp = str(ts_lit)

    n_seeds = 1
    if is_ensemble:
        size_lit = _first_object(card_graph, card_uri, DYN.hasEnsembleSize)
        if isinstance(size_lit, Literal):
            try:
                n_seeds = int(size_lit.toPython())
            except (TypeError, ValueError):
                pass

    # Read the fitted parameters via the resolved model's writer-side map
    # (JC: A/B/n/C/m; ZA: C1…/m or C1…/n).  The field keeps its jc_params
    # name for back-compat; model_key tells consumers which set it holds.
    # ``card_model`` resolved above (drives the activity-type lookup too).
    # Insertion order is the model's canonical parameter order, which is
    # the order the launcher's parameter table lists rows in.
    jc_params: dict[str, float] = {}
    param_uncertainty: dict[str, float] = {}
    param_units: dict[str, str] = {}
    for param, (local, _qk, unit) in card_model.param_map.items():
        qv = _first_object(card_graph, card_uri, DYN[local])
        if qv is None:
            continue
        value = _first_float(card_graph, qv, QUDT.numericValue)
        if value is None:
            continue
        jc_params[param] = value
        std_u = _first_float(card_graph, qv, QUDT.standardUncertainty)
        if std_u is not None:
            param_uncertainty[param] = std_u
        symbol = _unit_symbol(unit, qudt_manager)
        if symbol:
            param_units[param] = symbol

    reference_strain_rate = _read_reference_strain_rate(card_graph, card_uri)

    n_tests = (
        len(run_tests(activity_graph, activity_uri)) if activity_uri is not None else 0
    )

    # Same six metrics on every card flavour — see the Notes above for
    # what each of them scored.
    metrics = _read_dqv_metrics(card_graph, card_uri)
    if not metrics:
        metric_basis = ""
    elif is_ensemble or method_label != _PINN_METHOD_LOCAL:
        metric_basis = BASIS_MODEL
    else:
        metric_basis = BASIS_NN_SURFACE

    return CalibrationRunSummary(
        run_dir=run_dir,
        run_name=run_dir.name,
        method=method_label,
        is_ensemble=is_ensemble,
        n_seeds=n_seeds,
        jc_params=jc_params,
        param_uncertainty=param_uncertainty,
        param_units=param_units,
        model_key=card_model.key,
        model_label=_model_label(card_model),
        metrics=metrics,
        metric_basis=metric_basis,
        n_tests=n_tests,
        is_active=is_active,
        timestamp=timestamp,
        card_uri=str(card_uri),
        activity_uri=str(activity_uri) if activity_uri is not None else "",
        reference_strain_rate=reference_strain_rate,
        card_digest=card_value_digest(card_graph, card_uri) or "",
        applicability=read_ranges(card_graph, card_uri) or None,
    )


def _model_label(model: ConstitutiveModel) -> str:
    """Short Model-column label for a registry descriptor.

    ``"JC"`` for single-variant families, ``"ZA (FCC)"`` /
    ``"ZA (BCC)"`` where the registry key carries a variant suffix
    beyond the family name.  Derived from ``abbrev`` + the key/family
    difference rather than a per-model lookup table, so a new variant
    labels itself.
    """
    variant = model.key[len(model.family):].lstrip("_")
    abbrev = getattr(model, "abbrev", "") or model.display_name
    return f"{abbrev} ({variant.upper()})" if variant else abbrev


def _unit_symbol(unit_uri: str, qudt_manager) -> str:
    """Resolve a prefixed unit URI to its display symbol.

    Returns ``""`` for dimensionless units and for anything the QUDT
    cache cannot resolve — the launcher renders an em-dash for both,
    which is the right reading either way.  No unit strings are
    hard-coded here; the symbol comes from the QUDT vocabulary.

    The dimensionless guard is not cosmetic.  QUDT ships
    :data:`_DIMENSIONLESS_UNIT` with the symbol ``一`` (U+4E00, the CJK
    numeral one) — a genuine upstream value, not a decoding error.
    Rendering it in a Unit column beside "MPa" reads as data
    corruption, so the symbol is compared against whatever the loaded
    vocabulary says unitless looks like and dropped when it matches.
    Comparing resolved symbols rather than hard-coding the glyph keeps
    the rule correct if QUDT ever changes it.
    """
    if qudt_manager is None or not unit_uri:
        return ""
    try:
        unit = qudt_manager.get_unit_by_uri(unit_uri)
        unitless = qudt_manager.get_unit_by_uri(_DIMENSIONLESS_UNIT)
    except Exception as exc:  # noqa: BLE001 - a listing must not die on units
        logger.debug("Could not resolve unit %s: %s", unit_uri, exc)
        return ""
    if unit is None:
        return ""
    symbol = (unit.symbol or "").strip()
    if unitless is not None and symbol == (unitless.symbol or "").strip():
        return ""
    return "" if symbol in ("", "1") else symbol


def _first_float(graph: Graph, subject, predicate: URIRef) -> float | None:
    """First literal object under ``predicate``, as ``float`` or ``None``."""
    for obj in graph.objects(subject, predicate):
        if isinstance(obj, Literal):
            try:
                return float(obj.toPython())
            except (TypeError, ValueError):
                return None
    return None


def _read_dqv_metrics(graph: Graph, card_uri: URIRef) -> dict[str, float]:
    """Return the card's model-agnostic fit metrics, keyed for the table.

    Walks ``card_uri dqv:hasQualityMeasurement ?m . ?m
    dqv:isMeasurementOf ?metric . ?m dqv:value ?v`` once and keeps the
    measurements whose metric is in :data:`_BROWSE_METRIC_MAP`.
    Ensemble-only metrics (``dyn:ParamSpreadMetric`` /
    ``dyn:SurfaceUncertaintyMetric`` / ``dyn:AdequacyConcordanceMetric``)
    sit in the same DQV block and are skipped — they have no
    single-seed counterpart, so no column can compare them.  So are
    the values over the run's validation set (``dqv:computedOn``, H34):
    they share the fit's metric names, and the columns are the fit's.

    Returns
    -------
    dict[str, float]
        Subset of :data:`_BROWSE_METRIC_MAP`'s values present on the
        card.  Empty when the card carries no DQV block at all (a run
        exported before the metrics landed).
    """
    metrics: dict[str, float] = {}
    for meas in graph.objects(card_uri, DQV.hasQualityMeasurement):
        if graph.value(meas, DQV.computedOn) is not None:
            continue
        for of in graph.objects(meas, DQV.isMeasurementOf):
            key = _BROWSE_METRIC_MAP.get(
                NamespaceManager.extract_local_name(str(of))
            )
            if key is None:
                continue
            value = _first_float(graph, meas, DQV.value)
            if value is not None:
                metrics[key] = value
    return metrics


def _dyn_uri(prefixed: str) -> URIRef:
    """Resolve a ``dyn:LocalName`` prefixed string to a full URIRef.

    The registry stores activity/card classes as prefixed ``dyn:`` strings
    (e.g. ``"dyn:ZACalibrationActivity"``); the browse parser works in full
    URIRefs against the local :data:`DYN` namespace.
    """
    return DYN[prefixed.split(":", 1)[1]]


def _read_reference_strain_rate(
    card_graph: Graph, card_uri: URIRef,
) -> float | None:
    """The card's ``dyn:hasReferenceStrainRate`` numeric value (1/s), or None.

    Reads the predicate straight off *card_uri* with no card-class check,
    deliberately: this is the single reader for the reference rate, and it
    must keep working for every card class that exists now or later
    (``dyn:JCParameterCard``, ``dyn:ZAParameterCard``,
    ``dyn:EnsembleParameterCard``, ``dyn:ZAEnsembleParameterCard``, ...).

    The FEA deck resolver used to re-parse the card TTL with its own
    hardcoded list of three card classes; ``dyn:ZAEnsembleParameterCard``
    was never on it, so those cards resolved to ``None`` and shipped decks
    at the 1.0 /s default -- a silent 1700x error in a term that scales the
    flow stress. Consumers read this field off
    :class:`CalibrationRunSummary` instead of re-parsing the card.

    Parameters
    ----------
    card_graph : rdflib.Graph
        Parsed parameter-card TTL.
    card_uri : rdflib.URIRef
        The card individual within that graph.

    Returns
    -------
    float or None
        The reference strain rate in 1/s, or ``None`` when the card
        carries no such QV (older cards / rate-flat fits).
    """
    qv = _first_object(card_graph, card_uri, DYN.hasReferenceStrainRate)
    if qv is None:
        return None
    return _first_float(card_graph, qv, QUDT.numericValue)


def _first_subject_of_type(graph: Graph, type_uri: URIRef) -> URIRef | None:
    for subj in graph.subjects(RDF.type, type_uri):
        if isinstance(subj, URIRef):
            return subj
    return None


def _first_object(
    graph: Graph,
    subject: "URIRef | None",
    predicate: URIRef,
):
    if subject is None:
        return None
    for obj in graph.objects(subject, predicate):
        return obj
    return None
