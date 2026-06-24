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
- ``dyn:hasSeed`` — seed integer on single-seed cards
  (informational; not surfaced in the table).
- the resolved model's parameter predicates — JC
  (``dyn:hasJCYieldStrength`` / ``dyn:hasHardeningConstant`` / …) or ZA
  (``dyn:hasZAYieldStrength`` / ``dyn:hasZA_C2`` / …) QV BNodes.  The model
  is resolved per card by :func:`resolve_card_model` (ZA detected by
  ``dyn:hasZAYieldStrength``; FCC vs BCC by ``dyn:hasZA_C6``).
- ``qudt:numericValue`` — scalar extraction from each parameter QV BNode.
- ``prov:startedAtTime`` — drives the Timestamp column.
- ``prov:used`` — counted as ``n_tests`` (approximate; counts every
  object the activity references, dominated by ``dyn:MechanicalTest``
  but also includes the dataset / bounds individuals).
- ``dqv:hasQualityMeasurement`` / ``dqv:isMeasurementOf`` /
  ``dqv:value`` — walked on the parameter card to extract the
  ``dyn:CCCMetric`` value for the CCC column.  Ensemble cards
  don't carry ``CCCMetric`` directly; their CCC is the median over
  the seed cards reachable via ``prov:hadMember``.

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
from ..core.namespace_manager import NamespaceManager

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
                    summary = _parse_run(run_dir, resolved, is_ensemble)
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
) -> "CalibrationRunSummary | None":
    """Build one :class:`CalibrationRunSummary` from a run directory.

    Returns ``None`` (silently) when the directory is missing either
    artefact, the parameter card's ``dyn:forMaterial`` doesn't match,
    or either TTL fails to parse — the listing tolerates partial /
    corrupt runs and surfaces the rest of the cohort.
    """
    from ...gui.widgets.analysis.strength_model_calibration.widgets.calibration_browse_panel import (
        CalibrationRunSummary,
    )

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
    jc_params: dict[str, float] = {}
    for param, (local, _qk, _unit) in card_model.param_map.items():
        qv = _first_object(card_graph, card_uri, DYN[local])
        if qv is None:
            continue
        for val in card_graph.objects(qv, QUDT.numericValue):
            if isinstance(val, Literal):
                try:
                    jc_params[param] = float(val.toPython())
                except (TypeError, ValueError):
                    pass
                break

    n_tests = (
        sum(1 for _ in activity_graph.objects(activity_uri, PROV.used))
        if activity_uri is not None else 0
    )

    if is_ensemble:
        mean_ccc = _ensemble_cohort_ccc(card_graph, card_uri, run_dir)
        log_csv_path = _ensemble_median_seed_log(card_graph, card_uri, run_dir)
    else:
        mean_ccc = _read_dqv_metric(card_graph, card_uri, DYN.CCCMetric)
        candidate_log = run_dir / "logs" / "epoch_metrics.csv"
        log_csv_path = candidate_log if candidate_log.is_file() else None

    return CalibrationRunSummary(
        run_dir=run_dir,
        run_name=run_dir.name,
        method=method_label,
        is_ensemble=is_ensemble,
        n_seeds=n_seeds,
        jc_params=jc_params,
        model_key=card_model.key,
        mean_ccc=mean_ccc,
        n_tests=n_tests,
        is_active=is_active,
        timestamp=timestamp,
        card_uri=str(card_uri),
        activity_uri=str(activity_uri) if activity_uri is not None else "",
        log_csv_path=log_csv_path,
    )


def _read_dqv_metric(
    graph: Graph,
    card_uri: URIRef,
    metric_uri: URIRef,
) -> float | None:
    """Return the ``dqv:value`` for ``metric_uri`` on ``card_uri``.

    Walks ``card_uri dqv:hasQualityMeasurement ?m . ?m
    dqv:isMeasurementOf <metric_uri> . ?m dqv:value ?v`` and returns
    the first ``?v`` as ``float``.  Returns ``None`` when the metric
    is absent or its value is non-numeric.
    """
    for meas in graph.objects(card_uri, DQV.hasQualityMeasurement):
        for of in graph.objects(meas, DQV.isMeasurementOf):
            if of == metric_uri:
                for val in graph.objects(meas, DQV.value):
                    if isinstance(val, Literal):
                        try:
                            return float(val.toPython())
                        except (TypeError, ValueError):
                            return None
                return None
    return None


def _ensemble_cohort_ccc(
    card_graph: Graph,
    card_uri: URIRef,
    ensemble_run_dir: Path,
) -> float | None:
    """Median ``dyn:CCCMetric`` over the seed cards of an ensemble run.

    Ensemble parameter cards don't carry ``dyn:CCCMetric`` directly
    (their DQV slot holds the three ensemble-specific metrics:
    ``Metric_ParamSpread`` / ``Metric_SurfaceUncertainty`` /
    ``Metric_AdequacyConcordance``).  This walks ``prov:hadMember`` on
    the ensemble card to recover the seed-card URIs, then locates
    each on disk by URI-local-name match under the sibling
    ``single_seed/`` directory and reads each seed's ``CCCMetric``.

    Returns the median of the recovered seed CCCs, or ``None`` when
    fewer than one seed card can be resolved + parsed.  The
    intentionally tolerant: a partially-broken ensemble still
    produces a useful display value as long as one seed is intact.
    """
    seed_card_uris: list[str] = []
    for obj in card_graph.objects(card_uri, PROV.hadMember):
        if isinstance(obj, URIRef):
            seed_card_uris.append(str(obj))
    if not seed_card_uris:
        return None

    single_seed_root = ensemble_run_dir.parent.parent / "single_seed"
    if not single_seed_root.is_dir():
        return None

    seed_local_names = {
        NamespaceManager.extract_local_name(uri) for uri in seed_card_uris
    }

    ccc_values: list[float] = []
    for seed_card_ttl in single_seed_root.glob("*/*_parameter_card.ttl"):
        try:
            g = Graph().parse(seed_card_ttl, format="turtle")
        except Exception as exc:
            logger.debug("Skip seed card %s: %s", seed_card_ttl, exc)
            continue
        seed_card_uri = (
            _first_subject_of_type(g, DYN.JCParameterCard)
            or _first_subject_of_type(g, DYN.ZAParameterCard)
        )
        if seed_card_uri is None:
            continue
        if NamespaceManager.extract_local_name(str(seed_card_uri)) not in seed_local_names:
            continue
        val = _read_dqv_metric(g, seed_card_uri, DYN.CCCMetric)
        if val is not None:
            ccc_values.append(val)

    if not ccc_values:
        return None
    ccc_values.sort()
    mid = len(ccc_values) // 2
    if len(ccc_values) % 2 == 1:
        return ccc_values[mid]
    return 0.5 * (ccc_values[mid - 1] + ccc_values[mid])


def _ensemble_median_seed_log(
    card_graph: Graph,
    card_uri: URIRef,
    ensemble_run_dir: Path,
) -> Path | None:
    """Resolve the median seed's epoch-metrics CSV for an ensemble run.

    Ensemble run folders do not carry a ``logs/`` directory of their
    own — each constituent seed writes its log under the sibling
    ``single_seed/<seed_run>/logs/epoch_metrics.csv``.  This walks
    ``prov:hadMember`` on the ensemble card to recover the seed-card
    URIs, locates each seed-card TTL by URI-local-name match under
    the sibling ``single_seed/`` tree, sorts the resolved seed-run
    directories, and returns the median element's
    ``logs/epoch_metrics.csv`` — the cohort's representative
    training trajectory.  Returns ``None`` when no seed directory
    resolves or none carries the expected log file.
    """
    seed_local_names: set[str] = set()
    for obj in card_graph.objects(card_uri, PROV.hadMember):
        if isinstance(obj, URIRef):
            seed_local_names.add(NamespaceManager.extract_local_name(str(obj)))
    if not seed_local_names:
        return None

    single_seed_root = ensemble_run_dir.parent.parent / "single_seed"
    if not single_seed_root.is_dir():
        return None

    seed_run_dirs: list[Path] = []
    for seed_card_ttl in single_seed_root.glob("*/*_parameter_card.ttl"):
        try:
            g = Graph().parse(seed_card_ttl, format="turtle")
        except Exception as exc:
            logger.debug("Skip seed card %s: %s", seed_card_ttl, exc)
            continue
        seed_card_uri = (
            _first_subject_of_type(g, DYN.JCParameterCard)
            or _first_subject_of_type(g, DYN.ZAParameterCard)
        )
        if seed_card_uri is None:
            continue
        if NamespaceManager.extract_local_name(str(seed_card_uri)) in seed_local_names:
            seed_run_dirs.append(seed_card_ttl.parent)
    if not seed_run_dirs:
        return None

    seed_run_dirs.sort()
    median_seed_dir = seed_run_dirs[len(seed_run_dirs) // 2]
    candidate = median_seed_dir / "logs" / "epoch_metrics.csv"
    return candidate if candidate.is_file() else None


def _dyn_uri(prefixed: str) -> URIRef:
    """Resolve a ``dyn:LocalName`` prefixed string to a full URIRef.

    The registry stores activity/card classes as prefixed ``dyn:`` strings
    (e.g. ``"dyn:ZACalibrationActivity"``); the browse parser works in full
    URIRefs against the local :data:`DYN` namespace.
    """
    return DYN[prefixed.split(":", 1)[1]]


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
