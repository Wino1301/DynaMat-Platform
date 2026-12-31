"""Reconstruction helpers for :meth:`CalibrationState.from_run_folder`.

Role
----
Heavy lifting for the Model Browser's "Load past run" action.  Reads
the activity TTL + parameter card TTL + training card JSON + the
checkpoint and assembles a populated :class:`CalibrationState`
without the wizard ever having opened the originating session.

Single-seed vs ensemble dispatch is by which top-level activity TTL
the run folder carries:

- ``*_calibration_activity.ttl``  -> single-seed or ensemble.  The
  writer emits this suffix for both run kinds; ensemble shape is
  detected by parsing the graph and probing for an
  :class:`dyn:EnsembleCalibrationActivity` subject — when present, the
  loader recurses through the per-seed ``single_seed/<seed_run>/``
  siblings under the
  same material root).

Lives next to :mod:`calibration_state` so the factory entry-point on
``CalibrationState`` stays a thin method, but the import surface
(rdflib, json, the model_io checkpoint loader, the calibration
experiment loader) stays out of the dataclass module.

Ontology Terms
--------------
Reads only -- no triples are emitted:

- ``dyn:JCCalibrationActivity`` / ``dyn:ZACalibrationActivity`` and their
  ensemble siblings ``dyn:EnsembleCalibrationActivity`` /
  ``dyn:ZAEnsembleCalibrationActivity``.  The activity class is resolved
  per run from its parameter card (model family), so a ZA run reopens
  under the right model.
- ``dyn:JCParameterCard`` / ``dyn:ZAParameterCard`` and their ensemble
  siblings ``dyn:EnsembleParameterCard`` / ``dyn:ZAEnsembleParameterCard``.
- ``dyn:hasMethod`` / ``dyn:hasCalibrationConfig`` /
  ``dyn:hasHyperparameterConfig`` / ``dyn:forMaterial`` /
  ``dyn:hasEnsembleSize`` / ``dyn:hasSeed`` /
  ``dyn:hasForwardEvalPoints`` / ``dyn:hasMeasurementCriterion`` /
  ``dyn:hasSpecimenBatchFilter`` /
  ``dyn:hasExcludedTest`` / ``dyn:hasValidationSet``.
- ``prov:hadMember`` for the validation set's tests.
- ``dqv:hasQualityMeasurement`` / ``dqv:isMeasurementOf`` / ``dqv:value``
  on the card; ``dqv:computedOn`` marks a measurement over the
  validation set (read apart from the fit's).
- ``prov:hadMember`` for ensemble->seed card linkage.
- ``prov:wasInformedBy`` -- the tests the run rests on; the reloaded
  dataset holds no other (:func:`_keep_run_tests`).
- ``prov:qualifiedUsage`` -- the input files the run recorded, compared
  with those on disk (:func:`_check_inputs`).

Related Modules
---------------
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_writer`
  -- the writer side of the same TTL schema this module parses back.
- :mod:`dynamat.models.calibration.io.ttl_writer` --
  :class:`CalibrationTTLWriter` whose ``_SCHEMA_SPECS`` registry +
  ``JC_PARAM_MAP`` we mirror here for the inverse mapping.
- :mod:`dynamat.ontology.query.calibration_experiment_loader` --
  reloads the underlying dataset given the parsed material URI +
  config criteria.
- :mod:`dynamat.models.calibration.pinn.forward.checkpoint` --
  :func:`load_constitutive_model` rebuilds the network + JC layer the
  card describes (:func:`network_checkpoint`: the export snapshot's
  checkpoint); ``checkpoint_final.pt`` gives the training record.

Public API
----------
- :func:`load_run_folder`
- :func:`resolve_run_artefact`
- :func:`ensemble_member_dirs`, :func:`network_checkpoint` — the network
  behind a run's card, without loading the run (the Shot Predictor's;
  the loader reads a run's network through it too)
"""

from __future__ import annotations

import csv
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rdflib import Graph, URIRef
from rdflib.namespace import RDF, RDFS, XSD

from dynamat.ontology.payload_checksum import (
    RunInputCheck, compare_run_inputs, read_derivations, read_used_files, read_used_values,
    shorten_names,
)
from dynamat.models.calibration.io.quality_metrics import QUALITY_METRICS, quality_summary
from dynamat.ontology.run_inputs import run_tests

from ..constants import DYN_NS, METHOD_PINN, METHOD_SIMPLIFIED_FIT

if TYPE_CHECKING:
    from .calibration_state import CalibrationState

logger = logging.getLogger(__name__)

# DynaMat ontology namespace + PROV namespace as plain strings.
# Avoids requiring a NamespaceManager-instantiating bind step on the
# load path -- the rewriter in calibration_writer uses the same
# canonical string.
_DYN = DYN_NS
_PROV = "http://www.w3.org/ns/prov#"
_QUDT = "http://qudt.org/schema/qudt/"

# Inverse of ``ttl_writer._CFG_PROPERTY_TYPES`` -- the keys that
# round-trip through ``calibration_config_form_data``.  When the
# writer's table grows, mirror new entries here so the load path
# picks them up.
_CFG_PROPERTY_TYPES: dict[str, type] = {
    f"{_DYN}hasForwardEvalPoints": int,
    # Short tag of the checkpoint the forward sweep / MAT_224 export
    # evaluated ("best_data", "final", ...); written by Page 10.
    f"{_DYN}hasForwardCheckpoint": str,
    # Stage whose network the run's derived artefacts (card head, SE,
    # assessment + surface CSVs) were re-derived from; written by the
    # Export page's snapshot selector.  Absent on runs exported
    # as-trained (final-epoch artefacts).
    f"{_DYN}hasExportSnapshot": str,
    # Constant T* the OOD surface CSVs are sliced at; pinned by the
    # OOD page's T*_ref control, restored there on Load.  Absent on
    # runs exported before the control (generator default 0.15).
    f"{_DYN}hasSurfaceTstarRef": float,
    # Data-window thresholds — added writer-side in commit a8b6416;
    # mirroring here so Fork / Continue Training restore them on the
    # DQV Setup page's auto-built CalibrationConfig form.  Writer uses
    # xsd:double; load-side coerces to float to match the form's
    # QDoubleSpinBox widgets.
    f"{_DYN}hasMinStressThreshold": float,
    f"{_DYN}hasMinStrainThreshold": float,
    f"{_DYN}hasStressDropFraction": float,
    f"{_DYN}hasEquilibriumGatedStart": bool,
}

# Data-window URI -> CalibrationExperimentLoader.load() keyword.  Used to
# re-apply a loaded run's own window when rebuilding its dataset; keys
# absent from the TTL fall through to the loader's defaults.
_CFG_WINDOW_KWARGS: dict[str, str] = {
    f"{_DYN}hasStressDropFraction": "stress_drop_fraction",
    f"{_DYN}hasMinStressThreshold": "min_stress_threshold",
    f"{_DYN}hasMinStrainThreshold": "min_strain_threshold",
    f"{_DYN}hasEquilibriumGatedStart": "equilibrium_gated_start",
}

# Inverse of the writer's ``_XSD_DEFAULT_PY`` mapping -- used when
# parsing hyperparameter BNodes back into form-data dicts.
_XSD_TO_PY: dict[URIRef, type] = {
    XSD.integer: int,
    XSD.double: float,
    XSD.string: str,
    XSD.boolean: bool,
}


@dataclass(frozen=True)
class RunIdentity:
    """The comparable identity of one exported single-seed run.

    Everything an ensemble *merge* has to agree on before it may take a
    median across runs, read straight from the run's two TTLs plus its
    training-card JSON — no dataset reload, no checkpoint load.  The
    full reconstruction is expensive (it rebuilds the dataset and loads
    a network per run), so the mergeability contract is checked on
    these cheap reads first and only then does the merge pay for the
    heavy pass.

    Attributes
    ----------
    run_dir : pathlib.Path
        The run folder these fields were read from.
    run_name : str
        Folder basename — also the run's identity token everywhere else.
    material_uri : str or None
        ``dyn:forMaterial`` on the parameter card.
    model_key : str or None
        Constitutive-registry key resolved from the card's predicates.
    method_uri : str or None
        ``dyn:hasMethod`` on the activity.
    bounds_uri : str or None
        The bounds card the run was calibrated against, when recorded.
    batch_uris, excluded_test_uris : tuple of str
        The dataset selection — which specimen batches were in scope
        and which tests the user unchecked.  Together with the criteria
        below these determine the actual training set.
    validation_test_uris : tuple of str
        The tests the run held out of training to score its card on
        (``dyn:hasValidationSet``); empty when it held none out.
    qm_criteria : tuple
        DQV metric gates, as sorted ``(key, value)`` pairs so two runs
        compare by value.
    seed : int or None
        Per-run reproducibility seed from ``training_card.json``.
    random_constitutive_init : bool or None
        ``dyn:hasRandomConstitutiveInit`` off the activity's
        hyperparameter config — whether the constitutive parameters
        started at the midpoint of their bounds (``False``) or were
        sampled within them (``True``).  ``None`` when the activity
        predates the predicate.  Read for the merge contract because
        it, not the seed alone, decides whether two runs are the same
        network: a shared seed with opposed init modes starts from a
        different parameter vector and diverges in every RNG draw
        after it.
    snapshot_stage : str
        Which checkpoint the run's on-disk numbers describe.
    surface_gate : float or None
        The card's ``dyn:SurfaceGateMetric`` DQV value — ``1.0`` when
        the run's NN surface passed the physics acceptance gate, ``0.0``
        when it is a degenerate outcome, ``None`` when the card predates
        the gate (or the gate could not evaluate).  The ensemble merge
        blocks ``0.0`` members and warns on ``None``.
    used_files : tuple of (str, str)
        Each input file the run recorded and its checksum when read.
    bounds_digests : tuple of (str, str)
        Each bounds card the run recorded with the checksum of its values
        when read; empty for a run written before they were recorded.
    """

    run_dir: Path
    run_name: str
    material_uri: str | None
    model_key: str | None
    method_uri: str | None
    bounds_uri: str | None
    batch_uris: tuple[str, ...]
    excluded_test_uris: tuple[str, ...]
    qm_criteria: tuple
    seed: int | None
    snapshot_stage: str
    # Defaulted so pre-gate constructors (tests, fixtures) stay valid.
    surface_gate: float | None = None
    # Same: defaulted so callers built before the init mode joined the
    # contract keep constructing.  ``None`` reads as "unrecorded", which
    # the merge treats as its own value, not as False.
    random_constitutive_init: bool | None = None
    # Empty for a run written before checksums were recorded.
    used_files: tuple[tuple[str, str], ...] = ()
    bounds_digests: tuple[tuple[str, str], ...] = ()
    # Empty for a run that held no test out.
    validation_test_uris: tuple[str, ...] = ()


def _as_sorted_pairs(mapping: Any) -> tuple:
    """Normalise a criteria dict into a comparable, hashable form."""
    if not mapping:
        return ()
    if isinstance(mapping, dict):
        return tuple(sorted((str(k), str(v)) for k, v in mapping.items()))
    return tuple(sorted(str(v) for v in mapping))


def read_run_identity(run_dir: Path) -> RunIdentity:
    """Read one run folder's comparable identity.

    Cheap counterpart to :func:`load_run_folder` — parses the activity
    and card TTLs plus the training-card JSON and stops there.  Used by
    the ensemble merge's pre-flight (:func:`.ensemble_merge.check_mergeable`).

    Parameters
    ----------
    run_dir : pathlib.Path
        A single-seed run folder.

    Returns
    -------
    RunIdentity

    Raises
    ------
    FileNotFoundError
        When the folder carries no activity or parameter-card TTL.
    ValueError
        When *run_dir* holds an ensemble run — an ensemble cannot be a
        member of another ensemble, and silently treating one as a
        single seed would double-count its members.
    """
    activity_path, is_ensemble = _locate_activity_ttl(run_dir)
    if is_ensemble:
        raise ValueError(
            f"{run_dir.name} is an ensemble run; ensembles cannot be "
            f"merged into another ensemble."
        )
    activity_graph = Graph()
    activity_graph.parse(str(activity_path), format="turtle")

    card_path = _locate_parameter_card(run_dir, is_ensemble=False)
    card_graph = Graph()
    card_graph.parse(str(card_path), format="turtle")
    card_uri = _find_parameter_card_subject(
        card_graph, ttl_path=card_path, is_ensemble=False,
    )
    run_model = _resolve_run_model(card_graph, card_uri)
    activity_uri = _find_subject_of_type(
        activity_graph, _dyn_uri(run_model.activity_class),
        ttl_path=activity_path,
    )

    json_data: dict = {}
    json_path = _locate_training_card_json(run_dir)
    if json_path is not None:
        try:
            json_data = _read_json(json_path)
        except ValueError:
            logger.warning(
                "Unreadable training card in %s; seed unknown.", run_dir,
            )

    seed = json_data.get("seed")
    return RunIdentity(
        run_dir=run_dir,
        run_name=run_dir.name,
        material_uri=_read_material_uri(card_graph, card_uri),
        model_key=getattr(run_model, "key", None),
        method_uri=_read_method_uri(activity_graph, activity_uri),
        bounds_uri=_read_used_bounds(activity_graph, activity_uri),
        batch_uris=tuple(sorted(_parse_batch_filter(activity_graph, activity_uri) or [])),
        excluded_test_uris=tuple(
            sorted(_parse_excluded_tests(activity_graph, activity_uri) or [])
        ),
        validation_test_uris=tuple(
            _parse_validation_set(activity_graph, activity_uri) or ()
        ),
        qm_criteria=_as_sorted_pairs(
            _parse_quality_measurement_criteria(activity_graph, activity_uri)
        ),
        seed=int(seed) if seed is not None else None,
        snapshot_stage=str(json_data.get("export_snapshot") or "final"),
        surface_gate=_read_dqv_metrics(card_graph, card_uri).get(
            "SurfaceGateMetric"
        ),
        random_constitutive_init=_read_random_constitutive_init(
            activity_graph, activity_uri,
        ),
        used_files=tuple(sorted(read_used_files(activity_graph, activity_uri).items())),
        bounds_digests=tuple(sorted(read_used_values(activity_graph, activity_uri).items())),
    )


def load_run_folder(
    state_cls: type["CalibrationState"],
    run_dir: Path,
    ontology_manager: Any,
) -> "CalibrationState":
    """Reconstruct a :class:`CalibrationState` from ``run_dir``.

    See :meth:`CalibrationState.from_run_folder` for the field-by-field
    contract.  This module owns the disk + RDF parsing; the factory
    method is a thin classmethod that delegates here.

    Parameters
    ----------
    state_cls : type[CalibrationState]
        Class to instantiate.  Passed in (rather than imported) so the
        ``calibration_state`` module's import of this one stays
        function-local (avoids a circular import at module load time).
    run_dir : pathlib.Path
        Existence checked by the caller.
    ontology_manager : OntologyManager
        Required for material-label resolution + dataset reload.

    Returns
    -------
    CalibrationState
        A fully populated instance of ``state_cls``. The ensemble and
        single-seed shapes are distinguished by the activity TTL found
        in ``run_dir``, not by the caller.
    """
    activity_path, is_ensemble = _locate_activity_ttl(run_dir)
    activity_graph = Graph()
    activity_graph.parse(str(activity_path), format="turtle")

    if is_ensemble:
        return _load_ensemble(state_cls, run_dir, activity_graph, ontology_manager)
    return _load_single_seed(state_cls, run_dir, activity_graph, ontology_manager)


# ----------------------------------------------------------------------
# Dispatch helpers
# ----------------------------------------------------------------------

def _locate_activity_ttl(run_dir: Path) -> tuple[Path, bool]:
    """Find the activity TTL in ``run_dir`` and return (path, is_ensemble).

    Both single-seed and ensemble runs land their activity TTL as
    ``*_calibration_activity.ttl`` — the ensemble runner writes
    ``calibration_activity.ttl`` and the GUI finalize step prefix-renames
    to ``<run_name>_calibration_activity.ttl``, same suffix as
    single-seed.  Ensemble shape is determined by parsing the graph's
    ``rdf:type`` rather than the filename: presence of an
    :class:`dyn:EnsembleCalibrationActivity` subject promotes the run
    to ensemble.

    Raises
    ------
    FileNotFoundError
        When no ``*_calibration_activity.ttl`` is present.  The error
        message lists the directory contents so an on-disk repair can
        proceed without further digging.
    """
    candidates = sorted(run_dir.glob("*_calibration_activity.ttl"))
    if not candidates:
        contents = sorted(p.name for p in run_dir.iterdir())
        raise FileNotFoundError(
            f"No activity TTL found in {run_dir}; expected "
            f"*_calibration_activity.ttl.  "
            f"Directory contents: {contents}",
        )
    activity_path = candidates[0]
    probe = Graph()
    probe.parse(str(activity_path), format="turtle")
    # Ensemble = JC or ZA ensemble activity.  RDFLib doesn't infer the
    # ZA-sibling subclassing, so probe both class names explicitly.
    ensemble_types = (
        URIRef(f"{_DYN}EnsembleCalibrationActivity"),
        URIRef(f"{_DYN}ZAEnsembleCalibrationActivity"),
    )
    is_ensemble = any(
        any(probe.subjects(RDF.type, t)) for t in ensemble_types
    )
    return activity_path, is_ensemble


def _locate_parameter_card(run_dir: Path, is_ensemble: bool) -> Path:
    """Find the parameter card TTL in ``run_dir``."""
    pattern = "*_parameter_card.ttl"
    candidates = sorted(run_dir.glob(pattern))
    if not candidates:
        raise FileNotFoundError(
            f"No parameter card TTL ({pattern}) found in {run_dir}",
        )
    return candidates[0]


# ----------------------------------------------------------------------
# Model resolution (shared with the cohort-listing browse parser)
# ----------------------------------------------------------------------

def _dyn_uri(prefixed: str) -> URIRef:
    """Resolve a ``dyn:LocalName`` prefixed string to a full URIRef."""
    return URIRef(f"{_DYN}{prefixed.split(':', 1)[1]}")


def _resolve_run_model(card_graph: Graph, card_uri: URIRef):
    """Resolve the run's :class:`ConstitutiveModel` from its parameter card.

    Delegates to the single predicate-detection rule shared with the Model
    Browser's cohort listing, so a ZA run reopens under the right family
    (and FCC/BCC variant) without a second heuristic here.
    """
    from dynamat.ontology.query.calibration_browse_queries import (
        resolve_card_model,
    )
    return resolve_card_model(card_graph, card_uri)


def _first_seed_card_subject(g: Graph) -> "URIRef | None":
    """First single-seed JC or ZA parameter-card subject in ``g``, else None."""
    for local in ("JCParameterCard", "ZAParameterCard"):
        for s in g.subjects(RDF.type, URIRef(f"{_DYN}{local}")):
            if isinstance(s, URIRef):
                return s
    return None


def _find_parameter_card_subject(
    card_graph: Graph, *, ttl_path: Path, is_ensemble: bool,
) -> URIRef:
    """Return the parameter-card subject (JC or ZA), raising if absent.

    Single-seed runs carry a ``JCParameterCard`` / ``ZAParameterCard``;
    ensemble runs carry an ``EnsembleParameterCard`` /
    ``ZAEnsembleParameterCard``.
    """
    locals_ = (
        ("EnsembleParameterCard", "ZAEnsembleParameterCard") if is_ensemble
        else ("JCParameterCard", "ZAParameterCard")
    )
    for local in locals_:
        for s in card_graph.subjects(RDF.type, URIRef(f"{_DYN}{local}")):
            if isinstance(s, URIRef):
                return s
    raise ValueError(
        f"No parameter card of types {locals_} found in {ttl_path}",
    )


def _ctx_from_dataset(dataset: Any):
    """Build the :class:`ModelContext` for a reloaded run's stress backend.

    Thin alias for :func:`~dynamat.models.constitutive.context_from_dataset`
    — kept as a module-local name because the reload paths below read as
    a unit.  ``edot_ref`` for every model; Zerilli-Armstrong additionally
    reconstructs absolute temperature from ``T_room`` / ``melting_point``.
    """
    from dynamat.models.constitutive import context_from_dataset
    return context_from_dataset(dataset)


# ----------------------------------------------------------------------
# Single-seed reconstruction
# ----------------------------------------------------------------------

def _load_single_seed(
    state_cls: type["CalibrationState"],
    run_dir: Path,
    activity_graph: Graph,
    ontology_manager: Any,
) -> "CalibrationState":
    """Build a CalibrationState from a single-seed run folder."""
    card_path = _locate_parameter_card(run_dir, is_ensemble=False)
    card_graph = Graph()
    card_graph.parse(str(card_path), format="turtle")

    card_uri = _find_parameter_card_subject(
        card_graph, ttl_path=card_path, is_ensemble=False,
    )
    # Resolve the model from the card so the activity-type lookup picks the
    # right family (JC / ZA sibling classes) and the dataset reloads under it.
    run_model = _resolve_run_model(card_graph, card_uri)
    activity_uri = _find_subject_of_type(
        activity_graph, _dyn_uri(run_model.activity_class),
        ttl_path=card_path,
    )

    method_uri = _read_method_uri(activity_graph, activity_uri)
    material_uri = _read_material_uri(card_graph, card_uri)
    material_name = _resolve_material_label(ontology_manager, material_uri)

    config_form_data = _parse_calibration_config(activity_graph, activity_uri)
    qm_criteria, batch_uris, excluded_test_uris, validation_test_uris = (
        _parse_dataset_selection(activity_graph, activity_uri)
    )
    used_bounds_uri = _read_used_bounds(activity_graph, activity_uri)
    pinn_form_data, simplified_form_data = _parse_hyperparameter_config(
        activity_graph, activity_uri, method_uri,
    )

    json_path = _locate_training_card_json(run_dir)
    json_data = _read_json(json_path) if json_path else {}

    dataset = _reload_dataset(
        ontology_manager, material_uri, config_form_data,
        qm_criteria, model_family=run_model.family,
        batch_uris=batch_uris, excluded_test_uris=excluded_test_uris,
        validation_test_uris=validation_test_uris,
        bounds_uri=used_bounds_uri,
    )
    dataset, excluded_test_uris = _keep_run_tests(
        dataset, run_tests(activity_graph, activity_uri), excluded_test_uris,
        run_dir.name,
    )
    input_check = _check_inputs(
        activity_graph, activity_uri, card_graph, card_uri, dataset, run_dir, ontology_manager,
    )
    # dataset.model is the crystal-structure-resolved variant — the canonical
    # model for the activity; fall back to the card-detected model when the
    # dataset doesn't carry one (e.g. a pre-model dataset).
    model = getattr(dataset, "model", None) or run_model
    ctx = _ctx_from_dataset(dataset)

    training_config = _reconstruct_training_config(
        method_uri, pinn_form_data, simplified_form_data, json_data,
    )
    training_result = _reconstruct_training_result(
        run_dir, training_config, method_uri, json_data, model, ctx,
    )
    assessment = _quality_from_card(
        _reconstruct_assessment(run_dir), card_graph, card_uri, run_dir.name,
    )
    uncertainty = _reconstruct_uncertainty(json_data)
    # Per-parameter identifiability is canonical on the parameter card TTL
    # (dyn:hasIdentifiabilityFlag on each QV); use it to fill in when the
    # JSON training card predates the per-param dict.
    uncertainty = _enrich_identifiability_from_card(
        uncertainty, card_graph, card_uri, model,
    )

    return state_cls(
        material_uri=material_uri,
        material_name=material_name,
        method_uri=method_uri,
        selected_method_uris=[],
        quality_measurement_criteria=qm_criteria,
        batch_uris=batch_uris,
        excluded_test_uris=excluded_test_uris,
        validation_test_uris=validation_test_uris,
        calibration_config_form_data=config_form_data,
        selected_bounds_uri=used_bounds_uri,
        dataset=dataset,
        input_check=input_check,
        ensemble_enabled=False,
        ensemble_size=5,
        pinn_form_data=pinn_form_data,
        simplified_form_data=simplified_form_data,
        training_config=training_config,
        training_result=training_result,
        assessment=assessment,
        uncertainty=uncertainty,
        output_dir=run_dir,
    )


# ----------------------------------------------------------------------
# Ensemble reconstruction
# ----------------------------------------------------------------------

def _load_ensemble(
    state_cls: type["CalibrationState"],
    run_dir: Path,
    activity_graph: Graph,
    ontology_manager: Any,
) -> "CalibrationState":
    """Build a CalibrationState from an ensemble run folder.

    Ensemble runs carry the ensemble-level activity + parameter card
    in ``run_dir`` itself, plus per-seed run folders in the sibling
    ``<material_root>/single_seed/`` directory.  The ensemble cards
    ``prov:hadMember`` triples link to the per-seed card URIs; we
    resolve each member back to its folder by scanning the
    ``single_seed/`` siblings for a TTL whose card URI matches.
    """
    card_path = _locate_parameter_card(run_dir, is_ensemble=True)
    card_graph = Graph()
    card_graph.parse(str(card_path), format="turtle")

    card_uri = _find_parameter_card_subject(
        card_graph, ttl_path=card_path, is_ensemble=True,
    )
    run_model = _resolve_run_model(card_graph, card_uri)
    activity_uri = _find_subject_of_type(
        activity_graph, _dyn_uri(run_model.ensemble_activity_class),
        ttl_path=card_path,
    )

    material_uri = _read_material_uri(card_graph, card_uri)
    material_name = _resolve_material_label(ontology_manager, material_uri)

    ensemble_size = _read_ensemble_size(activity_graph, activity_uri)
    seed_card_uris = _read_seed_card_uris(card_graph, card_uri)

    seed_run_dirs = _resolve_seed_run_dirs(run_dir, seed_card_uris)

    method_uri = METHOD_PINN  # ensemble path only supports PINN today
    seed_activity_graph = None
    seed_activity_uri = None
    if seed_run_dirs:
        first_seed_dir = seed_run_dirs[0]
        seed_activity_path, _ = _locate_activity_ttl(first_seed_dir)
        seed_activity_graph = Graph()
        seed_activity_graph.parse(str(seed_activity_path), format="turtle")
        seed_activity_uri = _find_subject_of_type(
            seed_activity_graph, _dyn_uri(run_model.activity_class),
            ttl_path=seed_activity_path,
        )
        method_uri = _read_method_uri(seed_activity_graph, seed_activity_uri)

    config_form_data = _parse_calibration_config(activity_graph, activity_uri)
    selection = _parse_dataset_selection(activity_graph, activity_uri)
    if seed_activity_graph is not None and not any(selection):
        # Ensembles merged before 2026-12-19 recorded neither gates, batches
        # nor excluded tests; their members did, and share one selection.
        selection = _parse_dataset_selection(seed_activity_graph, seed_activity_uri)
    qm_criteria, batch_uris, excluded_test_uris, validation_test_uris = selection
    pinn_form_data = None
    simplified_form_data = None
    if seed_activity_graph is not None and seed_activity_uri is not None:
        pinn_form_data, simplified_form_data = _parse_hyperparameter_config(
            seed_activity_graph, seed_activity_uri, method_uri,
        )

    # Bounds link: the ensemble activity carries it like a single-seed
    # one (since 2026-12-20); fall back to the first seed's activity
    # where only the seeds recorded it, or where they differ.
    used_bounds_uri = _read_used_bounds(activity_graph, activity_uri)
    if used_bounds_uri is None and seed_activity_graph is not None:
        used_bounds_uri = _read_used_bounds(
            seed_activity_graph, seed_activity_uri,
        )

    dataset = _reload_dataset(
        ontology_manager, material_uri, config_form_data,
        qm_criteria, model_family=run_model.family,
        batch_uris=batch_uris, excluded_test_uris=excluded_test_uris,
        validation_test_uris=validation_test_uris,
        bounds_uri=used_bounds_uri,
    )
    dataset, excluded_test_uris = _keep_run_tests(
        dataset, run_tests(activity_graph, activity_uri), excluded_test_uris,
        run_dir.name,
    )
    input_check = _check_inputs(
        activity_graph, activity_uri, card_graph, card_uri, dataset, run_dir, ontology_manager,
    )
    model = getattr(dataset, "model", None) or run_model
    ctx = _ctx_from_dataset(dataset)

    training_config = _reconstruct_training_config(
        method_uri, pinn_form_data, simplified_form_data, json_data={},
    )

    seed_results = _reconstruct_seed_results(
        seed_run_dirs, training_config, method_uri, model, ctx,
    )
    training_result = _reconstruct_ensemble_result(
        card_graph, card_uri, run_dir, seed_results, model,
        # Stage the ensemble asked every seed for; each seed's own
        # effective stage rides on its SeedResult.  Absent on runs
        # predating the ensemble snapshot work, which were final.
        snapshot_stage=(config_form_data or {}).get(
            f"{_DYN}hasExportSnapshot"
        ),
    )

    # Ensemble mode / member count are form fields as of 2026-08-06, so
    # the Training Config page reads them out of ``pinn_form_data`` rather
    # than off widgets.  Runs written before that carry neither predicate,
    # and the shape is only knowable here — from the activity's
    # ``dyn:hasEnsembleSize`` or, failing that, the seed directories on
    # disk.  Seeding the dict makes a reloaded ensemble render with its
    # Ensemble group filled in instead of blank.
    resolved_size = ensemble_size or len(seed_results) or 5
    if pinn_form_data is not None:
        pinn_form_data.setdefault(f"{_DYN}hasEnsembleEnabled", True)
        pinn_form_data.setdefault(
            f"{_DYN}hasEnsembleMemberCount", resolved_size,
        )

    return state_cls(
        material_uri=material_uri,
        material_name=material_name,
        method_uri=method_uri,
        selected_method_uris=[],
        quality_measurement_criteria=qm_criteria,
        batch_uris=batch_uris,
        excluded_test_uris=excluded_test_uris,
        validation_test_uris=validation_test_uris,
        calibration_config_form_data=config_form_data,
        selected_bounds_uri=used_bounds_uri,
        dataset=dataset,
        input_check=input_check,
        ensemble_enabled=True,
        ensemble_size=resolved_size,
        pinn_form_data=pinn_form_data,
        simplified_form_data=simplified_form_data,
        training_config=training_config,
        training_result=training_result,
        assessment=None,
        uncertainty=None,
        output_dir=run_dir,
    )


def _resolve_seed_run_dirs(ensemble_run_dir, seed_card_uris):
    """Resolve each prov:hadMember URI back to its on-disk run folder.

    Walks every ``*_parameter_card.ttl`` in the sibling
    ``<material_root>/single_seed/`` directory, parses each cards
    type + URI, and matches against ``seed_card_uris``.  Order of
    return matches ``seed_card_uris``; URIs without a matching card
    on disk are dropped with a warning.
    """
    if not seed_card_uris:
        return []

    material_root = ensemble_run_dir.parent.parent
    single_seed_root = material_root / "single_seed"
    if not single_seed_root.exists():
        logger.warning(
            "Ensemble run at %s but no sibling single_seed/ directory at %s; "
            "per-seed reconstruction will be empty.",
            ensemble_run_dir, single_seed_root,
        )
        return []

    uri_to_dir = {}
    for card_ttl in sorted(single_seed_root.glob("*/*_parameter_card.ttl")):
        try:
            g = Graph()
            g.parse(str(card_ttl), format="turtle")
            s = _first_seed_card_subject(g)
            if s is not None:
                uri_to_dir[str(s)] = card_ttl.parent
        except Exception:
            logger.warning(
                "Failed to parse per-seed card %s; skipping.", card_ttl,
                exc_info=True,
            )
            continue

    resolved = []
    for seed_card_uri in seed_card_uris:
        seed_dir = uri_to_dir.get(seed_card_uri)
        if seed_dir is None:
            logger.warning(
                "Ensemble references seed card %s but no on-disk match "
                "found under %s; skipping seed.",
                seed_card_uri, single_seed_root,
            )
            continue
        resolved.append(seed_dir)
    return resolved


def _reconstruct_seed_results(seed_run_dirs, training_config, method_uri, model, ctx):
    """Build SeedResult instances for each per-seed folder."""
    from dynamat.models.calibration.pinn.ensemble.runner import SeedResult

    out = []
    for idx, seed_dir in enumerate(seed_run_dirs):
        try:
            json_data = {}
            json_path = _locate_training_card_json(seed_dir)
            if json_path is not None:
                json_data = _read_json(json_path)
            tr = _reconstruct_training_result(
                seed_dir, training_config, method_uri, json_data, model, ctx,
            )
            assessment = _reconstruct_assessment(seed_dir)
            card = _read_run_card(seed_dir)
            if card is not None:
                assessment = _quality_from_card(assessment, *card, seed_dir.name)
            uncertainty = _reconstruct_uncertainty(json_data)
            out.append(SeedResult(
                seed=int(json_data.get("seed", 0)),
                seed_index=idx + 1,
                label=seed_dir.name,
                training_result=tr,
                assessment=assessment or {},
                uncertainty=uncertainty or {},
                output_dir=seed_dir,
                activity_id=f"{seed_dir.name}_CalibActivity",
                card_id=f"{seed_dir.name}_CalibCard",
                # Which checkpoint this seed's on-disk numbers describe.
                # Runs predating the ensemble snapshot work carry no
                # key and default to "final", which is what they were.
                snapshot_stage=str(json_data.get("export_snapshot") or "final"),
                snapshot_epoch=int(json_data.get("snapshot_epoch") or 0),
            ))
        except Exception:
            logger.warning(
                "Failed to reconstruct seed result for %s; skipping.",
                seed_dir, exc_info=True,
            )
            continue
    return out


def _reconstruct_ensemble_result(
    card_graph, card_uri, run_dir, seed_results, model,
    snapshot_stage=None,
):
    """Build an EnsembleResult from the ensemble card + seed results.

    The three ensemble DQV metrics are looked up by the local names of
    the metric URIs the runner emits (``dyn:ParamSpreadMetric`` etc.,
    shared via :data:`ENSEMBLE_DQV_METRIC_URIS`) so the writer and this
    loader cannot drift apart.
    """
    from dynamat.models.calibration.pinn.ensemble.runner import (
        ENSEMBLE_DQV_METRIC_URIS,
        EnsembleResult,
    )
    from dynamat.ontology.core.namespace_manager import NamespaceManager

    consensus_params, consensus_se, param_iqr = _read_jc_params_with_iqr(
        card_graph, card_uri, model,
    )
    dqv = _read_dqv_metrics(card_graph, card_uri)
    metric_keys = {
        field: NamespaceManager.extract_local_name(uri)
        for field, uri in ENSEMBLE_DQV_METRIC_URIS.items()
    }
    requested_stage = snapshot_stage or "final"
    aggregated_idx, excluded_idx = _aggregation_indices(
        seed_results, requested_stage,
    )
    return EnsembleResult(
        seed_results=seed_results,
        consensus_params=consensus_params,
        consensus_se=consensus_se,
        param_iqr=param_iqr,
        param_spread=dqv.get(metric_keys["param_spread"], 0.0),
        surface_uncertainty=dqv.get(metric_keys["surface_uncertainty"], 0.0),
        adequacy_concordance=dqv.get(metric_keys["adequacy_concordance"], 0.0),
        median_seed_index=_median_seed_index(seed_results, aggregated_idx),
        output_dir=run_dir,
        activity_id=f"{run_dir.name}_CalibActivity",
        card_id=f"{run_dir.name}_CalibCard",
        snapshot_stage=requested_stage,
        aggregated_seed_indices=aggregated_idx,
        excluded_seed_indices=excluded_idx,
        # consensus_assessment / consensus_flags stay at their empty
        # defaults on load — they are recomputed whenever a snapshot
        # rebuild runs, and no page renders them from a loaded run.
    )


def _aggregation_indices(seed_results, requested_stage):
    """Stage-filtered aggregation split for a reloaded ensemble.

    Same rule as :func:`_aggregation.select_aggregation_indices` —
    a loaded run must pick the same subset (and therefore the same
    median seed) the runner used when it was trained.
    """
    from dynamat.models.calibration.pinn.ensemble._aggregation import (
        select_aggregation_indices,
    )

    stages = [
        str(getattr(sr, "snapshot_stage", None) or "final")
        for sr in seed_results
    ]
    return select_aggregation_indices(stages, requested_stage)


def _median_seed_index(seed_results, aggregated_idx=None) -> int:
    """Recover the median-seed index from the reloaded per-seed heads.

    The index is not written to the TTL, and returning a hard-coded
    ``0`` made every selection-aware page treat the *first* seed as the
    ensemble's canonical representative — wrong whenever the median
    seed isn't seed 1, and load-bearing now that a snapshot rebuild
    reads ``consensus_se`` off it.  Recomputing from the seed cards
    uses the same :func:`aggregate_params` rule (over the same
    stage-filtered subset) the runner used when the ensemble was
    trained, so a loaded run and a fresh one agree.  The returned
    index is into the FULL ``seed_results`` list.

    Falls back to ``0`` when no seed carries a head (nothing to rank).
    """
    from dynamat.models.calibration.pinn.ensemble import aggregate_params

    subset = (
        [seed_results[i] for i in aggregated_idx]
        if aggregated_idx else list(seed_results)
    )
    heads = [
        dict(getattr(sr.training_result, "jc_params", None) or {})
        for sr in subset
    ]
    heads = [h for h in heads if h]
    if len(heads) != len(subset) or not heads:
        return 0
    try:
        _median, _iqr, index = aggregate_params(heads)
    except (ValueError, KeyError):
        logger.debug(
            "Could not recompute the median seed from the reloaded heads; "
            "defaulting to seed 1.", exc_info=True,
        )
        return 0
    return aggregated_idx[index] if aggregated_idx else index


# ----------------------------------------------------------------------
# RDF parsing primitives
# ----------------------------------------------------------------------

def _find_subject_of_type(g, type_uri, *, ttl_path):
    """Return the first subject in g carrying rdf:type type_uri."""
    for s, _p, _o in g.triples((None, RDF.type, type_uri)):
        if isinstance(s, URIRef):
            return s
    raise ValueError(
        f"No subject of type <{type_uri}> found in {ttl_path}",
    )


def _read_method_uri(g, activity_uri):
    """Read dyn:hasMethod off an activity URI; raise on missing."""
    obj = g.value(activity_uri, URIRef(f"{_DYN}hasMethod"))
    if obj is None:
        raise ValueError(
            f"Activity {activity_uri} missing dyn:hasMethod triple",
        )
    return str(obj)


def _read_used_bounds(g, activity_uri):
    """The one bounds card an activity names, or ``None``.

    Tries ``dyn:usedJCBounds`` then ``dyn:usedZABounds`` — the
    predicate is model-typed, but an activity only ever carries its own
    family's link, so probing both is simpler than threading the model
    in.  ``None`` for runs written before the link existed, which
    restores as automatic resolution, and for an ensemble merged over
    members with different cards, whose dataset is its first member's.
    """
    cards = [str(obj) for local in ("usedJCBounds", "usedZABounds")
             for obj in g.objects(activity_uri, URIRef(f"{_DYN}{local}"))]
    return cards[0] if len(cards) == 1 else None


def _read_random_constitutive_init(g, activity_uri):
    """Read the constitutive-init mode off an activity, or ``None``.

    Lives on the ``dyn:hasHyperparameterConfig`` BNode, so it is read
    there rather than off the activity itself.  Probes the current
    ``dyn:hasRandomConstitutiveInit`` then the pre-migration
    ``dyn:hasRandomJCInit`` — the same dual-read
    ``_PINN_PROPERTY_TO_FIELD`` does for the full reconstruction, kept
    here so the cheap identity pass agrees with it on older runs.

    Returns ``None`` — distinct from ``False`` — when neither predicate
    is present, so the merge can tell "midpoint init" from "unrecorded".
    """
    hp_bnode = g.value(activity_uri, URIRef(f"{_DYN}hasHyperparameterConfig"))
    if hp_bnode is None:
        return None
    for local in ("hasRandomConstitutiveInit", "hasRandomJCInit"):
        obj = g.value(hp_bnode, URIRef(f"{_DYN}{local}"))
        if obj is None:
            continue
        try:
            return bool(obj.toPython())
        except (AttributeError, ValueError):
            return str(obj).strip().lower() == "true"
    return None


def _read_material_uri(g, card_uri):
    """Read dyn:forMaterial off a parameter card URI."""
    obj = g.value(card_uri, URIRef(f"{_DYN}forMaterial"))
    if obj is None:
        raise ValueError(
            f"Parameter card {card_uri} missing dyn:forMaterial triple",
        )
    return str(obj)


def _read_ensemble_size(g, activity_uri):
    """Read dyn:hasEnsembleSize off an ensemble activity URI."""
    obj = g.value(activity_uri, URIRef(f"{_DYN}hasEnsembleSize"))
    if obj is None:
        return None
    try:
        return int(obj.toPython())
    except (AttributeError, ValueError):
        try:
            return int(str(obj))
        except ValueError:
            return None


def _read_seed_card_uris(g, card_uri):
    """Read every prov:hadMember URI off an ensemble parameter card."""
    uris = []
    for _s, _p, o in g.triples((card_uri, URIRef(f"{_PROV}hadMember"), None)):
        if isinstance(o, URIRef):
            uris.append(str(o))
    return uris


def _resolve_material_label(ontology_manager, material_uri):
    """Resolve a material URI back to its human-readable label."""
    try:
        graph = ontology_manager.graph
        for _s, _p, o in graph.triples((URIRef(material_uri), RDFS.label, None)):
            return str(o)
    except Exception:
        logger.debug("Failed to resolve material label for %s", material_uri,
                     exc_info=True)
    return material_uri.rsplit("#", 1)[-1]


def _parse_calibration_config(g, activity_uri):
    """Parse the activitys dyn:hasCalibrationConfig BNode."""
    cfg_bnode = g.value(activity_uri, URIRef(f"{_DYN}hasCalibrationConfig"))
    if cfg_bnode is None:
        return None
    out = {}
    for _s, p, o in g.triples((cfg_bnode, None, None)):
        key = str(p)
        if key not in _CFG_PROPERTY_TYPES:
            continue
        try:
            out[key] = _CFG_PROPERTY_TYPES[key](o.toPython())
        except (AttributeError, ValueError, TypeError):
            try:
                out[key] = _CFG_PROPERTY_TYPES[key](str(o))
            except (ValueError, TypeError):
                continue
    return out or None


def _parse_quality_measurement_criteria(g, activity_uri):
    """Parse dyn:hasMeasurementCriterion BNodes into the wizards dict shape."""
    cfg_bnode = g.value(activity_uri, URIRef(f"{_DYN}hasCalibrationConfig"))
    if cfg_bnode is None:
        return None
    out = {}
    for _s, _p, crit in g.triples(
        (cfg_bnode, URIRef(f"{_DYN}hasMeasurementCriterion"), None)
    ):
        metric = g.value(crit, URIRef(f"{_DYN}hasMetric"))
        op = g.value(crit, URIRef(f"{_DYN}hasOperator"))
        threshold = g.value(crit, URIRef(f"{_DYN}hasThreshold"))
        if metric is None or op is None or threshold is None:
            continue
        try:
            out[str(metric)] = (str(op), float(threshold.toPython()))
        except (AttributeError, ValueError):
            continue
    return out or None


def _parse_dataset_selection(g, activity_uri):
    """Parse what narrowed a run's dataset, each part ``None`` when not recorded.

    Returns
    -------
    tuple
        ``(qm_criteria, batch_uris, excluded_test_uris, validation_test_uris)``.
    """
    return (
        _parse_quality_measurement_criteria(g, activity_uri),
        _parse_batch_filter(g, activity_uri),
        _parse_excluded_tests(g, activity_uri),
        _parse_validation_set(g, activity_uri),
    )


def _parse_batch_filter(g, activity_uri):
    """Parse dyn:hasSpecimenBatchFilter into the state's ``batch_uris`` shape.

    Returns a sorted list of batch URIs, or ``None`` when the config
    carries no filter — which is both "every batch" and what every run
    written before the predicate existed looks like.  Sorted so a
    reloaded state compares equal regardless of triple order.
    """
    return _parse_config_uri_set(g, activity_uri, "hasSpecimenBatchFilter")


def _parse_excluded_tests(g, activity_uri):
    """Parse dyn:hasExcludedTest into the state's ``excluded_test_uris`` shape.

    Returns a sorted list of test URIs, or ``None`` when the config
    carries none — both "nothing was manually dropped" and what a run
    written before the predicate existed looks like.

    Without this, a reloaded run would re-run the loader under the
    recorded gates alone and silently re-admit every hand-excluded test,
    so the browsed dataset would disagree with the one the run actually
    trained on.
    """
    return _parse_config_uri_set(g, activity_uri, "hasExcludedTest")


def _parse_validation_set(g, activity_uri):
    """Parse dyn:hasValidationSet into the state's ``validation_test_uris`` shape.

    Returns the set's member tests (``prov:hadMember``), sorted, or
    ``None`` when the run held no test out, which is also what a run
    written before the predicate existed looks like.  Without it a
    reloaded run would train on its held-out tests, since they pass the
    gates and the run's own list does not name them.
    """
    cfg_bnode = g.value(activity_uri, URIRef(f"{_DYN}hasCalibrationConfig"))
    if cfg_bnode is None:
        return None
    set_uri = g.value(cfg_bnode, URIRef(f"{_DYN}hasValidationSet"))
    if set_uri is None:
        return None
    members = g.objects(set_uri, URIRef(f"{_PROV}hadMember"))
    return sorted(str(m) for m in members) or None


def _parse_config_uri_set(g, activity_uri, local_name):
    """Read a repeatable URI-valued predicate off the CalibrationConfig BNode.

    Backs the two dataset-selection filters, which share a shape: a set
    of IRIs whose absence is meaningful (unrestricted), never an empty
    list.

    Parameters
    ----------
    g : Graph
        Activity graph.
    activity_uri : URIRef
        Subject carrying ``dyn:hasCalibrationConfig``.
    local_name : str
        Predicate local name under the ``dyn:`` namespace.

    Returns
    -------
    list[str] or None
        Sorted URIs — sorted so a reloaded state compares equal
        regardless of triple order — or ``None`` when the predicate (or
        the config BNode itself) is absent.
    """
    cfg_bnode = g.value(activity_uri, URIRef(f"{_DYN}hasCalibrationConfig"))
    if cfg_bnode is None:
        return None
    uris = [
        str(obj) for _s, _p, obj in g.triples(
            (cfg_bnode, URIRef(f"{_DYN}{local_name}"), None)
        )
    ]
    return sorted(uris) or None


def _parse_hyperparameter_config(g, activity_uri, method_uri):
    """Parse the activitys dyn:hasHyperparameterConfig BNode."""
    hp_bnode = g.value(activity_uri, URIRef(f"{_DYN}hasHyperparameterConfig"))
    if hp_bnode is None:
        return None, None
    form_data = {}
    for _s, p, o in g.triples((hp_bnode, None, None)):
        if p == RDF.type:
            continue
        key = str(p)
        if isinstance(o, URIRef):
            form_data[key] = str(o)
            continue
        datatype = getattr(o, "datatype", None)
        if datatype is not None and datatype in _XSD_TO_PY:
            try:
                py_value = _XSD_TO_PY[datatype](o.toPython())
            except (TypeError, ValueError):
                py_value = str(o)
        else:
            py_value = o.toPython() if hasattr(o, "toPython") else str(o)
        form_data[key] = py_value

    if method_uri == METHOD_SIMPLIFIED_FIT:
        return None, form_data
    return form_data, None


def _read_jc_params_with_iqr(card_graph, card_uri, model):
    """Read parameter values + SE + IQR off a parameter card's QV BNodes.

    Iterates the resolved model's writer-side ``param_map`` so JC
    (A/B/n/C/m) and ZA (C1…/m or C1…/n) consensus cards read back through
    the same code, each off its own predicates.
    """
    params = {}
    se = {}
    iqr = {}
    for param_name, (prop_local, _qk, _unit) in model.param_map.items():
        qv = card_graph.value(card_uri, URIRef(f"{_DYN}{prop_local}"))
        if qv is None:
            continue
        numeric = card_graph.value(qv, URIRef(f"{_QUDT}numericValue"))
        if numeric is not None:
            try:
                params[param_name] = float(numeric.toPython())
            except (AttributeError, ValueError):
                pass
        std_unc = card_graph.value(qv, URIRef(f"{_QUDT}standardUncertainty"))
        if std_unc is not None:
            try:
                se[param_name] = float(std_unc.toPython())
            except (AttributeError, ValueError):
                pass
        ens_iqr = card_graph.value(qv, URIRef(f"{_DYN}hasEnsembleIQR"))
        if ens_iqr is not None:
            try:
                iqr[param_name] = float(ens_iqr.toPython())
            except (AttributeError, ValueError):
                pass
    return params, se, iqr


def _read_identifiability_flags(card_graph, card_uri, model):
    """Read each parameter's ``dyn:hasIdentifiabilityFlag`` off its QV BNode.

    Iterates the resolved model's ``param_map`` (JC A/B/n/C/m; ZA C1…), finds
    each parameter's QuantityValue BNode on the card, and returns
    ``{param_name: flag}`` for the parameters that carry the per-param flag.
    Empty for cards written before the per-param flag landed.
    """
    flags = {}
    for param_name, (prop_local, _qk, _unit) in model.param_map.items():
        qv = card_graph.value(card_uri, URIRef(f"{_DYN}{prop_local}"))
        if qv is None:
            continue
        flag = card_graph.value(qv, URIRef(f"{_DYN}hasIdentifiabilityFlag"))
        if flag is not None:
            flags[param_name] = str(flag)
    return flags


def _enrich_identifiability_from_card(uncertainty, card_graph, card_uri, model):
    """Fill ``uncertainty['identifiability_flags']`` from the card TTL.

    The parameter card carries the canonical per-parameter flags; this
    back-fills them onto the reconstructed uncertainty when the JSON training
    card predates the per-param dict (or omitted it).  JSON-sourced flags win
    when already present.  Returns the (possibly newly created) uncertainty.
    """
    flags = _read_identifiability_flags(card_graph, card_uri, model)
    if not flags:
        return uncertainty
    if uncertainty is None:
        uncertainty = {}
    if not uncertainty.get("identifiability_flags"):
        uncertainty["identifiability_flags"] = flags
    return uncertainty


def _read_dqv_metrics(g, card_uri, validation=False):
    """Read DQV quality measurement values off a card.

    The fit's values by default: the measurements without
    ``dqv:computedOn``.  ``validation=True`` reads the others, the card's
    values over its run's validation set (H34); the two share metric
    names, so a single read would let one overwrite the other.
    """
    DQV = "http://www.w3.org/ns/dqv#"
    out = {}
    for _s, _p, meas in g.triples(
        (card_uri, URIRef(f"{DQV}hasQualityMeasurement"), None)
    ):
        if (g.value(meas, URIRef(f"{DQV}computedOn")) is not None) != validation:
            continue
        metric_uri = g.value(meas, URIRef(f"{DQV}isMeasurementOf"))
        value = g.value(meas, URIRef(f"{DQV}value"))
        if metric_uri is None or value is None:
            continue
        local_name = str(metric_uri).rsplit("#", 1)[-1].rsplit("/", 1)[-1]
        try:
            out[local_name] = float(value.toPython())
        except (AttributeError, ValueError):
            continue
    return out


# ----------------------------------------------------------------------
# Result reconstruction (config / training / assessment / uncertainty)
# ----------------------------------------------------------------------

def _reload_dataset(
    ontology_manager, material_uri, config_form_data,
    qm_criteria, model_family="johnson_cook",
    batch_uris=None, excluded_test_uris=None, bounds_uri=None,
    validation_test_uris=None,
):
    """Reload the CalibrationDataset for material_uri under ``model_family``.

    ``model_family`` ("johnson_cook" / "zerilli_armstrong") is resolved from
    the run's parameter card so ``dataset.model`` matches the model the run
    was trained with (and ZA bounds resolve via the material's crystal
    structure).

    Every gate the activity TTL records is re-applied here, so a loaded run
    renders the dataset it was trained on rather than a default-windowed
    re-discovery:

    - *config_form_data* supplies the three data-window knobs
      (``hasStressDropFraction`` / ``hasMinStressThreshold`` /
      ``hasMinStrainThreshold``).  The argument was previously accepted and
      dropped, which silently re-windowed every reloaded run at the loader
      defaults (0.80 / 0.0 / 0.0) — visible as a manifest and a Page-2 plot
      that disagreed with the run's own figures.
    - *batch_uris* restricts discovery to the batches recorded on
      ``dyn:hasSpecimenBatchFilter``.  ``None`` = every batch, matching both
      the loader's default and a run written before the predicate existed.
    - *excluded_test_uris* drops the gate-passing tests recorded on
      ``dyn:hasExcludedTest``.  Applied *after* the load, since a manual
      exclusion narrows the discovered set rather than the discovery query.
      ``None`` = nothing was hand-excluded.  Replaying the gates without it
      would re-admit every manually dropped test, so the browsed dataset
      would silently disagree with the one the run trained on.
    - *validation_test_uris* moves the tests recorded on
      ``dyn:hasValidationSet`` out of training into the validation set,
      after the exclusions.  ``None`` = none held out.
    - *bounds_uri* pins the bounds card recorded on ``dyn:usedJCBounds`` /
      ``dyn:usedZABounds``, so the reloaded dataset carries the corridor
      (and reference strain rate) the run actually trained under — not
      whatever card is newest at reload time.  ``None`` = automatic
      resolution, matching runs written before the link existed.
    """
    from dynamat.ontology.query.calibration_experiment_loader import (
        CalibrationExperimentLoader,
    )
    loader = CalibrationExperimentLoader(ontology_manager)
    kwargs = {}
    if qm_criteria:
        kwargs["quality_measurement_criteria"] = qm_criteria
    if batch_uris:
        kwargs["batch_uris"] = batch_uris
    for uri_key, kwarg in _CFG_WINDOW_KWARGS.items():
        value = (config_form_data or {}).get(uri_key)
        if value is not None:
            kwargs[kwarg] = value
    if bounds_uri:
        kwargs["bounds_uri"] = bounds_uri
    dataset = loader.load(material_uri, model=model_family, **kwargs)
    if excluded_test_uris:
        dataset = dataset.with_exclusions(excluded_test_uris)
    if validation_test_uris:
        dataset = dataset.with_validation_set(validation_test_uris)
    return dataset


def _keep_run_tests(dataset, tests, excluded_test_uris, run_name):
    """Leave out of *dataset* every test the run did not use.

    The recorded gates say how the tests were chosen; the run's own list
    says which they were.  Replaying the gates also finds the tests saved
    since, and every metric recomputed on them would describe another
    dataset than the run's.

    Parameters
    ----------
    dataset : CalibrationDataset
        The reloaded dataset, gates, recorded exclusions and validation
        set applied.  Its validation tests are not training tests, so
        they are not left out here although the run's list does not name
        them.
    tests : list of str
        The tests the run rests on (:func:`~dynamat.ontology.run_inputs.run_tests`).
        Empty for a run that recorded none, whose dataset stays as it is.
    excluded_test_uris : list of str or None
        The recorded exclusions.
    run_name : str
        For the log.

    Returns
    -------
    tuple of (CalibrationDataset, list of str or None)
        The dataset and its exclusions.  They name the tests left out here
        too, so that loading the data again on Page 2 does not bring them
        back.

    Notes
    -----
    A test of the run that no longer loads cannot be put back; it is logged.
    """
    if not tests:
        return dataset, excluded_test_uris
    loaded = {t.test_uri for t in dataset.tests}
    lost = set(tests) - loaded
    if lost:
        logger.warning(
            "%s: %d of the %d tests of the run do not load now: %s", run_name,
            len(lost), len(tests), shorten_names([uri.rsplit("#", 1)[-1] for uri in lost]),
        )
    extra = loaded - set(tests)
    if not extra:
        return dataset, excluded_test_uris
    logger.info("%s: %d tests the run did not use are left out", run_name, len(extra))
    return dataset.with_exclusions(extra), sorted(extra.union(excluded_test_uris or ()))


def _check_inputs(
    activity_graph, activity_uri, card_graph, card_uri, dataset, run_dir, ontology_manager,
) -> RunInputCheck:
    """Compare the files and cards the run recorded with what they hold now.

    The files with the ones just reloaded; the bounds cards the run searched
    in and the card it was derived from with those cards as they are now
    (:func:`_card_values_now`).  Logs one line when something changed.  A run
    written before checksums were recorded has nothing to compare, and is
    not reported here.
    """
    recorded = read_used_files(activity_graph, activity_uri)
    current = dataset.used_files() if hasattr(dataset, "used_files") else {}
    cards = {**read_used_values(activity_graph, activity_uri),
             **read_derivations(card_graph, card_uri)}
    check = compare_run_inputs(
        recorded, current, run_tests(activity_graph, activity_uri),
        cards=cards, cards_now=_card_values_now(cards, run_dir, card_graph, card_uri,
                                                ontology_manager),
    )
    if check.differences:
        logger.warning("%s: %s", run_dir.name, check.summary())
    return check


def _card_values_now(cards, run_dir, card_graph, card_uri, ontology_manager) -> dict[str, str | None]:
    """The checksum of each of *cards*' values as it is now; ``None`` for one not found.

    A bounds card is found as a calibration run finds it: a derivation
    folder of the run's material in the run's calibration root
    (:func:`~dynamat.ontology.query.bounds_card_index.list_bounds_cards`),
    else the ontology graph (the catalog's cards).  A parameter card is
    found in its run's folder, which is named after it
    (``<run>_CalibCard`` in ``single_seed/<run>/`` or ``ensemble/<run>/``),
    beside this run's.
    """
    from dynamat.ontology.card_digest import card_value_digest
    from dynamat.ontology.query.bounds_card_index import list_bounds_cards

    material_root = run_dir.parent.parent
    folder_cards = {
        c.card_uri: c.value_digest for c in list_bounds_cards(
            [material_root.parent], material_root.name,
            _read_material_uri(card_graph, card_uri) or "",
        )
    }
    graph = getattr(ontology_manager, "graph", None)
    now: dict[str, str | None] = {}
    for uri in cards:
        if uri in folder_cards:
            now[uri] = folder_cards[uri] or None
        elif uri.endswith("_CalibCard"):
            run_name = uri.rsplit("#", 1)[-1].removesuffix("_CalibCard")
            now[uri] = _parameter_card_digest(material_root, run_name, uri)
        else:
            now[uri] = card_value_digest(graph, uri) if graph is not None else None
    return now


def _parameter_card_digest(material_root: Path, run_name: str, card_uri: str) -> str | None:
    """The checksum of a parameter card's values, from its run folder; ``None`` when not there."""
    from dynamat.ontology.card_digest import card_value_digest

    for shape in ("single_seed", "ensemble"):
        path = material_root / shape / run_name / f"{run_name}_parameter_card.ttl"
        if path.is_file():
            try:
                return card_value_digest(Graph().parse(path, format="turtle"), card_uri)
            except Exception:  # an unreadable card is one not found
                logger.debug("Could not read %s", path, exc_info=True)
    return None


def _reconstruct_training_config(
    method_uri, pinn_form_data, simplified_form_data, json_data,
):
    """Rebuild the TrainingConfig / JCFitConfig dataclass."""
    if method_uri == METHOD_SIMPLIFIED_FIT:
        return _reconstruct_jc_fit_config(simplified_form_data, json_data)
    return _reconstruct_pinn_training_config(pinn_form_data, json_data)


# Property local-name -> TrainingConfig dataclass field name.
#
# The constitutive-optimizer + lambda-direct + random-init knobs were
# renamed from the JC-specific vocabulary (``hasJC*`` / ``jc_*``) to the
# model-agnostic ``hasConstitutive*`` / ``constitutive_*`` in the
# method/model deconflation sweep.  Both the new names AND the original
# ``hasJC*`` names are mapped (the latter -> the *new* field names) so
# run folders written before the data migration still reload.  Note the
# old name for grad-clip is ``hasJCGradientClip`` (matching the ontology
# property + writer) — the earlier map keyed ``hasJCGradClip``, which
# never matched what was actually written, so reloaded runs silently
# fell back to the default clip; using the correct name fixes that.
_PINN_PROPERTY_TO_FIELD = {
    "hasBranchDims": "branch_dims",
    "hasCouplingDims": "coupling_dims",
    "hasActivation": "activation",
    "hasOutputActivation": "output_activation",
    "hasPhase1Epochs": "phase1_epochs",
    "hasPhase2Start": "phase2_start",
    "hasPhase3Start": "phase3_start",
    "hasMaxEpochs": "max_epochs",
    "hasLearningRate": "lr_initial",
    "hasLearningRateInitial": "lr_initial",   # T-Box spelling on every card
    "hasLearningRateFinal": "lr_final",
    "hasEMAAlpha": "ema_alpha",
    # The T-Box spells these hasLambdaPhysics / hasLambdaPhysicsOff —
    # the short keys never matched a written card, so reconstruction
    # silently fell back to the dataclass defaults (0.3 / 0.1).  Both
    # spellings are kept: long = what every card actually carries,
    # short = defensive dual-read, same pattern as the hasJC* legacy
    # block below.
    "hasLambdaPhys": "lambda_phys",
    "hasLambdaPhysics": "lambda_phys",
    "hasLambdaConstitutiveDirect": "lambda_constitutive_direct",
    "hasLambdaPhysOff": "lambda_phys_off",
    "hasLambdaPhysicsOff": "lambda_phys_off",
    "hasElasticCapTraining": "elastic_cap_training",
    "hasAnchorBranches": "anchor_branches",
    "hasLambdaBound": "lambda_bound",
    "hasConstitutiveOptimizer": "constitutive_optimizer",
    "hasConstitutiveLearningRate": "constitutive_lr",
    "hasConstitutiveLearningRateFinal": "constitutive_lr_final",
    "hasConstitutiveMomentum": "constitutive_momentum",
    "hasConstitutiveGradientClip": "constitutive_grad_clip",
    "hasFixedParameters": "fixed_params",
    # Input domain.  Absent on cards written before 2026-08-06, which
    # reconstruct as None — exactly right, since those runs derived every
    # edge from their dataset.
    "hasStrainBoxMinimum": "eps_box_min",
    "hasStrainBoxMaximum": "eps_box_max",
    "hasRateBoxMinimum": "rate_box_min",
    "hasRateBoxMaximum": "rate_box_max",
    "hasHomologousTemperatureBoxMinimum": "tstar_box_min",
    "hasHomologousTemperatureBoxMaximum": "tstar_box_max",
    # Runs saved before 2026-12-08 stored a ratio; their files were brought
    # forward by tools/migrations/migrate_collocation_ratio_to_count.py.
    "hasOnTrajectoryNPoints": "on_trajectory_n_points",
    "hasCollocationEarlyStrain": "collocation_early_strain",
    "hasCollocationEarlyFrac": "collocation_early_frac",
    "hasCollocationEarlyFraction": "collocation_early_frac",  # T-Box spelling
    "hasOnTrajectoryResampleInterval": "on_trajectory_resample_interval",
    "hasOffTrajectoryNPoints": "off_trajectory_n_points",
    "hasOffTrajectoryResampleInterval": "off_trajectory_resample_interval",
    # Absent on runs written before 2026-12-10, which reconstruct at the
    # dataclass default "value" — the only form those runs had.
    "hasOffTrajectoryPhysicsForm": "off_trajectory_form",
    "hasLogInterval": "log_interval",
    "hasMetricsInterval": "metrics_interval",
    "hasConvergenceCheckInterval": "convergence_check_interval",
    "hasDataLossRelTol": "data_loss_rel_tol",
    "hasPhysLossRelTol": "phys_loss_rel_tol",
    "hasPhysicsLossRelTol": "phys_loss_rel_tol",  # T-Box spelling
    "hasParamRelTol": "param_rel_tol",
    "hasRandomConstitutiveInit": "random_constitutive_init",
    "hasSeed": "seed",
    # The authored entropy source.  Absent on runs written before it
    # existed, which reconstruct at the dataclass default — correct, since
    # those runs had no root: they seeded directly off hasSeed.
    "hasRootSeed": "root_seed",
    # Ensemble shape.  Wizard-page widgets until 2026-08-06, so runs older
    # than that carry neither predicate and reconstruct single-seed; the
    # ensemble branch of this loader seeds the form dict from the
    # activity's own dyn:hasEnsembleSize instead.
    "hasEnsembleEnabled": "ensemble_enabled",
    "hasEnsembleMemberCount": "ensemble_size",
    # Absent on campaigns run before 2026-08-11, which reconstruct at
    # False — correct, since those campaigns exported every member.
    "hasDiscardFailingMembers": "discard_failing_members",
    # Absent on runs before 2026-12-17, which reconstruct at False.  Not
    # inferred from hasDiscardFailingMembers: that flag has been on for
    # campaigns of every material since August, and reading it as the
    # stop would carry the Al7075-T6 limit onto a Fork of any of them.
    "hasStopAtPhase1Swap": "stop_at_phase1_swap",
    # Recorded checkpoint-selection rules (no form field).  The clean_*
    # values have not changed since the latch landed (2026-08-04), so an
    # absent one reconstructs truthfully at the dataclass default.  The
    # Phase-1 limit has no such history: see
    # _reconstruct_pinn_training_config.
    "hasPhase1ThermalRatioLimit": "phase1_thermal_ratio_limit",
    "hasCleanProbeStrainCount": "clean_probe_strains",
    "hasCleanProbeRateCount": "clean_probe_rates",
    "hasCleanProbeStrainFloor": "clean_probe_strain_floor",
    "hasCleanMonotoneTolerance": "clean_mono_tol_mpa",
    "hasCleanMinimumRateSpread": "clean_min_spread",
    "hasCleanSpreadStrain": "clean_spread_strain",
    # --- Dual-read: pre-migration JC-named predicates -> new fields ---
    "hasLambdaJCDirect": "lambda_constitutive_direct",
    "hasJCOptimizer": "constitutive_optimizer",
    "hasJCLearningRate": "constitutive_lr",
    "hasJCLearningRateFinal": "constitutive_lr_final",
    "hasJCMomentum": "constitutive_momentum",
    "hasJCGradientClip": "constitutive_grad_clip",
    "hasRandomJCInit": "random_constitutive_init",
}


def _reconstruct_pinn_training_config(form_data, json_data):
    """Build a TrainingConfig from parsed form data."""
    from dynamat.models.calibration.pinn.core.config import TrainingConfig
    cfg = TrainingConfig()
    # A run recorded without a Phase-1 limit was not checked: every run
    # before 2026-12-15.  Reconstructing today's default would have a
    # re-export of it claim a check it never had.  The loop restores the
    # limit when the run recorded one.
    cfg.phase1_thermal_ratio_limit = None
    if not form_data:
        return cfg
    for prop_uri, value in form_data.items():
        local = prop_uri.rsplit("#", 1)[-1].rsplit("/", 1)[-1]
        field_name = _PINN_PROPERTY_TO_FIELD.get(local)
        if field_name is None or not hasattr(cfg, field_name):
            continue
        try:
            if (
                field_name in ("branch_dims", "coupling_dims")
                and isinstance(value, str)
            ):
                if (
                    field_name == "coupling_dims"
                    and value.strip().lower() == "none"
                ):
                    # "none" sentinel from the TTL writer: pure separable.
                    value = None
                else:
                    parts2 = [p.strip() for p in value.split(",") if p.strip()]
                    if not parts2:
                        # Empty string would coerce to (), which
                        # TrainingConfig forbids; keep the default.
                        continue
                    value = tuple(int(p) for p in parts2)
            if field_name == "metrics_interval":
                # 0 is the TTL sentinel for "follow log_interval", which
                # the config expresses as None.  Anything unparseable
                # raises here and leaves the default in place.
                value = int(value) or None
            if field_name == "fixed_params" and isinstance(value, str):
                # "A=575.0;m=1.0" → dict; ""/"none" → None.  A malformed
                # string raises ValueError → caught below, default kept.
                from dynamat.models.calibration.pinn.core.config import (
                    parse_fixed_params,
                )
                value = parse_fixed_params(value)
            if field_name in (
                "eps_box_min", "eps_box_max", "rate_box_min",
                "rate_box_max", "tstar_box_min", "tstar_box_max",
            ):
                # Explicit coercion: these six are ``float | None`` and
                # ``None`` is meaningful (derive the edge from the dataset),
                # so a blank must land as None rather than as a string that
                # every downstream float() call happens to survive.  This
                # loop setattrs onto an already-constructed config, so
                # __post_init__ never re-runs to catch the wrong type.
                value = (
                    None
                    if value is None or str(value).strip() == ""
                    else float(value)
                )
            if (
                field_name in (
                    "activation", "output_activation", "constitutive_optimizer",
                    "off_trajectory_form",
                )
                and isinstance(value, str)
                and ("#" in value or "/" in value)
            ):
                value = _resolve_torch_name_from_uri(value)
            setattr(cfg, field_name, value)
        except (TypeError, ValueError):
            logger.debug(
                "Could not coerce hyperparameter %s=%r onto TrainingConfig.%s",
                prop_uri, value, field_name,
            )
            continue
    return cfg


def _resolve_torch_name_from_uri(uri):
    """Map an Activation_*/Optimizer_* URI back to its torch name."""
    local = uri.rsplit("#", 1)[-1].rsplit("/", 1)[-1]
    if "_" in local:
        return local.split("_", 1)[1].lower()
    return local.lower()


#: ``dyn:`` property local name → :class:`JCFitConfig` field, for the
#: five ``dyn:SimplifiedFitHyperparameterConfig`` properties.  Keys are
#: the ontology's exact spelling and values its ``gui:hasFieldName``
#: annotation (``hyperparameter_config_class.ttl``, groupOrder 1) — the
#: same pairing ``CalibrationTTLWriter`` serialises from, so the two
#: directions cannot drift apart silently.
#:
#: Four of these keys were previously misspelled (``hasFtol`` /
#: ``hasXtol`` / ``hasGtol`` / ``hasMaxNFev``), so every scipy knob was
#: dropped on load and silently replaced by the ``JCFitConfig`` default.
#: Three of the four defaults happen to equal the values the wizard
#: writes (1e-8), which is why only ``max_nfev`` (default ``None`` vs a
#: written 1200) showed the loss in a re-export diff.
_FIT_PROPERTY_TO_FIELD = {
    "hasOptimizerMethod": "method",
    "hasFTol": "ftol",
    "hasXTol": "xtol",
    "hasGTol": "gtol",
    "hasMaxFunctionEvaluations": "max_nfev",
    # Shared with the PINN branch (domain dyn:HyperparameterConfig).
    "hasFixedParameters": "fixed_params",
    # Uncertainty-estimator settings.  These do NOT make the run an
    # ensemble in the PINN sense (no seed folders, no prov:hadMember) —
    # they select how a single fit estimates its standard errors.
    "hasEnsembleMode": "ensemble_mode",
    "hasResampleCount": "n_members",
    "hasResampleSeed": "seed",
}


def _reconstruct_jc_fit_config(form_data, json_data):
    """Build a JCFitConfig from parsed form data.

    Mirrors :func:`_reconstruct_pinn_training_config` for the
    SimplifiedFit branch, including the enumerated-choice inverse
    mapping: ``dyn:hasOptimizerMethod`` is an object property, so the
    TTL carries ``dyn:OptimizerMethod_TRF`` while ``JCFitConfig.method``
    wants the scipy token ``"trf"``.  Without the translation the URI
    reached the config verbatim, and the next export both wrote it into
    the training-card JSON and failed the writer's ``dyn:hasTorchName``
    lookup — dropping ``dyn:hasOptimizerMethod`` from the re-exported
    activity entirely.
    """
    from dynamat.models.calibration.fit.core.fit import JCFitConfig
    cfg = JCFitConfig()
    if not form_data:
        return cfg
    for prop_uri, value in form_data.items():
        local = prop_uri.rsplit("#", 1)[-1].rsplit("/", 1)[-1]
        field_name = _FIT_PROPERTY_TO_FIELD.get(local)
        if field_name is None or not hasattr(cfg, field_name):
            continue
        try:
            if (
                field_name == "method"
                and isinstance(value, str)
                and ("#" in value or "/" in value)
            ):
                value = _resolve_torch_name_from_uri(value)
            if field_name in ("max_nfev", "n_members", "seed") and value is not None:
                value = int(value)
            if (
                field_name == "ensemble_mode"
                and isinstance(value, str)
                and ("#" in value or "/" in value)
            ):
                # dyn:EnsembleMode_Bootstrap -> "bootstrap", the same
                # URI -> torch-name inverse the optimiser method uses.
                value = _resolve_torch_name_from_uri(value)
            if field_name == "fixed_params" and isinstance(value, str):
                # "A=575.0;m=1.0" → dict; ""/"none" → None.  Same
                # serialised form and same parser as the PINN branch, so
                # a pin round-trips identically on either method.
                from dynamat.models.calibration.pinn.core.config import (
                    parse_fixed_params,
                )
                value = parse_fixed_params(value)
            setattr(cfg, field_name, value)
        except (TypeError, ValueError):
            logger.debug(
                "Could not coerce hyperparameter %s=%r onto JCFitConfig.%s",
                prop_uri, value, field_name,
            )
            continue
    return cfg


def _reconstruct_training_result(
    run_dir, training_config, method_uri, json_data, model, ctx,
):
    """Rebuild TrainingResult (PINN) or a FitResult (SimplifiedFit).

    SimplifiedFit has no checkpoint — the scipy fit is fully described
    by the training-card JSON.  Rebuild a :class:`FitResult` so the
    SimplifiedFit evaluation pages (parameter card, convergence panel,
    residual overlay) see the same shape a fresh run produces.  The
    Jacobian / residual arrays are not persisted (the pages don't read
    them); the scipy convergence counters round-trip through the JSON
    optimizer block when present, else default to ``None``.

    ``model`` / ``ctx`` are the resolved constitutive model + its scalar
    context: the checkpoint loader reconstructs the parameter layer with
    the model's parameter count (so a ZA checkpoint loads cleanly) and
    the SimplifiedFit branch orders its parameter array by the model.

    A PINN run's network, parameters and sigmoid values are those of the
    checkpoint its card was exported from (:func:`network_checkpoint`:
    the training card's ``export_snapshot``, ``final`` for a run older
    than the snapshot choice), as a snapshot Rebuild leaves them on the
    state; the training record (epochs, convergence, best losses) is
    ``checkpoint_final.pt``'s.  Until 2026-12-22 everything came from
    ``checkpoint_final.pt``: a re-save without a Rebuild wrote the last
    epoch's parameters onto a card labelled ``best_clean``, and an
    ensemble merge took its members' consensus over their last epochs.
    """
    if method_uri == METHOD_SIMPLIFIED_FIT:
        return _reconstruct_fit_result(json_data, model)
    final_path = resolve_run_artefact(run_dir, "checkpoint_final.pt")
    if final_path is None:
        raise FileNotFoundError(
            f"PINN run {run_dir} missing checkpoint_final.pt -- cannot "
            "reconstruct TrainingResult."
        )
    card_path = network_checkpoint(run_dir, is_ensemble=False)
    from dynamat.models.calibration.pinn.core.training import TrainingResult
    from dynamat.models.calibration.pinn.forward.checkpoint import (
        load_constitutive_model,
    )

    network, parameter_layer = load_constitutive_model(
        card_path, config=training_config, device="cpu",
        model=model, ctx=ctx,
    )

    import torch
    snapshot = torch.load(card_path, map_location="cpu", weights_only=False)
    final = (snapshot if card_path == final_path
             else torch.load(final_path, map_location="cpu", weights_only=False))

    return TrainingResult(
        network=network,
        parameter_layer=parameter_layer,
        jc_params=dict(
            snapshot.get("jc_params") or json_data.get("jc_params") or {}
        ),
        sigmoid_values=dict(snapshot.get("sigmoid_values") or {}),
        final_epoch=int(final.get("epoch", 0)),
        converged=bool(final.get("converged", False)),
        convergence_epoch=final.get("convergence_epoch"),
        best_data_loss=float(final.get("best_data_loss", float("nan"))),
        best_phys_loss=float(final.get("best_phys_loss", float("nan"))),
        output_dir=run_dir,
    )


#: Summary keys the card states: its quality values and the profile that
#: judged them.  On a reopened run they come from the card, not the CSV.
_CARD_SUMMARY_KEYS = frozenset(
    [key for key, _uri in QUALITY_METRICS]
    + ["surface_profile", "surface_profile_version"]
)
_CARD_METRICS = frozenset(uri.split(":", 1)[1] for _key, uri in QUALITY_METRICS)


def _read_run_card(run_dir):
    """A single-seed run's parameter card as ``(graph, card URI)``; ``None`` if it has none."""
    try:
        card_path = _locate_parameter_card(run_dir, is_ensemble=False)
        card_graph = Graph().parse(str(card_path), format="turtle")
        return card_graph, _find_parameter_card_subject(
            card_graph, ttl_path=card_path, is_ensemble=False,
        )
    except (FileNotFoundError, ValueError):
        logger.debug("%s: no parameter card to read quality values from", run_dir.name)
        return None


def _quality_from_card(assessment, card_graph, card_uri, run_name):
    """Put the card's quality values and surface profile over the assessment CSV's.

    The card is the run's record.  A data pass can change it without
    rewriting ``assessment/*.csv`` beside it: the per-model re-score of
    2026-08-14 (data ``ae08db537``) changed the surface values and verdicts
    of the SS316 PINN cards only.  An in-place re-save writes the summary
    back to the card, so the summary's quality keys become exactly what the
    card states (a key it does not state is dropped) and its profile the
    one the card links (none if it links none).  The CSV keeps everything
    else: the per-test rows, the IQRs, the test count.  A card metric
    outside :data:`QUALITY_METRICS` cannot be written back and is logged.
    A card without quality values leaves the assessment as it is.

    Parameters
    ----------
    assessment : dict or None
        :func:`_reconstruct_assessment`'s result.
    card_graph : rdflib.Graph
        The run's parameter card.
    card_uri : rdflib.URIRef
        The card's subject.
    run_name : str
        For the log.

    Returns
    -------
    dict or None
        The assessment with the card's summary keys.
    """
    from dynamat.models.calibration.pinn.assessment.surface_gate import (
        profile_from_individual_uri,
    )

    values = _read_dqv_metrics(card_graph, card_uri)
    if not values:
        return assessment
    validation = quality_summary(_read_dqv_metrics(card_graph, card_uri, validation=True))
    unknown = sorted(set(values) - _CARD_METRICS)
    if unknown:
        logger.warning(
            "%s: the card states quality values no writer knows; a re-save "
            "will not keep them: %s", run_name, ", ".join(unknown),
        )
    out = dict(assessment or {"per_test": [], "per_test_arrays": {}})
    summary = {key: value for key, value in (out.get("summary") or {}).items()
               if key not in _CARD_SUMMARY_KEYS}
    summary.update(quality_summary(values))
    profile = card_graph.value(card_uri, URIRef(f"{_DYN}usedSurfaceProfile"))
    named = profile_from_individual_uri(str(profile)) if profile is not None else None
    if named is not None:
        summary["surface_profile"], summary["surface_profile_version"] = named
    out["summary"] = summary
    # The validation set's values follow the card the same way; the CSV
    # keeps its count and IQRs.  No values on the card: none on a re-save.
    kept = {key: value for key, value in (out.get("validation_summary") or {}).items()
            if key not in _CARD_SUMMARY_KEYS}
    out["validation_summary"] = {**kept, **validation} if validation else None
    return out


def _reconstruct_assessment(run_dir):
    """Read the assessment CSVs: the training tests' and the validation set's.

    ``per_test_metrics.csv`` + ``material_summary.csv``, then
    ``validation_per_test_metrics.csv`` + ``validation_summary.csv`` when
    the run held tests out (``validation_summary`` is ``None`` otherwise).
    """
    assessment_dir = run_dir / "assessment"
    per_test_csv = assessment_dir / "per_test_metrics.csv"
    summary_csv = assessment_dir / "material_summary.csv"
    if not per_test_csv.exists() and not summary_csv.exists():
        return None

    validation_rows = _read_csv_rows(assessment_dir / "validation_per_test_metrics.csv")
    return {
        "per_test": _read_csv_rows(per_test_csv),
        "summary": next(iter(_read_csv_rows(summary_csv)), {}),
        "per_test_arrays": {},
        "validation_per_test": validation_rows,
        "validation_summary": next(
            iter(_read_csv_rows(assessment_dir / "validation_summary.csv")), None,
        ),
        "validation_per_test_arrays": {},
    }


def _read_csv_rows(path):
    """Rows of an assessment CSV, cells coerced; ``[]`` when it does not exist."""
    if not path.exists():
        return []
    with path.open("r", newline="") as f:
        return [{k: _coerce_csv_value(v) for k, v in row.items()}
                for row in csv.DictReader(f)]


def _coerce_csv_value(value):
    """Coerce a CSV cell to int / float / str (in that priority)."""
    if value == "" or value is None:
        return None
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def _reconstruct_fit_result(json_data, model):
    """Rebuild a Fit ``FitResult`` from the training-card JSON.

    Returns ``None`` when the JSON carries no fitted parameters (a
    malformed or partial card) — the SimplifiedFit pages then render
    empty rather than raising.  Convergence counters come from the
    JSON ``optimizer`` block (persisted by ``_build_optimizer_block``
    when the writer ran with a FitResult in state); they default to
    ``None`` for cards written before convergence persistence landed.

    ``params_array`` is ordered by ``model.param_names`` (JC A/B/n/C/m;
    ZA C1…/m or C1…/n) so the SimplifiedFit pages index it consistently
    with the active model.
    """
    if not json_data:
        return None
    params = dict(json_data.get("jc_params") or {})
    if not params:
        return None

    import numpy as np
    from dynamat.models.calibration.fit.core.fit import FitResult

    try:
        params_array = np.array(
            [params[p] for p in model.param_names], dtype=float,
        )
    except KeyError:
        params_array = np.array(list(params.values()), dtype=float)

    opt = json_data.get("optimizer") or {}
    return FitResult(
        params=params,
        params_array=params_array,
        # Jacobian / residuals are not serialised — the evaluation pages
        # read neither; the uncertainty matrices round-trip separately.
        jacobian=np.empty((0, len(params_array))),
        residuals=np.empty(0),
        cost=opt.get("cost"),
        optimality=opt.get("optimality"),
        nfev=opt.get("nfev"),
        njev=opt.get("njev"),
        success=opt.get("success"),
        message=opt.get("message", "") or "",
        n_tests=json_data.get("n_tests") or 0,
        n_points=json_data.get("n_points") or 0,
        n_effective=json_data.get("n_effective") or 0,
    )


def _reconstruct_uncertainty(json_data):
    """Build an UncertaintyResult dict from the training card JSON."""
    import numpy as np

    if not json_data:
        return None
    out = {}
    if "standard_errors" in json_data:
        out["standard_errors"] = dict(json_data["standard_errors"] or {})
    if "standard_errors_curvature" in json_data:
        out["standard_errors_curvature"] = dict(
            json_data["standard_errors_curvature"] or {}
        )
    for matrix_key in ("covariance_matrix", "correlation_matrix",
                       "robust_correlation_matrix"):
        if json_data.get(matrix_key) is not None:
            try:
                out[matrix_key] = np.array(
                    json_data[matrix_key], dtype=float,
                )
            except (TypeError, ValueError):
                continue
    if "residual_variance" in json_data:
        out["residual_variance"] = json_data["residual_variance"]
    if "identifiability_flags" in json_data:
        out["identifiability_flags"] = dict(json_data["identifiability_flags"] or {})
    if "identifiability_flag_m" in json_data:
        out["identifiability_flag_m"] = json_data["identifiability_flag_m"]
    # Which estimator the SEs above came from.  Restored so a reopened
    # run re-exports under its own basis instead of silently dropping
    # ``dyn:hasUncertaintySource`` -- the writer reads exactly these two
    # keys (``models.calibration.io.ttl_writer.uncertainty_source``), so leaving them
    # out relabels a cluster-robust card as the i.i.d. one it supersedes.
    for key in ("uncertainty_source", "uncertainty_basis", "n_clusters"):
        if json_data.get(key) is not None:
            out[key] = json_data[key]
    return out or None


# ----------------------------------------------------------------------
# File-locator + JSON read helpers
# ----------------------------------------------------------------------

def _locate_training_card_json(run_dir):
    """Find the training card JSON in run_dir."""
    return resolve_run_artefact(run_dir, "training_card.json")


def resolve_run_artefact(run_dir: Path, basename: str) -> Path | None:
    """Locate a top-level run-artefact file by base name.

    The GUI finalize step prefix-renames every top-level file in a
    finalized run to ``<run_name>_<basename>`` (e.g.
    ``PINN_A356_001_checkpoint_final.pt``); freshly trained runs
    that have not yet been promoted to the user-facing destination
    still carry the bare ``<basename>`` form (e.g. the test fixtures,
    and a tempdir mid-training).  Both forms should resolve.

    Search order: ``<run_dir>/<run_dir.name>_<basename>`` first, then
    ``<run_dir>/<basename>``, then a ``*<basename>`` glob as a last
    resort.  Returns the first hit, or ``None`` when nothing matches.

    Public (no leading underscore) so consumers in the ``pages/``
    package can share the resolution rule — currently
    :class:`CalibrationLauncherPage._resolve_parent_checkpoint` and
    :class:`ModelBrowserPage._render_progression`.

    Parameters
    ----------
    run_dir : pathlib.Path
        The run folder to search. Not required to exist.
    basename : str
        Bare artefact name, e.g. ``"checkpoint_final.pt"``.

    Returns
    -------
    pathlib.Path or None
        The first match in the documented search order, or ``None`` when
        no form of the name is present.
    """
    prefixed = run_dir / f"{run_dir.name}_{basename}"
    if prefixed.is_file():
        return prefixed
    bare = run_dir / basename
    if bare.is_file():
        return bare
    matches = sorted(run_dir.glob(f"*{basename}"))
    return matches[0] if matches else None


def ensemble_member_dirs(run_dir: Path) -> list[Path]:
    """Return the run folders of an ensemble's members.

    The members are the cards the ensemble's parameter card names with
    ``prov:hadMember``, found back in the sibling ``single_seed/`` folder;
    one that is not on disk is left out with a warning.  The Shot
    Predictor reads its median member's network through
    :func:`network_checkpoint`.

    Parameters
    ----------
    run_dir : pathlib.Path
        The ensemble's run folder.

    Returns
    -------
    list of pathlib.Path
        In no particular order: a member is told by its seed, not its place.

    Raises
    ------
    FileNotFoundError
        If *run_dir* holds no parameter card.
    ValueError
        If the card is not an ensemble card.
    """
    card_path = _locate_parameter_card(run_dir, is_ensemble=True)
    card_graph = Graph()
    card_graph.parse(str(card_path), format="turtle")
    card_uri = _find_parameter_card_subject(
        card_graph, ttl_path=card_path, is_ensemble=True,
    )
    return _resolve_seed_run_dirs(run_dir, _read_seed_card_uris(card_graph, card_uri))


def network_checkpoint(run_dir: Path, *, is_ensemble: bool) -> Path:
    """Return the checkpoint of the network a run's parameter card describes.

    A single-seed run's card was exported from the checkpoint its training
    card names with ``export_snapshot``.  An ensemble trains no network of
    its own: its median member stands for it, as on the wizard's ensemble
    pages, at the snapshot that member contributed to the ensemble.  The
    training card names that member by ``median_seed_index`` into
    ``per_seed``, and the member is matched by its seed.

    Parameters
    ----------
    run_dir : pathlib.Path
        The run folder.
    is_ensemble : bool
        Whether the run is an ensemble.

    Returns
    -------
    pathlib.Path
        The checkpoint file.

    Raises
    ------
    ValueError
        If the run has no such network on disk (a least-squares fit, an
        ensemble whose training card names no median member, a member or
        checkpoint that is missing), said as a sentence for the user.
    """
    card = _training_card(run_dir)
    stage = card.get("export_snapshot")
    if is_ensemble:
        try:
            median = card["per_seed"][card["median_seed_index"]]
        except (KeyError, IndexError, TypeError):
            raise ValueError(
                f"The training card of {run_dir.name} does not name its median member.",
            ) from None
        member = next(
            (d for d in ensemble_member_dirs(run_dir)
             if _training_card(d).get("seed") == median.get("seed")), None)
        if member is None:
            raise ValueError(
                f"The median member of {run_dir.name} (seed {median.get('seed')}) "
                f"is not on disk.",
            )
        run_dir, stage = member, median.get("export_snapshot")
    # Runs older than the snapshot choice were exported from their last checkpoint.
    name = f"checkpoint_{stage or 'final'}.pt"
    checkpoint = resolve_run_artefact(run_dir, name)
    if checkpoint is None:
        raise ValueError(f"{run_dir.name} has no trained network ({name}).")
    return checkpoint


def _training_card(run_dir: Path) -> dict:
    """The run's training card, ``{}`` when it has none."""
    path = _locate_training_card_json(run_dir)
    return {} if path is None else _read_json(path)


def _read_json(path):
    """Read a JSON file and return its parsed dict."""
    try:
        with path.open("r") as f:
            return json.load(f)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in calibration training card {path}: {exc}",
        ) from exc

