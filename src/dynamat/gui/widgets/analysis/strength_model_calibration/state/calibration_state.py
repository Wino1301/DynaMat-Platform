"""Shared state for the Strength-Model Calibration Wizard.

Role
----
Single dataclass passed by the wizard to every page; the pages
mutate it across the 4-page workflow (DQV setup → dataset
exploration → training → evaluation).  Form-data-only design:
ontology-class form bodies live as ``{property_uri: value}`` dicts
keyed by the ontology's prefixed URI strings.  Only runtime
objects (the loaded dataset, the trainer's result, the
assessor's dict) carry typed structure; the rest stays dict-shaped
so adding a property to the ontology automatically extends the
form without a state-class edit.

Ontology Terms
--------------
- :class:`dyn:Material` — URI stored in ``material_uri``.
- :class:`dyn:CalibrationMethod` individuals — ``method_uri``
  carries either ``dyn:PINN`` or ``dyn:SimplifiedFit``.
- :class:`dyn:CalibrationConfig` — form data dict keyed by
  ``dyn:has*`` property URIs (DataWindow knobs: stress-drop
  fraction + minimum stress / strain thresholds).
- :class:`dyn:PINNHyperparameterConfig` /
  :class:`dyn:SimplifiedFitHyperparameterConfig` — per-method
  hyperparameter form data dicts.

Related Modules
---------------
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration.calibration_wizard`
  — owns the state instance and shares it with every page.
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_writer`
  — consumes state at export time to build writer-input dicts.
- :mod:`dynamat.ontology.query.calibration_experiment_loader.CalibrationDataset`
  — runtime type of ``dataset``.
- :mod:`dynamat.models.calibration.pinn` — ``training_result`` is a
  ``TrainingResult`` (single-seed) or ``EnsembleResult`` (ensemble).
- :mod:`dynamat.models.calibration.fit` — ``training_config`` may be a
  ``JCFitConfig`` when ``method_uri`` is ``dyn:SimplifiedFit``.

Public API
----------
- :class:`CalibrationState`
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..constants import DYN_NS

if TYPE_CHECKING:
    # Runtime objects on the state are typed via TYPE_CHECKING so the
    # state module itself stays importable without torch / scipy /
    # rdflib in the load path.
    from rdflib import Graph

    from dynamat.models.calibration.fit.core.fit import FitResult, JCFitConfig
    from dynamat.models.calibration.pinn.assessment.ensemble_assessor import (
        EnsembleAssessmentResult,
    )
    from dynamat.models.calibration.pinn.assessment.model_assessor import AssessmentResult
    from dynamat.models.calibration.pinn.assessment.uncertainty import UncertaintyResult
    from dynamat.models.calibration.pinn.core.config import TrainingConfig
    from dynamat.models.calibration.pinn.core.training import TrainingResult
    from dynamat.models.calibration.pinn.ensemble.runner import EnsembleResult
    from dynamat.models.constitutive import ConstitutiveModel, ModelContext
    from dynamat.ontology.payload_checksum import RunInputCheck
    from dynamat.ontology.query.calibration_experiment_loader import CalibrationDataset


#: Short display labels for the ``param_map`` unit tokens used by the
#: parameter tables / plot axes.  Falls back to the token's local name.
_UNIT_DISPLAY_LABELS: dict[str, str] = {
    "unit:MegaPA": "MPa",
    "unit:UNITLESS": "—",
    "unit:PER-K": "1/K",
}


#: Sentinel value used in ``CalibrationState.selected_model_id`` to mean
#: "the ensemble aggregate row" (as opposed to an integer seed index).
#: Exported here so consumer pages can compare without re-spelling the
#: string literal — typo-resistant + grep-able.
SELECTED_MODEL_ENSEMBLE: str = "ensemble"


@dataclass
class CalibrationState:
    """Wizard-wide state for the 4-page calibration workflow.

    Attributes
    ----------
    material_uri : str or None
        Full ``dyn:Material`` URI selected on Page 1.
    material_name : str or None
        Human-readable label shown in the combo box; used in
        export-time artefact naming.
    selected_method_uris : list[str]
        Manufacturing-method URIs checked on Page 1; empty means
        "no method filter" (include all batches).
    quality_measurement_criteria : dict or None
        ``{metric_uri: (operator, threshold)}`` from the DQV metric
        gate widget on Page 1.  ``None`` means no metric gates.
    batch_uris : list[str] or None
        Resolved batch URIs from ``selected_method_uris``.  ``None``
        means "all batches for this material".
    excluded_test_uris : list[str] or None
        Tests the operator unchecked by hand on Page 2's manifest table
        after they had passed every gate.  ``None`` or empty means "use
        every gate-passing test".  Applied by Page 2 through
        :meth:`CalibrationDataset.with_exclusions` — a narrowing of the
        discovered set, not of the discovery query, which is what
        distinguishes it from :attr:`batch_uris`.  Recorded on the
        activity as ``dyn:hasExcludedTest`` and replayed on
        Load / Fork / Continue so a reproduced run trains on the same
        tests rather than the gate-only superset.
    validation_test_uris : list[str] or None
        Gate-passing tests the operator held out of training on Page 2's
        Validation column, to score the card on.  ``None`` or empty means
        "no validation set".  Applied by Page 2 through
        :meth:`CalibrationDataset.with_validation_set` after the
        exclusions; disjoint from :attr:`excluded_test_uris`.  Recorded on
        the activity as ``dyn:hasValidationSet`` and replayed on
        Load / Fork / Continue.
    calibration_config_form_data : dict or None
        ``dyn:CalibrationConfig`` form body keyed by property URI.
        Populated by the auto-built form on Page 1; consumed by the
        writer's ``_write_calibration_config`` at export.
    input_check : RunInputCheck or None
        Set when the state comes from a saved run: that run's input files
        against the ones on disk at the time it was opened.
    selected_bounds_uri : str or None
        Bounds-card pin from Page 1's card selector.  ``None`` (the
        selector's Auto entry, and the default) means automatic
        resolution — newest live folder card, then the legacy graph
        walk.  A URI forces that exact card through the loader's
        Level-0 pin, regardless of versioning status: Fork / Continue
        restore it from the parent activity's ``dyn:usedJCBounds`` /
        ``dyn:usedZABounds`` link so a derived run replays its parent's
        corridor rather than silently upgrading to the newest card.
    dataset : CalibrationDataset or None
        Loaded by Page 2's data-loader worker.
    method_uri : str or None
        ``dyn:PINN`` or ``dyn:SimplifiedFit`` — selected on Page 3.
    model_family : str
        Constitutive-model family — ``"johnson_cook"`` (default) or
        ``"zerilli_armstrong"`` — selected on Page 3, orthogonal to
        ``method_uri``.  Threaded into ``loader.load(model=...)`` by Page 2's
        data-loader worker; the loader resolves the ZA FCC/BCC variant from
        the material's crystal structure and stores it on ``dataset.model``.
    ensemble_enabled : bool
        Page 3's Seed Campaign toggle (``dyn:hasEnsembleEnabled``).
        Under the pre-2026-08-10 semantics the same flag launched the
        inline ensemble runner; a loaded legacy ensemble still sets it.
    ensemble_size : int
        Campaign size when ``ensemble_enabled`` is True: the run count,
        with member seeds derived as seed, seed+1, ...
        (``config.sequential_seeds``).  For a loaded legacy inline
        ensemble: its member count.
    discard_failing_members : bool
        Page 3's "Discard Gate Failures" toggle
        (``dyn:hasDiscardFailingMembers``).  When True the campaign
        refuses to export a member whose Surface Physicality gate
        failed, rather than exporting it with the verdict on its card.
        Default False keeps every member's checkpoints, which is what
        makes a later threshold change re-evaluable against the
        failures.
    stop_at_phase1_swap : bool
        Page 3's "Stop at Phase-1 Swap" toggle
        (``dyn:hasStopAtPhase1Swap``).  When True a member whose
        temperature branch is above the Phase-1 limit stops at the end
        of Phase 1 and is never exported.  Separate from the discard so
        it is ticked only where the limit is confirmed (Al7075-T6).
    pinn_form_data : dict or None
        ``dyn:PINNHyperparameterConfig`` form body (33 keys + seed).
    simplified_form_data : dict or None
        ``dyn:SimplifiedFitHyperparameterConfig`` form body (5 keys).
    training_config : TrainingConfig or JCFitConfig or None
        The config dataclass actually used by the training run.
        Type depends on ``method_uri``.
    training_result : TrainingResult or EnsembleResult or FitResult or None
        Output of the run (single-seed vs ensemble vs simplified-fit
        differs).
    assessment : AssessmentResult or None
        ``ModelAssessor.assess()`` output (single-seed PINN).
    uncertainty : UncertaintyResult or None
        ``HessianUncertainty.compute()`` output (single-seed PINN).
    output_dir : Path or None
        Directory the trainer / runner wrote into; copied to the
        user-chosen destination on Export.
    forward_predictions : dict[int, Any] or None
        Per-rate forward-solver results cached by Page 10
        (:class:`ForwardPredictionsPage`).  Keyed by integer strain
        rate (/s) and consumed by the Export page when writing the
        MAT_224 tabulation CSVs.  ``None`` until Page 10's Compute
        button has been pressed.
    exported_file_path : Path or None
        Set by the export helper after a successful Save.
    session_trained : bool
        ``True`` once this wizard session's training worker has
        produced a result (set by
        :meth:`TrainingConfigPage._on_training_finished`).  Distinguishes
        a live run — whose artefacts sit in a ``tempfile.mkdtemp``
        directory reachable only through ``output_dir`` — from a run
        reconstructed by :meth:`from_run_folder`, which is already on
        disk under the calibration root.  Read with
        :meth:`has_unexported_run` to gate the wizard's exit paths.
    page_graphs : dict[str, Graph]
        Cumulative RDF graphs from each page's
        ``_build_graph_from_form_data`` call.  Merged at write time
        by the export-page SHACL gate.
    """

    material_uri: str | None = None
    material_name: str | None = None
    selected_method_uris: list[str] = field(default_factory=list)
    quality_measurement_criteria: dict[str, Any] | None = None
    batch_uris: list[str] | None = None
    excluded_test_uris: list[str] | None = None
    validation_test_uris: list[str] | None = None
    calibration_config_form_data: dict[str, Any] | None = None
    selected_bounds_uri: str | None = None

    dataset: "CalibrationDataset | None" = None
    input_check: "RunInputCheck | None" = None

    method_uri: str | None = None
    model_family: str = "johnson_cook"
    ensemble_enabled: bool = False
    ensemble_size: int = 5
    discard_failing_members: bool = False
    stop_at_phase1_swap: bool = False
    pinn_form_data: dict[str, Any] | None = None
    simplified_form_data: dict[str, Any] | None = None

    training_config: "TrainingConfig | JCFitConfig | None" = None
    training_result: "TrainingResult | EnsembleResult | FitResult | None" = None
    assessment: "AssessmentResult | None" = None
    uncertainty: "UncertaintyResult | None" = None
    output_dir: Path | None = None
    forward_predictions: dict[int, Any] | None = None

    exported_file_path: Path | None = None
    # One report row per campaign member (state.campaign.build_report_row
    # shape): seed, slot, status, surface-gate criteria.  Set by the
    # training page when a CampaignWorker finishes; rendered by the
    # Export page's Campaign Report tab.  None outside a campaign
    # session — the durable record is each member's card, not this.
    campaign_report: list[dict] | None = None

    # Set by the training page when a worker result lands; cleared by
    # ``reset_from_training``.  Never set by ``from_run_folder`` — a
    # loaded run is already on disk and has nothing to lose on exit.
    session_trained: bool = False

    page_graphs: dict[str, "Graph"] = field(default_factory=dict)

    # ── Model-browser selection state (ensemble runs only) ──
    #
    # ``selected_model_id`` carries the active model the wizard pages
    # render against.  For ensemble runs the model browser widget on
    # Pages 4/5/7/9/10/11 writes one of:
    #
    # - ``SELECTED_MODEL_ENSEMBLE`` (the string ``"ensemble"``) — the
    #   aggregate row, drives ensemble-style rendering (median + IQR
    #   band, mean traces, ensemble-assessor metrics, EnsemblePredictor
    #   forward solves).
    # - ``int`` — 0-based seed index into ``EnsembleResult.seed_results``,
    #   drives single-seed-style rendering using only that seed's data.
    #
    # ``None`` means no selection yet (initial state, single-seed run).
    # Single-seed runs leave this ``None`` and pages read from
    # ``training_result`` / ``assessment`` directly without a browser
    # widget.  Default for ensemble runs (set by the widget on populate)
    # is ``SELECTED_MODEL_ENSEMBLE``.
    selected_model_id: int | str | None = None

    # Lazily-computed cache of :class:`EnsembleAssessor` output —
    # populated on first read via :meth:`get_ensemble_assessment`.
    # Re-set to ``None`` on training reset so a re-trained run doesn't
    # serve stale metrics.  Shared across pages (4/5/6/9/10/11) so we
    # don't recompute the cross-seed aggregation per page visit.
    ensemble_assessment: "EnsembleAssessmentResult | None" = None

    #: Uncertainty ensemble of a SimplifiedFit run (bootstrap or
    #: multi-start), or ``None``.  NOT a PINN-style ensemble: the run
    #: stays single-seed on disk because a bootstrap replicate is a
    #: statistical draw, not a calibration anyone browses.  Consumed by
    #: the writer (published SEs + ``dyn:hasUncertaintySource``) and by
    #: the fit summary page (interval column).  Deliberately excluded
    #: from :meth:`is_ensemble`, which gates per-seed browsing and
    #: median-IQR rendering that have no meaning here.
    fit_ensemble: Any = None

    # ── Workflow mode (set by the launcher's action buttons) ──
    #
    # ``workflow_mode`` records which launcher action seeded the
    # current state, which the Export writer reads to decide whether
    # to emit ``prov:wasDerivedFrom`` (fork + continue) and
    # ``prov:wasInformedBy`` (continue only) on the new card / activity.
    # ``parent_card_uri`` and ``parent_activity_uri`` are the URIs of
    # the parent run's parameter card and calibration activity,
    # populated from the selected ``CalibrationRunSummary`` at
    # action-click time, and ``parent_card_digest`` the checksum of
    # that card's values as read then (``prov:qualifiedDerivation`` on
    # the new card).  All stay ``None`` for the ``"new"`` mode.
    #
    # Allowed ``workflow_mode`` values:
    # - ``"new"`` — fresh calibration (default, also the New action's
    #   target).  No prov triples emitted.
    # - ``"fork"`` — derived from an existing run via the Fork action.
    #   ``prov:wasDerivedFrom <parent_card_uri>`` on the new card.
    # - ``"continue"`` — warm-started continuation via the Continue
    #   Training action.  ``prov:wasDerivedFrom <parent_card_uri>`` on
    #   the new card AND ``prov:wasInformedBy <parent_activity_uri>``
    #   on the new activity.
    workflow_mode: str = "new"
    parent_card_uri: str | None = None
    parent_card_digest: str | None = None
    parent_activity_uri: str | None = None
    # Absolute path to the parent run's final checkpoint
    # (``checkpoint_final.pt``).  Populated by the Continue Training
    # action; consumed by :class:`TrainingWorker._run_continued` to
    # call :meth:`PINNTrainer.from_checkpoint`.  Stays ``None`` for
    # New and Fork modes.
    parent_checkpoint_path: Path | None = None

    def get_config_value(self, property_name: str) -> Any:
        """Read a value from the :class:`dyn:CalibrationConfig` form body.

        Parameters
        ----------
        property_name : str
            Local name without namespace, e.g. ``"hasStressDropFraction"``.

        Returns
        -------
        Any
            The value or ``None`` if the form hasn't been filled or
            the property is absent.
        """
        if not self.calibration_config_form_data:
            return None
        return self.calibration_config_form_data.get(f"{DYN_NS}{property_name}")

    def get_active_form_data(self) -> dict[str, Any] | None:
        """Return the form body for the currently-selected method.

        Returns
        -------
        dict or None
            ``pinn_form_data`` when ``method_uri`` is ``dyn:PINN``,
            ``simplified_form_data`` otherwise.  ``None`` if the
            relevant form hasn't been filled yet.
        """
        from ..constants import METHOD_PINN
        if self.method_uri == METHOD_PINN:
            return self.pinn_form_data
        return self.simplified_form_data

    def has_dataset(self) -> bool:
        """Whether Page 2's data-loader has produced a dataset."""
        return self.dataset is not None

    def dataset_request(self) -> dict[str, Any]:
        """What Page 1 asks the loader for: material, filters and data window.

        Returns
        -------
        dict
            Keyword arguments of
            :meth:`CalibrationExperimentLoader.resolve_settings`; ``None``
            where Page 1 sets nothing.
        """
        return {
            "material_uri": self.material_uri,
            "batch_uris": self.batch_uris,
            "quality_measurement_criteria": self.quality_measurement_criteria,
            "stress_drop_fraction": self.get_config_value("hasStressDropFraction"),
            "min_stress_threshold": self.get_config_value("hasMinStressThreshold"),
            "min_strain_threshold": self.get_config_value("hasMinStrainThreshold"),
            "equilibrium_gated_start": self.get_config_value("hasEquilibriumGatedStart"),
        }

    def settings_changed_since_load(self) -> dict[str, tuple[Any, Any]]:
        """Page 1 settings the loaded dataset was not built with.

        The dataset keeps the window and filters of its own load, so a
        setting edited afterwards reaches nothing downstream until the
        data is loaded again, while the export would record it.

        Returns
        -------
        dict
            ``{setting: (loaded, now)}``, keyed as :meth:`dataset_request`.
            Empty when the dataset is current, when none is loaded, and
            when it does not say how it was loaded.
        """
        loaded = self.dataset.load_settings if self.dataset is not None else None
        if loaded is None:
            return {}
        from dynamat.ontology.query import CalibrationExperimentLoader
        now = CalibrationExperimentLoader.resolve_settings(**self.dataset_request())
        return {key: (loaded[key], now[key]) for key in now if loaded[key] != now[key]}

    def has_training_result(self) -> bool:
        """Whether Page 3's training worker has produced a result."""
        return self.training_result is not None

    def get_params(self) -> dict[str, float] | None:
        """Fitted JC parameter dict, regardless of single-seed vs ensemble.

        Returns
        -------
        dict[str, float] or None
            Single-seed: ``TrainingResult.jc_params`` /
            ``FitResult.params``.
            Ensemble: ``EnsembleResult.consensus_params``.
            ``None`` when no training has run yet.
        """
        if self.training_result is None:
            return None
        # Single seed: TrainingResult.jc_params or FitResult.params
        if hasattr(self.training_result, "jc_params"):
            return self.training_result.jc_params
        if hasattr(self.training_result, "params"):
            return self.training_result.params
        # Ensemble: EnsembleResult.consensus_params
        if hasattr(self.training_result, "consensus_params"):
            return self.training_result.consensus_params
        return None

    @property
    def model(self) -> "ConstitutiveModel":
        """Resolved constitutive model for the activity (Johnson-Cook default).

        Prefers ``dataset.model`` (the crystal-structure-resolved variant set
        by the loader); falls back to Johnson-Cook so the evaluation pages
        render with the 5-parameter set when no dataset is attached yet.
        Single source for the GUI's param-name / count / unit rendering.
        """
        if self.dataset is not None:
            resolved = getattr(self.dataset, "model", None)
            if resolved is not None:
                return resolved
        from dynamat.models.constitutive import JOHNSON_COOK
        return JOHNSON_COOK

    def param_names(self) -> tuple[str, ...]:
        """Calibration-parameter names for the active model (the GUI's ``p``)."""
        return tuple(self.model.param_names)

    def model_context(self) -> "ModelContext":
        """Scalar :class:`ModelContext` for the active model's stress backends.

        ``edot_ref`` for every model; Zerilli-Armstrong additionally needs
        ``T_room`` / ``T_melt`` to reconstruct absolute temperature (its
        ``mu_coeffs`` stays the T-independent default).  Built from the
        attached dataset through the shared
        :func:`~dynamat.models.constitutive.context_from_dataset`, which
        also handles ``dataset is None`` and absent fields.
        """
        from dynamat.models.constitutive import context_from_dataset
        return context_from_dataset(self.dataset)

    def param_units(self) -> tuple[str, ...]:
        """Short display unit per parameter, derived from the model's param_map.

        Parallel to :meth:`param_names`.  Maps the writer-side unit token
        (``unit:MegaPA`` / ``unit:UNITLESS`` / ``unit:PER-K``) to a compact
        label (``MPa`` / ``—`` / ``1/K``); unknown tokens fall back to their
        local name.
        """
        param_map = self.model.param_map
        labels: list[str] = []
        for name in self.model.param_names:
            entry = param_map.get(name)
            token = entry[2] if entry else "unit:UNITLESS"
            labels.append(
                _UNIT_DISPLAY_LABELS.get(token, token.split(":", 1)[-1])
            )
        return tuple(labels)

    def get_standard_errors(self) -> dict[str, float] | None:
        """Parameter SEs from the uncertainty result, or ``None`` if absent."""
        if self.uncertainty is None:
            return None
        if isinstance(self.uncertainty, dict):
            return self.uncertainty.get("standard_errors")
        return getattr(self.uncertainty, "standard_errors", None)

    def build_calibration_config_dict(self) -> dict[str, Any]:
        """Assemble the writer's ``config`` dict from state.

        The TTL writers (single-seed + ensemble) consume one
        ``config`` dict that mixes three different sources:

        - URI-keyed entries (full ``dyn:`` URIs) — the auto-built
          :class:`dyn:CalibrationConfig` form on the DQV Setup page
          captures these into :attr:`calibration_config_form_data`
          (data-window thresholds + ``hasForwardEvalPoints``).
        - ``"quality_measurement_criteria"`` (``{metric_uri: (op,
          threshold)}``) — DQV metric gates set by the MetricGate
          widget; captured into
          :attr:`quality_measurement_criteria`.
        - ``"batch_uris"`` (``[batch_uri, …]``) — the specimen-batch
          filter the DQV Setup page resolved from the manufacturing-method
          and batch checklists; captured into :attr:`batch_uris`.  Omitted
          when empty, which the writer and the loader both read as "every
          batch for this material".
        - ``"excluded_test_uris"`` (``[test_uri, …]``) — gate-passing
          tests the operator unchecked on the Dataset Exploration page;
          captured into :attr:`excluded_test_uris`.  Omitted when empty,
          read as "no test was manually dropped".
        - ``"validation_test_uris"`` (``[test_uri, …]``) — gate-passing
          tests held out of training as the validation set; captured into
          :attr:`validation_test_uris`.  Omitted when empty, read as "no
          validation set".

        Earlier code passed only ``calibration_config_form_data`` to
        the writer, which silently dropped the criteria dict —
        user-visible effect: gates configured in the DQV Setup page
        never appeared on the ``dyn:hasCalibrationConfig`` BNode.
        This method merges all three sources into one dict so the
        writer's
        :meth:`CalibrationTTLWriter._write_calibration_config` finds
        every key it expects under one shape.

        Returns
        -------
        dict[str, Any]
            Fresh dict each call — safe to mutate.  Empty when no
            field has been populated (e.g. fresh wizard before
            Page 1).
        """
        cfg: dict[str, Any] = dict(self.calibration_config_form_data or {})
        if self.quality_measurement_criteria:
            cfg["quality_measurement_criteria"] = dict(self.quality_measurement_criteria)
        if self.batch_uris:
            cfg["batch_uris"] = list(self.batch_uris)
        if self.excluded_test_uris:
            cfg["excluded_test_uris"] = list(self.excluded_test_uris)
        if self.validation_test_uris:
            cfg["validation_test_uris"] = list(self.validation_test_uris)
        return cfg

    def is_ensemble(self) -> bool:
        """Whether the training result was produced by the ensemble runner."""
        return (
            self.training_result is not None
            and hasattr(self.training_result, "consensus_params")
        )

    def reset_from_training(self) -> None:
        """Clear training results + downstream state so the user can re-train."""
        self.training_config = None
        self.training_result = None
        self.assessment = None
        self.uncertainty = None
        self.output_dir = None
        self.forward_predictions = None
        self.exported_file_path = None
        self.selected_model_id = None
        self.ensemble_assessment = None
        self.fit_ensemble = None
        self.session_trained = False
        self.campaign_report = None
        self.page_graphs.pop("results", None)

    def has_unexported_run(self) -> bool:
        """Whether exiting now would strand a run trained this session.

        ``True`` when the training worker produced a result during this
        wizard session (``session_trained``) and the Export page has not
        yet written it (``exported_file_path`` still ``None``).  The
        trainer writes into a ``tempfile.mkdtemp`` directory whose only
        handle is ``output_dir``, so discarding the state loses the
        pointer to every checkpoint, log, and surface CSV the run
        produced.

        Loaded runs (:meth:`from_run_folder`) leave ``session_trained``
        at ``False`` and therefore never gate an exit — their artefacts
        already live under the calibration root.

        Returns
        -------
        bool
            ``True`` when the wizard's exit paths should confirm first.
        """
        return self.session_trained and self.exported_file_path is None

    def is_ensemble_row_selected(self) -> bool:
        """``True`` when the model browser's ensemble-aggregate row is active.

        Single-seed runs always return ``False``.  Ensemble runs return
        ``True`` when ``selected_model_id`` is the sentinel
        :data:`SELECTED_MODEL_ENSEMBLE` or ``None`` (initial, default-
        to-aggregate semantics).  Per-seed integer selections return
        ``False``.

        The single source of truth for "is the aggregate row active?".
        Every selection-aware page routes through it — Pages 4 / 5 /
        6 / 11 to switch between median±IQR and bare-value cell
        rendering, Pages 7 / 9 to pick the artefact source.  Hoisted
        onto state because it was previously inlined several
        different ways with subtle semantic drift; the last inline
        ``sel == SELECTED_MODEL_ENSEMBLE or sel is None`` copies on
        Pages 7 / 9 / 11 were converged here in the same pass that
        fixed the Page 6 row-selection bug.

        Note the asymmetry with the ``model_selected`` signal:
        handlers that inspect the *emitted payload* before state is
        read (e.g. :meth:`ModelBrowserPage._on_model_selected`)
        legitimately compare :data:`SELECTED_MODEL_ENSEMBLE`
        directly — that is the widget's vocabulary, not this
        predicate.
        """
        if not self.is_ensemble():
            return False
        sel = self.selected_model_id
        return sel is None or sel == SELECTED_MODEL_ENSEMBLE

    def active_seed_index(self) -> int | None:
        """Translate ``selected_model_id`` to a concrete seed index.

        Returns
        -------
        int or None
            - ``None`` for single-seed runs (no seed concept).
            - The integer ``selected_model_id`` when it's a valid
              per-seed selection (0-based, in range).
            - The median seed index for ensemble + Ensemble-row
              selection (the canonical representative — pages that
              can't render an aggregate view fall back here).

        Used by every page (4 / 9 / 10 / 11) that needs a concrete
        per-seed pick for views that don't aggregate across seeds
        (single-network forward solves, Hessian uncertainty bars,
        per-seed surfaces CSV reads).
        """
        if not self.is_ensemble():
            return None
        sel = self.selected_model_id
        if isinstance(sel, int):
            seed_results = getattr(self.training_result, "seed_results", []) or []
            if 0 <= sel < len(seed_results):
                return sel
        return getattr(self.training_result, "median_seed_index", 0)

    def get_ensemble_assessment(self) -> "EnsembleAssessmentResult | None":
        """Lazily compute (and cache) the cross-seed assessment aggregation.

        Returns ``None`` for non-ensemble runs (or before training
        completes).  Calls
        :meth:`dynamat.models.calibration.pinn.assessment.EnsembleAssessor.assess`
        on first read, stores the result on
        :attr:`ensemble_assessment`, and returns the cached value on
        subsequent reads.  :meth:`reset_from_training` clears the cache
        so a re-trained run doesn't serve stale metrics.

        The cache is shared across every wizard page that needs it —
        Pages 4 / 5 / 6 / 9 / 10 / 11 — so the cross-seed median + IQR
        computation runs at most once per training session.
        """
        if not self.is_ensemble():
            return None
        if self.ensemble_assessment is not None:
            return self.ensemble_assessment
        seed_results = getattr(self.training_result, "seed_results", None) or []
        per_seed_assessments = [
            getattr(sr, "assessment", None) for sr in seed_results
            if getattr(sr, "assessment", None) is not None
        ]
        if not per_seed_assessments:
            return None
        from dynamat.models.calibration.pinn.assessment import EnsembleAssessor
        self.ensemble_assessment = EnsembleAssessor(per_seed_assessments).assess()
        return self.ensemble_assessment

    # ------------------------------------------------------------------
    # Reconstruction from on-disk run folder
    # ------------------------------------------------------------------

    @classmethod
    def from_run_folder(
        cls,
        run_dir: "Path | str",
        ontology_manager: Any,
    ) -> "CalibrationState":
        """Reconstruct a populated state from an on-disk calibration run folder.

        The Model Browser Load action consumes this factory: pick a
        previous run folder on disk, and the wizard's Pages 4-11
        render against the past run.  Single-seed and ensemble runs
        are both supported — both kinds land their activity TTL as
        ``*_calibration_activity.ttl``; ensemble shape is detected by
        parsing the graph and probing for an
        :class:`dyn:EnsembleCalibrationActivity` subject.

        Reconstructed fields:

        - ``material_uri`` / ``material_name`` — from the parameter
          card's ``dyn:forMaterial`` URI + the material's ``rdfs:label``
          via :class:`OntologyManager`.
        - ``method_uri`` — from the activity's ``dyn:hasMethod`` URI.
        - ``calibration_config_form_data`` — parsed from the activity
          TTL's ``dyn:hasCalibrationConfig`` BNode (currently only
          ``dyn:hasForwardEvalPoints`` round-trips through this dict;
          when the BNode is missing or carries no typed literals this
          stays at its dataclass default of ``None``).
        - ``pinn_form_data`` / ``simplified_form_data`` — parsed from
          the activity TTL's ``dyn:hasHyperparameterConfig`` BNode.
          The form-data key shape mirrors what the wizard's Page 3
          form builder produces: full ``dyn:`` URIs mapped to the
          property's typed value (literals decoded by ``rdfs:range``;
          enumerated-choice individuals decoded back to their
          ``dyn:hasTorchName`` string).
        - ``ensemble_enabled`` / ``ensemble_size`` — set when the
          run folder is the ensemble shape.  ``ensemble_size`` is
          read from ``dyn:hasEnsembleSize`` on the ensemble activity.
        - ``dataset`` — loaded via
          :class:`CalibrationExperimentLoader` using the parsed
          material URI + the (re-decoded) calibration config form
          data.  Re-loading is the simplest way to populate every
          field downstream pages read (``tests``, ``jc_bounds``,
          ``strain_range``, etc.).
        - ``training_config`` — reconstructed
          :class:`TrainingConfig` (PINN) or :class:`JCFitConfig`
          (SimplifiedFit) populated from the parsed hyperparameter
          form data.
        - ``training_result`` —
          - **Single-seed**: a :class:`TrainingResult` whose network,
            JC layer, ``jc_params`` and ``sigmoid_values`` come from the
            checkpoint the card was exported from (the training card's
            ``export_snapshot``) and whose epoch counters come from
            ``checkpoint_final.pt``.
          - **Ensemble**: an :class:`EnsembleResult` rebuilt from
            the per-seed run folders (each reconstructed recursively
            as a single-seed result + assessment + uncertainty) plus
            the ensemble card's consensus parameters + IQR + DQV
            metrics.
        - ``assessment`` — loaded from ``assessment/per_test_metrics.csv``
          + ``assessment/material_summary.csv`` into the
          :class:`AssessmentResult` dict shape, with the quality values
          and surface profile the parameter card states put over the
          summary's (a re-save writes back what the card says).  Empty
          ``per_test_arrays`` (Page 6 falls back to disk-side residual
          CSVs if needed; the in-memory array cache only persists
          across a live wizard session).
        - ``uncertainty`` — read from the JSON training card's
          uncertainty fields (``covariance_matrix`` / ``correlation_matrix``
          / ``standard_errors`` / ``residual_variance`` /
          ``identifiability_flag_m``) into the
          :class:`UncertaintyResult` dict shape.
        - ``output_dir`` — set to ``run_dir`` itself so downstream
          pages reading ``state.output_dir / logs / epoch_metrics.csv``
          (Page 4 plots) and similar paths resolve correctly.
        - ``page_graphs`` — left empty.  These are accumulators set
          by each page's Save action during a live session; they
          don't need to be reconstructed for a re-render.

        Fields intentionally left at dataclass defaults (because the
        on-disk artefacts do not capture them; they're session-time
        GUI state):

        - ``selected_method_uris`` — manufacturing-method filter on
          Page 1.  The methods themselves are not recorded: they are a
          means of picking batches, and it is the resolved
          ``batch_uris`` that feed the loader, so that is what the
          activity TTL pins.  Page 1 re-checks the methods implied by
          the restored batches on re-entry.

        Fields restored from the activity TTL alongside the rest:

        - ``batch_uris`` — parsed from ``dyn:hasSpecimenBatchFilter`` on
          the ``dyn:hasCalibrationConfig`` BNode and re-applied when the
          dataset is reloaded, so a loaded run rediscovers the same test
          set.  ``None`` for runs written before the predicate existed,
          which reads as "every batch".
        - ``excluded_test_uris`` — parsed from ``dyn:hasExcludedTest`` on
          the same BNode and re-applied through
          :meth:`CalibrationDataset.with_exclusions` after the reload, so
          a loaded run trains on the same tests rather than the gate-only
          superset.  It also names every other test that passes the gates
          today but is not on the run's own list (``prov:wasInformedBy``).
          ``None`` when there is none of either.  Fork and Continue inherit
          it with the rest of the restored state.
        - ``validation_test_uris`` — the members of the run's
          ``dyn:hasValidationSet``, held out again through
          :meth:`CalibrationDataset.with_validation_set` after the
          exclusions, so a loaded run neither trains on them nor counts
          them as excluded.  ``None`` when the run held none out.
        - An ensemble merged before 2026-12-19 recorded neither gates,
          batches nor exclusions: they are read from its first member.
        - ``quality_measurement_criteria`` — re-extracted from the
          activity TTL's ``dyn:hasCalibrationConfig`` BNode (one of
          the few fields the writer round-trips today).
        - ``forward_predictions`` — Page 10's cached predictions
          (the MAT_224 CSVs on disk hold the same data but the
          dict-shape contract is owned by Page 10's worker, not
          this factory).
        - ``exported_file_path`` — re-export from a loaded run
          allocates a fresh destination via the writer's resolver.

        Parameters
        ----------
        run_dir : pathlib.Path or str
            Calibration run folder.  Must contain a
            ``*_calibration_activity.ttl`` (the suffix the writer uses
            for both single-seed and ensemble shapes).  Ensemble shape
            is detected by parsing the graph and probing for an
            :class:`dyn:EnsembleCalibrationActivity` subject.
        ontology_manager : OntologyManager
            Used to resolve URIs, read material labels, and feed
            :class:`CalibrationExperimentLoader`.

        Returns
        -------
        CalibrationState
            Populated state with every field listed above set.
            Pages 4-11 can render against this state without
            further mutation.

        Raises
        ------
        FileNotFoundError
            If ``run_dir`` doesn't exist or carries neither a
            calibration activity nor an ensemble activity TTL.
        ValueError
            If a required field is missing from the activity or
            parameter card TTL — the BNode + field name appear in
            the message so the on-disk artefact can be repaired.
        """
        run_dir = Path(run_dir)
        if not run_dir.exists():
            raise FileNotFoundError(
                f"Calibration run folder not found: {run_dir}"
            )
        from ._run_folder_loader import load_run_folder
        return load_run_folder(cls, run_dir, ontology_manager)
