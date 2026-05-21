"""Shared state for the JC-PINN Calibration Wizard.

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
  carries either ``dyn:JCPINN`` or ``dyn:SimplifiedFit``.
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
- :mod:`dynamat.models.JC_PINN` — ``training_result`` is a
  ``TrainingResult`` (single-seed) or ``EnsembleResult`` (ensemble).
- :mod:`dynamat.models.JC_fit` — ``training_config`` may be a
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

    from dynamat.models.JC_fit.core.fit import FitResult, JCFitConfig
    from dynamat.models.JC_PINN.assessment.ensemble_assessor import (
        EnsembleAssessmentResult,
    )
    from dynamat.models.JC_PINN.assessment.model_assessor import AssessmentResult
    from dynamat.models.JC_PINN.assessment.uncertainty import UncertaintyResult
    from dynamat.models.JC_PINN.core.config import TrainingConfig
    from dynamat.models.JC_PINN.core.training import TrainingResult
    from dynamat.models.JC_PINN.ensemble.runner import EnsembleResult
    from dynamat.ontology.query.calibration_experiment_loader import CalibrationDataset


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
    quality_assessment_criteria : dict or None
        ``{annotation_uri: True|False}`` from the assessment-label
        gate widget.  ``None`` means no annotation gates.
    batch_uris : list[str] or None
        Resolved batch URIs from ``selected_method_uris``.  ``None``
        means "all batches for this material".
    calibration_config_form_data : dict or None
        ``dyn:CalibrationConfig`` form body keyed by property URI.
        Populated by the auto-built form on Page 1; consumed by the
        writer's ``_write_calibration_config`` at export.
    dataset : CalibrationDataset or None
        Loaded by Page 2's data-loader worker.
    method_uri : str or None
        ``dyn:JCPINN`` or ``dyn:SimplifiedFit`` — selected on Page 3.
    ensemble_enabled : bool
        Page 3's ensemble toggle state.
    ensemble_size : int
        Page 3's seed count when ``ensemble_enabled`` is True.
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
    page_graphs : dict[str, Graph]
        Cumulative RDF graphs from each page's
        ``_build_graph_from_form_data`` call.  Merged at write time
        by the export-page SHACL gate.
    """

    material_uri: str | None = None
    material_name: str | None = None
    selected_method_uris: list[str] = field(default_factory=list)
    quality_measurement_criteria: dict[str, Any] | None = None
    quality_assessment_criteria: dict[str, Any] | None = None
    batch_uris: list[str] | None = None
    calibration_config_form_data: dict[str, Any] | None = None

    dataset: "CalibrationDataset | None" = None

    method_uri: str | None = None
    ensemble_enabled: bool = False
    ensemble_size: int = 5
    pinn_form_data: dict[str, Any] | None = None
    simplified_form_data: dict[str, Any] | None = None

    training_config: "TrainingConfig | JCFitConfig | None" = None
    training_result: "TrainingResult | EnsembleResult | FitResult | None" = None
    assessment: "AssessmentResult | None" = None
    uncertainty: "UncertaintyResult | None" = None
    output_dir: Path | None = None
    forward_predictions: dict[int, Any] | None = None

    exported_file_path: Path | None = None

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
            ``pinn_form_data`` when ``method_uri`` is ``dyn:JCPINN``,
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

    def has_training_result(self) -> bool:
        """Whether Page 3's training worker has produced a result."""
        return self.training_result is not None

    def get_jc_params(self) -> dict[str, float] | None:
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

    def get_standard_errors(self) -> dict[str, float] | None:
        """Parameter SEs from the uncertainty result, or ``None`` if absent."""
        if self.uncertainty is None:
            return None
        if isinstance(self.uncertainty, dict):
            return self.uncertainty.get("standard_errors")
        return getattr(self.uncertainty, "standard_errors", None)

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
        self.page_graphs.pop("results", None)

    def is_ensemble_row_selected(self) -> bool:
        """``True`` when the model browser's ensemble-aggregate row is active.

        Single-seed runs always return ``False``.  Ensemble runs return
        ``True`` when ``selected_model_id`` is the sentinel
        :data:`SELECTED_MODEL_ENSEMBLE` or ``None`` (initial, default-
        to-aggregate semantics).  Per-seed integer selections return
        ``False``.

        Used by Pages 4 / 5 / 6 / 11 to switch between median±IQR cell
        rendering (ensemble row) and bare-value cell rendering
        (per-seed / single-seed).  Hoisted onto state so the rule
        stays consistent across pages — previously inlined three
        different ways with subtle semantic drift on Page 6.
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
        :meth:`dynamat.models.JC_PINN.assessment.EnsembleAssessor.assess`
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
        from dynamat.models.JC_PINN.assessment import EnsembleAssessor
        self.ensemble_assessment = EnsembleAssessor(per_seed_assessments).assess()
        return self.ensemble_assessment
