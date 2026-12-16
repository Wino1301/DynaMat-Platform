"""Unit tests for dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_state.

``CalibrationState`` is the wizard-wide dataclass shared across the
12 pages of the Strength-Model Calibration Wizard. The accessors are the
contract worth pinning — the dataclass itself is form-data-flat
by design, so adding a property to the ontology extends the form
without touching this class.

Validates that:
- Construction defaults: every URI / dataset / result field starts
  ``None`` or empty container; ``ensemble_enabled=False``,
  ``ensemble_size=5``, ``page_graphs`` empty dict.
- ``get_config_value`` reads from
  :attr:`calibration_config_form_data` with the ``DYN_NS`` prefix
  concat applied internally; returns ``None`` when the form is
  unset or the property is absent.
- ``get_active_form_data`` returns ``pinn_form_data`` when
  ``method_uri == METHOD_PINN``, ``simplified_form_data``
  otherwise.
- ``has_dataset`` / ``has_training_result`` track the underlying
  field being non-None.
- ``get_params`` resolves three documented result shapes:
  - single-seed ``TrainingResult.jc_params`` (PINN)
  - single-seed ``FitResult.params`` (SimplifiedFit)
  - ensemble ``EnsembleResult.consensus_params``
  Returns ``None`` when no training has run.
- ``get_standard_errors`` reads either a dict
  (``{'standard_errors': ...}``) or an attribute
  (``.standard_errors``) off the uncertainty object.
- ``is_ensemble`` returns ``True`` only when the training result
  carries a ``consensus_params`` attribute.
- ``reset_from_training`` clears every result + downstream field
  (including ``session_trained``) and pops the ``"results"`` key
  from ``page_graphs``, leaving earlier-stage state untouched.
- ``has_unexported_run`` is ``True`` only for a run trained this
  session that has not been exported — the condition the wizard's
  exit guard fires on.
- ``settings_changed_since_load`` names the Page 1 settings the loaded
  dataset was not built with, and nothing when they agree, when no
  dataset is loaded or when the dataset does not say.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (
    DYN_NS,
    METHOD_PINN,
    METHOD_SIMPLIFIED_FIT,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_state import (
    CalibrationState,
)


# ============================================================================
# settings_changed_since_load
# ============================================================================

class TestSettingsChangedSinceLoad:

    @staticmethod
    def _loaded_state(**config):
        from dynamat.ontology.query import CalibrationExperimentLoader

        s = CalibrationState()
        s.material_uri = f"{DYN_NS}Ti6Al4V_G5"
        s.calibration_config_form_data = {f"{DYN_NS}{k}": v for k, v in config.items()}
        s.dataset = SimpleNamespace(
            load_settings=CalibrationExperimentLoader.resolve_settings(**s.dataset_request()))
        return s

    def test_current_after_a_load(self):
        assert self._loaded_state(hasStressDropFraction=0.9).settings_changed_since_load() == {}

    def test_window_edit_is_named_with_both_values(self):
        s = self._loaded_state()
        s.calibration_config_form_data = {
            f"{DYN_NS}hasStressDropFraction": 0.9, f"{DYN_NS}hasMinStrainThreshold": 0.03}
        assert s.settings_changed_since_load() == {
            "stress_drop_fraction": (0.8, 0.9), "min_strain_threshold": (0.0, 0.03)}

    def test_changed_back_is_current(self):
        s = self._loaded_state(hasStressDropFraction=0.9)
        s.calibration_config_form_data = {f"{DYN_NS}hasStressDropFraction": 0.95}
        assert s.settings_changed_since_load()
        s.calibration_config_form_data = {f"{DYN_NS}hasStressDropFraction": 0.9}
        assert s.settings_changed_since_load() == {}

    def test_material_and_filters_count(self):
        s = self._loaded_state()
        s.material_uri = f"{DYN_NS}SS316"
        s.batch_uris = [f"{DYN_NS}Batch_1"]
        assert set(s.settings_changed_since_load()) == {"material_uri", "batch_uris"}

    def test_nothing_to_compare(self):
        s = CalibrationState()
        assert s.settings_changed_since_load() == {}
        s.dataset = SimpleNamespace(load_settings=None)
        assert s.settings_changed_since_load() == {}


# ============================================================================
# Construction defaults
# ============================================================================

class TestConstructionDefaults:

    def test_uri_fields_none(self):
        s = CalibrationState()
        assert s.material_uri is None
        assert s.material_name is None
        assert s.method_uri is None

    def test_list_fields_default_empty(self):
        s = CalibrationState()
        assert s.selected_method_uris == []

    def test_dict_fields_default_none_or_empty(self):
        s = CalibrationState()
        assert s.quality_measurement_criteria is None
        assert s.quality_assessment_criteria is None
        assert s.batch_uris is None
        assert s.excluded_test_uris is None
        assert s.calibration_config_form_data is None
        assert s.pinn_form_data is None
        assert s.simplified_form_data is None
        assert s.page_graphs == {}

    def test_ensemble_defaults(self):
        s = CalibrationState()
        assert s.ensemble_enabled is False
        assert s.ensemble_size == 5

    def test_result_fields_none(self):
        s = CalibrationState()
        assert s.dataset is None
        assert s.training_config is None
        assert s.training_result is None
        assert s.assessment is None
        assert s.uncertainty is None
        assert s.output_dir is None
        assert s.forward_predictions is None
        assert s.exported_file_path is None

    def test_workflow_mode_defaults_to_new(self):
        s = CalibrationState()
        assert s.workflow_mode == "new"
        assert s.parent_card_uri is None
        assert s.parent_activity_uri is None


# ============================================================================
# build_calibration_config_dict
# ============================================================================

class TestBuildCalibrationConfigDict:
    """The one dict the TTL writers consume for the CalibrationConfig BNode.

    The two dataset-selection filters are omitted when empty rather than
    written as empty lists: the writer and the loader both read absence
    as "unrestricted", and an empty list would round-trip as a filter
    that selects nothing.
    """

    def test_empty_state_yields_empty_dict(self):
        assert CalibrationState().build_calibration_config_dict() == {}

    def test_excluded_test_uris_are_carried(self):
        s = CalibrationState(excluded_test_uris=[f"{DYN_NS}Test_X"])
        cfg = s.build_calibration_config_dict()
        assert cfg["excluded_test_uris"] == [f"{DYN_NS}Test_X"]

    def test_empty_exclusion_list_is_omitted(self):
        s = CalibrationState(excluded_test_uris=[])
        assert "excluded_test_uris" not in s.build_calibration_config_dict()

    def test_exclusion_list_is_copied_not_aliased(self):
        """The writer may mutate its dict; state must not follow."""
        uris = [f"{DYN_NS}Test_X"]
        cfg = CalibrationState(excluded_test_uris=uris).build_calibration_config_dict()
        cfg["excluded_test_uris"].append("dyn:Other")
        assert uris == [f"{DYN_NS}Test_X"]

    def test_both_filters_coexist(self):
        s = CalibrationState(
            batch_uris=[f"{DYN_NS}BatchA"],
            excluded_test_uris=[f"{DYN_NS}Test_X"],
        )
        cfg = s.build_calibration_config_dict()
        assert cfg["batch_uris"] == [f"{DYN_NS}BatchA"]
        assert cfg["excluded_test_uris"] == [f"{DYN_NS}Test_X"]


# ============================================================================
# get_config_value
# ============================================================================

class TestGetConfigValue:

    def test_none_when_form_unset(self):
        assert CalibrationState().get_config_value("hasStressDropFraction") is None

    def test_reads_with_dyn_prefix(self):
        s = CalibrationState(
            calibration_config_form_data={f"{DYN_NS}hasStressDropFraction": 0.05},
        )
        assert s.get_config_value("hasStressDropFraction") == pytest.approx(0.05)

    def test_unknown_property_returns_none(self):
        s = CalibrationState(
            calibration_config_form_data={f"{DYN_NS}hasStressDropFraction": 0.05},
        )
        assert s.get_config_value("hasNotARealProp") is None


# ============================================================================
# get_active_form_data
# ============================================================================

class TestGetActiveFormData:

    def test_pinn_method_returns_pinn_form_data(self):
        pinn = {f"{DYN_NS}hasLearningRate": 0.001}
        s = CalibrationState(
            method_uri=METHOD_PINN,
            pinn_form_data=pinn,
            simplified_form_data={"other": 1},
        )
        assert s.get_active_form_data() is pinn

    def test_simplified_method_returns_simplified_form_data(self):
        simplified = {f"{DYN_NS}hasMaxIterations": 1000}
        s = CalibrationState(
            method_uri=METHOD_SIMPLIFIED_FIT,
            simplified_form_data=simplified,
            pinn_form_data={"other": 1},
        )
        assert s.get_active_form_data() is simplified

    def test_no_method_falls_back_to_simplified(self):
        # method_uri unset → not PINN → returns simplified_form_data (None)
        s = CalibrationState()
        assert s.get_active_form_data() is None


# ============================================================================
# has_* check methods
# ============================================================================

class TestHasChecks:

    def test_has_dataset_false_by_default(self):
        assert CalibrationState().has_dataset() is False

    def test_has_dataset_true_when_populated(self):
        s = CalibrationState(dataset=object())
        assert s.has_dataset() is True

    def test_has_training_result_false_by_default(self):
        assert CalibrationState().has_training_result() is False

    def test_has_training_result_true_when_populated(self):
        s = CalibrationState(training_result=object())
        assert s.has_training_result() is True


# ============================================================================
# get_params — three result-shape branches
# ============================================================================

class TestGetJcParams:

    def test_none_when_no_training_result(self):
        assert CalibrationState().get_params() is None

    def test_pinn_training_result_jc_params(self):
        # TrainingResult.jc_params shape
        params = {"A": 350.0, "B": 275.0, "C": 0.022, "n": 0.36, "m": 1.0}
        s = CalibrationState(
            training_result=SimpleNamespace(jc_params=params),
        )
        assert s.get_params() == params

    def test_fit_result_params(self):
        # FitResult.params shape (SimplifiedFit)
        params = {"A": 350.0, "B": 275.0}
        s = CalibrationState(
            training_result=SimpleNamespace(params=params),
        )
        assert s.get_params() == params

    def test_ensemble_consensus_params(self):
        params = {"A": 350.0, "B": 275.0, "C": 0.022}
        s = CalibrationState(
            training_result=SimpleNamespace(consensus_params=params),
        )
        assert s.get_params() == params

    def test_attribute_lookup_priority(self):
        # jc_params wins over params when both are present
        s = CalibrationState(
            training_result=SimpleNamespace(
                jc_params={"primary": 1.0},
                params={"secondary": 2.0},
            ),
        )
        assert s.get_params() == {"primary": 1.0}

    def test_unknown_shape_returns_none(self):
        # Object without any of the three documented attributes
        s = CalibrationState(training_result=SimpleNamespace(other="x"))
        assert s.get_params() is None


# ============================================================================
# get_standard_errors
# ============================================================================

class TestGetStandardErrors:

    def test_none_when_no_uncertainty(self):
        assert CalibrationState().get_standard_errors() is None

    def test_dict_uncertainty(self):
        s = CalibrationState(uncertainty={"standard_errors": {"A": 5.0}})
        assert s.get_standard_errors() == {"A": 5.0}

    def test_object_uncertainty_via_getattr(self):
        s = CalibrationState(
            uncertainty=SimpleNamespace(standard_errors={"A": 5.0}),
        )
        assert s.get_standard_errors() == {"A": 5.0}

    def test_dict_without_standard_errors_key(self):
        s = CalibrationState(uncertainty={"other_key": "x"})
        assert s.get_standard_errors() is None

    def test_object_without_attribute(self):
        s = CalibrationState(uncertainty=SimpleNamespace(other_attr="x"))
        assert s.get_standard_errors() is None


# ============================================================================
# is_ensemble
# ============================================================================

class TestIsEnsemble:

    def test_false_when_no_training_result(self):
        assert CalibrationState().is_ensemble() is False

    def test_true_when_consensus_params_attribute(self):
        s = CalibrationState(
            training_result=SimpleNamespace(consensus_params={"A": 350.0}),
        )
        assert s.is_ensemble() is True

    def test_false_for_single_seed_jc_params(self):
        s = CalibrationState(
            training_result=SimpleNamespace(jc_params={"A": 350.0}),
        )
        assert s.is_ensemble() is False


# ============================================================================
# reset_from_training
# ============================================================================

class TestResetFromTraining:

    def _populated_state(self) -> CalibrationState:
        return CalibrationState(
            material_uri=DYN_NS + "SS316",
            material_name="SS316",
            selected_method_uris=[DYN_NS + "AdditiveMfg"],
            calibration_config_form_data={"k": "v"},
            dataset=object(),
            method_uri=METHOD_PINN,
            pinn_form_data={"k": "v"},
            training_config=object(),
            training_result=SimpleNamespace(jc_params={"A": 350.0}),
            assessment=object(),
            uncertainty=object(),
            output_dir=Path("/tmp/out"),
            forward_predictions={1000: object()},
            exported_file_path=Path("/tmp/out/calibration.ttl"),
            session_trained=True,
            page_graphs={"dataset": object(), "results": object()},
        )

    def test_clears_training_chain(self):
        s = self._populated_state()
        s.reset_from_training()
        assert s.training_config is None
        assert s.training_result is None
        assert s.assessment is None
        assert s.uncertainty is None
        assert s.output_dir is None
        assert s.forward_predictions is None
        assert s.exported_file_path is None

    def test_disarms_the_exit_guard(self):
        # A re-train starts here; until the worker lands a new result
        # there is nothing for the wizard's exit guard to protect.
        s = self._populated_state()
        s.reset_from_training()
        assert s.session_trained is False
        assert s.has_unexported_run() is False

    def test_preserves_earlier_stage_state(self):
        s = self._populated_state()
        s.reset_from_training()
        # Page 1 + Page 2 state survives
        assert s.material_uri == DYN_NS + "SS316"
        assert s.dataset is not None
        assert s.calibration_config_form_data == {"k": "v"}
        assert s.method_uri == METHOD_PINN
        assert s.pinn_form_data == {"k": "v"}

    def test_pops_results_page_graph_only(self):
        s = self._populated_state()
        s.reset_from_training()
        # "results" key popped, "dataset" preserved
        assert "results" not in s.page_graphs
        assert "dataset" in s.page_graphs

    def test_reset_safe_when_results_not_in_graphs(self):
        s = CalibrationState(page_graphs={"other": object()})
        # Should not raise
        s.reset_from_training()
        assert "other" in s.page_graphs


# ============================================================================
# has_unexported_run
# ============================================================================

class TestHasUnexportedRun:
    """Gate condition for the wizard's Finish / Cancel confirmation."""

    def test_fresh_state_is_false(self):
        assert CalibrationState().has_unexported_run() is False

    def test_session_trained_and_not_exported_is_true(self):
        s = CalibrationState(
            training_result=SimpleNamespace(jc_params={"A": 350.0}),
            output_dir=Path("/tmp/jcpinn_abc"),
            session_trained=True,
        )
        assert s.has_unexported_run() is True

    def test_exported_run_is_false(self):
        s = CalibrationState(
            training_result=SimpleNamespace(jc_params={"A": 350.0}),
            session_trained=True,
            exported_file_path=Path("/data/calibration/PINN_SS316_001"),
        )
        assert s.has_unexported_run() is False

    def test_loaded_run_is_false(self):
        # ``from_run_folder`` rebuilds a training_result but leaves
        # session_trained at its default — the run is already on disk,
        # so exiting loses nothing.
        s = CalibrationState(
            training_result=SimpleNamespace(jc_params={"A": 350.0}),
            output_dir=Path("/data/calibration/PINN_SS316_001"),
        )
        assert s.session_trained is False
        assert s.has_unexported_run() is False

    def test_from_run_folder_never_arms_the_guard(self):
        # Structural pin on the only rule that keeps loaded runs from
        # prompting on exit: the reconstruction path must not touch
        # session_trained — only the training page sets it.
        import inspect
        src = inspect.getsource(CalibrationState.from_run_folder)
        assert "session_trained" not in src


# ============================================================================
# is_ensemble_row_selected — hoisted from per-page helpers
# ============================================================================

class TestIsEnsembleRowSelected:

    def test_false_for_single_seed(self):
        s = CalibrationState(
            training_result=SimpleNamespace(jc_params={"A": 1.0}),
        )
        assert s.is_ensemble_row_selected() is False

    def test_true_for_ensemble_with_sentinel(self):
        from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_state import (
            SELECTED_MODEL_ENSEMBLE,
        )
        s = CalibrationState(
            training_result=SimpleNamespace(
                consensus_params={"A": 200.0}, seed_results=[],
            ),
            selected_model_id=SELECTED_MODEL_ENSEMBLE,
        )
        assert s.is_ensemble_row_selected() is True

    def test_true_for_ensemble_with_none_default(self):
        s = CalibrationState(
            training_result=SimpleNamespace(
                consensus_params={"A": 200.0}, seed_results=[],
            ),
            selected_model_id=None,
        )
        assert s.is_ensemble_row_selected() is True

    def test_false_for_ensemble_per_seed_selection(self):
        s = CalibrationState(
            training_result=SimpleNamespace(
                consensus_params={"A": 200.0},
                seed_results=[SimpleNamespace(), SimpleNamespace()],
            ),
            selected_model_id=1,
        )
        assert s.is_ensemble_row_selected() is False


# ============================================================================
# active_seed_index — hoisted from per-page helpers
# ============================================================================

class TestActiveSeedIndex:

    def test_none_for_single_seed(self):
        s = CalibrationState(
            training_result=SimpleNamespace(jc_params={"A": 1.0}),
        )
        assert s.active_seed_index() is None

    def test_returns_int_selection_when_in_range(self):
        s = CalibrationState(
            training_result=SimpleNamespace(
                consensus_params={"A": 200.0},
                median_seed_index=0,
                seed_results=[SimpleNamespace(), SimpleNamespace(), SimpleNamespace()],
            ),
            selected_model_id=2,
        )
        assert s.active_seed_index() == 2

    def test_falls_back_to_median_for_ensemble_row(self):
        from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_state import (
            SELECTED_MODEL_ENSEMBLE,
        )
        s = CalibrationState(
            training_result=SimpleNamespace(
                consensus_params={"A": 200.0},
                median_seed_index=1,
                seed_results=[SimpleNamespace(), SimpleNamespace(), SimpleNamespace()],
            ),
            selected_model_id=SELECTED_MODEL_ENSEMBLE,
        )
        assert s.active_seed_index() == 1

    def test_falls_back_to_median_for_out_of_range_int(self):
        s = CalibrationState(
            training_result=SimpleNamespace(
                consensus_params={"A": 200.0},
                median_seed_index=0,
                seed_results=[SimpleNamespace()],
            ),
            selected_model_id=99,
        )
        assert s.active_seed_index() == 0

    def test_falls_back_to_zero_when_no_median_attr(self):
        s = CalibrationState(
            training_result=SimpleNamespace(
                consensus_params={"A": 200.0},
                seed_results=[SimpleNamespace()],
            ),
            selected_model_id=None,
        )
        assert s.active_seed_index() == 0
