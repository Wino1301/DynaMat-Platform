"""Unit tests for dynamat.gui.widgets.analysis.shpb.state.analysis_state.

``SHPBAnalysisState`` is the wizard-shared state dataclass with one
field group per analysis stage. Tests pin the accessor contract,
the elastic-vs-material check methods, and the
``reset_from_stage`` cascade.

Validates that:
- ``__post_init__`` defaults ``pathway_shape`` to
  ``"dyn:SHPBCompressionShape"``.
- All per-stage form-data and array fields default to ``None`` or
  empty containers; ``is_elastic`` defaults to ``False``.
- Inheritance from :class:`AnalysisStateBase` exposes the
  ``_slots`` URI-keyed dict for Phase 5e/5f wire-through.
- Accessor helpers (``get_equipment_value``,
  ``get_detection_param``, ``get_segmentation_param``,
  ``get_alignment_param``,
  ``get_metric``) read with the full ``DYN_NS`` prefix concat
  applied internally, returning ``None`` when the corresponding
  form-data dict is empty / missing the key.
- ``get_detection_param`` keys by pulse type
  (``"incident"`` / ``"transmitted"`` / ``"reflected"``).
- ``has_metrics`` reflects ``metrics_result is not None``.
- ``has_raw_data`` returns ``True`` only when ``raw_df`` is a
  non-empty DataFrame.
- ``has_detected_pulses`` / ``has_segmented_pulses`` /
  ``has_aligned_pulses`` require ``incident`` + ``transmitted``
  + ``reflected`` for material tests; only ``incident`` +
  ``transmitted`` for elastic tests.
- ``has_results`` returns ``True`` when either
  ``enriched_results`` or ``calculation_results`` is populated.
- ``get_raw_signal`` consults ``column_mapping`` to translate a
  signal-type key into the underlying DataFrame column; returns
  ``None`` when the mapping is absent.
- ``get_equipment_property`` keys by component then property name
  on the cached ``equipment_properties`` dict.
- ``reset_from_stage(N)`` clears every field whose stage is ≥ N
  and leaves earlier-stage fields untouched. Stage 1 wipes
  ``page_graphs`` too; stage 9 wipes both display and SI result
  caches.
- ``loaded_test_ttl`` (the export page's edit-vs-new signal) is
  cleared with ``test_id``, so "Start New Analysis"
  (``reset_from_stage(2)``) drops a previously loaded test.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dynamat.gui.widgets.analysis.shpb.constants import DYN_NS
from dynamat.gui.widgets.analysis.shpb.state.analysis_state import (
    SHPBAnalysisState,
)
from dynamat.gui.widgets.analysis.shared.analysis_state import AnalysisStateBase


# ============================================================================
# Construction defaults
# ============================================================================

class TestConstructionDefaults:

    def test_pathway_shape_default(self):
        s = SHPBAnalysisState()
        assert s.pathway_shape == "dyn:SHPBCompressionShape"

    def test_is_elastic_default(self):
        assert SHPBAnalysisState().is_elastic is False

    def test_specimen_fields_none(self):
        s = SHPBAnalysisState()
        assert s.specimen_uri is None
        assert s.specimen_id is None
        assert s.specimen_data is None

    def test_raw_data_defaults(self):
        s = SHPBAnalysisState()
        assert s.raw_df is None
        assert s.csv_file_path is None
        assert s.csv_separator == ","
        assert s.column_mapping == {}
        assert s.sampling_interval is None

    def test_per_pulse_dicts_default_empty(self):
        s = SHPBAnalysisState()
        assert s.detection_form_data == {}
        assert s.pulse_windows == {}
        assert s.segmented_pulses == {}
        assert s.aligned_pulses == {}

    def test_inheritance_exposes_slots(self):
        s = SHPBAnalysisState()
        assert isinstance(s, AnalysisStateBase)
        assert s._slots == {}

    def test_explicit_pathway_shape_preserved(self):
        s = SHPBAnalysisState(pathway_shape="dyn:CustomShape")
        # __post_init__ only fills None — non-None passes through
        assert s.pathway_shape == "dyn:CustomShape"


# ============================================================================
# Accessor helpers
# ============================================================================

class TestEquipmentAccessor:

    def test_returns_none_when_empty(self):
        s = SHPBAnalysisState()
        assert s.get_equipment_value("hasStrikerBar") is None

    def test_reads_with_dyn_prefix(self):
        s = SHPBAnalysisState(
            equipment_form_data={f"{DYN_NS}hasStrikerBar": "dyn:Bar1"},
        )
        assert s.get_equipment_value("hasStrikerBar") == "dyn:Bar1"

    def test_unknown_key_returns_none(self):
        s = SHPBAnalysisState(
            equipment_form_data={f"{DYN_NS}hasStrikerBar": "dyn:Bar1"},
        )
        assert s.get_equipment_value("hasIncidentBar") is None


class TestDetectionParamAccessor:

    def test_reads_per_pulse_type(self):
        s = SHPBAnalysisState(
            detection_form_data={
                "incident": {f"{DYN_NS}hasOnsetThreshold": 0.05},
                "transmitted": {f"{DYN_NS}hasOnsetThreshold": 0.03},
            },
        )
        assert s.get_detection_param("incident", "hasOnsetThreshold") == pytest.approx(0.05)
        assert s.get_detection_param("transmitted", "hasOnsetThreshold") == pytest.approx(0.03)

    def test_unknown_pulse_type_returns_none(self):
        s = SHPBAnalysisState()
        assert s.get_detection_param("reflected", "hasOnsetThreshold") is None

    def test_unknown_property_returns_none(self):
        s = SHPBAnalysisState(
            detection_form_data={"incident": {f"{DYN_NS}hasOnsetThreshold": 0.05}},
        )
        assert s.get_detection_param("incident", "hasNotARealProp") is None


class TestSegmentationAndAlignment:

    def test_segmentation_param(self):
        s = SHPBAnalysisState(
            segmentation_form_data={f"{DYN_NS}hasPaddingPoints": 100},
        )
        assert s.get_segmentation_param("hasPaddingPoints") == 100

    def test_segmentation_param_none_when_empty(self):
        assert SHPBAnalysisState().get_segmentation_param("hasFoo") is None

    def test_alignment_param(self):
        s = SHPBAnalysisState(
            alignment_form_data={f"{DYN_NS}hasShiftTolerance": 5},
        )
        assert s.get_alignment_param("hasShiftTolerance") == 5

    def test_alignment_param_none_when_empty(self):
        assert SHPBAnalysisState().get_alignment_param("hasFoo") is None


# ============================================================================
# Metrics accessors
# ============================================================================

class TestMetricsAccessors:

    def test_has_metrics_false_when_none(self):
        assert SHPBAnalysisState().has_metrics() is False

    def test_has_metrics_true_when_populated(self):
        s = SHPBAnalysisState(metrics_result=object())  # any non-None
        assert s.has_metrics() is True

    def test_get_metric_none_when_no_result(self):
        assert SHPBAnalysisState().get_metric("FBC_Plateau") is None

    def test_get_metric_reads_from_result(self):
        from types import SimpleNamespace
        s = SHPBAnalysisState(
            metrics_result=SimpleNamespace(metrics={"FBC_Plateau": "value-x"}),
        )
        assert s.get_metric("FBC_Plateau") == "value-x"


# ============================================================================
# Check methods — material vs elastic gate
# ============================================================================

class TestCheckMethods:

    def test_has_raw_data_false_when_none(self):
        assert SHPBAnalysisState().has_raw_data() is False

    def test_has_raw_data_false_when_empty(self):
        s = SHPBAnalysisState(raw_df=pd.DataFrame())
        assert s.has_raw_data() is False

    def test_has_raw_data_true_when_populated(self):
        s = SHPBAnalysisState(raw_df=pd.DataFrame({"time": [0.0]}))
        assert s.has_raw_data() is True

    def test_material_requires_all_three_pulses(self):
        s = SHPBAnalysisState(
            is_elastic=False,
            pulse_windows={"incident": (0, 100), "transmitted": (50, 150)},
        )
        assert s.has_detected_pulses() is False
        s.pulse_windows["reflected"] = (75, 175)
        assert s.has_detected_pulses() is True

    def test_elastic_requires_only_two_pulses(self):
        s = SHPBAnalysisState(
            is_elastic=True,
            pulse_windows={"incident": (0, 100), "transmitted": (50, 150)},
        )
        # Reflected NOT required in elastic mode
        assert s.has_detected_pulses() is True

    def test_segmented_pulses_check(self):
        s = SHPBAnalysisState(
            is_elastic=False,
            segmented_pulses={
                "incident": np.zeros(5),
                "transmitted": np.zeros(5),
                "reflected": np.zeros(5),
            },
        )
        assert s.has_segmented_pulses() is True

    def test_aligned_pulses_check(self):
        s = SHPBAnalysisState(
            is_elastic=False,
            aligned_pulses={
                "incident": np.zeros(5),
                "transmitted": np.zeros(5),
                "reflected": np.zeros(5),
            },
        )
        assert s.has_aligned_pulses() is True

    def test_has_results_via_enriched(self):
        s = SHPBAnalysisState(enriched_results={"stress": {"data": np.zeros(5)}})
        assert s.has_results() is True

    def test_has_results_via_calculation(self):
        s = SHPBAnalysisState(calculation_results={"stress": np.zeros(5)})
        assert s.has_results() is True

    def test_has_results_false_when_both_none(self):
        assert SHPBAnalysisState().has_results() is False


# ============================================================================
# get_raw_signal
# ============================================================================

class TestGetRawSignal:

    def test_none_when_no_dataframe(self):
        assert SHPBAnalysisState().get_raw_signal("incident") is None

    def test_uses_column_mapping(self):
        df = pd.DataFrame({"v1": [1.0, 2.0], "v2": [3.0, 4.0]})
        s = SHPBAnalysisState(
            raw_df=df,
            column_mapping={"incident": "v1", "transmitted": "v2"},
        )
        np.testing.assert_array_equal(s.get_raw_signal("incident"), [1.0, 2.0])
        np.testing.assert_array_equal(s.get_raw_signal("transmitted"), [3.0, 4.0])

    def test_missing_mapping_returns_none(self):
        df = pd.DataFrame({"v1": [1.0]})
        s = SHPBAnalysisState(raw_df=df, column_mapping={})
        assert s.get_raw_signal("incident") is None


# ============================================================================
# get_equipment_property
# ============================================================================

class TestGetEquipmentProperty:

    def test_none_when_no_properties(self):
        assert SHPBAnalysisState().get_equipment_property("striker_bar", "wave_speed") is None

    def test_reads_component_then_property(self):
        s = SHPBAnalysisState(
            equipment_properties={
                "striker_bar": {"wave_speed": 4953.3, "length": 304.8},
                "incident_bar": {"wave_speed": 4953.3},
            },
        )
        assert s.get_equipment_property("striker_bar", "wave_speed") == pytest.approx(4953.3)
        assert s.get_equipment_property("incident_bar", "wave_speed") == pytest.approx(4953.3)

    def test_unknown_component_returns_none(self):
        s = SHPBAnalysisState(equipment_properties={"striker_bar": {"wave_speed": 4953.3}})
        assert s.get_equipment_property("transmission_bar", "wave_speed") is None

    def test_unknown_property_returns_none(self):
        s = SHPBAnalysisState(equipment_properties={"striker_bar": {"wave_speed": 4953.3}})
        assert s.get_equipment_property("striker_bar", "diameter") is None


# ============================================================================
# reset_from_stage cascade
# ============================================================================

class TestResetFromStage:

    def _populated_state(self) -> SHPBAnalysisState:
        return SHPBAnalysisState(
            is_elastic=True,
            specimen_uri="dyn:SS316",
            raw_df=pd.DataFrame({"time": [0.0, 0.1]}),
            csv_separator=";",
            equipment_form_data={"k": "v"},
            equipment_properties={"striker_bar": {"wave_speed": 4953.3}},
            pulse_characteristics={"pulse_duration": 1.0},
            detection_form_data={"incident": {"a": 1}},
            pulse_windows={"incident": (0, 100)},
            segmentation_form_data={"k": "v"},
            segmented_pulses={"incident": np.zeros(5)},
            alignment_form_data={"k": "v"},
            aligned_pulses={"incident": np.zeros(5)},
            time_vector=np.arange(5),
            enriched_results={"stress": {"data": np.zeros(5)}},
            calculation_results={"stress": np.zeros(5)},
            calculation_results_si={"stress": np.zeros(5)},
            test_id="DYNML-X-0001",
            export_form_data={"k": "v"},
            exported_file_path=Path("/tmp/x.ttl"),
            page_graphs={"raw_data": object()},
        )

    def test_reset_from_stage_one_wipes_everything(self):
        s = self._populated_state()
        s.reset_from_stage(1)
        assert s.is_elastic is False
        assert s._loaded_from_previous is False
        assert s.page_graphs == {}
        assert s.raw_df is None
        assert s.equipment_form_data is None
        assert s.test_id is None

    def test_reset_from_stage_two_preserves_stage_one_state(self):
        s = self._populated_state()
        s.reset_from_stage(2)
        # is_elastic survives (it's stage <=1 only)
        assert s.is_elastic is True
        # page_graphs survives
        assert s.page_graphs != {}
        # Stage 2 wipes raw_df
        assert s.raw_df is None

    def test_reset_from_stage_nine_wipes_results_and_si(self):
        s = self._populated_state()
        s.reset_from_stage(9)
        assert s.enriched_results is None
        assert s.calculation_results is None
        assert s.calculation_results_si is None
        # Earlier-stage state preserved
        assert s.raw_df is not None
        assert s.equipment_form_data == {"k": "v"}

    def test_reset_from_stage_twelve_only_wipes_export(self):
        s = self._populated_state()
        s.reset_from_stage(12)
        assert s.test_id is None
        assert s.export_form_data is None
        assert s.exported_file_path is None
        # Earlier-stage state untouched
        assert s.enriched_results is not None


# ============================================================================
# Slot contract — has / missing resolve through the federated storage
# ============================================================================

class TestSlotResolution:
    """``has`` must see the data the wizard really holds, not only ``_slots``.

    This is what makes a page's ``REQUIRES`` enforceable: the SHPB pages
    write attributes and per-stage form dicts, never ``state.set``.
    """

    def test_empty_state_has_nothing(self):
        s = SHPBAnalysisState()
        for uri in ("dyn:performedOn", "dyn:hasDataSeries", "dyn:hasIncidentBar",
                    "dyn:hasSegmentationParams", "dyn:hasScienceTrustCard"):
            assert s.has(uri) is False

    def test_inherited_slots_still_work(self):
        s = SHPBAnalysisState()
        s.set("dyn:hasAnything", "x")
        assert s.has("dyn:hasAnything") is True

    def test_derived_slots_follow_their_runtime_objects(self):
        s = SHPBAnalysisState()
        s.specimen_uri = "dyn:DYNML_A356_0001"
        assert s.has("dyn:performedOn")
        s.raw_df = pd.DataFrame({"t": [0.0, 1.0]})
        assert s.has("dyn:hasDataSeries")
        s.raw_df = pd.DataFrame()
        assert not s.has("dyn:hasDataSeries")  # an empty frame is no data
        s.detection_form_data = {"incident": {f"{DYN_NS}hasThreshold": 0.1}}
        assert s.has("dyn:hasIncidentDetectionParams")
        assert not s.has("dyn:hasTransmittedDetectionParams")
        s.segmentation_form_data = {f"{DYN_NS}hasSegmentPoints": 15000}
        s.alignment_form_data = {f"{DYN_NS}hasShift": 3}
        s.metrics_form_data = {f"{DYN_NS}hasOverallStatus": "pass"}
        assert s.has("dyn:hasSegmentationParams")
        assert s.has("dyn:hasAlignmentParams")
        assert s.has("dyn:hasScienceTrustCard")

    def test_equipment_properties_resolve_generically_by_iri(self):
        # No per-property table: any dyn: property present in a form dict
        # under its full IRI counts, so a new ontology property needs no
        # change to the state class.
        s = SHPBAnalysisState()
        s.equipment_form_data = {
            f"{DYN_NS}hasIncidentBar": "dyn:IncidentBar_X",
            f"{DYN_NS}hasSomeFutureProperty": 1.5,
            f"{DYN_NS}hasMomentumTrap": None,
            f"{DYN_NS}hasPulseShaper": "",
        }
        assert s.has("dyn:hasIncidentBar")
        assert s.has("dyn:hasSomeFutureProperty")
        assert not s.has("dyn:hasMomentumTrap")    # present but unset
        assert not s.has("dyn:hasPulseShaper")     # empty string is unset
        assert not s.has("dyn:hasTransmissionBar")

    def test_non_dyn_uri_is_not_looked_up_in_form_data(self):
        s = SHPBAnalysisState()
        s.equipment_form_data = {f"{DYN_NS}hasIncidentBar": "dyn:B"}
        assert s.has("qudt:hasIncidentBar") is False

    def test_missing_reports_in_declaration_order(self):
        s = SHPBAnalysisState()
        s.equipment_form_data = {f"{DYN_NS}hasIncidentBar": "dyn:B"}
        assert s.missing(("dyn:performedOn", "dyn:hasIncidentBar", "dyn:hasDataSeries")) == [
            "dyn:performedOn", "dyn:hasDataSeries",
        ]

    def test_elastic_pathway_never_reports_performed_on(self):
        # Bar-on-bar calibration has no specimen; the SHACL pathway shape
        # expects the same absence at save time.
        s = SHPBAnalysisState()
        s.is_elastic = True
        assert s.missing(("dyn:performedOn", "dyn:hasDataSeries")) == ["dyn:hasDataSeries"]
        s.is_elastic = False
        assert "dyn:performedOn" in s.missing(("dyn:performedOn",))

    def test_reset_from_stage_revokes_the_slots_that_stage_provided(self):
        s = SHPBAnalysisState()
        s.specimen_uri = "dyn:S"
        s.equipment_form_data = {f"{DYN_NS}hasIncidentBar": "dyn:B"}
        s.segmentation_form_data = {f"{DYN_NS}hasSegmentPoints": 1}
        s.reset_from_stage(6)
        assert not s.has("dyn:hasSegmentationParams")
        assert s.has("dyn:hasIncidentBar")


class TestDeclaredContractsAreSatisfiable:
    """Every REQUIRES a page declares is something an earlier page PROVIDES."""

    def test_each_requirement_has_an_earlier_provider(self):
        from dynamat.gui.widgets.analysis.shpb.pages import (
            AlignmentPage, EquipmentPage, ExportPage, PulseDetectionPage,
            RawDataPage, ResultsPage, SegmentationPage, SpecimenSelectionPage,
        )
        sequence = [
            SpecimenSelectionPage, RawDataPage, EquipmentPage, PulseDetectionPage,
            SegmentationPage, AlignmentPage, ResultsPage, ExportPage,
        ]
        provided: set[str] = set()
        for page in sequence:
            unmet = [uri for uri in page.REQUIRES if uri not in provided]
            assert not unmet, f"{page.__name__} requires {unmet}, provided by no earlier page"
            provided.update(page.PROVIDES)


class TestLoadedTestTtlReset:
    """A reset that drops ``test_id`` also drops the loaded-test path."""

    def test_defaults_to_none(self):
        assert SHPBAnalysisState().loaded_test_ttl is None

    @pytest.mark.parametrize("stage", [1, 2, 12])
    def test_reset_clears_loaded_test_ttl(self, stage):
        s = SHPBAnalysisState(loaded_test_ttl=Path("/tmp/x.ttl"), test_id="X")
        s.reset_from_stage(stage)
        assert s.loaded_test_ttl is None
