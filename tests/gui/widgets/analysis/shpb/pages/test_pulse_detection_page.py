"""Tests for dynamat.gui.widgets.analysis.shpb.pages.pulse_detection_page.

``PulseDetectionPage`` is the SHPB wizard's pulse-detection page.
Runs :class:`PulseDetector` per pulse type, with per-pulse form
data dicts (incident / transmitted / reflected) carried on
``state.detection_form_data``.

Heavy detection methods (``_detect_pulse``, ``_detect_current_pulse``,
``_detect_all_pulses``, ``_save_params``, ``_restore_params``,
``_apply_pulse_type_defaults``, ``_get_current_params``,
``_update_plot``, ``_update_results_display``) require ``_setup_ui``
to have built the form widgets + plot widget + result labels and
the per-pulse PulseDetector wiring.  Skipped here, except the form
round trip of ``_restore_params`` / ``_apply_pulse_type_defaults`` /
``_save_params`` (the classes below that call ``_setup_ui``).

Validates that:
- A loaded record keeps its stored ``dyn:hasPulsePoints`` (and a stored
  field a per-link default would replace); a new analysis, or a pulse
  without stored points, gets the striker's derived value; a typed value
  is saved as typed.
- A loaded record's hand-set windows (``dyn:hasWindowSource "User"``,
  the headless ``--windows``) are kept on entry and saved as ``"User"``;
  a re-detected pulse becomes ``"Computed"``; detected (``"Computed"``)
  stored windows are not restored (re-detected as before); a window
  outside the raw signal, or a pulse already detected, is left alone.
- Class contracts: REQUIRES carries ``dyn:hasDataSeries`` +
  ``dyn:hasIncidentBar``; PROVIDES is the three documented
  detection-params URIs (incident / transmitted / reflected).
- Construction: title, subtitle, ``detectors`` empty dict,
  ``plot_widget`` None, ``form_builder`` is a
  ``CustomizableFormBuilder``, ``_pulse_forms`` / ``_form_fields``
  both empty.
- ``_active_pulse_types`` branches on ``state.is_elastic``: elastic
  → 2 entries; normal → 3 entries (the reflected-shape
  ``ReflectedDetectionRequiredConstraint`` lives in SHACL).
- ``_parse_k_trials`` parses comma-separated floats; returns the
  documented ``(6000.0, 4000.0, 2000.0)`` default on parse failure;
  handles whitespace around values.
- ``validatePage`` blocks (returns False + warns) when
  ``state.has_detected_pulses()`` is False.
- ``validatePage`` passes + records with ``page_key='pulse_detection'``
  when detected.
- ``_build_page_graph`` returns None on builder error
  (try/except contract).
- 4 SPARQL helper methods:
  - ``_get_polarity_value`` and ``_get_metric_value``: documented
    defaults ("compressive" / "median") when URI is empty / None
    / SPARQL fails / no results.
  - ``_find_polarity_uri`` and ``_find_metric_uri``: returns the
    individual URI string from a SPARQL hit; None when no hit /
    error.
- ``_update_result_label`` three branches:
  - ``window`` supplied → green text with formatted range.
  - ``error`` supplied → red text with error message.
  - both None → "Not detected" gray.
- ``_update_result_label`` is a no-op when the pulse type is
  absent from ``result_labels`` (defensive guard against
  ``_clear_display`` racing _setup_ui).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from PyQt6.QtWidgets import QLabel
from rdflib import Graph

from dynamat.gui.builders.customizable_form_builder import (
    CustomizableFormBuilder,
)
from dynamat.gui.widgets.analysis.shpb.constants import DYN_NS
from dynamat.gui.widgets.analysis.shpb.pages.pulse_detection_page import (
    PulseDetectionPage,
)


@pytest.fixture
def fresh_state():
    s = SimpleNamespace(
        is_elastic=False,
        detection_form_data={},
        pulse_windows={},
        pulse_characteristics=None,
        raw_series_uris={},
        test_id=None,
        specimen_id=None,
    )
    s._detected_flag = False
    s.has_detected_pulses = lambda: s._detected_flag
    return s


@pytest.fixture
def page(qtbot, fresh_state, ontology_manager):
    p = PulseDetectionPage(state=fresh_state, ontology_manager=ontology_manager)
    qtbot.addWidget(p)
    return p


# ============================================================================
# Class contracts
# ============================================================================

class TestClassContracts:

    def test_requires(self):
        assert set(PulseDetectionPage.REQUIRES) == {
            "dyn:hasDataSeries",
            "dyn:hasIncidentBar",
        }

    def test_provides(self):
        assert set(PulseDetectionPage.PROVIDES) == {
            "dyn:hasIncidentDetectionParams",
            "dyn:hasTransmittedDetectionParams",
            "dyn:hasReflectedDetectionParams",
        }


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_title(self, page):
        assert page.title() == "Detect Pulses"

    def test_subtitle_non_empty(self, page):
        assert page.subTitle().strip() != ""

    def test_detectors_starts_empty(self, page):
        assert page.detectors == {}

    def test_plot_widget_starts_none(self, page):
        assert page.plot_widget is None

    def test_form_builder_built(self, page):
        assert isinstance(page.form_builder, CustomizableFormBuilder)

    def test_pulse_forms_starts_empty(self, page):
        assert page._pulse_forms == {}

    def test_form_fields_starts_empty(self, page):
        assert page._form_fields == {}


# ============================================================================
# _active_pulse_types
# ============================================================================

class TestActivePulseTypes:

    def test_elastic_mode(self, page, fresh_state):
        fresh_state.is_elastic = True
        assert page._active_pulse_types == ["incident", "transmitted"]

    def test_normal_mode(self, page, fresh_state):
        fresh_state.is_elastic = False
        assert page._active_pulse_types == [
            "incident", "transmitted", "reflected",
        ]


# ============================================================================
# _apply_pulse_type_defaults: per-link ontology defaults
# ============================================================================

class TestApplyPulseTypeDefaults:
    """The reflected form opens tensile because the ontology says so.

    The page used to set ``dyn:TensilePolarity`` from code ("a default the
    ontology cannot express"); it now reads the per-link override
    ``gui:hasDefaultValue`` on ``dyn:hasReflectedDetectionParams``.
    """

    _POLARITY = f"{DYN_NS}hasDetectionPolarity"

    def _built(self, page):
        page._setup_ui()
        return page

    def _polarity(self, page, pulse_type):
        data = page.form_builder.get_form_data(page._pulse_forms[pulse_type], ignore_visibility=True)
        return data.get(self._POLARITY)

    def test_reflected_tensile_others_compressive(self, page):
        page = self._built(page)
        page._apply_pulse_type_defaults()
        assert self._polarity(page, "reflected") == f"{DYN_NS}TensilePolarity"
        assert self._polarity(page, "incident") == f"{DYN_NS}CompressivePolarity"
        assert self._polarity(page, "transmitted") == f"{DYN_NS}CompressivePolarity"

    def test_override_comes_from_the_ontology(self, page, monkeypatch):
        from dynamat.gui.widgets.analysis.shpb.pages import pulse_detection_page as mod

        monkeypatch.setattr(
            mod, "link_defaults",
            lambda _g, link: ({self._POLARITY: f"{DYN_NS}TensilePolarity"}
                              if link.endswith("hasTransmittedDetectionParams") else {}),
        )
        page = self._built(page)
        page._apply_pulse_type_defaults()
        assert self._polarity(page, "transmitted") == f"{DYN_NS}TensilePolarity"
        assert self._polarity(page, "reflected") == f"{DYN_NS}CompressivePolarity"

    def test_override_replaces_only_a_field_at_its_class_default(self, page, monkeypatch):
        from dynamat.gui.widgets.analysis.shpb.pages import pulse_detection_page as mod

        k_trials = f"{DYN_NS}hasKTrials"
        monkeypatch.setattr(
            mod, "link_defaults",
            lambda _g, link: {k_trials: "100"} if "Detection" in link else {},
        )
        page = self._built(page)
        page.form_builder.set_form_data(page._pulse_forms["incident"], {k_trials: "500"})
        page._apply_pulse_type_defaults()

        def k(pulse_type):
            return page.form_builder.get_form_data(
                page._pulse_forms[pulse_type], ignore_visibility=True)[k_trials]

        assert k("incident") == "500"          # the user's value survives
        assert k("transmitted") == "100"       # class default replaced


class TestLoadedRecordKeepsStoredDetection:
    """A loaded record re-detects with its stored detection, as the headless service does.

    Until 2026-10-16 the page wrote the striker's 2L/C over every pulse's
    ``dyn:hasPulsePoints`` on entry and again on save, so re-opening
    DYNML-SS316-0030 (stored 14200) detected and stored 14768 and moved its
    windows.  The derived value fills only a pulse whose
    ``state.detection_form_data`` chose none
    (``pipeline.derived_pulse_points``); a per-link default replaces no
    stored field either.
    """

    _PP = f"{DYN_NS}hasPulsePoints"
    _POLARITY = f"{DYN_NS}hasDetectionPolarity"

    def _form(self, page, pulse_type):
        return page.form_builder.get_form_data(page._pulse_forms[pulse_type], ignore_visibility=True)

    def _enter(self, page):
        """What ``initializePage`` does to the forms."""
        page._restore_params()
        page._apply_pulse_type_defaults()

    def test_loaded_record_keeps_its_pulse_points(self, page, fresh_state):
        page._setup_ui()
        fresh_state.pulse_characteristics = {"pulse_points": 14768}
        fresh_state.detection_form_data = {
            pulse: {self._PP: 14200} for pulse in ("incident", "transmitted", "reflected")}
        self._enter(page)
        for pulse in ("incident", "transmitted", "reflected"):
            assert self._form(page, pulse)[self._PP] == 14200, pulse
        assert page._get_current_params("incident")["pulse_points"] == 14200
        fresh_state.pulse_windows = {"incident": (33240, 47440)}
        page._save_params()
        for pulse in ("incident", "transmitted", "reflected"):
            assert fresh_state.detection_form_data[pulse][self._PP] == 14200, pulse

    def test_new_analysis_gets_the_derived_pulse_points(self, page, fresh_state):
        page._setup_ui()
        fresh_state.pulse_characteristics = {"pulse_points": 14768}
        self._enter(page)
        for pulse in ("incident", "transmitted", "reflected"):
            assert self._form(page, pulse)[self._PP] == 14768, pulse
        page._save_params()
        assert fresh_state.detection_form_data["transmitted"][self._PP] == 14768

    def test_only_a_pulse_without_stored_points_takes_the_derived_value(self, page, fresh_state):
        """A pulse whose stored record lacks the field (or whose striker changed) is filled."""
        page._setup_ui()
        fresh_state.pulse_characteristics = {"pulse_points": 14768}
        fresh_state.detection_form_data = {"incident": {self._PP: 14200},
                                           "transmitted": {f"{DYN_NS}hasKTrials": "6000,4000,2000"}}
        self._enter(page)
        assert self._form(page, "incident")[self._PP] == 14200
        assert self._form(page, "transmitted")[self._PP] == 14768
        assert self._form(page, "reflected")[self._PP] == 14768

    def test_a_typed_value_is_saved_as_typed(self, page, fresh_state):
        """The record stores the pulse points the windows were detected with, not 2L/C over them."""
        page._setup_ui()
        fresh_state.pulse_characteristics = {"pulse_points": 14768}
        self._enter(page)
        page.form_builder.set_form_data(page._pulse_forms["incident"], {self._PP: 13000})
        page._save_params()
        assert fresh_state.detection_form_data["incident"][self._PP] == 13000
        assert fresh_state.detection_form_data["reflected"][self._PP] == 14768

    def test_stored_reflected_polarity_is_not_replaced_by_the_link_default(self, page, fresh_state):
        """A stored compressive reflected detection stays compressive (the link default is tensile)."""
        page._setup_ui()
        compressive = f"{DYN_NS}CompressivePolarity"
        fresh_state.detection_form_data = {"reflected": {self._POLARITY: compressive}}
        self._enter(page)
        assert self._form(page, "reflected")[self._POLARITY] == compressive


class TestSaveParamsWindowSource:
    """A detected window is stored with ``dyn:hasWindowSource "Computed"``."""

    def test_detected_window_is_computed(self, page, fresh_state):
        page._setup_ui()
        fresh_state.pulse_windows = {"incident": (100, 900)}
        page._save_params()
        data = fresh_state.detection_form_data["incident"]
        assert data[f"{DYN_NS}hasStartIndex"] == 100
        assert data[f"{DYN_NS}hasWindowSource"] == "Computed"
        assert f"{DYN_NS}hasWindowSource" not in fresh_state.detection_form_data["transmitted"]


class TestLoadedRecordKeepsHandSetWindows:
    """A loaded record's "User" windows are kept, not re-detected (audit D7).

    Until 2026-10-16 the page dropped every stored window: re-opening a
    record re-saved with ``--windows`` re-detected on "Detect All" and
    stamped ``"Computed"`` (A356-0024, windows +200: T 2589 -> 2584).
    """

    _STORED = {"incident": (33051, 47819), "transmitted": (68522, 83290),
               "reflected": (71064, 85832)}

    @pytest.fixture
    def loaded(self, page, fresh_state):
        import pandas as pd
        from dynamat.mechanical.shpb.pipeline import window_fields

        fresh_state.raw_df = pd.DataFrame({"time": range(160004)})
        fresh_state.get_raw_signal = lambda _key: None
        fresh_state.has_detected_pulses = lambda: {"incident", "transmitted", "reflected"} <= set(
            fresh_state.pulse_windows)
        fresh_state.detection_form_data = {
            pulse: {f"{DYN_NS}hasPulsePoints": 14768, **window_fields(window, "User")}
            for pulse, window in self._STORED.items()}
        page._setup_ui()
        return page

    def test_entry_keeps_the_hand_set_windows(self, loaded, fresh_state):
        loaded.initializePage()
        assert fresh_state.pulse_windows == self._STORED
        loaded._save_params()
        for pulse, (start, end) in self._STORED.items():
            data = fresh_state.detection_form_data[pulse]
            assert (data[f"{DYN_NS}hasStartIndex"], data[f"{DYN_NS}hasEndIndex"]) == (start, end)
            assert data[f"{DYN_NS}hasWindowLength"] == end - start
            assert data[f"{DYN_NS}hasWindowSource"] == "User", pulse

    def test_a_redetected_pulse_is_computed(self, loaded, fresh_state):
        loaded.initializePage()
        # What _detect_pulse leaves behind for the pulse it detects.
        loaded.detectors["incident"] = object()
        fresh_state.pulse_windows["incident"] = (32851, 47619)
        loaded._save_params()
        assert fresh_state.detection_form_data["incident"][f"{DYN_NS}hasWindowSource"] == "Computed"
        assert fresh_state.detection_form_data["incident"][f"{DYN_NS}hasStartIndex"] == 32851
        assert fresh_state.detection_form_data["reflected"][f"{DYN_NS}hasWindowSource"] == "User"

    def test_a_redetected_pulse_stays_computed_on_reentry(self, loaded, fresh_state):
        loaded.initializePage()
        fresh_state.pulse_windows["incident"] = (32851, 47619)
        loaded.detectors["incident"] = object()
        loaded.initializePage()   # Back without saving, then Next: detectors cleared
        assert fresh_state.pulse_windows["incident"] == (32851, 47619)
        loaded._save_params()
        assert fresh_state.detection_form_data["incident"][f"{DYN_NS}hasWindowSource"] == "Computed"

    def test_detected_stored_windows_are_not_restored(self, loaded, fresh_state):
        from dynamat.mechanical.shpb.pipeline import window_fields

        for pulse, window in self._STORED.items():
            fresh_state.detection_form_data[pulse].update(window_fields(window, "Computed"))
        loaded.initializePage()
        assert fresh_state.pulse_windows == {}

    def test_a_window_outside_the_signal_is_not_restored(self, loaded, fresh_state):
        import pandas as pd

        fresh_state.raw_df = pd.DataFrame({"time": range(80000)})
        loaded.initializePage()
        assert fresh_state.pulse_windows == {}


# ============================================================================
# _parse_k_trials
# ============================================================================

class TestParseKTrials:

    def test_single_value(self, page):
        assert page._parse_k_trials("5000") == (5000.0,)

    def test_comma_separated_values(self, page):
        assert page._parse_k_trials("6000,4000,2000") == (6000.0, 4000.0, 2000.0)

    def test_whitespace_around_values(self, page):
        assert page._parse_k_trials("6000 , 4000 , 2000") == (
            6000.0, 4000.0, 2000.0,
        )

    def test_decimal_values(self, page):
        assert page._parse_k_trials("1.5, 2.5") == (1.5, 2.5)

    def test_invalid_string_returns_documented_default(self, page):
        # ValueError -> warning + return (6000, 4000, 2000).
        assert page._parse_k_trials("not-a-number") == (6000.0, 4000.0, 2000.0)

    def test_none_returns_documented_default(self, page):
        # AttributeError on .split -> same fallback.
        assert page._parse_k_trials(None) == (6000.0, 4000.0, 2000.0)


# ============================================================================
# validatePage
# ============================================================================

class TestValidatePage:

    def test_blocks_when_not_detected(self, page, fresh_state, monkeypatch):
        fresh_state._detected_flag = False
        warned: list[tuple[str, str]] = []
        monkeypatch.setattr(
            page, "show_warning",
            lambda title, msg: warned.append((title, msg)),
        )
        assert page.validatePage() is False
        assert len(warned) == 1
        assert "Detection" in warned[0][0]

    def test_passes_when_detected(self, page, fresh_state, monkeypatch):
        fresh_state._detected_flag = True
        monkeypatch.setattr(page, "_save_params", lambda: None)
        monkeypatch.setattr(page, "_build_page_graph", lambda: None)
        monkeypatch.setattr(page, "_record_page_graph",
                            lambda g, page_key: None)
        assert page.validatePage() is True

    def test_records_page_graph_when_non_none(
        self, page, fresh_state, monkeypatch,
    ):
        fresh_state._detected_flag = True
        recorded: list[tuple[Any, str]] = []
        sentinel = Graph()
        monkeypatch.setattr(page, "_save_params", lambda: None)
        monkeypatch.setattr(page, "_build_page_graph", lambda: sentinel)
        monkeypatch.setattr(
            page, "_record_page_graph",
            lambda g, page_key: recorded.append((g, page_key)),
        )
        page.validatePage()
        assert recorded == [(sentinel, "pulse_detection")]

    def test_skips_record_when_graph_none(
        self, page, fresh_state, monkeypatch,
    ):
        fresh_state._detected_flag = True
        recorded: list = []
        monkeypatch.setattr(page, "_save_params", lambda: None)
        monkeypatch.setattr(page, "_build_page_graph", lambda: None)
        monkeypatch.setattr(
            page, "_record_page_graph",
            lambda g, page_key: recorded.append((g, page_key)),
        )
        page.validatePage()
        assert recorded == []

    def test_does_not_save_when_blocking(
        self, page, fresh_state, monkeypatch,
    ):
        fresh_state._detected_flag = False
        save_calls: list = []
        monkeypatch.setattr(page, "show_warning", lambda *a: None)
        monkeypatch.setattr(page, "_save_params",
                            lambda: save_calls.append(None))
        page.validatePage()
        assert save_calls == []


# ============================================================================
# _build_page_graph
# ============================================================================

class TestBuildPageGraph:

    def test_returns_none_on_writer_error(self, page, monkeypatch):
        # _instance_writer attr access raises -> try/except catches.
        def _raising_writer(self):
            raise RuntimeError("synthetic failure")

        monkeypatch.setattr(
            page.__class__, "_instance_writer",
            property(_raising_writer),
        )
        # Should return None even with form data present.
        page.state.detection_form_data = {"incident": {"foo": "bar"}}
        assert page._build_page_graph() is None

    def test_returns_graph_when_empty_form_data(self, page, monkeypatch):
        # Empty form data still produces a graph (just no instances added).
        stub_writer = SimpleNamespace(
            ns_manager=page.ontology_manager.namespace_manager,
            create_single_instance=lambda *args, **kw: None,
        )
        monkeypatch.setattr(
            page.__class__, "_instance_writer",
            property(lambda self: stub_writer),
        )
        page.state.detection_form_data = {}
        graph = page._build_page_graph()
        assert graph is not None
        # Pulse types skip when their form data is empty/missing.
        assert len(graph) == 0


# ============================================================================
# SPARQL helpers
# ============================================================================

class TestGetPolarityValue:

    def test_none_returns_compressive(self, page):
        assert page._get_polarity_value(None) == "compressive"

    def test_empty_returns_compressive(self, page):
        assert page._get_polarity_value("") == "compressive"

    def test_returns_resolved_value(self, page, monkeypatch):
        stub = SimpleNamespace(
            execute_query=lambda q, bindings: [{"value": "tensile"}],
        )
        monkeypatch.setattr(page.ontology_manager, "sparql_executor", stub)
        assert page._get_polarity_value("dyn:Polarity_Tensile") == "tensile"

    def test_empty_results_falls_back(self, page, monkeypatch):
        stub = SimpleNamespace(execute_query=lambda q, bindings: [])
        monkeypatch.setattr(page.ontology_manager, "sparql_executor", stub)
        assert page._get_polarity_value("dyn:Polarity_X") == "compressive"

    def test_sparql_error_falls_back(self, page, monkeypatch):
        def _raises(*_args, **_kw):
            raise RuntimeError("synthetic SPARQL failure")

        stub = SimpleNamespace(execute_query=_raises)
        monkeypatch.setattr(page.ontology_manager, "sparql_executor", stub)
        assert page._get_polarity_value("dyn:Polarity_X") == "compressive"


class TestGetMetricValue:

    def test_none_returns_median(self, page):
        assert page._get_metric_value(None) == "median"

    def test_empty_returns_median(self, page):
        assert page._get_metric_value("") == "median"

    def test_returns_resolved_value(self, page, monkeypatch):
        stub = SimpleNamespace(
            execute_query=lambda q, bindings: [{"value": "peak"}],
        )
        monkeypatch.setattr(page.ontology_manager, "sparql_executor", stub)
        assert page._get_metric_value("dyn:Metric_Peak") == "peak"

    def test_empty_results_falls_back(self, page, monkeypatch):
        stub = SimpleNamespace(execute_query=lambda q, bindings: [])
        monkeypatch.setattr(page.ontology_manager, "sparql_executor", stub)
        assert page._get_metric_value("dyn:Metric_X") == "median"

    def test_sparql_error_falls_back(self, page, monkeypatch):
        def _raises(*_args, **_kw):
            raise RuntimeError("synthetic SPARQL failure")

        stub = SimpleNamespace(execute_query=_raises)
        monkeypatch.setattr(page.ontology_manager, "sparql_executor", stub)
        assert page._get_metric_value("dyn:Metric_X") == "median"


class TestFindPolarityUri:

    def test_returns_uri_on_hit(self, page, monkeypatch):
        stub = SimpleNamespace(
            execute_query=lambda q, bindings: [
                {"individual": "https://dynamat.utep.edu/ontology#Polarity_Tensile"},
            ],
        )
        monkeypatch.setattr(page.ontology_manager, "sparql_executor", stub)
        result = page._find_polarity_uri("tensile")
        assert result == "https://dynamat.utep.edu/ontology#Polarity_Tensile"

    def test_returns_none_on_empty(self, page, monkeypatch):
        stub = SimpleNamespace(execute_query=lambda q, bindings: [])
        monkeypatch.setattr(page.ontology_manager, "sparql_executor", stub)
        assert page._find_polarity_uri("unknown") is None

    def test_returns_none_on_error(self, page, monkeypatch):
        def _raises(*_args, **_kw):
            raise RuntimeError("synthetic SPARQL failure")

        stub = SimpleNamespace(execute_query=_raises)
        monkeypatch.setattr(page.ontology_manager, "sparql_executor", stub)
        assert page._find_polarity_uri("tensile") is None


class TestFindMetricUri:

    def test_returns_uri_on_hit(self, page, monkeypatch):
        stub = SimpleNamespace(
            execute_query=lambda q, bindings: [
                {"individual": "https://dynamat.utep.edu/ontology#Metric_Peak"},
            ],
        )
        monkeypatch.setattr(page.ontology_manager, "sparql_executor", stub)
        result = page._find_metric_uri("peak")
        assert result == "https://dynamat.utep.edu/ontology#Metric_Peak"

    def test_returns_none_on_empty(self, page, monkeypatch):
        stub = SimpleNamespace(execute_query=lambda q, bindings: [])
        monkeypatch.setattr(page.ontology_manager, "sparql_executor", stub)
        assert page._find_metric_uri("unknown") is None

    def test_returns_none_on_error(self, page, monkeypatch):
        def _raises(*_args, **_kw):
            raise RuntimeError("synthetic SPARQL failure")

        stub = SimpleNamespace(execute_query=_raises)
        monkeypatch.setattr(page.ontology_manager, "sparql_executor", stub)
        assert page._find_metric_uri("peak") is None


# ============================================================================
# _update_result_label
# ============================================================================

class TestUpdateResultLabel:

    def test_window_branch_green(self, page, qtbot):
        # Stub up the result_labels dict (normally built by _setup_ui).
        label = QLabel()
        qtbot.addWidget(label)
        page.result_labels = {"incident": label}
        page._update_result_label("incident", window=(1000, 25000))
        text = label.text()
        assert "1,000" in text
        assert "25,000" in text
        # ~24k points between.
        assert "24,000" in text
        # Green styled.
        assert "green" in label.styleSheet()

    def test_error_branch_red(self, page, qtbot):
        label = QLabel()
        qtbot.addWidget(label)
        page.result_labels = {"incident": label}
        page._update_result_label(
            "incident", window=None, error="No signal data",
        )
        assert "Error" in label.text()
        assert "No signal data" in label.text()
        assert "red" in label.styleSheet()

    def test_not_detected_branch_gray(self, page, qtbot):
        label = QLabel()
        qtbot.addWidget(label)
        page.result_labels = {"incident": label}
        page._update_result_label("incident", window=None)
        assert "Not detected" in label.text()
        assert "gray" in label.styleSheet()

    def test_silent_no_op_when_label_missing(self, page):
        # If result_labels doesn't carry the pulse type, the call
        # returns early without raising.
        page.result_labels = {}
        page._update_result_label("incident", window=(0, 100))
