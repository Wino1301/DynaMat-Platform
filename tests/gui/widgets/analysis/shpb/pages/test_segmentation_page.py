"""Tests for dynamat.gui.widgets.analysis.shpb.pages.segmentation_page.

``SegmentationPage`` is the SHPB wizard's pulse-segmentation page —
runs :meth:`PulseDetector.segment_and_center` on each detected
window and stores the centred segments on ``state.segmented_pulses``.

Heavy UI methods (``_segment_pulses``, ``_update_results_display``,
``_update_plot``, ``_clear_display``) require ``_setup_ui`` to have
built the form widget + plot widget + result labels.  Skipped here
in favor of the pure-logic surface.

Validates that:
- Class contracts: REQUIRES carries both detection-param URIs;
  PROVIDES is ``("dyn:hasSegmentationParams",)``; ``_state_form_field
  == 'segmentation_form_data'``.
- Construction: title / subtitle, ``plot_widget`` is ``None`` until
  ``_setup_ui``, ``form_builder`` is a ``CustomizableFormBuilder``,
  ``_form_widget`` is ``None``.
- ``_active_pulse_types`` returns 2 entries (incident +
  transmitted) when ``state.is_elastic is True``; returns 3
  entries (+ reflected) otherwise.
- ``validatePage`` blocks navigation (returns False + warns) when
  ``state.has_segmented_pulses()`` is False.
- ``validatePage`` returns True + calls ``_save_params`` +
  ``_record_page_graph`` when segmented.
- ``validatePage`` skips ``_record_page_graph`` when
  ``_build_page_graph`` returns None.
- ``_build_page_graph`` returns None when
  ``state.segmentation_form_data`` is empty.
- ``_build_page_graph`` delegates to
  ``_build_graph_from_form_data`` when form data is populated.
- ``_build_page_graph`` returns None on builder error (try/except
  contract).
- ``_resolve_polarity`` returns ``"compressive"`` default when the
  URI is None / empty.
- ``_resolve_polarity`` returns the SPARQL-resolved value when the
  ontology has it.
- ``_resolve_polarity`` falls back to ``"compressive"`` on SPARQL
  failure.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from decimal import Decimal

import pytest
from rdflib import Graph

from dynamat.gui.builders.customizable_form_builder import (
    CustomizableFormBuilder,
)
from dynamat.gui.widgets.analysis.shpb.constants import DYN_NS
from dynamat.gui.widgets.analysis.shpb.pages.segmentation_page import (
    SegmentationPage,
)


@pytest.fixture
def fresh_state():
    """Stub SHPB analysis state with the attrs SegmentationPage reads."""
    s = SimpleNamespace(
        is_elastic=False,
        segmentation_form_data={},
        segmented_pulses={},
        centering_shifts={},
        detection_form_data={},
        pulse_windows={},
        sampling_interval=1.0,
    )
    # has_segmented_pulses() is consulted by validatePage.
    s._segmented_flag = False
    s.has_segmented_pulses = lambda: s._segmented_flag
    return s


@pytest.fixture
def page(qtbot, fresh_state, ontology_manager):
    p = SegmentationPage(state=fresh_state, ontology_manager=ontology_manager)
    qtbot.addWidget(p)
    return p


# ============================================================================
# _segment_pulses: the centring shift reported is the one applied
# ============================================================================

class TestSegmentPulsesCentringShift:
    """``state.centering_shifts`` holds the detector's real centring move.

    The page recomputed the shift from the *centred* segment, where the
    energy centroid already sits at the middle, so it always reported ~0.
    """

    def test_reports_the_applied_shift(self, page, fresh_state, monkeypatch):
        import numpy as np

        from dynamat.mechanical.shpb.core.pulse_windows import PulseDetector

        sig = np.zeros(6000)
        sig[2600:3000] = -1.0                       # energy late in its window
        fresh_state.get_raw_signal = lambda _key: sig
        fresh_state.pulse_windows = {"incident": (2000, 2400), "transmitted": (2000, 2400),
                                     "reflected": (2000, 2400)}
        page._setup_ui()
        form = {f"{DYN_NS}hasSegmentPoints": 2000, f"{DYN_NS}hasSegmentThreshold": 0.01}
        monkeypatch.setattr(page.form_builder, "get_form_data", lambda _w, **_k: dict(form))
        monkeypatch.setattr(page, "_resolve_polarity", lambda _u: "compressive")
        monkeypatch.setattr(page, "show_error", lambda *a, **k: None)
        page._segment_pulses()

        expected = PulseDetector(15000, polarity="compressive").segment(
            sig, (2000, 2400), 2000, thresh_ratio=0.01).centering_shift
        assert expected != 0
        assert fresh_state.centering_shifts["incident"] == expected

    def test_pulse_points_read_from_a_measurement_field(self, page, fresh_state, monkeypatch):
        """``dyn:hasPulsePoints`` is a unitless measurement (a QV dict in the form data) since 2026-10-19."""
        import numpy as np

        from dynamat.gui.widgets.analysis.shpb.pages import segmentation_page as seg_mod

        seen = []
        real = seg_mod.PulseDetector

        def detector(pulse_points, polarity):
            seen.append(pulse_points)
            return real(pulse_points, polarity=polarity)

        sig = np.zeros(6000)
        sig[2600:3000] = -1.0
        fresh_state.get_raw_signal = lambda _key: sig
        fresh_state.pulse_windows = {p: (2000, 2400) for p in ("incident", "transmitted", "reflected")}
        fresh_state.segment_raw_starts = {}
        fresh_state.detection_form_data = {p: {f"{DYN_NS}hasPulsePoints": {"value": 14200.0, "unit": "x"}}
                                           for p in ("incident", "transmitted", "reflected")}
        page._setup_ui()
        form = {f"{DYN_NS}hasSegmentPoints": 2000, f"{DYN_NS}hasSegmentThreshold": 0.01}
        monkeypatch.setattr(page.form_builder, "get_form_data", lambda _w, **_k: dict(form))
        monkeypatch.setattr(page, "_resolve_polarity", lambda _u: "compressive")
        monkeypatch.setattr(page, "show_error", lambda *a, **k: pytest.fail(f"{a}"))
        monkeypatch.setattr(seg_mod, "PulseDetector", detector)
        page._segment_pulses()
        assert seen == [14200, 14200, 14200]


# ============================================================================
# Class contracts
# ============================================================================

class TestClassContracts:

    def test_requires(self):
        assert set(SegmentationPage.REQUIRES) == {
            "dyn:hasIncidentDetectionParams",
            "dyn:hasTransmittedDetectionParams",
        }

    def test_provides(self):
        assert SegmentationPage.PROVIDES == ("dyn:hasSegmentationParams",)

    def test_state_form_field(self):
        assert SegmentationPage._state_form_field == "segmentation_form_data"


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_title(self, page):
        assert page.title() == "Segment Pulses"

    def test_subtitle_non_empty(self, page):
        assert page.subTitle().strip() != ""

    def test_plot_widget_starts_none(self, page):
        assert page.plot_widget is None

    def test_form_builder_built(self, page):
        assert isinstance(page.form_builder, CustomizableFormBuilder)

    def test_form_widget_not_yet_built(self, page):
        assert page._form_widget is None


# ============================================================================
# _active_pulse_types
# ============================================================================

class TestActivePulseTypes:
    """Branches on state.is_elastic — 2 pulse types in elastic, 3 in normal."""

    def test_elastic_mode_two_pulse_types(self, page, fresh_state):
        fresh_state.is_elastic = True
        assert page._active_pulse_types == ["incident", "transmitted"]

    def test_normal_mode_three_pulse_types(self, page, fresh_state):
        fresh_state.is_elastic = False
        assert page._active_pulse_types == [
            "incident", "transmitted", "reflected",
        ]

    def test_mode_change_on_the_built_page(self, page, fresh_state):
        """The UI is built once; a page built elastic had no reflected shift label (KeyError)."""
        import numpy as np

        fresh_state.is_elastic = True
        page._setup_ui()
        fresh_state.is_elastic = False
        fresh_state.segmented_pulses = {p: np.ones(4) for p in ("incident", "transmitted", "reflected")}
        fresh_state.centering_shifts = {"incident": 1, "transmitted": 2, "reflected": 3}
        page._update_results_display()
        assert page.shift_labels["reflected"].text() == "+3 pts"

        fresh_state.is_elastic = True
        page._clear_display()
        assert page.shift_labels["reflected"].text() == "--"
        assert page.result_labels["reflected"].text() == "Not segmented"


# ============================================================================
# validatePage
# ============================================================================

class TestValidatePage:

    def test_blocks_when_not_segmented(self, page, fresh_state, monkeypatch):
        fresh_state._segmented_flag = False
        warned: list[tuple[str, str]] = []
        monkeypatch.setattr(
            page, "show_warning",
            lambda title, msg: warned.append((title, msg)),
        )
        result = page.validatePage()
        assert result is False
        assert len(warned) == 1
        # Warning title mentions "Segmentation".
        assert "Segmentation" in warned[0][0]

    def test_passes_when_segmented(self, page, fresh_state, monkeypatch):
        fresh_state._segmented_flag = True
        monkeypatch.setattr(page, "_save_params", lambda: None)
        monkeypatch.setattr(page, "_build_page_graph", lambda: None)
        monkeypatch.setattr(
            page, "_record_page_graph", lambda g, page_key: None,
        )
        assert page.validatePage() is True

    def test_records_page_graph_when_non_none(
        self, page, fresh_state, monkeypatch,
    ):
        fresh_state._segmented_flag = True
        recorded: list[tuple[Any, str]] = []
        sentinel = Graph()
        monkeypatch.setattr(page, "_save_params", lambda: None)
        monkeypatch.setattr(page, "_build_page_graph", lambda: sentinel)
        monkeypatch.setattr(
            page, "_record_page_graph",
            lambda g, page_key: recorded.append((g, page_key)),
        )
        page.validatePage()
        assert len(recorded) == 1
        assert recorded[0] == (sentinel, "segmentation")

    def test_skips_record_when_graph_none(
        self, page, fresh_state, monkeypatch,
    ):
        fresh_state._segmented_flag = True
        recorded: list = []
        monkeypatch.setattr(page, "_save_params", lambda: None)
        monkeypatch.setattr(page, "_build_page_graph", lambda: None)
        monkeypatch.setattr(
            page, "_record_page_graph",
            lambda g, page_key: recorded.append((g, page_key)),
        )
        page.validatePage()
        assert recorded == []

    def test_calls_save_params_when_segmented(
        self, page, fresh_state, monkeypatch,
    ):
        fresh_state._segmented_flag = True
        save_calls: list = []
        monkeypatch.setattr(page, "_save_params",
                            lambda: save_calls.append(None))
        monkeypatch.setattr(page, "_build_page_graph", lambda: None)
        monkeypatch.setattr(page, "_record_page_graph",
                            lambda g, page_key: None)
        page.validatePage()
        assert len(save_calls) == 1

    def test_does_not_call_save_params_when_blocking(
        self, page, fresh_state, monkeypatch,
    ):
        # When segmentation not done, validatePage returns False
        # WITHOUT calling _save_params.
        fresh_state._segmented_flag = False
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

    def test_returns_none_when_form_data_empty(self, page, fresh_state):
        fresh_state.segmentation_form_data = {}
        assert page._build_page_graph() is None

    def test_delegates_to_the_headless_writer(self, page, fresh_state, monkeypatch):
        """The page graph is ``record_writer.segmentation_graph`` (the segment length's operator value pair)."""
        from dynamat.gui.widgets.analysis.shpb.pages import segmentation_page as seg_mod

        fresh_state.segmentation_form_data = {
            f"{DYN_NS}hasSegmentPoints": 25000,
            f"{DYN_NS}hasSegmentThreshold": 0.01,
        }
        calls: list[tuple] = []
        sentinel = Graph()

        def _stub(state, *, writer, ontology_manager):
            calls.append((state, writer, ontology_manager))
            return sentinel

        monkeypatch.setattr(seg_mod, "segmentation_graph", _stub)
        result = page._build_page_graph()
        assert result is sentinel
        assert calls == [(fresh_state, page._instance_writer, page.ontology_manager)]

    def test_returns_none_on_builder_error(
        self, page, fresh_state, monkeypatch,
    ):
        from dynamat.gui.widgets.analysis.shpb.pages import segmentation_page as seg_mod

        fresh_state.segmentation_form_data = {
            f"{DYN_NS}hasSegmentPoints": 25000,
        }

        def _raises(*_args, **_kwargs):
            raise RuntimeError("synthetic failure")

        monkeypatch.setattr(seg_mod, "segmentation_graph", _raises)
        # try/except contract returns None instead of bubbling the error.
        assert page._build_page_graph() is None


# ============================================================================
# _resolve_polarity
# ============================================================================

class TestResolvePolarity:

    def test_none_uri_returns_compressive_default(self, page):
        assert page._resolve_polarity(None) == "compressive"

    def test_empty_string_returns_compressive_default(self, page):
        assert page._resolve_polarity("") == "compressive"

    def test_sparql_lookup_returns_resolved_value(self, page, monkeypatch):
        # Stub the SPARQL executor to return a single binding.
        stub_executor = SimpleNamespace(
            execute_query=lambda query, bindings: [{"value": "tensile"}],
        )
        monkeypatch.setattr(
            page.ontology_manager, "sparql_executor", stub_executor,
        )
        assert page._resolve_polarity("dyn:Polarity_Tensile") == "tensile"

    def test_empty_result_falls_back_to_compressive(self, page, monkeypatch):
        stub_executor = SimpleNamespace(
            execute_query=lambda query, bindings: [],
        )
        monkeypatch.setattr(
            page.ontology_manager, "sparql_executor", stub_executor,
        )
        assert page._resolve_polarity("dyn:Polarity_Unknown") == "compressive"

    def test_sparql_error_falls_back_to_compressive(self, page, monkeypatch):
        def _raises(*_args, **_kwargs):
            raise RuntimeError("synthetic SPARQL failure")

        stub_executor = SimpleNamespace(execute_query=_raises)
        monkeypatch.setattr(
            page.ontology_manager, "sparql_executor", stub_executor,
        )
        assert page._resolve_polarity("dyn:Polarity_X") == "compressive"


# ============================================================================
# Sign tolerance + parameter restore
# ============================================================================

class TestGetSignTolerance:

    def test_absent_falls_back_to_strict_floor(self, page, monkeypatch):
        monkeypatch.setattr(
            page.form_builder, "get_form_data", lambda _w, **_k: {}
        )
        assert page._get_sign_tolerance() == 0.0

    def test_explicit_none_falls_back_to_strict_floor(self, page, monkeypatch):
        monkeypatch.setattr(
            page.form_builder, "get_form_data",
            lambda _w, **_k: {f"{DYN_NS}hasSegmentSignTolerance": None},
        )
        assert page._get_sign_tolerance() == 0.0

    def test_reads_value_from_form(self, page, monkeypatch):
        monkeypatch.setattr(
            page.form_builder, "get_form_data",
            lambda _w, **_k: {f"{DYN_NS}hasSegmentSignTolerance": 0.05},
        )
        assert page._get_sign_tolerance() == pytest.approx(0.05)

    def test_coerces_decimal_to_float(self, page, monkeypatch):
        # The ontology default arrives as Decimal; it is multiplied
        # against a numpy float downstream, which raises on Decimal.
        monkeypatch.setattr(
            page.form_builder, "get_form_data",
            lambda _w, **_k: {f"{DYN_NS}hasSegmentSignTolerance": Decimal("0.02")},
        )
        value = page._get_sign_tolerance()
        assert isinstance(value, float)
        assert value == pytest.approx(0.02)


class TestOnPageReadyRestoresParams:

    def test_restores_params(self, page, monkeypatch):
        # The loader populating segmentation_form_data is useless if the
        # form never reads it back.
        called: list[bool] = []
        monkeypatch.setattr(page, "_restore_params", lambda: called.append(True))
        page._on_page_ready()
        assert called == [True]
