"""Tests for dynamat.gui.widgets.analysis.shpb.pages.alignment_page.

``AlignmentPage`` is the SHPB wizard's pulse-alignment page — runs
:class:`PulseAligner` to find the shift values that maximise stress
equilibrium across a weighted FBC / CCC / SRCV / NRMSE objective.

The heavy ``_run_alignment`` path (constructs PulseAligner +
captures scipy ``disp`` output via a stdout redirect + populates
form widgets with results) requires the full ``_setup_ui`` chain
to have built form_widget + log_display + plot tabs.  Skipped
here.  The pure-logic surface is exercised below.

Validates that:
- Class contracts: REQUIRES carries the segmentation + bar URIs;
  PROVIDES is ``("dyn:hasAlignmentParams",)``; ``_state_form_field
  == 'alignment_form_data'``.
- Construction: title, subtitle, ``aligner`` / ``plot_tabs`` /
  ``log_display`` / ``_form_widget`` all start as ``None``;
  ``form_builder`` is a ``CustomizableFormBuilder``.
- ``_TextWidgetLogHandler.emit`` appends a formatted record line
  to the wrapped widget; ``handleError`` is used on widget
  failures (no crash).
- ``validatePage`` blocks (returns False + warns) when
  ``state.has_aligned_pulses()`` is False.
- ``validatePage`` returns True + calls ``_save_params`` +
  ``_record_page_graph`` with ``page_key='alignment'`` when
  aligned + builder returns non-None.
- ``validatePage`` skips ``_record_page_graph`` when builder is
  None.
- ``_build_page_graph`` returns None when
  ``state.alignment_form_data`` is empty.
- ``_build_page_graph`` delegates to the headless writer's
  ``record_writer.alignment_graph`` (inputs, box, search, results);
  returns None on builder error.
- ``_save_params`` (overridden on this page) merges the current
  form widget values with the values the form does not hold (the box
  and region the last run searched).
- The search box: two corridor widgets (signed whole samples; the
  reflected one hidden on an elastic test); a new analysis opens on
  ``pipeline.automatic_search_box`` (the CLI's rule); run untouched it
  widens and records its region, edited (or typed) it is ``given`` and
  not widened; pinned boxes record ``User`` shifts and no search.
- ``_save_params`` preserves None-valued state keys correctly
  (only non-None state values are merged in).
- ``_append_log`` appends when ``log_display`` is set; no-ops
  silently when ``log_display`` is ``None``.
- A loaded record's re-run (``state.loaded_alignment_form_data`` /
  ``state.loaded_shift_search``) is the replay while its search inputs
  are unchanged: one seeded search on the last pass's box and the chosen
  seed, the stored shifts exactly and the stored record kept (specimen
  and elastic; pinned boxes stay ``"User"``; a legacy record shows and
  replays with its legacy weights on its stored box); a changed box,
  weight or k-linear, or a new analysis, runs the ensemble; the t = 0
  threshold is not a search input.
- ``_restore_log_display`` short-circuits when state empty, no results
  or log_display None; emits each shift with its source, the recorded
  search, and the front-index + scoring-region lines when the incident
  pulse is present.
- The response end (``dyn:hasResponseEndIndex``): the field reads "full
  segment" at 0 and is not stored then; an edit goes to the state; hidden
  on an elastic test; a run in another segment length clears it, moved
  shifts flag it, Next refuses an unusable one; each plot carries one end
  line (and one t = 0 line) however often the end moves.
"""

from __future__ import annotations

import logging
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PyQt6.QtWidgets import QPlainTextEdit
from rdflib import Graph

from dynamat.gui.builders.customizable_form_builder import (
    CustomizableFormBuilder,
)
from dynamat.gui.widgets.analysis.shpb.constants import DYN_NS
from dynamat.gui.widgets.analysis.shpb.pages.alignment_page import (
    AlignmentPage,
    _TextWidgetLogHandler,
)
from dynamat.mechanical.shpb.core.pulse_alignment import (
    DEFAULT_FRONT_THRESHOLD,
    PulseAligner,
)
from dynamat.mechanical.shpb.io import shift_search as SS


def _ramp_incident(n=4000, start=1000, rise=400, plateau=1500):
    """A compressive trapezoid incident (ramp, plateau, ramp)."""
    x = np.zeros(n)
    x[start:start + rise] = np.linspace(0.0, 1.0, rise)
    x[start + rise:start + rise + plateau] = 1.0
    x[start + rise + plateau:start + 2 * rise + plateau] = np.linspace(1.0, 0.0, rise)
    return -x


@pytest.fixture
def fresh_state():
    s = SimpleNamespace(
        is_elastic=False,
        alignment_form_data={},
        aligned_pulses={},
        time_vector=None,
        segmented_pulses={},
        specimen_data={},
        equipment_properties={},
        sampling_interval=1.0,
        loaded_alignment_form_data=None,
        shift_search=None,
        loaded_shift_search=None,
        segment_raw_starts={},
    )
    s._aligned_flag = False
    s.has_aligned_pulses = lambda: s._aligned_flag
    return s


@pytest.fixture
def page(qtbot, fresh_state, ontology_manager):
    p = AlignmentPage(state=fresh_state, ontology_manager=ontology_manager)
    qtbot.addWidget(p)
    return p


# ============================================================================
# Class contracts
# ============================================================================

class TestClassContracts:

    def test_requires(self):
        assert set(AlignmentPage.REQUIRES) == {
            "dyn:hasSegmentationParams",
            "dyn:hasIncidentBar",
            "dyn:hasTransmissionBar",
        }

    def test_provides(self):
        assert AlignmentPage.PROVIDES == ("dyn:hasAlignmentParams",)

    def test_state_form_field(self):
        assert AlignmentPage._state_form_field == "alignment_form_data"


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_title(self, page):
        assert page.title() == "Align Pulses"

    def test_subtitle_non_empty(self, page):
        assert page.subTitle().strip() != ""

    def test_plot_tabs_starts_none(self, page):
        assert page.plot_tabs is None

    def test_log_display_starts_none(self, page):
        assert page.log_display is None

    def test_form_widget_starts_none(self, page):
        assert page._form_widget is None

    def test_form_builder_built(self, page):
        assert isinstance(page.form_builder, CustomizableFormBuilder)


# ============================================================================
# _TextWidgetLogHandler
# ============================================================================

class TestTextWidgetLogHandler:

    def test_emit_appends_formatted_line(self, qtbot):
        w = QPlainTextEdit()
        qtbot.addWidget(w)
        handler = _TextWidgetLogHandler(w)
        record = logging.LogRecord(
            name="test", level=logging.WARNING, pathname="", lineno=0,
            msg="something happened", args=(), exc_info=None,
        )
        handler.emit(record)
        text = w.toPlainText()
        # Formatter is "%(levelname)s: %(message)s"
        assert text == "WARNING: something happened"

    def test_emit_multiple_records_concatenated(self, qtbot):
        w = QPlainTextEdit()
        qtbot.addWidget(w)
        handler = _TextWidgetLogHandler(w)
        for i in range(3):
            handler.emit(logging.LogRecord(
                name="test", level=logging.INFO, pathname="", lineno=0,
                msg=f"msg-{i}", args=(), exc_info=None,
            ))
        text = w.toPlainText()
        assert "msg-0" in text
        assert "msg-1" in text
        assert "msg-2" in text

    def test_emit_handles_widget_errors(self, qtbot, monkeypatch):
        # Synthetic broken widget — handler must call handleError
        # rather than letting the exception escape (logging-handler
        # contract).
        w = QPlainTextEdit()
        qtbot.addWidget(w)

        def _raise(*_args, **_kwargs):
            raise RuntimeError("synthetic widget failure")

        monkeypatch.setattr(w, "appendPlainText", _raise)
        handler = _TextWidgetLogHandler(w)

        handled: list = []
        monkeypatch.setattr(
            handler, "handleError",
            lambda record: handled.append(record),
        )

        record = logging.LogRecord(
            name="t", level=logging.ERROR, pathname="", lineno=0,
            msg="x", args=(), exc_info=None,
        )
        handler.emit(record)  # Must not raise.
        assert len(handled) == 1


# ============================================================================
# validatePage
# ============================================================================

class TestValidatePage:

    def test_blocks_when_not_aligned(self, page, fresh_state, monkeypatch):
        fresh_state._aligned_flag = False
        warned: list[tuple[str, str]] = []
        monkeypatch.setattr(
            page, "show_warning",
            lambda title, msg: warned.append((title, msg)),
        )
        assert page.validatePage() is False
        assert len(warned) == 1
        assert "Alignment" in warned[0][0]

    def test_passes_when_aligned(self, page, fresh_state, monkeypatch):
        fresh_state._aligned_flag = True
        monkeypatch.setattr(page, "_save_params", lambda: None)
        monkeypatch.setattr(page, "_build_page_graph", lambda: None)
        monkeypatch.setattr(page, "_record_page_graph",
                            lambda g, page_key: None)
        assert page.validatePage() is True

    def test_records_page_graph_when_non_none(
        self, page, fresh_state, monkeypatch,
    ):
        fresh_state._aligned_flag = True
        recorded: list[tuple[Any, str]] = []
        sentinel = Graph()
        monkeypatch.setattr(page, "_save_params", lambda: None)
        monkeypatch.setattr(page, "_build_page_graph", lambda: sentinel)
        monkeypatch.setattr(
            page, "_record_page_graph",
            lambda g, page_key: recorded.append((g, page_key)),
        )
        page.validatePage()
        assert recorded == [(sentinel, "alignment")]

    def test_skips_record_when_graph_none(
        self, page, fresh_state, monkeypatch,
    ):
        fresh_state._aligned_flag = True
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
        fresh_state._aligned_flag = False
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
        fresh_state.alignment_form_data = {}
        assert page._build_page_graph() is None

    def test_delegates_to_the_writers_alignment_graph(self, page, fresh_state, monkeypatch):
        from dynamat.gui.widgets.analysis.shpb.pages import alignment_page as mod

        fresh_state.alignment_form_data = {f"{DYN_NS}hasFBCWeight": 0.5}
        calls: list[tuple] = []
        sentinel = Graph()

        def _stub(state, *, writer, ontology_manager):
            calls.append((state, ontology_manager))
            return sentinel

        monkeypatch.setattr(mod, "alignment_graph", _stub)
        assert page._build_page_graph() is sentinel
        assert calls == [(fresh_state, page.ontology_manager)]

    def test_returns_none_on_builder_error(self, page, fresh_state, monkeypatch):
        from dynamat.gui.widgets.analysis.shpb.pages import alignment_page as mod

        fresh_state.alignment_form_data = {f"{DYN_NS}hasFBCWeight": 0.5}

        def _raises(*_args, **_kwargs):
            raise RuntimeError("synthetic failure")

        monkeypatch.setattr(mod, "alignment_graph", _raises)
        assert page._build_page_graph() is None


# ============================================================================
# _save_params (overridden — merges form values with state-preserved values)
# ============================================================================

class TestSaveParamsOverride:

    def test_merges_form_into_empty_state(self, page, fresh_state, monkeypatch):
        fresh_state.alignment_form_data = {}

        def _form_data(_widget):
            return {f"{DYN_NS}hasFBCWeight": 0.35, f"{DYN_NS}hasCCCWeight": 0.25}

        monkeypatch.setattr(page.form_builder, "get_form_data", _form_data)
        page._save_params()
        assert fresh_state.alignment_form_data[f"{DYN_NS}hasFBCWeight"] == 0.35
        assert fresh_state.alignment_form_data[f"{DYN_NS}hasCCCWeight"] == 0.25

    def test_preserves_the_searched_box_and_region(self, page, fresh_state, monkeypatch):
        # The box and region the last run searched are not form fields;
        # Next keeps them (the record's box is the one its search used).
        box = SS.box_dict(-40, 40)
        fresh_state.alignment_form_data = {SS.TRANSMITTED_SHIFT: box,
                                           SS.SHIFT_SEARCH_REGION: SS.REGION_INDIVIDUALS["given"]}
        monkeypatch.setattr(page.form_builder, "get_form_data", lambda _w: {f"{DYN_NS}hasFBCWeight": 0.5})
        page._save_params()
        assert fresh_state.alignment_form_data[SS.TRANSMITTED_SHIFT] == box
        assert fresh_state.alignment_form_data[SS.SHIFT_SEARCH_REGION] == SS.REGION_INDIVIDUALS["given"]
        assert fresh_state.alignment_form_data[f"{DYN_NS}hasFBCWeight"] == 0.5

    def test_form_value_wins_over_state_value(self, page, fresh_state, monkeypatch):
        fresh_state.alignment_form_data = {f"{DYN_NS}hasFBCWeight": 0.10}
        monkeypatch.setattr(page.form_builder, "get_form_data", lambda _w: {f"{DYN_NS}hasFBCWeight": 0.99})
        page._save_params()
        assert fresh_state.alignment_form_data[f"{DYN_NS}hasFBCWeight"] == 0.99

    def test_none_state_value_dropped(self, page, fresh_state, monkeypatch):
        fresh_state.alignment_form_data = {SS.REFLECTED_SHIFT: None, SS.TRANSMITTED_SHIFT: SS.box_dict(0, 5)}
        monkeypatch.setattr(page.form_builder, "get_form_data", lambda _w: {f"{DYN_NS}hasFBCWeight": 0.5})
        page._save_params()
        assert SS.REFLECTED_SHIFT not in fresh_state.alignment_form_data
        assert SS.TRANSMITTED_SHIFT in fresh_state.alignment_form_data


# ============================================================================
# _append_log
# ============================================================================

class TestAppendLog:

    def test_no_op_when_log_display_none(self, page):
        assert page.log_display is None
        page._append_log("hello")

    def test_appends_when_log_display_set(self, page, qtbot):
        page.log_display = QPlainTextEdit()
        qtbot.addWidget(page.log_display)
        page._append_log("hello")
        page._append_log("world")
        text = page.log_display.toPlainText()
        assert "hello" in text
        assert "world" in text


# ============================================================================
# _restore_log_display (from state.shift_search)
# ============================================================================

class TestRestoreLogDisplay:

    @staticmethod
    def _record(**kw):
        return SS.ShiftSearch(12, -3, "Computed", "User", **kw)

    def test_short_circuits_when_state_empty(self, page, fresh_state, qtbot):
        fresh_state.alignment_form_data = {}
        fresh_state.shift_search = self._record()
        page.log_display = QPlainTextEdit()
        qtbot.addWidget(page.log_display)
        page.log_display.setPlainText("initial-text")
        page._restore_log_display()
        assert page.log_display.toPlainText() == "initial-text"

    def test_short_circuits_without_results(self, page, fresh_state, qtbot):
        fresh_state.alignment_form_data = {f"{DYN_NS}hasKLinear": 0.35}
        fresh_state.shift_search = None
        page.log_display = QPlainTextEdit()
        qtbot.addWidget(page.log_display)
        page.log_display.setPlainText("untouched")
        page._restore_log_display()
        assert page.log_display.toPlainText() == "untouched"

    def test_short_circuits_when_log_display_none(self, page, fresh_state):
        fresh_state.alignment_form_data = {f"{DYN_NS}hasKLinear": 0.35}
        fresh_state.shift_search = self._record()
        page.log_display = None
        page._restore_log_display()

    def test_writes_summary_with_each_shifts_source(self, page, fresh_state, qtbot):
        fresh_state.alignment_form_data = {f"{DYN_NS}hasKLinear": 0.35}
        fresh_state.shift_search = self._record(method="SeededDEEnsemble", seed=8)
        page.log_display = QPlainTextEdit()
        qtbot.addWidget(page.log_display)
        page._restore_log_display()
        text = page.log_display.toPlainText()
        assert "Previous Alignment Results" in text
        assert "+12 samples (Computed)" in text and "-3 samples (User)" in text
        assert "SeededDEEnsemble, chosen seed 8" in text

    def test_appends_front_index_and_scoring_region_when_present(self, page, fresh_state, qtbot):
        fresh_state.alignment_form_data = {f"{DYN_NS}hasKLinear": 0.35}
        fresh_state.shift_search = self._record(front_index=1000)
        fresh_state.aligned_pulses = {"incident": _ramp_incident()}
        page.log_display = QPlainTextEdit()
        qtbot.addWidget(page.log_display)
        page._restore_log_display()
        text = page.log_display.toPlainText()
        assert "Front index:" in text
        start, end = PulseAligner.scoring_region(fresh_state.aligned_pulses["incident"], 0.35)
        assert f"Scoring region:    [{start}, {end}]" in text

    def test_skips_front_index_lines_when_incident_missing(self, page, fresh_state, qtbot):
        fresh_state.alignment_form_data = {f"{DYN_NS}hasKLinear": 0.35}
        fresh_state.shift_search = self._record(front_index=1000)
        fresh_state.aligned_pulses = {}
        page.log_display = QPlainTextEdit()
        qtbot.addWidget(page.log_display)
        page._restore_log_display()
        text = page.log_display.toPlainText()
        assert "+12" in text
        assert "Front index:" not in text


# ============================================================================
# The search box widgets and the automatic box
# ============================================================================

class TestSearchBox:
    """The requested box: two corridor widgets; a new analysis opens on the CLI's automatic box."""

    def test_show_box_sets_the_widgets_and_hides_reflected_on_elastic(self, page, fresh_state):
        page._setup_ui()
        page._show_box({SS.TRANSMITTED_SHIFT: SS.box_dict(-9999, 37), SS.REFLECTED_SHIFT: SS.box_dict(-30, -2),
                        SS.SHIFT_SEARCH_REGION: SS.REGION_INDIVIDUALS["toe"]})
        assert page._widget_box("transmitted") == (-9999, 37)       # signed, whole samples
        assert page._widget_box("reflected") == (-30, -2)
        assert page._region_label.text() == "Region: toe"
        fresh_state.is_elastic = True
        page._show_box({})
        assert page._box_widgets["reflected"].isHidden()

    def test_a_new_analysis_opens_on_the_automatic_box(self, page, fresh_state, monkeypatch):
        from dynamat.gui.widgets.analysis.shpb.pages import alignment_page as mod

        page._setup_ui()
        seen = []
        monkeypatch.setattr(mod, "automatic_search_box",
                            lambda state, om: seen.append(om) or ("geometric", (100, 300), (-500, -200), None))
        page._propose_box()
        assert seen == [page.ontology_manager]
        assert page._proposed_box == ((100, 300), (-500, -200)) and page._proposed_region == "geometric"
        assert page._widget_box("transmitted") == (100, 300) and page._widget_box("reflected") == (-500, -200)
        assert page._region_label.text() == "Region: geometric"

    def test_a_stored_box_is_not_replaced(self, page, fresh_state, monkeypatch):
        from dynamat.gui.widgets.analysis.shpb.pages import alignment_page as mod

        page._setup_ui()
        fresh_state.alignment_form_data = {SS.TRANSMITTED_SHIFT: SS.box_dict(1, 2)}
        monkeypatch.setattr(mod, "automatic_search_box", lambda *a: pytest.fail("proposed over a stored box"))
        page._propose_box()
        assert page._proposed_box is None

    def test_no_automatic_box_asks_the_operator(self, page, fresh_state, monkeypatch):
        from dynamat.gui.widgets.analysis.shpb.pages import alignment_page as mod

        page._setup_ui()
        monkeypatch.setattr(mod, "automatic_search_box", lambda state, om: None)
        page._propose_box()
        assert page._proposed_box is None and "type one" in page._region_label.text()


class TestRunAlignmentSeedAndSource:
    """The page runs the platform's one execution, ``pipeline.align_shifts``.

    The search (``pipeline.search_shifts``, which ``align_shifts`` calls)
    is stubbed in most tests: it records what it is given and records
    what the real one records (``state.shift_search``);
    ``test_the_real_search_replays_from_what_the_record_keeps`` runs it.
    """

    CHOSEN_SEED = 8
    REPLAY_T, REPLAY_R = (2, 12), (-14, -2)

    def _pulses(self, fresh_state):
        inc = _ramp_incident()
        fresh_state.segmented_pulses = {"incident": inc, "transmitted": 0.5 * inc,
                                        "reflected": -0.5 * inc}
        fresh_state.equipment_properties = {"incident_bar": {"wave_speed": 4953.3}}
        fresh_state.specimen_data = {f"{DYN_NS}hasOriginalHeight": 6.5}
        fresh_state.get_segmentation_param = lambda _name: 4000
        fresh_state.segmentation_form_data = {f"{DYN_NS}hasSegmentPoints": 4000}
        fresh_state.get_alignment_param = lambda name: fresh_state.alignment_form_data.get(f"{DYN_NS}{name}")

    def _run(self, page, fresh_state, monkeypatch, form, box=((0, 20), (-20, 0)), asks=(), proposed=None,
             typed_end=None):
        from dynamat.mechanical.shpb import pipeline
        from dynamat.mechanical.shpb.core.pulse_alignment import EnsembleAlignment, SearchPass

        self._pulses(fresh_state)
        calls = {}

        def _search(state, *, bounds_t, bounds_r, seed, dt_ms=None, ensemble=True, widen=False):
            calls.update(bounds_t=bounds_t, bounds_r=bounds_r, seed=seed, dt_ms=dt_ms,
                         ensemble=ensemble, widen=widen, form=dict(state.alignment_form_data))
            pinned = bounds_t[0] == bounds_t[1] and bounds_r[0] == bounds_r[1]
            box_t, box_r = (bounds_t, bounds_r) if pinned else (self.REPLAY_T, self.REPLAY_R)
            chosen = seed if pinned else self.CHOSEN_SEED
            shifts = (bounds_t[0], bounds_r[0]) if pinned else (7, -4)
            # every real alignment ends here: the aligned pulses, the segment
            # length aligned and the response-end guard
            seg = state.segmented_pulses
            pipeline._finish_alignment(state, seg["incident"], seg["transmitted"], seg["reflected"], 1e-3)
            first = SearchPass(tuple(bounds_t), tuple(bounds_r), (seed,), (shifts,))
            last = SearchPass(tuple(box_t), tuple(box_r), (chosen,), (shifts,))
            result = EnsembleAlignment(*shifts, chosen, tuple(box_t), tuple(box_r),
                                       (first,) if pinned else (first, last), asks=tuple(asks))
            state.shift_search = SS.from_ensemble(result, ensemble=ensemble, fitness=0.9, front_index=1000,
                                                  is_elastic=state.is_elastic)
            return result

        monkeypatch.setattr(pipeline, "search_shifts", _search)
        page._setup_ui()
        if proposed is not None:
            page._proposed_box, page._proposed_region = proposed
        page._show_box({SS.TRANSMITTED_SHIFT: SS.box_dict(*box[0]), SS.REFLECTED_SHIFT: SS.box_dict(*box[1])})
        if typed_end is not None:                       # the operator types the end before the run
            page._end_spin.setValue(typed_end)
        monkeypatch.setattr(page.form_builder, "get_form_data", lambda _w: dict(form))
        monkeypatch.setattr(page, "show_error", lambda *a, **k: None)
        page._run_alignment()
        return calls

    def test_the_operators_box_goes_to_the_ensemble_as_given(self, page, fresh_state, monkeypatch):
        calls = self._run(page, fresh_state, monkeypatch, {})
        assert (calls["bounds_t"], calls["bounds_r"], calls["seed"]) == ((0, 20), (-20, 0), 1)
        assert calls["ensemble"] is True and calls["widen"] is False     # the operator's box, not widened
        assert calls["dt_ms"] == pytest.approx(1e-3)
        stored = fresh_state.alignment_form_data
        assert SS.box_of(stored, "transmitted") == (0, 20) and SS.box_of(stored, "reflected") == (-20, 0)
        assert stored[SS.SHIFT_SEARCH_REGION] == SS.REGION_INDIVIDUALS["given"]
        assert stored[f"{DYN_NS}hasCenteredSegmentPoints"] == 4000
        record = fresh_state.shift_search
        assert record.shifts == (7, -4) and record.seed == self.CHOSEN_SEED
        assert record.passes[-1].bounds_t == self.REPLAY_T and record.method == "SeededDEEnsemble"
        assert not any(k.endswith(("ShiftValue", "SearchMin", "SearchMax", "AlignmentSeed", "ShiftSource"))
                       for k in stored)

    def test_a_stale_segment_length_never_overrides_the_aligned_one(self, page, fresh_state, monkeypatch):
        """The Ti defect (2026-12-10): a form value of dyn:hasCenteredSegmentPoints is not stored."""
        self._run(page, fresh_state, monkeypatch, {f"{DYN_NS}hasCenteredSegmentPoints": 25000})
        assert fresh_state.alignment_form_data[f"{DYN_NS}hasCenteredSegmentPoints"] == 4000
        page._save_params()
        assert fresh_state.alignment_form_data[f"{DYN_NS}hasCenteredSegmentPoints"] == 4000

    def test_an_end_set_in_another_segment_length_is_cleared_and_told(self, page, fresh_state, monkeypatch):
        statuses = []
        monkeypatch.setattr(page, "set_status", lambda text, is_error=False: statuses.append(text))
        fresh_state.alignment_form_data = {f"{DYN_NS}hasCenteredSegmentPoints": 25000}
        self._run(page, fresh_state, monkeypatch, {f"{DYN_NS}hasResponseEndIndex": 3000})
        assert f"{DYN_NS}hasResponseEndIndex" not in fresh_state.alignment_form_data
        assert page._end_spin.value() == 0
        assert any("another segment length" in s for s in statuses)

    def test_an_end_typed_on_a_loaded_record_with_a_stale_length_is_kept(self, page, fresh_state, monkeypatch):
        """Ti Grade 5 0015-0026 store 15000 beside a 25000-point segment: an end typed now is set in this segment."""
        fresh_state.alignment_form_data = {f"{DYN_NS}hasCenteredSegmentPoints": 25000}   # stale, not this length
        self._run(page, fresh_state, monkeypatch, {f"{DYN_NS}hasResponseEndIndex": 3000}, typed_end=3000)
        assert fresh_state.alignment_form_data[f"{DYN_NS}hasResponseEndIndex"] == 3000
        assert page._end_spin.value() == 3000

    def test_shifts_moved_under_an_end_are_flagged(self, page, fresh_state, monkeypatch):
        statuses = []
        monkeypatch.setattr(page, "set_status", lambda text, is_error=False: statuses.append(text))
        fresh_state.alignment_form_data = {f"{DYN_NS}hasCenteredSegmentPoints": 4000}
        page._end_shifts = (1, 1)                         # the shifts the end was set with
        self._run(page, fresh_state, monkeypatch, {f"{DYN_NS}hasResponseEndIndex": 3000})
        assert fresh_state.alignment_form_data[f"{DYN_NS}hasResponseEndIndex"] == 3000
        assert any("shifts changed" in s for s in statuses)

    def test_next_refuses_an_end_before_t0(self, page, fresh_state, monkeypatch):
        warnings = []
        self._run(page, fresh_state, monkeypatch, {f"{DYN_NS}hasResponseEndIndex": 500})
        monkeypatch.setattr(page, "show_warning", lambda title, text: warnings.append(text))
        fresh_state._aligned_flag = True
        assert page.validatePage() is False
        assert "before t = 0" in warnings[0]

    def test_the_automatic_box_untouched_widens_and_records_its_region(self, page, fresh_state, monkeypatch):
        calls = self._run(page, fresh_state, monkeypatch, {}, box=((-500, 500), (-900, 100)),
                          proposed=(((-500, 500), (-900, 100)), "toe"))
        assert calls["ensemble"] is True and calls["widen"] is True
        assert fresh_state.alignment_form_data[SS.SHIFT_SEARCH_REGION] == SS.REGION_INDIVIDUALS["toe"]

    def test_an_edited_automatic_box_is_the_operators(self, page, fresh_state, monkeypatch):
        calls = self._run(page, fresh_state, monkeypatch, {}, box=((-400, 500), (-900, 100)),
                          proposed=(((-500, 500), (-900, 100)), "toe"))
        assert calls["widen"] is False
        assert fresh_state.alignment_form_data[SS.SHIFT_SEARCH_REGION] == SS.REGION_INDIVIDUALS["given"]

    def test_a_pinned_box_is_refused(self, page, fresh_state, monkeypatch):
        """Lower = upper no longer sets a shift (2026-10-19): the operator's shifts row does."""
        errors = []
        monkeypatch.setattr(page, "show_error", lambda title, text: errors.append(text))
        self._pulses(fresh_state)
        page._setup_ui()
        page._show_box({SS.TRANSMITTED_SHIFT: SS.box_dict(7, 7), SS.REFLECTED_SHIFT: SS.box_dict(-4, -4)})
        page._run_alignment()
        assert errors and "operator's shifts" in errors[0]

    def test_the_operators_shifts_are_applied_over_the_computed_ones(self, page, fresh_state, monkeypatch):
        """The row, checked: the search still runs (computed 7 / -4), the operator's pair is applied."""
        self._pulses(fresh_state)
        page._setup_ui()
        page._override_check.setChecked(True)
        page._override_spins["transmitted"].setValue(9)
        page._override_spins["reflected"].setValue(-4)            # equals the computed: no override
        monkeypatch.setattr(page, "_setup_ui", lambda: None)      # keep the row as set
        calls = self._run(page, fresh_state, monkeypatch, {})
        assert calls["ensemble"] is True
        record = fresh_state.shift_search
        assert record.shifts == (7, -4) and (record.user_t, record.user_r) == (9, None)
        assert record.applied == (9, -4) and record.applied_sources == ("User", "Computed")
        assert "Computed shifts:   T +7" in page.log_display.toPlainText()
        assert page._computed_label.text() == "Computed: T +7, R -4"
        # unchecking accepts the method's shifts
        page._override_check.setChecked(False)
        assert fresh_state.shift_search.applied == (7, -4) and not fresh_state.shift_search.overridden

    def test_criterion_weights_and_front_threshold_reach_the_search(self, page, fresh_state, monkeypatch):
        calls = self._run(page, fresh_state, monkeypatch, {
            f"{DYN_NS}hasRampMatchWeight": 0.2, f"{DYN_NS}hasFrontThreshold": 0.12})
        assert calls["form"][f"{DYN_NS}hasRampMatchWeight"] == 0.2
        assert calls["form"][f"{DYN_NS}hasFrontThreshold"] == 0.12

    def test_an_ask_is_reported_not_raised(self, page, fresh_state, monkeypatch):
        from dynamat.mechanical.shpb.core import decision_rules as D

        statuses = []
        monkeypatch.setattr(page, "set_status", lambda text, is_error=False: statuses.append((text, is_error)))
        ask = D.make_ask("bounds", "the pass-1 median (0, -2) sits on a bound")
        self._run(page, fresh_state, monkeypatch, {}, asks=(ask,))
        assert "ASK: the pass-1 median" in page.log_display.toPlainText()
        assert statuses[-1][1] is True and "bound" in statuses[-1][0]
        assert fresh_state.shift_search.shift_t == 7

    def test_label_shows_the_scored_region(self, page, fresh_state, monkeypatch):
        self._run(page, fresh_state, monkeypatch, {})
        start, end = PulseAligner.scoring_region(_ramp_incident(), 0.35)
        fresh_state.get_alignment_param = lambda name: {"hasKLinear": 0.35}.get(name)
        page._update_results_display()
        assert page.linear_label.text() == f"Linear Region: [{start}, {end}] ({end - start} samples)"

    def test_the_real_search_replays_from_what_the_record_keeps(self, page, fresh_state, monkeypatch):
        """No stub: the ensemble runs, and one seeded search on its last pass's box and the chosen seed repeats it."""
        self._pulses(fresh_state)
        page._setup_ui()
        page._show_box({SS.TRANSMITTED_SHIFT: SS.box_dict(-40, 40), SS.REFLECTED_SHIFT: SS.box_dict(-40, 40)})
        monkeypatch.setattr(page.form_builder, "get_form_data", lambda _w: {f"{DYN_NS}hasKLinear": 0.35})
        monkeypatch.setattr(page, "show_error", lambda *a, **k: pytest.fail(f"alignment failed: {a}"))
        page._run_alignment()
        record = fresh_state.shift_search
        box_t, box_r = record.passes[-1].bounds_t, record.passes[-1].bounds_r
        assert -40 <= box_t[0] <= box_t[1] <= 40 and 1 <= record.seed <= 10
        inc, trs, ref = (fresh_state.segmented_pulses[p] for p in ("incident", "transmitted", "reflected"))
        from dynamat.mechanical.shpb.pipeline import alignment_weights

        *_, st, sr = PulseAligner(4953.3, 1.0, weights=alignment_weights(fresh_state.alignment_form_data)).align(
            inc, trs, ref, np.arange(len(inc), dtype=float), search_bounds_t=box_t, search_bounds_r=box_r,
            seed=record.seed)
        assert (st, sr) == record.shifts


class TestReRunOfALoadedRecord:
    """A loaded record re-runs as the replay until the operator changes a search input.

    ``pipeline.search_mode`` decides and ``pipeline.align_shifts`` runs,
    the headless service's rule: the form and box compared with
    ``state.loaded_alignment_form_data``, the replay from
    ``state.loaded_shift_search`` (what the loader read).  The search is
    the real one, spied, and the form is the real ontology form.
    """

    BOX = (-40, 40)

    def _record(self, page, fresh_state, monkeypatch, *, elastic=False):
        """A record the page's search aligned (the ensemble), loaded back as the loader leaves it."""
        TestRunAlignmentSeedAndSource()._pulses(fresh_state)
        fresh_state.is_elastic = elastic
        if elastic:
            del fresh_state.segmented_pulses["reflected"]
        page._setup_ui()
        monkeypatch.setattr(page, "show_error", lambda *a, **k: pytest.fail(f"alignment failed: {a}"))
        real_get = page.form_builder.get_form_data
        # the page reads its form off screen here (no window shown)
        monkeypatch.setattr(page.form_builder, "get_form_data",
                            lambda w, **k: real_get(w, ignore_visibility=True))
        page._show_box({SS.TRANSMITTED_SHIFT: SS.box_dict(*self.BOX), SS.REFLECTED_SHIFT: SS.box_dict(*self.BOX)})
        page._run_alignment()
        fresh_state.loaded_alignment_form_data = dict(fresh_state.alignment_form_data)
        fresh_state.loaded_shift_search = fresh_state.shift_search
        page._restore_params()
        return fresh_state.shift_search

    def _rerun(self, page, monkeypatch, changes=None, box=None):
        from dynamat.mechanical.shpb import pipeline

        if changes:
            page.form_builder.set_form_data(page._form_widget, changes)
        if box:
            page._show_box(box)
        calls = []
        real = pipeline.search_shifts

        def spy(state, **kwargs):
            calls.append(kwargs)
            return real(state, **kwargs)

        monkeypatch.setattr(pipeline, "search_shifts", spy)
        page._run_alignment()
        return calls

    def test_unchanged_re_run_replays_and_keeps_the_record(self, page, fresh_state, monkeypatch):
        stored = self._record(page, fresh_state, monkeypatch)
        calls = self._rerun(page, monkeypatch)
        assert len(calls) == 1 and calls[0]["ensemble"] is False and calls[0]["widen"] is False
        assert (calls[0]["bounds_t"], calls[0]["bounds_r"], calls[0]["seed"]) \
            == (stored.passes[-1].bounds_t, stored.passes[-1].bounds_r, stored.seed)
        assert fresh_state.shift_search == stored                 # the ensemble's evidence, kept
        assert fresh_state.alignment_form_data[SS.SHIFT_SEARCH_REGION] == SS.REGION_INDIVIDUALS["given"]
        assert "Replay" in page.log_display.toPlainText()

    def test_a_changed_box_runs_the_ensemble_as_given(self, page, fresh_state, monkeypatch):
        self._record(page, fresh_state, monkeypatch)
        calls = self._rerun(page, monkeypatch, box={SS.TRANSMITTED_SHIFT: SS.box_dict(-50, 40)})
        assert len(calls) == 1 and calls[0]["ensemble"] is True and calls[0]["widen"] is False
        assert calls[0]["bounds_t"] == (-50, 40)

    @pytest.mark.parametrize("prop, value", [("hasToeWeight", 0.5), ("hasKLinear", 0.3)])
    def test_a_changed_weight_or_k_linear_runs_the_ensemble(self, page, fresh_state, monkeypatch, prop, value):
        self._record(page, fresh_state, monkeypatch)
        calls = self._rerun(page, monkeypatch, {f"{DYN_NS}{prop}": value})
        assert calls[0]["ensemble"] is True and calls[0]["bounds_t"] == self.BOX

    def test_the_front_threshold_is_not_a_search_input(self, page, fresh_state, monkeypatch):
        stored = self._record(page, fresh_state, monkeypatch)
        calls = self._rerun(page, monkeypatch, {f"{DYN_NS}hasFrontThreshold": 0.12})
        assert calls[0]["ensemble"] is False
        assert fresh_state.shift_search.shifts == stored.shifts

    def test_a_loaded_records_operator_shifts_stay_over_the_replay(self, page, fresh_state, monkeypatch):
        """Reopen an override record: the row opens checked, the replay keeps the operator's shifts."""
        stored = self._record(page, fresh_state, monkeypatch)
        operator = (stored.shift_t + 30, stored.shift_r)
        fresh_state.loaded_shift_search = SS.with_overrides(stored, operator[0], None, is_elastic=False)
        fresh_state.shift_search = fresh_state.loaded_shift_search
        page._restore_params()
        page._show_operator_shifts()
        assert page._override_check.isChecked()
        assert page._override_spins["transmitted"].value() == operator[0]
        calls = self._rerun(page, monkeypatch)
        assert calls[0]["ensemble"] is False                      # the replay
        record = fresh_state.shift_search
        assert record.shifts == stored.shifts and record.applied == operator
        assert record.applied_sources == ("User", "Computed")

    def test_a_legacy_record_replays_with_its_own_fitness_and_box(self, page, fresh_state, monkeypatch):
        """No toe / timing weights and no seed on the record: the form shows the legacy 0, the default seed runs."""
        stored = self._record(page, fresh_state, monkeypatch)
        legacy_form = {k: v for k, v in fresh_state.loaded_alignment_form_data.items()
                       if k not in (f"{DYN_NS}hasToeWeight", f"{DYN_NS}hasTimingWeight", SS.SHIFT_SEARCH_REGION)}
        box_t, box_r = stored.passes[-1].bounds_t, stored.passes[-1].bounds_r
        legacy_form.update({SS.TRANSMITTED_SHIFT: SS.box_dict(*box_t), SS.REFLECTED_SHIFT: SS.box_dict(*box_r)})
        fresh_state.loaded_alignment_form_data = dict(legacy_form)
        fresh_state.alignment_form_data = dict(legacy_form)
        fresh_state.loaded_shift_search = SS.ShiftSearch(*stored.shifts, "Computed", "Computed", legacy=True)
        page._form_widget = None
        page._setup_ui()                      # a fresh form: the widgets open on the current defaults
        page._restore_params()
        calls = self._rerun(page, monkeypatch)
        assert calls[0]["ensemble"] is False and calls[0]["seed"] == 1
        assert (calls[0]["bounds_t"], calls[0]["bounds_r"]) == (box_t, box_r)
        assert fresh_state.shift_search.method == "SingleSeededSearch"
        from dynamat.mechanical.shpb.pipeline import alignment_weights

        weights = alignment_weights(fresh_state.alignment_form_data)
        assert weights["toe"] == 0.0 and weights["timing"] == 0.0

    def test_a_new_analysis_runs_the_ensemble(self, page, fresh_state, monkeypatch):
        self._record(page, fresh_state, monkeypatch)
        fresh_state.loaded_alignment_form_data = None
        fresh_state.loaded_shift_search = None
        calls = self._rerun(page, monkeypatch)
        assert calls[0]["ensemble"] is True

    def test_elastic_replays_and_a_changed_box_searches(self, page, fresh_state, monkeypatch):
        stored = self._record(page, fresh_state, monkeypatch, elastic=True)
        assert SS.REFLECTED_SHIFT not in fresh_state.alignment_form_data
        calls = self._rerun(page, monkeypatch)
        assert calls[0]["ensemble"] is False and calls[0]["bounds_r"] == (0, 0)
        assert fresh_state.shift_search.shift_t == stored.shift_t
        calls = self._rerun(page, monkeypatch, box={SS.TRANSMITTED_SHIFT: SS.box_dict(self.BOX[0], self.BOX[1] + 10)})
        assert calls[-1]["ensemble"] is True


# ============================================================================
# _get_front_threshold
# ============================================================================

class TestGetFrontThreshold:
    """The t=0 front threshold is a user input read from the form.

    It was previously a `FRONT_THRESH = 0.08` literal inside
    `_run_alignment` and a `gui:isReadOnly` field in the
    AlignmentResults group, so the ontology default was unreachable
    and the user could not change it.  These pin the promoted
    behaviour: form value wins, absent falls back to the shared
    module constant.
    """

    def test_reads_value_from_form_data(self, page):
        assert page._get_front_threshold(
            {f"{DYN_NS}hasFrontThreshold": 0.03}
        ) == pytest.approx(0.03)

    def test_absent_falls_back_to_module_default(self, page):
        assert page._get_front_threshold({}) == pytest.approx(
            DEFAULT_FRONT_THRESHOLD
        )

    def test_explicit_none_falls_back_to_module_default(self, page):
        assert page._get_front_threshold(
            {f"{DYN_NS}hasFrontThreshold": None}
        ) == pytest.approx(DEFAULT_FRONT_THRESHOLD)

    def test_coerces_decimal_to_float(self, page):
        value = page._get_front_threshold(
            {f"{DYN_NS}hasFrontThreshold": Decimal("0.05")}
        )
        assert isinstance(value, float)
        assert value == pytest.approx(0.05)

    def test_module_default_matches_ontology_default(self, ontology_manager):
        md = ontology_manager.get_class_metadata_for_form("dyn:AlignmentParams")
        prop = next(
            p for p in md.properties
            if p.uri.endswith("hasFrontThreshold")
        )
        assert float(prop.default_value) == pytest.approx(
            DEFAULT_FRONT_THRESHOLD
        )


# ============================================================================
# Front threshold form placement + restore
# ============================================================================

class TestFrontThresholdFormContract:

    def test_is_editable_input_at_top_of_config_group(self, ontology_manager):
        md = ontology_manager.get_class_metadata_for_form("dyn:AlignmentParams")
        prop = next(
            p for p in md.properties
            if p.uri.endswith("hasFrontThreshold")
        )
        assert prop.is_read_only is False
        assert prop.form_group == "AlignmentConfig"
        assert prop.group_order == 1
        assert prop.display_order == 1

    def test_config_group_display_orders_unique(self, ontology_manager):
        md = ontology_manager.get_class_metadata_for_form("dyn:AlignmentParams")
        orders = [
            p.display_order for p in md.properties
            if p.form_group == "AlignmentConfig"
        ]
        assert sorted(orders) == [1, 2, 3]

    def test_the_form_holds_inputs_only(self, ontology_manager):
        """The results and the deprecated replay fields left the form (2026-10-16)."""
        md = ontology_manager.get_class_metadata_for_form("dyn:AlignmentParams")
        assert {p.form_group for p in md.properties} == {"AlignmentConfig", "FitnessWeights"}
        assert not any(p.is_read_only for p in md.properties)

    def test_on_page_ready_restores_params(self, page, monkeypatch):
        called: list[bool] = []
        monkeypatch.setattr(page, "_restore_params", lambda: called.append(True))
        page._on_page_ready()
        assert called == [True]

    def test_on_page_ready_restores_params_even_when_not_aligned(
        self, page, fresh_state, monkeypatch,
    ):
        fresh_state._aligned_flag = False
        called: list[bool] = []
        monkeypatch.setattr(page, "_restore_params", lambda: called.append(True))
        page._on_page_ready()
        assert called == [True]


# ============================================================================
# The response end field (dyn:hasResponseEndIndex, 2026-12-10)
# ============================================================================

class TestResponseEndField:
    END = f"{DYN_NS}hasResponseEndIndex"

    def test_the_field_reads_full_segment_at_zero(self, page):
        page._setup_ui()
        assert page._end_spin is not None and page._end_spin.specialValueText() == "full segment"
        assert page._field_end() is None

    def test_an_edit_goes_to_the_state(self, page, fresh_state):
        page._setup_ui()
        page._end_spin.setValue(3000)
        assert fresh_state.alignment_form_data[self.END] == 3000
        page._end_spin.setValue(0)
        assert self.END not in fresh_state.alignment_form_data

    def test_a_zero_end_is_not_stored(self, page):
        page._setup_ui()
        assert self.END not in page._with_alignment_frame({self.END: 0})
        assert page._with_alignment_frame({self.END: 2500})[self.END] == 2500

    def test_one_end_line_however_often_the_end_moves(self, page, fresh_state):
        """Each step of the spin box redraws both plots: one end line and one t = 0 line, not one per step.

        ``plot_traces`` clears the traces only; the page clears the plot
        (reference lines too) before each redraw.
        """
        inc = _ramp_incident()
        fresh_state.aligned_pulses = {"incident": inc, "transmitted": 0.5 * inc, "reflected": -0.5 * inc}
        fresh_state.time_vector = (np.arange(len(inc)) - 1000) * 1e-3
        fresh_state._aligned_flag = True
        page._setup_ui()
        for end in (2000, 2100, 2200, 2300):
            page._end_spin.setValue(end)
        for plot in (page.aligned_plot, page.equilibrium_plot):
            lines = plot.get_axes().lines
            ends = [line for line in lines if line.get_color() == "#6a3d9a"]
            assert len(ends) == 1
            assert ends[0].get_xdata()[0] == pytest.approx(fresh_state.time_vector[2300])
            assert sum(1 for line in lines if line.get_color() == "k") == 1     # t = 0
        page._end_spin.setValue(0)                                              # cleared: no end line
        assert not [line for line in page.aligned_plot.get_axes().lines if line.get_color() == "#6a3d9a"]

    def test_hidden_on_an_elastic_test(self, page, fresh_state):
        fresh_state.is_elastic = True
        page._setup_ui()
        page._configure_response_end()
        field = page._form_widget.form_fields[self.END]
        assert field.widget.isHidden() and page._end_label.isHidden()

    def test_in_the_config_group_after_the_threshold(self, ontology_manager):
        md = ontology_manager.get_class_metadata_for_form("dyn:AlignmentParams")
        prop = next(p for p in md.properties if p.uri.endswith("hasResponseEndIndex"))
        assert (prop.form_group, prop.group_order, prop.display_order) == ("AlignmentConfig", 1, 2)
        assert not prop.is_read_only
        assert not any(p.uri.endswith("hasCenteredSegmentPoints") for p in md.properties)
