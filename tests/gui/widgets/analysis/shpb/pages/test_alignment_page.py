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
- ``_build_page_graph`` delegates to
  ``_build_graph_from_form_data`` with ``dyn:AlignmentParams`` +
  ``_val_alignment`` when populated; returns None on builder
  error.
- ``_save_params`` (overridden on this page) merges the current
  form widget values with previously-injected computed values
  on ``state.alignment_form_data`` (so shift values written by
  ``_run_alignment`` aren't lost).
- ``_save_params`` preserves None-valued state keys correctly
  (only non-None state values are merged in).
- ``_append_log`` appends when ``log_display`` is set; no-ops
  silently when ``log_display`` is ``None``.
- A loaded record's re-run (``state.loaded_alignment_form_data``) is the
  replay while its search inputs are unchanged: one seeded search on the
  stored box and seed, the stored shifts exactly (specimen and elastic;
  pinned bounds stay ``"User"``; a legacy record shows and replays with
  its legacy weights); a changed bound, weight or k-linear, or a new
  analysis, runs the ensemble; the t = 0 threshold is not a search input.
- ``_restore_log_display`` short-circuits when state empty or
  log_display None; emits the documented summary lines when
  shift values present; appends front-index + linear-region
  lines when front_idx + incident pulse are present.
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

    def test_delegates_to_helper_with_documented_args(
        self, page, fresh_state, monkeypatch,
    ):
        fresh_state.alignment_form_data = {
            f"{DYN_NS}hasFBCWeight": 0.5,
        }
        calls: list[tuple] = []
        sentinel = Graph()

        def _stub(form_data, class_uri, instance_label):
            calls.append((form_data, class_uri, instance_label))
            return sentinel

        monkeypatch.setattr(page, "_build_graph_from_form_data", _stub)
        result = page._build_page_graph()
        assert result is sentinel
        assert calls[0][1] == f"{DYN_NS}AlignmentParams"
        assert calls[0][2] == "_val_alignment"

    def test_returns_none_on_builder_error(
        self, page, fresh_state, monkeypatch,
    ):
        fresh_state.alignment_form_data = {
            f"{DYN_NS}hasFBCWeight": 0.5,
        }

        def _raises(*_args, **_kwargs):
            raise RuntimeError("synthetic failure")

        monkeypatch.setattr(page, "_build_graph_from_form_data", _raises)
        assert page._build_page_graph() is None


# ============================================================================
# _save_params (overridden — merges form values with state-preserved values)
# ============================================================================

class TestSaveParamsOverride:

    def test_merges_form_into_empty_state(self, page, fresh_state, monkeypatch):
        # form widget returns these values; state currently empty.
        fresh_state.alignment_form_data = {}

        def _form_data(_widget):
            return {
                f"{DYN_NS}hasFBCWeight": 0.35,
                f"{DYN_NS}hasCCCWeight": 0.25,
            }

        monkeypatch.setattr(page.form_builder, "get_form_data", _form_data)
        page._save_params()
        assert fresh_state.alignment_form_data[f"{DYN_NS}hasFBCWeight"] == 0.35
        assert fresh_state.alignment_form_data[f"{DYN_NS}hasCCCWeight"] == 0.25

    def test_preserves_state_keys_not_in_form(
        self, page, fresh_state, monkeypatch,
    ):
        # State has a shift value (injected by _run_alignment); the form
        # widget doesn't surface it.  After save, the shift must persist.
        fresh_state.alignment_form_data = {
            f"{DYN_NS}hasTransmittedShiftValue": 17,
        }

        def _form_data(_widget):
            return {f"{DYN_NS}hasFBCWeight": 0.5}

        monkeypatch.setattr(page.form_builder, "get_form_data", _form_data)
        page._save_params()
        # Both keys land on state.
        assert (
            fresh_state.alignment_form_data[
                f"{DYN_NS}hasTransmittedShiftValue"
            ]
            == 17
        )
        assert fresh_state.alignment_form_data[f"{DYN_NS}hasFBCWeight"] == 0.5

    def test_form_value_wins_over_state_value(
        self, page, fresh_state, monkeypatch,
    ):
        # Same key in both — form wins per the documented merge
        # semantics ("preserve state values that are NOT in form").
        fresh_state.alignment_form_data = {
            f"{DYN_NS}hasFBCWeight": 0.10,  # stale state value
        }

        def _form_data(_widget):
            return {f"{DYN_NS}hasFBCWeight": 0.99}  # fresh form value

        monkeypatch.setattr(page.form_builder, "get_form_data", _form_data)
        page._save_params()
        assert (
            fresh_state.alignment_form_data[f"{DYN_NS}hasFBCWeight"]
            == 0.99
        )

    def test_none_state_value_dropped(self, page, fresh_state, monkeypatch):
        # State has a None-valued key; merge skips it.
        fresh_state.alignment_form_data = {
            f"{DYN_NS}hasTransmittedShiftValue": None,
            f"{DYN_NS}hasReflectedShiftValue": 5,
        }

        def _form_data(_widget):
            return {f"{DYN_NS}hasFBCWeight": 0.5}

        monkeypatch.setattr(page.form_builder, "get_form_data", _form_data)
        page._save_params()
        # None-valued shift is dropped; the truly-set one survives.
        assert (
            f"{DYN_NS}hasTransmittedShiftValue"
            not in fresh_state.alignment_form_data
        )
        assert (
            fresh_state.alignment_form_data[
                f"{DYN_NS}hasReflectedShiftValue"
            ]
            == 5
        )


# ============================================================================
# _append_log
# ============================================================================

class TestAppendLog:

    def test_no_op_when_log_display_none(self, page):
        # log_display starts None; _append_log must not raise.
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
# _restore_log_display
# ============================================================================

class TestRestoreLogDisplay:

    def test_short_circuits_when_state_empty(self, page, fresh_state, qtbot):
        fresh_state.alignment_form_data = {}
        page.log_display = QPlainTextEdit()
        qtbot.addWidget(page.log_display)
        page.log_display.setPlainText("initial-text")
        page._restore_log_display()
        # No change because state is empty.
        assert page.log_display.toPlainText() == "initial-text"

    def test_short_circuits_when_log_display_none(self, page, fresh_state):
        fresh_state.alignment_form_data = {
            f"{DYN_NS}hasTransmittedShiftValue": 5,
            f"{DYN_NS}hasReflectedShiftValue": 7,
        }
        page.log_display = None
        # Must not raise.
        page._restore_log_display()

    def test_writes_summary_when_shifts_present(
        self, page, fresh_state, qtbot,
    ):
        fresh_state.alignment_form_data = {
            f"{DYN_NS}hasTransmittedShiftValue": 12,
            f"{DYN_NS}hasReflectedShiftValue": -3,
        }
        page.log_display = QPlainTextEdit()
        qtbot.addWidget(page.log_display)
        page._restore_log_display()
        text = page.log_display.toPlainText()
        assert "Previous Alignment Results" in text
        assert "+12" in text  # transmitted shift formatted with sign
        assert "-3" in text   # reflected shift

    def test_short_circuits_when_only_one_shift_present(
        self, page, fresh_state, qtbot,
    ):
        # Both shifts must be set for the restore to emit.
        fresh_state.alignment_form_data = {
            f"{DYN_NS}hasTransmittedShiftValue": 12,
            # hasReflectedShiftValue missing
        }
        page.log_display = QPlainTextEdit()
        qtbot.addWidget(page.log_display)
        page.log_display.setPlainText("untouched")
        page._restore_log_display()
        assert page.log_display.toPlainText() == "untouched"

    def test_appends_front_index_and_scoring_region_when_present(
        self, page, fresh_state, qtbot,
    ):
        fresh_state.alignment_form_data = {
            f"{DYN_NS}hasTransmittedShiftValue": 12,
            f"{DYN_NS}hasReflectedShiftValue": -3,
            f"{DYN_NS}hasFrontIndex": 1000,
            f"{DYN_NS}hasKLinear": 0.35,
        }
        fresh_state.aligned_pulses = {"incident": _ramp_incident()}
        page.log_display = QPlainTextEdit()
        qtbot.addWidget(page.log_display)
        page._restore_log_display()
        text = page.log_display.toPlainText()
        assert "Front index:" in text
        # The region the aligner scores, not front_idx + k_linear * len
        # (the pre-2026-10-13 display, "[1000, 4500]" here).
        start, end = PulseAligner.scoring_region(fresh_state.aligned_pulses["incident"], 0.35)
        assert f"Scoring region:    [{start}, {end}]" in text
        assert "[1000, 4500]" not in text

    def test_skips_front_index_lines_when_incident_missing(
        self, page, fresh_state, qtbot,
    ):
        fresh_state.alignment_form_data = {
            f"{DYN_NS}hasTransmittedShiftValue": 12,
            f"{DYN_NS}hasReflectedShiftValue": -3,
            f"{DYN_NS}hasFrontIndex": 1000,
        }
        fresh_state.aligned_pulses = {}  # no incident
        page.log_display = QPlainTextEdit()
        qtbot.addWidget(page.log_display)
        page._restore_log_display()
        text = page.log_display.toPlainText()
        # Shifts still appear, but front-index lines are skipped.
        assert "+12" in text
        assert "Front index:" not in text


# ============================================================================
# Seed, shift source, scoring region (2026-10-13)
# ============================================================================

class TestShiftSource:
    """``"User"`` only when every shift's bounds are pinned (min = max)."""

    @pytest.mark.parametrize("bt, br, elastic, expected", [
        ((5, 5), (-3, -3), False, "User"),
        ((5, 5), (-9, -3), False, "Computed"),
        ((0, 9), (-3, -3), False, "Computed"),
        ((5, 5), (-9, -3), True, "User"),      # elastic: no reflected shift
        ((0, 9), (0, 0), True, "Computed"),
    ])
    def test_pinned_bounds(self, bt, br, elastic, expected):
        assert AlignmentPage._shift_source(bt, br, elastic) == expected


class TestRunAlignmentSeedAndSource:
    """The page runs the platform's one search, ``pipeline.search_shifts``.

    The search is stubbed in most tests (it records what it is given and
    writes what the real one writes: the replay box, the chosen member's
    seed, the shifts and the front index);
    ``test_the_real_search_replays_from_what_the_form_stores`` runs it.
    The stub is installed on the page module's ``search_shifts``: the name
    the page imports and calls.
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
        fresh_state.get_alignment_param = lambda name: fresh_state.alignment_form_data.get(f"{DYN_NS}{name}")

    def _run(self, page, fresh_state, monkeypatch, form, asks=()):
        from dynamat.gui.widgets.analysis.shpb.pages import alignment_page as mod
        from dynamat.mechanical.shpb.core.pulse_alignment import EnsembleAlignment, SearchPass

        self._pulses(fresh_state)
        calls = {}

        def _search(state, *, bounds_t, bounds_r, seed, dt_ms=None, ensemble=True, widen=False):
            calls.update(bounds_t=bounds_t, bounds_r=bounds_r, seed=seed, dt_ms=dt_ms,
                         ensemble=ensemble, widen=widen, form=dict(state.alignment_form_data))
            pinned = bounds_t[0] == bounds_t[1] and bounds_r[0] == bounds_r[1]
            box_t, box_r = (bounds_t, bounds_r) if pinned else (self.REPLAY_T, self.REPLAY_R)
            chosen = seed if pinned else self.CHOSEN_SEED
            state.aligned_pulses = dict(state.segmented_pulses)
            state.alignment_form_data.update({
                f"{DYN_NS}hasTransmittedSearchMin": box_t[0], f"{DYN_NS}hasTransmittedSearchMax": box_t[1],
                f"{DYN_NS}hasReflectedSearchMin": box_r[0], f"{DYN_NS}hasReflectedSearchMax": box_r[1],
                f"{DYN_NS}hasTransmittedShiftValue": 7, f"{DYN_NS}hasReflectedShiftValue": -4,
                f"{DYN_NS}hasAlignmentSeed": chosen, f"{DYN_NS}hasFrontIndex": 1000,
            })
            one = SearchPass(tuple(box_t), tuple(box_r), (chosen,), ((7, -4),))
            return EnsembleAlignment(7, -4, chosen, tuple(box_t), tuple(box_r), (one,), asks=tuple(asks))

        monkeypatch.setattr(mod, "search_shifts", _search)
        page._setup_ui()
        shown = {}
        monkeypatch.setattr(page.form_builder, "get_form_data", lambda _w: dict(form))
        monkeypatch.setattr(page.form_builder, "set_form_data", lambda _w, d: shown.update(d))
        monkeypatch.setattr(page, "show_error", lambda *a, **k: None)
        page._run_alignment()
        calls["shown"] = shown
        return calls

    def test_the_form_box_and_seed_go_to_the_ensemble_and_the_replay_inputs_are_stored(
        self, page, fresh_state, monkeypatch,
    ):
        form = {
            f"{DYN_NS}hasAlignmentSeed": 5,
            f"{DYN_NS}hasTransmittedSearchMin": 0, f"{DYN_NS}hasTransmittedSearchMax": 20,
            f"{DYN_NS}hasReflectedSearchMin": -20, f"{DYN_NS}hasReflectedSearchMax": 0,
        }
        calls = self._run(page, fresh_state, monkeypatch, form)
        assert (calls["bounds_t"], calls["bounds_r"], calls["seed"]) == ((0, 20), (-20, 0), 5)
        assert calls["ensemble"] is True and calls["widen"] is False     # the operator's box, not widened
        assert calls["dt_ms"] == pytest.approx(1e-3)
        stored = fresh_state.alignment_form_data
        assert stored[f"{DYN_NS}hasAlignmentSeed"] == self.CHOSEN_SEED
        assert (stored[f"{DYN_NS}hasTransmittedSearchMin"], stored[f"{DYN_NS}hasTransmittedSearchMax"]) \
            == self.REPLAY_T
        assert stored[f"{DYN_NS}hasShiftSource"] == "Computed"
        assert stored[f"{DYN_NS}hasCenteredSegmentPoints"] == 4000
        # the form shows what the record stores, so Next keeps the replay inputs
        assert calls["shown"][f"{DYN_NS}hasAlignmentSeed"] == self.CHOSEN_SEED
        assert calls["shown"][f"{DYN_NS}hasReflectedSearchMin"] == self.REPLAY_R[0]
        assert calls["shown"][f"{DYN_NS}hasTransmittedShiftValue"] == 7

    def test_pinned_bounds_store_user_and_default_seed(self, page, fresh_state, monkeypatch):
        form = {
            f"{DYN_NS}hasTransmittedSearchMin": 7, f"{DYN_NS}hasTransmittedSearchMax": 7,
            f"{DYN_NS}hasReflectedSearchMin": -4, f"{DYN_NS}hasReflectedSearchMax": -4,
        }
        calls = self._run(page, fresh_state, monkeypatch, form)
        assert calls["seed"] == 1                   # gui:hasDefaultValue
        assert fresh_state.alignment_form_data[f"{DYN_NS}hasShiftSource"] == "User"

    def test_criterion_weights_and_front_threshold_reach_the_search(
        self, page, fresh_state, monkeypatch,
    ):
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
        assert fresh_state.alignment_form_data[f"{DYN_NS}hasTransmittedShiftValue"] == 7

    def test_label_shows_the_scored_region(self, page, fresh_state, monkeypatch):
        self._run(page, fresh_state, monkeypatch, {})
        start, end = PulseAligner.scoring_region(_ramp_incident(), 0.35)
        fresh_state.get_alignment_param = lambda name: {"hasKLinear": 0.35}.get(name)
        page._update_results_display()
        assert page.linear_label.text() == f"Linear Region: [{start}, {end}] ({end - start} samples)"

    def test_the_real_search_replays_from_what_the_form_stores(self, page, fresh_state, monkeypatch):
        """No stub: the ensemble runs, and one seeded search on the stored box and seed repeats it."""
        self._pulses(fresh_state)
        form = {
            f"{DYN_NS}hasAlignmentSeed": 3, f"{DYN_NS}hasKLinear": 0.35,
            f"{DYN_NS}hasTransmittedSearchMin": -40, f"{DYN_NS}hasTransmittedSearchMax": 40,
            f"{DYN_NS}hasReflectedSearchMin": -40, f"{DYN_NS}hasReflectedSearchMax": 40,
        }
        page._setup_ui()
        monkeypatch.setattr(page.form_builder, "get_form_data", lambda _w: dict(form))
        monkeypatch.setattr(page.form_builder, "set_form_data", lambda _w, _d: None)
        monkeypatch.setattr(page, "show_error", lambda *a, **k: pytest.fail(f"alignment failed: {a}"))
        page._run_alignment()
        stored = fresh_state.alignment_form_data
        box_t = (stored[f"{DYN_NS}hasTransmittedSearchMin"], stored[f"{DYN_NS}hasTransmittedSearchMax"])
        box_r = (stored[f"{DYN_NS}hasReflectedSearchMin"], stored[f"{DYN_NS}hasReflectedSearchMax"])
        assert -40 <= box_t[0] <= box_t[1] <= 40 and 3 <= stored[f"{DYN_NS}hasAlignmentSeed"] <= 12
        inc, trs, ref = (fresh_state.segmented_pulses[p] for p in ("incident", "transmitted", "reflected"))
        from dynamat.mechanical.shpb.pipeline import alignment_weights

        *_, st, sr = PulseAligner(4953.3, 1.0, weights=alignment_weights(stored)).align(
            inc, trs, ref, np.arange(len(inc), dtype=float), search_bounds_t=box_t, search_bounds_r=box_r,
            seed=stored[f"{DYN_NS}hasAlignmentSeed"])
        assert (st, sr) == (stored[f"{DYN_NS}hasTransmittedShiftValue"],
                            stored[f"{DYN_NS}hasReflectedShiftValue"])


class TestReRunOfALoadedRecord:
    """A loaded record re-runs as the replay until the operator changes a search input.

    ``pipeline.search_mode`` decides, the headless service's rule: the
    form compared with ``state.loaded_alignment_form_data`` (what the
    loader read).  The search is the real one, spied (it records its
    calls and delegates), and the form is the real ontology form, so a
    value the widgets would not round-trip shows as a change.
    """

    BOX = (-40, 40)

    def _record(self, page, fresh_state, monkeypatch, *, elastic=False):
        """A record the page's search aligned (the ensemble), loaded back as the loader leaves it."""
        from dynamat.mechanical.shpb import pipeline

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
        form = page.form_builder.get_form_data(page._form_widget)
        form.update({f"{DYN_NS}hasTransmittedSearchMin": self.BOX[0],
                     f"{DYN_NS}hasTransmittedSearchMax": self.BOX[1],
                     f"{DYN_NS}hasReflectedSearchMin": self.BOX[0],
                     f"{DYN_NS}hasReflectedSearchMax": self.BOX[1], f"{DYN_NS}hasAlignmentSeed": 3})
        fresh_state.alignment_form_data = form
        pipeline.search_shifts(fresh_state, bounds_t=self.BOX, bounds_r=self.BOX, seed=3, dt_ms=1e-3)
        stored = dict(fresh_state.alignment_form_data)
        fresh_state.loaded_alignment_form_data = dict(stored)
        fresh_state.alignment_form_data = dict(stored)
        page._restore_params()
        return stored

    def _rerun(self, page, monkeypatch, changes=None):
        from dynamat.gui.widgets.analysis.shpb.pages import alignment_page as mod

        if changes:
            page.form_builder.set_form_data(page._form_widget, changes)
        calls = []
        real = mod.search_shifts

        def spy(state, **kwargs):
            calls.append(kwargs)
            return real(state, **kwargs)

        monkeypatch.setattr(mod, "search_shifts", spy)
        page._run_alignment()
        return calls

    @staticmethod
    def _shifts(form):
        return form[f"{DYN_NS}hasTransmittedShiftValue"], form[f"{DYN_NS}hasReflectedShiftValue"]

    def test_unchanged_re_run_replays_the_stored_shifts_exactly(self, page, fresh_state, monkeypatch):
        stored = self._record(page, fresh_state, monkeypatch)
        calls = self._rerun(page, monkeypatch)
        assert len(calls) == 1 and calls[0]["ensemble"] is False and calls[0]["widen"] is False
        box_t = (stored[f"{DYN_NS}hasTransmittedSearchMin"], stored[f"{DYN_NS}hasTransmittedSearchMax"])
        box_r = (stored[f"{DYN_NS}hasReflectedSearchMin"], stored[f"{DYN_NS}hasReflectedSearchMax"])
        assert (calls[0]["bounds_t"], calls[0]["bounds_r"], calls[0]["seed"]) \
            == (box_t, box_r, stored[f"{DYN_NS}hasAlignmentSeed"])
        after = fresh_state.alignment_form_data
        assert self._shifts(after) == self._shifts(stored)
        assert after[f"{DYN_NS}hasAlignmentSeed"] == stored[f"{DYN_NS}hasAlignmentSeed"]
        assert after[f"{DYN_NS}hasShiftSource"] == "Computed"
        assert "Replay" in page.log_display.toPlainText()

    def test_a_changed_bound_runs_the_ensemble(self, page, fresh_state, monkeypatch):
        stored = self._record(page, fresh_state, monkeypatch)
        wider = stored[f"{DYN_NS}hasTransmittedSearchMin"] - 10
        calls = self._rerun(page, monkeypatch, {f"{DYN_NS}hasTransmittedSearchMin": wider})
        assert len(calls) == 1 and calls[0]["ensemble"] is True and calls[0]["widen"] is False
        assert calls[0]["bounds_t"][0] == wider

    @pytest.mark.parametrize("prop, value", [("hasToeWeight", 0.5), ("hasKLinear", 0.3)])
    def test_a_changed_weight_or_k_linear_runs_the_ensemble(self, page, fresh_state, monkeypatch, prop, value):
        self._record(page, fresh_state, monkeypatch)
        calls = self._rerun(page, monkeypatch, {f"{DYN_NS}{prop}": value})
        assert calls[0]["ensemble"] is True

    def test_the_front_threshold_is_not_a_search_input(self, page, fresh_state, monkeypatch):
        stored = self._record(page, fresh_state, monkeypatch)
        calls = self._rerun(page, monkeypatch, {f"{DYN_NS}hasFrontThreshold": 0.12})
        assert calls[0]["ensemble"] is False
        assert self._shifts(fresh_state.alignment_form_data) == self._shifts(stored)

    def test_pinned_bounds_replay_as_user(self, page, fresh_state, monkeypatch):
        self._record(page, fresh_state, monkeypatch)
        pinned = {f"{DYN_NS}hasTransmittedSearchMin": 7, f"{DYN_NS}hasTransmittedSearchMax": 7,
                  f"{DYN_NS}hasReflectedSearchMin": -4, f"{DYN_NS}hasReflectedSearchMax": -4}
        fresh_state.loaded_alignment_form_data.update(pinned)
        fresh_state.alignment_form_data.update(pinned)
        page._restore_params()
        calls = self._rerun(page, monkeypatch)
        assert calls[0]["ensemble"] is False
        assert self._shifts(fresh_state.alignment_form_data) == (7, -4)
        assert fresh_state.alignment_form_data[f"{DYN_NS}hasShiftSource"] == "User"

    def test_a_legacy_record_replays_with_its_own_fitness(self, page, fresh_state, monkeypatch):
        """No toe / timing weights and no seed on the record: the form shows the legacy 0, the default seed runs."""
        stored = self._record(page, fresh_state, monkeypatch)
        legacy = {k: v for k, v in stored.items()
                  if k not in (f"{DYN_NS}hasToeWeight", f"{DYN_NS}hasTimingWeight", f"{DYN_NS}hasAlignmentSeed")}
        fresh_state.loaded_alignment_form_data = dict(legacy)
        fresh_state.alignment_form_data = dict(legacy)
        page._form_widget = None
        page._setup_ui()                      # a fresh form: the widgets open on the current defaults
        page._restore_params()
        calls = self._rerun(page, monkeypatch)
        assert calls[0]["ensemble"] is False and calls[0]["seed"] == 1
        # the widgets showed 0, not the 0.63 / 0.27 defaults (a zero spin box
        # reads back as unfilled, which alignment_weights reads as the legacy 0)
        from dynamat.mechanical.shpb.pipeline import alignment_weights

        weights = alignment_weights(fresh_state.alignment_form_data)
        assert weights["toe"] == 0.0 and weights["timing"] == 0.0

    def test_a_new_analysis_runs_the_ensemble(self, page, fresh_state, monkeypatch):
        self._record(page, fresh_state, monkeypatch)
        fresh_state.loaded_alignment_form_data = None
        calls = self._rerun(page, monkeypatch)
        assert calls[0]["ensemble"] is True

    def test_elastic_replays_and_a_changed_bound_searches(self, page, fresh_state, monkeypatch):
        stored = self._record(page, fresh_state, monkeypatch, elastic=True)
        calls = self._rerun(page, monkeypatch)
        assert calls[0]["ensemble"] is False
        assert fresh_state.alignment_form_data[f"{DYN_NS}hasTransmittedShiftValue"] \
            == stored[f"{DYN_NS}hasTransmittedShiftValue"]
        calls = self._rerun(page, monkeypatch, {f"{DYN_NS}hasTransmittedSearchMax": self.BOX[1] + 10})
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
        # The ontology default arrives as Decimal; compute_aligned_time
        # multiplies it against a numpy float, which raises on Decimal.
        value = page._get_front_threshold(
            {f"{DYN_NS}hasFrontThreshold": Decimal("0.05")}
        )
        assert isinstance(value, float)
        assert value == pytest.approx(0.05)

    def test_module_default_matches_ontology_default(self, ontology_manager):
        # Single source of truth: the constant the page falls back to
        # and the ontology default the form seeds must not drift.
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
        # Promoted out of the read-only AlignmentResults group to the
        # first slot of the first group on the page.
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
        # Renumbering hasKLinear / hasCenteredSegmentPoints to make room
        # must not collide.
        md = ontology_manager.get_class_metadata_for_form("dyn:AlignmentParams")
        orders = [
            p.display_order for p in md.properties
            if p.form_group == "AlignmentConfig"
        ]
        assert sorted(orders) == [1, 2, 3]

    def test_on_page_ready_restores_params(self, page, monkeypatch):
        # The loader populating alignment_form_data is useless if the
        # form never reads it back; _on_page_ready must call the hook.
        called: list[bool] = []
        monkeypatch.setattr(page, "_restore_params", lambda: called.append(True))
        page._on_page_ready()
        assert called == [True]

    def test_on_page_ready_restores_params_even_when_not_aligned(
        self, page, fresh_state, monkeypatch,
    ):
        # Parameters are inputs — they must come back before a re-run,
        # not only after aligned pulses exist.
        fresh_state._aligned_flag = False
        called: list[bool] = []
        monkeypatch.setattr(page, "_restore_params", lambda: called.append(True))
        page._on_page_ready()
        assert called == [True]


# ============================================================================
# Shift-value sign contract
# ============================================================================

class TestShiftValueSignContract:
    """Alignment shift values are signed and must survive the form.

    `_create_spinbox_widget` applies `setMinimum(0)` unless the
    property declares `dyn:hasMinValue`.  Neither shift property did,
    so Qt clamped every negative shift to 0 and the extractor's
    "value == minimum means empty" rule then reported it as None.
    Reflected shifts are typically negative, so the reflected field
    read blank while the transmitted one appeared to work.
    """

    @pytest.mark.parametrize("prop", [
        "hasTransmittedShiftValue",
        "hasReflectedShiftValue",
    ])
    def test_declares_negative_min_value(self, ontology_manager, prop):
        md = ontology_manager.get_class_metadata_for_form("dyn:AlignmentParams")
        meta = next(p for p in md.properties if p.uri.endswith(prop))
        assert meta.min_value is not None, (
            f"{prop} needs dyn:hasMinValue or the spinbox floors at 0"
        )
        assert float(meta.min_value) < 0

    @pytest.mark.parametrize("prop", [
        "hasTransmittedShiftValue",
        "hasReflectedShiftValue",
    ])
    @pytest.mark.parametrize("value", [-9999, -100, -37, -1, 0, 37, 9999])
    def test_shift_value_round_trips_through_form(
        self, qtbot, ontology_manager, prop, value,
    ):
        builder = CustomizableFormBuilder(ontology_manager)
        widget = builder.build_form(
            "https://dynamat.utep.edu/ontology#AlignmentParams"
        )
        qtbot.addWidget(widget)
        widget.show()
        builder.set_form_data(widget, {f"{DYN_NS}{prop}": value})
        got = builder.get_form_data(widget, ignore_visibility=True).get(
            f"{DYN_NS}{prop}"
        )
        assert got == value
