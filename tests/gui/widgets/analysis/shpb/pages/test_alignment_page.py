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
- ``_restore_log_display`` short-circuits when state empty or
  log_display None; emits the documented summary lines when
  shift values present; appends front-index + linear-region
  lines when front_idx + incident pulse are present.
"""

from __future__ import annotations

import logging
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

    def test_aligner_starts_none(self, page):
        assert page.aligner is None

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

    def test_appends_front_index_and_linear_region_when_present(
        self, page, fresh_state, qtbot,
    ):
        fresh_state.alignment_form_data = {
            f"{DYN_NS}hasTransmittedShiftValue": 12,
            f"{DYN_NS}hasReflectedShiftValue": -3,
            f"{DYN_NS}hasFrontIndex": 1000,
            f"{DYN_NS}hasKLinear": 0.35,
        }
        fresh_state.aligned_pulses = {
            "incident": np.zeros(10000),
        }
        page.log_display = QPlainTextEdit()
        qtbot.addWidget(page.log_display)
        page._restore_log_display()
        text = page.log_display.toPlainText()
        assert "Front index:" in text
        # Linear region = front_idx + k_linear * len(incident) = 1000 + 3500 = 4500
        assert "[1000, 4500]" in text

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
