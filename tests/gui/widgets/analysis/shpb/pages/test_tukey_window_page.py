"""Tests for dynamat.gui.widgets.analysis.shpb.pages.tukey_window_page.

``TukeyWindowPage`` is the optional ML-prep page in the SHPB wizard.
Applies a :class:`TukeyWindow` taper to aligned pulses, writing
``dyn:hasTukeyAlpha`` + ``dyn:hasTukeyWindowLength`` directly on
the test instance.

The heavy ``_setup_ui`` is deferred to ``initializePage`` per the
``BaseWizardPage`` template — direct construction is safe and lets
tests exercise the pure logic without launching the form builder
or plot widget.  Tests that exercise UI-dependent methods stub the
required attributes onto the page instance.

Validates that:
- Class contracts: REQUIRES carries ``dyn:hasSegmentationParams``;
  PROVIDES carries ``dyn:hasTukeyAlpha`` + ``dyn:hasTukeyWindowLength``;
  ``_state_form_field == 'tukey_form_data'``.
- Construction: title / subtitle, tukey_window starts as ``None``,
  ``form_builder`` is a ``CustomizableFormBuilder``.
- ``validatePage`` returns ``True`` always (Tukey is optional —
  documented contract).
- ``_build_page_graph`` returns ``None`` when
  ``state.tukey_form_data`` is empty.
- ``_build_page_graph`` emits ``dyn:hasTukeyAlpha`` on the test
  node when the form data is populated with ``isTukeyEnabled=True``.
- ``_build_page_graph`` omits the alpha triple when
  ``isTukeyEnabled=False``.
- ``_on_enable_changed(unchecked)`` clears ``state.tapered_pulses``
  to {} (the disable side-effect).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from PyQt6.QtCore import Qt
from rdflib import Graph, URIRef

from dynamat.gui.builders.customizable_form_builder import (
    CustomizableFormBuilder,
)
from dynamat.gui.widgets.analysis.shpb.constants import DYN_NS
from dynamat.gui.widgets.analysis.shpb.pages.tukey_window_page import (
    TukeyWindowPage,
)


@pytest.fixture
def fresh_state():
    """SHPB analysis state stub carrying just the attrs the page reads."""
    return SimpleNamespace(
        tukey_form_data={},
        aligned_pulses={},
        tapered_pulses={},
        time_vector=None,
    )


@pytest.fixture
def page(qtbot, fresh_state, ontology_manager):
    p = TukeyWindowPage(state=fresh_state, ontology_manager=ontology_manager)
    qtbot.addWidget(p)
    return p


# ============================================================================
# Class contracts
# ============================================================================

class TestClassContracts:

    def test_requires(self):
        assert TukeyWindowPage.REQUIRES == ("dyn:hasSegmentationParams",)

    def test_provides(self):
        assert set(TukeyWindowPage.PROVIDES) == {
            "dyn:hasTukeyAlpha",
            "dyn:hasTukeyWindowLength",
        }

    def test_state_form_field(self):
        assert TukeyWindowPage._state_form_field == "tukey_form_data"


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_title(self, page):
        assert page.title() == "Apply Tukey Window"

    def test_subtitle_non_empty(self, page):
        assert page.subTitle().strip() != ""

    def test_tukey_window_starts_none(self, page):
        assert page.tukey_window is None

    def test_form_builder_built(self, page):
        assert isinstance(page.form_builder, CustomizableFormBuilder)

    def test_form_widget_not_yet_built(self, page):
        # _setup_ui is deferred; the form widget is None until then.
        assert page._form_widget is None


# ============================================================================
# validatePage
# ============================================================================

class TestValidatePage:

    def test_always_returns_true(self, page, monkeypatch):
        # Tukey is optional — validatePage returns True even when the
        # window has not been applied.
        # Stub out the helpers that require _setup_ui to have run.
        monkeypatch.setattr(page, "_save_params", lambda: None)
        monkeypatch.setattr(page, "_build_page_graph", lambda: None)
        monkeypatch.setattr(page, "_record_page_graph", lambda g, page_key: None)
        monkeypatch.setattr(page, "_is_enabled", lambda: False)
        assert page.validatePage() is True

    def test_records_page_graph_when_non_none(self, page, monkeypatch):
        recorded: list[tuple[Any, str]] = []
        monkeypatch.setattr(page, "_save_params", lambda: None)
        sentinel_graph = Graph()
        monkeypatch.setattr(page, "_build_page_graph", lambda: sentinel_graph)
        monkeypatch.setattr(
            page, "_record_page_graph",
            lambda g, page_key: recorded.append((g, page_key)),
        )
        monkeypatch.setattr(page, "_is_enabled", lambda: False)
        page.validatePage()
        assert len(recorded) == 1
        assert recorded[0] == (sentinel_graph, "tukey_window")

    def test_skips_record_when_graph_none(self, page, monkeypatch):
        recorded: list = []
        monkeypatch.setattr(page, "_save_params", lambda: None)
        monkeypatch.setattr(page, "_build_page_graph", lambda: None)
        monkeypatch.setattr(
            page, "_record_page_graph",
            lambda g, page_key: recorded.append((g, page_key)),
        )
        monkeypatch.setattr(page, "_is_enabled", lambda: False)
        page.validatePage()
        # No record call when the page-graph builder returned None.
        assert recorded == []

    def test_calls_save_params(self, page, monkeypatch):
        save_calls: list = []
        monkeypatch.setattr(page, "_save_params",
                            lambda: save_calls.append(None))
        monkeypatch.setattr(page, "_build_page_graph", lambda: None)
        monkeypatch.setattr(page, "_record_page_graph",
                            lambda g, page_key: None)
        monkeypatch.setattr(page, "_is_enabled", lambda: False)
        page.validatePage()
        assert len(save_calls) == 1


# ============================================================================
# _build_page_graph
# ============================================================================

class TestBuildPageGraph:

    def test_returns_none_when_state_form_data_empty(self, page, fresh_state):
        fresh_state.tukey_form_data = {}
        assert page._build_page_graph() is None

    def test_emits_alpha_triple_when_enabled(
        self, page, fresh_state, monkeypatch,
    ):
        # Stub _instance_writer to avoid the heavy real writer path.
        ns = page.ontology_manager.namespace_manager
        writer = SimpleNamespace(ns_manager=ns)
        monkeypatch.setattr(page.__class__, "_instance_writer",
                            property(lambda self: writer))

        fresh_state.tukey_form_data = {
            f"{DYN_NS}isTukeyEnabled": True,
            f"{DYN_NS}hasTukeyAlpha": 0.5,
        }
        graph = page._build_page_graph()
        assert graph is not None
        # One triple with the alpha predicate must be present.
        alpha_predicate = URIRef(f"{DYN_NS}hasTukeyAlpha")
        alpha_triples = list(graph.triples((None, alpha_predicate, None)))
        assert len(alpha_triples) == 1
        # Numeric literal recovered cleanly.
        subj, _, obj = alpha_triples[0]
        assert float(obj) == pytest.approx(0.5, rel=1e-9)

    def test_omits_alpha_triple_when_disabled(
        self, page, fresh_state, monkeypatch,
    ):
        ns = page.ontology_manager.namespace_manager
        writer = SimpleNamespace(ns_manager=ns)
        monkeypatch.setattr(page.__class__, "_instance_writer",
                            property(lambda self: writer))

        fresh_state.tukey_form_data = {
            f"{DYN_NS}isTukeyEnabled": False,
            f"{DYN_NS}hasTukeyAlpha": 0.5,
        }
        graph = page._build_page_graph()
        assert graph is not None
        alpha_predicate = URIRef(f"{DYN_NS}hasTukeyAlpha")
        alpha_triples = list(graph.triples((None, alpha_predicate, None)))
        # Disabled -> alpha triple is omitted.
        assert len(alpha_triples) == 0

    def test_returns_none_on_writer_error(self, page, fresh_state, monkeypatch):
        # _build_page_graph wraps in try/except and returns None on error.
        # Stub _instance_writer to raise on attribute access.
        def _raising_writer(self):
            raise RuntimeError("synthetic failure")

        monkeypatch.setattr(page.__class__, "_instance_writer",
                            property(_raising_writer))
        fresh_state.tukey_form_data = {
            f"{DYN_NS}isTukeyEnabled": True,
            f"{DYN_NS}hasTukeyAlpha": 0.5,
        }
        assert page._build_page_graph() is None


# ============================================================================
# _on_enable_changed
# ============================================================================

class TestOnEnableChanged:

    def test_disable_clears_tapered_pulses(self, page, fresh_state):
        # Pre-populate tapered_pulses; disable should clear them.
        fresh_state.tapered_pulses = {
            "incident": np.array([1.0, 2.0, 3.0]),
        }
        # Stub out form_widget + plot_widget (only used on enable=True
        # side; we exercise the disable branch here).  _form_widget
        # has no relevant attrs for the unchecked branch beyond what
        # the disable side-effect needs (the alpha-field enable
        # toggle); set a dummy form_widget with the expected key map.
        page._form_widget = SimpleNamespace(form_fields={
            f"{DYN_NS}hasTukeyAlpha": SimpleNamespace(
                widget=MagicMock(setEnabled=lambda *_a, **_kw: None),
            ),
        })
        page.plot_widget = None

        page._on_enable_changed(Qt.CheckState.Unchecked.value)
        assert fresh_state.tapered_pulses == {}

    def test_enable_keeps_tapered_pulses(self, page, fresh_state):
        # Pre-populate tapered_pulses; enable path leaves them alone.
        fresh_state.tapered_pulses = {
            "incident": np.array([1.0, 2.0, 3.0]),
        }
        page._form_widget = SimpleNamespace(form_fields={
            f"{DYN_NS}hasTukeyAlpha": SimpleNamespace(
                widget=MagicMock(setEnabled=lambda *_a, **_kw: None),
            ),
        })
        page.plot_widget = None

        page._on_enable_changed(Qt.CheckState.Checked.value)
        # tapered_pulses untouched by the enable path.
        assert "incident" in fresh_state.tapered_pulses
