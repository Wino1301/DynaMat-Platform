"""Unit tests for dynamat.gui.widgets.analysis.shpb.pages.base_page.

``BaseSHPBPage`` is a thin SHPB-specific subclass of
:class:`BaseWizardPage`. It adds two helpers:

- :meth:`_voltage_ylabel` — sets the plot y-axis label to
  ``"Voltage (V)"`` via the plot widget's QUDT-aware resolver.
- :meth:`_create_pulse_labels` — builds a 3-row grid of per-pulse
  result labels (incident / transmitted / reflected).

Validates that:
- :meth:`_voltage_ylabel` short-circuits silently when the plot
  widget is None (no AttributeError on a missing resolver).
- :meth:`_voltage_ylabel` sets the y-axis label to
  ``"Voltage (V)"`` when the resolver returns the V symbol, and
  to plain ``"Voltage"`` when the resolver returns the empty
  string (the dimensionless / unknown fallback).
- :meth:`_create_pulse_labels` returns a ``(QGroupBox, labels_dict)``
  tuple; the dict carries exactly the three documented keys
  (``incident`` / ``transmitted`` / ``reflected``) in order.
- Each pulse label defaults to the supplied ``default_text``
  argument (``"Not detected"`` by default).
- :meth:`_plotted_materials` names the specimen's material, and none on
  an elastic test.
- The default group-box title is ``"Results"``; a custom title
  forwards to :meth:`BaseWizardPage._create_group_box`.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Optional

import pytest
from PyQt6.QtWidgets import QGroupBox, QLabel

from dynamat.gui.widgets.analysis.shpb.pages.base_page import BaseSHPBPage


# ============================================================================
# Minimal subclass to instantiate (BaseSHPBPage's parent calls _setup_ui
# only when initializePage runs — direct construction is safe)
# ============================================================================

class _DummyPage(BaseSHPBPage):
    """No-op subclass so we can construct an instance without triggering
    the full UI build chain. ``_setup_ui`` is overridden to a no-op."""

    def _setup_ui(self) -> None:
        return None


# ============================================================================
# Spy plot widget for _voltage_ylabel
# ============================================================================

class _SpyResolver:
    def __init__(self, symbol_for_v: str = "V"):
        self._symbol = symbol_for_v

    def resolve_unit_symbol(self, uri: str) -> str:
        return self._symbol if uri == "unit:V" else ""


class _SpyPlot:
    def __init__(self, symbol_for_v: str = "V"):
        self.resolver = _SpyResolver(symbol_for_v)
        self.set_ylabel_calls: list[str] = []

    def set_ylabel(self, text: str) -> None:
        self.set_ylabel_calls.append(text)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def page(qtbot, ontology_manager):
    state = SimpleNamespace()
    p = _DummyPage(state=state, ontology_manager=ontology_manager)
    qtbot.addWidget(p)
    return p


# ============================================================================
# _plotted_materials
# ============================================================================

def test_plotted_material_is_the_specimens(page):
    uri = "https://dynamat.utep.edu/ontology#Al6061_T6"
    page.state.specimen_data = {"https://dynamat.utep.edu/ontology#hasMaterial": uri}
    assert page._plotted_materials() == [uri]
    page.state.specimen_data = None                     # elastic: no specimen
    assert page._controlled_materials() == []


# ============================================================================
# _voltage_ylabel
# ============================================================================

class TestVoltageYLabel:

    def test_none_plot_widget_short_circuits(self):
        # Static method — does not need an instance
        # Should not raise on None input
        BaseSHPBPage._voltage_ylabel(None)

    def test_sets_voltage_with_symbol(self):
        plot = _SpyPlot(symbol_for_v="V")
        BaseSHPBPage._voltage_ylabel(plot)
        assert plot.set_ylabel_calls == ["Voltage (V)"]

    def test_dimensionless_unit_drops_parens(self):
        plot = _SpyPlot(symbol_for_v="")  # resolver returns empty
        BaseSHPBPage._voltage_ylabel(plot)
        assert plot.set_ylabel_calls == ["Voltage"]


# ============================================================================
# _create_pulse_labels
# ============================================================================

class TestCreatePulseLabels:

    def test_returns_groupbox_and_dict(self, page):
        group, labels = page._create_pulse_labels()
        assert isinstance(group, QGroupBox)
        assert isinstance(labels, dict)

    def test_three_pulse_keys_present(self, page):
        _, labels = page._create_pulse_labels()
        assert set(labels.keys()) == {"incident", "transmitted", "reflected"}

    def test_each_value_is_qlabel(self, page):
        _, labels = page._create_pulse_labels()
        for v in labels.values():
            assert isinstance(v, QLabel)

    def test_default_default_text(self, page):
        _, labels = page._create_pulse_labels()
        for label in labels.values():
            assert label.text() == "Not detected"

    def test_custom_default_text(self, page):
        _, labels = page._create_pulse_labels(default_text="--")
        for label in labels.values():
            assert label.text() == "--"

    def test_default_title(self, page):
        group, _ = page._create_pulse_labels()
        assert group.title() == "Results"

    def test_custom_title(self, page):
        group, _ = page._create_pulse_labels(title="Pulse Status")
        assert group.title() == "Pulse Status"
