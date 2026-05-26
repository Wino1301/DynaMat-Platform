"""Unit tests for dynamat.gui.widgets.analysis.shared.wizard_page.

``WizardPage`` is a thin :class:`QWizardPage` subclass that adds the
state-aware contract every analysis wizard relies on: declared slot
dependencies (``REQUIRES`` / ``PROVIDES``), state injection, and a
``can_enter`` gate the composer uses to decide reachability. Tests use
the ``qtbot`` fixture from pytest-qt so each constructed page gets a
QApplication and proper teardown.

Validates that:
- The base class declares empty ``REQUIRES`` / ``PROVIDES`` tuples.
- Construction accepts an optional ``state`` and ``parent`` keyword.
- The ``state`` property round-trips the constructor argument; defaults
  to ``None`` when omitted.
- ``require_state`` returns the state when set, and raises
  ``RuntimeError`` with the class name when state is ``None`` —
  pinning the boilerplate replacement contract.
- ``can_enter`` returns ``(True, [])`` when every required slot is
  present in the state, and ``(False, missing)`` otherwise with the
  missing URIs in declaration order.
- Treats ``None`` slot values as missing (delegates through
  ``state.missing`` → ``state.has``).
- ``declared_slots`` is a classmethod returning the
  ``(REQUIRES, PROVIDES)`` pair; subclass overrides are visible
  without instantiation (the bridge-extractor introspection path).
"""

from __future__ import annotations

import pytest
from PyQt6.QtWidgets import QWidget

from dynamat.gui.widgets.analysis.shared.analysis_state import AnalysisStateBase
from dynamat.gui.widgets.analysis.shared.wizard_page import WizardPage


# ============================================================================
# Fixtures
# ============================================================================

class _BarePage(WizardPage):
    """Default REQUIRES/PROVIDES; used for stateless construction tests."""


class _GatedPage(WizardPage):
    """Two-input page used to exercise the can_enter gate."""

    REQUIRES = ("dyn:performedOn", "dyn:hasIncidentBar")
    PROVIDES = ("dyn:hasIncidentDetectionParams",)


# ============================================================================
# Class-level declarations
# ============================================================================

class TestClassAttributes:
    """REQUIRES / PROVIDES defaults + subclass overrides."""

    def test_base_requires_is_empty_tuple(self):
        assert WizardPage.REQUIRES == ()

    def test_base_provides_is_empty_tuple(self):
        assert WizardPage.PROVIDES == ()

    def test_subclass_requires_visible_on_class(self):
        assert _GatedPage.REQUIRES == (
            "dyn:performedOn", "dyn:hasIncidentBar",
        )

    def test_subclass_provides_visible_on_class(self):
        assert _GatedPage.PROVIDES == ("dyn:hasIncidentDetectionParams",)


# ============================================================================
# Construction + state property
# ============================================================================

class TestConstruction:
    """Constructor wiring; uses qtbot for QApplication."""

    def test_default_state_is_none(self, qtbot):
        page = _BarePage()
        qtbot.addWidget(page)
        assert page.state is None

    def test_state_keyword_stored(self, qtbot):
        state = AnalysisStateBase()
        page = _BarePage(state=state)
        qtbot.addWidget(page)
        assert page.state is state

    def test_parent_keyword_accepted(self, qtbot):
        parent = QWidget()
        qtbot.addWidget(parent)
        page = _BarePage(parent=parent)
        qtbot.addWidget(page)
        # Page exists and is constructed without error; parent wiring is
        # delegated to QWizardPage so we don't introspect it further.
        assert isinstance(page, WizardPage)

    def test_state_keyword_is_keyword_only(self, qtbot):
        # The constructor signature uses `*` to force keyword-only —
        # positional usage must raise TypeError.
        with pytest.raises(TypeError):
            _BarePage(AnalysisStateBase())  # type: ignore[misc]


# ============================================================================
# require_state
# ============================================================================

class TestRequireState:
    """Convenience accessor that fails loudly when state is absent."""

    def test_returns_state_when_set(self, qtbot):
        state = AnalysisStateBase()
        page = _BarePage(state=state)
        qtbot.addWidget(page)
        assert page.require_state() is state

    def test_raises_runtime_error_when_state_none(self, qtbot):
        page = _BarePage()
        qtbot.addWidget(page)
        with pytest.raises(RuntimeError):
            page.require_state()

    def test_error_message_includes_class_name(self, qtbot):
        page = _BarePage()
        qtbot.addWidget(page)
        with pytest.raises(RuntimeError, match="_BarePage"):
            page.require_state()


# ============================================================================
# can_enter
# ============================================================================

class TestCanEnter:
    """The composer's reachability gate."""

    def test_empty_requires_always_passes(self, qtbot):
        page = _BarePage()
        qtbot.addWidget(page)
        ok, missing = page.can_enter(AnalysisStateBase())
        assert ok is True
        assert missing == []

    def test_all_required_set_returns_true(self, qtbot):
        page = _GatedPage()
        qtbot.addWidget(page)
        state = AnalysisStateBase()
        state.set("dyn:performedOn", "dyn:DYNML_A356_0001")
        state.set("dyn:hasIncidentBar", "dyn:IncidentBar_SC350_8ft_0375in")
        ok, missing = page.can_enter(state)
        assert ok is True
        assert missing == []

    def test_one_missing_returns_false(self, qtbot):
        page = _GatedPage()
        qtbot.addWidget(page)
        state = AnalysisStateBase()
        state.set("dyn:performedOn", "dyn:DYNML_A356_0001")
        ok, missing = page.can_enter(state)
        assert ok is False
        assert missing == ["dyn:hasIncidentBar"]

    def test_all_missing_returns_full_list(self, qtbot):
        page = _GatedPage()
        qtbot.addWidget(page)
        ok, missing = page.can_enter(AnalysisStateBase())
        assert ok is False
        assert missing == ["dyn:performedOn", "dyn:hasIncidentBar"]

    def test_missing_preserves_declaration_order(self, qtbot):
        # Set the *second* required URI only — the missing list must
        # surface the *first* URI to keep declaration-order semantics.
        page = _GatedPage()
        qtbot.addWidget(page)
        state = AnalysisStateBase()
        state.set("dyn:hasIncidentBar", "dyn:IncidentBar_SC350_8ft_0375in")
        _, missing = page.can_enter(state)
        assert missing == ["dyn:performedOn"]

    def test_none_value_counts_as_missing(self, qtbot):
        # AnalysisStateBase.has() treats None as unset; can_enter must
        # inherit that contract via state.missing.
        page = _GatedPage()
        qtbot.addWidget(page)
        state = AnalysisStateBase()
        state.set("dyn:performedOn", None)
        state.set("dyn:hasIncidentBar", "dyn:IncidentBar_SC350_8ft_0375in")
        ok, missing = page.can_enter(state)
        assert ok is False
        assert missing == ["dyn:performedOn"]

    def test_accepts_state_distinct_from_self_state(self, qtbot):
        # The composer passes hypothetical states without mutating
        # self.state — this is what makes "probing" possible.
        page = _GatedPage(state=AnalysisStateBase())
        qtbot.addWidget(page)
        probe = AnalysisStateBase()
        probe.set("dyn:performedOn", "x")
        probe.set("dyn:hasIncidentBar", "y")
        ok, _ = page.can_enter(probe)
        assert ok is True


# ============================================================================
# declared_slots
# ============================================================================

class TestDeclaredSlots:
    """Classmethod for the wizard composer + KG bridge introspection."""

    def test_returns_requires_provides_pair(self):
        requires, provides = _GatedPage.declared_slots()
        assert requires == ("dyn:performedOn", "dyn:hasIncidentBar")
        assert provides == ("dyn:hasIncidentDetectionParams",)

    def test_base_returns_two_empty_tuples(self):
        assert WizardPage.declared_slots() == ((), ())

    def test_callable_without_instantiation(self):
        # Pins the "introspect without constructing a Qt widget"
        # contract relied on by the KG bridge extractor.
        result = _GatedPage.declared_slots()
        assert isinstance(result, tuple)
        assert len(result) == 2
