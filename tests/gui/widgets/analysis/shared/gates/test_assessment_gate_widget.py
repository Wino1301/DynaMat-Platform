"""Unit tests for dynamat.gui.widgets.analysis.shared.gates.assessment_gate_widget.

``AssessmentGateWidget`` renders every ``skos:Concept`` individual in
the ``dyn:`` namespace as a tree row in one of two groups: "Fitness
Labels" (local-name starts with ``Valid``, ``HighConfidence``,
``Consistent``, or ``Internally``) or "Diagnostic Flags". Each row
has a Required / Excluded / Ignore combo. Tests use the real
session-scoped ``ontology_manager`` so the population path exercises
the full SPARQL query against the loaded ontology.

Validates that:
- Construction populates the tree from the ontology; every concept
  URI becomes a row in ``_label_rows``.
- The two-group split classification works:
  - ``ValidForPlasticFlow`` belongs to the fitness group.
  - ``HighConfidenceForJC`` belongs to the fitness group.
  - ``ConsistentConservation`` belongs to the fitness group.
  - ``InternallyConsistent`` belongs to the fitness group.
  - A name without those prefixes (e.g. ``BarrelingDetected``)
    belongs to the diagnostic group.
- ``_is_fitness`` static method honours the four documented
  prefixes.
- Default gate is ``"—"`` (Ignore); :meth:`get_criteria` returns
  ``{}`` until at least one gate flips.
- :meth:`set_criteria` translates ``True`` → Required, ``False`` →
  Excluded; auto-expands the parent group; unknown URIs are skipped
  with a warning.
- Combos at "Ignore" are absent from :meth:`get_criteria`; only
  Required / Excluded survive.
- :meth:`clear_criteria` resets every combo back to Ignore.
- ``criteria_changed`` signal fires with the current criteria dict
  on every gate flip (set / clear).

These tests use ``qtbot`` for QApplication lifecycle and the
session-scoped ``ontology_manager`` for real ontology data.
"""

from __future__ import annotations

import pytest

from dynamat.gui.widgets.analysis.shared.gates.assessment_gate_widget import (
    AssessmentGateWidget,
)


_DYN = "https://dynamat.utep.edu/ontology#"


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def widget(qtbot, ontology_manager):
    w = AssessmentGateWidget(ontology_manager)
    qtbot.addWidget(w)
    return w


# ============================================================================
# is_fitness static helper
# ============================================================================

class TestIsFitness:

    @pytest.mark.parametrize(
        "name",
        [
            "ValidForPlasticFlow",
            "ValidForYieldStress",
            "HighConfidenceForJC",
            "ConsistentConservation",
            "InternallyConsistent",
        ],
    )
    def test_known_fitness_prefixes(self, name):
        assert AssessmentGateWidget._is_fitness(name) is True

    @pytest.mark.parametrize(
        "name",
        [
            "BarrelingDetected",
            "GenericFlag",
            "NotAFitnessLabel",
            "",
            "valid_lowercase_does_not_match",
        ],
    )
    def test_non_fitness_names(self, name):
        assert AssessmentGateWidget._is_fitness(name) is False


# ============================================================================
# Tree population
# ============================================================================

class TestPopulation:

    def test_concepts_populated_from_ontology(self, widget):
        assert len(widget._label_rows) > 0

    def test_known_fitness_concept_present(self, widget):
        uri = _DYN + "ValidForPlasticFlow"
        assert uri in widget._label_rows

    def test_group_titles_under_2_top_levels(self, widget):
        """Two groups: Fitness Labels + Diagnostic Flags (each present
        only when non-empty)."""
        tree = widget._tree
        titles = [tree.topLevelItem(i).text(0) for i in range(tree.topLevelItemCount())]
        # At least one of the documented group titles must appear; both
        # should appear given the ontology has fitness *and* diagnostic
        # concepts.
        assert "Fitness Labels" in titles
        # Diagnostic Flags is present when any non-fitness concept exists.
        # The shipped ontology has plenty (BarrelingDetected etc.)
        assert "Diagnostic Flags" in titles
        assert len(titles) == 2

    def test_fitness_concept_under_fitness_group(self, widget):
        uri = _DYN + "ValidForPlasticFlow"
        parent_text = widget._label_rows[uri]["item"].parent().text(0)
        assert parent_text == "Fitness Labels"

    def test_default_gate_is_ignore(self, widget):
        uri = _DYN + "ValidForPlasticFlow"
        assert widget._label_rows[uri]["gate_combo"].currentText() == "—"


# ============================================================================
# get_criteria / set_criteria round-trip
# ============================================================================

class TestCriteriaRoundTrip:

    def test_empty_by_default(self, widget):
        assert widget.get_criteria() == {}

    def test_set_required_appears_as_true(self, widget):
        uri = _DYN + "ValidForPlasticFlow"
        widget.set_criteria({uri: True})
        assert widget.get_criteria() == {uri: True}

    def test_set_excluded_appears_as_false(self, widget):
        uri = _DYN + "ValidForPlasticFlow"
        widget.set_criteria({uri: False})
        assert widget.get_criteria() == {uri: False}

    def test_ignored_combos_absent_from_get(self, widget):
        uri_req = _DYN + "ValidForPlasticFlow"
        uri_other = _DYN + "ValidForYieldStress"
        widget.set_criteria({uri_req: True})  # uri_other left at "—"
        criteria = widget.get_criteria()
        assert uri_req in criteria
        assert uri_other not in criteria

    def test_set_criteria_replaces_previous(self, widget):
        uri = _DYN + "ValidForPlasticFlow"
        widget.set_criteria({uri: True})
        widget.set_criteria({})
        assert widget.get_criteria() == {}

    def test_set_criteria_auto_expands_parent(self, widget):
        uri = _DYN + "ValidForPlasticFlow"
        parent = widget._label_rows[uri]["item"].parent()
        parent.setExpanded(False)
        widget.set_criteria({uri: True})
        assert parent.isExpanded() is True

    def test_set_criteria_unknown_uri_skipped(self, widget):
        uri_real = _DYN + "ValidForPlasticFlow"
        bogus = _DYN + "TotallyBogusConceptThatDoesNotExist"
        widget.set_criteria({bogus: True, uri_real: True})
        criteria = widget.get_criteria()
        assert criteria == {uri_real: True}

    def test_clear_criteria_resets_all(self, widget):
        uri_a = _DYN + "ValidForPlasticFlow"
        uri_b = _DYN + "ValidForYieldStress"
        widget.set_criteria({uri_a: True, uri_b: False})
        widget.clear_criteria()
        assert widget.get_criteria() == {}
        for row in widget._label_rows.values():
            assert row["gate_combo"].currentText() == "—"


# ============================================================================
# criteria_changed signal
# ============================================================================

class TestCriteriaChangedSignal:

    def test_signal_fires_on_set_criteria(self, widget, qtbot):
        uri = _DYN + "ValidForPlasticFlow"
        with qtbot.waitSignal(widget.criteria_changed, timeout=1000) as blocker:
            widget.set_criteria({uri: True})
        assert blocker.args[0] == {uri: True}

    def test_signal_fires_on_clear(self, widget, qtbot):
        uri = _DYN + "ValidForPlasticFlow"
        widget.set_criteria({uri: True})
        with qtbot.waitSignal(widget.criteria_changed, timeout=1000) as blocker:
            widget.clear_criteria()
        assert blocker.args[0] == {}
