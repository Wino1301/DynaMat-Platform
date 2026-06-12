"""Unit tests for dynamat.gui.widgets.base.entity_selector.filter_panel.

``FilterPanel`` provides filter dropdowns + an optional search box +
an optional refresh button for the entity selector. Combo options
come from the ontology (instances of each filter property's range
class) or are populated manually via :meth:`populate_filter_options`.

Validates that:
- Construction wires one ``QComboBox`` per ``filter_property`` and
  honours ``show_search_box`` / ``show_refresh_button`` toggles.
- Each combo starts with a single ``"All <Label>s"`` entry whose
  ``itemData`` is ``None``.
- :meth:`_infer_range_class` rewrites ``hasX`` →
  ``<namespace>X`` and returns ``None`` for non-fragment URIs or
  properties that do not start with ``"has"``.
- :meth:`populate_filter_options` appends entries after the "All"
  row, preserves the prior selection by data round-trip, and warns
  + no-ops on an unknown property URI.
- :meth:`load_filter_options_from_ontology` populates ``dyn:hasMaterial``
  with the real ontology individuals (against the session
  ``ontology_manager`` fixture); without an ontology manager it
  warns and is a no-op.
- :meth:`get_filter_values` returns only properties whose value is
  not ``None`` (i.e. excludes the "All" rows).
- :meth:`set_filter_values` round-trips known URIs and silently
  skips unknown ones.
- :meth:`clear_filters` resets every combo to index 0 and clears
  the search box.
- :meth:`get_search_text` / :meth:`set_search_text` round-trip.
- :meth:`set_ontology_manager` re-runs ``load_filter_options_from_ontology``.
- ``filters_changed`` / ``search_changed`` / ``refresh_requested``
  signals fire from the corresponding sub-widget interactions.
"""

from __future__ import annotations

import pytest

from dynamat.gui.widgets.base.entity_selector.entity_selector_config import (
    EntitySelectorConfig,
)
from dynamat.gui.widgets.base.entity_selector.filter_panel import FilterPanel


_DYN = "https://dynamat.utep.edu/ontology#"


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def filter_config():
    return EntitySelectorConfig(
        class_uri="dyn:Specimen",
        filter_properties=["dyn:hasMaterial"],
    )


@pytest.fixture
def empty_filter_config():
    return EntitySelectorConfig(class_uri="dyn:Specimen")


@pytest.fixture
def panel(qtbot, filter_config):
    p = FilterPanel(filter_config)
    qtbot.addWidget(p)
    return p


@pytest.fixture
def ontology_panel(qtbot, filter_config, ontology_manager):
    p = FilterPanel(filter_config, ontology_manager=ontology_manager)
    qtbot.addWidget(p)
    return p


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_combo_per_filter_property(self, panel):
        assert _DYN + "hasMaterial" in panel._filter_combos

    def test_combo_starts_with_all_option(self, panel):
        combo = panel._filter_combos[_DYN + "hasMaterial"]
        assert combo.count() == 1
        assert combo.itemData(0) is None
        assert "All" in combo.itemText(0)

    def test_search_box_shown_by_default(self, panel):
        assert panel._search_box is not None

    def test_refresh_button_shown_by_default(self, panel):
        assert panel._refresh_button is not None

    def test_show_search_box_false_hides(self, qtbot):
        cfg = EntitySelectorConfig(class_uri="dyn:X", show_search_box=False)
        p = FilterPanel(cfg)
        qtbot.addWidget(p)
        assert p._search_box is None

    def test_show_refresh_button_false_hides(self, qtbot):
        cfg = EntitySelectorConfig(class_uri="dyn:X", show_refresh_button=False)
        p = FilterPanel(cfg)
        qtbot.addWidget(p)
        assert p._refresh_button is None

    def test_no_filter_properties_yields_no_combos(self, qtbot, empty_filter_config):
        p = FilterPanel(empty_filter_config)
        qtbot.addWidget(p)
        assert p._filter_combos == {}


# ============================================================================
# _infer_range_class
# ============================================================================

class TestInferRangeClass:

    def test_has_prefix_rewrites_to_class(self, panel):
        result = panel._infer_range_class(_DYN + "hasMaterial")
        assert result == _DYN + "Material"

    def test_has_prefix_with_compound_name(self, panel):
        result = panel._infer_range_class(_DYN + "hasOriginalLength")
        assert result == _DYN + "OriginalLength"

    def test_non_has_prefix_returns_none(self, panel):
        assert panel._infer_range_class(_DYN + "Stress") is None

    def test_uri_without_fragment_returns_none(self, panel):
        # No '#' separator
        assert panel._infer_range_class("dyn:hasMaterial") is None


# ============================================================================
# _lookup_range_class — reads rdfs:range from the ontology graph
# ============================================================================

class TestLookupRangeClass:
    """The authoritative resolver, used in front of the naive
    hasX → X inference.  Exercises properties whose declared
    ``rdfs:range`` does *not* match the inference shortcut so the
    fix is regression-tested at the boundary."""

    @pytest.mark.parametrize("prop_local,expected_range_local", [
        # Filter properties whose range disagrees with hasX → X.
        ("usedDesign", "GeometryDesign"),
        ("hasModelBatch", "SpecimenBatchID"),
        ("hasModelShape", "Shape"),
        ("hasDesignMaterial", "Material"),
    ])
    def test_returns_declared_range(
        self, ontology_panel, prop_local, expected_range_local,
    ):
        result = ontology_panel._lookup_range_class(_DYN + prop_local)
        assert result == _DYN + expected_range_local

    def test_unknown_property_returns_none(self, ontology_panel):
        assert ontology_panel._lookup_range_class(_DYN + "noSuchProperty_42") is None

    def test_no_ontology_manager_returns_none(self, panel):
        # Default ``panel`` fixture has no ontology_manager bound —
        # the resolver must return None instead of raising.
        assert panel.ontology_manager is None
        assert panel._lookup_range_class(_DYN + "usedDesign") is None


# ============================================================================
# populate_filter_options
# ============================================================================

class TestPopulateFilterOptions:

    def test_options_appended_after_all(self, panel):
        panel.populate_filter_options(
            "dyn:hasMaterial",
            [(_DYN + "SS316", "SS316"), (_DYN + "Al6061T6", "Al6061T6")],
        )
        combo = panel._filter_combos[_DYN + "hasMaterial"]
        # 1 (All) + 2 options = 3
        assert combo.count() == 3
        assert combo.itemText(1) == "SS316"
        assert combo.itemData(1) == _DYN + "SS316"

    def test_unknown_property_uri_logs_warning_and_noops(self, panel, caplog):
        import logging
        with caplog.at_level(logging.WARNING):
            panel.populate_filter_options(
                "dyn:hasNotReal",
                [(_DYN + "X", "X")],
            )
        # No new combos created
        assert _DYN + "hasNotReal" not in panel._filter_combos
        assert any("hasNotReal" in r.message for r in caplog.records)

    def test_selection_preserved_across_repopulate(self, panel):
        panel.populate_filter_options(
            "dyn:hasMaterial",
            [(_DYN + "SS316", "SS316"), (_DYN + "Al6061T6", "Al6061T6")],
        )
        combo = panel._filter_combos[_DYN + "hasMaterial"]
        combo.setCurrentIndex(1)  # SS316
        # Repopulate with overlapping options
        panel.populate_filter_options(
            "dyn:hasMaterial",
            [(_DYN + "SS316", "SS316"), (_DYN + "Cu", "Cu")],
        )
        # SS316 selection survived
        assert combo.currentData() == _DYN + "SS316"

    def test_selection_dropped_when_option_removed(self, panel):
        panel.populate_filter_options(
            "dyn:hasMaterial",
            [(_DYN + "SS316", "SS316")],
        )
        combo = panel._filter_combos[_DYN + "hasMaterial"]
        combo.setCurrentIndex(1)
        # Repopulate WITHOUT SS316
        panel.populate_filter_options(
            "dyn:hasMaterial",
            [(_DYN + "Al6061T6", "Al6061T6")],
        )
        # Selection falls back to current (combo defaults to whichever
        # index remains after removal — pin "no longer SS316").
        assert combo.currentData() != _DYN + "SS316"


# ============================================================================
# load_filter_options_from_ontology (real ontology)
# ============================================================================

class TestLoadFromOntology:

    def test_no_manager_warns_and_noops(self, panel, caplog):
        import logging
        with caplog.at_level(logging.WARNING):
            panel.load_filter_options_from_ontology()
        combo = panel._filter_combos[_DYN + "hasMaterial"]
        assert combo.count() == 1  # only "All"
        assert any("ontology manager" in r.message.lower() for r in caplog.records)

    def test_populates_material_options_against_real_ontology(
        self, ontology_panel, require_user_materials,
    ):
        ontology_panel.load_filter_options_from_ontology()
        combo = ontology_panel._filter_combos[_DYN + "hasMaterial"]
        # > 1 means real materials were appended after the "All" entry.
        assert combo.count() > 1

    def test_options_sorted_alphabetically(self, ontology_panel):
        ontology_panel.load_filter_options_from_ontology()
        combo = ontology_panel._filter_combos[_DYN + "hasMaterial"]
        labels = [combo.itemText(i) for i in range(1, combo.count())]
        assert labels == sorted(labels)


# ============================================================================
# get/set_filter_values / clear
# ============================================================================

class TestFilterValuesRoundTrip:

    def test_empty_dict_when_only_all_selected(self, panel):
        panel.populate_filter_options(
            "dyn:hasMaterial",
            [(_DYN + "SS316", "SS316")],
        )
        assert panel.get_filter_values() == {}

    def test_get_filter_values_after_selection(self, panel):
        panel.populate_filter_options(
            "dyn:hasMaterial",
            [(_DYN + "SS316", "SS316")],
        )
        combo = panel._filter_combos[_DYN + "hasMaterial"]
        combo.setCurrentIndex(1)
        assert panel.get_filter_values() == {_DYN + "hasMaterial": _DYN + "SS316"}

    def test_set_filter_values_round_trip(self, panel):
        panel.populate_filter_options(
            "dyn:hasMaterial",
            [(_DYN + "SS316", "SS316"), (_DYN + "Al6061T6", "Al6061T6")],
        )
        panel.set_filter_values({"dyn:hasMaterial": _DYN + "Al6061T6"})
        assert panel.get_filter_values() == {_DYN + "hasMaterial": _DYN + "Al6061T6"}

    def test_set_filter_values_unknown_property_skipped(self, panel):
        # Should not raise
        panel.set_filter_values({"dyn:hasNotReal": "x"})

    def test_set_filter_values_unknown_data_value_leaves_default(self, panel):
        panel.populate_filter_options(
            "dyn:hasMaterial",
            [(_DYN + "SS316", "SS316")],
        )
        panel.set_filter_values({"dyn:hasMaterial": _DYN + "NotPresent"})
        # Combo stays at default "All" (index 0 — data None)
        combo = panel._filter_combos[_DYN + "hasMaterial"]
        assert combo.currentData() is None

    def test_clear_filters_resets_combos_and_search(self, panel):
        panel.populate_filter_options(
            "dyn:hasMaterial",
            [(_DYN + "SS316", "SS316")],
        )
        combo = panel._filter_combos[_DYN + "hasMaterial"]
        combo.setCurrentIndex(1)
        panel._search_box.setText("query")
        panel.clear_filters()
        assert combo.currentIndex() == 0
        assert panel._search_box.text() == ""


# ============================================================================
# search box
# ============================================================================

class TestSearchBox:

    def test_get_search_text_default_empty(self, panel):
        assert panel.get_search_text() == ""

    def test_set_search_text_round_trips(self, panel):
        panel.set_search_text("foo")
        assert panel.get_search_text() == "foo"

    def test_set_search_text_no_box_safe(self, qtbot):
        cfg = EntitySelectorConfig(class_uri="dyn:X", show_search_box=False)
        p = FilterPanel(cfg)
        qtbot.addWidget(p)
        # Should not raise even though _search_box is None
        p.set_search_text("foo")
        assert p.get_search_text() == ""


# ============================================================================
# set_ontology_manager
# ============================================================================

class TestSetOntologyManager:

    def test_set_triggers_reload(self, panel, ontology_manager, require_user_materials):
        # Panel started without a manager; combo only has "All".
        combo = panel._filter_combos[_DYN + "hasMaterial"]
        assert combo.count() == 1
        panel.set_ontology_manager(ontology_manager)
        assert combo.count() > 1
        assert panel.ontology_manager is ontology_manager


# ============================================================================
# Signals
# ============================================================================

class TestSignals:

    def test_filters_changed_on_combo_index(self, panel, qtbot):
        panel.populate_filter_options(
            "dyn:hasMaterial",
            [(_DYN + "SS316", "SS316")],
        )
        combo = panel._filter_combos[_DYN + "hasMaterial"]
        with qtbot.waitSignal(panel.filters_changed, timeout=1000) as blocker:
            combo.setCurrentIndex(1)
        assert blocker.args[0] == {_DYN + "hasMaterial": _DYN + "SS316"}

    def test_search_changed_signal(self, panel, qtbot):
        with qtbot.waitSignal(panel.search_changed, timeout=1000) as blocker:
            panel._search_box.setText("query")
        assert blocker.args[0] == "query"

    def test_refresh_requested_signal(self, panel, qtbot):
        with qtbot.waitSignal(panel.refresh_requested, timeout=1000):
            panel._refresh_button.click()
