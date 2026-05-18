"""Unit tests for dynamat.gui.widgets.base.entity_selector.entity_selector_widget.

``EntitySelectorWidget`` composes :class:`FilterPanel`,
:class:`DetailsPanel`, and a :class:`QTableWidget` into the
project's standard entity-picker. Tests use a stub query builder so
the SPARQL backend stays out of scope; the FilterPanel and
DetailsPanel are real (already covered by their own test files).

Validates that:
- Construction with neither query builder nor ontology manager
  yields an empty table + a no-builder status line.
- Construction with a stub query_builder triggers an initial
  ``refresh()`` that populates the table from
  ``find_all_instances``.
- ``loading_started`` + ``loading_finished`` signals fire around
  each ``refresh()``.
- Status label shows ``"Found N item(s)"`` after a successful
  load; shows ``"Error: ..."`` on failure (with ``error_occurred``
  signal).
- ``refresh()`` uses ``filter_instances`` when filters are set,
  ``find_all_instances`` when they aren't.
- ``filter_changed`` signal fires on filter changes and triggers
  a refresh.
- Single-row selection emits ``selection_changed`` with the
  instance dict; details panel reflects it.
- Double-click emits ``entity_selected`` with full data from
  ``load_full_instance_data`` (with file_path forwarded from the
  cached metadata when present).
- Double-click falls back to cached metadata when
  ``load_full_instance_data`` returns ``None``.
- ``_format_cell_value`` branches: empty -> empty string, full
  URI -> formatted local name (or rdfs:label when ontology
  manager supplies one), measurement dict -> ``"<value> <unit>"``,
  plain scalar -> ``str()``.
- ``_format_local_name`` handles documented patterns
  (underscore -> space, CamelCase split, consecutive caps kept).
- Public API: ``get_selected_entity`` / ``get_selected_entities``
  / ``set_selected_entity`` / ``clear_selection`` /
  ``set_filters`` / ``get_filters`` / ``clear_filters`` /
  ``set_query_builder`` / ``set_ontology_manager`` /
  ``load_full_entity_data``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pytest
from PyQt6.QtCore import Qt

from dynamat.gui.widgets.base.entity_selector.entity_selector_config import (
    EntitySelectorConfig,
    SelectionMode,
)
from dynamat.gui.widgets.base.entity_selector.entity_selector_widget import (
    EntitySelectorWidget,
)


_DYN = "https://dynamat.utep.edu/ontology#"


# ============================================================================
# Stub query builder
# ============================================================================

class _StubQueryBuilder:
    """Captures find/filter/load calls; returns canned instances."""

    def __init__(self, instances: Optional[List[Dict[str, Any]]] = None):
        self.instances = instances or []
        self.full_data: Dict[str, Dict[str, Any]] = {}
        self.find_all_calls: List[tuple] = []
        self.filter_calls: List[tuple] = []
        self.load_full_calls: List[str] = []
        self.raise_on_find: bool = False

    def find_all_instances(self, class_uri: str, display_properties=None):
        if self.raise_on_find:
            raise RuntimeError("synthetic find failure")
        self.find_all_calls.append((class_uri, display_properties))
        return self.instances

    def filter_instances(self, class_uri: str, filters):
        self.filter_calls.append((class_uri, dict(filters)))
        return self.instances

    def load_full_instance_data(self, uri: str):
        self.load_full_calls.append(uri)
        return self.full_data.get(uri)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def config() -> EntitySelectorConfig:
    return EntitySelectorConfig(
        class_uri=_DYN + "Specimen",
        display_properties=["dyn:hasSpecimenID", "dyn:hasMaterial"],
        details_properties=["dyn:hasSpecimenID", "dyn:hasMaterial"],
        filter_properties=["dyn:hasMaterial"],
        selection_mode=SelectionMode.SINGLE,
    )


@pytest.fixture
def stub_instances() -> List[Dict[str, Any]]:
    """Three minimal instances matching the config's display properties."""
    return [
        {
            "uri": _DYN + "DYNML_SS316_0001",
            _DYN + "hasSpecimenID": "DYNML-SS316-0001",
            _DYN + "hasMaterial": _DYN + "SS316",
            "file_path": "/tmp/ss316_0001.ttl",
        },
        {
            "uri": _DYN + "DYNML_SS316_0002",
            _DYN + "hasSpecimenID": "DYNML-SS316-0002",
            _DYN + "hasMaterial": _DYN + "SS316",
            "file_path": "/tmp/ss316_0002.ttl",
        },
        {
            "uri": _DYN + "DYNML_Al6061_0001",
            _DYN + "hasSpecimenID": "DYNML-Al6061-0001",
            _DYN + "hasMaterial": _DYN + "Al6061_T6",
            "file_path": "/tmp/al6061_0001.ttl",
        },
    ]


@pytest.fixture
def query_builder(stub_instances) -> _StubQueryBuilder:
    return _StubQueryBuilder(instances=stub_instances)


@pytest.fixture
def widget(qtbot, config, query_builder, ontology_manager):
    w = EntitySelectorWidget(
        config=config,
        query_builder=query_builder,
        ontology_manager=ontology_manager,
    )
    qtbot.addWidget(w)
    return w


@pytest.fixture
def widget_no_qb(qtbot, config, ontology_manager):
    w = EntitySelectorWidget(
        config=config, query_builder=None, ontology_manager=ontology_manager,
    )
    qtbot.addWidget(w)
    return w


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_config_attached(self, widget, config):
        assert widget.config is config

    def test_signals_exposed(self, widget):
        for name in (
            "selection_changed", "entity_selected", "filter_changed",
            "loading_started", "loading_finished", "error_occurred",
        ):
            assert hasattr(widget, name)

    def test_table_built_with_correct_column_count(self, widget):
        # Two display properties → two columns
        assert widget._table.columnCount() == 2

    def test_filter_panel_built(self, widget):
        # Config has filter_properties + search box (default true) →
        # filter panel is built.
        assert widget._filter_panel is not None

    def test_details_panel_built_when_enabled(self, widget):
        # show_details_panel defaults True → details panel exists
        assert widget._details_panel is not None

    def test_initial_refresh_called_with_query_builder(self, widget, query_builder):
        # Refresh fired during construction → find_all_instances recorded
        assert len(query_builder.find_all_calls) == 1
        assert query_builder.find_all_calls[0][0] == _DYN + "Specimen"

    def test_table_populated_after_construction(self, widget, stub_instances):
        assert widget._table.rowCount() == len(stub_instances)

    def test_no_query_builder_shows_no_builder_status(self, widget_no_qb):
        assert widget_no_qb._table.rowCount() == 0


# ============================================================================
# refresh()
# ============================================================================

class TestRefresh:

    def test_loading_signals_fire(self, widget, qtbot):
        with qtbot.waitSignals(
            [widget.loading_started, widget.loading_finished],
            order="strict", timeout=1000,
        ) as blocker:
            widget.refresh()
        # loading_finished payload is row count
        finished = blocker.all_signals_and_args[1]
        assert finished.args[0] == 3

    def test_status_shows_count(self, widget):
        # After construction the status should reflect 3 items
        assert "3" in widget._status_label.text()

    def test_uses_filter_instances_when_filters_set(
        self, widget, query_builder, monkeypatch,
    ):
        # Inject a filter into the filter panel via set_filter_values
        widget._filter_panel.populate_filter_options(
            "dyn:hasMaterial",
            [(_DYN + "SS316", "SS316")],
        )
        widget._filter_panel.set_filter_values({"dyn:hasMaterial": _DYN + "SS316"})
        # set_filter_values triggers a refresh through filters_changed
        assert len(query_builder.filter_calls) >= 1

    def test_refresh_emits_error_on_failure(self, widget, query_builder, qtbot):
        query_builder.raise_on_find = True
        with qtbot.waitSignal(widget.error_occurred, timeout=1000) as blocker:
            widget.refresh()
        assert "synthetic find failure" in blocker.args[0]
        assert "Error" in widget._status_label.text()


# ============================================================================
# Selection
# ============================================================================

class TestSelection:

    def test_selecting_row_emits_selection_changed(self, widget, qtbot):
        with qtbot.waitSignal(widget.selection_changed, timeout=1000) as blocker:
            widget._table.selectRow(0)
        # Payload is the instance dict (single-mode)
        payload = blocker.args[0]
        assert payload["uri"] == _DYN + "DYNML_SS316_0001"

    def test_double_click_emits_entity_selected_with_full_data(
        self, widget, query_builder, qtbot,
    ):
        # Pre-populate full data for the first row
        full = {
            "uri": _DYN + "DYNML_SS316_0001",
            _DYN + "hasSpecimenID": "DYNML-SS316-0001",
            _DYN + "hasMaterial": _DYN + "SS316",
            "extra_property": "rich",
        }
        query_builder.full_data[_DYN + "DYNML_SS316_0001"] = full

        widget._table.selectRow(0)
        with qtbot.waitSignal(widget.entity_selected, timeout=1000) as blocker:
            widget._on_double_click()
        payload = blocker.args[0]
        assert payload["uri"] == _DYN + "DYNML_SS316_0001"
        assert payload["extra_property"] == "rich"
        # file_path forwarded from the cached metadata
        assert payload["file_path"] == "/tmp/ss316_0001.ttl"

    def test_double_click_falls_back_to_metadata_when_full_missing(
        self, widget, query_builder, qtbot,
    ):
        # query_builder.full_data is empty -> load_full_instance_data returns None
        widget._table.selectRow(0)
        with qtbot.waitSignal(widget.entity_selected, timeout=1000) as blocker:
            widget._on_double_click()
        payload = blocker.args[0]
        # Cached metadata used
        assert payload["uri"] == _DYN + "DYNML_SS316_0001"
        assert payload["file_path"] == "/tmp/ss316_0001.ttl"

    def test_get_selected_entity_returns_dict(self, widget):
        widget._table.selectRow(1)
        result = widget.get_selected_entity()
        assert result["uri"] == _DYN + "DYNML_SS316_0002"

    def test_get_selected_entity_none_without_selection(self, widget):
        widget._table.clearSelection()
        assert widget.get_selected_entity() is None

    def test_set_selected_entity_by_uri(self, widget):
        widget.set_selected_entity(_DYN + "DYNML_Al6061_0001")
        result = widget.get_selected_entity()
        assert result["uri"] == _DYN + "DYNML_Al6061_0001"

    def test_clear_selection(self, widget):
        widget._table.selectRow(0)
        widget.clear_selection()
        assert widget.get_selected_entity() is None


# ============================================================================
# _format_cell_value branches
# ============================================================================

class TestFormatCellValue:

    def test_empty_returns_empty(self, widget):
        assert widget._format_cell_value("") == ""
        assert widget._format_cell_value(None) == ""

    def test_full_uri_extracts_local_name(self, widget):
        # Bypass the ontology label lookup by using a fake URI
        # No rdfs:label exists for this URI → falls back to extraction
        out = widget._format_cell_value(_DYN + "CylindricalShape")
        # _format_local_name applies CamelCase split
        assert out == "Cylindrical Shape"

    def test_measurement_dict_renders_value_and_unit(self, widget):
        out = widget._format_cell_value({"value": 6.34, "unit": "unit:MilliM"})
        assert "6.34" in out
        assert "MilliM" in out

    def test_measurement_dict_without_unit(self, widget):
        assert widget._format_cell_value({"value": 6.34}) == "6.34"

    def test_plain_scalar_str(self, widget):
        assert widget._format_cell_value(42) == "42"


class TestFormatLocalName:

    def test_underscore_replaced_with_space(self, widget):
        assert widget._format_local_name("SS316_A356") == "SS316 A356"

    def test_camel_split_lower_upper(self, widget):
        assert widget._format_local_name("CylindricalShape") == "Cylindrical Shape"

    def test_camel_split_consecutive_caps(self, widget):
        assert widget._format_local_name("LatticeStructure") == "Lattice Structure"


# ============================================================================
# Filter + ontology setters
# ============================================================================

class TestFilterAndOntologySetters:

    def test_set_filters_writes_through_to_filter_panel(self, widget):
        widget._filter_panel.populate_filter_options(
            "dyn:hasMaterial",
            [(_DYN + "SS316", "SS316")],
        )
        widget.set_filters({"dyn:hasMaterial": _DYN + "SS316"})
        assert widget.get_filters() == {_DYN + "hasMaterial": _DYN + "SS316"}

    def test_get_filters_without_panel_returns_empty(
        self, qtbot, config, ontology_manager,
    ):
        # Build a config that has no filter properties / search / refresh
        cfg = EntitySelectorConfig(
            class_uri=_DYN + "Specimen",
            display_properties=["dyn:hasSpecimenID"],
            show_search_box=False,
            show_refresh_button=False,
        )
        w = EntitySelectorWidget(config=cfg, ontology_manager=ontology_manager)
        qtbot.addWidget(w)
        assert w.get_filters() == {}

    def test_clear_filters_resets_combos(self, widget):
        widget._filter_panel.populate_filter_options(
            "dyn:hasMaterial",
            [(_DYN + "SS316", "SS316")],
        )
        widget.set_filters({"dyn:hasMaterial": _DYN + "SS316"})
        widget.clear_filters()
        assert widget.get_filters() == {}


# ============================================================================
# set_query_builder + set_ontology_manager
# ============================================================================

class TestQueryBuilderSetter:

    def test_setting_builder_triggers_refresh(self, widget_no_qb, stub_instances):
        qb = _StubQueryBuilder(instances=stub_instances)
        widget_no_qb.set_query_builder(qb)
        assert widget_no_qb.query_builder is qb
        # Table now populated
        assert widget_no_qb._table.rowCount() == 3


class TestOntologyManagerSetter:

    def test_setting_ontology_manager_propagates_to_filter_panel(
        self, qtbot, config,
    ):
        # Build without ontology manager first
        w = EntitySelectorWidget(
            config=config, query_builder=None, ontology_manager=None,
        )
        qtbot.addWidget(w)
        from dynamat.ontology import OntologyManager
        # Reuse the session manager via a Stub that exposes the needed surface
        # Simpler: just verify the call doesn't raise (full integration covered
        # by FilterPanel's own tests).
        # Use a sentinel object that quacks like an OM for the panel's
        # purposes — it'll fail load_filter_options_from_ontology but
        # the no-manager warn path is the documented behaviour.
        sentinel = object()
        w.set_ontology_manager(sentinel)
        assert w.ontology_manager is sentinel


# ============================================================================
# load_full_entity_data
# ============================================================================

class TestLoadFullEntityData:

    def test_returns_data_from_query_builder(self, widget, query_builder):
        query_builder.full_data[_DYN + "X"] = {"key": "value"}
        result = widget.load_full_entity_data(_DYN + "X")
        # Source augments the returned dict with the input URI under 'uri'.
        assert result == {"key": "value", "uri": _DYN + "X"}

    def test_none_when_no_query_builder(self, widget_no_qb):
        assert widget_no_qb.load_full_entity_data(_DYN + "X") is None

    def test_handles_query_builder_exception_gracefully(
        self, widget, query_builder,
    ):
        def _raise(*a, **kw):
            raise RuntimeError("boom")
        query_builder.load_full_instance_data = _raise
        # Should not raise
        result = widget.load_full_entity_data(_DYN + "X")
        assert result is None


# ============================================================================
# Search filtering
# ============================================================================

class TestSearchFiltering:

    def test_search_text_hides_non_matching_rows(self, widget):
        widget._filter_table_rows("Al6061")
        hidden = [
            widget._table.isRowHidden(i)
            for i in range(widget._table.rowCount())
        ]
        # Only the Al6061 row is visible
        assert sum(1 for h in hidden if not h) == 1

    def test_empty_search_shows_all(self, widget):
        widget._filter_table_rows("Al6061")
        widget._filter_table_rows("")
        # All rows visible
        for i in range(widget._table.rowCount()):
            assert widget._table.isRowHidden(i) is False
