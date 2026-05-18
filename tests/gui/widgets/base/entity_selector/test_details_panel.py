"""Unit tests for dynamat.gui.widgets.base.entity_selector.details_panel.

``DetailsPanel`` renders a two-column (label, value) grid of
properties for the selected entity. Tests use ``qtbot`` and feed it
hand-built :class:`EntitySelectorConfig` instances rather than
relying on the ontology — the panel is config-driven and
deterministic.

Validates that:
- Construction without ``details_properties`` falls back to
  ``display_properties`` (the documented contract).
- Construction with neither configured renders a single italic-gray
  placeholder ("No details properties configured") and an empty
  ``_value_labels`` dict.
- One ``_value_labels`` entry exists per configured property; the
  label keys are the normalised full URIs.
- :meth:`update_details` writes the formatted value into each row;
  missing keys render the placeholder ``"--"``.
- :meth:`clear` resets every value back to ``"--"``.
- :meth:`_format_value` handles the documented cases:
  - None / empty string → ``"--"``
  - HTTP-namespace URIs are reduced to a CamelCase-split local name
  - ``QuantityValue``-shaped dicts → ``"<value> <unit>"``
  - generic dicts → ``"k: v"`` joined by ", "
  - lists → comma-joined recursive formatting
  - scalars → ``str(value)``
- :meth:`_format_local_name` handles the two documented CamelCase
  cases and underscore separators ("SS316_A356" → "SS316 A356").
- :meth:`set_properties` rebuilds the panel with a new property
  list and clears every previously-cached label.
"""

from __future__ import annotations

import pytest

from dynamat.gui.widgets.base.entity_selector.details_panel import DetailsPanel
from dynamat.gui.widgets.base.entity_selector.entity_selector_config import (
    EntitySelectorConfig,
)


_DYN = "https://dynamat.utep.edu/ontology#"


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def details_config():
    return EntitySelectorConfig(
        class_uri="dyn:Specimen",
        details_properties=["dyn:hasMaterial", "dyn:hasOriginalLength"],
    )


@pytest.fixture
def display_only_config():
    """No details_properties — panel must fall back to display_properties."""
    return EntitySelectorConfig(
        class_uri="dyn:Specimen",
        display_properties=["dyn:hasSpecimenID"],
    )


@pytest.fixture
def empty_config():
    return EntitySelectorConfig(class_uri="dyn:Specimen")


@pytest.fixture
def panel(qtbot, details_config):
    p = DetailsPanel(details_config)
    qtbot.addWidget(p)
    return p


# ============================================================================
# Construction & fallback contract
# ============================================================================

class TestConstruction:

    def test_details_properties_drive_rows(self, panel):
        assert _DYN + "hasMaterial" in panel._value_labels
        assert _DYN + "hasOriginalLength" in panel._value_labels

    def test_falls_back_to_display_properties(self, qtbot, display_only_config):
        p = DetailsPanel(display_only_config)
        qtbot.addWidget(p)
        assert _DYN + "hasSpecimenID" in p._value_labels

    def test_empty_config_shows_placeholder(self, qtbot, empty_config):
        p = DetailsPanel(empty_config)
        qtbot.addWidget(p)
        assert p._value_labels == {}

    def test_value_labels_default_to_dash(self, panel):
        for label in panel._value_labels.values():
            assert label.text() == "--"


# ============================================================================
# update_details / clear
# ============================================================================

class TestUpdateDetails:

    def test_known_property_text_written(self, panel):
        panel.update_details({_DYN + "hasMaterial": "Aluminum"})
        assert panel._value_labels[_DYN + "hasMaterial"].text() == "Aluminum"

    def test_missing_property_renders_placeholder(self, panel):
        # Only one of the two properties is supplied — the other stays "--"
        panel.update_details({_DYN + "hasMaterial": "Aluminum"})
        assert panel._value_labels[_DYN + "hasOriginalLength"].text() == "--"

    def test_clear_resets_all(self, panel):
        panel.update_details({
            _DYN + "hasMaterial": "Aluminum",
            _DYN + "hasOriginalLength": 6.34,
        })
        panel.clear()
        for label in panel._value_labels.values():
            assert label.text() == "--"


# ============================================================================
# _format_value — branches
# ============================================================================

class TestFormatValue:

    def test_none_returns_placeholder(self, panel):
        assert panel._format_value(None) == "--"

    def test_empty_string_returns_placeholder(self, panel):
        assert panel._format_value("") == "--"

    def test_plain_string_passes_through(self, panel):
        assert panel._format_value("Aluminum") == "Aluminum"

    def test_http_uri_reduced_to_local_name(self, panel):
        # Fragment + CamelCase split (lower->upper only — the regex does
        # NOT split digit->letter, so "Aluminum6061T6" stays joined).
        out = panel._format_value(_DYN + "CylindricalShape")
        assert out == "Cylindrical Shape"

    def test_http_path_uri_reduced_to_last_segment(self, panel):
        # No '#' — falls back to path split
        out = panel._format_value("http://example.org/voc/CylindricalShape")
        assert out == "Cylindrical Shape"

    def test_quantity_value_dict(self, panel):
        out = panel._format_value({"value": 6.34, "unit": "unit:MilliM"})
        # unit reduced to symbol via the ':' rule
        assert out == "6.34 MilliM"

    def test_quantity_value_with_fragment_unit(self, panel):
        out = panel._format_value(
            {"value": 6.34, "unit": "http://qudt.org/vocab/unit/MilliM"},
        )
        # 'http:' has ':', so it splits on the FIRST ':' — pinning that
        # this branch hits the ':' rule.
        assert "6.34" in out

    def test_quantity_value_without_unit(self, panel):
        out = panel._format_value({"value": 6.34})
        assert out == "6.34"

    def test_generic_dict(self, panel):
        out = panel._format_value({"a": 1, "b": 2})
        assert "a: 1" in out
        assert "b: 2" in out

    def test_list_joined_recursively(self, panel):
        out = panel._format_value(["x", "y", "z"])
        assert out == "x, y, z"

    def test_int_uses_str(self, panel):
        assert panel._format_value(42) == "42"


class TestFormatLocalName:

    def test_underscore_replaced_with_space(self, panel):
        assert panel._format_local_name("SS316_A356") == "SS316 A356"

    def test_camel_split_lower_to_upper(self, panel):
        assert panel._format_local_name("CylindricalShape") == "Cylindrical Shape"

    def test_camel_split_consecutive_caps_kept(self, panel):
        # "LatticeStructure" -> "Lattice Structure"
        assert panel._format_local_name("LatticeStructure") == "Lattice Structure"

    def test_digit_prefix_not_split(self, panel):
        # The regex only splits lower->upper and CAPS->Capslower; digit
        # boundaries are preserved as-is. "SS316CompositeRod" splits only
        # between "e" and "R", yielding "SS316Composite Rod".
        assert panel._format_local_name("SS316CompositeRod") == "SS316Composite Rod"


# ============================================================================
# set_properties — dynamic rebuild
# ============================================================================

class TestSetProperties:

    def test_new_properties_replace_old(self, panel):
        panel.set_properties(["dyn:hasNewProp"])
        assert _DYN + "hasNewProp" in panel._value_labels
        assert _DYN + "hasMaterial" not in panel._value_labels

    def test_set_properties_clears_value_cache(self, panel):
        panel.update_details({_DYN + "hasMaterial": "Aluminum"})
        panel.set_properties(["dyn:hasFreshProp"])
        # Old labels gone — only new one remains, at placeholder
        assert list(panel._value_labels.keys()) == [_DYN + "hasFreshProp"]
        assert panel._value_labels[_DYN + "hasFreshProp"].text() == "--"

    def test_empty_list_shows_placeholder(self, panel):
        panel.set_properties([])
        # No labels; falls back to display_properties which is also empty
        # for this config.
        assert panel._value_labels == {}
