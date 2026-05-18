"""Unit tests for dynamat.gui.widgets.base.entity_selector.entity_selector_config.

``EntitySelectorConfig`` is a dataclass for the entity-selector widget
(filter + table + details). Tests cover defaults, validation, label
fallbacks, URI normalisation, and the ``from_ontology`` factory that
reads ``gui:hasSelectorRole`` annotations from the loaded ontology.

Validates that:
- :class:`SelectionMode` exposes ``SINGLE`` and ``MULTIPLE`` values.
- Construction with ``class_uri`` only is valid; mutable defaults
  (``property_labels`` / ``filter_labels`` / ``details_labels``)
  reify to empty dicts via ``__post_init__``.
- Missing ``class_uri`` raises ``ValueError``.
- ``data_directory`` string input is coerced to ``Path``.
- ``get_property_label`` honours explicit overrides; otherwise
  strips ``has`` prefix and inserts a space at CamelCase boundaries.
- ``get_filter_label`` / ``get_details_label`` fall back to
  ``get_property_label`` when their dedicated map has no override.
- ``normalize_property_uri`` handles full URIs (pass-through),
  ``dyn:`` prefixed names (expands), and bare local names (prepends
  default namespace).
- ``get_normalized_*_properties`` apply the helper to each list,
  returning empty lists when the source attribute is ``None``.
- ``from_ontology`` builds against a real class
  (``dyn:Specimen``) and:
  - populates ``display_properties`` from ``"column"`` roles
  - populates ``filter_properties`` from ``"filter"`` roles
  - populates ``details_properties`` from ``"detail"`` roles
  - forwards extra kwargs to the dataclass constructor
  - emits a warning + empty config for an unknown class.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from dynamat.gui.widgets.base.entity_selector.entity_selector_config import (
    EntitySelectorConfig,
    SelectionMode,
)


_DYN = "https://dynamat.utep.edu/ontology#"


# ============================================================================
# SelectionMode enum
# ============================================================================

class TestSelectionMode:

    def test_single_value(self):
        assert SelectionMode.SINGLE.value == "single"

    def test_multiple_value(self):
        assert SelectionMode.MULTIPLE.value == "multiple"

    def test_only_two_modes(self):
        assert len(list(SelectionMode)) == 2


# ============================================================================
# Construction & __post_init__
# ============================================================================

class TestConstruction:

    def test_minimal_construction_with_class_uri(self):
        cfg = EntitySelectorConfig(class_uri="dyn:Specimen")
        assert cfg.class_uri == "dyn:Specimen"

    def test_missing_class_uri_raises(self):
        with pytest.raises(ValueError, match="class_uri"):
            EntitySelectorConfig(class_uri="")

    def test_display_properties_defaults_to_empty_list(self):
        cfg = EntitySelectorConfig(class_uri="dyn:Specimen")
        assert cfg.display_properties == []

    def test_property_labels_reified_to_empty_dict(self):
        cfg = EntitySelectorConfig(class_uri="dyn:Specimen")
        assert cfg.property_labels == {}

    def test_filter_labels_reified_to_empty_dict(self):
        cfg = EntitySelectorConfig(class_uri="dyn:Specimen")
        assert cfg.filter_labels == {}

    def test_details_labels_reified_to_empty_dict(self):
        cfg = EntitySelectorConfig(class_uri="dyn:Specimen")
        assert cfg.details_labels == {}

    def test_filter_properties_stays_none_by_default(self):
        cfg = EntitySelectorConfig(class_uri="dyn:Specimen")
        assert cfg.filter_properties is None

    def test_details_properties_stays_none_by_default(self):
        cfg = EntitySelectorConfig(class_uri="dyn:Specimen")
        assert cfg.details_properties is None

    def test_selection_mode_defaults_to_single(self):
        cfg = EntitySelectorConfig(class_uri="dyn:Specimen")
        assert cfg.selection_mode is SelectionMode.SINGLE

    def test_show_panel_defaults_true(self):
        cfg = EntitySelectorConfig(class_uri="dyn:Specimen")
        assert cfg.show_details_panel is True
        assert cfg.show_search_box is True
        assert cfg.show_refresh_button is True

    def test_file_pattern_default(self):
        cfg = EntitySelectorConfig(class_uri="dyn:Specimen")
        assert cfg.file_pattern == "*.ttl"

    def test_data_directory_str_coerced_to_path(self):
        cfg = EntitySelectorConfig(class_uri="dyn:Specimen", data_directory="/tmp/specs")
        assert isinstance(cfg.data_directory, Path)
        assert cfg.data_directory == Path("/tmp/specs")

    def test_data_directory_path_passes_through(self):
        p = Path("/tmp/specs")
        cfg = EntitySelectorConfig(class_uri="dyn:Specimen", data_directory=p)
        assert cfg.data_directory is p


# ============================================================================
# get_property_label fallback chain
# ============================================================================

class TestGetPropertyLabel:

    def setup_method(self):
        self.cfg = EntitySelectorConfig(class_uri="dyn:Specimen")

    def test_explicit_override_wins(self):
        cfg = EntitySelectorConfig(
            class_uri="dyn:Specimen",
            property_labels={"dyn:hasFoo": "Foo Label!"},
        )
        assert cfg.get_property_label("dyn:hasFoo") == "Foo Label!"

    def test_strips_has_prefix_and_splits_camel_case(self):
        assert self.cfg.get_property_label("dyn:hasSpecimenID") == "Specimen ID"

    def test_full_uri_local_name_extracted(self):
        assert self.cfg.get_property_label(_DYN + "hasMaterial") == "Material"

    def test_no_has_prefix_passes_camel_split(self):
        assert self.cfg.get_property_label("dyn:Material") == "Material"

    def test_camel_split_on_complex_name(self):
        assert self.cfg.get_property_label("dyn:hasElasticModulus") == "Elastic Modulus"


# ============================================================================
# get_filter_label / get_details_label fallback
# ============================================================================

class TestGetFilterAndDetailsLabels:

    def test_filter_uses_own_override(self):
        cfg = EntitySelectorConfig(
            class_uri="dyn:Specimen",
            filter_labels={"dyn:hasMaterial": "Mat Filter"},
        )
        assert cfg.get_filter_label("dyn:hasMaterial") == "Mat Filter"

    def test_filter_falls_back_to_property_label(self):
        cfg = EntitySelectorConfig(
            class_uri="dyn:Specimen",
            property_labels={"dyn:hasMaterial": "Mat Label"},
        )
        assert cfg.get_filter_label("dyn:hasMaterial") == "Mat Label"

    def test_filter_falls_back_to_auto_label_when_no_overrides(self):
        cfg = EntitySelectorConfig(class_uri="dyn:Specimen")
        assert cfg.get_filter_label("dyn:hasMaterial") == "Material"

    def test_details_uses_own_override(self):
        cfg = EntitySelectorConfig(
            class_uri="dyn:Specimen",
            details_labels={"dyn:hasMaterial": "Mat Detail"},
        )
        assert cfg.get_details_label("dyn:hasMaterial") == "Mat Detail"

    def test_details_falls_back_to_property_label(self):
        cfg = EntitySelectorConfig(
            class_uri="dyn:Specimen",
            property_labels={"dyn:hasMaterial": "Mat Label"},
        )
        assert cfg.get_details_label("dyn:hasMaterial") == "Mat Label"


# ============================================================================
# normalize_property_uri
# ============================================================================

class TestNormalizePropertyUri:

    def setup_method(self):
        self.cfg = EntitySelectorConfig(class_uri="dyn:Specimen")

    def test_full_https_passes_through(self):
        full = _DYN + "hasFoo"
        assert self.cfg.normalize_property_uri(full) == full

    def test_full_http_passes_through(self):
        full = "http://example.org/voc#hasFoo"
        assert self.cfg.normalize_property_uri(full) == full

    def test_dyn_prefix_expands(self):
        assert self.cfg.normalize_property_uri("dyn:hasFoo") == _DYN + "hasFoo"

    def test_bare_local_prepends_default_namespace(self):
        assert self.cfg.normalize_property_uri("hasFoo") == _DYN + "hasFoo"

    def test_custom_default_namespace(self):
        result = self.cfg.normalize_property_uri(
            "hasFoo",
            default_namespace="http://other.org/voc#",
        )
        assert result == "http://other.org/voc#hasFoo"


# ============================================================================
# get_normalized_*_properties
# ============================================================================

class TestNormalizedPropertyLists:

    def test_display_properties_normalised(self):
        cfg = EntitySelectorConfig(
            class_uri="dyn:Specimen",
            display_properties=["dyn:hasA", "hasB", _DYN + "hasC"],
        )
        result = cfg.get_normalized_display_properties()
        assert result == [_DYN + "hasA", _DYN + "hasB", _DYN + "hasC"]

    def test_filter_properties_normalised(self):
        cfg = EntitySelectorConfig(
            class_uri="dyn:Specimen",
            filter_properties=["dyn:hasA", "hasB"],
        )
        result = cfg.get_normalized_filter_properties()
        assert result == [_DYN + "hasA", _DYN + "hasB"]

    def test_filter_properties_none_returns_empty_list(self):
        cfg = EntitySelectorConfig(class_uri="dyn:Specimen")
        assert cfg.get_normalized_filter_properties() == []

    def test_details_properties_normalised(self):
        cfg = EntitySelectorConfig(
            class_uri="dyn:Specimen",
            details_properties=["dyn:hasA"],
        )
        assert cfg.get_normalized_details_properties() == [_DYN + "hasA"]

    def test_details_properties_none_returns_empty_list(self):
        cfg = EntitySelectorConfig(class_uri="dyn:Specimen")
        assert cfg.get_normalized_details_properties() == []


# ============================================================================
# from_ontology — against the real session ontology
# ============================================================================

class TestFromOntology:

    def test_builds_from_specimen_class(self, ontology_manager):
        cfg = EntitySelectorConfig.from_ontology(
            _DYN + "Specimen", ontology_manager,
        )
        assert isinstance(cfg, EntitySelectorConfig)
        assert cfg.class_uri == _DYN + "Specimen"

    def test_display_properties_populated(self, ontology_manager):
        cfg = EntitySelectorConfig.from_ontology(
            _DYN + "Specimen", ontology_manager,
        )
        # Specimen has multiple gui:hasSelectorRole "column" annotations
        assert len(cfg.display_properties) > 0

    def test_filter_properties_populated(self, ontology_manager):
        cfg = EntitySelectorConfig.from_ontology(
            _DYN + "Specimen", ontology_manager,
        )
        # Specimen has at least one filter role
        assert cfg.filter_properties is not None
        assert len(cfg.filter_properties) > 0

    def test_details_properties_populated(self, ontology_manager):
        cfg = EntitySelectorConfig.from_ontology(
            _DYN + "Specimen", ontology_manager,
        )
        assert cfg.details_properties is not None
        assert len(cfg.details_properties) > 0

    def test_kwargs_forwarded(self, ontology_manager):
        cfg = EntitySelectorConfig.from_ontology(
            _DYN + "Specimen", ontology_manager,
            show_details_panel=False,
            selection_mode=SelectionMode.MULTIPLE,
        )
        assert cfg.show_details_panel is False
        assert cfg.selection_mode is SelectionMode.MULTIPLE

    def test_unknown_class_yields_empty_with_warning(self, ontology_manager, caplog):
        with caplog.at_level(logging.WARNING):
            cfg = EntitySelectorConfig.from_ontology(
                _DYN + "DefinitelyNotARealClass", ontology_manager,
            )
        assert cfg.display_properties == []
        assert any("selectorrole" in r.message.lower() or
                   "no gui:hasselectorrole" in r.message.lower()
                   for r in caplog.records)
