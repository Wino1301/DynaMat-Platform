"""Unit tests for dynamat.gui.widgets.base.property_display.property_display_config.

``PropertyDisplayConfig`` is a dataclass for the read-only property
display widget. It carries the property URI list, optional label
overrides, a follow-link map for transitive lookups, and exposes a
``from_ontology`` classmethod that reads
``gui:hasDisplayName`` / ``gui:hasDisplayOrder`` annotations off the
loaded ontology.

Validates that:
- Construction with the two required positional args (``title``,
  ``properties``) succeeds and the optional fields default cleanly.
- ``normalize_uri`` rewrites the three documented input shapes:
  full DynaMat-namespace URI → ``dyn:Local``, foreign-namespace
  URI with ``#`` → ``dyn:Local`` (the docstring contract — local
  name is preserved even for non-dyn fragments), and bare strings
  pass through.
- ``get_label`` resolves a property URI against the override map
  under both its original and normalised form; returns ``default``
  when no override exists.
- ``get_normalized_properties`` applies ``normalize_uri`` across the
  whole list.
- ``from_ontology`` builds a config from real ontology annotations:
  - properties list pulled from the entries
  - labels dict populated only for entries with non-empty
    ``display_name``
  - auto-generated title is the Title-Case class local name plus
    " Properties" when not supplied
  - explicit ``title`` argument overrides the auto-generated one
  - prefixed ``dyn:Class`` input form expands to the full URI
  - empty ``get_display_properties`` result logs a warning and
    yields an empty-properties config
  - ``**kwargs`` (``follow_links``, ``show_empty``) forward to the
    dataclass constructor.
"""

from __future__ import annotations

import logging

import pytest

from dynamat.gui.widgets.base.property_display.property_display_config import (
    PropertyDisplayConfig,
)


# ============================================================================
# Construction defaults
# ============================================================================

class TestConstruction:

    def test_minimal_construction(self):
        cfg = PropertyDisplayConfig(title="X", properties=["dyn:hasFoo"])
        assert cfg.title == "X"
        assert cfg.properties == ["dyn:hasFoo"]

    def test_property_labels_defaults_to_none(self):
        cfg = PropertyDisplayConfig(title="X", properties=[])
        assert cfg.property_labels is None

    def test_follow_links_defaults_to_none(self):
        cfg = PropertyDisplayConfig(title="X", properties=[])
        assert cfg.follow_links is None

    def test_show_empty_defaults_to_false(self):
        cfg = PropertyDisplayConfig(title="X", properties=[])
        assert cfg.show_empty is False


# ============================================================================
# normalize_uri
# ============================================================================

class TestNormalizeUri:

    def setup_method(self):
        self.cfg = PropertyDisplayConfig(title="X", properties=[])

    def test_dyn_namespace_full_uri_normalises(self):
        result = self.cfg.normalize_uri(
            "https://dynamat.utep.edu/ontology#hasFoo"
        )
        assert result == "dyn:hasFoo"

    def test_foreign_namespace_with_fragment_normalises_to_dyn_prefix(self):
        # Documented contract: any '#'-bearing URI rewrites to "dyn:<local>"
        result = self.cfg.normalize_uri("http://example.org/voc#hasFoo")
        assert result == "dyn:hasFoo"

    def test_already_prefixed_passes_through(self):
        assert self.cfg.normalize_uri("dyn:hasFoo") == "dyn:hasFoo"

    def test_bare_local_name_passes_through(self):
        assert self.cfg.normalize_uri("hasFoo") == "hasFoo"


# ============================================================================
# get_label fallback chain
# ============================================================================

class TestGetLabel:

    def test_override_under_original_uri(self):
        cfg = PropertyDisplayConfig(
            title="X", properties=[],
            property_labels={"https://dynamat.utep.edu/ontology#hasFoo": "Foo!"},
        )
        assert cfg.get_label("https://dynamat.utep.edu/ontology#hasFoo") == "Foo!"

    def test_override_under_normalised_uri(self):
        cfg = PropertyDisplayConfig(
            title="X", properties=[],
            property_labels={"dyn:hasFoo": "Foo Label"},
        )
        # Pass the full URI; lookup finds the dyn:-prefixed override.
        result = cfg.get_label("https://dynamat.utep.edu/ontology#hasFoo")
        assert result == "Foo Label"

    def test_no_override_returns_default(self):
        cfg = PropertyDisplayConfig(title="X", properties=[])
        assert cfg.get_label("dyn:hasFoo", default="fallback") == "fallback"

    def test_no_override_no_default_returns_none(self):
        cfg = PropertyDisplayConfig(title="X", properties=[])
        assert cfg.get_label("dyn:hasFoo") is None


# ============================================================================
# get_normalized_properties
# ============================================================================

class TestGetNormalizedProperties:

    def test_maps_full_uri_to_prefix(self):
        cfg = PropertyDisplayConfig(
            title="X",
            properties=[
                "https://dynamat.utep.edu/ontology#hasA",
                "dyn:hasB",
                "hasC",
            ],
        )
        assert cfg.get_normalized_properties() == ["dyn:hasA", "dyn:hasB", "hasC"]

    def test_empty_passes_through(self):
        cfg = PropertyDisplayConfig(title="X", properties=[])
        assert cfg.get_normalized_properties() == []


# ============================================================================
# from_ontology — against the real session ontology
# ============================================================================

class TestFromOntology:

    def test_builds_config_for_real_class(self, ontology_manager):
        # CompositePhaseDescription is one of the classes that ships with
        # gui:hasDisplayName annotations.
        cfg = PropertyDisplayConfig.from_ontology(
            "dyn:CompositePhaseDescription", ontology_manager,
        )
        assert isinstance(cfg, PropertyDisplayConfig)

    def test_default_title_is_title_cased_with_properties_suffix(self, ontology_manager):
        cfg = PropertyDisplayConfig.from_ontology(
            "dyn:CompositePhaseDescription", ontology_manager,
        )
        # CompositePhaseDescription -> "Composite Phase Description Properties"
        assert cfg.title == "Composite Phase Description Properties"

    def test_explicit_title_overrides_auto_generated(self, ontology_manager):
        cfg = PropertyDisplayConfig.from_ontology(
            "dyn:CompositePhaseDescription", ontology_manager, title="Custom",
        )
        assert cfg.title == "Custom"

    def test_properties_list_non_empty(self, ontology_manager):
        cfg = PropertyDisplayConfig.from_ontology(
            "dyn:CompositePhaseDescription", ontology_manager,
        )
        assert len(cfg.properties) > 0

    def test_labels_populated_for_annotated_properties(self, ontology_manager):
        cfg = PropertyDisplayConfig.from_ontology(
            "dyn:CompositePhaseDescription", ontology_manager,
        )
        # Every label value is a non-empty string
        for uri, label in cfg.property_labels.items():
            assert isinstance(label, str)
            assert label != ""

    def test_full_uri_input_form_also_works(self, ontology_manager):
        full_uri = "https://dynamat.utep.edu/ontology#CompositePhaseDescription"
        cfg = PropertyDisplayConfig.from_ontology(full_uri, ontology_manager)
        assert cfg.properties  # populated

    def test_kwargs_forwarded_to_dataclass(self, ontology_manager):
        cfg = PropertyDisplayConfig.from_ontology(
            "dyn:CompositePhaseDescription",
            ontology_manager,
            follow_links={"dyn:hasMaterial": ["dyn:hasElasticModulus"]},
            show_empty=True,
        )
        assert cfg.follow_links == {"dyn:hasMaterial": ["dyn:hasElasticModulus"]}
        assert cfg.show_empty is True

    def test_unknown_class_yields_empty_with_warning(self, ontology_manager, caplog):
        with caplog.at_level(logging.WARNING):
            cfg = PropertyDisplayConfig.from_ontology(
                "dyn:DefinitelyNotARealClass", ontology_manager,
            )
        assert cfg.properties == []
        assert any("display annotations" in r.message.lower() or
                   "no gui:hasdisplayname" in r.message.lower()
                   for r in caplog.records)
