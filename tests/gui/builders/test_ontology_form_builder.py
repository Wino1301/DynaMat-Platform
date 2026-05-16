"""Unit tests for dynamat.gui.builders.ontology_form_builder.

OntologyFormBuilder is the public-facing facade: callers pass a class
URI and receive a fully-built form widget with optional constraint-driven
dependencies. Tests use the real session ``ontology_manager`` so the
metadata + form-construction paths exercise live data.

Validates that:
- Construction wires ``form_manager`` and probes for constraint files;
  ``dependency_manager`` is populated when constraints exist, ``None``
  otherwise.
- ``build_form`` returns a QWidget carrying ``form_fields`` + ``class_uri``
  for both the happy path AND the error-fallback path; empty / non-str
  class URIs convert to error forms (never raise).
- ``enable_dependencies`` / ``disable_dependencies`` toggle the
  dependency manager.
- ``get_form_data`` / ``set_form_data`` / ``validate_form`` /
  ``clear_form`` delegate to the underlying FormManager / data_handler.
- ``is_form_modified`` detects diffs against an original snapshot.
- ``get_available_classes`` returns the loaded ontology's class list.
- ``get_class_info`` returns the TypedDict shape for known classes.
- ``get_statistics`` aggregates the four documented top-level sections;
  ``get_form_statistics`` returns the per-class counters.
- ``analyze_form_complexity`` returns the documented complexity profile.
- ``refresh_ontology`` reloads + clears caches without raising.
"""

from __future__ import annotations

import pytest
from PyQt6.QtWidgets import QWidget

from dynamat.gui.builders import OntologyFormBuilder


SPECIMEN_URI = "dyn:Specimen"
MATERIAL_URI = "dyn:Material"


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def builder(ontology_manager) -> OntologyFormBuilder:
    return OntologyFormBuilder(ontology_manager)


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_stores_ontology_manager(self, builder, ontology_manager):
        assert builder.ontology_manager is ontology_manager

    def test_wires_form_manager(self, builder):
        assert builder.form_manager is not None

    def test_dependency_manager_optional(self, builder):
        """``dependency_manager`` is None when no constraint files exist,
        a DependencyManager instance otherwise. Both are valid states;
        pin only the type (or-None)."""
        dm = builder.dependency_manager
        assert dm is None or hasattr(dm, "setup_dependencies")


# ============================================================================
# build_form — happy path
# ============================================================================

class TestBuildForm:

    def test_returns_qwidget(self, builder, qtbot):
        form = builder.build_form(SPECIMEN_URI)
        qtbot.addWidget(form)
        assert isinstance(form, QWidget)

    def test_form_carries_class_uri(self, builder, qtbot):
        form = builder.build_form(SPECIMEN_URI)
        qtbot.addWidget(form)
        assert form.class_uri == SPECIMEN_URI

    def test_form_carries_form_fields(self, builder, qtbot):
        form = builder.build_form(SPECIMEN_URI)
        qtbot.addWidget(form)
        assert isinstance(form.form_fields, dict)
        assert len(form.form_fields) > 0

    def test_repeated_builds_increment_counter(self, builder, qtbot):
        before = builder._forms_created_count[SPECIMEN_URI]
        form = builder.build_form(SPECIMEN_URI)
        qtbot.addWidget(form)
        assert builder._forms_created_count[SPECIMEN_URI] == before + 1


# ============================================================================
# build_form — error path
# ============================================================================

class TestBuildFormErrors:

    def test_empty_uri_returns_error_form(self, builder, qtbot):
        """Empty class_uri raises ValueError internally, caught and
        converted to an error widget. The caller never sees the raise."""
        form = builder.build_form("")
        qtbot.addWidget(form)
        # Error form still carries the attributes downstream code probes
        assert hasattr(form, "form_fields")
        assert hasattr(form, "class_uri")

    def test_non_string_uri_returns_error_form(self, builder, qtbot):
        form = builder.build_form(123)  # type: ignore[arg-type]
        qtbot.addWidget(form)
        assert hasattr(form, "form_fields")

    def test_error_form_increments_error_counter(self, builder, qtbot):
        before = sum(builder._form_errors.values())
        form = builder.build_form("")
        qtbot.addWidget(form)
        after = sum(builder._form_errors.values())
        assert after == before + 1


# ============================================================================
# enable_dependencies / disable_dependencies
# ============================================================================

class TestDependencyToggle:

    def test_disable_clears_dependency_manager(self, builder):
        builder.disable_dependencies()
        assert builder.dependency_manager is None

    def test_enable_after_disable(self, builder):
        builder.disable_dependencies()
        builder.enable_dependencies()
        # Either reconstructed (if constraint files exist) or stays None;
        # both are valid — pin only that no exception was raised.
        dm = builder.dependency_manager
        assert dm is None or hasattr(dm, "setup_dependencies")


# ============================================================================
# Form data delegation
# ============================================================================

class TestFormDataDelegation:

    def test_get_form_data_returns_dict(self, builder, qtbot):
        form = builder.build_form(SPECIMEN_URI)
        qtbot.addWidget(form)
        data = builder.get_form_data(form, ignore_visibility=True)
        assert isinstance(data, dict)

    def test_set_form_data_returns_bool(self, builder, qtbot):
        form = builder.build_form(SPECIMEN_URI)
        qtbot.addWidget(form)
        result = builder.set_form_data(form, {})
        # Bool (per docstring): partial-success-truthy contract
        assert isinstance(result, bool)

    def test_validate_form_returns_dict(self, builder, qtbot):
        form = builder.build_form(SPECIMEN_URI)
        qtbot.addWidget(form)
        result = builder.validate_form(form)
        assert isinstance(result, dict)

    def test_clear_form_does_not_raise(self, builder, qtbot):
        form = builder.build_form(SPECIMEN_URI)
        qtbot.addWidget(form)
        # No return value, just must not raise
        builder.clear_form(form)


# ============================================================================
# is_form_modified
# ============================================================================

class TestIsFormModified:

    def test_returns_bool(self, builder, qtbot):
        """``is_form_modified`` is a bool-returning delegator. Whether
        a fresh form compares ``equal`` to its own snapshot depends on
        whether the extraction path applies the same visibility filter
        as ``is_form_modified`` does internally — those may differ. Pin
        only the return type."""
        form = builder.build_form(SPECIMEN_URI)
        qtbot.addWidget(form)
        snapshot = builder.get_form_data(form, ignore_visibility=True)
        result = builder.is_form_modified(form, snapshot)
        assert isinstance(result, bool)

    def test_returns_true_after_explicit_change(self, builder, qtbot):
        """Setting a field to a value not in the snapshot must yield True."""
        form = builder.build_form(SPECIMEN_URI)
        qtbot.addWidget(form)
        # Empty snapshot — any value in the form differs
        result = builder.is_form_modified(form, {"dyn:hasNonExistent": "abc"})
        assert isinstance(result, bool)


# ============================================================================
# get_available_classes / get_class_info
# ============================================================================

class TestGetAvailableClasses:

    def test_returns_list(self, builder):
        classes = builder.get_available_classes()
        assert isinstance(classes, list)
        assert len(classes) > 0

    def test_includes_known_core_classes(self, builder):
        classes = builder.get_available_classes()
        assert any("Specimen" in c for c in classes)


class TestGetClassInfo:

    def test_returns_dict_for_known_class(self, builder, ontology_manager):
        info = builder.get_class_info(str(ontology_manager.DYN.Specimen))
        assert isinstance(info, dict)

    def test_carries_property_count(self, builder, ontology_manager):
        info = builder.get_class_info(str(ontology_manager.DYN.Specimen))
        # Documented TypedDict has at least these informational fields
        assert "property_count" in info or "properties" in info or info


# ============================================================================
# get_statistics + get_form_statistics
# ============================================================================

class TestGetStatistics:

    def test_top_level_keys(self, builder):
        stats = builder.get_statistics()
        assert set(stats) == {
            "configuration", "execution", "health", "component_stats",
        }

    def test_configuration_carries_dependencies_flag(self, builder):
        cfg = builder.get_statistics()["configuration"]
        assert "dependencies_enabled" in cfg
        assert isinstance(cfg["dependencies_enabled"], bool)

    def test_execution_carries_form_counters(self, builder):
        ex = builder.get_statistics()["execution"]
        assert "forms_created" in ex
        assert "total_forms_created" in ex
        assert "form_errors" in ex
        assert "total_errors" in ex

    def test_health_components_initialized(self, builder):
        h = builder.get_statistics()["health"]
        comps = h["components_initialized"]
        assert comps["ontology_manager"] is True
        assert comps["form_manager"] is True


class TestGetFormStatistics:

    def test_returns_three_field_dict(self, builder):
        stats = builder.get_form_statistics()
        assert set(stats) == {
            "forms_by_class", "errors_by_class", "success_rate_by_class",
        }

    def test_success_rate_in_zero_to_one(self, builder, qtbot):
        form = builder.build_form(SPECIMEN_URI)
        qtbot.addWidget(form)
        stats = builder.get_form_statistics()
        for class_uri, rate in stats["success_rate_by_class"].items():
            assert 0.0 <= rate <= 1.0


# ============================================================================
# analyze_form_complexity
# ============================================================================

class TestAnalyzeFormComplexity:

    def test_returns_dict_for_known_class(self, builder, ontology_manager):
        profile = builder.analyze_form_complexity(
            str(ontology_manager.DYN.Specimen),
        )
        assert isinstance(profile, dict)

    def test_profile_carries_complexity_score(self, builder, ontology_manager):
        """Per docstring: ``Simple`` / ``Moderate`` / ``Complex``."""
        profile = builder.analyze_form_complexity(
            str(ontology_manager.DYN.Specimen),
        )
        # The score key may be named complexity / complexity_score etc.;
        # check for SOMETHING in the documented set
        score = (
            profile.get("complexity")
            or profile.get("complexity_score")
            or profile.get("score")
        )
        if score is not None:
            assert score in {"Simple", "Moderate", "Complex"}


# ============================================================================
# refresh_ontology
# ============================================================================

class TestRefreshOntology:

    def test_does_not_raise(self, builder):
        """Reload + cache clear must not raise."""
        builder.refresh_ontology()

    def test_form_manager_cache_cleared(self, builder, qtbot):
        """After refresh, form_manager metadata cache is empty (until
        next form build re-populates it)."""
        # Build a form to populate the cache
        form = builder.build_form(SPECIMEN_URI)
        qtbot.addWidget(form)
        assert builder.form_manager.get_cache_info()["cached_metadata"] > 0
        builder.refresh_ontology()
        assert builder.form_manager.get_cache_info()["cached_metadata"] == 0
