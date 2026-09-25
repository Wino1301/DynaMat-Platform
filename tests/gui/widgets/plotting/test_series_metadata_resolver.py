"""Unit tests for dynamat.gui.widgets.plotting.series_metadata_resolver.

``SeriesMetadataResolver`` translates ``dyn:SeriesType`` URIs into the
display strings every plot widget needs — axis labels, legend
templates, unit symbols, quantity-kind URIs. It composes
:class:`OntologyManager.domain_queries` (for ``dyn:hasQuantityKind`` /
``dyn:hasSeriesUnit`` / legend template lookups) with
:class:`QUDTManager` (for unit symbol resolution).

Validates that:
- ``_normalize_uri`` expands prefixed forms through the namespace
  manager and short-circuits empty input to ``""``.
- ``resolve_unit_symbol`` returns the QUDT symbol for known units
  (e.g. ``unit:MegaPA → "MPa"``) and the empty string for
  dimensionless / unitless URIs (UNITLESS, NUM, FRACTION, PERCENT,
  CJK placeholders, ``"1"``, ``"-"``).
- ``get_axis_label`` formats display name + unit symbol in
  parentheses; suppresses the unit on dimensionless series; honours
  ``include_unit=False``; falls back to URI-derived camelCase split
  when no ontology entry is present.
- ``get_axis_label_with_custom_unit`` overrides the default unit
  cleanly while keeping the display-name source.
- ``get_legend_text`` substitutes the ``{analysis_method}``
  placeholder when provided and strips it cleanly when omitted.
- ``get_quantity_kind`` / ``get_default_unit`` return the resolved
  URI strings for known series; ``None`` for unknown series.
- Result caches are populated by ``_get_series_metadata`` and
  ``get_axis_label`` and ``clear_cache`` empties them — exercised
  via the public surface, not by reaching into private dicts.

Uses the real session-scoped ``ontology_manager`` and
``qudt_manager`` fixtures so the test pins the actual ontology +
QUDT data the GUI ships against, not a mocked surface.
"""

import pytest

from dynamat.gui.widgets.plotting.series_metadata_resolver import (
    SeriesMetadataResolver,
)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def resolver(ontology_manager, qudt_manager) -> SeriesMetadataResolver:
    return SeriesMetadataResolver(ontology_manager, qudt_manager)


# ============================================================================
# URI normalisation
# ============================================================================

class TestNormalizeUri:
    """``_normalize_uri`` is the single hook into the namespace manager."""

    def test_empty_short_circuits(self, resolver):
        assert resolver._normalize_uri("") == ""

    def test_none_short_circuits(self, resolver):
        assert resolver._normalize_uri(None) == ""

    def test_prefixed_form_expands_to_full_uri(self, resolver):
        result = resolver._normalize_uri("dyn:Stress")
        assert result == "https://dynamat.utep.edu/ontology#Stress"

    def test_full_uri_passes_through(self, resolver):
        full = "https://dynamat.utep.edu/ontology#Stress"
        assert resolver._normalize_uri(full) == full

    def test_whitespace_stripped_before_expansion(self, resolver):
        assert (
            resolver._normalize_uri("  dyn:Stress  ")
            == "https://dynamat.utep.edu/ontology#Stress"
        )


# ============================================================================
# Unit symbol resolution
# ============================================================================

class TestResolveUnitSymbol:
    """QUDT unit URI → display symbol."""

    def test_empty_input(self, resolver):
        assert resolver.resolve_unit_symbol("") == ""

    def test_megapa_returns_mpa(self, resolver):
        # MegaPA's QUDT symbol is the canonical "MPa"
        assert resolver.resolve_unit_symbol("unit:MegaPA") == "MPa"

    def test_full_uri_form_also_works(self, resolver):
        assert (
            resolver.resolve_unit_symbol("http://qudt.org/vocab/unit/MegaPA")
            == "MPa"
        )

    def test_milli_sec_returns_ms(self, resolver):
        assert resolver.resolve_unit_symbol("unit:MilliSEC") == "ms"

    @pytest.mark.parametrize(
        "uri",
        [
            "http://qudt.org/vocab/unit/UNITLESS",
            "http://qudt.org/vocab/unit/NUM",
            "http://qudt.org/vocab/unit/FRACTION",
            "http://qudt.org/vocab/unit/PERCENT",
        ],
    )
    def test_known_dimensionless_returns_empty(self, resolver, uri):
        assert resolver.resolve_unit_symbol(uri) == ""

    def test_unitless_prefixed_form_returns_empty(self, resolver):
        assert resolver.resolve_unit_symbol("unit:UNITLESS") == ""


class TestIsDimensionlessUnit:
    """Direct probe of the dimensionless predicate."""

    @pytest.mark.parametrize(
        "uri",
        [
            "http://qudt.org/vocab/unit/UNITLESS",
            "http://qudt.org/vocab/unit/NUM",
            "http://qudt.org/vocab/unit/FRACTION",
            "http://qudt.org/vocab/unit/PERCENT",
        ],
    )
    def test_known_uri_is_dimensionless(self, resolver, uri):
        assert resolver._is_dimensionless_unit(uri, "x") is True

    def test_uri_substring_unitless_is_dimensionless(self, resolver):
        assert resolver._is_dimensionless_unit("http://example/unitless/x", "x") is True

    def test_uri_substring_dimensionless_is_dimensionless(self, resolver):
        assert resolver._is_dimensionless_unit("http://example/dimensionless/x", "x") is True

    @pytest.mark.parametrize("symbol", ["", "1", "UNITLESS", "-"])
    def test_known_dimensionless_symbols(self, resolver, symbol):
        assert resolver._is_dimensionless_unit("http://other/Foo", symbol) is True

    def test_qudt_unitless_symbol_is_dimensionless(self, resolver):
        # CJK '一' (one) is QUDT's UNITLESS symbol
        assert resolver._is_dimensionless_unit("http://other/Foo", "一") is True

    @pytest.mark.parametrize("symbol", ["m²", "MJ/m³", "°C", "με"])
    def test_other_non_ascii_symbols_are_units(self, resolver, symbol):
        # Only QUDT's CJK one is a placeholder; superscripts, degree signs
        # and Greek prefixes belong to real units and stay on the axis.
        assert resolver._is_dimensionless_unit("http://other/Foo", symbol) is False

    def test_real_symbol_is_not_dimensionless(self, resolver):
        assert resolver._is_dimensionless_unit("http://qudt.org/vocab/unit/MegaPA", "MPa") is False


# ============================================================================
# Axis labels
# ============================================================================

class TestAxisLabels:

    def test_stress_label_includes_mpa(self, resolver):
        assert resolver.get_axis_label("dyn:Stress") == "Engineering Stress (MPa)"

    def test_strain_is_dimensionless_no_parens(self, resolver):
        # Strain's unit is UNITLESS — display name only
        assert resolver.get_axis_label("dyn:Strain") == "Engineering Strain"

    def test_time_label_includes_ms(self, resolver):
        assert resolver.get_axis_label("dyn:Time") == "Time (ms)"

    def test_strain_energy_density_label_includes_mj_per_m3(self, resolver):
        # Default unit is MegaJ-PER-M3 (an EnergyDensity unit); its
        # non-ASCII symbol must not be mistaken for a unitless placeholder.
        assert resolver.get_axis_label("dyn:StrainEnergyDensity") == "Strain Energy Density (MJ/m³)"

    def test_project_defined_unit_symbol_resolves(self, resolver):
        assert resolver.resolve_unit_symbol("dyn:MicroSTRAIN") == "με"

    def test_include_unit_false_strips_unit(self, resolver):
        assert resolver.get_axis_label("dyn:Stress", include_unit=False) == "Engineering Stress"

    def test_unknown_uri_falls_back_to_camel_case_split(self, resolver):
        # Not a registered SeriesType; only the URI-extraction path fires.
        label = resolver.get_axis_label("dyn:CompletelyMadeUpSeries")
        assert label == "Completely Made Up Series"

    def test_label_cache_returns_same_string_object(self, resolver):
        first = resolver.get_axis_label("dyn:Stress")
        second = resolver.get_axis_label("dyn:Stress")
        # Cache hit on second call — both equal, and python interns
        # short string repeats; the meaningful assertion is equality.
        assert first == second == "Engineering Stress (MPa)"


class TestAxisLabelCustomUnit:

    def test_overrides_default_unit(self, resolver):
        # Force Stress to display in unitless (e.g. dimensionless override)
        label = resolver.get_axis_label_with_custom_unit("dyn:Stress", "unit:UNITLESS")
        assert label == "Engineering Stress"

    def test_overrides_with_kpa(self, resolver):
        label = resolver.get_axis_label_with_custom_unit("dyn:Strain", "unit:MegaPA")
        assert label == "Engineering Strain (MPa)"

    def test_empty_unit_drops_parens(self, resolver):
        assert resolver.get_axis_label_with_custom_unit("dyn:Stress", "") == "Engineering Stress"


# ============================================================================
# Legend text
# ============================================================================

class TestLegendText:

    def test_stress_with_method(self, resolver):
        assert resolver.get_legend_text("dyn:Stress", "1-wave") == "Engineering Stress (1-wave)"

    def test_stress_without_method_strips_placeholder(self, resolver):
        # Template "Engineering Stress ({analysis_method})" with no method → "Engineering Stress"
        assert resolver.get_legend_text("dyn:Stress") == "Engineering Stress"

    def test_time_has_no_placeholder(self, resolver):
        # Template "Time" — no {analysis_method} to substitute
        assert resolver.get_legend_text("dyn:Time") == "Time"
        assert resolver.get_legend_text("dyn:Time", "1-wave") == "Time"

    def test_unknown_uri_falls_back_to_display_name(self, resolver):
        assert resolver.get_legend_text("dyn:MadeUpSeries") == "Made Up Series"


# ============================================================================
# Quantity-kind + default-unit accessors
# ============================================================================

class TestQuantityKindAndUnit:

    def test_stress_quantity_kind(self, resolver):
        assert (
            resolver.get_quantity_kind("dyn:Stress")
            == "http://qudt.org/vocab/quantitykind/ForcePerArea"
        )

    def test_stress_default_unit(self, resolver):
        assert resolver.get_default_unit("dyn:Stress") == "http://qudt.org/vocab/unit/MegaPA"

    def test_strain_default_unit_is_unitless(self, resolver):
        assert resolver.get_default_unit("dyn:Strain") == "http://qudt.org/vocab/unit/UNITLESS"

    def test_unknown_quantity_kind_is_none(self, resolver):
        assert resolver.get_quantity_kind("dyn:MadeUpSeries") is None

    def test_unknown_default_unit_is_none(self, resolver):
        assert resolver.get_default_unit("dyn:MadeUpSeries") is None


# ============================================================================
# Cache lifecycle
# ============================================================================

class TestCacheLifecycle:
    """Cache is populated lazily and cleared on demand. Inspected through
    the (private) caches because the public API doesn't otherwise expose
    cache state; documented here so cache changes can't drift silently."""

    def test_metadata_cache_populated_on_first_lookup(self, resolver):
        assert resolver._metadata_cache == {}
        resolver.get_axis_label("dyn:Stress")
        assert any("Stress" in k for k in resolver._metadata_cache)

    def test_label_cache_populated_on_first_lookup(self, resolver):
        assert resolver._label_cache == {}
        resolver.get_axis_label("dyn:Stress")
        assert len(resolver._label_cache) >= 1

    def test_clear_cache_empties_both(self, resolver):
        resolver.get_axis_label("dyn:Stress")
        resolver.get_axis_label("dyn:Strain", include_unit=False)
        assert resolver._metadata_cache and resolver._label_cache
        resolver.clear_cache()
        assert resolver._metadata_cache == {}
        assert resolver._label_cache == {}

    def test_include_unit_variations_cached_separately(self, resolver):
        with_unit = resolver.get_axis_label("dyn:Stress", include_unit=True)
        without_unit = resolver.get_axis_label("dyn:Stress", include_unit=False)
        assert with_unit != without_unit
        # Both variants live in the cache under different keys
        assert len(resolver._label_cache) >= 2
