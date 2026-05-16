"""Cross-cutting tests for SHPB-specific search and series-expansion behavior.

Validates the advanced filter execution paths in ``DomainQueries``
(date-range filtering on tests) and the SHPB series-metadata
``{analysis_method}`` expansion (``stress -> stress_1w, stress_3w``).
This is a cross-cutting test — exercises domain queries + series
metadata + namespace registry together.

Validates that:
- ``find_tests`` accepts a date range and returns a list without
  raising on the empty-result case.
- ``get_series_metadata_for_shpb`` expands a single ontology entry
  whose legend template contains ``{analysis_method}`` into separate
  ``_1w`` and ``_3w`` entries with the correct ``analysis_method``
  marker.

Slated for relocation to ``tests/integration/`` once
``/write-integration-tests`` lands.
"""

import pytest


# ============================================================================
# Date-range filtering on tests
# ============================================================================

class TestFindTestsByDateRange:
    """``find_tests`` accepts ``date_from`` / ``date_to`` strings or
    ``date`` objects. The query path uses
    :func:`binding_helpers.filter_date` which produces ``xsd:date``
    literals — the test exercises the query path itself, not the
    presence of matching tests."""

    def test_string_date_range_returns_list(self, ontology_manager):
        results = ontology_manager.domain_queries.find_tests(
            date_from="2025-01-01", date_to="2025-01-31",
        )
        assert isinstance(results, list)

    def test_open_ended_from_returns_list(self, ontology_manager):
        results = ontology_manager.domain_queries.find_tests(
            date_from="2020-01-01",
        )
        assert isinstance(results, list)

    def test_open_ended_to_returns_list(self, ontology_manager):
        results = ontology_manager.domain_queries.find_tests(
            date_to="2030-01-01",
        )
        assert isinstance(results, list)


# ============================================================================
# SHPB series {analysis_method} expansion
# ============================================================================

class TestSeriesMetadataExpansion:
    """A single ontology ``dyn:SeriesType`` whose legend template contains
    ``{analysis_method}`` expands into ``_1w`` / ``_3w`` entries — the
    SHPB pipeline reads these as method-specific columns. Pinned to
    surface any drift in the expansion logic that would silently break
    column lookups in the I/O layer."""

    @pytest.fixture
    def metadata(self, ontology_manager):
        return ontology_manager.domain_queries.get_series_metadata_for_shpb()

    def test_stress_expanded_to_method_variants(self, metadata):
        assert "stress_1w" in metadata
        assert "stress_3w" in metadata

    def test_analysis_method_marker_is_human_label(self, metadata):
        """Marker is the human label ``'1-wave'`` / ``'3-wave'``, not
        the suffix. Consumers display this in legends."""
        assert metadata["stress_1w"]["analysis_method"] == "1-wave"
        assert metadata["stress_3w"]["analysis_method"] == "3-wave"

    def test_expansion_preserves_unit_and_quantity_kind(self, metadata):
        """The _1w and _3w siblings share the same unit + quantity_kind
        — they differ only in legend_name + analysis_method."""
        assert metadata["stress_1w"]["unit"] == metadata["stress_3w"]["unit"]
        assert metadata["stress_1w"]["quantity_kind"] == metadata["stress_3w"]["quantity_kind"]
