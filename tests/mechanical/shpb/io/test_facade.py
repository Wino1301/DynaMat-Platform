"""Facade tests for dynamat.mechanical.shpb.io.__init__.

The ``io`` subpackage bridges the SHPB analysis pipeline to raw CSV
and RDF.  Its ``__init__`` re-exports four symbols from four sibling
modules.  This test pins the facade contract.

Validates that:
- ``__all__`` exposes exactly the four documented public symbols.
- ``SpecimenLoader`` resolves to ``specimen_loader.SpecimenLoader``.
- ``CSVDataHandler`` resolves to ``csv_data_handler.CSVDataHandler``.
- ``build_calculator`` resolves to
  ``calculator_builder.build_calculator``.
- ``build_series_graph`` resolves to
  ``results_graph_builder.build_series_graph``.
- ``series_config`` is NOT re-exported as a flat name even though
  the io README documents its public functions
  (``get_series_metadata`` / ``get_windowed_series_metadata``);
  callers reach them through the submodule path, per the facade
  docstring's narrow-API choice.
"""

from __future__ import annotations

from dynamat.mechanical.shpb import io
from dynamat.mechanical.shpb.io import (
    calculator_builder,
    csv_data_handler,
    results_graph_builder,
    specimen_loader,
)


# ============================================================================
# __all__ contract
# ============================================================================

_EXPECTED_ALL = {
    "SpecimenLoader",
    "CSVDataHandler",
    "build_calculator",
    "build_series_graph",
}


class TestPackageAll:
    """``__all__`` is the documented public surface."""

    def test_all_matches_documented_public_api(self):
        assert set(io.__all__) == _EXPECTED_ALL

    def test_all_has_four_entries(self):
        assert len(io.__all__) == 4

    def test_all_has_no_duplicates(self):
        assert len(io.__all__) == len(set(io.__all__))


# ============================================================================
# Symbol re-export identity
# ============================================================================

class TestReExportIdentity:
    """Every facade symbol is the SAME object as the deep-path original."""

    def test_specimen_loader_resolves_to_specimen_loader_module(self):
        assert io.SpecimenLoader is specimen_loader.SpecimenLoader

    def test_csv_data_handler_resolves_to_csv_data_handler_module(self):
        assert io.CSVDataHandler is csv_data_handler.CSVDataHandler

    def test_build_calculator_resolves_to_calculator_builder_module(self):
        assert io.build_calculator is calculator_builder.build_calculator

    def test_build_series_graph_resolves_to_results_graph_builder_module(self):
        assert (
            io.build_series_graph
            is results_graph_builder.build_series_graph
        )


# ============================================================================
# Narrow-facade contract: series_config functions remain submodule-scoped
# ============================================================================

class TestSeriesConfigStaysScoped:
    """``series_config`` functions are NOT flattened onto the facade."""

    def test_get_series_metadata_not_at_facade(self):
        assert "get_series_metadata" not in io.__all__

    def test_get_windowed_series_metadata_not_at_facade(self):
        assert "get_windowed_series_metadata" not in io.__all__
