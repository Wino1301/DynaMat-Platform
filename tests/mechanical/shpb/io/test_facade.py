"""Facade tests for dynamat.mechanical.shpb.io.__init__.

The ``io`` subpackage bridges the SHPB analysis pipeline to raw CSV
and RDF.  Its ``__init__`` re-exports ten symbols from seven sibling
modules.  This test pins the facade contract.

Validates that:
- ``__all__`` exposes exactly the ten documented public symbols.
- ``SpecimenLoader`` resolves to ``specimen_loader.SpecimenLoader``.
- ``CSVDataHandler`` resolves to ``csv_data_handler.CSVDataHandler``.
- ``build_calculator`` resolves to
  ``calculator_builder.build_calculator``.
- ``build_series_graph`` resolves to
  ``results_graph_builder.build_series_graph``.
- ``TestTTLLoader`` / ``SHPBStateLike`` resolve to ``ttl_loader``, and
  ``resolve_equipment`` to ``equipment_resolver`` — the single TTL
  parser and the single equipment resolver, both shared by the SHPB
  wizard and the headless regenerator.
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
    equipment_resolver,
    results_graph_builder,
    specimen_loader,
    ttl_loader,
)


# ============================================================================
# __all__ contract
# ============================================================================

_EXPECTED_ALL = {
    "SpecimenLoader",
    "CSVDataHandler",
    "TestTTLLoader",
    "SHPBStateLike",
    "build_calculator",
    "build_series_graph",
    "resolve_equipment",
    "RecordWriteResult",
    "assemble_test_graph",
    "write_test_bundle",
}


class TestPackageAll:
    """``__all__`` is the documented public surface."""

    def test_all_matches_documented_public_api(self):
        assert set(io.__all__) == _EXPECTED_ALL

    def test_all_has_ten_entries(self):
        assert len(io.__all__) == len(_EXPECTED_ALL)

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

    def test_ttl_loader_resolves_to_ttl_loader_module(self):
        assert io.TestTTLLoader is ttl_loader.TestTTLLoader

    def test_state_protocol_resolves_to_ttl_loader_module(self):
        assert io.SHPBStateLike is ttl_loader.SHPBStateLike

    def test_resolve_equipment_resolves_to_equipment_resolver_module(self):
        assert io.resolve_equipment is equipment_resolver.resolve_equipment


# ============================================================================
# Narrow-facade contract: series_config functions remain submodule-scoped
# ============================================================================

class TestSeriesConfigStaysScoped:
    """``series_config`` functions are NOT flattened onto the facade."""

    def test_get_series_metadata_not_at_facade(self):
        assert "get_series_metadata" not in io.__all__

    def test_get_windowed_series_metadata_not_at_facade(self):
        assert "get_windowed_series_metadata" not in io.__all__
