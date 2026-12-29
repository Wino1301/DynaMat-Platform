"""Facade tests for dynamat.models.calibration.io.__init__.

The ``calibration_io`` subpackage owns the shared RDF + JSON
writers consumed by both ``PINN`` and ``Fit`` (Decision 6 of
the doc pass — single source of truth for the
:class:`dyn:JCCalibrationActivity` schema).  Its ``__init__``
re-exports the writers from three sibling modules, plus the
run-name identity helpers those writers embed in every card /
activity URI (``run_names``, added 2026-08-07 when the FEA
comparison plot became a second consumer).

Validates that:
- ``__all__`` exposes exactly the documented public symbols.
- ``CalibrationTTLWriter`` resolves to
  ``ttl_writer.CalibrationTTLWriter``.
- ``EnsembleTTLWriter`` resolves to
  ``ensemble_writer.EnsembleTTLWriter`` and is a subclass of
  ``CalibrationTTLWriter`` (documented inheritance for shared
  URI / QV / DQV helpers).
- ``TrainingCardWriter`` resolves to
  ``json_writer.TrainingCardWriter``.
- ``JC_PARAM_MAP`` resolves to ``ttl_writer.JC_PARAM_MAP`` and is
  a non-empty dict mapping the 5 JC parameter names to their RDF
  metadata.
- the ``run_names`` helpers resolve to their sibling module.
"""

from __future__ import annotations

import pytest

from dynamat.models.calibration import io as calibration_io
from dynamat.models.calibration.io import (
    ensemble_writer,
    json_writer,
    run_names,
    ttl_writer,
)


# ============================================================================
# __all__ contract
# ============================================================================

_EXPECTED_ALL = {
    "CalibrationTTLWriter",
    "EnsembleTTLWriter",
    "TrainingCardWriter",
    "JC_PARAM_MAP",
    "applicability_conditions",
    # The card's quality values, from an assessment summary and back.
    "quality_measurements",
    "quality_summary",
    "validation_measurements",
    # Run-name identity helpers — the token these writers embed in every
    # card / activity URI, parsed back out by downstream display code.
    "RUN_NAME_RE",
    "RunName",
    "parse_run_name",
    "run_display_label",
    "run_name_from_card_uri",
    # The URI of the tests a run held out, shared by its config and card.
    "validation_set_uri",
    # Token surgery: substituting the sequence (the Export page's
    # renumber) and minting the card URI a run name names.
    "renumbered_run_name",
    "card_local_name",
}


class TestPackageAll:
    """``__all__`` is the documented public surface."""

    def test_all_matches_documented_public_api(self):
        assert set(calibration_io.__all__) == _EXPECTED_ALL

    def test_all_matches_expected_length(self):
        # Length as well as membership, so a duplicate or an accidental
        # re-add is caught rather than absorbed by the set comparison.
        assert len(calibration_io.__all__) == len(_EXPECTED_ALL)

    def test_all_has_no_duplicates(self):
        assert len(calibration_io.__all__) == len(set(calibration_io.__all__))


# ============================================================================
# Re-export identity
# ============================================================================

class TestReExportIdentity:
    """Every facade symbol is the SAME object as the deep-path original."""

    def test_calibration_ttl_writer_resolves_to_ttl_writer_module(self):
        assert (
            calibration_io.CalibrationTTLWriter
            is ttl_writer.CalibrationTTLWriter
        )

    def test_ensemble_ttl_writer_resolves_to_ensemble_writer_module(self):
        assert (
            calibration_io.EnsembleTTLWriter
            is ensemble_writer.EnsembleTTLWriter
        )

    def test_training_card_writer_resolves_to_json_writer_module(self):
        assert (
            calibration_io.TrainingCardWriter
            is json_writer.TrainingCardWriter
        )

    def test_jc_param_map_resolves_to_ttl_writer_module(self):
        assert calibration_io.JC_PARAM_MAP is ttl_writer.JC_PARAM_MAP

    @pytest.mark.parametrize(
        "symbol",
        ["RUN_NAME_RE", "RunName", "parse_run_name", "run_display_label",
         "run_name_from_card_uri"],
    )
    def test_run_name_helpers_resolve_to_run_names_module(self, symbol):
        assert getattr(calibration_io, symbol) is getattr(run_names, symbol)


# ============================================================================
# Documented contracts
# ============================================================================

class TestDocumentedInvariants:
    """Pins documented invariants from the facade docstring."""

    def test_ensemble_writer_inherits_from_per_seed_writer(self):
        # Docstring: "EnsembleTTLWriter inherits from CalibrationTTLWriter
        # and adds two methods for the ensemble-level pair".
        assert issubclass(
            calibration_io.EnsembleTTLWriter,
            calibration_io.CalibrationTTLWriter,
        )

    def test_jc_param_map_is_non_empty_dict(self):
        # Docstring: "shared JC-parameter → ontology mapping".
        assert isinstance(calibration_io.JC_PARAM_MAP, dict)
        assert len(calibration_io.JC_PARAM_MAP) > 0

    def test_jc_param_map_has_five_parameters(self):
        # JC model has exactly 5 parameters: A, B, n, C, m.
        # Docstring: "the 5 JC parameter names".
        assert len(calibration_io.JC_PARAM_MAP) == 5
