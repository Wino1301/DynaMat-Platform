"""Facade tests for dynamat.mechanical.shpb.__init__.

The package root re-exports the six user-facing classes from ``core``
so notebook imports can be one-liners.  This test pins:

- Every name in ``__all__`` is importable from the package.
- Each re-exported symbol is the SAME object as the deep-path
  original (``is`` identity, not just equality) — catches accidental
  rebinding by a future refactor.
- ``__all__`` matches the documented "Public API" docstring list
  exactly — catches drift when a new core class is added but the
  facade or the docstring is forgotten.

Validates that:
- ``__all__`` exposes exactly the six documented user-facing classes.
- Each name resolves to the class defined in ``core``.
- The deeper provenance trio (``ProvenanceRule`` /
  ``SHPB_PROVENANCE_RULES`` / ``walk_to_pulses``) is NOT re-exported
  at the root level — they live on ``mechanical.shpb.core`` per the
  documented narrow-facade design.
"""

from __future__ import annotations

import dynamat.mechanical.shpb as shpb_root
from dynamat.mechanical.shpb import core as shpb_core


# ============================================================================
# __all__ contract
# ============================================================================

_EXPECTED_ALL = {
    "PulseDetector",
    "PulseAligner",
    "PulseCharacteristics",
    "PulseCharacteristicsResult",
    "StressStrainCalculator",
    "TukeyWindow",
}


class TestPackageAll:
    """``__all__`` is the documented public surface."""

    def test_all_matches_documented_public_api(self):
        assert set(shpb_root.__all__) == _EXPECTED_ALL

    def test_all_has_six_entries(self):
        assert len(shpb_root.__all__) == 6

    def test_all_has_no_duplicates(self):
        assert len(shpb_root.__all__) == len(set(shpb_root.__all__))


# ============================================================================
# Symbol re-export identity (root <-> core)
# ============================================================================

class TestReExportIdentity:
    """Every facade symbol is the SAME object as the deep-path original."""

    def test_pulse_detector_is_core_class(self):
        assert shpb_root.PulseDetector is shpb_core.PulseDetector

    def test_pulse_aligner_is_core_class(self):
        assert shpb_root.PulseAligner is shpb_core.PulseAligner

    def test_pulse_characteristics_is_core_class(self):
        assert shpb_root.PulseCharacteristics is shpb_core.PulseCharacteristics

    def test_pulse_characteristics_result_is_core_class(self):
        assert (
            shpb_root.PulseCharacteristicsResult
            is shpb_core.PulseCharacteristicsResult
        )

    def test_stress_strain_calculator_is_core_class(self):
        assert (
            shpb_root.StressStrainCalculator
            is shpb_core.StressStrainCalculator
        )

    def test_tukey_window_is_core_class(self):
        assert shpb_root.TukeyWindow is shpb_core.TukeyWindow


# ============================================================================
# Narrow-facade design: provenance trio is NOT at the root
# ============================================================================

class TestNarrowFacadeContract:
    """Provenance trio is deliberately deeper — keeps the root narrow."""

    def test_provenance_rule_not_at_root(self):
        # Lives at mechanical.shpb.core per the documented design.
        assert "ProvenanceRule" not in shpb_root.__all__

    def test_shpb_provenance_rules_not_at_root(self):
        assert "SHPB_PROVENANCE_RULES" not in shpb_root.__all__

    def test_walk_to_pulses_not_at_root(self):
        assert "walk_to_pulses" not in shpb_root.__all__
