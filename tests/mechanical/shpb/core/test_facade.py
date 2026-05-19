"""Facade tests for dynamat.mechanical.shpb.core.__init__.

The ``core`` subpackage is the numerical core of the SHPB pipeline.
Its ``__init__`` re-exports nine symbols (six classes + the
provenance trio) from five sibling modules.  This test pins the
facade contract: every documented symbol is importable, and each
is the SAME object as the deep-path original.

Validates that:
- ``__all__`` exposes exactly the nine documented public symbols.
- Six classes resolve to their defining modules
  (``pulse_alignment.PulseAligner``,
  ``pulse_characteristics.{PulseCharacteristics, PulseCharacteristicsResult}``,
  ``pulse_windows.PulseDetector``,
  ``stress_strain.StressStrainCalculator``,
  ``tukey_window.TukeyWindow``).
- The provenance trio (``ProvenanceRule`` / ``SHPB_PROVENANCE_RULES``
  / ``walk_to_pulses``) resolves to its canonical home in
  ``stress_strain`` — per the memory note "Series provenance canonical
  at core/stress_strain.SHPB_PROVENANCE_RULES".
"""

from __future__ import annotations

from dynamat.mechanical.shpb import core
from dynamat.mechanical.shpb.core import (
    pulse_alignment,
    pulse_characteristics,
    pulse_windows,
    stress_strain,
    tukey_window,
)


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
    "ProvenanceRule",
    "SHPB_PROVENANCE_RULES",
    "walk_to_pulses",
}


class TestPackageAll:
    """``__all__`` is the documented public surface."""

    def test_all_matches_documented_public_api(self):
        assert set(core.__all__) == _EXPECTED_ALL

    def test_all_has_nine_entries(self):
        assert len(core.__all__) == 9

    def test_all_has_no_duplicates(self):
        assert len(core.__all__) == len(set(core.__all__))


# ============================================================================
# Class re-export identity
# ============================================================================

class TestClassReExportIdentity:
    """Every class is the SAME object as its defining module's class."""

    def test_pulse_detector_resolves_to_pulse_windows(self):
        assert core.PulseDetector is pulse_windows.PulseDetector

    def test_pulse_aligner_resolves_to_pulse_alignment(self):
        assert core.PulseAligner is pulse_alignment.PulseAligner

    def test_pulse_characteristics_resolves_to_pulse_characteristics(self):
        assert (
            core.PulseCharacteristics
            is pulse_characteristics.PulseCharacteristics
        )

    def test_pulse_characteristics_result_resolves_to_pulse_characteristics(self):
        assert (
            core.PulseCharacteristicsResult
            is pulse_characteristics.PulseCharacteristicsResult
        )

    def test_stress_strain_calculator_resolves_to_stress_strain(self):
        assert (
            core.StressStrainCalculator
            is stress_strain.StressStrainCalculator
        )

    def test_tukey_window_resolves_to_tukey_window(self):
        assert core.TukeyWindow is tukey_window.TukeyWindow


# ============================================================================
# Provenance trio: canonical home is stress_strain
# ============================================================================

class TestProvenanceReExportIdentity:
    """Provenance trio lives at stress_strain; the facade just re-exports."""

    def test_provenance_rule_resolves_to_stress_strain(self):
        assert core.ProvenanceRule is stress_strain.ProvenanceRule

    def test_shpb_provenance_rules_resolves_to_stress_strain(self):
        assert (
            core.SHPB_PROVENANCE_RULES is stress_strain.SHPB_PROVENANCE_RULES
        )

    def test_walk_to_pulses_resolves_to_stress_strain(self):
        assert core.walk_to_pulses is stress_strain.walk_to_pulses

    def test_provenance_rules_is_a_dict(self):
        # Memory note: dict[str, ProvenanceRule] frozen dataclass.
        assert isinstance(core.SHPB_PROVENANCE_RULES, dict)
        assert len(core.SHPB_PROVENANCE_RULES) > 0
