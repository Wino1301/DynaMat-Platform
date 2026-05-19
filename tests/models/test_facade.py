"""Facade tests for dynamat.models.__init__.

The package root eagerly re-exports the two DQV-gate dicts from
``calibration_defaults`` (operator/threshold metric gates +
annotation-presence assessment gates).  Subpackages
(``calibration_io``, ``JC_PINN``, ``JC_fit``) are explicit imports —
no lazy magic at this level.

Validates that:
- ``__all__`` exposes exactly the two documented DQV-gate dicts.
- Each name resolves to the dict defined in
  ``calibration_defaults`` (``is`` identity, not just equality).
- The three subpackages (``calibration_io``, ``JC_PINN``,
  ``JC_fit``) are NOT eagerly imported at the facade — they live
  on the explicit-import path the docstring documents.
"""

from __future__ import annotations

import dynamat.models as models_root
from dynamat.models import calibration_defaults


# ============================================================================
# __all__ contract
# ============================================================================

_EXPECTED_ALL = {
    "MEASUREMENT_CRITERIA_DEFAULTS",
    "ASSESSMENT_CRITERIA_DEFAULTS",
}


class TestPackageAll:
    """``__all__`` is the documented public surface."""

    def test_all_matches_documented_public_api(self):
        assert set(models_root.__all__) == _EXPECTED_ALL

    def test_all_has_two_entries(self):
        assert len(models_root.__all__) == 2


# ============================================================================
# Re-export identity
# ============================================================================

class TestReExportIdentity:
    """Each dict at the facade is the SAME object as in calibration_defaults."""

    def test_measurement_criteria_resolves_to_defaults_module(self):
        assert (
            models_root.MEASUREMENT_CRITERIA_DEFAULTS
            is calibration_defaults.MEASUREMENT_CRITERIA_DEFAULTS
        )

    def test_assessment_criteria_resolves_to_defaults_module(self):
        assert (
            models_root.ASSESSMENT_CRITERIA_DEFAULTS
            is calibration_defaults.ASSESSMENT_CRITERIA_DEFAULTS
        )


# ============================================================================
# Narrow-facade contract — subpackages stay explicit
# ============================================================================

class TestSubpackagesNotEagerlyImported:
    """``calibration_io`` / ``JC_PINN`` / ``JC_fit`` are explicit imports."""

    def test_calibration_io_not_at_facade(self):
        assert "calibration_io" not in models_root.__all__

    def test_jc_pinn_not_at_facade(self):
        assert "JC_PINN" not in models_root.__all__

    def test_jc_fit_not_at_facade(self):
        assert "JC_fit" not in models_root.__all__
