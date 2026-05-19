"""Tests for dynamat.models.calibration_defaults.

Default DQV gating thresholds + annotation-presence criteria
consumed by both ``JC_PINN`` and ``JC_fit`` calibration paths via
the package-root re-export.  This module is a flat constants file
with no logic — tests pin the documented schema:

- Numeric metric gates: ``{metric_uri: (operator, threshold)}``
  where ``operator ∈ {">=", "<=", ">", "<", "=="}``.
- Annotation gates: ``{annotation_uri: True | False}``.

Validates that:
- Both dicts are flat ``dict`` (not OrderedDict / NamedTuple).
- Every metric-criterion value is a 2-tuple of (operator_string,
  numeric_threshold) using one of the five supported operators.
- Every assessment-criterion value is exactly ``True`` or ``False``
  (truthy ints / strings would silently break the include/exclude
  semantics documented in the module docstring).
- Every key is a ``dyn:``-prefixed URI string.
- The four documented FBC / SCD / PSC / CCC metric gates are
  present (regression guard — these are referenced by name in the
  calibration wizard's DQV-setup page).
"""

from __future__ import annotations

import pytest

from dynamat.models.calibration_defaults import (
    ASSESSMENT_CRITERIA_DEFAULTS,
    MEASUREMENT_CRITERIA_DEFAULTS,
)


_SUPPORTED_OPERATORS = {">=", "<=", ">", "<", "=="}


# ============================================================================
# MEASUREMENT_CRITERIA_DEFAULTS shape
# ============================================================================

class TestMeasurementCriteriaShape:
    """Numeric metric gates: ``{dyn:Metric_X: (op, threshold)}``."""

    def test_is_dict(self):
        assert isinstance(MEASUREMENT_CRITERIA_DEFAULTS, dict)

    def test_non_empty(self):
        assert len(MEASUREMENT_CRITERIA_DEFAULTS) > 0

    @pytest.mark.parametrize("key", list(MEASUREMENT_CRITERIA_DEFAULTS.keys()))
    def test_key_is_dyn_prefixed_uri(self, key):
        assert isinstance(key, str)
        assert key.startswith("dyn:")

    @pytest.mark.parametrize("key,value", list(MEASUREMENT_CRITERIA_DEFAULTS.items()))
    def test_value_is_operator_threshold_tuple(self, key, value):
        assert isinstance(value, tuple)
        assert len(value) == 2

    @pytest.mark.parametrize("key,value", list(MEASUREMENT_CRITERIA_DEFAULTS.items()))
    def test_operator_is_supported(self, key, value):
        op, _threshold = value
        assert op in _SUPPORTED_OPERATORS

    @pytest.mark.parametrize("key,value", list(MEASUREMENT_CRITERIA_DEFAULTS.items()))
    def test_threshold_is_numeric(self, key, value):
        _op, threshold = value
        assert isinstance(threshold, (int, float))


# ============================================================================
# Documented metrics — regression guard
# ============================================================================

class TestDocumentedMetricsPresent:
    """Four named metrics are referenced by name in the wizard."""

    @pytest.mark.parametrize("metric_uri", [
        "dyn:Metric_FBC_Plateau",
        "dyn:Metric_SCD",
        "dyn:Metric_PSC",
        "dyn:Metric_CCC",
    ])
    def test_metric_present(self, metric_uri):
        assert metric_uri in MEASUREMENT_CRITERIA_DEFAULTS

    def test_fbc_plateau_uses_ge_0p90(self):
        # Documented threshold from JC-PINN.md science-window contract.
        assert MEASUREMENT_CRITERIA_DEFAULTS["dyn:Metric_FBC_Plateau"] == (">=", 0.90)


# ============================================================================
# ASSESSMENT_CRITERIA_DEFAULTS shape
# ============================================================================

class TestAssessmentCriteriaShape:
    """Annotation gates: ``{dyn:Annotation: True | False}``."""

    def test_is_dict(self):
        assert isinstance(ASSESSMENT_CRITERIA_DEFAULTS, dict)

    def test_non_empty(self):
        assert len(ASSESSMENT_CRITERIA_DEFAULTS) > 0

    @pytest.mark.parametrize("key", list(ASSESSMENT_CRITERIA_DEFAULTS.keys()))
    def test_key_is_dyn_prefixed_uri(self, key):
        assert isinstance(key, str)
        assert key.startswith("dyn:")

    @pytest.mark.parametrize("key,value", list(ASSESSMENT_CRITERIA_DEFAULTS.items()))
    def test_value_is_strict_bool(self, key, value):
        # Strict bool, not truthy.  Truthy ints / strings would silently
        # flip the include/exclude semantics in the consumer.
        assert isinstance(value, bool)
        assert value is True or value is False


# ============================================================================
# Documented assessment gates
# ============================================================================

class TestDocumentedAssessmentsPresent:

    def test_valid_for_plastic_flow_required(self):
        # ValidForPlasticFlow=True => annotation MUST be present.
        assert ASSESSMENT_CRITERIA_DEFAULTS["dyn:ValidForPlasticFlow"] is True
