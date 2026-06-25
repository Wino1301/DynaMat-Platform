"""Facade tests for dynamat.models.calibration.fit.__init__.

The package root has a hybrid eager/lazy facade.  Eager re-exports
are NumPy-only (``PARAM_NAMES``, ``jc_stress``, ``jc_stress_callable``)
so callers that only need the JC equation don't pull in scipy /
rdflib.  The scipy-dependent surface (fit driver, uncertainty,
diagnostics, writer) lazy-imports on first attribute access via
the ``_LAZY`` dispatch table.

Validates that:
- Eager imports are wired to ``.core.jc_model`` (``is`` identity).
- ``__all__`` exposes both the eager and the lazy names.
- Every lazy entry resolves to the documented deep-path symbol on
  first attribute access.
- Accessing an undocumented attribute raises ``AttributeError``
  (Python's default semantics — keeps ``dir()`` / autocomplete
  honest).
- The ``_LAZY`` dispatch table maps to the documented submodule
  paths (``.core.fit``, ``.assessment.uncertainty``,
  ``.assessment.diagnostics``, ``.io.writer``).
"""

from __future__ import annotations

import dynamat.models.calibration.fit as jc_fit_root
from dynamat.models.calibration.fit import _LAZY
from dynamat.models.calibration.fit.core import jc_model


# ============================================================================
# __all__ shape
# ============================================================================

_EAGER = {"PARAM_NAMES", "jc_stress", "jc_stress_callable"}
_LAZY_EXPECTED = {
    "JCFitConfig",
    "FitResult",
    "fit_jc_parameters",
    "UncertaintyResult",
    "compute_uncertainty",
    "DiagnosticsResult",
    "assess_fit",
    "write_assessment_csvs",
    "write_outputs",
}


class TestPackageAll:

    def test_all_includes_eager(self):
        for name in _EAGER:
            assert name in jc_fit_root.__all__

    def test_all_includes_lazy(self):
        for name in _LAZY_EXPECTED:
            assert name in jc_fit_root.__all__

    def test_all_matches_eager_plus_lazy(self):
        assert set(jc_fit_root.__all__) == _EAGER | _LAZY_EXPECTED


# ============================================================================
# Eager re-exports
# ============================================================================

class TestEagerReExports:

    def test_param_names_resolves_to_jc_model(self):
        assert jc_fit_root.PARAM_NAMES is jc_model.PARAM_NAMES

    def test_jc_stress_resolves_to_jc_model(self):
        assert jc_fit_root.jc_stress is jc_model.jc_stress

    def test_jc_stress_callable_resolves_to_jc_model(self):
        assert jc_fit_root.jc_stress_callable is jc_model.jc_stress_callable


# ============================================================================
# Lazy dispatch table
# ============================================================================

class TestLazyDispatchTable:
    """_LAZY maps each lazy name to its documented submodule path."""

    def test_fit_symbols_target_core_fit(self):
        for name in ("JCFitConfig", "FitResult", "fit_jc_parameters"):
            assert _LAZY[name] == ".core.fit"

    def test_uncertainty_symbols_target_assessment_uncertainty(self):
        for name in ("UncertaintyResult", "compute_uncertainty"):
            assert _LAZY[name] == ".assessment.uncertainty"

    def test_diagnostics_symbols_target_assessment_diagnostics(self):
        for name in (
            "DiagnosticsResult", "assess_fit", "write_assessment_csvs",
        ):
            assert _LAZY[name] == ".assessment.diagnostics"

    def test_writer_symbol_targets_io_writer(self):
        assert _LAZY["write_outputs"] == ".io.writer"


# ============================================================================
# Lazy __getattr__ resolution
# ============================================================================

class TestLazyResolution:

    def test_jc_fit_config_resolves(self):
        from dynamat.models.calibration.fit.core.fit import JCFitConfig
        assert jc_fit_root.JCFitConfig is JCFitConfig

    def test_fit_jc_parameters_resolves(self):
        from dynamat.models.calibration.fit.core.fit import fit_jc_parameters
        assert jc_fit_root.fit_jc_parameters is fit_jc_parameters

    def test_compute_uncertainty_resolves(self):
        from dynamat.models.calibration.fit.assessment.uncertainty import (
            compute_uncertainty,
        )
        assert jc_fit_root.compute_uncertainty is compute_uncertainty

    def test_assess_fit_resolves(self):
        from dynamat.models.calibration.fit.assessment.diagnostics import assess_fit
        assert jc_fit_root.assess_fit is assess_fit

    def test_write_outputs_resolves(self):
        from dynamat.models.calibration.fit.io.writer import write_outputs
        assert jc_fit_root.write_outputs is write_outputs


# ============================================================================
# Unknown-attr raises AttributeError
# ============================================================================

class TestUnknownAttribute:

    def test_unknown_attr_raises(self):
        import pytest as _pytest
        with _pytest.raises(AttributeError):
            jc_fit_root.NoSuchSymbol  # noqa: B018
