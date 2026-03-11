"""JC_fit: Simplified least-squares Johnson-Cook parameter fitting.

Baseline calibration method using scipy.optimize.least_squares.
Produces identical output formats to JC_PINN (dual card TTL + JSON, DQV metrics).

Dependencies: NumPy, SciPy only (no PyTorch).
"""

# Eager imports (NumPy only)
from .jc_model import jc_stress, jc_stress_callable, PARAM_NAMES


def __getattr__(name):
    """Lazy import for SciPy/rdflib-dependent classes."""
    _lazy = {
        # fit.py (scipy)
        "JCFitConfig": ".fit",
        "FitResult": ".fit",
        "fit_jc_parameters": ".fit",
        # uncertainty.py (numpy only, but depends on FitResult)
        "UncertaintyResult": ".uncertainty",
        "compute_uncertainty": ".uncertainty",
        # diagnostics.py (numpy only)
        "DiagnosticsResult": ".diagnostics",
        "assess_fit": ".diagnostics",
        "rmse": ".diagnostics",
        "nrmse": ".diagnostics",
        "concordance_correlation": ".diagnostics",
        "mean_bias": ".diagnostics",
        "max_abs_error": ".diagnostics",
        "autocorrelation_lag1": ".diagnostics",
        # writer.py (rdflib via JC_PINN writers)
        "write_outputs": ".writer",
    }
    if name in _lazy:
        import importlib
        mod = importlib.import_module(_lazy[name], __package__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
