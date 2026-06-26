"""Fit: simplified least-squares Johnson-Cook calibration.

Role
----
Baseline calibration method for the Johnson-Cook flow-stress model
using ``scipy.optimize.least_squares``.  Produces the same RDF + JSON
artefacts as :mod:`dynamat.models.calibration.pinn` via the shared
:mod:`dynamat.models.calibration.io` writers — both methods serve as
peer consumers of the cross-method calibration RDF schema
(Decision 6 of the doc pass).

Three subpackages plus a lazy-import facade:

- :mod:`.core` — pure-NumPy JC equation + scipy least-squares driver.
  Two modules: :mod:`.core.jc_model` (the equation itself) and
  :mod:`.core.fit` (the optimisation loop).  No torch dependency.
- :mod:`.assessment` — Jacobian-based uncertainty
  (:mod:`.assessment.uncertainty`) + per-test fit-quality metrics
  (:mod:`.assessment.diagnostics`).  Scalar metric primitives come
  from :mod:`dynamat.models.calibration.io._metrics` so the PINN and
  Fit methods compute fit quality identically.
- :mod:`.io` — :func:`write_outputs` driver that orchestrates the
  shared calibration writers to emit the activity TTL + parameter-card
  TTL + training-card JSON.

Ontology Terms
--------------
Direct ontology coupling lives in :mod:`dynamat.models.calibration.io`
(TTL writers).  Key URIs emitted when this package's outputs are
serialised:

- :class:`dyn:JCCalibrationActivity` with ``dyn:hasMethod "SimplifiedFit"``.
- :class:`dyn:JCParameterCard` with five JC parameter
  :class:`qudt:QuantityValue` BNodes carrying ``qudt:standardUncertainty``.
- :class:`dyn:SimplifiedFitHyperparameterConfig` BNode shadowing the
  :class:`JCFitConfig` dataclass (the bridge is the ontology's
  ``gui:hasFieldName`` annotations on the 5 SimplifiedFit properties,
  read at write time by
  :meth:`dynamat.models.calibration.io.ttl_writer.CalibrationTTLWriter._load_hyperparameter_schema`
  using the ``_SCHEMA_SPECS["SimplifiedFit"]`` registry entry).
- :class:`dyn:hasIdentifiabilityFlag_M` on every parameter card.
- :class:`dqv:QualityMeasurement` BNodes for the six fit-quality DQV
  metrics.

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn` — sibling calibration method (PINN);
  consumes the same :class:`CalibrationDataset` + writes the same
  schema through :mod:`dynamat.models.calibration.io`.
- :mod:`dynamat.models.calibration.io` — shared TTL + JSON writers
  and metric primitives.
- :mod:`dynamat.ontology.query.calibration_experiment_loader` —
  upstream loader producing :class:`CalibrationDataset`.

Public API
----------
Eager (no scipy / rdflib dependency):

- :data:`PARAM_NAMES`
- :func:`jc_stress`
- :func:`jc_stress_callable`

Lazy (scipy required, imported on first attribute access):

- :class:`JCFitConfig`, :class:`FitResult`, :func:`fit_parameters`
- :class:`UncertaintyResult`, :func:`compute_uncertainty`
- :class:`DiagnosticsResult`, :func:`assess_fit`,
  :func:`write_assessment_csvs`
- :func:`write_outputs`

Notes
-----
**Lazy-import contract.**  ``jc_model.py`` is the only module
imported eagerly; everything else materialises on first attribute
access via :data:`_LAZY` so callers that only need the JC equation
(e.g. forward-solver interop) don't pull in scipy.
"""

from typing import Any

# Eager imports (NumPy only — pure-Python JC equation).
from .core.jc_model import PARAM_NAMES, jc_stress, jc_stress_callable


# Lazy-import table.  Submodule paths follow the new ``core / assessment
# / io`` subpackage layout.  Every entry resolves on first attribute
# access via the ``__getattr__`` hook below.
_LAZY: dict[str, str] = {
    # --- Core fit driver (.core.fit) ---
    "JCFitConfig":            ".core.fit",
    "FitResult":              ".core.fit",
    "fit_parameters":      ".core.fit",

    # --- Uncertainty (.assessment.uncertainty) ---
    "UncertaintyResult":      ".assessment.uncertainty",
    "compute_uncertainty":    ".assessment.uncertainty",

    # --- Diagnostics (.assessment.diagnostics) ---
    "DiagnosticsResult":      ".assessment.diagnostics",
    "assess_fit":             ".assessment.diagnostics",
    "write_assessment_csvs":  ".assessment.diagnostics",

    # --- Output writer (.io.writer) ---
    "write_outputs":          ".io.writer",
}


__all__ = [
    # Eager
    "PARAM_NAMES",
    "jc_stress",
    "jc_stress_callable",
    # Lazy (sorted alphabetically for the public surface)
    *sorted(_LAZY.keys()),
]


def __getattr__(name: str) -> Any:
    """Lazy-import dispatch for the scipy / rdflib-dependent surface.

    Raises
    ------
    AttributeError
        If ``name`` is neither in :data:`_LAZY` nor in the eager
        imports above — matches Python's default attribute-access
        semantics so ``dir()`` and autocomplete behave correctly.
    """
    if name in _LAZY:
        import importlib
        mod = importlib.import_module(_LAZY[name], __package__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
