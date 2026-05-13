"""DynaMat constitutive model calibration packages.

Role
----
Three sibling packages share a single calibration RDF schema:

- :mod:`.JC_PINN` — Physics-Informed Neural Network calibration of
  the Johnson-Cook flow-stress model.  3-phase curriculum
  (data warm-up → physics ramp → full-weight + cosine LR annealing),
  separable network + differentiable JC layer, Hessian uncertainty,
  multi-seed ensembles.
- :mod:`.JC_fit` — baseline simplified-fit calibration via
  ``scipy.optimize.least_squares`` over the standard JC analytic
  form.  No PyTorch dependency; produces the same RDF + JSON
  artefacts as the PINN path.
- :mod:`.calibration_io` — shared RDF (TTL) + JSON writers
  (:class:`CalibrationTTLWriter`, :class:`EnsembleTTLWriter`,
  :class:`TrainingCardWriter`).  Cross-method source of truth for
  the :class:`dyn:JCCalibrationActivity` /
  :class:`dyn:JCParameterCard` schema (Decision 6 of the doc pass).
  Both :mod:`.JC_PINN` and :mod:`.JC_fit` import from here directly;
  adding a third calibration method means adding a consumer, not a
  new RDF schema.

Plus :mod:`.calibration_defaults` — flat module of DQV gating
defaults (numeric metric criteria + annotation-presence criteria)
re-exported eagerly from this package root for notebook + GUI
discoverability.

Ontology Terms
--------------
None directly read or written at this level — see the subpackage
docstrings for the URI inventories of each writer / loader / trainer.

Public API
----------
Eager (no torch / scipy dependency):

- :data:`MEASUREMENT_CRITERIA_DEFAULTS` — DQV numeric gates
  (``{metric_uri: (operator, threshold)}``).
- :data:`ASSESSMENT_CRITERIA_DEFAULTS` — DQV annotation gates
  (``{annotation_uri: True/False}``).

Subpackages are explicit imports — there's no lazy magic at the
``dynamat.models`` level.  Consumers reach the writers through
``dynamat.models.calibration_io`` directly, and the trainer /
runner / predictor through ``dynamat.models.JC_PINN``.
"""

from .calibration_defaults import (
    ASSESSMENT_CRITERIA_DEFAULTS,
    MEASUREMENT_CRITERIA_DEFAULTS,
)

__all__ = [
    "MEASUREMENT_CRITERIA_DEFAULTS",
    "ASSESSMENT_CRITERIA_DEFAULTS",
]
