"""DynaMat constitutive model calibration packages.

Role
----
The :mod:`.constitutive` equations and the :mod:`.calibration`
methods that fit them.  The method is orthogonal to the model —
every calibration method trains whichever constitutive model the
activity selected (Johnson-Cook or Zerilli-Armstrong).

- :mod:`.constitutive` — the flow-stress equations + parameter
  registry (Johnson-Cook, Zerilli-Armstrong FCC/BCC).
- :mod:`.calibration` — umbrella for the calibration methods, which
  share a single RDF schema:

  - :mod:`.calibration.pinn` — Physics-Informed Neural Network
    calibration (the ``dyn:PINN`` method).  3-phase curriculum
    (data warm-up → physics ramp → full-weight + cosine LR
    annealing), separable network + differentiable constitutive
    layer, Hessian uncertainty, multi-seed ensembles.
  - :mod:`.calibration.fit` — baseline simplified-fit calibration
    via ``scipy.optimize.least_squares`` (the ``dyn:SimplifiedFit``
    method).  No PyTorch dependency; same RDF + JSON artefacts as
    the PINN path.
  - :mod:`.calibration.io` — shared RDF (TTL) + JSON writers
    (:class:`CalibrationTTLWriter`, :class:`EnsembleTTLWriter`,
    :class:`TrainingCardWriter`).  Cross-method source of truth for
    the activity / parameter-card schema; both methods import from
    here directly, so adding a third method means adding a consumer,
    not a new RDF schema.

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
``dynamat.models.calibration.io`` directly, and the trainer /
runner / predictor through ``dynamat.models.calibration.pinn``.
"""

from .calibration_defaults import (
    ASSESSMENT_CRITERIA_DEFAULTS,
    MEASUREMENT_CRITERIA_DEFAULTS,
)

__all__ = [
    "MEASUREMENT_CRITERIA_DEFAULTS",
    "ASSESSMENT_CRITERIA_DEFAULTS",
]
