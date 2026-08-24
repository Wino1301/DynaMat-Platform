"""Strength-model calibration methods (model-agnostic).

Role
----
Umbrella package for the calibration *methods* that fit a constitutive
model (Johnson-Cook, Zerilli-Armstrong, ...) to SHPB stress-strain data.
The method is orthogonal to the model: every method here trains whichever
:class:`~dynamat.models.constitutive.ConstitutiveModel` the activity
selected.

Submodules
----------
- :mod:`~dynamat.models.calibration.pinn` — Physics-Informed Neural
  Network calibration (the ``dyn:PINN`` method).
- :mod:`~dynamat.models.calibration.fit` — closed-form scipy
  least-squares calibration (the ``dyn:SimplifiedFit`` method).
- :mod:`~dynamat.models.calibration.io` — shared RDF / JSON persistence
  for both methods (activity + parameter-card writers).

Ontology Terms
--------------
- ``dyn:PINN`` — the physics-informed-network calibration method
- ``dyn:SimplifiedFit`` — the closed-form least-squares method
- ``dyn:CalibrationActivity`` — the activity each method records

Related Modules
---------------
- :mod:`dynamat.models.constitutive` — the constitutive equations the
  methods here fit; the model is orthogonal to the method
- :mod:`dynamat.ontology.query.calibration_browse_queries` — reads the
  activities and parameter cards these methods write

Notes
-----
The constitutive equations themselves live in
:mod:`dynamat.models.constitutive`, not here.
"""
