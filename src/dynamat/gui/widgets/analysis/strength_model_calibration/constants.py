"""Ontology + page-id constants for the JC-PINN Calibration Wizard.

Role
----
Single source of truth for the ``dyn:`` URIs the wizard threads
through every page, plus the four page-id integers QWizard uses to
register and navigate between pages.

Ontology Terms
--------------
- :class:`dyn:CalibrationConfig` — auto-built form on Page 1
  (DataWindow knobs consumed by the loader: stress-drop fraction +
  minimum stress / strain thresholds).
- :class:`dyn:PINNHyperparameterConfig` /
  :class:`dyn:SimplifiedFitHyperparameterConfig` — per-method
  hyperparameter forms on Page 3.
- :class:`dyn:CalibrationMethod` — class of the method individuals.
- :class:`dyn:Material` — domain root for the material combo on
  Page 1.
- :class:`dyn:JCPINN` / :class:`dyn:SimplifiedFit` — method
  individuals selected by the Page 3 combo; values match the
  writer's ``_SCHEMA_SPECS`` registry keys (``"PINN"`` /
  ``"SimplifiedFit"``).

Public API
----------
- :data:`DYN_NS`
- :data:`CALIBRATION_CONFIG_URI`
- :data:`PINN_HYPERPARAMETER_URI`
- :data:`SIMPLIFIED_FIT_HYPERPARAMETER_URI`
- :data:`CALIBRATION_METHOD_URI`
- :data:`MATERIAL_URI`
- :data:`METHOD_PINN`
- :data:`METHOD_SIMPLIFIED_FIT`
- :data:`PAGE_DQV_SETUP`
- :data:`PAGE_DATASET_EXPLORATION`
- :data:`PAGE_TRAINING_CONFIG`
- :data:`PAGE_EVALUATION`
- :data:`PAGE_MODEL_ASSESSOR`
- :data:`PAGE_RESIDUAL_OVERLAY`
- :data:`PAGE_MODEL_BROWSER`
- :data:`PAGE_OOD_SURFACES`
- :data:`PAGE_FORWARD_PREDICTIONS`
- :data:`PAGE_FORWARD_VALIDATION`
- :data:`PAGE_EXPORT`
"""

DYN_NS = "https://dynamat.utep.edu/ontology#"

# Ontology class URIs used for form building
CALIBRATION_CONFIG_URI = f"{DYN_NS}CalibrationConfig"
PINN_HYPERPARAMETER_URI = f"{DYN_NS}PINNHyperparameterConfig"
SIMPLIFIED_FIT_HYPERPARAMETER_URI = f"{DYN_NS}SimplifiedFitHyperparameterConfig"
CALIBRATION_METHOD_URI = f"{DYN_NS}CalibrationMethod"
MATERIAL_URI = f"{DYN_NS}Material"

# CalibrationMethod individual URIs.  The JC-targeting PINN method
# individual is named ``dyn:JCPINN`` (not the bare ``PINN`` name) so
# future PINN variants targeting other constitutive models —
# Zerilli-Armstrong, JH-2, etc. — can each have their own dedicated
# CalibrationMethod individual without overloading the original name.
# See ``class_individuals/jc_calibration_individuals.ttl``.
METHOD_PINN = f"{DYN_NS}JCPINN"
METHOD_SIMPLIFIED_FIT = f"{DYN_NS}SimplifiedFit"

# Page IDs.  The wizard is expanding past its original 4 pages into a
# longer evaluation workflow that mirrors
# ``notebooks/JC-PINN/JC_PINN_Evaluation.ipynb``; new page IDs append
# rather than reshuffle to keep the integer values stable for any
# external consumer that hardcoded them.
PAGE_DQV_SETUP = 0
PAGE_DATASET_EXPLORATION = 1
PAGE_TRAINING_CONFIG = 2
PAGE_EVALUATION = 3
PAGE_MODEL_ASSESSOR = 4
PAGE_RESIDUAL_OVERLAY = 5
PAGE_MODEL_BROWSER = 6
# Page ID 7 (formerly PAGE_SURFACES) is intentionally vacant —
# the in-distribution trajectory-predictions page was consolidated
# into Page 6 (Residual Overlay) since both surfaced the same
# observed/NN/JC data.  Downstream IDs preserved so external
# consumers that hardcoded them keep working.
PAGE_OOD_SURFACES = 8
PAGE_FORWARD_PREDICTIONS = 9
PAGE_FORWARD_VALIDATION = 10
PAGE_EXPORT = 11
