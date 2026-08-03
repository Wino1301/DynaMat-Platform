"""Ontology + page-id constants for the Strength-Model Calibration Wizard.

Role
----
Single source of truth for the ``dyn:`` URIs the wizard threads
through every page, plus the page-id integers QWizard uses to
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
- :class:`dyn:PINN` / :class:`dyn:SimplifiedFit` — method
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
- :data:`MODEL_JOHNSON_COOK`
- :data:`MODEL_ZERILLI_ARMSTRONG`
- :data:`PAGE_LAUNCHER`
- :data:`PAGE_DQV_SETUP`
- :data:`PAGE_DATASET_EXPLORATION`
- :data:`PAGE_TRAINING_CONFIG`
- :data:`PAGE_EVALUATION`
- :data:`PAGE_MODEL_ASSESSOR`
- :data:`PAGE_RESIDUAL_OVERLAY`
- :data:`PAGE_MODEL_BROWSER`
- :data:`PAGE_BRANCH_DECOMPOSITION`
- :data:`PAGE_MANIFOLD_PROBES`
- :data:`PAGE_OOD_SURFACES`
- :data:`PAGE_FORWARD_PREDICTIONS`
- :data:`PAGE_FORWARD_VALIDATION`
- :data:`PAGE_EXPORT`
- :data:`PAGE_FIT_SUMMARY`
- :data:`PAGE_FIT_ASSESSMENT`
- :func:`view_target_page`
"""

DYN_NS = "https://dynamat.utep.edu/ontology#"

# Ontology class URIs used for form building
CALIBRATION_CONFIG_URI = f"{DYN_NS}CalibrationConfig"
PINN_HYPERPARAMETER_URI = f"{DYN_NS}PINNHyperparameterConfig"
SIMPLIFIED_FIT_HYPERPARAMETER_URI = f"{DYN_NS}SimplifiedFitHyperparameterConfig"
CALIBRATION_METHOD_URI = f"{DYN_NS}CalibrationMethod"
MATERIAL_URI = f"{DYN_NS}Material"

# CalibrationMethod individual URIs.  ``dyn:PINN`` is the model-agnostic
# Physics-Informed Neural Network method (trains JC or ZA); renamed from
# the old ``JCPINN`` individual 2026-06-25 to deconflate the PINN method
# from the JC model.
# See ``class_individuals/jc_calibration_individuals.ttl``.
METHOD_PINN = f"{DYN_NS}PINN"
METHOD_SIMPLIFIED_FIT = f"{DYN_NS}SimplifiedFit"

# Constitutive-model **family** keys — orthogonal to the calibration method
# (either method can fit either model).  These are the registry family
# strings consumed by ``CalibrationExperimentLoader.load(model=...)`` and
# ``models_for_family`` (NOT dyn: URIs); the loader resolves the
# Zerilli-Armstrong FCC/BCC variant from the material's crystal structure.
MODEL_JOHNSON_COOK = "johnson_cook"
MODEL_ZERILLI_ARMSTRONG = "zerilli_armstrong"

# Page IDs.  Page 0 is the Model Browser launcher (CalibrationLauncherPage)
# that offers four workflows — New, Load (Read-Only), Fork, Continue
# Training — for picking between a fresh calibration and reopening one
# of the prior runs on disk.  When the wizard is constructed without
# ``initial_run_dir`` it starts on PAGE_LAUNCHER; with an ``initial_run_dir``
# it auto-selects the matching row and advances directly to
# PAGE_MODEL_ASSESSOR in view-only mode.
#
# The 2026-05-22 launcher insertion shifted every downstream ID by +1.
# Page 7 stays vacant (formerly PAGE_SURFACES, consolidated into Page 6
# Residual Overlay); the vacant slot moved from old-7 to new-8.
PAGE_LAUNCHER = 0
PAGE_DQV_SETUP = 1
PAGE_DATASET_EXPLORATION = 2
PAGE_TRAINING_CONFIG = 3
PAGE_EVALUATION = 4
PAGE_MODEL_ASSESSOR = 5
PAGE_RESIDUAL_OVERLAY = 6
PAGE_MODEL_BROWSER = 7
# Page ID 8 was vacated when the in-distribution trajectory-predictions
# page (formerly PAGE_SURFACES at 7 pre-launcher) was consolidated into
# PAGE_RESIDUAL_OVERLAY.  The per-run diagnostic battery reclaimed the
# slot in 2026-08: Branch Decomposition sits immediately before the OOD
# surfaces because both are model-global views of the same network —
# one by factor, one as a composed surface.
PAGE_BRANCH_DECOMPOSITION = 8
PAGE_OOD_SURFACES = 9
PAGE_FORWARD_PREDICTIONS = 10
PAGE_FORWARD_VALIDATION = 11
PAGE_EXPORT = 12

# SimplifiedFit evaluation pages.  Appended at the right of the
# existing integer set per the stable-IDs convention (the launcher
# insertion established "append, don't renumber").  They are shown only
# on the SimplifiedFit branch: TrainingConfigPage.nextId routes here
# instead of PAGE_EVALUATION, the two pages chain to PAGE_EXPORT, and
# ExportPage.nextId returns -1 so the PINN flow never falls through into
# them.  The PINN evaluation pages (4-11) have no SimplifiedFit analogue
# (no NN, loss curves, checkpoints, or forward solver), so the scipy fit
# gets its own pair: a parameter/convergence summary and a per-test
# assessment + observed/JC residual overlay.
PAGE_FIT_SUMMARY = 13
PAGE_FIT_ASSESSMENT = 14

# Trajectory Probes (PAGE_MANIFOLD_PROBES, name kept under the
# stable-ids rule) — the trajectory half of the per-run diagnostic
# battery whose factor half is PAGE_BRANCH_DECOMPOSITION.  Appended at
# the right of the integer set per the stable-ids convention ("append,
# don't renumber"), which means the default "next larger id" navigation
# rule cannot reach it in workflow order.  The pair therefore chains
# explicitly: PAGE_BRANCH_DECOMPOSITION.nextId() -> here, and
# ManifoldProbesPage.nextId() -> PAGE_OOD_SURFACES.  The SimplifiedFit
# branch never reaches either page (it routes from TrainingConfigPage
# straight to PAGE_FIT_SUMMARY).
PAGE_MANIFOLD_PROBES = 15


def view_target_page(method_uri: str | None) -> int:
    """First evaluation page to open when viewing a loaded run.

    SimplifiedFit runs open on their own summary page (the PINN
    evaluation page has no closed-form-fit content); every other method
    opens on :data:`PAGE_EVALUATION`.  Shared by the launcher's Load
    action and the wizard's ``initial_run_dir`` auto-load so both route
    a loaded run to the right first page.
    """
    if method_uri == METHOD_SIMPLIFIED_FIT:
        return PAGE_FIT_SUMMARY
    return PAGE_EVALUATION
