"""Unit tests for dynamat.gui.widgets.analysis.strength_model_calibration.constants.

Single-source-of-truth module for the Strength-Model Calibration Wizard
URIs and page-id constants.

Validates that:
- ``DYN_NS`` matches the canonical DynaMat ontology namespace.
- Class URIs (CalibrationConfig, PINNHyperparameterConfig,
  SimplifiedFitHyperparameterConfig, CalibrationMethod, Material)
  build on top of DYN_NS with the documented local names.
- Method individual URIs ``METHOD_PINN`` and
  ``METHOD_SIMPLIFIED_FIT`` resolve to the documented
  ``dyn:PINN`` / ``dyn:SimplifiedFit`` URIs.
- Page-id constants follow the post-launcher numbering 0..12 with
  ``PAGE_LAUNCHER = 0``.  Slot 8 (vacated when PAGE_SURFACES was
  consolidated into PAGE_RESIDUAL_OVERLAY) is now
  ``PAGE_BRANCH_DECOMPOSITION``, and ``PAGE_MANIFOLD_PROBES`` appends
  at 15 per the stable-ids convention — the pair is reached by
  explicit ``nextId`` chaining, not by workflow order.
"""

from __future__ import annotations

from dynamat.gui.widgets.analysis.strength_model_calibration import constants as C


# ============================================================================
# Namespace + class URIs
# ============================================================================

class TestUris:

    def test_dyn_namespace(self):
        assert C.DYN_NS == "https://dynamat.utep.edu/ontology#"

    def test_calibration_config_uri(self):
        assert C.CALIBRATION_CONFIG_URI == C.DYN_NS + "CalibrationConfig"

    def test_pinn_hyperparameter_uri(self):
        assert C.PINN_HYPERPARAMETER_URI == C.DYN_NS + "PINNHyperparameterConfig"

    def test_simplified_fit_hyperparameter_uri(self):
        assert (
            C.SIMPLIFIED_FIT_HYPERPARAMETER_URI
            == C.DYN_NS + "SimplifiedFitHyperparameterConfig"
        )

    def test_calibration_method_uri(self):
        assert C.CALIBRATION_METHOD_URI == C.DYN_NS + "CalibrationMethod"

    def test_material_uri(self):
        assert C.MATERIAL_URI == C.DYN_NS + "Material"

    def test_method_pinn(self):
        assert C.METHOD_PINN == C.DYN_NS + "PINN"

    def test_method_simplified_fit(self):
        assert C.METHOD_SIMPLIFIED_FIT == C.DYN_NS + "SimplifiedFit"


# ============================================================================
# Page-id constants
# ============================================================================

class TestPageIds:

    def test_page_ids_are_integers(self):
        for name in (
            "PAGE_LAUNCHER",
            "PAGE_DQV_SETUP", "PAGE_DATASET_EXPLORATION", "PAGE_TRAINING_CONFIG",
            "PAGE_EVALUATION", "PAGE_MODEL_ASSESSOR", "PAGE_RESIDUAL_OVERLAY",
            "PAGE_MODEL_BROWSER", "PAGE_BRANCH_DECOMPOSITION",
            "PAGE_MANIFOLD_PROBES", "PAGE_OOD_SURFACES",
            "PAGE_FORWARD_PREDICTIONS", "PAGE_FORWARD_VALIDATION", "PAGE_EXPORT",
        ):
            assert isinstance(getattr(C, name), int)

    def test_workflow_order(self):
        # Thirteen IDs in workflow order after the 2026-08 diagnostic
        # battery reclaimed the vacant slot 8 for Branch Decomposition.
        ordered = [
            C.PAGE_LAUNCHER,
            C.PAGE_DQV_SETUP, C.PAGE_DATASET_EXPLORATION, C.PAGE_TRAINING_CONFIG,
            C.PAGE_EVALUATION, C.PAGE_MODEL_ASSESSOR, C.PAGE_RESIDUAL_OVERLAY,
            C.PAGE_MODEL_BROWSER, C.PAGE_BRANCH_DECOMPOSITION,
            C.PAGE_OOD_SURFACES,
            C.PAGE_FORWARD_PREDICTIONS, C.PAGE_FORWARD_VALIDATION, C.PAGE_EXPORT,
        ]
        assert ordered == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]

    def test_manifold_probes_appends_past_the_fit_pages(self):
        # Appended, never renumbered: the page is reached by an
        # explicit nextId from PAGE_BRANCH_DECOMPOSITION, so its id
        # only has to be unique, not in workflow position.
        assert C.PAGE_MANIFOLD_PROBES == 15
        assert C.PAGE_MANIFOLD_PROBES > C.PAGE_FIT_ASSESSMENT

    def test_launcher_is_page_zero(self):
        assert C.PAGE_LAUNCHER == 0

    def test_no_duplicate_page_ids(self):
        ids = [
            C.PAGE_LAUNCHER,
            C.PAGE_DQV_SETUP, C.PAGE_DATASET_EXPLORATION, C.PAGE_TRAINING_CONFIG,
            C.PAGE_EVALUATION, C.PAGE_MODEL_ASSESSOR, C.PAGE_RESIDUAL_OVERLAY,
            C.PAGE_MODEL_BROWSER, C.PAGE_BRANCH_DECOMPOSITION,
            C.PAGE_MANIFOLD_PROBES, C.PAGE_OOD_SURFACES,
            C.PAGE_FORWARD_PREDICTIONS, C.PAGE_FORWARD_VALIDATION, C.PAGE_EXPORT,
            C.PAGE_FIT_SUMMARY, C.PAGE_FIT_ASSESSMENT,
        ]
        assert len(ids) == len(set(ids))

    def test_page_surfaces_constant_removed(self):
        # SurfacesPage consolidated into ResidualOverlay; constant gone
        # to surface any external consumer still importing it.
        assert not hasattr(C, "PAGE_SURFACES")
