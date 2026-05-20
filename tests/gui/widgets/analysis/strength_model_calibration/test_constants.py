"""Unit tests for dynamat.gui.widgets.analysis.strength_model_calibration.constants.

Single-source-of-truth module for the JC-PINN Calibration Wizard
URIs and page-id constants.

Validates that:
- ``DYN_NS`` matches the canonical DynaMat ontology namespace.
- Class URIs (CalibrationConfig, PINNHyperparameterConfig,
  SimplifiedFitHyperparameterConfig, CalibrationMethod, Material)
  build on top of DYN_NS with the documented local names.
- Method individual URIs ``METHOD_PINN`` and
  ``METHOD_SIMPLIFIED_FIT`` resolve to the documented
  ``dyn:JCPINN`` / ``dyn:SimplifiedFit`` URIs.
- Page-id constants are stable integers 0..11 in the documented
  workflow order (no gaps, no overlaps).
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
        assert C.METHOD_PINN == C.DYN_NS + "JCPINN"

    def test_method_simplified_fit(self):
        assert C.METHOD_SIMPLIFIED_FIT == C.DYN_NS + "SimplifiedFit"


# ============================================================================
# Page-id constants
# ============================================================================

class TestPageIds:

    def test_page_ids_are_integers(self):
        # PAGE_SURFACES (=7) intentionally absent — the SurfacesPage
        # was consolidated into Page 6 (Residual Overlay).  The
        # integer 7 is left vacant in constants.py to keep downstream
        # IDs stable for external consumers.
        for name in (
            "PAGE_DQV_SETUP", "PAGE_DATASET_EXPLORATION", "PAGE_TRAINING_CONFIG",
            "PAGE_EVALUATION", "PAGE_MODEL_ASSESSOR", "PAGE_RESIDUAL_OVERLAY",
            "PAGE_MODEL_BROWSER", "PAGE_OOD_SURFACES",
            "PAGE_FORWARD_PREDICTIONS", "PAGE_FORWARD_VALIDATION", "PAGE_EXPORT",
        ):
            assert isinstance(getattr(C, name), int)

    def test_workflow_order(self):
        # The wizard's documented page order — pinned because external
        # consumers may have hardcoded these integers.  Eleven IDs after
        # the SurfacesPage consolidation, with a vacant 7 between
        # MODEL_BROWSER (6) and OOD_SURFACES (8).
        ordered = [
            C.PAGE_DQV_SETUP, C.PAGE_DATASET_EXPLORATION, C.PAGE_TRAINING_CONFIG,
            C.PAGE_EVALUATION, C.PAGE_MODEL_ASSESSOR, C.PAGE_RESIDUAL_OVERLAY,
            C.PAGE_MODEL_BROWSER, C.PAGE_OOD_SURFACES,
            C.PAGE_FORWARD_PREDICTIONS, C.PAGE_FORWARD_VALIDATION, C.PAGE_EXPORT,
        ]
        # Vacant 7 → sequence is 0..6, 8..11 (skip 7).
        assert ordered == [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11]

    def test_no_duplicate_page_ids(self):
        ids = [
            C.PAGE_DQV_SETUP, C.PAGE_DATASET_EXPLORATION, C.PAGE_TRAINING_CONFIG,
            C.PAGE_EVALUATION, C.PAGE_MODEL_ASSESSOR, C.PAGE_RESIDUAL_OVERLAY,
            C.PAGE_MODEL_BROWSER, C.PAGE_OOD_SURFACES,
            C.PAGE_FORWARD_PREDICTIONS, C.PAGE_FORWARD_VALIDATION, C.PAGE_EXPORT,
        ]
        assert len(ids) == len(set(ids))

    def test_page_surfaces_constant_removed(self):
        # SurfacesPage consolidated into ResidualOverlay; constant gone
        # to surface any external consumer still importing it.
        assert not hasattr(C, "PAGE_SURFACES")
