"""Cross-page contract tests for the 11 Strength-Model calibration wizard pages.

Each page in ``dynamat.gui.widgets.analysis.strength_model_calibration.pages``
is a heavy orchestrator (form builder + plot widgets + signal wiring +
domain-specific lifecycle hooks, ~18 KB to ~53 KB per page).  Per-page
UI tests are slow to author and brittle; this file instead pins the
**uniform contracts** every calibration page shares so a regression in
any single page is caught here.

Calibration pages do NOT use the SHPB ``REQUIRES`` / ``PROVIDES`` tuple
contract.  Page-to-page dataflow flows through the shared
:class:`CalibrationState` dataclass instead (every page reads + writes
named attributes on the same state instance).  The contract surface
that IS uniform:

- Subclass relationship: every page extends
  :class:`~dynamat.gui.widgets.base.base_wizard_page.BaseWizardPage`
  directly (no calibration-specific intermediary like SHPB's
  ``BaseSHPBPage``).
- Constructor signature: ``(state, ontology_manager,
  qudt_manager=None, parent=None)`` — verified by direct construction
  with a stub state + the session ``ontology_manager``.
- ``_setup_ui`` deferred to ``initializePage`` per
  :class:`BaseWizardPage`'s template (``_initialized`` flag stays
  ``False`` after direct construction).
- Each page overrides ``validatePage`` (every page has navigation
  preconditions; the default-True from ``BaseWizardPage`` would let
  users advance with no state populated).
- Each page module exposes a non-empty docstring.

The 11-page registration + ID-7-vacancy contract is pinned by
``test_calibration_wizard.test_eleven_pages_registered_with_id_7_vacant``;
this file pins the per-page surface that QWizard never touches.

Validates that:
- 11 calibration pages are exposed by the package ``__init__`` and
  each subclasses ``BaseWizardPage`` directly.
- Every page accepts the documented constructor signature with a
  stub state + real ``ontology_manager``.
- Every page leaves ``_initialized`` False at direct construction
  (``_setup_ui`` is not called by ``__init__``).
- Every page overrides ``validatePage`` (uses a page-specific
  precondition, never falls through to the BaseWizardPage default).
- Every page module carries a non-empty module docstring (regression
  guard on the platform's documentation schema for these surfaces).
- Each page is mapped to one of the integer constants in
  ``constants.py`` exactly once (no two pages share an ID; the
  vacated ID 7 is not used by any page).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from dynamat.gui.widgets.analysis.strength_model_calibration.pages import (
    DQVSetupPage,
    DatasetExplorationPage,
    TrainingConfigPage,
    EvaluationPage,
    ModelAssessorPage,
    ResidualOverlayPage,
    ModelBrowserPage,
    BranchDecompositionPage,
    ManifoldProbesPage,
    OODSurfacesPage,
    ForwardPredictionsPage,
    ForwardValidationPage,
    ExportPage,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (
    PAGE_DQV_SETUP,
    PAGE_DATASET_EXPLORATION,
    PAGE_TRAINING_CONFIG,
    PAGE_EVALUATION,
    PAGE_MODEL_ASSESSOR,
    PAGE_RESIDUAL_OVERLAY,
    PAGE_MODEL_BROWSER,
    PAGE_BRANCH_DECOMPOSITION,
    PAGE_MANIFOLD_PROBES,
    PAGE_OOD_SURFACES,
    PAGE_FORWARD_PREDICTIONS,
    PAGE_FORWARD_VALIDATION,
    PAGE_EXPORT,
)
from dynamat.gui.widgets.base.base_wizard_page import BaseWizardPage


# ----------------------------------------------------------------------
# All 13 calibration pages (the launcher and the two SimplifiedFit
# pages are covered by their own modules).  ID strings used in
# parametrize so failing rows name the page directly.
# ----------------------------------------------------------------------

_ALL_PAGES = [
    pytest.param(DQVSetupPage, id="DQVSetupPage"),
    pytest.param(DatasetExplorationPage, id="DatasetExplorationPage"),
    pytest.param(TrainingConfigPage, id="TrainingConfigPage"),
    pytest.param(EvaluationPage, id="EvaluationPage"),
    pytest.param(ModelAssessorPage, id="ModelAssessorPage"),
    pytest.param(ResidualOverlayPage, id="ResidualOverlayPage"),
    pytest.param(ModelBrowserPage, id="ModelBrowserPage"),
    pytest.param(BranchDecompositionPage, id="BranchDecompositionPage"),
    pytest.param(ManifoldProbesPage, id="ManifoldProbesPage"),
    pytest.param(OODSurfacesPage, id="OODSurfacesPage"),
    pytest.param(ForwardPredictionsPage, id="ForwardPredictionsPage"),
    pytest.param(ForwardValidationPage, id="ForwardValidationPage"),
    pytest.param(ExportPage, id="ExportPage"),
]


# ============================================================================
# Subclass relationship
# ============================================================================

class TestSubclassRelationship:

    @pytest.mark.parametrize("page_cls", _ALL_PAGES)
    def test_subclasses_base_wizard_page(self, page_cls):
        # Calibration pages extend BaseWizardPage directly — no
        # calibration-specific intermediate base (unlike SHPB's
        # BaseSHPBPage).  The shared scaffolding the wizard relies on
        # (state attr, ontology_manager attr, _initialized gate,
        # SHACL helpers) all live in BaseWizardPage.
        assert issubclass(page_cls, BaseWizardPage)


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    @pytest.mark.parametrize("page_cls", _ALL_PAGES)
    def test_constructs_with_stub_state(self, page_cls, qtbot, ontology_manager):
        # Constructor signature is uniform across all 11 pages:
        # (state, ontology_manager, qudt_manager=None, parent=None).
        # qudt_manager defaults to None so the heaviest fixture isn't
        # required for direct construction.
        state = SimpleNamespace()
        page = page_cls(state, ontology_manager)
        qtbot.addWidget(page)
        assert page.state is state
        assert page.ontology_manager is ontology_manager

    @pytest.mark.parametrize("page_cls", _ALL_PAGES)
    def test_qudt_manager_optional(self, page_cls, qtbot, ontology_manager):
        # qudt_manager keyword is optional and defaults to None.
        state = SimpleNamespace()
        page = page_cls(state, ontology_manager, qudt_manager=None)
        qtbot.addWidget(page)
        assert page.qudt_manager is None

    @pytest.mark.parametrize("page_cls", _ALL_PAGES)
    def test_setup_ui_deferred_to_initialize(
        self, page_cls, qtbot, ontology_manager,
    ):
        # Direct construction must NOT call _setup_ui — the
        # BaseWizardPage template defers it to initializePage().
        # This is what lets the wizard composer build all 11 page
        # instances upfront without paying the form-builder cost
        # until the user navigates to each one.
        state = SimpleNamespace()
        page = page_cls(state, ontology_manager)
        qtbot.addWidget(page)
        assert page._initialized is False


# ============================================================================
# validatePage override
# ============================================================================

class TestValidatePageOverride:

    @pytest.mark.parametrize("page_cls", _ALL_PAGES)
    def test_overrides_validate_page(self, page_cls):
        # Every calibration page carries navigation preconditions
        # (material selected, dataset loaded, training complete, ...);
        # none can fall through to the BaseWizardPage default-True.
        # Pinning the override identity catches accidental deletion
        # of the method on any page.
        assert page_cls.validatePage is not BaseWizardPage.validatePage


# ============================================================================
# Documentation surface
# ============================================================================

class TestDocstrings:

    @pytest.mark.parametrize("page_cls", _ALL_PAGES)
    def test_module_has_docstring(self, page_cls):
        # Each page module hosts a docstring with the page's role,
        # state inputs / outputs, and (where applicable) the notebook
        # cell mapping.  Module-level docstring is the consistent
        # documentation surface — class docstrings are present on
        # calibration pages too, but the module docstring is the
        # canonical entry point per the package __init__'s page-by-
        # page reference list.
        import sys
        mod = sys.modules[page_cls.__module__]
        assert mod.__doc__ is not None
        assert mod.__doc__.strip() != ""


# ============================================================================
# Page ID coverage (per constants.py)
# ============================================================================

class TestPageIdConstants:
    """The page-id integers in constants.py form a stable contract with
    external consumers that hardcode them.  This block pins the set for
    the 13 pages covered by this module: 1..12 contiguous (ID 8 was
    vacated by the 0fb43e5 SurfacesPage consolidation and reclaimed in
    2026-08 by PAGE_BRANCH_DECOMPOSITION), plus PAGE_MANIFOLD_PROBES
    appended at 15.
    """

    def _ids(self):
        return {
            PAGE_DQV_SETUP, PAGE_DATASET_EXPLORATION, PAGE_TRAINING_CONFIG,
            PAGE_EVALUATION, PAGE_MODEL_ASSESSOR, PAGE_RESIDUAL_OVERLAY,
            PAGE_MODEL_BROWSER, PAGE_BRANCH_DECOMPOSITION,
            PAGE_MANIFOLD_PROBES, PAGE_OOD_SURFACES,
            PAGE_FORWARD_PREDICTIONS, PAGE_FORWARD_VALIDATION, PAGE_EXPORT,
        }

    def test_thirteen_distinct_ids(self):
        assert len(self._ids()) == 13

    def test_id_8_carries_branch_decomposition(self):
        # 8 was PAGE_SURFACES before the launcher insertion shifted
        # every ID by +1; that page was consolidated into
        # PAGE_RESIDUAL_OVERLAY and the slot stayed vacant until the
        # per-run diagnostic battery took it — deliberately adjacent to
        # PAGE_OOD_SURFACES, since both are model-global views of the
        # same network.
        assert PAGE_BRANCH_DECOMPOSITION == 8
        assert 8 in self._ids()

    def test_workflow_ids_are_contiguous_one_through_twelve(self):
        # PAGE_LAUNCHER sits at 0 (tested in test_constants.py); the
        # SimplifiedFit pair (13 / 14) and PAGE_MANIFOLD_PROBES (15)
        # are appended out of workflow order and excluded here.
        ids = sorted(self._ids() - {PAGE_MANIFOLD_PROBES})
        assert ids == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]

    def test_manifold_probes_is_appended_not_inserted(self):
        # Reached by an explicit nextId from PAGE_BRANCH_DECOMPOSITION,
        # so its integer only has to be unique — appending preserves
        # every downstream consumer's hardcoded id.
        assert PAGE_MANIFOLD_PROBES == 15
