"""Integration test: calibration wizard page-by-page initialization.

Mirror of :file:`test_shpb_wizard_pages_initialize.py` for the
calibration side.  Constructs the real :class:`CalibrationWizard`
with the real ontology + QUDT managers, then advances through each
of the 11 pages exercising every page's ``_setup_ui`` against the
production code paths (not stubs).

This test catches regressions that the per-page unit tests miss by
design — those tests stubbed widget attributes onto bare page
instances to isolate per-method contracts; here we wire the real
wizard composer with real pages against the real ontology.

Workflow steps:
  1. Construct the wizard with real ontology + QUDT — pulls in all
     11 page classes (each ``__init__`` runs, no UI build yet).
  2. PAGE_DQV_SETUP ``initializePage`` — Page 1.  Builds material
     combo + manufacturing-method list + DQV metric / assessment
     gate widgets + JC bounds preview table + CalibrationConfig
     form (auto-built from ``dyn:CalibrationConfig`` via
     ``CustomizableFormBuilder``).
  3. PAGE_DATASET_EXPLORATION ``initializePage`` — Page 2.  Builds
     gate-summary header + Load Data button + manifest table + 3
     preview tabs (stress-strain by rate, adiabatic heating
     coverage, loading windows) each with a ColormapLegend.
  4. PAGE_TRAINING_CONFIG ``initializePage`` — Page 3.  Method
     selector + ensemble toggle + seed spinner + dual hyper-
     parameter forms in a QStackedWidget (PINN +
     SimplifiedFit, both auto-built from ontology) + training
     buttons + epoch-log display.
  5. PAGE_EVALUATION ``initializePage`` — Page 4.  Parameter card
     table + Assessment Summary grid + 7 visualization tabs.
  6. PAGE_MODEL_ASSESSOR ``initializePage`` — Page 5.  Per-test
     metrics table + 3 fit-quality plots (RMSE / CCC / adequacy).
  7. PAGE_RESIDUAL_OVERLAY ``initializePage`` — Page 6.  Per-test
     metrics table + single overlay plot.
  8. PAGE_MODEL_BROWSER ``initializePage`` — Page 7.  Per-model
     summary table + 4 checkpoint-progression plots.
  9. PAGE_OOD_SURFACES ``initializePage`` — Page 9 (ID 8).  Info
     strip + 4 OOD surface tabs (σ-ε, σ-ε̇, residual heatmap,
     strain hardening).
  10. PAGE_FORWARD_PREDICTIONS ``initializePage`` — Page 10
     (ID 9).  Solver-parameter form + Compute button + 3 rate-
     coded plot tabs with colormap legends.
  11. PAGE_FORWARD_VALIDATION ``initializePage`` — Page 11
     (ID 10).  Per-test metrics table + Compute button + 2 plot
     tabs (σ-ε, T*-ε).
  12. PAGE_EXPORT ``initializePage`` — Page 12 (ID 11).  Read-only
     summary card + planned artefact tree + SHACL validation pane.
  13. State propagation: setting ``state.material_uri`` on one
     page survives navigation across pages; identity of
     ``state.page_graphs`` accumulator preserved.

Fixtures used:
  - ``ontology_manager`` (session) — pages query class metadata for
    auto-built forms.
  - ``qudt_manager`` (session) — QUDT unit symbols + quantity-kind
    lookups feed the unit combos.

Validates that:
- Every page's ``_setup_ui`` executes without raising against the
  production ontology + form_builder + plot widget chain.
- ``page._initialized`` flips to ``True`` after the first
  ``initializePage`` invocation (gates `_setup_ui` from running
  twice).
- ``state.page_graphs`` dict identity is preserved across page
  initializations — the cumulative SHACL validation contract
  depends on the same accumulator dict surviving page changes.
- Setting ``state.material_uri`` on one page survives navigation
  to another — the calibration state is the wizard-shared singleton.

What this test proves end-to-end:
The calibration wizard's 11 pages each build their full widget
tree against the production ontology + auto-built forms +
plot widget chain.  A regression in any auto-built form (DQV gates,
CalibrationConfig, two hyperparameter configs), the plot widget
factory, the colormap legend, or the ontology's
class-metadata schema surfaces here — failure localized to the
specific page that broke.

Notes
-----
Unlike the SHPB equivalent, the calibration wizard's later pages
(Model Assessor onwards) need a populated ``state.training_result``
to render their data — but ``_setup_ui`` runs unconditionally as
the widget tree must exist before data can populate it.  The
``_on_page_ready`` calls that data-driven build then short-circuit
on missing training results (one of the documented contracts pinned
by the per-page focused tests).  This smoke-level test exercises the
``_setup_ui`` path only; full data-driven flow is a separate scope.
"""

from __future__ import annotations

import pytest

from dynamat.gui.widgets.analysis.strength_model_calibration.calibration_wizard import (
    CalibrationWizard,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (
    PAGE_BRANCH_DECOMPOSITION,
    PAGE_DATASET_EXPLORATION,
    PAGE_DQV_SETUP,
    PAGE_EVALUATION,
    PAGE_EXPORT,
    PAGE_FIT_ASSESSMENT,
    PAGE_FIT_SUMMARY,
    PAGE_FORWARD_PREDICTIONS,
    PAGE_FORWARD_VALIDATION,
    PAGE_LAUNCHER,
    PAGE_MANIFOLD_PROBES,
    PAGE_MODEL_ASSESSOR,
    PAGE_MODEL_BROWSER,
    PAGE_OOD_SURFACES,
    PAGE_RESIDUAL_OVERLAY,
    PAGE_TRAINING_CONFIG,
)


# Documented set of 16 page IDs, contiguous 0-15.  Slot 8 — vacant since
# the 2026-05-22 launcher insertion shifted the retired PAGE_SURFACES off
# it — is now PAGE_BRANCH_DECOMPOSITION; PAGE_MANIFOLD_PROBES took 15
# after the two SimplifiedFit pages at the tail.
EXPECTED_PAGE_IDS = sorted([
    PAGE_LAUNCHER,
    PAGE_DQV_SETUP, PAGE_DATASET_EXPLORATION, PAGE_TRAINING_CONFIG,
    PAGE_EVALUATION, PAGE_MODEL_ASSESSOR, PAGE_RESIDUAL_OVERLAY,
    PAGE_MODEL_BROWSER, PAGE_BRANCH_DECOMPOSITION, PAGE_MANIFOLD_PROBES,
    PAGE_OOD_SURFACES,
    PAGE_FORWARD_PREDICTIONS, PAGE_FORWARD_VALIDATION, PAGE_EXPORT,
    PAGE_FIT_SUMMARY, PAGE_FIT_ASSESSMENT,
])


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def wizard(qtbot, ontology_manager, qudt_manager):
    """Real calibration wizard with all 14 pages instantiated."""
    w = CalibrationWizard(
        ontology_manager=ontology_manager,
        qudt_manager=qudt_manager,
    )
    qtbot.addWidget(w)
    return w


# ============================================================================
# Step 1: Wizard construction
# ============================================================================

def test_step_1_wizard_constructs_with_real_pages(wizard):
    """Wizard composes the 16 page IDs (contiguous 0-15) and exposes the
    documented named-attribute alias for each page.  If a page
    class's import chain or constructor signature broke, this test
    fails at fixture time."""
    assert sorted(wizard.pageIds()) == EXPECTED_PAGE_IDS
    for name in (
        "dqv_page",
        "exploration_page",
        "training_page",
        "evaluation_page",
        "model_assessor_page",
        "residual_overlay_page",
        "model_browser_page",
        "branch_decomposition_page",
        "manifold_probes_page",
        "ood_surfaces_page",
        "forward_predictions_page",
        "forward_validation_page",
        "export_page",
        "fit_summary_page",
        "fit_assessment_page",
    ):
        assert hasattr(wizard, name), f"Wizard missing attribute {name}"


# ============================================================================
# Steps 2-12: Each page's _setup_ui executes
# ============================================================================
# Individual test functions so failures localize to the specific page
# whose UI broke.

def test_step_2_dqv_setup_page_initializes(wizard):
    """Page 1 — material combo + manufacturing-method list + DQV gate
    widgets + JC bounds table + auto-built CalibrationConfig form."""
    page = wizard.page(PAGE_DQV_SETUP)
    page.initializePage()
    assert page._initialized is True


def test_step_3_dataset_exploration_page_initializes(wizard):
    """Page 2 — gate-summary header + Load Data button + manifest
    table + 3 preview tabs with ColormapLegend strips."""
    page = wizard.page(PAGE_DATASET_EXPLORATION)
    page.initializePage()
    assert page._initialized is True


def test_step_4_training_config_page_initializes(wizard):
    """Page 3 — method selector + ensemble toggle + dual auto-built
    hyperparameter forms in QStackedWidget + training control buttons +
    epoch-log display."""
    page = wizard.page(PAGE_TRAINING_CONFIG)
    page.initializePage()
    assert page._initialized is True


def test_step_5_evaluation_page_initializes(wizard):
    """Page 4 — parameter card table + Assessment Summary grid + the
    7-tab visualization stack (loss curves, JC trajectories, RMSE
    tracking, parameter position, aggregate stress-strain, parameter
    uncertainty, parameter correlation)."""
    page = wizard.page(PAGE_EVALUATION)
    page.initializePage()
    assert page._initialized is True


def test_step_6_model_assessor_page_initializes(wizard):
    """Page 5 — assessment summary header + per-test metrics table +
    3 fit-quality tabs (RMSE vs rate, CCC vs rate, adequacy
    distribution)."""
    page = wizard.page(PAGE_MODEL_ASSESSOR)
    page.initializePage()
    assert page._initialized is True


def test_step_7_residual_overlay_page_initializes(wizard):
    """Page 6 — per-test metrics table + selection-info strip +
    single overlay plot."""
    page = wizard.page(PAGE_RESIDUAL_OVERLAY)
    page.initializePage()
    assert page._initialized is True


def test_step_8_model_browser_page_initializes(wizard):
    """Page 7 — model table + test selector + Compute button + JC
    parameters strip + 4-tab checkpoint progression."""
    page = wizard.page(PAGE_MODEL_BROWSER)
    page.initializePage()
    assert page._initialized is True


def test_step_9_ood_surfaces_page_initializes(wizard):
    """Page 9 (ID 8) — info strip + 4 OOD surface tabs."""
    page = wizard.page(PAGE_OOD_SURFACES)
    page.initializePage()
    assert page._initialized is True


def test_step_10_forward_predictions_page_initializes(wizard):
    """Page 10 (ID 9) — solver-parameter form + detected-rates
    echo + Compute button + 3 rate-coded plot tabs with
    colormap legends."""
    page = wizard.page(PAGE_FORWARD_PREDICTIONS)
    page.initializePage()
    assert page._initialized is True


def test_step_11_forward_validation_page_initializes(wizard):
    """Page 11 (ID 10) — per-test metrics table + selection strip +
    Compute button + 2 plot tabs (σ-ε, T*-ε)."""
    page = wizard.page(PAGE_FORWARD_VALIDATION)
    page.initializePage()
    assert page._initialized is True


def test_step_12_export_page_initializes(wizard):
    """Page 12 (ID 11) — run-info block + parameter card + assessment
    summary + applicability grid + planned artefact tree + SHACL
    validation pane.  Heaviest page in the calibration wizard."""
    page = wizard.page(PAGE_EXPORT)
    page.initializePage()
    assert page._initialized is True


# ============================================================================
# Step 13: State propagation across pages
# ============================================================================

class TestStateSharedAcrossPages:
    """The wizard's CalibrationState is a singleton — every page
    holds a reference to the SAME instance.  Tests in this class
    verify that contract by writing state on one page and reading
    on another."""

    def test_state_object_identity_across_pages(self, wizard):
        """Every registered page must see the same state instance —
        otherwise downstream pages cannot consume upstream writes."""
        state = wizard.state
        for page_id in wizard.pageIds():
            page = wizard.page(page_id)
            assert page.state is state, (
                f"page {page_id} ({type(page).__name__}) holds a "
                f"different state instance"
            )

    def test_state_material_uri_survives_navigation(self, wizard):
        """A change to state on one page is visible on another.  The
        wizard's state is the shared in-memory store; this is the
        sole mechanism by which calibration pages communicate."""
        wizard.state.material_uri = "https://dynamat.utep.edu/ontology#SS316"
        # The training page reads the same instance
        assert wizard.training_page.state.material_uri == (
            "https://dynamat.utep.edu/ontology#SS316"
        )

    def test_page_graphs_dict_identity_preserved(self, wizard):
        """The page_graphs accumulator is the wizard's SHACL
        rendezvous point.  Pages write partial graphs under page-
        specific keys; the export page merges them at write time.
        Any page that rebuilds the dict breaks the cumulative
        validation contract."""
        original_dict = wizard.state.page_graphs
        # Initialize a couple of pages directly
        wizard.dqv_page.initializePage()
        wizard.training_page.initializePage()
        # Dict identity preserved
        assert wizard.state.page_graphs is original_dict
        assert wizard.dqv_page.state.page_graphs is original_dict


# ============================================================================
# Step 14: Restart preserves wizard composition
# ============================================================================

class TestRestartPreservesComposition:
    """After ``_restart_for_new_calibration`` the wizard must still
    expose all 16 pages, each pointing at the FRESH state instance."""

    def test_restart_replaces_state_but_keeps_page_count(self, wizard):
        wizard._restart_for_new_calibration()
        assert sorted(wizard.pageIds()) == EXPECTED_PAGE_IDS

    def test_restart_propagates_new_state_to_every_page(self, wizard):
        old_state = wizard.state
        wizard._restart_for_new_calibration()
        new_state = wizard.state
        assert new_state is not old_state
        # Every page now holds the new state
        for page_id in wizard.pageIds():
            page = wizard.page(page_id)
            assert page.state is new_state
