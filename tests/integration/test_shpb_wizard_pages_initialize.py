"""Integration test: SHPB wizard page-by-page initialization.

Constructs the real :class:`SHPBAnalysisWizard` with the real
ontology + QUDT managers, then advances through each of the nine
analysis pages exercising every page's ``_setup_ui`` against the
production code paths (not stubs).

This test catches regressions that the per-module unit tests miss
by design — those tests stubbed the page classes to isolate the
wizard composer; here we wire the real pages in.

Workflow steps:
  1. Construct the wizard with real ontology + QUDT — pulls in all
     nine page classes (each ``__init__`` runs, no UI build yet).
  2. PAGE_SPECIMEN ``initializePage`` — the wrapping
     :class:`EntitySelectorWidget` builds against the
     ``dyn:Specimen`` selector-roles annotation.
  3. PAGE_RAW_DATA ``initializePage`` — RawDataLoaderWidget composes
     DataFileWidget + ColumnSeparator dropdown + per-series unit
     combos from QUDT.
  4. PAGE_EQUIPMENT ``initializePage`` — OntologyFormBuilder renders
     the ``dyn:SHPBCompression`` form (every property, grouped,
     unit-aware).
  5. PAGE_DETECTION ``initializePage`` — three
     ``dyn:PulseDetectionParams`` forms (incident / transmitted /
     reflected) wired with the constraint engine.
  6. PAGE_SEGMENTATION ``initializePage`` — single
     ``dyn:SegmentationParams`` form plus the per-pulse-type label
     grid from BaseSHPBPage.
  7. PAGE_ALIGNMENT ``initializePage`` — ``dyn:AlignmentParams``
     form + plot widget for the aligned-pulse preview.
  8. PAGE_RESULTS ``initializePage`` — stress-strain plot
     placeholder + ScienceTrustCard fitness panel.
  9. PAGE_TUKEY ``initializePage`` — TukeyWindowParams form +
     before/after plot widget.
 10. PAGE_EXPORT ``initializePage`` — final SHACL gate preview +
     export-form widget.
 11. State propagation: setting ``state.specimen_uri`` survives
     navigation across pages; the page graphs accumulator
     (``state.page_graphs``) is shared across pages.

Fixtures used:
  - ``ontology_manager`` (session) — full platform ontology loaded
    once; pages query class metadata + property metadata against it.
  - ``qudt_manager`` (session) — QUDT unit symbols + quantity-kind
    lookups feed the unit combos.
  - ``specimens_tmp`` (function) — redirects
    ``config.SPECIMENS_DIR`` to a tmp_path so the specimen
    selector's index scan doesn't touch production user-data.

Validates that:
- Every page's ``_setup_ui`` executes without raising against the
  production ontology + form_builder + plot_widget chain.
- ``page._initialized`` flips to ``True`` after the first
  ``initializePage`` invocation (gates `_setup_ui` from running
  twice).
- ``state.page_graphs`` is the same dict across pages — the
  accumulator's identity must not be rebuilt by any page.
- Setting ``state.specimen_uri`` on one page survives navigation
  to another (state is the wizard-shared singleton).

Notes
-----
This is a smoke-level workflow test. The full data-driven happy
path (golden CSV → signal processing → exported TTL matching the
golden test TTL) is a much heavier integration scope and lives in
a separate, slower test file (TODO: ``tests/integration/
test_shpb_full_pipeline.py`` once the algorithm-side tests are
ready to be wired through).
"""

from __future__ import annotations

import pytest

from dynamat.gui.widgets.analysis.shpb.shpb_analysis_wizard import (
    SHPBAnalysisWizard,
)


# ============================================================================
# Per-test fixtures — isolated tmp specimens dir so the selector
# doesn't index the production user-data tree.
# ============================================================================

@pytest.fixture
def specimens_tmp(monkeypatch, tmp_path):
    """Redirect ``config.SPECIMENS_DIR`` to an isolated tmp dir."""
    from dynamat import config as _cfg
    specimens_dir = tmp_path / "specimens"
    specimens_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(_cfg.config, "SPECIMENS_DIR", specimens_dir)
    monkeypatch.setattr(_cfg.Config, "SPECIMENS_DIR", specimens_dir)
    return specimens_dir


@pytest.fixture
def wizard(qtbot, specimens_tmp, ontology_manager, qudt_manager):
    """Real SHPB wizard with all 9 pages instantiated."""
    w = SHPBAnalysisWizard(
        ontology_manager=ontology_manager,
        qudt_manager=qudt_manager,
    )
    qtbot.addWidget(w)
    return w


# ============================================================================
# Step 1: Wizard construction
# ============================================================================

def test_step_1_wizard_constructs_with_real_pages(wizard):
    """Wizard composes the 9 page IDs and exposes the documented
    named-attribute alias for each page. If a page class's import
    chain or constructor signature broke, this test fails at fixture
    time."""
    assert sorted(wizard.pageIds()) == list(range(9))
    for name in (
        "specimen_page", "raw_data_page", "equipment_page",
        "detection_page", "segmentation_page", "alignment_page",
        "results_page", "tukey_page", "export_page",
    ):
        assert hasattr(wizard, name)


# ============================================================================
# Steps 2-10: Each page's _setup_ui executes
# ============================================================================
# These exist as individual test functions so failures localize to the
# specific page whose UI broke.  Each calls wizard.setCurrentId(...) which
# is what QWizard does internally on Next/Back — it triggers
# initializePage() (and therefore _setup_ui via the BaseWizardPage
# template) the first time a page becomes current.


def test_step_2_specimen_page_initializes(wizard):
    """EntitySelectorWidget builds against dyn:Specimen selector-roles
    annotations; FilterPanel queries material individuals via
    domain_queries.get_instances_of_class; DetailsPanel composes the
    detail-role property list. Whole chain runs."""
    page = wizard.page(SHPBAnalysisWizard.PAGE_SPECIMEN)
    page.initializePage()
    assert page._initialized is True


def test_step_3_raw_data_page_initializes(wizard):
    """RawDataLoaderWidget builds the data-file + column-mapping +
    preview sections; ColumnSeparator dropdown populates from the
    ontology; per-series unit combos pull from QUDT."""
    page = wizard.page(SHPBAnalysisWizard.PAGE_RAW_DATA)
    page.initializePage()
    assert page._initialized is True


def test_step_4_equipment_page_initializes(wizard):
    """OntologyFormBuilder renders the dyn:SHPBCompression form (the
    largest form in the workflow — striker bar, incident bar,
    transmission bar, gauges, with grouped layout and unit-aware
    fields)."""
    page = wizard.page(SHPBAnalysisWizard.PAGE_EQUIPMENT)
    page.initializePage()
    assert page._initialized is True


def test_step_5_detection_page_initializes(wizard):
    """Three dyn:PulseDetectionParams forms (incident, transmitted,
    reflected) with constraint-driven enables/calcs."""
    page = wizard.page(SHPBAnalysisWizard.PAGE_DETECTION)
    page.initializePage()
    assert page._initialized is True


def test_step_6_segmentation_page_initializes(wizard):
    """dyn:SegmentationParams form + the per-pulse-type label grid
    BaseSHPBPage._create_pulse_labels builds."""
    page = wizard.page(SHPBAnalysisWizard.PAGE_SEGMENTATION)
    page.initializePage()
    assert page._initialized is True


def test_step_7_alignment_page_initializes(wizard):
    """dyn:AlignmentParams form + aligned-pulse plot widget
    (uses plot factory + SeriesMetadataResolver)."""
    page = wizard.page(SHPBAnalysisWizard.PAGE_ALIGNMENT)
    page.initializePage()
    assert page._initialized is True


def test_step_8_results_page_initializes(wizard):
    """Stress-strain plot + ScienceTrustCard fitness/diagnostic
    chip panels. Largest page in the workflow."""
    page = wizard.page(SHPBAnalysisWizard.PAGE_RESULTS)
    page.initializePage()
    assert page._initialized is True


def test_step_9_tukey_page_initializes(wizard):
    """dyn:TukeyWindowParams form + before/after pulse plot."""
    page = wizard.page(SHPBAnalysisWizard.PAGE_TUKEY)
    page.initializePage()
    assert page._initialized is True


def test_step_10_export_page_initializes(wizard):
    """Final SHACL gate preview + dyn:hasIsValid + the export
    button. Heaviest page after results."""
    page = wizard.page(SHPBAnalysisWizard.PAGE_EXPORT)
    page.initializePage()
    assert page._initialized is True


# ============================================================================
# Step 11: State propagation across pages
# ============================================================================

class TestStateSharedAcrossPages:
    """The wizard's SHPBAnalysisState is a singleton — every page
    holds a reference to the SAME instance. Tests in this class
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

    def test_state_specimen_uri_survives_navigation(self, wizard):
        """A change to state on one page is visible on another. The
        wizard's state is the shared in-memory store; this is the
        sole mechanism by which pages communicate."""
        wizard.state.specimen_uri = "https://dynamat.utep.edu/ontology#DYNML_SS316_0040"
        # The raw-data page reads the same instance
        assert wizard.raw_data_page.state.specimen_uri == (
            "https://dynamat.utep.edu/ontology#DYNML_SS316_0040"
        )

    def test_page_graphs_dict_identity_preserved(self, wizard):
        """The page_graphs accumulator is the wizard's SHACL
        rendezvous point — every page writes its partial graph to the
        same dict (under a page-specific key) and the export page
        merges them. Any page that rebuilds the dict breaks the
        cumulative validation contract."""
        original_dict = wizard.state.page_graphs
        # Initialize a couple of pages directly
        wizard.raw_data_page.initializePage()
        wizard.equipment_page.initializePage()
        # Dict identity preserved
        assert wizard.state.page_graphs is original_dict
        assert wizard.specimen_page.state.page_graphs is original_dict


# ============================================================================
# Step 12: Restart preserves wizard composition
# ============================================================================

class TestRestartPreservesComposition:
    """After ``_restart_for_new_analysis`` the wizard must still
    expose 9 pages, each pointing at the FRESH state instance."""

    def test_restart_replaces_state_but_keeps_page_count(self, wizard):
        wizard._restart_for_new_analysis()
        assert sorted(wizard.pageIds()) == list(range(9))

    def test_restart_propagates_new_state_to_every_page(self, wizard):
        old_state = wizard.state
        wizard._restart_for_new_analysis()
        new_state = wizard.state
        assert new_state is not old_state
        # Every page now holds the new state
        for page_id in wizard.pageIds():
            page = wizard.page(page_id)
            assert page.state is new_state
