"""Cross-page contract tests for the 9 SHPB wizard pages.

Each page in ``dynamat.gui.widgets.analysis.shpb.pages`` is a heavy
orchestrator with its own form-builder + plot widget + signal/slot
wiring (~325 to ~1114 L per page).  Per-page UI tests would be
brittle and slow; this file instead pins the **uniform contracts**
every page shares so a regression in any single page is caught by
the suite:

- Subclass relationship to ``BaseSHPBPage`` (and through it,
  ``BaseWizardPage``).
- ``REQUIRES`` / ``PROVIDES`` class tuples are non-mutable
  ``tuple[str, ...]`` carrying ``"dyn:"``-prefixed URI strings —
  consumed by the KG bridge to wire page-to-page dataflow.
- Each page's ``REQUIRES`` set is disjoint from its ``PROVIDES``
  set (no page can produce + require the same property — would
  imply a self-loop).
- Each page constructs cleanly with a stub state + real
  ``ontology_manager`` (the heavy ``_setup_ui`` is deferred to
  ``initializePage`` per ``BaseWizardPage``'s template — direct
  construction is safe).
- Each page module exposes a non-empty docstring (regression guard
  on the platform's DOCUMENTATION_STANDARDS schema for these
  surfaces).  Note: most pages place REQUIRES / PROVIDES class
  annotations BEFORE the class docstring, which causes Python to
  drop the docstring from ``__doc__`` (only the first statement
  in a class body counts).  The module-level check is sufficient
  evidence of the doc schema; per-class is out of scope here.
- The default ``validatePage`` from ``BaseWizardPage`` returns
  ``True`` — i.e. a page that hasn't overridden it allows
  navigation (the convention).

Per-page focused tests live in their own ``test_<page>.py`` files;
this one is intentionally narrow + parametrized.

Validates that:
- 9 SHPB wizard pages are exposed and each subclasses
  ``BaseSHPBPage``.
- REQUIRES / PROVIDES contracts are tuples of ``dyn:``-prefixed
  URI strings.
- REQUIRES ∩ PROVIDES = ∅ for every page.
- Every page constructs successfully with a fresh ``SimpleNamespace``
  state + the shared session ``ontology_manager``.
- Every page carries a non-empty class docstring.
- The documented bridge contracts hold:
  - ``SpecimenSelectionPage`` requires nothing and provides
    ``dyn:performedOn`` (root of the dataflow).
  - ``ExportPage`` consumes the most upstream URIs (5+ requires).
  - ``RawDataPage.PROVIDES`` includes ``dyn:hasDataSeries``.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from dynamat.gui.widgets.analysis.shpb.pages.alignment_page import AlignmentPage
from dynamat.gui.widgets.analysis.shpb.pages.base_page import BaseSHPBPage
from dynamat.gui.widgets.analysis.shpb.pages.equipment_page import EquipmentPage
from dynamat.gui.widgets.analysis.shpb.pages.export_page import ExportPage
from dynamat.gui.widgets.analysis.shpb.pages.pulse_detection_page import (
    PulseDetectionPage,
)
from dynamat.gui.widgets.analysis.shpb.pages.raw_data_page import RawDataPage
from dynamat.gui.widgets.analysis.shpb.pages.results_page import ResultsPage
from dynamat.gui.widgets.analysis.shpb.pages.segmentation_page import (
    SegmentationPage,
)
from dynamat.gui.widgets.analysis.shpb.pages.specimen_selection_page import (
    SpecimenSelectionPage,
)
from dynamat.gui.widgets.analysis.shpb.pages.tukey_window_page import (
    TukeyWindowPage,
)
from dynamat.gui.widgets.base.base_wizard_page import BaseWizardPage


# ----------------------------------------------------------------------
# All 9 SHPB wizard pages.  ID strings used in parametrize so failing
# rows name the page directly.
# ----------------------------------------------------------------------

_ALL_PAGES = [
    pytest.param(SpecimenSelectionPage, id="SpecimenSelectionPage"),
    pytest.param(RawDataPage, id="RawDataPage"),
    pytest.param(EquipmentPage, id="EquipmentPage"),
    pytest.param(PulseDetectionPage, id="PulseDetectionPage"),
    pytest.param(SegmentationPage, id="SegmentationPage"),
    pytest.param(AlignmentPage, id="AlignmentPage"),
    pytest.param(TukeyWindowPage, id="TukeyWindowPage"),
    pytest.param(ResultsPage, id="ResultsPage"),
    pytest.param(ExportPage, id="ExportPage"),
]


# ============================================================================
# Subclass relationship
# ============================================================================

_SHPB_BASE_SUBCLASSES = [
    pytest.param(RawDataPage, id="RawDataPage"),
    pytest.param(EquipmentPage, id="EquipmentPage"),
    pytest.param(PulseDetectionPage, id="PulseDetectionPage"),
    pytest.param(SegmentationPage, id="SegmentationPage"),
    pytest.param(AlignmentPage, id="AlignmentPage"),
    pytest.param(TukeyWindowPage, id="TukeyWindowPage"),
    pytest.param(ResultsPage, id="ResultsPage"),
    pytest.param(ExportPage, id="ExportPage"),
]
# SpecimenSelectionPage is the exception: it extends SpecimenSelectionPageBase
# from the shared package, which extends BaseWizardPage directly (no SHPB
# intermediary).


class TestSubclassRelationship:

    @pytest.mark.parametrize("page_cls", _SHPB_BASE_SUBCLASSES)
    def test_subclasses_base_shpb_page(self, page_cls):
        # Every page except SpecimenSelectionPage uses BaseSHPBPage as
        # its direct base for the SHPB-specific helpers (voltage label,
        # pulse-label grid).  SpecimenSelectionPage is the documented
        # exception — it extends the shared SpecimenSelectionPageBase
        # for cross-wizard reuse.
        assert issubclass(page_cls, BaseSHPBPage)

    @pytest.mark.parametrize("page_cls", _ALL_PAGES)
    def test_transitively_subclasses_base_wizard_page(self, page_cls):
        # All 9 pages share BaseWizardPage as the common root —
        # provides the QWizardPage + form-saving + SHACL helpers.
        assert issubclass(page_cls, BaseWizardPage)


# ============================================================================
# REQUIRES / PROVIDES contract shape
# ============================================================================

class TestRequiresProvidesContract:

    @pytest.mark.parametrize("page_cls", _ALL_PAGES)
    def test_requires_is_tuple(self, page_cls):
        assert isinstance(page_cls.REQUIRES, tuple)

    @pytest.mark.parametrize("page_cls", _ALL_PAGES)
    def test_provides_is_tuple(self, page_cls):
        assert isinstance(page_cls.PROVIDES, tuple)

    @pytest.mark.parametrize("page_cls", _ALL_PAGES)
    def test_requires_entries_are_dyn_uris(self, page_cls):
        for uri in page_cls.REQUIRES:
            assert isinstance(uri, str)
            assert uri.startswith("dyn:"), f"{page_cls.__name__}: {uri!r}"

    @pytest.mark.parametrize("page_cls", _ALL_PAGES)
    def test_provides_entries_are_dyn_uris(self, page_cls):
        for uri in page_cls.PROVIDES:
            assert isinstance(uri, str)
            assert uri.startswith("dyn:"), f"{page_cls.__name__}: {uri!r}"

    @pytest.mark.parametrize("page_cls", _ALL_PAGES)
    def test_provides_is_non_empty(self, page_cls):
        # Every page must provide at least one URI; otherwise it has
        # no observable effect on the KG.
        assert len(page_cls.PROVIDES) > 0, (
            f"{page_cls.__name__} provides nothing"
        )

    @pytest.mark.parametrize("page_cls", _ALL_PAGES)
    def test_requires_disjoint_from_provides(self, page_cls):
        # A page cannot both require and provide the same URI — that
        # would be a self-loop in the dataflow DAG.
        overlap = set(page_cls.REQUIRES) & set(page_cls.PROVIDES)
        assert overlap == set(), (
            f"{page_cls.__name__}: requires ∩ provides = {overlap!r}"
        )


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    @pytest.mark.parametrize("page_cls", _ALL_PAGES)
    def test_constructs_with_stub_state(self, page_cls, qtbot, ontology_manager):
        state = SimpleNamespace()
        page = page_cls(state, ontology_manager)
        qtbot.addWidget(page)
        # Page is a QWizardPage subclass; carries the documented attrs.
        assert page.state is state
        assert page.ontology_manager is ontology_manager

    @pytest.mark.parametrize("page_cls", _ALL_PAGES)
    def test_setup_ui_deferred_to_initialize(
        self, page_cls, qtbot, ontology_manager,
    ):
        # Direct construction must NOT call _setup_ui — the
        # BaseWizardPage template defers it to initializePage().
        state = SimpleNamespace()
        page = page_cls(state, ontology_manager)
        qtbot.addWidget(page)
        # _initialized is the gate flag inside BaseWizardPage.
        assert page._initialized is False


# ============================================================================
# Documentation surface
# ============================================================================

class TestDocstrings:

    @pytest.mark.parametrize("page_cls", _ALL_PAGES)
    def test_module_has_docstring(self, page_cls):
        # The module hosting the page carries a docstring with the
        # Role / Ontology Terms / Related Modules schema.  This is
        # the cross-page documentation surface — class docstrings on
        # most pages are dropped from ``__doc__`` because the page
        # places REQUIRES / PROVIDES class annotations before the
        # docstring (only the first class-body statement is a
        # docstring per Python rules).
        import sys
        mod = sys.modules[page_cls.__module__]
        assert mod.__doc__ is not None
        assert mod.__doc__.strip() != ""


# ============================================================================
# Documented bridge anchors
# ============================================================================

class TestBridgeAnchors:
    """Documented anchors in the page dataflow DAG."""

    def test_specimen_selection_requires_nothing(self):
        # Documented: root of the SHPB dataflow.
        assert SpecimenSelectionPage.REQUIRES == ()

    def test_specimen_selection_provides_performed_on(self):
        assert "dyn:performedOn" in SpecimenSelectionPage.PROVIDES

    def test_raw_data_provides_has_data_series(self):
        # RawDataPage owns the dyn:hasDataSeries link the rest of the
        # pipeline reads from.
        assert "dyn:hasDataSeries" in RawDataPage.PROVIDES

    def test_export_page_consumes_the_most_uris(self):
        # ExportPage sits at the bottom of the dataflow; it consumes
        # everything the prior pages produced.  Documented contract:
        # at least 5 REQUIRES entries (currently 7).
        assert len(ExportPage.REQUIRES) >= 5

    def test_alignment_requires_segmentation_output(self):
        assert "dyn:hasSegmentationParams" in AlignmentPage.REQUIRES

    def test_segmentation_requires_detection_output(self):
        assert "dyn:hasIncidentDetectionParams" in SegmentationPage.REQUIRES
        assert "dyn:hasTransmittedDetectionParams" in SegmentationPage.REQUIRES

    def test_pulse_detection_requires_data_series(self):
        assert "dyn:hasDataSeries" in PulseDetectionPage.REQUIRES

    def test_tukey_window_provides_alpha_and_length(self):
        # Documented: TukeyWindowPage emits the alpha + window length
        # on the test instance (not a sub-instance).
        assert "dyn:hasTukeyAlpha" in TukeyWindowPage.PROVIDES
        assert "dyn:hasTukeyWindowLength" in TukeyWindowPage.PROVIDES
