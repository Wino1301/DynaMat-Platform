"""Tests for dynamat.gui.widgets.analysis.shpb.pages.export_page.

``ExportPage`` is the final SHPB wizard page.  The export itself is the
Qt-free ``dynamat.mechanical.shpb.io.record_writer.write_test_bundle``
(merge, rename, staging, stamps, gate, promote, specimen link,
consensus), whose own tests live in
``tests/mechanical/shpb/io/test_record_writer.py`` (the rename map, the
validation scope, the specimen link, the measured pulse properties,
moved there from this file on 2026-10-13).  This file covers what the
page keeps: the user refusal, new vs edit, the preview, the dialogs.

Validates that:
- Module constant ``SHPB_COMPRESSION_URI`` resolves to
  ``dyn:SHPBCompression`` full URI.
- Class contracts: REQUIRES is the 10-URI documented input
  contract; PROVIDES is the documented ``isAssessmentOverridden``, the
  consensus exclusions and their reason, ``hasCalibrationCertificate``
  and the two export-time measurements (``hasEchoSpeed``,
  ``hasPulseRiseTime``).
- The consensus group: one box per consensus the test informs, the same
  fields the loader reads; a checked box is written as ``True`` with the
  shared reason, an unchecked one is not written; the reason shows only
  while a box is checked; a loaded record's boxes open checked and a
  fresh analysis's clear.
- Construction: title 'Export Test', subtitle non-empty;
  ``id_form_widget`` and ``_form_builder`` start ``None``.
- Report conversion: the page has no private copy; it calls
  ``ValidationReport.to_validation_result()`` (pinned in
  ``tests/ontology/test_input_contract.py``).
- The export lives in the writer: the page keeps no private rename,
  scope, link or measured-property code.
- ``validatePage`` assembly path (with ``_export_test`` stubbed):
  - Stores override flag + reason in ``state.export_form_data``.
  - Records page graph with ``page_key='export'`` when builder
    returns non-None.
  - Returns the boolean from ``_export_test``.
- Identification form: ``dyn:performedOn`` is dropped from
  ``form_fields`` (it rendered as a catalog-wide combo that could
  not track ``state.specimen_id``), the other three Identification
  properties survive, and the drop is idempotent.
- DQV assessment header: verdict precedence
  (critical > failed > acceptable > pass), the stage count in the
  verdict line, worst-tier-first tally ordering, empty states for a
  ``None`` result, and that the rendered card does **not** repeat the
  stage count owned by the header.
- TTL preview pane: placeholder without page graphs, ``_val_*`` →
  production-ID renaming, live (uncommitted) override values, a
  missing test ID leaving names unrenamed rather than raising, and
  render failures surfacing as ``# TTL preview failed`` text.
- ``_collect_export_form_data`` reads the live widgets and strips the
  override reason.
- ``_export_test`` provenance, run end to end into ``tmp_path`` through
  the writer, with the SHACL contract, the measured-pulse recompute and
  the dialogs stubbed:
  - No active user: refused with a "No Active User" warning before
    anything is written (specimen and elastic paths).
  - New vs edit follows ``state.loaded_test_ttl``: a fresh analysis over
    an existing test file gets fresh creation stamps and no modification
    stamps; a loaded test keeps its stored ``dyn:hasCreatedBy`` /
    ``dyn:hasCreatedDate`` and gains ``dyn:hasModifiedBy`` /
    ``dyn:hasModifiedDate``; an unreadable stored TTL falls back to
    creation stamps.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PyQt6.QtWidgets import QGroupBox, QLabel
from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, XSD

from dynamat.gui.widgets.analysis.shpb.constants import DYN_NS
from dynamat.mechanical.shpb.io.ttl_loader import CONSENSUS_EXCLUSION_FIELDS
from dynamat.gui.widgets.analysis.shpb.pages.export_page import (
    SHPB_COMPRESSION_URI,
    _SUPPRESSED_ID_PROPERTIES,
    ExportPage,
)


@pytest.fixture
def fresh_state():
    return SimpleNamespace(
        is_elastic=False,
        equipment_properties=None,
        specimen_id=None,
        specimen_uri=None,
        test_id=None,
        equipment_form_data={},
        export_form_data={},
        page_graphs={},
        metrics_form_data={},
        metrics_result=None,
        raw_series_uris={},
        windowed_series_uris={},
        processed_series_uris={},
        processed_file_uri=None,
        calculation_results=None,
        raw_df=None,
        column_mapping={},
        sampling_interval=None,
        _loaded_from_previous=False,
    )


@pytest.fixture
def page(qtbot, fresh_state, ontology_manager):
    p = ExportPage(state=fresh_state, ontology_manager=ontology_manager)
    qtbot.addWidget(p)
    return p


@pytest.fixture
def built_page(page):
    """``ExportPage`` with its two-pane UI constructed.

    Separate from ``page`` because ``_setup_ui`` builds the ontology
    identification form — the expensive part the pure-logic tests do
    not need.
    """
    page._setup_ui()
    return page


# ============================================================================
# Module-level constant
# ============================================================================

class TestModuleConstant:

    def test_shpb_compression_uri(self):
        assert SHPB_COMPRESSION_URI == f"{DYN_NS}SHPBCompression"
        assert SHPB_COMPRESSION_URI == (
            "https://dynamat.utep.edu/ontology#SHPBCompression"
        )


# ============================================================================
# Class contracts
# ============================================================================

class TestClassContracts:

    def test_requires_has_ten_entries(self):
        # ExportPage REQUIRES the full upstream chain.
        assert len(ExportPage.REQUIRES) == 10

    def test_requires_documented_uris(self):
        for uri in (
            "dyn:performedOn",
            "dyn:hasIncidentBar",
            "dyn:hasTransmissionBar",
            "dyn:hasStrikerBar",
            "dyn:hasDataSeries",
            "dyn:hasIncidentDetectionParams",
            "dyn:hasTransmittedDetectionParams",
            "dyn:hasSegmentationParams",
            "dyn:hasAlignmentParams",
            "dyn:hasScienceTrustCard",
        ):
            assert uri in ExportPage.REQUIRES

    def test_provides(self):
        assert set(ExportPage.PROVIDES) == {
            "dyn:isAssessmentOverridden",
            "dyn:isExcludedFromEchoSpeedConsensus",
            "dyn:isExcludedFromRiseTimeConsensus",
            "dyn:hasConsensusExclusionReason",
            "dyn:hasCalibrationCertificate",
            "dyn:hasEchoSpeed",
            "dyn:hasPulseRiseTime",
        }


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_title(self, page):
        assert page.title() == "Export Test"

    def test_subtitle_non_empty(self, page):
        assert page.subTitle().strip() != ""

    def test_id_form_widget_starts_none(self, page):
        assert page.id_form_widget is None

    def test_form_builder_starts_none(self, page):
        assert page._form_builder is None


# ============================================================================
# Report conversion (single source of truth)
# ============================================================================

class TestReportConversion:

    def test_page_has_no_private_conversion(self):
        """The dialog result comes from ``ValidationReport.to_validation_result``.

        The page used to carry its own ``_report_to_validation_result``
        copy, which dropped the offending ``value``; it was converged
        onto the report method (review finding H8 follow-up).
        """
        assert not hasattr(ExportPage, "_report_to_validation_result")


class TestExportLivesInTheWriter:
    """The page delegates; no second copy of the export to drift (2026-10-13)."""

    @pytest.mark.parametrize("name", [
        "_rename_instance_ids", "_add_measured_pulse_properties",
        "_link_test_to_specimen", "_promote_staging",
    ])
    def test_no_private_copy(self, name):
        assert not hasattr(ExportPage, name)


# ============================================================================
# validatePage assembly
# ============================================================================

class TestValidatePageAssembly:

    @pytest.fixture(autouse=True)
    def no_exclusions(self, page):
        """The consensus boxes' stand-in: the page is built without its UI here."""
        page._exclusion_checks = {}

    def test_stores_override_flag_in_export_form_data(
        self, page, fresh_state, monkeypatch,
    ):
        page.override_check = SimpleNamespace(isChecked=lambda: False)
        page._override_notes = SimpleNamespace(text=lambda: "")
        monkeypatch.setattr(page, "_build_page_graph", lambda: None)
        monkeypatch.setattr(page, "_export_test", lambda: True)
        page.validatePage()
        assert fresh_state.export_form_data == {
            f"{DYN_NS}isAssessmentOverridden": False,
        }

    def test_stores_override_reason_when_overriding(
        self, page, fresh_state, monkeypatch,
    ):
        page.override_check = SimpleNamespace(isChecked=lambda: True)
        page._override_notes = SimpleNamespace(
            text=lambda: "  Custom reason  ",
        )
        monkeypatch.setattr(page, "_build_page_graph", lambda: None)
        monkeypatch.setattr(page, "_export_test", lambda: True)
        page.validatePage()
        # Documented .strip() on the reason text.
        assert fresh_state.export_form_data == {
            f"{DYN_NS}isAssessmentOverridden": True,
            f"{DYN_NS}hasOverrideReason": "Custom reason",
        }

    def test_records_page_graph_with_export_key(
        self, page, fresh_state, monkeypatch,
    ):
        page.override_check = SimpleNamespace(isChecked=lambda: False)
        page._override_notes = SimpleNamespace(text=lambda: "")
        recorded: list[tuple[Any, str]] = []
        sentinel = Graph()
        monkeypatch.setattr(page, "_build_page_graph", lambda: sentinel)
        monkeypatch.setattr(
            page, "_record_page_graph",
            lambda g, page_key: recorded.append((g, page_key)),
        )
        monkeypatch.setattr(page, "_export_test", lambda: True)
        page.validatePage()
        assert recorded == [(sentinel, "export")]

    def test_skips_record_when_graph_none(
        self, page, fresh_state, monkeypatch,
    ):
        page.override_check = SimpleNamespace(isChecked=lambda: False)
        page._override_notes = SimpleNamespace(text=lambda: "")
        recorded: list = []
        monkeypatch.setattr(page, "_build_page_graph", lambda: None)
        monkeypatch.setattr(
            page, "_record_page_graph",
            lambda g, page_key: recorded.append((g, page_key)),
        )
        monkeypatch.setattr(page, "_export_test", lambda: True)
        page.validatePage()
        assert recorded == []

    def test_returns_export_test_result_true(
        self, page, fresh_state, monkeypatch,
    ):
        page.override_check = SimpleNamespace(isChecked=lambda: False)
        page._override_notes = SimpleNamespace(text=lambda: "")
        monkeypatch.setattr(page, "_build_page_graph", lambda: None)
        monkeypatch.setattr(page, "_export_test", lambda: True)
        assert page.validatePage() is True

    def test_returns_export_test_result_false(
        self, page, fresh_state, monkeypatch,
    ):
        page.override_check = SimpleNamespace(isChecked=lambda: False)
        page._override_notes = SimpleNamespace(text=lambda: "")
        monkeypatch.setattr(page, "_build_page_graph", lambda: None)
        monkeypatch.setattr(page, "_export_test", lambda: False)
        assert page.validatePage() is False


# ============================================================================
# Identification form — suppressed properties
# ============================================================================

class TestIdentificationFormSuppression:

    def test_specimen_combo_is_not_rendered(self, built_page):
        # dyn:performedOn is in the ontology's Identification group but
        # the wizard's specimen comes from state.specimen_id — the
        # read-only combo could not be kept in sync, so it is dropped.
        assert f"{DYN_NS}performedOn" not in built_page.id_form_widget.form_fields

    def test_other_identification_fields_survive(self, built_page):
        fields = built_page.id_form_widget.form_fields
        for local in ("hasTestID", "hasTestDate", "hasTestType"):
            assert f"{DYN_NS}{local}" in fields

    def test_suppressed_constant_lists_performed_on(self):
        assert f"{DYN_NS}performedOn" in _SUPPRESSED_ID_PROPERTIES

    def test_drop_is_idempotent(self, built_page):
        # Second call must not raise on the already-removed row.
        built_page._drop_suppressed_id_fields()
        assert f"{DYN_NS}performedOn" not in built_page.id_form_widget.form_fields


# ============================================================================
# Science Trust Card section
# ============================================================================

class TestTrustCardSection:

    def _result(self, **kwargs):
        defaults = dict(
            metrics={},
            fitness_annotations=[],
            diagnostic_annotations=[],
            critical_failure=False,
            evaluation_stages_completed=8,
        )
        defaults.update(kwargs)
        return SimpleNamespace(**defaults)

    def _metric(self, name, stage, tier):
        return SimpleNamespace(
            name=name, value=1.0, unit=None, stage=stage, tier=tier,
            assessment="ok", skipped=False, skip_reason=None,
            uncertainty=None,
        )

    def _titles(self, page):
        layout = page._trust_card_layout
        return [
            layout.itemAt(i).widget().title()
            for i in range(layout.count())
            if isinstance(layout.itemAt(i).widget(), QGroupBox)
        ]

    def test_without_metrics_shows_placeholder(self, built_page, fresh_state):
        fresh_state.metrics_result = None
        built_page._display_fitness_assessment()
        assert built_page._trust_card_layout.count() == 1
        widget = built_page._trust_card_layout.itemAt(0).widget()
        assert "No metrics available" in widget.text()

    def test_renders_stage_groups_and_annotations(self, built_page, fresh_state):
        fresh_state.metrics_result = self._result(
            metrics={"A": self._metric("A", 0, "Pass")},
            fitness_annotations=["HighTrust"],
            diagnostic_annotations=["BarrelingDetected"],
        )
        built_page._display_fitness_assessment()
        titles = self._titles(built_page)
        assert any(t.startswith("Stage 0") for t in titles)
        assert "Fitness for Purpose" in titles
        assert "Diagnostics" in titles

    def test_card_carries_the_stage_count(self, built_page, fresh_state):
        # The card is the only assessment display on the page, so it
        # keeps the stages line the results page shows.
        fresh_state.metrics_result = self._result(
            metrics={"A": self._metric("A", 0, "Pass")},
            evaluation_stages_completed=6,
        )
        built_page._display_fitness_assessment()
        layout = built_page._trust_card_layout
        texts = [
            layout.itemAt(i).widget().text()
            for i in range(layout.count())
            if isinstance(layout.itemAt(i).widget(), QLabel)
        ]
        assert any("6/8 stages completed" in t for t in texts)

    def test_no_summary_or_verdict_widgets_remain(self, built_page):
        # The page must not restate the assessment: the roll-up badge,
        # the tier tally, and the Key Results grid were all dropped
        # because they duplicated (and could contradict) the card.
        for attr in (
            "_verdict_label", "_tally_label", "summary_labels",
            "_update_summary", "_configure_summary_for_test_mode",
        ):
            assert not hasattr(built_page, attr), attr

    def test_render_failure_shows_message(self, built_page, fresh_state, monkeypatch):
        fresh_state.metrics_result = self._result(
            metrics={"A": self._metric("A", 0, "Pass")},
        )
        import dynamat.gui.widgets.analysis.shpb.pages.export_page as mod
        monkeypatch.setattr(
            mod, "render_trust_card",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        built_page._display_fitness_assessment()
        widget = built_page._trust_card_layout.itemAt(0).widget()
        assert "Trust card render failed" in widget.text()


# ============================================================================
# TTL preview pane
# ============================================================================

class TestTTLPreview:

    def test_placeholder_when_no_page_graphs(self, built_page, fresh_state):
        fresh_state.page_graphs = {}
        built_page._refresh_ttl_preview()
        assert "No page contributions yet" in built_page._ttl_preview.toPlainText()

    def test_preview_renames_val_uris_to_production_ids(
        self, built_page, fresh_state,
    ):
        DYN = Namespace(DYN_NS)
        g = Graph()
        g.add((DYN["_val_equipment"], DYN.hasTestID, Literal("T-0001")))
        fresh_state.page_graphs = {"equipment": g}
        fresh_state.test_id = "DYNML-A356-00001_SHPB"
        built_page._refresh_ttl_preview()
        ttl = built_page._ttl_preview.toPlainText()
        assert "DYNML_A356_00001_SHPB" in ttl
        assert "_val_equipment" not in ttl

    def test_preview_includes_live_override_flag(self, built_page, fresh_state):
        fresh_state.page_graphs = {"equipment": Graph()}
        fresh_state.test_id = "T0001"
        built_page.override_check.blockSignals(True)
        built_page.override_check.setChecked(True)
        built_page.override_check.blockSignals(False)
        built_page._override_notes.setText("gauge drift accounted for")
        built_page._refresh_ttl_preview()
        ttl = built_page._ttl_preview.toPlainText()
        # Live widget state, not the committed state.export_form_data.
        assert "isAssessmentOverridden" in ttl
        assert "gauge drift accounted for" in ttl

    def test_preview_survives_missing_test_id(self, built_page, fresh_state):
        DYN = Namespace(DYN_NS)
        g = Graph()
        g.add((DYN["_val_equipment"], DYN.hasTestID, Literal("T-0001")))
        fresh_state.page_graphs = {"equipment": g}
        fresh_state.test_id = None
        built_page._refresh_ttl_preview()
        # No rename possible — the merged graph still renders.
        assert "_val_equipment" in built_page._ttl_preview.toPlainText()

    def test_render_failure_is_reported_in_pane(
        self, built_page, fresh_state, monkeypatch,
    ):
        fresh_state.page_graphs = {"equipment": Graph()}
        monkeypatch.setattr(
            built_page, "_build_preview_graph",
            lambda: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        built_page._refresh_ttl_preview()
        assert "TTL preview failed" in built_page._ttl_preview.toPlainText()


# ============================================================================
# _collect_export_form_data
# ============================================================================

class TestCollectExportFormData:

    def test_flag_only_when_not_overriding(self, built_page):
        built_page.override_check.blockSignals(True)
        built_page.override_check.setChecked(False)
        built_page.override_check.blockSignals(False)
        assert built_page._collect_export_form_data() == {
            f"{DYN_NS}isAssessmentOverridden": False,
        }

    def test_reason_included_when_overriding(self, built_page):
        built_page.override_check.blockSignals(True)
        built_page.override_check.setChecked(True)
        built_page.override_check.blockSignals(False)
        built_page._override_notes.setText("  expert override  ")
        data = built_page._collect_export_form_data()
        assert data[f"{DYN_NS}isAssessmentOverridden"] is True
        assert data[f"{DYN_NS}hasOverrideReason"] == "expert override"


# ============================================================================
# Consensus exclusions
# ============================================================================

_ECHO_FLAG = f"{DYN_NS}isExcludedFromEchoSpeedConsensus"
_RISE_FLAG = f"{DYN_NS}isExcludedFromRiseTimeConsensus"
_REASON = f"{DYN_NS}hasConsensusExclusionReason"


class TestConsensusExclusions:

    def _collected(self, page):
        return {k: v for k, v in page._collect_export_form_data().items() if k in (_ECHO_FLAG, _RISE_FLAG, _REASON)}

    def test_one_box_per_field_the_loader_reads(self, built_page):
        assert (*built_page._exclusion_checks, _REASON) == CONSENSUS_EXCLUSION_FIELDS

    def test_unchecked_writes_nothing(self, built_page):
        built_page._exclusion_reason.setText("typed, then unchecked")
        assert self._collected(built_page) == {}

    def test_one_box_leaves_the_other_consensus_alone(self, built_page):
        built_page._exclusion_checks[_RISE_FLAG].setChecked(True)
        built_page._exclusion_reason.setText("  shaper reused  ")
        assert self._collected(built_page) == {_RISE_FLAG: True, _REASON: "shaper reused"}

    def test_the_reason_shows_while_a_box_is_checked(self, built_page):
        assert built_page._exclusion_reason.isHidden() and built_page._exclusion_reason_label.isHidden()
        built_page._exclusion_checks[_ECHO_FLAG].setChecked(True)
        assert not built_page._exclusion_reason.isHidden() and not built_page._exclusion_reason_label.isHidden()
        built_page._exclusion_checks[_ECHO_FLAG].setChecked(False)
        assert built_page._exclusion_reason.isHidden()

    def test_a_loaded_record_opens_with_its_choices(self, built_page, fresh_state):
        stored = {_ECHO_FLAG: True, _REASON: "gauge drift"}
        fresh_state._loaded_from_previous, fresh_state.export_form_data = True, dict(stored)
        built_page.initializePage()
        assert self._collected(built_page) == stored and not built_page._exclusion_reason.isHidden()

    def test_a_fresh_analysis_opens_clear(self, built_page):
        """The page object outlives an analysis: the last test's choices must not carry over."""
        built_page._set_exclusions({_ECHO_FLAG: True, _RISE_FLAG: True, _REASON: "the last test's"})
        built_page.initializePage()
        assert self._collected(built_page) == {} and built_page._exclusion_reason.text() == ""


# ============================================================================
# _export_test provenance: active user + new-vs-edit stamps
# ============================================================================

_SPECIMEN_ID = "DYNML-TST-0001"
_TEST_ID = "DYNML_TST_0001_SHPBTest"
_ACTIVE_USER = f"{DYN_NS}User_Active"
_OLD_USER = f"{DYN_NS}User_Old"
_OLD_DATE = "2020-01-02T03:04:05"


@pytest.fixture
def export_harness(page, fresh_state, monkeypatch, tmp_path):
    """``_export_test`` end to end into ``tmp_path``.

    Real merge, CSV staging, provenance stamping, TTL write and promote
    (``write_test_bundle``); stubbed: the SHACL contract (conforms), the
    measured-pulse recompute (needs real signals), dialogs and the hub
    push.  The specimen folder
    and the elastic root both point into ``tmp_path``, so nothing is
    written outside it.

    Returns ``(page, specimen_dir, dialogs)``; *dialogs* collects the
    titles passed to ``show_warning`` and ``show_error`` (both stubbed,
    so a failing export never blocks on a modal box).
    """
    import pandas as pd
    from PyQt6.QtWidgets import QMessageBox

    from dynamat.gui.widgets.analysis.shpb.pages import export_page as export_mod

    specimen_dir = tmp_path / _SPECIMEN_ID
    specimen_dir.mkdir()
    monkeypatch.setattr(export_mod.config, "resolve_specimen_dir", lambda _sid: specimen_dir)
    monkeypatch.setattr(export_mod.config, "ELASTIC_DIR", tmp_path / "elastic")

    fresh_state.specimen_id = _SPECIMEN_ID
    fresh_state.test_id = _TEST_ID
    fresh_state.loaded_test_ttl = None
    fresh_state.raw_df = pd.DataFrame({
        "time": [float(i) for i in range(12)],
        "incident": [0.0] * 12,
        "transmitted": [0.0] * 12,
    })

    from dynamat.mechanical.shpb.io import record_writer
    from dynamat.ontology import input_contract

    report = SimpleNamespace(conforms=True, warnings=[], infos=[])
    contract = SimpleNamespace(validate_graph=lambda graph, **_kw: report)
    # The writer imports these at call time, from their modules.
    monkeypatch.setattr(input_contract, "get_cached_contract", lambda _om: contract)
    monkeypatch.setattr(input_contract, "augment_with_external_types", lambda g, _og: g)
    monkeypatch.setattr(export_mod, "push_saved_paths", lambda *a, **kw: None)
    monkeypatch.setattr(record_writer, "add_measured_pulse_properties", lambda *a, **kw: None)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **kw: None)
    monkeypatch.setattr(page, "get_current_user", lambda: _ACTIVE_USER)
    dialogs: list[str] = []
    monkeypatch.setattr(page, "show_warning", lambda title, _msg: dialogs.append(title))
    monkeypatch.setattr(
        page, "show_error", lambda title, _msg, details=None: dialogs.append(title),
    )
    return page, specimen_dir, dialogs


def _write_stored_test(specimen_dir: Path) -> Path:
    """An existing test TTL created by another user in 2020."""
    test_node = URIRef(f"{DYN_NS}{_TEST_ID}")
    g = Graph()
    g.add((test_node, RDF.type, URIRef(SHPB_COMPRESSION_URI)))
    g.add((test_node, URIRef(f"{DYN_NS}hasCreatedBy"), URIRef(_OLD_USER)))
    g.add((test_node, URIRef(f"{DYN_NS}hasCreatedDate"),
           Literal(_OLD_DATE, datatype=XSD.dateTime)))
    g.add((test_node, URIRef(f"{DYN_NS}hasUser"), URIRef(_OLD_USER)))
    path = specimen_dir / f"{_TEST_ID}.ttl"
    g.serialize(destination=str(path), format="turtle")
    return path


def _written_stamps(specimen_dir: Path) -> dict[str, set[str]]:
    """Provenance objects on the exported test node, by local name."""
    g = Graph()
    g.parse(str(specimen_dir / f"{_TEST_ID}.ttl"), format="turtle")
    test_node = URIRef(f"{DYN_NS}{_TEST_ID}")
    return {
        name: {str(o) for o in g.objects(test_node, URIRef(f"{DYN_NS}{name}"))}
        for name in ("hasUser", "hasCreatedBy", "hasCreatedDate",
                     "hasModifiedBy", "hasModifiedDate")
    }


class TestExportRequiresUser:
    """No active user -> warn and stop before anything is written.

    The export used to stamp ``dyn:hasUser`` / ``dyn:hasCreatedBy`` only
    with a user, still write the date and version, and leave the SHACL
    gate to block the record with stamp violations that read as a writer
    bug.  Same rule as ``SpecimenFormWidget.save_specimen``.
    """

    @pytest.mark.parametrize("is_elastic", [False, True], ids=["specimen", "elastic"])
    def test_export_refused_without_user(
        self, export_harness, fresh_state, monkeypatch, tmp_path, is_elastic,
    ):
        page, specimen_dir, dialogs = export_harness
        fresh_state.is_elastic = is_elastic
        monkeypatch.setattr(page, "get_current_user", lambda: None)

        assert page._export_test() is False

        assert dialogs == ["No Active User"]
        assert list(specimen_dir.iterdir()) == []
        # The elastic save_dir is created first thing; it must not be.
        assert not (tmp_path / "elastic").exists()


class TestExportStampsFollowWizardMode:
    """New vs edit comes from "Load Previous Test", not from the file.

    The page used ``is_new_test = not target_ttl.exists()``.  "Start New
    Analysis" on a specimen that already has a test reuses the test ID,
    so the file exists and the fresh test copied the replaced record's
    creation stamps and gained modification stamps.
    """

    def test_fresh_analysis_over_existing_file_gets_creation_stamps(
        self, export_harness,
    ):
        page, specimen_dir, _ = export_harness
        _write_stored_test(specimen_dir)

        assert page._export_test() is True

        stamps = _written_stamps(specimen_dir)
        assert stamps["hasUser"] == {_ACTIVE_USER}
        assert stamps["hasCreatedBy"] == {_ACTIVE_USER}
        assert len(stamps["hasCreatedDate"]) == 1
        assert _OLD_DATE not in stamps["hasCreatedDate"]
        assert stamps["hasModifiedBy"] == set()
        assert stamps["hasModifiedDate"] == set()

    def test_loaded_test_keeps_stored_creation_stamps(
        self, export_harness, fresh_state,
    ):
        """And its operator, who fired the shot; who analyses it is on the run."""
        page, specimen_dir, _ = export_harness
        fresh_state.loaded_test_ttl = _write_stored_test(specimen_dir)

        assert page._export_test() is True

        stamps = _written_stamps(specimen_dir)
        assert stamps["hasUser"] == {_OLD_USER}
        assert stamps["hasCreatedBy"] == {_OLD_USER}
        assert stamps["hasCreatedDate"] == {_OLD_DATE}
        assert stamps["hasModifiedBy"] == {_ACTIVE_USER}
        assert len(stamps["hasModifiedDate"]) == 1
        g = Graph().parse(specimen_dir / f"{_TEST_ID}.ttl", format="turtle")
        run = g.value(URIRef(f"{DYN_NS}{_TEST_ID}"), URIRef(f"{DYN_NS}hasAnalysis"))
        assert g.value(run, URIRef(f"{DYN_NS}hasUser")) == URIRef(_ACTIVE_USER)

    def test_loaded_test_with_unreadable_ttl_falls_back_to_creation_stamps(
        self, export_harness, fresh_state,
    ):
        page, specimen_dir, _ = export_harness
        stored = specimen_dir / f"{_TEST_ID}.ttl"
        stored.write_text("this is not turtle @@@", encoding="utf-8")
        fresh_state.loaded_test_ttl = stored

        assert page._export_test() is True

        stamps = _written_stamps(specimen_dir)
        assert stamps["hasCreatedBy"] == {_ACTIVE_USER}
        assert len(stamps["hasCreatedDate"]) == 1
        assert stamps["hasModifiedBy"] == {_ACTIVE_USER}

    def test_new_test_with_no_file_gets_creation_stamps(self, export_harness):
        page, specimen_dir, _ = export_harness

        assert page._export_test() is True

        stamps = _written_stamps(specimen_dir)
        assert stamps["hasCreatedBy"] == {_ACTIVE_USER}
        assert stamps["hasModifiedBy"] == set()
