"""Tests for dynamat.gui.widgets.analysis.shpb.pages.export_page.

``ExportPage`` is the final (and largest, 1114 L) SHPB wizard page:
merges every accumulated ``state.page_graphs`` contribution into one
final graph, renames validation-time instance IDs to production IDs,
runs SHACL validation, and writes TTL + CSV + parquet artefacts.

The full ``_export_test`` pipeline (filesystem writes, parquet
encoding, SHACL run, consensus refresh) is the heaviest method in
the SHPB wizard.  This file covers the pure-logic islands.

Validates that:
- Module constant ``SHPB_COMPRESSION_URI`` resolves to
  ``dyn:SHPBCompression`` full URI.
- Class contracts: REQUIRES is the 10-URI documented input
  contract; PROVIDES is the documented (``isAssessmentOverridden``
  + ``hasCalibrationCertificate``) pair.
- Construction: title 'Export Test', subtitle non-empty;
  ``id_form_widget`` and ``_form_builder`` start ``None``.
- ``_rename_instance_ids``:
  - test_id with dashes is cleaned to underscores (the
    documented .replace('-', '_') step).
  - Every documented ``_val_*`` URI in the replacements map is
    renamed.
  - Detection-instance URIs: 3 pulse types for normal tests, 2
    for elastic.
  - ``raw_series_uris`` stored URIs are renamed to
    ``{test_id}_{key}``.
  - ``windowed_series_uris`` + ``processed_series_uris`` are
    renamed.
  - ``processed_file_uri`` is renamed.
  - **BNode subjects are preserved as BNodes** (the documented
    qudt:QuantityValue blank-node invariant — converting them
    to URIRefs would disconnect QV BNodes from their sub-triples).
- ``_report_to_validation_result``:
  - Returns a ``ValidationResult`` adapter with the documented
    structure (conforms / violations / warnings / infos).
  - Errors map to VIOLATION-severity ``ValidationIssue`` entries.
  - Warnings + infos map to their corresponding severities.
- ``_link_test_to_specimen`` early returns:
  - No-op when ``state.specimen_id`` is None.
  - No-op (with warning log) when the specimen TTL file is
    missing.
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
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF

from dynamat.gui.widgets.analysis.shared.components import TrustCardConfig
from dynamat.gui.widgets.analysis.shpb.constants import DYN_NS
from dynamat.gui.widgets.analysis.shpb.pages.export_page import (
    SHPB_COMPRESSION_URI,
    _SUPPRESSED_ID_PROPERTIES,
    ExportPage,
)


@pytest.fixture
def fresh_state():
    return SimpleNamespace(
        is_elastic=False,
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
            "dyn:hasCalibrationCertificate",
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
# _rename_instance_ids
# ============================================================================

class TestRenameInstanceIds:

    def _ns(self, page):
        return Namespace(DYN_NS), page._instance_writer.ns_manager

    def test_dashes_replaced_with_underscores(self, page, fresh_state):
        # test_id with dashes -> the production URI is underscore-joined.
        DYN, ns = self._ns(page)
        src = Graph()
        # _val_equipment node -> renamed to dyn:DYNML_A356_0001
        src.add((DYN["_val_equipment"], RDF.type, DYN.SHPBCompression))
        out = page._rename_instance_ids(src, "DYNML-A356-0001")
        subjects = {str(s) for s in out.subjects()}
        # Renamed (dashes -> underscores).
        assert str(DYN["DYNML_A356_0001"]) in subjects
        assert str(DYN["_val_equipment"]) not in subjects

    def test_documented_val_replacements_applied(self, page):
        DYN, ns = self._ns(page)
        src = Graph()
        # Seed every documented _val_* URI as a subject so we can verify
        # each one gets renamed to its production counterpart.
        for val_id in (
            "_val_equipment",
            "_val_alignment",
            "_val_trust_card",
            "_val_segmentation",
            "_val_incident_daq",
            "_val_transmitted_daq",
        ):
            src.add((DYN[val_id], RDF.type, DYN.X))

        out = page._rename_instance_ids(src, "T0001")
        subjects = {str(s) for s in out.subjects()}
        assert str(DYN["T0001"]) in subjects
        assert str(DYN["T0001_alignment"]) in subjects
        assert str(DYN["T0001_trust_card"]) in subjects
        assert str(DYN["T0001_segmentation"]) in subjects
        assert str(DYN["T0001_incident_daq"]) in subjects
        assert str(DYN["T0001_transmitted_daq"]) in subjects
        # And none of the _val_* originals survive.
        for val_id in (
            "_val_equipment", "_val_alignment", "_val_trust_card",
            "_val_segmentation", "_val_incident_daq", "_val_transmitted_daq",
        ):
            assert str(DYN[val_id]) not in subjects

    def test_detection_pulse_types_three_for_specimen_tests(
        self, page, fresh_state,
    ):
        fresh_state.is_elastic = False
        DYN, _ns = self._ns(page)
        src = Graph()
        for pt in ("incident", "transmitted", "reflected"):
            src.add((DYN[f"_val_{pt}_detection"], RDF.type, DYN.X))

        out = page._rename_instance_ids(src, "T0001")
        subjects = {str(s) for s in out.subjects()}
        # All three pulse-type detection instances renamed to
        # `_detect` (not the verbose `_detection` suffix).
        assert str(DYN["T0001_incident_detect"]) in subjects
        assert str(DYN["T0001_transmitted_detect"]) in subjects
        assert str(DYN["T0001_reflected_detect"]) in subjects

    def test_detection_pulse_types_two_for_elastic_tests(
        self, page, fresh_state,
    ):
        fresh_state.is_elastic = True
        DYN, _ns = self._ns(page)
        src = Graph()
        for pt in ("incident", "transmitted", "reflected"):
            src.add((DYN[f"_val_{pt}_detection"], RDF.type, DYN.X))

        out = page._rename_instance_ids(src, "T0001")
        subjects = {str(s) for s in out.subjects()}
        # Elastic mode: only incident + transmitted are renamed; the
        # reflected URI passes through unchanged (no replacement).
        assert str(DYN["T0001_incident_detect"]) in subjects
        assert str(DYN["T0001_transmitted_detect"]) in subjects
        # Reflected stays as _val (no key in replacements for elastic).
        assert str(DYN["_val_reflected_detection"]) in subjects

    def test_raw_series_uris_renamed(self, page, fresh_state):
        DYN, _ns = self._ns(page)
        # Seed state with raw series URIs.
        fresh_state.raw_series_uris = {
            "time": str(DYN["_val_time"]),
            "incident": str(DYN["_val_incident"]),
            "transmitted": str(DYN["_val_transmitted"]),
        }
        src = Graph()
        src.add((URIRef(fresh_state.raw_series_uris["time"]),
                 RDF.type, DYN.DataSeries))
        src.add((URIRef(fresh_state.raw_series_uris["incident"]),
                 RDF.type, DYN.DataSeries))

        out = page._rename_instance_ids(src, "T0001")
        subjects = {str(s) for s in out.subjects()}
        assert str(DYN["T0001_time"]) in subjects
        assert str(DYN["T0001_incident"]) in subjects

    def test_windowed_and_processed_series_uris_renamed(
        self, page, fresh_state,
    ):
        DYN, _ns = self._ns(page)
        fresh_state.windowed_series_uris = {
            "incident_windowed": str(DYN["_val_incident_windowed"]),
        }
        fresh_state.processed_series_uris = {
            "stress_1w": str(DYN["_val_stress_1w"]),
        }
        src = Graph()
        src.add((
            URIRef(fresh_state.windowed_series_uris["incident_windowed"]),
            RDF.type, DYN.DataSeries,
        ))
        src.add((
            URIRef(fresh_state.processed_series_uris["stress_1w"]),
            RDF.type, DYN.DataSeries,
        ))

        out = page._rename_instance_ids(src, "T0001")
        subjects = {str(s) for s in out.subjects()}
        assert str(DYN["T0001_incident_windowed"]) in subjects
        assert str(DYN["T0001_stress_1w"]) in subjects

    def test_processed_file_uri_renamed(self, page, fresh_state):
        DYN, _ns = self._ns(page)
        fresh_state.processed_file_uri = str(DYN["_val_processed_csv"])
        src = Graph()
        src.add((URIRef(fresh_state.processed_file_uri),
                 RDF.type, DYN.AnalysisFile))

        out = page._rename_instance_ids(src, "T0001")
        subjects = {str(s) for s in out.subjects()}
        assert str(DYN["T0001_processed_csv"]) in subjects

    def test_bnode_subjects_preserved_as_bnodes(self, page, fresh_state):
        # Documented invariant: a BNode subject (e.g. qudt:QuantityValue
        # blank node) must NOT be converted to a URIRef.  Converting
        # them would disconnect QV BNodes from their sub-triples and
        # produce bare invalid QuantityValue nodes.
        DYN, _ns = self._ns(page)
        qv = BNode("test_qv_bnode")
        src = Graph()
        QUDT = Namespace("http://qudt.org/schema/qudt/")
        src.add((qv, RDF.type, QUDT.QuantityValue))
        src.add((qv, QUDT.numericValue, Literal(12.5)))
        # The QV is also referenced as an object from a typed node.
        src.add((DYN["_val_equipment"], DYN.hasLength, qv))

        out = page._rename_instance_ids(src, "T0001")

        # BNode subject survives — deduplicate via set since subjects()
        # iterates once per triple.
        bnode_subjects = {s for s in out.subjects() if isinstance(s, BNode)}
        assert len(bnode_subjects) == 1
        # Its sub-triples carry through (numericValue still on the BNode).
        bn = next(iter(bnode_subjects))
        values = list(out.objects(bn, QUDT.numericValue))
        assert len(values) == 1
        assert float(values[0]) == 12.5
        # And it's still referenced from the renamed equipment node.
        bn_objects = list(out.objects(DYN["T0001"], DYN.hasLength))
        assert bn in bn_objects

    def test_uris_not_in_map_pass_through_unchanged(self, page, fresh_state):
        DYN, _ns = self._ns(page)
        # A URI that's NOT one of the documented _val_* keys must
        # survive verbatim through the rename pass.
        other = DYN["Some_External_Individual"]
        src = Graph()
        src.add((other, RDF.type, DYN.SomethingElse))

        out = page._rename_instance_ids(src, "T0001")
        subjects = {str(s) for s in out.subjects()}
        assert str(other) in subjects


# ============================================================================
# _report_to_validation_result (static)
# ============================================================================

class TestReportToValidationResult:

    def _make_violation(self, message, path=None, focus_node=None,
                        source_shape=None):
        return SimpleNamespace(
            message=message,
            path=path,
            focus_node=focus_node,
            source_shape=source_shape,
        )

    def test_returns_validation_result_with_conforms_flag(self):
        report = SimpleNamespace(
            conforms=True, errors=[], warnings=[], infos=[],
        )
        result = ExportPage._report_to_validation_result(report)
        assert result.conforms is True

    def test_errors_map_to_violation_severity(self):
        from dynamat.ontology import ValidationSeverity

        report = SimpleNamespace(
            conforms=False,
            errors=[
                self._make_violation("err1", path="dyn:hasX"),
                self._make_violation("err2"),
            ],
            warnings=[],
            infos=[],
        )
        result = ExportPage._report_to_validation_result(report)
        assert len(result.violations) == 2
        for v in result.violations:
            assert v.severity == ValidationSeverity.VIOLATION
        assert result.violations[0].message == "err1"

    def test_warnings_map_to_warning_severity(self):
        from dynamat.ontology import ValidationSeverity

        report = SimpleNamespace(
            conforms=True,
            errors=[],
            warnings=[self._make_violation("warn1")],
            infos=[],
        )
        result = ExportPage._report_to_validation_result(report)
        assert len(result.warnings) == 1
        assert result.warnings[0].severity == ValidationSeverity.WARNING

    def test_infos_map_to_info_severity(self):
        from dynamat.ontology import ValidationSeverity

        report = SimpleNamespace(
            conforms=True,
            errors=[],
            warnings=[],
            infos=[self._make_violation("info1")],
        )
        result = ExportPage._report_to_validation_result(report)
        assert len(result.infos) == 1
        assert result.infos[0].severity == ValidationSeverity.INFO

    def test_focus_node_propagated(self):
        report = SimpleNamespace(
            conforms=False,
            errors=[self._make_violation(
                "err", focus_node="dyn:X", path="dyn:hasY",
                source_shape="dyn:XShape",
            )],
            warnings=[], infos=[],
        )
        result = ExportPage._report_to_validation_result(report)
        v = result.violations[0]
        assert v.focus_node == "dyn:X"
        assert v.result_path == "dyn:hasY"
        assert v.source_shape == "dyn:XShape"


# ============================================================================
# _link_test_to_specimen
# ============================================================================

class TestLinkTestToSpecimen:

    def test_no_op_when_specimen_id_missing(self, page, fresh_state, tmp_path):
        fresh_state.specimen_id = None
        # Must not raise and must not touch _instance_writer.
        page._link_test_to_specimen(tmp_path, "T0001")

    def test_warns_and_returns_when_ttl_missing(self, page, fresh_state, tmp_path, caplog):
        import logging
        fresh_state.specimen_id = "DYNML-A356-00001"
        # Specimen TTL deliberately not created.
        with caplog.at_level(logging.WARNING):
            page._link_test_to_specimen(tmp_path, "T0001")
        # Warning logged about missing TTL.
        assert any(
            "Specimen TTL not found" in rec.message
            for rec in caplog.records
        )


# ============================================================================
# validatePage assembly
# ============================================================================

class TestValidatePageAssembly:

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
# DQV assessment header
# ============================================================================

class TestAssessmentHeader:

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

    def _metrics(self, *tiers):
        return {
            f"M{i}": SimpleNamespace(tier=t, skipped=(t == "Skipped"))
            for i, t in enumerate(tiers)
        }

    def test_none_result_reports_no_metrics(self):
        html = ExportPage._verdict_html(None, TrustCardConfig())
        assert html == "No metrics available"

    def test_all_pass_is_fit_for_purpose(self):
        html = ExportPage._verdict_html(
            self._result(metrics=self._metrics("Pass", "Pass")), TrustCardConfig(),
        )
        assert "FIT FOR PURPOSE" in html
        assert "NOT FIT" not in html

    def test_acceptable_downgrades_to_reservations(self):
        html = ExportPage._verdict_html(
            self._result(metrics=self._metrics("Pass", "Acceptable")),
            TrustCardConfig(),
        )
        assert "FIT WITH RESERVATIONS" in html

    def test_failed_metric_beats_acceptable(self):
        html = ExportPage._verdict_html(
            self._result(metrics=self._metrics("Acceptable", "Failed")),
            TrustCardConfig(),
        )
        assert "NOT FIT FOR PURPOSE" in html

    def test_critical_failure_beats_everything(self):
        html = ExportPage._verdict_html(
            self._result(metrics=self._metrics("Pass"), critical_failure=True),
            TrustCardConfig(),
        )
        assert "CRITICAL FAILURE" in html

    def test_verdict_carries_stage_count(self):
        html = ExportPage._verdict_html(
            self._result(metrics=self._metrics("Pass"), evaluation_stages_completed=3),
            TrustCardConfig(),
        )
        assert "stages 3/8" in html

    def test_tally_lists_worst_tier_first(self):
        html = ExportPage._tally_html(
            self._result(metrics=self._metrics("Pass", "Failed", "Acceptable")),
            TrustCardConfig(),
        )
        assert html.index("1 Failed") < html.index("1 Acceptable") < html.index("1 Pass")

    def test_tally_empty_without_metrics(self):
        assert ExportPage._tally_html(self._result(), TrustCardConfig()) == ""

    def test_tally_empty_for_none_result(self):
        assert ExportPage._tally_html(None, TrustCardConfig()) == ""

    def test_display_without_metrics_shows_placeholder(self, built_page, fresh_state):
        fresh_state.metrics_result = None
        built_page._display_fitness_assessment()
        assert built_page._verdict_label.text() == "No metrics available"
        assert built_page._trust_card_layout.count() == 1

    def test_display_with_metrics_renders_stage_groups(self, built_page, fresh_state):
        fresh_state.metrics_result = self._result(
            metrics={
                "A": SimpleNamespace(
                    name="A", value=1.0, unit=None, stage=0, tier="Pass",
                    assessment="ok", skipped=False, skip_reason=None,
                    uncertainty=None,
                ),
            },
            fitness_annotations=["HighTrust"],
        )
        built_page._display_fitness_assessment()
        assert "FIT FOR PURPOSE" in built_page._verdict_label.text()
        titles = [
            built_page._trust_card_layout.itemAt(i).widget().title()
            for i in range(built_page._trust_card_layout.count())
            if built_page._trust_card_layout.itemAt(i).widget() is not None
        ]
        assert any(t.startswith("Stage 0") for t in titles)
        # The verdict header owns the stage count; the card must not
        # repeat it.
        assert not any("stages completed" in t for t in titles)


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
        DYN = Namespace(DYN_NS)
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
