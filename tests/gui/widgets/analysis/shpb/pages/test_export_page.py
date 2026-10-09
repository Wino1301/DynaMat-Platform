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
  contract; PROVIDES is the documented ``isAssessmentOverridden``
  + ``hasCalibrationCertificate`` + the two export-time recomputes
  (``hasMeasuredWaveSpeed``, ``hasPulseRiseTime``).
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
- Report conversion: the page has no private copy; it calls
  ``ValidationReport.to_validation_result()`` (pinned in
  ``tests/ontology/test_input_contract.py``).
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
- Computed-pulse provenance (finding H9):
  - ``_rename_instance_ids`` rewrites an equipment-page QV's
    ``prov:wasGeneratedBy dyn:_val_equipment`` to the test URI and
    keeps its ``dc:source "Computed"`` (graph layer: the QV is built
    from the page's dict shape via ``rdf_core.add_value_to_graph``).
  - ``_add_measured_pulse_properties`` writes ``dyn:hasPulseRiseTime``
    and ``dyn:hasMeasuredWaveSpeed`` blank nodes carrying ``dc:source
    "Computed"`` + ``prov:wasGeneratedBy`` the test, and still replaces
    a prior value.
  - The save gate (``rdf_core.validate_graph``) reports nothing on the
    stamped nodes, while flagging an empty QV control on the same graph,
    including its two missing stamp predicates
    (``dyn:ComputedQuantityValueShape``).
- ``_export_test`` provenance, run end to end into ``tmp_path`` with the
  SHACL contract, the measured-pulse recompute and the dialogs stubbed:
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
from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, XSD

from dynamat.gui.widgets.analysis.shpb.constants import COMPUTED_SOURCE, DYN_NS
from dynamat.gui.widgets.analysis.shpb.pages.export_page import (
    SHPB_COMPRESSION_URI,
    _SUPPRESSED_ID_PROPERTIES,
    ExportPage,
    _validation_scope,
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
            "dyn:hasMeasuredWaveSpeed",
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


class TestValidationScope:
    """Bare ``rdf:type`` hints stay out of the SHACL scope (review finding H8).

    The export types each certificate gauge ``dyn:StrainGauge`` so
    ``sh:class`` resolves; the gauge is a catalog record, and in scope
    it would trip the creation-stamp rule and block every export.
    """

    def test_type_hint_subjects_are_out_of_scope(self):
        from rdflib import BNode, Graph, Literal, URIRef

        dyn = DYN_NS
        g = Graph()
        test = URIRef(dyn + "T_0001")
        gauge = URIRef(dyn + "StrainGauge_SG1")
        qv = BNode()
        g.add((test, RDF.type, URIRef(dyn + "SHPBCompression")))
        g.add((test, URIRef(dyn + "hasStrikerVelocity"), qv))
        g.add((qv, URIRef("http://qudt.org/schema/qudt/numericValue"), Literal(10.0)))
        g.add((gauge, RDF.type, URIRef(dyn + "StrainGauge")))  # type hint only

        scope = _validation_scope(g)
        assert str(test) in scope
        assert str(qv) in scope
        assert str(gauge) not in scope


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
# Computed pulse values carry dc:source + prov:wasGeneratedBy (finding H9)
# ============================================================================

_DCT = Namespace("http://purl.org/dc/terms/")
_PROV = Namespace("http://www.w3.org/ns/prov#")
_COMPUTED = Literal("Computed", datatype=XSD.string)


class TestComputedProvenance:
    """The seven wizard-computed pulse QVs reach the TTL stamped.

    Five arrive from the equipment page stamped with its
    ``dyn:_val_equipment`` placeholder (the page-level stamp is pinned in
    ``test_equipment_page.py``); here, at the graph layer, a QV built from
    the same dict shape through ``rdf_core.add_value_to_graph`` is run
    through ``_rename_instance_ids``.  The other two are recomputed at
    export by ``_add_measured_pulse_properties``.
    """

    def _equipment_graph(self, page) -> tuple[Graph, BNode]:
        from dynamat.gui.parsers import rdf_core
        from dynamat.gui.widgets.analysis.shpb.pages.equipment_page import (
            _EQUIPMENT_INSTANCE_ID,
        )

        ns = page._instance_writer.ns_manager
        placeholder = rdf_core.create_instance_uri(_EQUIPMENT_INSTANCE_ID, ns)
        g = Graph()
        g.add((placeholder, RDF.type, URIRef(SHPB_COMPRESSION_URI)))
        rdf_core.add_value_to_graph(
            g, placeholder, f"{DYN_NS}hasPulseDuration",
            {"value": 0.123, "unit": "unit:MilliSEC",
             "source": COMPUTED_SOURCE, "activity": str(placeholder)},
            page.ontology_manager.graph, ns,
        )
        return g, next(g.objects(placeholder, URIRef(f"{DYN_NS}hasPulseDuration")))

    def test_rename_maps_equipment_activity_to_test_uri(self, page):
        g, qv = self._equipment_graph(page)
        assert list(g.objects(qv, _PROV.wasGeneratedBy)) == [
            URIRef(f"{DYN_NS}_val_equipment")
        ]

        out = page._rename_instance_ids(g, "DYNML-A356-0001")

        test_uri = URIRef(f"{DYN_NS}DYNML_A356_0001")
        assert list(out.objects(qv, _PROV.wasGeneratedBy)) == [test_uri]
        assert list(out.objects(qv, _DCT.source)) == [_COMPUTED]
        assert (test_uri, URIRef(f"{DYN_NS}hasPulseDuration"), qv) in out
        assert URIRef(f"{DYN_NS}_val_equipment") not in set(out.all_nodes())

    def _measured_state(self, fresh_state, monkeypatch):
        import numpy as np
        import dynamat.mechanical.shpb.core.pulse_characteristics as pc

        fresh_state.is_elastic = True
        fresh_state.sampling_interval = 0.1  # us
        fresh_state.has_metrics = lambda: True
        fresh_state.get_metric = lambda name: SimpleNamespace(
            skipped=False, context={"rise_time_s": 12.5e-6},
        )
        fresh_state.equipment_properties = {
            "incident_gauge": {"distance_from_specimen": 900.0},
            "transmission_gauge": {"distance_from_specimen": 900.0},
        }
        fresh_state.get_raw_signal = lambda key: np.zeros(64)
        monkeypatch.setattr(
            pc, "calculate_measured_wave_speed",
            lambda **_kw: (4950.0, 12.0),
        )

    def test_measured_properties_stamped(self, page, fresh_state, monkeypatch):
        self._measured_state(fresh_state, monkeypatch)
        test_node = URIRef(f"{DYN_NS}T_0001")
        final = Graph()

        page._add_measured_pulse_properties(
            final, test_node, page._instance_writer.ns_manager,
        )

        for local in ("hasPulseRiseTime", "hasMeasuredWaveSpeed"):
            nodes = list(final.objects(test_node, URIRef(f"{DYN_NS}{local}")))
            assert len(nodes) == 1, local
            qv = nodes[0]
            assert list(final.objects(qv, _PROV.wasGeneratedBy)) == [test_node], local
            assert list(final.objects(qv, _DCT.source)) == [_COMPUTED], local

    def test_measured_properties_replace_prior_value(
        self, page, fresh_state, monkeypatch,
    ):
        """The recompute still replaces a value carried in from the pages."""
        self._measured_state(fresh_state, monkeypatch)
        test_node = URIRef(f"{DYN_NS}T_0001")
        final = Graph()
        stale = BNode()
        final.add((test_node, URIRef(f"{DYN_NS}hasMeasuredWaveSpeed"), stale))

        page._add_measured_pulse_properties(
            final, test_node, page._instance_writer.ns_manager,
        )
        speeds = list(final.objects(test_node, URIRef(f"{DYN_NS}hasMeasuredWaveSpeed")))
        assert len(speeds) == 1 and speeds[0] != stale

    def test_stamped_qv_passes_save_gate(self, page, fresh_state, monkeypatch, ontology_manager):
        """The stamped QVs satisfy dyn:ComputedQuantityValueShape.

        The SHPB shape requires the stamp on every present pulse value
        (``tests/ontology/shapes/test_computed_quantity_value_shape.py``),
        so the unstamped control QV is the only node reported on
        dc:source / prov:wasGeneratedBy. The test node itself is
        incomplete and fails its own shapes; the assertion is on the
        stamped blank nodes and the two predicates.
        """
        from dynamat.gui.parsers import rdf_core

        self._measured_state(fresh_state, monkeypatch)
        g, pulse_qv = self._equipment_graph(page)
        final = page._rename_instance_ids(g, "T0001")
        test_node = URIRef(f"{DYN_NS}T0001")
        page._add_measured_pulse_properties(
            final, test_node, page._instance_writer.ns_manager,
        )
        stamped = set(final.subjects(_DCT.source, _COMPUTED))
        assert pulse_qv in stamped and len(stamped) == 3
        # Control: an empty QV on the same test, so the assertion below
        # cannot pass because the gate never reached the blank nodes.
        control = BNode()
        final.add((control, RDF.type, URIRef("http://qudt.org/schema/qudt/QuantityValue")))
        final.add((test_node, URIRef(f"{DYN_NS}hasPulseLength"), control))

        result = rdf_core.validate_graph(final, ontology_manager)

        issues = result.get_all_issues()
        assert any(i.focus_node == str(control) for i in result.violations)
        assert not [i for i in issues if i.focus_node in {str(n) for n in stamped}]
        stamp_paths = {str(_DCT.source), str(_PROV.wasGeneratedBy)}
        assert {
            (i.focus_node, i.result_path) for i in issues
            if i.result_path in stamp_paths
        } == {(str(control), path) for path in stamp_paths}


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

    Real merge, CSV staging, provenance stamping, TTL write and promote;
    stubbed: the SHACL contract (conforms), the measured-pulse recompute
    (needs real signals), dialogs and the hub push.  The specimen folder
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

    report = SimpleNamespace(conforms=True, warnings=[], infos=[])
    contract = SimpleNamespace(validate_graph=lambda graph, **_kw: report)
    monkeypatch.setattr(
        export_mod, "InputContract",
        SimpleNamespace(from_ontology_manager=lambda _om: contract),
    )
    monkeypatch.setattr(export_mod, "augment_with_external_types", lambda g, _og: g)
    monkeypatch.setattr(export_mod, "push_saved_paths", lambda *a, **kw: None)
    monkeypatch.setattr(page, "_add_measured_pulse_properties", lambda *a, **kw: None)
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
        page, specimen_dir, _ = export_harness
        fresh_state.loaded_test_ttl = _write_stored_test(specimen_dir)

        assert page._export_test() is True

        stamps = _written_stamps(specimen_dir)
        assert stamps["hasUser"] == {_ACTIVE_USER}
        assert stamps["hasCreatedBy"] == {_OLD_USER}
        assert stamps["hasCreatedDate"] == {_OLD_DATE}
        assert stamps["hasModifiedBy"] == {_ACTIVE_USER}
        assert len(stamps["hasModifiedDate"]) == 1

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
