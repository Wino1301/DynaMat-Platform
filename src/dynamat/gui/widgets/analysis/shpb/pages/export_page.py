"""
Wizard page 9 — SHACL-validated TTL export.

Role
----
Final page (1023 LOC). Merges every accumulated ``state.page_graphs``
contribution into one final graph, renames validation-time instance
IDs to production IDs (e.g. ``dyn:_val_test_NNNN`` →
``dyn:DYNML_A356_NNNN``), runs SHACL validation against the assembled
graph, and writes the resulting TTL plus all derived CSV / parquet
files under ``Config.SPECIMENS_DIR`` / ``Config.ELASTIC_DIR``. Triggers
:class:`ConsensusRunner` to refresh the material's consensus parameter
card if the test passes the trust gate.

The page is a two-pane split: a scrollable review column on the left
and a read-only TTL preview of the assembled graph on the right
(same shape as the calibration browse / export panes).

Identification section is a read-only mirror of the equipment page,
minus the specimen combo — the specimen comes from
``state.specimen_id`` and appears in the output path.  The assessment
is the Science Trust Card itself, rendered by the shared
:func:`render_trust_card` exactly as the results page renders it: DQV
fitness / diagnostic annotations plus every per-stage metric.  Nothing
restates it in summarised form — a roll-up can disagree with the
annotations it summarises.  The override checkbox below the card lets
the user force save through a failing trust gate (records
``dyn:isAssessmentOverridden``).

Phase 5f swaps the legacy per-page validation chain for a single
write-time :class:`InputContract` SHACL gate.

Ontology Terms
--------------
- ``dyn:SHPBCompression`` — root instance written
- ``dyn:hasIncidentDetectionParams`` /
  ``dyn:hasTransmittedDetectionParams`` /
  ``dyn:hasReflectedDetectionParams`` — three named link properties
  (reflected only for material tests)
- ``dyn:GaugeCalibrationCertificate`` — generated for elastic tests
  and linked via ``dyn:hasCalibrationCertificate``
- ``dyn:isAssessmentOverridden`` — flag set when the user forces a
  save through a failing trust card
- ``dyn:hasMeasuredWaveSpeed`` — recomputed from the raw signals for
  elastic tests at export time, replacing the equipment-page value
- ``dyn:hasPulseRiseTime`` — same recompute pattern, from the incident
  pulse; any prior value is replaced at export time
- ``dc:source`` / ``prov:wasGeneratedBy`` — stamped on both recomputed
  QuantityValue nodes: ``"Computed"`` and the test URI.  The five
  equipment-page pulse values arrive stamped with
  ``dyn:_val_equipment``, which :meth:`ExportPage._rename_instance_ids`
  rewrites to the test URI along with the subject

Related Modules
---------------
- :mod:`dynamat.gui.widgets.analysis.shared.components.trust_card_panel`
  — supplies :func:`render_trust_card` and the two ontology loaders
  shared with the results page
- :mod:`dynamat.mechanical.shpb.io.csv_data_handler` — supplies
  :class:`CSVDataHandler` for raw / processed CSV output
- :mod:`dynamat.gui.parsers.rdf_core` — supplies the BNode + URI
  helpers
- :mod:`dynamat.ontology.consensus.consensus_runner` — refreshes
  the material's consensus parameter card after a successful save
- :mod:`dynamat.ontology.input_contract` — Phase
  5f write-time SHACL gate (not yet wired)
"""

import logging
import os
import shutil
from pathlib import Path
from typing import Optional
from datetime import datetime, date

from PyQt6.QtWidgets import (
    QVBoxLayout, QHBoxLayout, QLabel,
    QGroupBox, QGridLayout, QLineEdit, QFormLayout,
    QCheckBox, QScrollArea, QWidget, QFrame,
    QMessageBox, QPlainTextEdit, QPushButton,
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, XSD

from .base_page import BaseSHPBPage
from .....parsers import rdf_core
from .....sync_ui import push_saved_paths
from ......mechanical.shpb.io.csv_data_handler import CSVDataHandler
from ......config import config
from .....builders.customizable_form_builder import CustomizableFormBuilder
from ...shared.components import (
    load_metric_tooltips,
    load_stage_names,
    render_trust_card,
)
from dynamat.ontology.core.namespace_manager import NamespaceManager
from dynamat.ontology.input_contract import InputContract, augment_with_external_types
from ..constants import COMPUTED_SOURCE, DYN_NS

logger = logging.getLogger(__name__)
SHPB_COMPRESSION_URI = f"{DYN_NS}SHPBCompression"

# Identification properties dropped from the read-only mirror. The
# specimen is carried by state.specimen_id (shown under Key Results and
# in the output path); the ontology form rendered it as a combo box over
# every specimen in the catalog, which could not be kept in sync with
# the wizard's selection.
_SUPPRESSED_ID_PROPERTIES = (f"{DYN_NS}performedOn",)

# Left / right split of the export page: review column vs TTL preview.
_SPLITTER_SIZES = [620, 480]

# Height floor for the two panes.  QWizard sizes a page to its
# sizeHint; scroll areas and text edits report tiny hints, so without
# this the export page renders at roughly half the height of the
# plot-bearing pages (whose plot widgets carry their own minimums).
# 690 puts the page at ~738 px, matching the results / alignment pages
# so the wizard does not resize between the last three steps.
_MIN_CONTENT_HEIGHT = 690


def _validation_scope(graph: Graph) -> set[str]:
    """Subjects of *graph* the export owns: those with any non-``rdf:type`` triple.

    A subject whose only predicate is ``rdf:type`` is a type hint the
    export adds for ``sh:class`` (the gauges on a calibration
    certificate, ``dyn:Metric_TC``) and strips before writing. It is not
    a record this export creates, so it stays out of the SHACL scope:
    in scope, a catalog ``dyn:StrainGauge`` would trip
    ``dyn:ProvenanceStampRequiredShape``'s creation-stamp rule (review finding
    H8).

    Parameters
    ----------
    graph : rdflib.Graph
        The merged, renamed export graph.

    Returns
    -------
    set of str
        ``str`` of each owned subject (URIs and blank nodes).
    """
    return {
        str(s) for s in set(graph.subjects())
        if set(graph.predicates(s)) - {RDF.type}
    }


class ExportPage(BaseSHPBPage):
    # KG-bridge slot declarations. Reads everything from prior pages —
    # listed below as the contract the page assembles into the final TTL.
    # Provides the override flag plus (for elastic) the calibration cert link.
    REQUIRES: tuple[str, ...] = (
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
    )
    PROVIDES: tuple[str, ...] = (
        "dyn:isAssessmentOverridden",
        "dyn:hasCalibrationCertificate",
        "dyn:hasMeasuredWaveSpeed",
        "dyn:hasPulseRiseTime",
    )

    """Export page for SHPB analysis.

    Two-pane split (mirrors the calibration browse / export panes):

    * **Left — review column** (scrollable)

      1. Test Identification   – ontology-driven, read-only, specimen
                                 combo suppressed (see
                                 ``_SUPPRESSED_ID_PROPERTIES``)
      2. Science Trust Card    – shared :func:`render_trust_card`
                                 output and the page's only assessment
                                 display: critical banner, stages
                                 line, fitness / diagnostic chips, one
                                 group per evaluation stage
      3. Assessment Override   – checkbox + reason
      4. Output                – destination file path

    * **Right — TTL preview**: read-only Turtle rendering of the merged
      page graphs after production-ID renaming, refreshed on page entry
      and by an explicit button.
    """

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)

        self.setTitle("Export Test")
        self.setSubTitle("Review and save the SHPB test results.")

        self.id_form_widget: Optional[QWidget] = None
        self._form_builder: Optional[CustomizableFormBuilder] = None
        self._trust_card_layout: Optional[QVBoxLayout] = None
        self._stage_names = load_stage_names(self.ontology_manager.graph)
        self._metric_tooltips = load_metric_tooltips(self.ontology_manager.graph)

    def _setup_ui(self) -> None:
        """Build the review / TTL-preview split."""
        layout = self._create_base_layout()

        self._form_builder = CustomizableFormBuilder(self.ontology_manager)

        splitter, review_layout, preview_layout = self._create_splitter_layout(
            _SPLITTER_SIZES
        )
        self._build_review_pane(review_layout)
        self._build_preview_pane(preview_layout)
        # QWizard sizes a page to its sizeHint, and neither a scroll
        # area nor a text edit reports a useful one — without a floor
        # the page renders at ~half the height of the plot-bearing
        # pages, whose plot widgets carry their own minimums.
        splitter.setMinimumHeight(_MIN_CONTENT_HEIGHT)
        layout.addWidget(splitter)

        self._add_status_area()

    def _build_review_pane(self, pane_layout: QVBoxLayout) -> None:
        """Populate the left pane: identification, trust card, override, output."""
        pane_layout.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setSpacing(8)

        # ── 1. Test Identification (ontology-driven, read-only) ───────────────
        id_section = self._create_group_box("Test Identification")
        id_section_layout = QVBoxLayout(id_section)
        id_section_layout.setContentsMargins(4, 4, 4, 4)

        try:
            self.id_form_widget = self._form_builder.build_form(
                SHPB_COMPRESSION_URI,
                parent=id_section,
                include_groups={"Identification"},
                use_scroll_area=False,
            )
            self._drop_suppressed_id_fields()
            id_section_layout.addWidget(self.id_form_widget)
        except Exception as e:
            self.logger.error(f"Failed to build identification form: {e}", exc_info=True)
            id_section_layout.addWidget(QLabel(f"Error: {e}"))

        content_layout.addWidget(id_section)

        # ── 2. Science Trust Card (the assessment) ───────────────────────────
        # Sole assessment display: critical banner, stages line, fitness
        # and diagnostic chips, then one group per evaluation stage.
        # Anything above it would restate what the card already says.
        trust_group = self._create_group_box("Science Trust Card")
        self._trust_card_layout = QVBoxLayout(trust_group)
        self._trust_card_layout.setContentsMargins(4, 4, 4, 4)
        self._trust_card_layout.setSpacing(4)
        content_layout.addWidget(trust_group)

        # ── 3. Override ──────────────────────────────────────────────────────
        override_group = self._create_group_box("Assessment Override")
        override_layout = QVBoxLayout(override_group)
        override_layout.setContentsMargins(4, 4, 4, 4)
        override_layout.setSpacing(6)

        # Override checkbox (always visible)
        self.override_check = QCheckBox("Override Fitness Assessment")
        self.override_check.stateChanged.connect(self._on_override_changed)
        override_layout.addWidget(self.override_check)

        # Override notes — plain text field, hidden by default
        self._override_notes_label = QLabel("Override Reason:")
        self._override_notes_label.setVisible(False)
        override_layout.addWidget(self._override_notes_label)

        self._override_notes = QLineEdit()
        self._override_notes.setPlaceholderText(
            "Describe why the auto-assessment is being overridden..."
        )
        self._override_notes.setVisible(False)
        override_layout.addWidget(self._override_notes)

        content_layout.addWidget(override_group)

        # ── 4. Output ────────────────────────────────────────────────────────
        output_group = self._create_group_box("Output")
        output_layout = QGridLayout(output_group)

        output_layout.addWidget(QLabel("Output File:"), 0, 0)
        self.output_label = QLabel("--")
        self.output_label.setWordWrap(True)
        self.output_label.setStyleSheet("color: gray;")
        output_layout.addWidget(self.output_label, 0, 1)

        content_layout.addWidget(output_group)
        content_layout.addStretch()

        scroll.setWidget(content)
        pane_layout.addWidget(scroll)

    def _build_preview_pane(self, pane_layout: QVBoxLayout) -> None:
        """Populate the right pane: TTL preview of the merged page graphs."""
        pane_layout.setContentsMargins(0, 0, 0, 0)

        header = QHBoxLayout()
        title = QLabel("TTL Preview")
        title_font = QFont()
        title_font.setBold(True)
        title.setFont(title_font)
        header.addWidget(title)
        header.addStretch()

        self._refresh_preview_btn = QPushButton("Refresh")
        self._refresh_preview_btn.clicked.connect(self._refresh_ttl_preview)
        header.addWidget(self._refresh_preview_btn)
        pane_layout.addLayout(header)

        self._ttl_preview = QPlainTextEdit()
        self._ttl_preview.setReadOnly(True)
        mono = QFont("Consolas")
        mono.setStyleHint(QFont.StyleHint.TypeWriter)
        self._ttl_preview.setFont(mono)
        self._ttl_preview.setPlaceholderText(
            "The assembled test graph appears here."
        )
        pane_layout.addWidget(self._ttl_preview, stretch=1)

        note = QLabel(
            "Preview of the merged page graphs after production-ID renaming. "
            "File metadata (CSV / parquet paths, sizes), provenance stamps, "
            "measured pulse properties, and the calibration certificate are "
            "added at export time and are not shown here."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: gray;")
        pane_layout.addWidget(note)

    def _drop_suppressed_id_fields(self) -> None:
        """Remove ``_SUPPRESSED_ID_PROPERTIES`` rows from the identification form.

        The form builder filters by ``gui:hasFormGroup`` only, so a
        single unwanted property has to be pulled out after the build.
        Each field's label and widget live in one ``QFormLayout`` row,
        which is dropped whole; the field is also removed from
        ``form_fields`` so ``set_form_data`` never targets it.
        """
        if not self.id_form_widget:
            return
        fields = self.id_form_widget.form_fields
        for uri in _SUPPRESSED_ID_PROPERTIES:
            field_info = fields.pop(uri, None)
            if field_info is None:
                continue
            widget = field_info.widget
            parent = widget.parentWidget()
            row_layout = parent.layout() if parent is not None else None
            if isinstance(row_layout, QFormLayout):
                row_layout.removeRow(widget)
            else:
                # Unexpected layout class — hide both halves so the
                # stale combo can never be read or edited.
                widget.setVisible(False)
                label = getattr(field_info, "label_widget", None)
                if label is not None:
                    label.setVisible(False)

    # ── Initialization ────────────────────────────────────────────────────────

    def initializePage(self) -> None:
        """Initialize page when it becomes current."""
        super().initializePage()

        # Clear stale visual state from any previous analysis run
        self._clear_display()

        # Populate identification form from equipment state (read-only)
        if self.id_form_widget and self.state.equipment_form_data:
            self._form_builder.set_form_data(self.id_form_widget, self.state.equipment_form_data)
        self._make_id_form_readonly()

        # Display fitness/diagnostic annotations from Science Trust Card
        self._display_fitness_assessment()

        # Always start with override unchecked and notes hidden
        self.override_check.blockSignals(True)
        self.override_check.setChecked(False)
        self.override_check.blockSignals(False)
        self._override_notes_label.setVisible(False)
        self._override_notes.setVisible(False)
        self._override_notes.clear()

        # Restore from previous export
        if getattr(self.state, '_loaded_from_previous', False) and self.state.export_form_data:
            override_reason = self.state.export_form_data.get(
                f"{DYN_NS}hasOverrideReason", ""
            )
            was_overridden = self.state.export_form_data.get(
                f"{DYN_NS}isAssessmentOverridden", False
            )
            if was_overridden:
                self.override_check.blockSignals(True)
                self.override_check.setChecked(True)
                self.override_check.blockSignals(False)
                self._override_notes_label.setVisible(True)
                self._override_notes.setVisible(True)
                if override_reason:
                    self._override_notes.setText(str(override_reason))

        # Update output path and the TTL preview of the assembled graph
        self._update_output_path()
        self._refresh_ttl_preview()

    # ── Validation / Export ───────────────────────────────────────────────────

    def validatePage(self) -> bool:
        """Validate and export test."""
        self.state.export_form_data = self._collect_export_form_data()

        # Record the export page's RDF contribution; SHACL gating runs
        # on the merged final graph inside _export_test (write-time gate).
        page_graph = self._build_page_graph()
        if page_graph is not None:
            self._record_page_graph(page_graph, page_key="export")

        return self._export_test()

    # ── Page graph ────────────────────────────────────────────────────────────

    def _collect_export_form_data(self) -> dict:
        """Read the override checkbox + reason into the export form dict.

        Returns
        -------
        dict
            ``dyn:isAssessmentOverridden`` always;
            ``dyn:hasOverrideReason`` only when the box is checked.
        """
        export_data = {}
        is_overriding = self.override_check.isChecked()
        export_data[f"{DYN_NS}isAssessmentOverridden"] = is_overriding
        if is_overriding:
            export_data[f"{DYN_NS}hasOverrideReason"] = self._override_notes.text().strip()
        return export_data

    def _build_page_graph(self, export_data: Optional[dict] = None) -> Optional[Graph]:
        """Build graph with export metadata, ScienceTrustCard, and sub-instance links.

        Parameters
        ----------
        export_data : dict or None, optional
            Export-page form values to serialize.  Defaults to
            ``state.export_form_data`` (the committed value written by
            :meth:`validatePage`); the TTL preview passes the live
            widget values instead so the pane reflects an unsaved
            override.
        """
        try:
            DYN = Namespace(DYN_NS)
            writer = self._instance_writer
            ns = writer.ns_manager
            graph = Graph()
            rdf_core.setup_namespaces(graph, ns)

            test_node = rdf_core.create_instance_uri("_val_equipment", ns)

            # Add export metadata
            if export_data is None:
                export_data = self.state.export_form_data
            if export_data:
                for uri, value in export_data.items():
                    if value is None or value == "":
                        continue
                    prop_ref = rdf_core.resolve_uri(uri, ns)
                    if isinstance(value, list):
                        for item in value:
                            if item is not None and item != "":
                                rdf_value = rdf_core.convert_to_rdf_value(item, ns)
                                graph.add((test_node, prop_ref, rdf_value))
                    else:
                        rdf_value = rdf_core.convert_to_rdf_value(value, ns)
                        graph.add((test_node, prop_ref, rdf_value))

            # Add timestamp
            graph.add((test_node, DYN.hasAnalysisTimestamp,
                        rdf_core.convert_to_rdf_value(datetime.now().isoformat(), ns)))

            # Link to ScienceTrustCard (already built in results page graph —
            # do NOT rebuild here or the merge will produce duplicate BNodes)
            if self.state.metrics_form_data and "results" in self.state.page_graphs:
                card_ref = rdf_core.create_instance_uri("_val_trust_card", ns)
                graph.add((test_node, DYN.hasScienceTrustCard, card_ref))

            # Link to sub-instances
            sub_links = {
                "hasAlignmentParams": "_val_alignment",
                "hasSegmentationParams": "_val_segmentation",
            }
            for prop_name, inst_id in sub_links.items():
                page_key = {
                    "_val_alignment": "alignment",
                    "_val_segmentation": "segmentation",
                }.get(inst_id)
                if page_key and page_key in self.state.page_graphs:
                    target = rdf_core.create_instance_uri(inst_id, ns)
                    graph.add((test_node, DYN[prop_name], target))

            # Link detection params using typed properties
            if "pulse_detection" in self.state.page_graphs:
                DETECTION_PROPERTY_MAP = {
                    "incident": DYN.hasIncidentDetectionParams,
                    "transmitted": DYN.hasTransmittedDetectionParams,
                }
                if not self.state.is_elastic:
                    DETECTION_PROPERTY_MAP["reflected"] = DYN.hasReflectedDetectionParams
                for pulse_type, prop in DETECTION_PROPERTY_MAP.items():
                    target = rdf_core.create_instance_uri(f"_val_{pulse_type}_detection", ns)
                    graph.add((test_node, prop, target))

            # Link ALL DataSeries
            for uri in self.state.raw_series_uris.values():
                graph.add((test_node, DYN.hasDataSeries, URIRef(uri)))
            for uri in self.state.windowed_series_uris.values():
                graph.add((test_node, DYN.hasDataSeries, URIRef(uri)))
            for uri in self.state.processed_series_uris.values():
                graph.add((test_node, DYN.hasDataSeries, URIRef(uri)))

            # Link AnalysisFiles
            if "raw_data" in self.state.page_graphs:
                raw_graph = self.state.page_graphs["raw_data"]
                for s in raw_graph.subjects(RDF.type, DYN.AnalysisFile):
                    graph.add((test_node, DYN.hasAnalysisFile, s))
            if self.state.processed_file_uri:
                graph.add((test_node, DYN.hasAnalysisFile,
                           URIRef(self.state.processed_file_uri)))

            return graph

        except Exception as e:
            self.logger.error(f"Failed to build validation graph: {e}")
            return None

    # ── Instance ID renaming ──────────────────────────────────────────────────

    def _rename_instance_ids(self, graph: Graph, test_id: str) -> Graph:
        """Rename validation-time instance IDs to production IDs.

        Raw series URIs are read from ``state.raw_series_uris`` because
        the raw-data page runs before the equipment page and may use a
        ``_val`` fallback prefix instead of the final test ID.
        """
        DYN = Namespace(DYN_NS)
        test_id_clean = test_id.replace('-', '_')

        replacements = {
            str(DYN["_val_equipment"]): str(DYN[test_id_clean]),
            str(DYN["_val_alignment"]): str(DYN[f"{test_id_clean}_alignment"]),
            str(DYN["_val_trust_card"]): str(DYN[f"{test_id_clean}_trust_card"]),
            str(DYN["_val_segmentation"]): str(DYN[f"{test_id_clean}_segmentation"]),
            str(DYN["_val_incident_daq"]): str(DYN[f"{test_id_clean}_incident_daq"]),
            str(DYN["_val_transmitted_daq"]): str(DYN[f"{test_id_clean}_transmitted_daq"]),
        }
        # Detection instance IDs (skip reflected for elastic tests)
        active_pulse_types = (
            ["incident", "transmitted"]
            if self.state.is_elastic
            else ["incident", "transmitted", "reflected"]
        )
        for pulse_type in active_pulse_types:
            replacements[str(DYN[f"_val_{pulse_type}_detection"])] = str(
                DYN[f"{test_id_clean}_{pulse_type}_detect"]
            )

        # Raw series URIs — use actual stored URIs (may have _val prefix
        # because raw_data page runs before equipment page sets test_id)
        for key in ('time', 'incident', 'transmitted'):
            old_uri = self.state.raw_series_uris.get(key)
            if old_uri:
                replacements[old_uri] = str(DYN[f"{test_id_clean}_{key}"])

        # Raw CSV URI — derive from same prefix as raw series
        # (raw_data page uses f"{test_id}_raw_csv" with same test_id)
        sample_uri = next(iter(self.state.raw_series_uris.values()), None)
        if sample_uri:
            # Extract prefix: "https://...#_val_time" → "https://...#_val"
            # by stripping the last "_key" segment
            prefix = sample_uri.rsplit('_', 1)[0]
            old_raw_csv = f"{prefix}_raw_csv"
            replacements[old_raw_csv] = str(DYN[f"{test_id_clean}_raw_csv"])

        # Windowed + processed series URIs — use actual stored URIs
        for key, uri in self.state.windowed_series_uris.items():
            replacements[uri] = str(DYN[f"{test_id_clean}_{key}"])

        for key, uri in self.state.processed_series_uris.items():
            replacements[uri] = str(DYN[f"{test_id_clean}_{key}"])

        # Processed CSV URI — use actual stored URI
        if self.state.processed_file_uri:
            replacements[self.state.processed_file_uri] = str(
                DYN[f"{test_id_clean}_processed_csv"]
            )

        final = Graph()
        rdf_core.setup_namespaces(final, self._instance_writer.ns_manager)

        for s, p, o in graph:
            # Only rename URIRef subjects that are in the replacements map.
            # BNode subjects (e.g. qudt:QuantityValue blank nodes) must be
            # preserved as BNodes — converting them to URIRefs would
            # disconnect the blank node object references from their
            # sub-triples and produce bare, invalid qudt:QuantityValue nodes.
            if isinstance(s, URIRef):
                new_s = URIRef(replacements.get(str(s), str(s)))
            else:
                new_s = s  # preserve BNodes as-is
            new_o = URIRef(replacements[str(o)]) if isinstance(o, URIRef) and str(o) in replacements else o
            final.add((new_s, p, new_o))

        return final

    # ── TTL preview ───────────────────────────────────────────────────────────

    def _build_preview_graph(self) -> Graph:
        """Merge every page graph and rename to production IDs, without writing.

        Same merge → rename sequence :meth:`_export_test` runs, minus
        every side effect (no staging dir, no CSV / parquet write, no
        SHACL pass, no provenance stamps).  What the pane shows is the
        graph the pages have produced so far; the export step adds the
        file-metadata, provenance, and measured-property triples on top.

        Returns
        -------
        rdflib.Graph
            Merged graph, renamed when a test ID is available.
        """
        ns = self._instance_writer.ns_manager
        merged = Graph()
        rdf_core.setup_namespaces(merged, ns)
        for page_graph in self.state.page_graphs.values():
            for triple in page_graph:
                merged.add(triple)

        # The export page's own contribution is only recorded at
        # validatePage time, so build it live from the current widgets.
        page_graph = self._build_page_graph(self._collect_export_form_data())
        if page_graph is not None:
            for triple in page_graph:
                merged.add(triple)

        test_id = self.state.test_id
        if not test_id:
            return merged
        return self._rename_instance_ids(merged, test_id)

    def _refresh_ttl_preview(self) -> None:
        """Re-render the TTL preview pane from the current page graphs."""
        if not hasattr(self, "_ttl_preview"):
            return
        if not self.state.page_graphs:
            self._ttl_preview.setPlainText(
                "# No page contributions yet — walk the wizard pages first."
            )
            return
        try:
            graph = self._build_preview_graph()
            self._ttl_preview.setPlainText(graph.serialize(format="turtle"))
        except Exception as e:
            self.logger.warning(f"TTL preview render failed: {e}", exc_info=True)
            self._ttl_preview.setPlainText(f"# TTL preview failed: {e}")

    # ── Measured pulse properties ─────────────────────────────────────────────

    def _add_measured_pulse_properties(
        self, final: Graph, test_node: URIRef, ns: NamespaceManager,
    ) -> None:
        """Recompute the two raw-signal pulse properties and attach them to the test.

        ``dyn:hasPulseRiseTime`` (every test, from the DSI metric's
        ``rise_time_s`` context) and ``dyn:hasMeasuredWaveSpeed`` (elastic
        tests only, from the raw incident / transmitted signals) replace
        any value already on *test_node*.  Both QuantityValue nodes carry
        ``dc:source`` :data:`COMPUTED_SOURCE` and ``prov:wasGeneratedBy``
        *test_node*: the operator never types them.

        Parameters
        ----------
        final : rdflib.Graph
            The merged, renamed export graph; modified in place.
        test_node : rdflib.URIRef
            Production URI of the test (already renamed from
            ``dyn:_val_equipment``).
        ns : NamespaceManager
            Namespace registry for QV unit / kind resolution.

        Notes
        -----
        A wave-speed failure is logged at WARNING and skipped, so a
        missing gauge distance or raw signal never blocks the export.
        """
        DYN = Namespace(DYN_NS)
        activity = str(test_node)

        # Rise time — incident pulse, 10%-85% (from DSI metric context)
        if self.state.has_metrics():
            dsi_metric = self.state.get_metric('DSI')
            if dsi_metric and not dsi_metric.skipped and dsi_metric.context:
                rise_time_s = dsi_metric.context.get('rise_time_s')
                if rise_time_s is not None and rise_time_s > 0:
                    rise_time_us = rise_time_s * 1e6  # s -> us
                    # Uncertainty: sampling interval as time resolution
                    dt_s = (self.state.sampling_interval or 0) * 1e-6  # us -> s
                    rise_unc_us = dt_s * 1e6 if dt_s > 0 else 0.0

                    qv_dict = {
                        'value': rise_time_us,
                        'unit': 'unit:MicroSEC',
                        'quantity_kind': 'qkdv:Time',
                        'source': COMPUTED_SOURCE,
                        'activity': activity,
                    }
                    if rise_unc_us > 0:
                        qv_dict['uncertainty'] = rise_unc_us

                    rt_bnode = rdf_core.create_quantity_value(
                        final, qv_dict,
                        property_uri=f"{DYN_NS}hasPulseRiseTime",
                        ontology_graph=self.ontology_manager.graph,
                        ns_manager=ns,
                    )
                    # Drop any prior hasPulseRiseTime triple before
                    # re-asserting; export-time computation is the
                    # authoritative source for this measured property.
                    final.remove((test_node, DYN.hasPulseRiseTime, None))
                    final.add((test_node, DYN.hasPulseRiseTime, rt_bnode))

                    self.logger.info(
                        f"Added hasPulseRiseTime: {rise_time_us:.2f} "
                        f"+/- {rise_unc_us:.2f} us"
                    )

        # Measured wave speed — elastic tests only (raw signal timing)
        if self.state.is_elastic:
            try:
                from dynamat.mechanical.shpb.core.pulse_characteristics import (
                    calculate_measured_wave_speed,
                )

                inc_props = (self.state.equipment_properties or {}).get(
                    'incident_gauge', {})
                trs_props = (self.state.equipment_properties or {}).get(
                    'transmission_gauge', {})

                d_inc_mm = inc_props.get('distance_from_specimen')
                d_trs_mm = trs_props.get('distance_from_specimen')
                raw_inc = self.state.get_raw_signal('incident')
                raw_trs = self.state.get_raw_signal('transmitted')
                dt_us = self.state.sampling_interval  # microseconds

                if (d_inc_mm and d_trs_mm and raw_inc is not None
                        and raw_trs is not None and dt_us):
                    import numpy as np
                    # Build time array in seconds from raw signal length
                    dt_s = dt_us * 1e-6
                    n_pts = len(raw_inc)
                    time_s = np.arange(n_pts) * dt_s

                    # Gauge distance uncertainties (mm -> m)
                    inc_uncs = inc_props.get('uncertainties', {})
                    trs_uncs = trs_props.get('uncertainties', {})
                    d_inc_unc_m = inc_uncs.get('distance_unc', 0.5e-3)
                    d_trs_unc_m = trs_uncs.get('distance_unc', 0.5e-3)

                    c, c_unc = calculate_measured_wave_speed(
                        raw_incident=raw_inc,
                        raw_transmitted=raw_trs,
                        time=time_s,
                        d_incident=d_inc_mm * 1e-3,       # mm -> m
                        d_transmitted=d_trs_mm * 1e-3,     # mm -> m
                        sampling_interval=dt_s,
                        d_incident_unc=d_inc_unc_m,
                        d_transmitted_unc=d_trs_unc_m,
                    )

                    ws_bnode = rdf_core.create_quantity_value(
                        final,
                        {
                            'value': c,
                            'unit': 'unit:M-PER-SEC',
                            'quantity_kind': 'qkdv:Velocity',
                            'uncertainty': c_unc,
                            'source': COMPUTED_SOURCE,
                            'activity': activity,
                        },
                        property_uri=f"{DYN_NS}hasMeasuredWaveSpeed",
                        ontology_graph=self.ontology_manager.graph,
                        ns_manager=ns,
                    )
                    # Same defense as hasPulseRiseTime — strip prior
                    # values so the freshly-computed wave speed wins.
                    final.remove((test_node, DYN.hasMeasuredWaveSpeed, None))
                    final.add((test_node, DYN.hasMeasuredWaveSpeed, ws_bnode))

                    self.logger.info(
                        f"Added hasMeasuredWaveSpeed: {c:.1f} "
                        f"+/- {c_unc:.1f} m/s"
                    )
            except Exception as e:
                self.logger.warning(f"Wave speed measurement skipped: {e}")

    # ── Export ────────────────────────────────────────────────────────────────

    def _export_test(self) -> bool:
        """Stage all writes under ``save_dir/.staging/``, SHACL-validate, then promote.

        Mirrors the calibration export page's prepare → validate →
        finalize split (analysis/strength_model_calibration/pages/
        export_page.py).  Raw CSV, processed CSV, parquet, and the
        merged TTL all land in a staging directory first; SHACL runs
        on the in-memory final graph; on conformance the staged tree
        is moved into the real ``save_dir``; on failure the staging
        tree is cleaned out so a SHACL-failing run leaves zero
        orphan files on disk.

        Relative paths in the TTL (``dyn:hasFilePath`` triples) are
        computed against the staging dir so they read as ``raw/x.csv``
        / ``processed/x.csv`` / etc. — those relative paths remain
        valid after the staged tree is grafted onto ``save_dir``,
        without needing a second TTL rewrite pass.

        With no active user (``get_current_user()`` empty) the export
        is refused with a "No Active User" warning before anything is
        written.  The test is stamped ``dyn:hasUser`` and, when new,
        ``dyn:hasCreatedBy`` / ``dyn:hasCreatedDate``.  It is an edit,
        keeping the stored creation stamps and adding
        ``dyn:hasModifiedBy`` / ``dyn:hasModifiedDate``, only when it was
        loaded through "Load Previous Test" (``state.loaded_test_ttl``)
        and is written back to that file; a fresh analysis that
        overwrites an existing test file gets fresh creation stamps, and
        an unreadable stored TTL falls back to them too.

        Deferred (calibration parity, follow-up session):
            - Explicit "Export" button replacing the Finish-triggered
              path so the page can stay open after validation and host
              the embedded artefact / SHACL / TTL Preview tabs.
            - Background :class:`ValidationWorker` so SHACL runs off
              the GUI thread (smaller win here — SHPB graphs are
              ~5-10× smaller than calibration ensembles).
            - "View / Copy Violations…" persistent button that
              re-opens the cached results dialog.  The pop-up below
              still fires once on the failure / warnings path; what
              the follow-up adds is the ability to re-open it any
              time after the fact.
        """
        self.show_progress()
        self.set_status("Exporting test...")

        staging_dir: Optional[Path] = None
        promoted = False
        try:
            writer = self._instance_writer
            test_id = self.state.test_id
            if not test_id:
                raise ValueError("No test ID available")

            # Provenance needs an operator: the test carries dyn:hasUser
            # and dyn:hasCreatedBy (or hasModifiedBy), which the SHACL
            # stamp shapes require.  Refuse before anything is written
            # (an elastic save_dir is created just below), as
            # SpecimenFormWidget.save_specimen and
            # IndividualManagerWidget.save_individual do, instead of
            # letting the gate reject a record with missing stamps.
            current_user = self.get_current_user()
            if not current_user:
                self.show_warning(
                    "No Active User",
                    "Please select an active user before exporting.\n\n"
                    "Every test records its operator (dyn:hasUser) and who "
                    "created it (dyn:hasCreatedBy) or last modified it "
                    "(dyn:hasModifiedBy).  The active user is set from the "
                    "action panel in the main window.",
                )
                self.set_status("Export blocked: active user required", is_error=True)
                return False

            ns = writer.ns_manager
            # Merge all page graphs
            merged = Graph()
            rdf_core.setup_namespaces(merged, ns)
            for key, page_graph in self.state.page_graphs.items():
                for triple in page_graph:
                    merged.add(triple)

            # Rename _val_ prefixed URIs to production test ID
            final = self._rename_instance_ids(merged, test_id)

            # Resolve save directory
            if self.state.is_elastic:
                test_id_clean = test_id.replace('-', '_')
                save_dir = config.ELASTIC_DIR / test_id_clean
                save_dir.mkdir(parents=True, exist_ok=True)
                specimen_id = None
            else:
                specimen_id = self.state.specimen_id
                if not specimen_id:
                    raise ValueError("No specimen ID available")
                # Resolved across both specimen roots — a test on an
                # export-controlled specimen saves into the restricted
                # bundle, never the syncable tree.
                save_dir = config.resolve_specimen_dir(specimen_id)
                if not save_dir.exists():
                    raise FileNotFoundError(f"Specimen directory not found: {save_dir}")

            # Stage every artefact under save_dir/.staging/.  The
            # validate-first / write-on-pass pattern: nothing in
            # save_dir gets touched until SHACL conforms.
            staging_dir = save_dir / ".staging"
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)
            staging_dir.mkdir(parents=True, exist_ok=True)

            # Save raw CSV
            raw_dir = staging_dir / "raw"
            raw_dir.mkdir(parents=True, exist_ok=True)

            raw_df = self.state.raw_df
            if raw_df is None:
                raise ValueError("Raw data not available")

            column_mapping = self.state.column_mapping
            rename_map = {source: target for target, source in column_mapping.items() if source}
            export_df = raw_df.rename(columns=rename_map)

            csv_handler = CSVDataHandler(export_df)
            csv_handler.validate_structure()

            test_id_clean = test_id.replace('-', '_')
            csv_path = raw_dir / f"{test_id_clean}_raw.csv"
            csv_handler.save_to_csv(csv_path)

            DYN = Namespace(DYN_NS)
            raw_file_id = f"{test_id_clean}_raw_csv"
            raw_file_node = rdf_core.create_instance_uri(raw_file_id, ns)
            # Path is relative to the staging dir, which equals the
            # final relative path under save_dir after promotion —
            # avoids a second TTL rewrite pass.
            raw_rel_path = csv_path.relative_to(staging_dir).as_posix()
            # Drop any provisional file-metadata triples (raw_data_page /
            # results_graph_builder write placeholder values into their page
            # graphs); _export_test is the authoritative source post-write.
            for _prop in (DYN.hasFilePath, DYN.hasFileName, DYN.hasFileSize, DYN.hasCreatedDate):
                final.remove((raw_file_node, _prop, None))
            final.add((raw_file_node, DYN.hasFilePath, rdf_core.convert_to_rdf_value(raw_rel_path, ns)))
            final.add((raw_file_node, DYN.hasFileName, rdf_core.convert_to_rdf_value(csv_path.name, ns)))
            final.add((raw_file_node, DYN.hasFileSize, rdf_core.convert_to_rdf_value(os.path.getsize(csv_path), ns)))
            final.add((raw_file_node, DYN.hasCreatedDate, rdf_core.convert_to_rdf_value(datetime.now().isoformat(), ns)))

            # Save processed CSV if results available
            if self.state.calculation_results:
                import pandas as pd
                processed_dir = staging_dir / "processed"
                processed_dir.mkdir(parents=True, exist_ok=True)
                processed_path = processed_dir / f"{test_id_clean}_processed.csv"
                # Exclude scalar uncertainty channels — they are constant
                # values already stored as qudt:relativeStandardUncertainty
                # on each DataSeries in the TTL, not per-point data.
                series_data = {
                    k: v for k, v in self.state.calculation_results.items()
                    if hasattr(v, '__len__')
                }
                pd.DataFrame(series_data).to_csv(
                    processed_path, index=False, float_format='%.6e'
                )

                processed_file_id = f"{test_id_clean}_processed_csv"
                processed_file_node = rdf_core.create_instance_uri(processed_file_id, ns)
                processed_rel_path = processed_path.relative_to(staging_dir).as_posix()
                # Same defense as raw_csv — drop provisional metadata first.
                for _prop in (
                    DYN.hasFilePath, DYN.hasFileName, DYN.hasFileSize,
                    DYN.hasColumnCount, DYN.hasCreatedDate,
                ):
                    final.remove((processed_file_node, _prop, None))
                final.add((processed_file_node, DYN.hasFilePath, rdf_core.convert_to_rdf_value(processed_rel_path, ns)))
                final.add((processed_file_node, DYN.hasFileName, rdf_core.convert_to_rdf_value(processed_path.name, ns)))
                final.add((processed_file_node, DYN.hasFileSize, rdf_core.convert_to_rdf_value(os.path.getsize(processed_path), ns)))
                final.add((processed_file_node, DYN.hasCreatedDate, rdf_core.convert_to_rdf_value(datetime.now().isoformat(), ns)))

                # ── Parquet twin (dual-write) ────────────────────────────────
                parquet_path = processed_dir / f"{test_id_clean}_processed.parquet"
                row_group_size = 10000
                df = pd.DataFrame(series_data)
                try:
                    df.to_parquet(
                        parquet_path,
                        engine="pyarrow",
                        compression="snappy",
                        row_group_size=row_group_size,
                        index=False,
                    )
                except ImportError:
                    self.logger.warning(
                        "pyarrow not installed — skipping Parquet export. "
                        "Install with: pip install pyarrow"
                    )
                    parquet_path = None

                if parquet_path and parquet_path.exists():
                    parquet_file_id = f"{test_id_clean}_processed_parquet"
                    parquet_file_node = rdf_core.create_instance_uri(parquet_file_id, ns)
                    parquet_rel_path = parquet_path.relative_to(staging_dir).as_posix()

                    # Same defense — strip any prior parquet metadata first.
                    for _prop in (
                        DYN.hasFilePath, DYN.hasFileName, DYN.hasFileFormat,
                        DYN.hasFileSize, DYN.hasDataPointCount, DYN.hasColumnCount,
                        DYN.hasCompression, DYN.hasRowGroupSize, DYN.hasCreatedDate,
                    ):
                        final.remove((parquet_file_node, _prop, None))

                    final.add((parquet_file_node, RDF.type, DYN.AnalysisFile))
                    final.add((parquet_file_node, DYN.hasFilePath, rdf_core.convert_to_rdf_value(parquet_rel_path, ns)))
                    final.add((parquet_file_node, DYN.hasFileName, rdf_core.convert_to_rdf_value(parquet_path.name, ns)))
                    final.add((parquet_file_node, DYN.hasFileFormat, rdf_core.convert_to_rdf_value("parquet", ns)))
                    final.add((parquet_file_node, DYN.hasFileSize, rdf_core.convert_to_rdf_value(os.path.getsize(parquet_path), ns)))
                    final.add((parquet_file_node, DYN.hasDataPointCount, rdf_core.convert_to_rdf_value(len(df), ns)))
                    final.add((parquet_file_node, DYN.hasColumnCount, rdf_core.convert_to_rdf_value(len(df.columns), ns)))
                    final.add((parquet_file_node, DYN.hasCompression, rdf_core.convert_to_rdf_value("snappy", ns)))
                    final.add((parquet_file_node, DYN.hasRowGroupSize, rdf_core.convert_to_rdf_value(row_group_size, ns)))
                    final.add((parquet_file_node, DYN.hasCreatedDate, rdf_core.convert_to_rdf_value(datetime.now().isoformat(), ns)))

                    # Link test → parquet AnalysisFile
                    test_node = rdf_core.create_instance_uri(test_id_clean, ns)
                    final.add((test_node, DYN.hasAnalysisFile, parquet_file_node))

                    # Link each DataSeries that references the CSV → also
                    # reference the parquet file, so the parquet inherits unit,
                    # uncertainty, and provenance through the DataSeries.
                    for series in final.subjects(DYN.hasDataFile, processed_file_node):
                        final.add((series, DYN.hasDataFile, parquet_file_node))

            # ── Measured pulse properties (all tests) ────────────────────────
            test_node = DYN[test_id_clean]
            self._add_measured_pulse_properties(final, test_node, ns)

            # ── Gauge Calibration Certificate (elastic tests only) ─────────
            if self.state.is_elastic and self.state.has_metrics():
                tc_metric = self.state.get_metric('TC')
                inc_gauge = self.state.gauge_mapping.get('incident')
                trs_gauge = self.state.gauge_mapping.get('transmitted')
                test_date = self.state.get_equipment_value('hasTestDate')

                if (tc_metric and not tc_metric.skipped
                        and inc_gauge and trs_gauge and test_date):
                    PROV = Namespace("http://www.w3.org/ns/prov#")
                    DQV_NS = Namespace("http://www.w3.org/ns/dqv#")

                    cert_id = f"CalCert_{test_id_clean}"
                    cert_uri = DYN[cert_id]
                    test_uri = DYN[test_id_clean]

                    # Certificate triples
                    final.add((cert_uri, RDF.type, DYN.GaugeCalibrationCertificate))
                    final.add((cert_uri, DYN.hasIncidentGauge, URIRef(inc_gauge)))
                    final.add((cert_uri, DYN.hasTransmissionGauge, URIRef(trs_gauge)))
                    final.add((cert_uri, PROV.wasGeneratedBy, test_uri))
                    final.add((cert_uri, PROV.generatedAtTime,
                               Literal(str(test_date), datatype=XSD.date)))

                    # TC quality measurement BNode
                    tc_bnode = BNode()
                    final.add((cert_uri, DQV_NS.hasQualityMeasurement, tc_bnode))
                    final.add((tc_bnode, DQV_NS.isMeasurementOf, DYN.Metric_TC))
                    final.add((tc_bnode, DQV_NS.value,
                               Literal(tc_metric.value, datatype=XSD.double)))

                    # Link test -> certificate
                    final.add((test_uri, DYN.hasCalibrationCertificate, cert_uri))

                    # rdf:type hints for SHACL sh:class validation
                    final.add((URIRef(inc_gauge), RDF.type, DYN.StrainGauge))
                    final.add((URIRef(trs_gauge), RDF.type, DYN.StrainGauge))
                    final.add((DYN.Metric_TC, RDF.type, DQV_NS.Metric))

                    self.logger.info(
                        f"Added GaugeCalibrationCertificate {cert_id} "
                        f"with TC={tc_metric.value:.4f}"
                    )

            # ── Operator + provenance stamps (single source of truth) ───────
            # Mirrors the specimen_form save flow: stamp dyn:hasUser
            # (the operator), dyn:hasCreatedBy / hasCreatedDate /
            # hasAppVersion on new TTLs, and preserve creation +
            # add hasModifiedBy / hasModifiedDate on existing TTLs.
            # Done HERE (post-merge, pre-SHACL) rather than in each
            # page graph because the cached equipment_page graph
            # snapshots get_current_user() at validatePage time,
            # which silently goes stale if the user selects the
            # operator after passing through the equipment page —
            # SHACL then fires the "Operator is missing"
            # (dyn:ActivityShape) violation even though a user is
            # selected at Finish.
            # Stamping at export time guarantees the action panel's
            # CURRENT user (read, and required, at the top) lands on
            # the test.
            target_ttl = save_dir / f"{test_id_clean}.ttl"
            # New-vs-edit comes from the wizard mode, not from the
            # file: only a test loaded through "Load Previous Test"
            # (TestTTLLoader records state.loaded_test_ttl) and written
            # back to that same file is an edit.  "Start New Analysis"
            # on a specimen that already has a test reuses its test ID,
            # so the file exists, but the record is new and must not
            # inherit the replaced test's creation stamps.
            loaded_ttl = self.state.loaded_test_ttl
            is_new_test = not (
                loaded_ttl is not None
                and Path(loaded_ttl).exists()
                and target_ttl.exists()
                and os.path.samefile(loaded_ttl, target_ttl)
            )
            now_iso = datetime.now().isoformat()

            # Drop any stale provenance triples coming from page
            # graphs (equipment_page injects hasUser; raw_data /
            # results may also write file metadata that overlaps).
            for _prop in (
                DYN.hasUser, DYN.hasCreatedBy, DYN.hasCreatedDate,
                DYN.hasModifiedBy, DYN.hasModifiedDate, DYN.hasAppVersion,
            ):
                final.remove((test_node, _prop, None))

            final.add((test_node, DYN.hasUser, URIRef(current_user)))

            final.add((
                test_node, DYN.hasAppVersion,
                Literal(config.VERSION, datatype=XSD.string),
            ))

            if is_new_test:
                final.add((test_node, DYN.hasCreatedBy, URIRef(current_user)))
                final.add((
                    test_node, DYN.hasCreatedDate,
                    Literal(now_iso, datatype=XSD.dateTime),
                ))
                self.logger.info(
                    f"Stamped creation provenance on new test "
                    f"{test_id_clean} (user={current_user})"
                )
            else:
                # Preserve original creation stamps; add modification.
                try:
                    existing = Graph()
                    existing.parse(str(target_ttl), format="turtle")
                    for _prop in (DYN.hasCreatedBy, DYN.hasCreatedDate):
                        for _, _, value in existing.triples(
                            (test_node, _prop, None),
                        ):
                            final.add((test_node, _prop, value))
                except Exception as exc:
                    self.logger.warning(
                        f"Could not load existing provenance from "
                        f"{target_ttl}: {exc}.  Falling back to fresh "
                        f"creation stamps."
                    )
                    final.add((test_node, DYN.hasCreatedBy, URIRef(current_user)))
                    final.add((
                        test_node, DYN.hasCreatedDate,
                        Literal(now_iso, datatype=XSD.dateTime),
                    ))

                # A test written before the stamps were required may
                # carry no creation stamps to preserve; credit the
                # current user and this export, as a new test would be.
                if (test_node, DYN.hasCreatedBy, None) not in final:
                    final.add((test_node, DYN.hasCreatedBy, URIRef(current_user)))
                if (test_node, DYN.hasCreatedDate, None) not in final:
                    final.add((
                        test_node, DYN.hasCreatedDate,
                        Literal(now_iso, datatype=XSD.dateTime),
                    ))

                final.add((test_node, DYN.hasModifiedBy, URIRef(current_user)))
                final.add((
                    test_node, DYN.hasModifiedDate,
                    Literal(now_iso, datatype=XSD.dateTime),
                ))
                self.logger.info(
                    f"Preserved creation + stamped modification on "
                    f"{test_id_clean} (user={current_user})"
                )

            # Diagnostic: dump every (subject, predicate) pair in `final`
            # carrying > 1 distinct object — the SHACL maxCount-1 violations
            # in the recent export block were caused by silent data-side
            # duplicates whose source was not statically traceable. With
            # this log line a single failed export reveals the second
            # writer for every property. Logged at INFO so it lands in the
            # standard run log; cheap because final is at most a few k
            # triples.
            from collections import defaultdict
            _by_sp: dict[tuple, set] = defaultdict(set)
            for s, p, o in final:
                _by_sp[(s, p)].add(o)
            _dups = [(s, p, vs) for (s, p), vs in _by_sp.items() if len(vs) > 1]
            if _dups:
                self.logger.info(
                    "[export-dup-scan] %d (subject, predicate) pairs in final "
                    "carry > 1 distinct object — these are the SHACL maxCount-1 "
                    "candidates. Subjects/predicates listed below; values trimmed.",
                    len(_dups),
                )
                for s, p, vs in _dups:
                    # Only show local names + value count; full URIs are noisy.
                    s_local = str(s).rsplit('#', 1)[-1].rsplit('/', 1)[-1]
                    p_local = str(p).rsplit('#', 1)[-1].rsplit('/', 1)[-1]
                    self.logger.info(
                        "[export-dup-scan]   %s -> %s   (%d values)",
                        s_local, p_local, len(vs),
                    )

            # Final SHACL validation — partial-graph scope.
            #
            # Single write-time SHACL gate (InputContract).  Validates
            # ONLY the partial graph SHPB writes, not the full
            # ontology + data merge.  The naive `validate_graph(final)`
            # call merged thousands of catalog individuals into the
            # validation target as focus nodes — they were filtered out
            # afterwards by scope_to_data, but SHACL still walked every
            # one of them, taking ~10 min on a real specimen export.
            #
            # Pattern: augment_with_external_types() injects only
            # rdf:type stubs for catalog URIs referenced from `final`,
            # then `merge_ontology=False` tells the contract to skip
            # the full merge.  Same coverage for sh:class constraints,
            # validation target stays small.  Mirrors the calibration
            # export page's per-file augmentation path.
            #
            # Scope: the subjects this export owns; the bare rdf:type
            # hints added above for sh:class stay out (_validation_scope).
            contract = InputContract.from_ontology_manager(self.ontology_manager)
            original_subjects = _validation_scope(final)
            augmented = augment_with_external_types(
                final, self.ontology_manager.graph,
            )
            report = contract.validate_graph(
                augmented,
                merge_ontology=False,
                scope_subjects=original_subjects,
            )

            if not report.conforms:
                from dynamat.gui.widgets.validation_results_dialog import ValidationResultsDialog
                dialog = ValidationResultsDialog(
                    report.to_validation_result(), parent=self
                )
                dialog.exec()
                return False

            # Strip bare rdf:type declarations (validation artifacts).
            # Subjects whose only predicate is rdf:type were added solely to
            # satisfy SHACL sh:class constraints and carry no user data.
            for s, o in list(final.subject_objects(RDF.type)):
                other_preds = set(final.predicates(s)) - {RDF.type}
                if not other_preds:
                    final.remove((s, RDF.type, o))

            # Serialize TTL into the staging dir, then promote the
            # entire staged tree into save_dir as the single
            # write-on-pass commit.  Mirrors the calibration page's
            # prepare→finalize split (commit 0fb43e5 pattern).
            staged_ttl_path = staging_dir / f"{test_id_clean}.ttl"
            rdf_core.save_graph(final, staged_ttl_path)

            output_path = save_dir / f"{test_id_clean}.ttl"
            self._promote_staging(staging_dir, save_dir)
            promoted = True

            # Link test to specimen (skip for elastic tests).  Touches
            # the sibling specimen TTL — runs only after the staged
            # tree is grafted onto save_dir so a SHACL-failing run
            # never mutates the specimen's hasSHPBCompressionTest list.
            if not self.state.is_elastic:
                self._link_test_to_specimen(save_dir, test_id_clean)

            self.state.exported_file_path = str(output_path)
            self.set_status(f"Exported successfully: {output_path}")
            self.logger.info(f"Test exported to {output_path}")

            # ── Consensus trigger (non-blocking, post-write) ─────────────
            try:
                from dynamat.ontology.consensus import ConsensusRunner
                runner = ConsensusRunner(self.ontology_manager)

                bar_material = (self.state.equipment_properties or {}).get(
                    'incident_bar', {}).get('material_uri')
                shaper = (self.state.equipment_form_data or {}).get(
                    f"{DYN_NS}hasPulseShaper")

                if bar_material and self.state.is_elastic:
                    n = runner.count_tests(bar_material, "hasWaveSpeed")
                    if (n >= config.MIN_CONSENSUS_TESTS
                            and n % config.CONSENSUS_TRIGGER_INTERVAL == 0):
                        runner.run(bar_material, property_name="hasWaveSpeed")
                        self.logger.info(
                            f"Wave speed consensus updated (N={n})")

                if shaper:
                    n = runner.count_tests(shaper, "hasRiseTime")
                    if (n >= config.MIN_CONSENSUS_TESTS
                            and n % config.CONSENSUS_TRIGGER_INTERVAL == 0):
                        runner.run(shaper, property_name="hasRiseTime")
                        self.logger.info(
                            f"Rise time consensus updated (N={n})")
            except Exception as e:
                self.logger.warning(f"Consensus update skipped: {e}")

            # Summarize fitness annotations for display
            fitness_summary = "None"
            if self.state.metrics_result and self.state.metrics_result.fitness_annotations:
                fitness_summary = ", ".join(self.state.metrics_result.fitness_annotations)

            # report came from InputContract.validate_graph above; we
            # already returned False at the !conforms gate, so here we
            # only surface non-blocking warnings/infos.  Re-uses the
            # ValidationResultsDialog so the user can copy text out —
            # same UX the calibration export and specimen form use.
            if report.warnings or report.infos:
                from dynamat.gui.widgets.validation_results_dialog import (
                    ValidationResultsDialog,
                )
                dialog = ValidationResultsDialog(
                    report.to_validation_result(), parent=self,
                )
                dialog.exec()
                self.show_warning(
                    "Export Complete with Warnings",
                    f"Test saved to:\n{output_path}\n\n"
                    f"{len(report.warnings)} warning(s), "
                    f"{len(report.infos)} info(s) — see dialog for details.",
                )
            else:
                QMessageBox.information(
                    self,
                    "Export Successful",
                    f"Test saved successfully!\n\n"
                    f"File: {output_path}\n\n"
                    f"Test ID: {self.state.test_id}\n"
                    f"Fitness: {fitness_summary}"
                )

            # Push the updated specimen bundle (new test TTL + processed
            # CSV, and the specimen TTL's hasSHPBCompressionTest link) to
            # the hub now, fail-soft and background.
            push_saved_paths(
                self.get_main_window(),
                f"shpb test: export {test_id_clean}",
                [save_dir],
            )

            return True

        except Exception as e:
            self.logger.error(f"Export failed: {e}", exc_info=True)
            self.set_status(f"Export failed: {e}", is_error=True)
            self.show_error("Export Failed", str(e))
            return False

        finally:
            # Clean any leftover staging tree.  On the happy path
            # _promote_staging already moved its contents and rmdir'd
            # the empty directory, so this is the failure-path
            # safety net — SHACL violation, exception during the
            # graph build, or interrupted promote.  ignore_errors so
            # the cleanup itself never masks the real failure.
            if (
                staging_dir is not None
                and not promoted
                and staging_dir.exists()
            ):
                shutil.rmtree(staging_dir, ignore_errors=True)
            self.hide_progress()

    def _promote_staging(self, staging_dir: Path, save_dir: Path) -> None:
        """Move every file under ``staging_dir`` into the matching path under ``save_dir``.

        Walks the staged tree and grafts files onto ``save_dir``,
        preserving the relative directory layout (``raw/x.csv`` →
        ``<save_dir>/raw/x.csv``).  Existing destination files are
        overwritten — the SHACL gate has already confirmed the new
        TTL is the canonical version.  After the walk, the empty
        staging tree is removed.

        Parameters
        ----------
        staging_dir : Path
            Source tree (e.g. ``<save_dir>/.staging``).
        save_dir : Path
            Target directory; subdirectories are created as needed.
        """
        for src in sorted(staging_dir.rglob("*")):
            if src.is_dir():
                continue
            rel = src.relative_to(staging_dir)
            dst = save_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                dst.unlink()
            shutil.move(str(src), str(dst))
        # Tree is now empty — drop the .staging directory itself.
        shutil.rmtree(staging_dir, ignore_errors=True)

    def _link_test_to_specimen(self, specimen_dir: Path, test_id_clean: str) -> None:
        """Link test to specimen by updating specimen TTL."""
        specimen_id = self.state.specimen_id
        if not specimen_id:
            return

        specimen_ttl = specimen_dir / f"{specimen_id}_specimen.ttl"
        if not specimen_ttl.exists():
            self.logger.warning(f"Specimen TTL not found: {specimen_ttl}")
            return

        try:
            test_uri = f"dyn:{test_id_clean}"
            self._instance_writer.update_instance(
                instance_uri=self.state.specimen_uri or f"dyn:{specimen_id.replace('-', '_')}",
                updates={'dyn:hasSHPBCompressionTest': test_uri},
                ttl_file=specimen_ttl,
                skip_validation=True,
            )
            self.logger.info(f"Linked test {test_uri} to specimen")
        except Exception as e:
            self.logger.error(f"Failed to link test to specimen: {e}")

    # ── UI helpers ────────────────────────────────────────────────────────────

    def _make_id_form_readonly(self) -> None:
        """Set all identification form widgets to read-only."""
        if not self.id_form_widget:
            return
        for field_info in self.id_form_widget.form_fields.values():
            w = field_info.widget
            if isinstance(w, QLineEdit):
                w.setReadOnly(True)
            elif hasattr(w, 'setEnabled'):
                w.setEnabled(False)

    def _on_override_changed(self, state: int) -> None:
        """Handle override checkbox — confirm, then show/hide override notes."""
        if state == Qt.CheckState.Checked.value:
            reply = QMessageBox.question(
                self,
                "Override Fitness Assessment",
                "Are you sure you want to manually override the fitness assessment?\n\n"
                "The assessment is based on the contextual-validity metrics\n"
                "evaluated in Stages 0-7, listed per stage in the Science\n"
                "Trust Card. Only override if you have expert knowledge that\n"
                "the auto-assessment is incorrect.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                self.override_check.blockSignals(True)
                self.override_check.setChecked(False)
                self.override_check.blockSignals(False)
                return
            self._override_notes_label.setVisible(True)
            self._override_notes.setVisible(True)
        else:
            self._override_notes_label.setVisible(False)
            self._override_notes.setVisible(False)

    def _clear_display(self) -> None:
        """Reset the trust card and output path before a re-render."""
        self._clear_trust_card("Evaluating…")
        self.output_label.setText("--")

    def _display_fitness_assessment(self) -> None:
        """Render the Science Trust Card from the current metrics result.

        Delegates to the same shared renderer the results page uses,
        so the export review shows exactly what was evaluated — the
        DQV fitness / diagnostic annotations and every per-stage
        metric, with no second formatting path and no roll-up that
        could disagree with them.
        """
        result = self.state.metrics_result
        if self._trust_card_layout is None:
            return

        try:
            if result is None:
                self._clear_trust_card(
                    "No metrics available — run the results page to evaluate "
                    "the trust card."
                )
                return
            render_trust_card(
                self._trust_card_layout,
                result=result,
                stage_names=self._stage_names,
                metric_tooltips=self._metric_tooltips,
            )
        except Exception as e:
            self.logger.error(f"Failed to display fitness assessment: {e}", exc_info=True)
            self._clear_trust_card(f"Trust card render failed: {e}")

    def _clear_trust_card(self, message: str) -> None:
        """Replace the trust-card contents with a single grey message."""
        if self._trust_card_layout is None:
            return
        while self._trust_card_layout.count():
            item = self._trust_card_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        placeholder = QLabel(message)
        placeholder.setWordWrap(True)
        placeholder.setStyleSheet("color: gray; padding: 8px;")
        self._trust_card_layout.addWidget(placeholder)

    def _update_output_path(self) -> None:
        """Update output path display."""
        test_id = self.state.test_id

        if test_id:
            test_id_clean = test_id.replace('-', '_')
            if self.state.is_elastic:
                output_path = config.ELASTIC_DIR / test_id_clean / f"{test_id_clean}.ttl"
            else:
                specimen_id = self.state.specimen_id
                if specimen_id:
                    output_path = (
                        config.resolve_specimen_dir(specimen_id) / f"{test_id_clean}.ttl"
                    )
                else:
                    output_path = None

            if output_path:
                self.output_label.setText(str(output_path))
                return
        # Fallback
            self.output_label.setText("(will be determined on export)")
