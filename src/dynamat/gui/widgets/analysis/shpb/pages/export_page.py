"""
Wizard page 9 — SHACL-validated TTL export.

Role
----
Final page.  The export itself is the Qt-free
:func:`dynamat.mechanical.shpb.io.record_writer.write_test_bundle`, which
the headless SHPB service calls too: it merges the recorded
``state.page_graphs``, renames validation-time instance IDs to
production IDs (``dyn:_val_equipment`` → ``dyn:DYNML_A356_0001_SHPBTest``),
stages the raw CSV / processed CSV / parquet, stamps provenance, runs
the ``InputContract`` gate, promotes the bundle, links the specimen and
runs the consensus trigger.  This page decides new vs edit, refuses
without an active user, shows the gate's dialog, and pushes the bundle
to the hub.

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
``dyn:isAssessmentOverridden``).  The consensus group below it keeps this
test out of either consensus it would inform (since 2026-12-10): the
transmission bar's echo speed (the bar's Consensus and its material's
``dyn:hasWaveSpeed``) and the pulse shaper's rise time; the values stay
in the record.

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
- ``dyn:hasEchoSpeed`` — the transmission bar's free-end echo, measured
  on the raw transmitted trace at export time and stated on the bar in
  the test's record; any prior value of the test is replaced
- ``dyn:hasMeasuredWaveSpeed`` — the 10 % front speed of an elastic test
  whose transmission bar is ``dyn:isEchoUnusable`` (no echo speed is
  stated on that bar); any other stored value is dropped at export time
- ``dyn:hasPulseRiseTime`` — recomputed from the incident pulse; any
  prior value is replaced at export time
- ``dyn:isExcludedFromEchoSpeedConsensus`` /
  ``dyn:isExcludedFromRiseTimeConsensus`` /
  ``dyn:hasConsensusExclusionReason`` — the consensus group's boxes and
  reason, written only when a box is checked
- ``dc:source`` / ``prov:wasGeneratedBy`` — stamped on both recomputed
  QuantityValue nodes: ``"Computed"`` and the test URI.  The five
  equipment-page pulse values arrive stamped with
  ``dyn:_val_equipment``, which the writer's ``rename_instance_ids``
  rewrites to the test URI along with the subject

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.io.record_writer` — the export (page
  graphs, rename, staging, stamps, gate, promote, specimen link,
  consensus)
- :mod:`dynamat.gui.widgets.analysis.shared.components.trust_card_panel`
  — supplies :func:`render_trust_card` and the two ontology loaders
  shared with the results page
"""

import logging
import os
from pathlib import Path
from typing import Optional

from PyQt6.QtWidgets import (
    QVBoxLayout, QHBoxLayout, QLabel,
    QGroupBox, QGridLayout, QLineEdit, QFormLayout,
    QCheckBox, QScrollArea, QWidget, QFrame,
    QMessageBox, QPlainTextEdit, QPushButton,
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
from rdflib import Graph

from .base_page import BaseSHPBPage
from .....sync_ui import push_saved_paths
from ......mechanical.shpb.io import record_writer
from ......config import config
from .....builders.customizable_form_builder import CustomizableFormBuilder
from ...shared.components import (
    load_metric_tooltips,
    load_stage_names,
    render_trust_card,
)
from ..constants import DYN_NS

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

# The consensus group: one box per consensus a test informs (property,
# label, tooltip) and the reason the boxes share.
_CONSENSUS_EXCLUSIONS = (
    (f"{DYN_NS}isExcludedFromEchoSpeedConsensus", "Exclude echo speed from the consensus",
     "Keep this test's transmission-bar echo speed out of the bar's echo-speed "
     "consensus and its material's wave speed. The value stays in the record."),
    (f"{DYN_NS}isExcludedFromRiseTimeConsensus", "Exclude rise time from the pulse shaper's consensus",
     "Keep this test's pulse rise time out of its pulse shaper's rise-time "
     "consensus. The value stays in the record."),
)
_EXCLUSION_REASON = f"{DYN_NS}hasConsensusExclusionReason"

# Height floor for the two panes.  QWizard sizes a page to its
# sizeHint; scroll areas and text edits report tiny hints, so without
# this the export page renders at roughly half the height of the
# plot-bearing pages (whose plot widgets carry their own minimums).
# 690 puts the page at ~738 px, matching the results / alignment pages
# so the wizard does not resize between the last three steps.
_MIN_CONTENT_HEIGHT = 690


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
        "dyn:isExcludedFromEchoSpeedConsensus",
        "dyn:isExcludedFromRiseTimeConsensus",
        "dyn:hasConsensusExclusionReason",
        "dyn:hasCalibrationCertificate",
        "dyn:hasEchoSpeed",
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
      4. Consensus             – one exclusion box per consensus the
                                 test informs (echo speed, rise time)
                                 + one reason
      5. Output                – destination file path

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

        # ── 4. Consensus exclusions ──────────────────────────────────────────
        consensus_group = self._create_group_box("Consensus")
        consensus_layout = QVBoxLayout(consensus_group)
        consensus_layout.setContentsMargins(4, 4, 4, 4)
        consensus_layout.setSpacing(6)
        self._exclusion_checks: dict[str, QCheckBox] = {}
        for prop, text, tip in _CONSENSUS_EXCLUSIONS:
            check = QCheckBox(text)
            check.setToolTip(tip)
            check.stateChanged.connect(self._on_exclusion_changed)
            consensus_layout.addWidget(check)
            self._exclusion_checks[prop] = check
        self._exclusion_reason_label = QLabel("Exclusion Reason:")
        self._exclusion_reason_label.setVisible(False)
        consensus_layout.addWidget(self._exclusion_reason_label)
        self._exclusion_reason = QLineEdit()
        self._exclusion_reason.setPlaceholderText(
            "Describe why this test should not inform the consensus..."
        )
        self._exclusion_reason.setVisible(False)
        consensus_layout.addWidget(self._exclusion_reason)
        content_layout.addWidget(consensus_group)

        # ── 5. Output ────────────────────────────────────────────────────────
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
        self._set_exclusions({})

        # Restore from previous export
        if getattr(self.state, '_loaded_from_previous', False) and self.state.export_form_data:
            self._set_exclusions(self.state.export_form_data)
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
        """Read the override and consensus boxes + reasons into the export form dict.

        Returns
        -------
        dict
            ``dyn:isAssessmentOverridden`` always;
            ``dyn:hasOverrideReason`` only when the box is checked; each
            consensus exclusion (``True``) only when its box is checked,
            and ``dyn:hasConsensusExclusionReason`` only then.
        """
        export_data = {}
        is_overriding = self.override_check.isChecked()
        export_data[f"{DYN_NS}isAssessmentOverridden"] = is_overriding
        if is_overriding:
            export_data[f"{DYN_NS}hasOverrideReason"] = self._override_notes.text().strip()
        excluded = [prop for prop, check in self._exclusion_checks.items() if check.isChecked()]
        for prop in excluded:
            export_data[prop] = True
        if excluded:
            export_data[_EXCLUSION_REASON] = self._exclusion_reason.text().strip()
        return export_data

    def _set_exclusions(self, form_data: dict) -> None:
        """Check the consensus boxes *form_data* sets and fill the reason (all clear for ``{}``)."""
        for prop, check in self._exclusion_checks.items():
            check.blockSignals(True)
            check.setChecked(bool(form_data.get(prop, False)))
            check.blockSignals(False)
        self._exclusion_reason.setText(str(form_data.get(_EXCLUSION_REASON, "") or ""))
        self._on_exclusion_changed()

    def _on_exclusion_changed(self, *_args) -> None:
        """Show the reason field while any consensus box is checked."""
        visible = any(check.isChecked() for check in self._exclusion_checks.values())
        self._exclusion_reason_label.setVisible(visible)
        self._exclusion_reason.setVisible(visible)

    def _build_page_graph(self, export_data: Optional[dict] = None) -> Optional[Graph]:
        """Build graph with export metadata, ScienceTrustCard, and sub-instance links.

        :func:`~dynamat.mechanical.shpb.io.record_writer.export_graph`,
        linking only the sub-instances whose pages recorded a graph.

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
            return record_writer.export_graph(
                self.state, writer=self._instance_writer, export_data=export_data,
                page_keys=set(self.state.page_graphs),
            )
        except Exception as e:
            self.logger.error(f"Failed to build validation graph: {e}")
            return None

    # ── TTL preview ───────────────────────────────────────────────────────────

    def _build_preview_graph(self) -> Graph:
        """Merge every page graph and rename to production IDs, without writing.

        :func:`~dynamat.mechanical.shpb.io.record_writer.assemble_test_graph`
        over the recorded page graphs plus this page's live contribution:
        the graph the export starts from, before the file metadata,
        provenance stamps and measured properties it adds.

        Returns
        -------
        rdflib.Graph
            Merged graph, renamed when a test ID is available.
        """
        graphs = dict(self.state.page_graphs)
        # The export page's own contribution is only recorded at
        # validatePage time, so build it live from the current widgets.
        page_graph = self._build_page_graph(self._collect_export_form_data())
        if page_graph is not None:
            graphs["export"] = page_graph
        return record_writer.assemble_test_graph(
            self.state, ontology_manager=self.ontology_manager,
            writer=self._instance_writer, page_graphs=graphs,
        )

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

    # ── Export ────────────────────────────────────────────────────────────────

    def _is_new_test(self) -> bool:
        """New vs edit, from the wizard mode (commit d49d8697).

        Only a test loaded through "Load Previous Test"
        (``state.loaded_test_ttl``) and written back to that same file is
        an edit.  "Start New Analysis" on a specimen that already has a
        test reuses its test ID, so the file exists, but the record is
        new and must not inherit the replaced test's creation stamps.
        """
        loaded = self.state.loaded_test_ttl
        if loaded is None or not Path(loaded).exists():
            return True
        try:
            target = record_writer.record_save_dir(self.state) / f"{self.state.test_id.replace('-', '_')}.ttl"
        except (ValueError, FileNotFoundError):
            return True
        return not (target.exists() and os.path.samefile(loaded, target))

    def _export_test(self) -> bool:
        """Write the test through the shared writer; dialogs and hub push here.

        :func:`~dynamat.mechanical.shpb.io.record_writer.write_test_bundle`
        stages every artefact under ``save_dir/.staging/``, gates the
        in-memory graph and promotes on pass (a failing run leaves no
        file).  With no active user (``get_current_user()`` empty) the
        export is refused with a "No Active User" warning before
        anything is written.  The test is an edit (stored creation stamps
        kept, modification stamps added) only when it was loaded through
        "Load Previous Test" and is written back to that file
        (:meth:`_is_new_test`).

        Deferred (calibration parity, follow-up session):
            - Explicit "Export" button replacing the Finish-triggered
              path so the page can stay open after validation and host
              the embedded artefact / SHACL / TTL Preview tabs.
            - Background :class:`ValidationWorker` so SHACL runs off
              the GUI thread (smaller win here — SHPB graphs are
              ~5-10× smaller than calibration ensembles).
            - "View / Copy Violations…" persistent button that
              re-opens the cached results dialog.
        """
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

        self.show_progress()
        self.set_status("Exporting test...")
        try:
            result = record_writer.write_test_bundle(
                self.state, ontology_manager=self.ontology_manager, user=current_user,
                is_new=self._is_new_test(), page_graphs=dict(self.state.page_graphs),
                writer=self._instance_writer,
            )
            if result.errors:
                raise RuntimeError("; ".join(result.errors))
            report = result.report
            if not report.conforms:
                from dynamat.gui.widgets.validation_results_dialog import ValidationResultsDialog
                ValidationResultsDialog(report.to_validation_result(), parent=self).exec()
                return False

            output_path = result.ttl_path
            self.set_status(f"Exported successfully: {output_path}")
            self.logger.info(f"Test exported to {output_path}")

            fitness_summary = "None"
            if self.state.metrics_result and self.state.metrics_result.fitness_annotations:
                fitness_summary = ", ".join(self.state.metrics_result.fitness_annotations)
            if report.warnings or report.infos:
                from dynamat.gui.widgets.validation_results_dialog import ValidationResultsDialog
                ValidationResultsDialog(report.to_validation_result(), parent=self).exec()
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
            # the hub now, fail-soft and background.  The writer never
            # pushes; its callers do.
            push_saved_paths(
                self.get_main_window(),
                f"shpb test: export {self.state.test_id.replace('-', '_')}",
                [result.save_dir],
            )
            return True

        except Exception as e:
            self.logger.error(f"Export failed: {e}", exc_info=True)
            self.set_status(f"Export failed: {e}", is_error=True)
            self.show_error("Export Failed", str(e))
            return False

        finally:
            self.hide_progress()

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
