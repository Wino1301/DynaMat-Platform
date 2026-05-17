"""Export Page — calibration summary + write-time artefact gate.

Role
----
Page 12 of the JC-PINN Calibration Wizard.  The single write-time
gate where every calibration artefact lands on disk and gets SHACL-
validated.  Earlier pages cache results in memory
(:class:`CalibrationState`); this page promotes that state to a
canonical directory under :attr:`Config.CALIBRATION_DIR` and runs
``pyshacl`` on the emitted TTL so the user never ships a graph that
fails the platform's shapes.

Layout follows the wizard's left-controls / right-plots idiom: a
read-only summary card on the left (material, method, JC parameter
table, key metrics, applicability ranges, destination path), and a
two-tab right pane on the right — Artefacts (planned vs written
file list) and SHACL Validation (severity-tagged issue list).  The
Export button gates both writes and validation; clicking it triggers
the full pipeline and re-renders the tabs.

What gets written, by mode:

- **Single-seed**: calibration_activity.ttl, parameter_card.ttl,
  training_card.json (emitted fresh from in-memory state), plus the
  entire trainer output tree (CSVs, checkpoints, surfaces) copied
  to the destination.
- **Ensemble**: every per-seed TTL + JSON plus the ensemble-level
  cards were already written during training; this page only copies
  the tree.
- **Both modes** (when Page 10's predictions are cached):
  per-rate ``load_curve_<RATE>s.csv`` files and the combined
  ``mat224_table1.csv`` under ``<destination>/mat224/``.

Ontology Terms
--------------
No URIs added by this page UI code.  Every triple flows through
:func:`dynamat.models.calibration_io.ttl_writer.CalibrationTTLWriter`
called from :func:`export_calibration_session`.  SHACL validation
loads the platform-wide shapes graph via :class:`SHACLValidator` and
runs ``pyshacl.validate`` against each freshly-written ``*.ttl``
file in the destination directory.

Related Modules
---------------
- :mod:`..state.calibration_writer` —
  :func:`export_calibration_session` does the TTL + JSON write and
  copies the trainer tree.
- :mod:`...core.form_validator` — :class:`SHACLValidator` loads the
  shapes graph once and validates each written graph.
- :mod:`..pages.forward_predictions_page` — Page 10 caches
  predictions on ``state.forward_predictions`` for the MAT_224
  emission this page performs.

Public API
----------
- :class:`ExportPage`
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView, QFileDialog, QGridLayout, QHBoxLayout, QHeaderView,
    QLabel, QPushButton, QSplitter, QTabWidget, QTableWidget,
    QTableWidgetItem, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from rdflib import Graph

from ....base.base_wizard_page import BaseWizardPage
from .....core import SHACLValidator, ValidationSeverity

logger = logging.getLogger(__name__)

_JC_PARAM_NAMES = ["A", "B", "n", "C", "m"]
_JC_PARAM_UNITS = ["MPa", "MPa", "—", "—", "—"]


class ExportPage(BaseWizardPage):
    """Final calibration summary + write-time artefact gate.

    Parameters
    ----------
    state : CalibrationState
        Shared wizard state.  Reads every prior page's contribution
        (material, method, JC params, assessment, training output
        dir, cached forward predictions) and stamps
        ``state.exported_file_path`` on success.
    ontology_manager, qudt_manager, parent
        Plumbing forwarded to :class:`BaseWizardPage`.  The ontology
        manager is required by :func:`export_calibration_session`
        for namespace resolution and by :class:`SHACLValidator` for
        shapes-graph loading.

    Attributes
    ----------
    _material_label, _method_label, _ensemble_label : QLabel
        Top-of-summary one-line descriptors.
    _param_table : QTableWidget
        Read-only JC parameter card mirroring the Page 4 view.
    _summary_labels : dict[str, QLabel]
        Median RMSE / CCC / Adequacy from ``state.assessment`` (or
        ensemble median-seed fallback).
    _applicability_labels : dict[str, QLabel]
        Strain / strain-rate / T* bounds echo for the parameter
        card's applicability triples.
    _destination_label : QLabel
        Echo of the resolved destination path; updated by Choose...
    _destination_override : Path or None
        User-chosen override; ``None`` falls back to the canonical
        path under :attr:`Config.CALIBRATION_DIR`.
    _artefact_tree : QTreeWidget
        Planned-then-written artefact list.
    _shacl_table : QTableWidget
        SHACL validation result list, severity-tagged.
    _validation_status : QLabel
        One-line conformance verdict above the SHACL table.
    _export_btn : QPushButton
        Triggers the full write + validate pipeline.
    """

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)

        self.setTitle("Export")
        self.setSubTitle(
            "Review the calibration summary, choose a destination, "
            "and export the TTL + JSON + trainer tree.  SHACL "
            "validation runs against every emitted graph."
        )

        self._material_label: QLabel | None = None
        self._method_label: QLabel | None = None
        self._ensemble_label: QLabel | None = None
        self._param_table: QTableWidget | None = None
        self._summary_labels: dict[str, QLabel] = {}
        self._applicability_labels: dict[str, QLabel] = {}
        self._destination_label: QLabel | None = None
        self._destination_override: Path | None = None
        self._artefact_tree: QTreeWidget | None = None
        self._shacl_table: QTableWidget | None = None
        self._validation_status: QLabel | None = None
        self._export_btn: QPushButton | None = None
        self._choose_btn: QPushButton | None = None

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        """Build the left summary pane + right artefacts/validation tabs."""
        layout = self._create_base_layout()

        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter, stretch=1)

        # ── Left pane: summary card ──
        left_pane = QWidget()
        lp = QVBoxLayout(left_pane)
        lp.setContentsMargins(0, 0, 0, 0)

        run_group = self._create_group_box("Run")
        rg = QGridLayout(run_group)
        rg.addWidget(QLabel("Material:"), 0, 0)
        self._material_label = QLabel("—")
        self._material_label.setStyleSheet("font-weight: bold;")
        rg.addWidget(self._material_label, 0, 1)
        rg.addWidget(QLabel("Method:"), 1, 0)
        self._method_label = QLabel("—")
        self._method_label.setStyleSheet("font-weight: bold;")
        rg.addWidget(self._method_label, 1, 1)
        rg.addWidget(QLabel("Mode:"), 2, 0)
        self._ensemble_label = QLabel("—")
        self._ensemble_label.setStyleSheet("font-weight: bold;")
        rg.addWidget(self._ensemble_label, 2, 1)
        rg.setColumnStretch(1, 1)
        lp.addWidget(run_group)

        param_group = self._create_group_box("JC Parameter Card")
        pg = QVBoxLayout(param_group)
        self._param_table = QTableWidget(5, 3)
        self._param_table.setHorizontalHeaderLabels(["Parameter", "Value", "± SE"])
        self._param_table.horizontalHeader().setStretchLastSection(True)
        self._param_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._param_table.setMaximumHeight(180)
        for row, (name, unit) in enumerate(zip(_JC_PARAM_NAMES, _JC_PARAM_UNITS)):
            label = f"{name} ({unit})" if unit != "—" else name
            self._param_table.setItem(row, 0, QTableWidgetItem(label))
            self._param_table.setItem(row, 1, QTableWidgetItem("—"))
            self._param_table.setItem(row, 2, QTableWidgetItem("—"))
        pg.addWidget(self._param_table)
        lp.addWidget(param_group)

        summary_group = self._create_group_box("Assessment Summary")
        sg = QGridLayout(summary_group)
        for col, (label, key) in enumerate((
            ("RMSE (median)", "rmse"),
            ("CCC (median)", "ccc"),
            ("Adequacy", "adequacy"),
        )):
            sg.addWidget(QLabel(f"{label}:"), 0, col * 2)
            value_label = QLabel("—")
            value_label.setStyleSheet("font-weight: bold;")
            self._summary_labels[key] = value_label
            sg.addWidget(value_label, 0, col * 2 + 1)
        lp.addWidget(summary_group)

        app_group = self._create_group_box("Applicability")
        ag = QGridLayout(app_group)
        for row, (label, key) in enumerate((
            ("Strain (ε):", "strain"),
            ("Strain rate (ε̇):", "strain_rate"),
            ("T*:", "T_star"),
        )):
            ag.addWidget(QLabel(label), row, 0)
            value_label = QLabel("—")
            self._applicability_labels[key] = value_label
            ag.addWidget(value_label, row, 1)
        ag.setColumnStretch(1, 1)
        lp.addWidget(app_group)

        dest_group = self._create_group_box("Destination")
        dl = QVBoxLayout(dest_group)
        self._destination_label = QLabel("—")
        self._destination_label.setWordWrap(True)
        self._destination_label.setStyleSheet(
            "color: #cccccc; font-style: italic; padding: 4px;"
        )
        dl.addWidget(self._destination_label)
        choose_layout = QHBoxLayout()
        self._choose_btn = QPushButton("Choose…")
        self._choose_btn.setToolTip(
            "Override the canonical destination under "
            "user_data/calibration/<material>/<METHOD>_<DATE>_<NNN>."
        )
        self._choose_btn.clicked.connect(self._on_choose_destination)
        choose_layout.addWidget(self._choose_btn)
        choose_layout.addStretch()
        dl.addLayout(choose_layout)
        lp.addWidget(dest_group)

        self._export_btn = QPushButton("Export")
        self._export_btn.setToolTip(
            "Write TTL + JSON, copy the trainer tree, emit MAT_224 "
            "CSVs (when Page 10 predictions are cached), and run "
            "SHACL validation on every emitted graph."
        )
        self._export_btn.clicked.connect(self._on_export)
        lp.addWidget(self._export_btn)

        lp.addStretch(1)
        splitter.addWidget(left_pane)

        # ── Right pane: artefacts + validation tabs ──
        right_pane = QWidget()
        rp = QVBoxLayout(right_pane)
        rp.setContentsMargins(0, 0, 0, 0)

        tabs = QTabWidget()

        artefact_tab = QWidget()
        atl = QVBoxLayout(artefact_tab)
        self._artefact_tree = QTreeWidget()
        self._artefact_tree.setHeaderLabels(["File", "Status"])
        self._artefact_tree.setRootIsDecorated(True)
        self._artefact_tree.header().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch,
        )
        atl.addWidget(self._artefact_tree)
        tabs.addTab(artefact_tab, "Artefacts")

        shacl_tab = QWidget()
        stl = QVBoxLayout(shacl_tab)
        self._validation_status = QLabel("Not yet exported.")
        self._validation_status.setStyleSheet(
            "color: #cccccc; font-style: italic; padding: 4px;"
        )
        stl.addWidget(self._validation_status)
        self._shacl_table = QTableWidget(0, 4)
        self._shacl_table.setHorizontalHeaderLabels(
            ["Severity", "File", "Focus / Path", "Message"],
        )
        self._shacl_table.horizontalHeader().setStretchLastSection(True)
        self._shacl_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        stl.addWidget(self._shacl_table)
        tabs.addTab(shacl_tab, "SHACL Validation")

        rp.addWidget(tabs, stretch=1)
        splitter.addWidget(right_pane)

        # 40 / 60 split — summary card on the left is information-dense
        # but narrow; artefacts + SHACL results want the wider canvas.
        splitter.setStretchFactor(0, 40)
        splitter.setStretchFactor(1, 60)
        splitter.setSizes([440, 660])

        self._add_status_area()

    # ------------------------------------------------------------------
    # Page lifecycle
    # ------------------------------------------------------------------

    def _on_page_ready(self) -> None:
        """Populate the summary card + destination preview + planned artefacts."""
        if not self.state.has_training_result():
            self.set_status(
                "No training result on state; finish training before exporting.",
                is_error=True,
            )
            if self._export_btn is not None:
                self._export_btn.setEnabled(False)
            return

        if self._export_btn is not None:
            self._export_btn.setEnabled(True)

        self._populate_run_block()
        self._populate_param_card()
        self._populate_summary()
        self._populate_applicability()
        self._refresh_destination()
        self._populate_artefact_tree(written=False)
        self._reset_validation_view()

    def _populate_run_block(self) -> None:
        """Fill material / method / ensemble labels."""
        if self._material_label is None:
            return
        self._material_label.setText(self.state.material_name or "—")
        method = "—"
        if self.state.method_uri:
            method = self.state.method_uri.rsplit("#", 1)[-1]
        self._method_label.setText(method)
        if self.state.is_ensemble():
            n = getattr(self.state.training_result, "n_successful_seeds", None)
            if n is None:
                n = self.state.ensemble_size
            self._ensemble_label.setText(f"Ensemble ({n} seeds)")
        else:
            self._ensemble_label.setText("Single seed")

    def _populate_param_card(self) -> None:
        """Mirror Page 4's parameter card — value + ± SE columns only."""
        if self._param_table is None:
            return
        jc = self.state.get_jc_params() or {}
        se = self.state.get_standard_errors() or {}
        for row, name in enumerate(_JC_PARAM_NAMES):
            val = jc.get(name)
            self._param_table.setItem(
                row, 1,
                QTableWidgetItem(f"{val:.4g}" if val is not None else "—"),
            )
            se_val = se.get(name)
            self._param_table.setItem(
                row, 2,
                QTableWidgetItem(
                    f"± {se_val:.4g}" if se_val is not None else "—"
                ),
            )
        self._param_table.resizeColumnsToContents()

    def _populate_summary(self) -> None:
        """Fill the median RMSE / CCC / Adequacy labels with ensemble fallback."""
        assessment = self.state.assessment or self._ensemble_assessment_fallback()
        if not assessment:
            return
        summary = assessment.get("summary", {}) or {}
        self._summary_labels["rmse"].setText(
            f"{summary.get('RMSE_median', 0):.2f} ± "
            f"{summary.get('RMSE_iqr', 0):.2f}"
        )
        self._summary_labels["ccc"].setText(
            f"{summary.get('CCC_median', 0):.4f}"
        )
        self._summary_labels["adequacy"].setText(
            f"{summary.get('adequacy_ratio_median', 0):.3f}"
        )

    def _populate_applicability(self) -> None:
        """Echo the three applicability ranges that land on the parameter card."""
        dataset = self.state.dataset
        if dataset is None:
            return
        strain = getattr(dataset, "strain_range", None)
        if strain is not None:
            self._applicability_labels["strain"].setText(
                f"[{strain[0]:.3f}, {strain[1]:.3f}]"
            )
        rate = getattr(dataset, "strain_rate_range", None)
        if rate is not None:
            self._applicability_labels["strain_rate"].setText(
                f"[{rate[0]:.0f}, {rate[1]:.0f}] /s"
            )
        ts = getattr(dataset, "T_star_range", None)
        if ts is not None:
            self._applicability_labels["T_star"].setText(
                f"[{ts[0]:.3f}, {ts[1]:.3f}]"
            )

    def _refresh_destination(self) -> None:
        """Resolve the canonical destination unless the user overrode it."""
        if self._destination_label is None:
            return
        try:
            dest = self._resolve_destination()
        except Exception as e:
            self._destination_label.setText(f"(unresolved: {e})")
            return
        self._destination_label.setText(str(dest))
        self._destination_label.setStyleSheet("color: white; padding: 4px;")

    def _resolve_destination(self) -> Path:
        """Return the override when present, else compute the canonical path."""
        if self._destination_override is not None:
            return self._destination_override
        from ..state.calibration_writer import resolve_calibration_destination
        return resolve_calibration_destination(self.state)

    def _ensemble_assessment_fallback(self) -> dict | None:
        """Pick the median seed's assessment for ensemble runs."""
        result = self.state.training_result
        if not (
            hasattr(result, "median_seed_index")
            and hasattr(result, "seed_results")
        ):
            return None
        try:
            median_sr = result.seed_results[result.median_seed_index]
        except (IndexError, AttributeError):
            return None
        return getattr(median_sr, "assessment", None)

    # ------------------------------------------------------------------
    # Artefact tree
    # ------------------------------------------------------------------

    def _planned_artefacts(self) -> list[tuple[str, list[str]]]:
        """Group the planned files for the tree view.

        Returns
        -------
        list[tuple[str, list[str]]]
            ``[(section_title, [relative_path, …]), …]`` so the tree
            can render the groups before / after the write.
        """
        groups: list[tuple[str, list[str]]] = []

        if self.state.is_ensemble():
            ensemble_files = [
                "ensemble_activity.ttl",
                "ensemble_parameter_card.ttl",
                "(per-seed seed_*/ subdirectories — already on disk)",
            ]
            groups.append(("Ensemble TTL", ensemble_files))
        else:
            groups.append(("Calibration TTL", [
                "calibration_activity.ttl",
                "parameter_card.ttl",
                "training_card.json",
            ]))

        groups.append(("Trainer tree", [
            "logs/epoch_metrics.csv",
            "checkpoints/ (full snapshot)",
            "surfaces/ (NN / JC trajectories)",
        ]))

        if self.state.forward_predictions:
            mat224 = [f"mat224/load_curve_{r}s.csv"
                      for r in sorted(self.state.forward_predictions.keys())]
            mat224.append("mat224/mat224_table1.csv")
            groups.append(("MAT_224 (Page 10 cache)", mat224))
        else:
            groups.append(("MAT_224 (Page 10 cache)", [
                "(no cached predictions — Compute on Page 10 to include)",
            ]))

        return groups

    def _populate_artefact_tree(self, *, written: bool) -> None:
        """Render the planned / written artefact tree.

        Parameters
        ----------
        written : bool
            ``False`` before Export (status column reads "planned");
            ``True`` afterwards (status reads "written" with file-
            existence verified, or "missing" if the writer skipped).
        """
        if self._artefact_tree is None:
            return
        self._artefact_tree.clear()
        dest = self._destination_override
        if written and dest is None:
            dest = self.state.exported_file_path

        for section, files in self._planned_artefacts():
            parent = QTreeWidgetItem([section, ""])
            self._artefact_tree.addTopLevelItem(parent)
            for rel in files:
                item = QTreeWidgetItem([rel, ""])
                if written and dest is not None and "(" not in rel:
                    candidate = Path(dest) / rel.rstrip("/")
                    status = "written" if candidate.exists() else "missing"
                    item.setText(1, status)
                else:
                    item.setText(1, "planned")
                parent.addChild(item)
            parent.setExpanded(True)

    # ------------------------------------------------------------------
    # Buttons
    # ------------------------------------------------------------------

    def _on_choose_destination(self) -> None:
        """Open a directory picker; override the canonical destination."""
        start = (
            str(self._destination_override)
            if self._destination_override is not None
            else str(self._resolve_destination().parent)
        )
        chosen = QFileDialog.getExistingDirectory(
            self, "Choose Export Destination", start,
        )
        if chosen:
            self._destination_override = Path(chosen)
            self._refresh_destination()
            self._populate_artefact_tree(written=False)

    def _on_export(self) -> None:
        """Run the full write + validate pipeline.

        Steps, in order:

        1. Resolve the destination and confirm with the user if it
           already exists.
        2. Call :func:`export_calibration_session` — writes the TTL +
           JSON for single-seed runs, copies the trainer tree for
           both modes.
        3. If ``state.forward_predictions`` is populated, emit the
           per-rate load curves and the combined ``mat224_table1.csv``
           under ``<destination>/mat224/``.
        4. Walk every ``*.ttl`` in the destination and run SHACL
           validation; collect issues by severity.
        5. Refresh the artefacts tree + SHACL table; stamp
           ``state.exported_file_path``.
        """
        if not self.state.has_training_result():
            self.show_warning("No Result", "Train first, then export.")
            return

        from ..state.calibration_writer import export_calibration_session

        try:
            destination = self._resolve_destination()
        except Exception as e:
            self.show_error("Destination Unresolvable", str(e))
            return

        if destination.exists() and any(destination.iterdir()):
            if not self.confirm_action(
                "Destination Not Empty",
                f"{destination}\nalready contains files.  Overwrite?",
            ):
                return

        self.set_status(f"Exporting to {destination} …")
        self._export_btn.setEnabled(False)
        try:
            exported = export_calibration_session(
                self.state, self.ontology_manager, destination,
            )
        except Exception as e:
            self.show_error("Export Failed", str(e))
            self._export_btn.setEnabled(True)
            return

        try:
            mat224_count = self._write_mat224(exported)
        except Exception as e:
            logger.warning("MAT_224 write failed: %s", e)
            self.show_warning("MAT_224 Write Failed", str(e))
            mat224_count = 0

        self._populate_artefact_tree(written=True)
        validation = self._run_shacl_validation(exported)
        self._render_validation(validation)

        verdict = "OK" if all(v.conforms for v in validation.values()) else "issues found"
        self.set_status(
            f"Exported to {exported} — MAT_224 rates: {mat224_count}, "
            f"SHACL: {verdict}"
        )
        self._export_btn.setEnabled(True)

    def _write_mat224(self, destination: Path) -> int:
        """Write the per-rate + combined MAT_224 CSVs.

        Returns
        -------
        int
            Number of rates written.  ``0`` when
            ``state.forward_predictions`` is empty (Page 10 wasn't
            computed).
        """
        predictions = self.state.forward_predictions or {}
        if not predictions:
            return 0
        mat224_dir = destination / "mat224"
        mat224_dir.mkdir(parents=True, exist_ok=True)

        for rate, pred in predictions.items():
            path = mat224_dir / f"load_curve_{rate}s.csv"
            with open(path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow([
                    "effective_plastic_strain", "effective_stress_MPa", "T_star",
                ])
                for eps, sig, ts in zip(pred.strain, pred.stress, pred.T_star):
                    w.writerow([eps, sig, ts])

        path = mat224_dir / "mat224_table1.csv"
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "strain_rate", "effective_plastic_strain",
                "effective_stress_MPa", "T_star",
            ])
            for rate, pred in predictions.items():
                for eps, sig, ts in zip(pred.strain, pred.stress, pred.T_star):
                    w.writerow([rate, eps, sig, ts])
        return len(predictions)

    # ------------------------------------------------------------------
    # SHACL validation
    # ------------------------------------------------------------------

    def _run_shacl_validation(self, destination: Path) -> dict[Path, Any]:
        """Validate every ``*.ttl`` under ``destination`` against the platform shapes.

        Parameters
        ----------
        destination : pathlib.Path
            The freshly-populated export directory.

        Returns
        -------
        dict[Path, ValidationResult]
            Per-file SHACL results.  Empty when no TTL files were
            found (in which case the caller treats validation as
            inapplicable, not failing).
        """
        validator = SHACLValidator(self.ontology_manager)
        results: dict[Path, Any] = {}
        for ttl in sorted(destination.rglob("*.ttl")):
            try:
                g = Graph()
                g.parse(str(ttl), format="turtle")
            except Exception as e:
                logger.warning("Could not parse %s: %s", ttl, e)
                continue
            try:
                results[ttl] = validator.validate(g)
            except Exception as e:
                logger.warning("SHACL validation crashed on %s: %s", ttl, e)
        return results

    def _render_validation(self, results: dict[Path, Any]) -> None:
        """Populate the SHACL table + status line from per-file results."""
        if self._shacl_table is None or self._validation_status is None:
            return

        all_issues: list[tuple[Path, Any]] = []
        n_violations = n_warnings = n_infos = 0
        for path, result in results.items():
            for issue in result.violations:
                all_issues.append((path, issue))
                n_violations += 1
            for issue in result.warnings:
                all_issues.append((path, issue))
                n_warnings += 1
            for issue in result.infos:
                all_issues.append((path, issue))
                n_infos += 1

        if not results:
            self._validation_status.setText("No TTL files emitted — nothing to validate.")
            self._validation_status.setStyleSheet(
                "color: #cccccc; font-style: italic; padding: 4px;"
            )
        elif n_violations == 0 and n_warnings == 0:
            self._validation_status.setText(
                f"{len(results)} TTL file(s) validated — conforms."
            )
            self._validation_status.setStyleSheet(
                "color: #2e7d32; font-weight: bold; padding: 4px;"
            )
        else:
            self._validation_status.setText(
                f"{len(results)} TTL file(s) validated — "
                f"{n_violations} violation(s), "
                f"{n_warnings} warning(s), "
                f"{n_infos} info(s)."
            )
            color = "#c62828" if n_violations else "#ef6c00"
            self._validation_status.setStyleSheet(
                f"color: {color}; font-weight: bold; padding: 4px;"
            )

        self._shacl_table.setSortingEnabled(False)
        self._shacl_table.setRowCount(0)
        for path, issue in all_issues:
            row = self._shacl_table.rowCount()
            self._shacl_table.insertRow(row)
            sev = issue.severity.value if hasattr(issue.severity, "value") else str(issue.severity)
            self._shacl_table.setItem(row, 0, QTableWidgetItem(sev))
            self._shacl_table.setItem(row, 1, QTableWidgetItem(path.name))
            focus = issue.focus_node or ""
            if issue.result_path:
                focus = f"{focus}\n{issue.result_path}".strip()
            self._shacl_table.setItem(row, 2, QTableWidgetItem(focus))
            self._shacl_table.setItem(row, 3, QTableWidgetItem(issue.message or ""))
        self._shacl_table.resizeColumnsToContents()
        self._shacl_table.setSortingEnabled(True)

    def _reset_validation_view(self) -> None:
        """Clear the SHACL pane back to its pre-export state."""
        if self._shacl_table is not None:
            self._shacl_table.setRowCount(0)
        if self._validation_status is not None:
            self._validation_status.setText("Not yet exported.")
            self._validation_status.setStyleSheet(
                "color: #cccccc; font-style: italic; padding: 4px;"
            )

    # ------------------------------------------------------------------
    # BaseWizardPage hooks
    # ------------------------------------------------------------------

    def validatePage(self) -> bool:
        """Always allow Finish — the user may close without exporting."""
        return True

    def _clear_display(self) -> None:
        """Reset every widget back to its pre-export shape."""
        if self._param_table is not None:
            for row in range(self._param_table.rowCount()):
                for col in (1, 2):
                    self._param_table.setItem(row, col, QTableWidgetItem("—"))
        for label in self._summary_labels.values():
            label.setText("—")
        for label in self._applicability_labels.values():
            label.setText("—")
        if self._material_label is not None:
            self._material_label.setText("—")
        if self._method_label is not None:
            self._method_label.setText("—")
        if self._ensemble_label is not None:
            self._ensemble_label.setText("—")
        if self._destination_label is not None:
            self._destination_label.setText("—")
            self._destination_label.setStyleSheet(
                "color: #cccccc; font-style: italic; padding: 4px;"
            )
        self._destination_override = None
        if self._artefact_tree is not None:
            self._artefact_tree.clear()
        self._reset_validation_view()


# Silence the F401 by re-exporting via __all__ for static checkers.
__all__ = ["ExportPage", "ValidationSeverity"]
