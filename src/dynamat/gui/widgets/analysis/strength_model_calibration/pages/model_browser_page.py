"""Model Browser Page — per-model table linked to checkpoint progression plots.

Role
----
Page 7 of the JC-PINN Calibration Wizard.  Acts as the gateway into
per-model analysis: the left pane lists one row per trained model
(1 row for a single-run :class:`TrainingResult`, N rows for an
:class:`EnsembleResult.seed_results`) carrying model label + the five
JC parameters + the three assessment-summary medians.  Selecting a row
scopes the right pane — a test selector, a JC-params-by-checkpoint
strip, and four tabbed σ_obs / σ_NN / σ_JC overlays — to that
specific model's training artefacts.

For now the workflow is tuned for single runs; ensembles use the same
table (one row per seed) but the cross-model fit-quality view that
used to live on this page has been deferred to a future multi-model
analysis page.  Top / bottom CCC seeds remain tinted green / red so
the user can still pick a "best" or "worst" seed to drill into.

The four checkpoint overlay tabs mirror notebook cell ``10`` of
``notebooks/JC-PINN/JC_PINN_Evaluation.ipynb`` and reuse
:func:`dynamat.gui.widgets.plotting.plot_residual_overlay_arrays` —
the same primitive Page 6 uses for the CSV-driven single-test view,
here driven by arrays produced at plot time from each loaded
checkpoint.

Ontology Terms
--------------
None directly read or written.  Inputs come from in-memory
dataclasses (:class:`TrainingResult` / :class:`SeedResult`) plus the
four ``.pt`` checkpoints written alongside each run's metric CSVs.

Related Modules
---------------
- :mod:`.model_assessor_page` — Page 5; cohort-wide / median-seed
  view of the three fit-quality plots this page used to embed.
- :mod:`.residual_overlay_page` — Page 6; same table-plot pattern,
  per-test instead of per-model.
- :mod:`dynamat.models.JC_PINN.forward.checkpoint` —
  :func:`load_constitutive_model` reconstructs each checkpoint's
  :class:`SeparableNetwork` + :class:`JCParameterLayer`.
- :mod:`dynamat.models.JC_PINN.ensemble.runner` —
  :class:`EnsembleResult` + :class:`SeedResult` carry the per-seed
  data the table iterates.
- :mod:`dynamat.gui.widgets.plotting.residual_overlay` — shared
  rendering primitive for the four checkpoint overlays.

Public API
----------
- :class:`ModelBrowserPage`
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QBrush, QColor
from PyQt6.QtWidgets import (
    QAbstractItemView, QComboBox, QFormLayout, QHBoxLayout, QLabel,
    QPushButton, QSplitter, QTabWidget, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from ....base.base_wizard_page import BaseWizardPage
from ....plotting import plot_residual_overlay_arrays

logger = logging.getLogger(__name__)


#: Column ordering for the per-model table.  Each entry is
#: ``(header, key)`` where ``key`` is a dotted accessor consumed by
#: :meth:`ModelBrowserPage._extract_cell`.  Matches the Page 4 +
#: Page 5 vocabulary: five JC parameters then the three assessment
#: medians the user already recognises from the summary headers.
TABLE_COLUMNS: tuple[tuple[str, str], ...] = (
    ("Model",          "label"),
    ("A (MPa)",        "jc_params.A"),
    ("B (MPa)",        "jc_params.B"),
    ("n",              "jc_params.n"),
    ("C",              "jc_params.C"),
    ("m",              "jc_params.m"),
    ("RMSE median",    "summary.RMSE_median"),
    ("CCC median",     "summary.CCC_median"),
    ("Adequacy med.",  "summary.adequacy_ratio_median"),
)

#: (display label, checkpoint filename) for the four progression
#: panels.  Order matters — left-to-right tab order reflects training
#: progression.  Match the notebook cell ``10`` definition exactly so
#: the GUI and notebook stay visually comparable.
CHECKPOINT_STAGES: tuple[tuple[str, str], ...] = (
    ("Phase 1 End (data only)",      "checkpoint_phase1_end.pt"),
    ("Phase 2 Mid (ramp 50%)",       "checkpoint_phase2_mid.pt"),
    ("Phase 3 Start (full weight)",  "checkpoint_phase3_start.pt"),
    ("Final (LR annealed)",          "checkpoint_final.pt"),
)


class ModelBrowserPage(BaseWizardPage):
    """Per-model table linked to a four-checkpoint progression view.

    Parameters
    ----------
    state : CalibrationState
        Shared wizard state.  Reads ``state.training_result`` to
        enumerate models (single-run → one model, ensemble → one per
        seed), ``state.dataset.tests`` for the test combobox, and
        ``state.dataset.elastic_modulus`` for the σ = min(E·ε,
        σ_model) elastic cap applied to predictions.
    ontology_manager, qudt_manager, parent
        Plumbing forwarded to :class:`BaseWizardPage`.

    Attributes
    ----------
    _table : QTableWidget
        Model table.  Single-row selection scopes the right pane.
    _test_combo : QComboBox
        Test selector — populated from ``state.dataset.tests``.
    _compute_btn : QPushButton
        Explicit trigger for the load + predict + render cascade.
        Required because loading four ``.pt`` checkpoints isn't
        instant and the cost shouldn't be eaten silently on every
        row click.
    _tab_widget : QTabWidget
        Four tabs — one per :data:`CHECKPOINT_STAGES` entry.
    _plots : dict[str, BasePlotWidget]
        Keyed by checkpoint filename so the render handler can look
        up the right plot per stage.
    _param_labels : dict[str, QLabel]
        Per-stage label showing ``A / B / n / C / m`` for that
        checkpoint — populated alongside the plots.
    _model_cache : list[dict]
        Parallel to table rows.  Each dict carries ``label`` /
        ``jc_params`` / ``summary`` / ``output_dir`` so the row
        handler doesn't need to walk the result objects again.
    """

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)

        self.setTitle("Model Browser")
        self.setSubTitle(
            "Per-model summary + checkpoint progression — pick a "
            "model, then a test, then Compute Predictions to render "
            "the four training-stage overlays."
        )

        self._table: QTableWidget | None = None
        self._test_combo: QComboBox | None = None
        self._compute_btn: QPushButton | None = None
        self._tab_widget: QTabWidget | None = None
        self._plots: dict[str, Any] = {}
        self._param_labels: dict[str, QLabel] = {}
        self._model_cache: list[dict] = []

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        """Build the left model-table pane + right four-checkpoint tab pane."""
        layout = self._create_base_layout()

        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter, stretch=1)

        # ── Left pane: model table + test selection + compute + JC strip ──
        left_pane = QWidget()
        lp = QVBoxLayout(left_pane)
        lp.setContentsMargins(0, 0, 0, 0)

        table_group = self._create_group_box("Available Models")
        tg = QVBoxLayout(table_group)
        self._build_table(tg)
        lp.addWidget(table_group, stretch=1)

        selector_group = self._create_group_box("Test Selection")
        sg = QFormLayout(selector_group)
        self._test_combo = QComboBox()
        self._test_combo.setToolTip(
            "Pick which dataset test to visualise across all four "
            "training checkpoints.  Re-click Compute Predictions "
            "after switching tests to re-load and re-render."
        )
        sg.addRow("Test:", self._test_combo)
        lp.addWidget(selector_group)

        btn_layout = QHBoxLayout()
        self._compute_btn = QPushButton("Compute Predictions")
        self._compute_btn.setToolTip(
            "Load the four training checkpoints for the selected "
            "model, run the network + JC layer on the selected test, "
            "and render each progression panel."
        )
        self._compute_btn.clicked.connect(self._on_compute_predictions)
        btn_layout.addWidget(self._compute_btn)
        btn_layout.addStretch()
        lp.addLayout(btn_layout)

        param_group = self._create_group_box("JC Parameters by Checkpoint")
        pg = QFormLayout(param_group)
        for label, filename in CHECKPOINT_STAGES:
            value_label = QLabel("—")
            value_label.setStyleSheet("font-family: monospace;")
            self._param_labels[filename] = value_label
            pg.addRow(f"{label}:", value_label)
        lp.addWidget(param_group)

        splitter.addWidget(left_pane)

        # ── Right pane: just the four checkpoint overlay tabs ──
        right_pane = QWidget()
        rp = QVBoxLayout(right_pane)
        rp.setContentsMargins(0, 0, 0, 0)

        self._tab_widget = QTabWidget()
        for label, filename in CHECKPOINT_STAGES:
            self._plots[filename] = self._create_plot(
                tab_widget=self._tab_widget, tab_name=label,
            )
        rp.addWidget(self._tab_widget, stretch=1)

        splitter.addWidget(right_pane)

        # 40 / 60 split — the left pane now carries the table plus
        # the test-selection / compute / JC-params strip, so it
        # needs more breathing room than the table-only version did.
        splitter.setStretchFactor(0, 40)
        splitter.setStretchFactor(1, 60)
        splitter.setSizes([460, 640])

        self._add_status_area()

    def _build_table(self, layout: QVBoxLayout) -> None:
        """Build the per-model table — single-row selection scopes the right pane.

        Sorting is *off by default* and toggled around the populate
        loop in :meth:`_fill_table` to dodge Qt's only-1-row-survives
        bug when ``insertRow`` triggers a resort mid-insert.  Once
        rows are in, sorting flips back on so the user can sort
        interactively.
        """
        headers = [h for h, _ in TABLE_COLUMNS]
        self._table = QTableWidget(0, len(headers))
        self._table.setHorizontalHeaderLabels(headers)
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._table.setSortingEnabled(False)
        # currentCellChanged fires for row *and* column moves; the
        # handler filters to row changes only.
        self._table.currentCellChanged.connect(self._on_row_changed)
        layout.addWidget(self._table)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def _on_page_ready(self) -> None:
        """Populate table + test combobox on every entry.

        The user may navigate back to earlier pages and return with a
        fresh dataset / training run, so the table is repopulated
        unconditionally.  Row 0 is auto-selected to give the user
        something useful (a JC-params strip filled in for at least
        one model) without an extra click; the four overlay plots
        stay empty until Compute Predictions is clicked.
        """
        if not self.state.has_training_result():
            return
        self._populate_from_state()
        self._populate_test_combo()
        if self._table.rowCount() > 0:
            self._table.setCurrentCell(0, 0)

    def _populate_test_combo(self) -> None:
        """Refresh the test combobox while preserving the previous selection."""
        if not self.state.dataset:
            return
        prev = self._test_combo.currentText() if self._test_combo else ""
        self._test_combo.blockSignals(True)
        self._test_combo.clear()
        for test in self.state.dataset.tests:
            self._test_combo.addItem(test.test_id)
        idx = self._test_combo.findText(prev)
        if idx >= 0:
            self._test_combo.setCurrentIndex(idx)
        self._test_combo.blockSignals(False)

    # ------------------------------------------------------------------
    # Population
    # ------------------------------------------------------------------

    def _populate_from_state(self) -> None:
        """Build the model list from state and fill the table.

        Single-run paths emit one entry; ensemble paths emit one entry
        per surviving seed.  Each model record carries the
        ``output_dir`` so the checkpoint loader knows where to look —
        for single runs that's ``state.output_dir``; for ensembles
        each :class:`SeedResult` has its own ``output_dir``.
        """
        result = self.state.training_result
        models: list[dict] = []

        if hasattr(result, "seed_results"):
            # EnsembleResult — iterate per-seed.
            for sr in result.seed_results:
                tr = getattr(sr, "training_result", None)
                models.append({
                    "label": getattr(sr, "label", f"seed_{sr.seed_index}"),
                    "jc_params": getattr(tr, "jc_params", {}) or {},
                    "summary": (getattr(sr, "assessment", {}) or {}).get("summary", {}),
                    "output_dir": Path(sr.output_dir) if getattr(sr, "output_dir", None) else None,
                })
        elif result is not None:
            # Single TrainingResult — collapse to one row.  The
            # cohort-wide assessment lives on state for single-run
            # pipelines; output_dir lives on state too.
            assessment = self.state.assessment or {}
            models.append({
                "label": "single_run",
                "jc_params": getattr(result, "jc_params", {}) or {},
                "summary": assessment.get("summary", {}),
                "output_dir": Path(self.state.output_dir) if self.state.output_dir else None,
            })

        self._model_cache = models
        self._fill_table(models)

    def _fill_table(self, models: list[dict]) -> None:
        """Write the model dicts into the table widget.

        Sorting toggled off during the insert loop to avoid the
        only-1-row-survives bug noted in :meth:`_build_table`.  Once
        rows are in, top / bottom CCC rows are tinted green / red so
        the user can spot best- and worst-performing seeds at a
        glance without sorting the table manually.
        """
        self._table.setSortingEnabled(False)
        self._table.setRowCount(0)
        for model in models:
            row = self._table.rowCount()
            self._table.insertRow(row)
            for col, (_, key) in enumerate(TABLE_COLUMNS):
                self._table.setItem(
                    row, col, QTableWidgetItem(self._extract_cell(model, key)),
                )
        self._apply_ccc_highlights(models)
        self._table.resizeColumnsToContents()
        self._table.setSortingEnabled(True)

    def _apply_ccc_highlights(self, models: list[dict]) -> None:
        """Tint top / bottom CCC rows green / red for fast visual scan.

        Skipped entirely when only one model is in play (single-run
        view, or an early-aborted ensemble) since highlighting a
        single row carries no comparative information.  For larger
        ensembles ``k = max(1, min(3, N // 4))`` rows are tinted on
        each end — a 12-seed run gets 3 green + 3 red, a 4-seed run
        gets 1 each.
        """
        n = len(models)
        if n < 2:
            return

        ranked = []
        for idx, model in enumerate(models):
            ccc = (model.get("summary") or {}).get("CCC_median")
            if ccc is None:
                continue
            try:
                ranked.append((idx, float(ccc)))
            except (TypeError, ValueError):
                continue
        if len(ranked) < 2:
            return

        ranked.sort(key=lambda x: x[1])
        k = max(1, min(3, n // 4 or 1))
        worst = {idx for idx, _ in ranked[:k]}
        best = {idx for idx, _ in ranked[-k:]}
        # If best / worst overlap (very small ensemble) the green wins
        # so the user still sees a "this is the top" signal.
        worst -= best

        green = QBrush(QColor(46, 125, 50, 80))   # subtle green tint
        red = QBrush(QColor(198, 40, 40, 80))     # subtle red tint
        for row in best:
            for col in range(self._table.columnCount()):
                item = self._table.item(row, col)
                if item:
                    item.setBackground(green)
        for row in worst:
            for col in range(self._table.columnCount()):
                item = self._table.item(row, col)
                if item:
                    item.setBackground(red)

    def _extract_cell(self, model: dict, key: str) -> str:
        """Format one model attribute for table display.

        Supports dotted paths (``jc_params.A`` / ``summary.RMSE_median``)
        and applies a sensible default precision per known key.  Unknown
        keys fall back to ``str(value)`` so adding new columns doesn't
        require touching this routine.
        """
        head, _, tail = key.partition(".")
        if tail:
            container = model.get(head, {}) or {}
            value = container.get(tail)
        else:
            value = model.get(head)

        if value is None:
            return "—"
        if isinstance(value, str):
            return value
        try:
            if key in ("jc_params.A", "jc_params.B", "summary.RMSE_median"):
                return f"{value:.1f}"
            if key in ("jc_params.n", "jc_params.m", "summary.adequacy_ratio_median"):
                return f"{value:.3f}"
            if key == "jc_params.C":
                return f"{value:.4f}"
            if key == "summary.CCC_median":
                return f"{value:.4f}"
            return f"{value:.3f}"
        except (TypeError, ValueError):
            return str(value)

    # ------------------------------------------------------------------
    # Row selection → reset the right pane to "needs compute"
    # ------------------------------------------------------------------

    def _on_row_changed(
        self,
        current_row: int,
        current_col: int,
        previous_row: int,
        previous_col: int,
    ) -> None:
        """Wipe the four plots + JC strip when the user picks a new model.

        ``currentCellChanged`` fires for row *and* column moves;
        ignore column-only moves.  Wiping (rather than auto-running
        ``_on_compute_predictions``) keeps the heavy checkpoint-load
        step behind an explicit click.
        """
        if current_row == previous_row:
            return
        if current_row < 0 or current_row >= len(self._model_cache):
            return
        for plot in self._plots.values():
            if plot:
                plot.clear()
                plot.refresh()
        for label in self._param_labels.values():
            label.setText("—")
        self.set_status(
            f"Selected {self._model_cache[current_row].get('label', '?')} — "
            "click Compute Predictions to render"
        )

    # ------------------------------------------------------------------
    # Compute / render
    # ------------------------------------------------------------------

    def _on_compute_predictions(self) -> None:
        """Load checkpoints + predict + render — one call per checkpoint.

        Walks :data:`CHECKPOINT_STAGES` in order, loading each
        checkpoint from the active model's ``output_dir`` and
        rendering the resulting σ_obs / σ_NN / σ_JC overlay into the
        matching tab.  Missing checkpoint files surface as a "not
        found" title on the corresponding tab; load / predict errors
        log a warning and leave the cleared canvas.
        """
        if not self.state.has_training_result():
            self.show_warning("No Results", "No training results in state yet.")
            return
        if not self.state.dataset:
            self.show_warning("No Dataset", "Dataset not loaded.")
            return

        row = self._table.currentRow() if self._table else -1
        if row < 0 or row >= len(self._model_cache):
            self.show_warning(
                "No Model Selected", "Select a row in the model table first.",
            )
            return
        model = self._model_cache[row]
        artefact_dir = model.get("output_dir")
        if artefact_dir is None or not Path(artefact_dir).exists():
            self.show_warning(
                "No Artefacts",
                f"Could not locate the artefact directory for "
                f"{model.get('label', '?')}.",
            )
            return

        test_id = self._test_combo.currentText() if self._test_combo else ""
        test = self._find_test(test_id)
        if test is None:
            self.show_warning("Test Missing", f"Test {test_id} not found in dataset.")
            return

        # Import torch lazily — the page module itself should import
        # cheaply (the wizard constructs all pages on init).  Same
        # rationale as the training_worker's lazy torch import.
        try:
            import torch
            from dynamat.models.JC_PINN.forward.checkpoint import load_constitutive_model
            from dynamat.models.JC_PINN._elastic import elastic_cap_array
        except ImportError as e:
            self.show_warning(
                "PyTorch Missing",
                f"Could not import PyTorch / JC-PINN modules: {e}",
            )
            return

        device = "cpu"
        device_t = torch.device(device)
        eps_t = torch.tensor(test.strain,      dtype=torch.float32, device=device_t)
        edot_t = torch.tensor(test.strain_rate, dtype=torch.float32, device=device_t)
        Ts_t = torch.tensor(test.T_star,        dtype=torch.float32, device=device_t)
        E_mpa = getattr(self.state.dataset, "elastic_modulus", None)

        rendered = 0
        for label, filename in CHECKPOINT_STAGES:
            plot = self._plots.get(filename)
            if plot is None:
                continue
            ckpt_path = artefact_dir / filename
            if not ckpt_path.exists():
                plot.clear()
                plot.set_title(f"{label} — not found")
                plot.refresh()
                self._param_labels[filename].setText("(not found)")
                continue

            try:
                net, jc = load_constitutive_model(ckpt_path, device=device)
                with torch.no_grad():
                    sigma_nn = net(eps_t, edot_t, Ts_t).cpu().numpy()
                    sigma_jc = jc(eps_t, edot_t, Ts_t).cpu().numpy()
                sigma_nn = elastic_cap_array(sigma_nn, test.strain, E_mpa)
                sigma_jc = elastic_cap_array(sigma_jc, test.strain, E_mpa)

                ckpt = torch.load(
                    ckpt_path, map_location=device, weights_only=False,
                )
                jc_p = ckpt.get("jc_params", {}) or {}
                self._param_labels[filename].setText(self._format_jc_params(jc_p))

                # Strip the parenthesized suffix ("(data only)",
                # "(LR annealed)", …) from the stage label when used
                # in-plot — the tab title already carries the full
                # form, and the suffix duplicates that context inside
                # the plot area where horizontal real estate is
                # scarce.  The clean prefix ("Phase 1 End", "Final",
                # …) is what the user actually needs to identify
                # which checkpoint the canvas is showing.
                short_label = label.split("(", 1)[0].strip()
                plot_residual_overlay_arrays(
                    plot,
                    strain=test.strain,
                    sigma_obs=test.stress,
                    sigma_nn=sigma_nn,
                    sigma_jc=sigma_jc,
                    in_window=test.w_point if hasattr(test, "w_point") else None,
                    title=f"{short_label} — {test.test_id}",
                )
                rendered += 1
            except Exception as e:
                logger.warning(
                    "Failed to render checkpoint %s for %s on %s: %s",
                    filename, model.get("label", "?"), test.test_id, e,
                )
                plot.clear()
                plot.set_title(f"{label} — error: {e}")
                plot.refresh()
                self._param_labels[filename].setText("(error)")

        self.set_status(
            f"{model.get('label', '?')} · {test.test_id}: "
            f"rendered {rendered} / {len(CHECKPOINT_STAGES)} checkpoints"
        )

    def _format_jc_params(self, jc_p: dict) -> str:
        """One-line A/B/n/C/m summary for the JC-params strip."""
        try:
            return (
                f"A={jc_p['A']:.0f}  B={jc_p['B']:.0f}  "
                f"n={jc_p['n']:.3f}  C={jc_p['C']:.4f}  m={jc_p['m']:.3f}"
            )
        except (KeyError, TypeError):
            return "(unavailable)"

    def _find_test(self, test_id: str):
        """Locate a test in ``state.dataset.tests`` by id, ``None`` on miss."""
        if not self.state.dataset:
            return None
        for test in self.state.dataset.tests:
            if test.test_id == test_id:
                return test
        return None

    # ------------------------------------------------------------------
    # BaseWizardPage hooks
    # ------------------------------------------------------------------

    def validatePage(self) -> bool:
        """Informational page — always allow advancing."""
        return True

    def _clear_display(self) -> None:
        """Reset every widget so a stale view doesn't linger after restart."""
        if self._table:
            self._table.setRowCount(0)
        if self._test_combo:
            self._test_combo.clear()
        for plot in self._plots.values():
            if plot:
                plot.clear()
        for label in self._param_labels.values():
            label.setText("—")
        self._model_cache = []
