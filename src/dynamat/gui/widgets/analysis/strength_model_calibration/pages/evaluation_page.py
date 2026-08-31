"""Evaluation Page — Parameter card, training diagnostics, export.

Role
----
Page 4 of the Strength-Model Calibration Wizard.  Surfaces the headline JC
parameter values and seven visualization tabs — the four
training-diagnostic plots that come directly out of
``epoch_metrics.csv`` (Loss Curves, JC Trajectories, RMSE Tracking,
Parameter Position in bounds) plus three end-of-run snapshots
(Aggregate Stress-Strain, Parameter Uncertainty, Parameter
Correlation).  Mirrors the
convergence figure block of
``notebooks/JC-PINN/JC_PINN_Calibration.ipynb`` (cell ``32bd5925``).

The page is two columns, never three: every read-only summary reads
down the left pane — parameter card, assessment summary, then the
loss-trajectory table — and the right pane is nothing but the tab
stack.  The loss-trajectory table is the training log itself, one row
per logged epoch at the run's own ``log_interval`` cadence — epoch,
phase, the five raw loss terms the figure plots (``L_data``,
``L_phys``, ``L_model_direct``, ``L_phys_off``, ``L_bound``), and the
model's parameter values at that epoch — with a status line under it
naming the epoch ``best_data`` latched at and its ``lambda_phys`` ramp
fraction.  Reading the whole run rather than four boundary rows is the
point: once a run is reloaded there is no training-progress page to go
back to, and this table is the only view of what the log said.  Its
parameter columns are read off the log's own column order rather than
from the GUI's active model, for the same reason — a reloaded
Zerilli-Armstrong run has no dataset attached, so ``state.model``
would answer Johnson-Cook and the table would show five empty
columns.  Losses are shown in the figure's own raw units and no
others: an ``sqrt(L_phys_off)``-in-MPa column and the live lambda
weights used to sit here and read as quantities unrelated to anything
plotted.  It sits beside the tabs rather than
inside the Loss Curves tab because it is a run summary, not a view of
one figure: the figure alone cannot show that the snapshot the export
path prefers was taken at a fraction of the target physics
weight — a live defect, see ``docs/SS316_PINN_CAMPAIGN.md`` §4.6.
Both the table and the status line are rendered from the headless
:mod:`dynamat.models.calibration.pinn.assessment.latch` module.

The per-test metrics table + assessor scatter plots used to live
here; they moved to :class:`ModelAssessorPage` (Page 5) so this page
stays focused on "did training converge?" while Page 5 owns "how does
the fit look per test?".  The Assessment Summary header is kept on
both pages — same numbers, deliberate redundancy so the user has the
medians visible while reviewing either view.

Ontology Terms
--------------
None directly read or written by this page UI code.  Parameter card
labels come from the :class:`TrainingResult` / :class:`EnsembleResult`
dataclasses; the export delegates ontology emission to
:func:`dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_writer.export_calibration_session`.

Related Modules
---------------
- :mod:`.model_assessor_page` — Page 5; owns the per-test metrics
  table and feeds its scatter / histogram plots from the same
  ``state.assessment`` (or ensemble median-seed fallback) this page's
  summary labels read.
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_writer`
  — :func:`export_calibration_session` invoked from the dedicated
  Export page (Save Parameter Card button no longer lives here).
- :mod:`dynamat.models.calibration.pinn.assessment.latch` —
  :func:`read_epoch_metrics` / :func:`loss_trajectory` /
  :func:`latch_report` / :func:`format_latch_line` back the left
  pane's loss-trajectory table + status line.
- :mod:`dynamat.models.calibration.pinn.assessment.run_battery` —
  :func:`checkpoint_epochs` supplies the per-stage epochs the latch
  report needs.

Public API
----------
- :class:`EvaluationPage`
"""

import csv
import logging
import math
from pathlib import Path
from collections.abc import Sequence
from typing import Any

from PyQt6.QtWidgets import (
    QVBoxLayout, QHBoxLayout, QComboBox, QLabel, QPushButton, QDialog,
    QGridLayout, QScrollArea, QTableWidget, QTableWidgetItem,
    QTabWidget, QWidget, QAbstractItemView, QSplitter,
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor

from dynamat.gui.widgets.visualization.aggregate_dialog import (
    AggregateConfig, AggregateSettingsDialog,
)

from ....base.base_wizard_page import BaseWizardPage
from ...shared.components import SignalSpec, multi_signal_specs
from .._table_items import fit_table_height
from ..widgets.model_browser_widget import ModelBrowserWidget
from ._aggregate_overlay import (
    AggregateSeries, decade_series, render_aggregate, seed_config,
)

logger = logging.getLogger(__name__)

# Model-keyed epoch_metrics.csv column names mapped to their model-agnostic
# canonical form, applied on CSV parse so the plotting code can address a
# single canonical key (``RMSE_MODEL`` etc.) regardless of which model the run
# trained.  The on-disk columns are keyed per model (``RMSE_JC`` / ``RMSE_ZA``,
# the JC names being the original pre-rename schema) so JC and ZA epoch logs
# stay distinct siblings; this folds either back to canonical for display.  The
# brief interim ``RMSE_MODEL`` column (runs written during the agnostic-column
# window) maps to itself by identity and so loads unchanged.
_LEGACY_EPOCH_COLUMNS: dict[str, str] = {
    # Johnson-Cook (== original pre-rename names)
    "lambda_jc_direct": "lambda_model_direct",
    "L_jc_direct_raw": "L_model_direct_raw",
    "L_jc_direct_norm": "L_model_direct_norm",
    "EMA_jc_direct": "EMA_model_direct",
    "RMSE_JC": "RMSE_MODEL",
    # Zerilli-Armstrong
    "lambda_za_direct": "lambda_model_direct",
    "L_za_direct_raw": "L_model_direct_raw",
    "L_za_direct_norm": "L_model_direct_norm",
    "EMA_za_direct": "EMA_model_direct",
    "RMSE_ZA": "RMSE_MODEL",
}

# Position-indexed plot palette for calibration parameters.  The first five
# colours match the historical Johnson-Cook A/B/n/C/m palette (so JC renders
# unchanged); the trailing colours extend it for Zerilli-Armstrong's 6th/7th
# parameter.  Indexed by parameter position, not name, so any model's
# ``param_names`` colours consistently.
_PARAM_PALETTE: tuple[str, ...] = (
    "#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#000000",
    "#ff7f0e", "#17becf", "#8c564b",
)


def _param_color(index: int) -> str:
    """Plot colour for the parameter at ``index`` (wraps the palette)."""
    return _PARAM_PALETTE[index % len(_PARAM_PALETTE)]


# Loss-trajectory table schema for the left pane's summary: (header,
# TrajectoryRow key, format spec).  Identifies the row; the loss and
# parameter columns follow, built per-model by
# ``EvaluationPage._loss_trajectory_columns``.
_LOSS_TRAJECTORY_PREFIX: tuple[tuple[str, str, str], ...] = (
    ("Stage", "label", "{}"),
    ("Epoch", "epoch", "{:d}"),
    ("Phase", "phase", "{:d}"),
)

# Display headers for the five raw loss terms, keyed by their
# ``latch.TRAJECTORY_LOSS_COLUMNS`` name.  The table mirrors the
# figure: same five series, same raw (un-normalised) units, same
# order, so a row reads as a slice through the plotted curves.  The
# EMA normalizer makes the ``*_norm`` columns scale-free, which is why
# only the raw ones are shown.  Any column added to the latch constant
# without a header here renders under its canonical name.
#: Group-box title for the trajectory table before a run is read; the
#: populate path appends the cadence actually on screen.
_LOSS_GROUP_TITLE = "Loss Trajectory"

#: Row-count ceiling for the trajectory table.  The trainer logs every
#: epoch, so a 20k-epoch run is a 20k-row CSV; a QTableWidget of that
#: size costs seconds to build and to auto-size.  When the run's own
#: ``log_interval`` cadence still exceeds this, the stride widens
#: further and the group-box title says which cadence is on screen —
#: a silently truncated log would read as a short run.
_MAX_TRAJECTORY_ROWS = 1000

#: Floor for the trajectory table inside the scrolled left column.  The
#: three blocks above it are sized to their content, so without a floor
#: this one — the only elastic block — collapses toward its header when
#: the column is short.  ~10 rows plus the header: enough to read a
#: phase transition without scrolling.
_LOSS_TABLE_MIN_HEIGHT_PX = 320

#: Console-progress cadence assumed when the run's config is not in
#: state (a reloaded run whose config was not restored).  Matches
#: ``PINNConfig.log_interval``'s default.
_DEFAULT_LOG_INTERVAL = 100

_LOSS_TRAJECTORY_HEADERS: dict[str, str] = {
    "L_data_raw": "L_data",
    "L_phys_raw": "L_phys",
    "L_model_direct_raw": "L_model_direct",
    "L_phys_off_raw": "L_phys_off",
    "L_bound_raw": "L_bound",
}

# Checkpoint stages the latch status line reports on, in the order
# ``latch_report`` returns them.  ``best_data`` leads because it is
# the stage that latches mid-curriculum (campaign §4.6) and the one
# the forward-export path prefers by default.
_LATCH_STAGE_FILES: tuple[tuple[str, str], ...] = (
    ("best_data",  "checkpoint_best_data.pt"),
    ("best_phys",  "checkpoint_best_phys.pt"),
    ("best_clean", "checkpoint_best_clean.pt"),
    ("final",      "checkpoint_final.pt"),
)

# Status-line styling for the latch report.  A mid-curriculum latch is
# a real defect signal, not a note.
_LATCH_STYLE_OK = "color: #cccccc; font-style: italic; padding: 4px;"
_LATCH_STYLE_WARN = (
    "color: #ffb300; font-weight: bold; padding: 4px; "
    "border: 1px solid #ef6c00;"
)


# Per-parameter identifiability flag -> table-cell foreground colour.
_IDENTIFIABILITY_COLORS: dict[str, str] = {
    "identified": "#2e7d32",        # green
    "prior_dominated": "#ef6c00",   # orange (pinned to a bound)
    "poorly_identified": "#ef6c00",  # orange (large relative SE)
    "unidentifiable": "#c62828",    # red (collinear direction)
}


def _stack_seed_column(
    all_seeds: list[dict],
    column: str,
) -> tuple[Any, Any] | None:
    """Stack one column from N per-seed CSV dicts into a 2-D array.

    Returns ``(epochs, values)`` where ``epochs`` is the common
    epoch axis (clipped to the shortest seed's length) and
    ``values`` is a ``(n_seeds, n_epochs)`` numpy array with one
    row per seed.  ``None`` if the column is missing on every
    seed or the seed list is empty.

    The clipping handles seeds that converged early — the shortest
    seed defines the longest common epoch range so per-epoch
    aggregation (median, mean, IQR) operates on consistent slices.
    """
    import numpy as np

    rows: list[Any] = []
    epoch_lengths: list[int] = []
    for cols in all_seeds:
        arr = cols.get(column)
        epochs = cols.get("epoch")
        if arr is None or epochs is None:
            continue
        rows.append(arr)
        epoch_lengths.append(len(epochs))
    if not rows:
        return None
    n_epochs = min(epoch_lengths)
    if n_epochs == 0:
        return None
    stacked = np.array([r[:n_epochs] for r in rows], dtype=float)
    # Take the first seed's epoch axis (every seed agrees on the
    # epoch numbering for the common prefix).
    epochs_axis = all_seeds[0]["epoch"][:n_epochs]
    return epochs_axis, stacked


class EvaluationPage(BaseWizardPage):
    """Model evaluation + export page.

    Features:
    - JC parameter card (values, SE, sigmoid, identifiability)
    - Per-test assessment table (RMSE, CCC, adequacy)
    - Visualization tabs: stress-strain, surfaces, residuals, convergence, ensemble
    - Export button for TTL + JSON output (bespoke today; rewritten in Commit B)
    """

    def __init__(self, state, ontology_manager, qudt_manager=None, parent=None):
        super().__init__(state, ontology_manager, qudt_manager, parent)

        self.setTitle("Evaluation")
        self.setSubTitle("Review fitted parameters, quality metrics, and save results.")

        self._param_table: QTableWidget | None = None
        self._ident_label: QLabel | None = None
        self._summary_labels: dict[str, QLabel] = {}
        self._viz_tabs: QTabWidget | None = None
        self._plots: dict[str, Any] = {}
        self._agg_settings_btn: QPushButton | None = None
        self._agg_group_combo: QComboBox | None = None
        # Aggregate reducer settings — seeded from the data on first
        # render, then edited via the shared AggregateSettingsDialog (the
        # same dialog the Visualize tab + JC Fit Summary page use).
        self._agg_config: "AggregateConfig | None" = None
        # Tracked matplotlib colorbar reference for the Parameter
        # Correlation heatmap.  Colorbar axes live outside the
        # plot widget's tracked-axes list, so each re-render would
        # otherwise append a fresh colorbar and stack them — same
        # pattern handled on the OOD Surfaces page.
        self._param_correlation_cbar = None
        # Shared model browser — instantiated for ensemble runs, the
        # left pane hides its containing group on single-seed.  Drives
        # every plot via the ``model_selected`` signal.
        self._browser: ModelBrowserWidget | None = None
        self._browser_group: Any = None
        # Keyed by ``(absolute_path, mtime_ns)`` so live-CSV updates
        # during training auto-invalidate, but identical-file reads
        # across the 4 diagnostic-plot methods within a single
        # render hit the cache.  See :meth:`_load_epoch_metrics_cached`.
        self._epoch_metrics_cache: dict[tuple[str, int], dict] = {}
        # Loss-trajectory group + its table and latch status line, foot
        # of the left pane.  Built in :meth:`_build_loss_trajectory`;
        # the group's title carries the sampled cadence.
        self._loss_group: Any = None
        self._loss_table: QTableWidget | None = None
        self._latch_label: QLabel | None = None
        # Checkpoint-epoch memo for the latch line — reading three
        # ``.pt`` files (~20 MB) on every ``_refresh_all_views`` would
        # be pure waste.  Keyed by ``(artefact_dir, csv_mtime_ns)`` so
        # a live training run still re-reads.
        self._latch_epoch_cache: dict[tuple[str, int], dict[str, int | None]] = {}

    def _setup_ui(self) -> None:
        """Build the left summary pane + right 7-tab diagnostic pane."""
        layout = self._create_base_layout()

        # Horizontal split: every read-only summary on the left,
        # visualization tabs on the right.  Two columns exactly — the
        # loss-trajectory table used to open a third inside the Loss
        # Curves tab, which made the page read as summary / table /
        # figure with no obvious reason why one table sat in the tab
        # stack and the rest did not.  Same pattern as the
        # dataset-exploration page (Page 2) so the plots get full
        # vertical real estate instead of being clamped under the
        # tables.
        splitter = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(splitter, stretch=1)

        # ── Left pane: model browser + parameter card + summary ──
        # Scrolled, because the four blocks in this column were
        # competing for one viewport's worth of height.  On an ensemble
        # run each of the top three has real content — a row per seed,
        # a row per parameter, three summary figures — and a plain
        # QVBoxLayout resolved the contest by squeezing all of them into
        # their own two-or-three-row scrollboxes, so the column read as
        # four scrollbars instead of four tables.  Now each bounded
        # block renders whole (``fit_table_height``) and the *column*
        # scrolls; only the loss trajectory, whose row count is
        # unbounded, keeps an internal scroll.  Same idiom as
        # BranchDecompositionPage's left pane.
        left_pane = QScrollArea()
        left_pane.setWidgetResizable(True)
        left_pane.setFrameShape(QScrollArea.Shape.NoFrame)
        left_pane.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff,
        )
        left_content = QWidget()
        left_pane.setWidget(left_content)
        lp = QVBoxLayout(left_content)
        lp.setContentsMargins(0, 0, 0, 0)

        # Model browser — first on the left panel.  Visibility is
        # toggled in ``_on_page_ready`` based on
        # ``state.is_ensemble()``: ensemble runs show the per-model
        # table + Ensemble (median) row; single-seed runs hide the
        # group entirely.
        self._browser_group = self._create_group_box("Available Models")
        bg = QVBoxLayout(self._browser_group)
        self._browser = ModelBrowserWidget(self.state)
        # Show every seed row rather than a two-row peephole; the
        # widget re-fits on each populate.
        self._browser.set_auto_height()
        self._browser.model_selected.connect(self._on_model_selected)
        bg.addWidget(self._browser)
        lp.addWidget(self._browser_group)

        param_group = self._create_group_box("Parameter Card")
        param_layout = QVBoxLayout(param_group)
        self._build_param_card(param_layout)
        lp.addWidget(param_group)

        summary_group = self._create_group_box("Assessment Summary")
        summary_layout = QGridLayout(summary_group)
        self._build_summary(summary_layout)
        lp.addWidget(summary_group)

        # Loss trajectory closes the column and takes the slack the
        # per-test table used to occupy (that table moved to Page 5,
        # ModelAssessorPage, with the Compute Metrics button).  It is
        # the only *unbounded* block here — one row per logged epoch, up
        # to 1000 — so it keeps its internal scroll behind a minimum
        # height and takes the stretch when the viewport has room to
        # give.  No action buttons on this page either: Save Parameter
        # Card moved to the Export page.
        lp.addWidget(self._build_loss_trajectory(), stretch=1)

        splitter.addWidget(left_pane)

        # ── Right pane: visualization tabs ──
        right_pane = QWidget()
        rp = QVBoxLayout(right_pane)
        rp.setContentsMargins(0, 0, 0, 0)

        self._viz_tabs = QTabWidget()
        self._build_viz_tabs()
        rp.addWidget(self._viz_tabs, stretch=1)

        splitter.addWidget(right_pane)

        # 40 / 60 split — the left pane was 30% while it held only the
        # param card and the summary header; the nine-column loss
        # trajectory needs the same width Page 2's manifest table gets.
        # Still plot-favouring, and the splitter is draggable when a
        # run's stage labels push the table wider.
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 6)
        splitter.setSizes([440, 660])

        self._add_status_area()

    def _build_param_card(self, layout: QVBoxLayout) -> None:
        """Build parameter card table.

        Rows are seeded from the active model's parameters (Johnson-Cook's
        five until a dataset is attached); the update path resizes to the
        resolved model's count when results arrive.
        """
        names = self.state.param_names()
        units = self.state.param_units()
        self._param_table = QTableWidget(len(names), 4)
        self._param_table.setHorizontalHeaderLabels(["Parameter", "Value", "± SE", "Sigmoid"])
        self._param_table.horizontalHeader().setStretchLastSection(True)
        self._param_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)

        for row, (name, unit) in enumerate(zip(names, units)):
            label = f"{name} ({unit})" if unit != "—" else name
            self._param_table.setItem(row, 0, QTableWidgetItem(label))
            self._param_table.setItem(row, 1, QTableWidgetItem("—"))
            self._param_table.setItem(row, 2, QTableWidgetItem("—"))
            self._param_table.setItem(row, 3, QTableWidgetItem("—"))

        # Fit rather than the old 180 px cap: that number was sized for
        # Johnson-Cook's five rows and clipped the sixth and seventh on
        # a Zerilli-Armstrong run.  Re-fitted in ``_update_param_card``
        # whenever the active model changes the row count.
        fit_table_height(self._param_table)
        layout.addWidget(self._param_table)

        self._ident_label = QLabel("")
        layout.addWidget(self._ident_label)

    def _build_summary(self, layout: QGridLayout) -> None:
        """Build summary metrics grid."""
        metrics = [
            ("RMSE (median)", "rmse"),
            ("CCC (median)", "ccc"),
            ("Adequacy Ratio", "adequacy"),
        ]
        for col, (label, key) in enumerate(metrics):
            layout.addWidget(QLabel(f"{label}:"), 0, col * 2)
            value_label = QLabel("—")
            value_label.setStyleSheet("font-weight: bold;")
            self._summary_labels[key] = value_label
            layout.addWidget(value_label, 0, col * 2 + 1)

    def _loss_trajectory_columns(
        self, param_names: Sequence[str] | None = None,
    ) -> list[tuple[str, str, str, str]]:
        """Table schema as ``(header, section, key, format)`` tuples.

        ``section`` is ``"row"`` / ``"loss"`` / ``"param"``, naming
        which part of a :class:`latch.TrajectoryRow` the key indexes.

        Parameters
        ----------
        param_names : sequence of str, optional
            Parameter columns to append.  The populate path passes the
            names read off the log itself
            (:func:`latch.param_columns`), which is the only source
            that survives a reload: ``state.model`` resolves through
            ``dataset.model`` and falls back to Johnson-Cook when no
            dataset is attached, so a reloaded Zerilli-Armstrong run
            would otherwise be given ``A``/``B``/``n``/``C``/``m`` and
            render five em-dashes.  Default falls back to the active
            model, which is all that is known at build time.
        """
        from dynamat.models.calibration.pinn.assessment import latch as latch_mod

        names = (
            tuple(param_names)
            if param_names is not None
            else self.state.param_names()
        )
        columns = [
            (header, "row", key, fmt)
            for header, key, fmt in _LOSS_TRAJECTORY_PREFIX
        ]
        columns += [
            (_LOSS_TRAJECTORY_HEADERS.get(key, key), "loss", key, "{:.4g}")
            for key in latch_mod.TRAJECTORY_LOSS_COLUMNS
        ]
        columns += [(name, "param", name, "{:.4g}") for name in names]
        return columns

    def _build_loss_trajectory(self) -> Any:
        """Build the Loss Trajectory group: table + latch status line.

        The table is the logger's own view of the run — epoch, phase,
        the five raw loss terms the figure plots, and the parameter
        values at that epoch — and the line under it names which epoch
        each checkpoint stage latched at.  Both are run-level facts, so
        they live in the left summary column rather than inside the
        Loss Curves tab.

        Returns
        -------
        QGroupBox
            The assembled group, for the caller to place.  Its title
            carries the sampled cadence once a run is read.
        """
        self._loss_group = self._create_group_box(_LOSS_GROUP_TITLE)
        layout = QVBoxLayout(self._loss_group)

        columns = self._loss_trajectory_columns()
        self._loss_table = QTableWidget(0, len(columns))
        self._loss_table.setHorizontalHeaderLabels(
            [header for header, _, _, _ in columns],
        )
        self._loss_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers,
        )
        self._loss_table.horizontalHeader().setStretchLastSection(True)
        self._loss_table.setToolTip(
            "The training log itself, one row per logged epoch at the "
            "cadence named in the group title: the same five raw loss "
            "terms the Loss Curves figure plots, in the same units, "
            "and the model parameters at that epoch.  Phase starts "
            "and the final epoch are always included and labelled."
        )
        # The one block on this column that keeps an internal scroll —
        # its row count is the run length, not a fixed schema.  The
        # floor is what makes it readable inside a scrolled column:
        # without it the group collapses toward its header when the
        # blocks above are sized to their content, which is the state
        # this layout change exists to fix.
        self._loss_table.setMinimumHeight(_LOSS_TABLE_MIN_HEIGHT_PX)
        layout.addWidget(self._loss_table, stretch=1)

        self._latch_label = QLabel("")
        self._latch_label.setWordWrap(True)
        self._latch_label.setStyleSheet(_LATCH_STYLE_OK)
        layout.addWidget(self._latch_label)

        return self._loss_group

    def _build_viz_tabs(self) -> None:
        """Build the seven visualization tabs (4 training + 3 snapshot).

        Mirrors the convergence-figure block of
        ``notebooks/JC-PINN/JC_PINN_Calibration.ipynb`` (cell
        ``32bd5925``): the first four panels read the same
        ``epoch_metrics.csv`` and provide complementary views on the
        same training run.  The trailing three (Aggregate Stress-
        Strain, Parameter Uncertainty, Parameter Correlation) show
        the end state of the run rather than its evolution.  Per-test
        metrics + per-test stress/residual/surface plots have moved
        (or will move) to dedicated downstream pages in the
        evaluation workflow.
        """
        # Loss Curves is a plain figure tab — the trajectory table and
        # the latch line that used to sit beside it here moved to the
        # left summary column (:meth:`_build_loss_trajectory`), which
        # is where the rest of the page's run-level numbers already
        # read.
        self._plots["losses"] = self._create_plot(
            tab_widget=self._viz_tabs, tab_name="Loss Curves",
        )
        self._plots["jc_trajectories"] = self._create_plot(
            tab_widget=self._viz_tabs, tab_name="Parameter Trajectories",
        )
        self._plots["rmse_tracking"] = self._create_plot(
            tab_widget=self._viz_tabs, tab_name="RMSE Tracking",
        )
        self._plots["param_position"] = self._create_plot(
            tab_widget=self._viz_tabs, tab_name="Parameter Position",
        )
        # Two notebook-parity snapshots that complement the four
        # training-trajectory tabs above — they show the *end* state
        # of the run rather than its evolution.  The aggregate tab is a
        # composite — a settings button above the plot — so the
        # Aggregate… dialog lives with the view it controls.
        agg_tab = QWidget()
        agg_layout = QVBoxLayout(agg_tab)
        agg_layout.setContentsMargins(0, 0, 0, 0)
        agg_btn_row = QHBoxLayout()
        self._agg_settings_btn = QPushButton("Aggregate…")
        self._agg_settings_btn.setToolTip(
            "Control how the aggregate stress-strain band is reduced — "
            "statistic, trim, smoothing, coverage gating, grid, and "
            "display toggles."
        )
        self._agg_settings_btn.clicked.connect(self._on_aggregate_settings)
        agg_btn_row.addWidget(self._agg_settings_btn)
        agg_btn_row.addWidget(QLabel("Grouping:"))
        self._agg_group_combo = QComboBox()
        self._agg_group_combo.addItem("All tests", False)
        self._agg_group_combo.addItem("By strain-rate decade", True)
        self._agg_group_combo.setToolTip(
            "All tests: one observed band + NN / model medians over the cohort.\n"
            "By strain-rate decade: a separate observed band (solid) + NN "
            "(dashed) + model (dotted) median per 10ⁿ–10ⁿ⁺¹ /s decade, "
            "coloured by rate."
        )
        self._agg_group_combo.currentIndexChanged.connect(self._on_grouping_changed)
        agg_btn_row.addWidget(self._agg_group_combo)
        agg_btn_row.addStretch()
        agg_layout.addLayout(agg_btn_row)
        self._plots["aggregate_ss"] = self._create_plot(layout=agg_layout)
        self._viz_tabs.addTab(agg_tab, "Aggregate Stress-Strain")
        self._plots["param_uncertainty"] = self._create_plot(
            tab_widget=self._viz_tabs, tab_name="Parameter Uncertainty",
        )
        self._plots["param_correlation"] = self._create_plot(
            tab_widget=self._viz_tabs, tab_name="Parameter Correlation",
        )

    def _on_page_ready(self) -> None:
        """Populate browser + parameter card + summary header + plots.

        Read-only auto-population — no buttons to click.  Browser
        widget is shown only for ensemble runs (single-seed has
        nothing to pick); populating the browser triggers
        ``model_selected`` which in turn fires
        :meth:`_refresh_all_views` so the rest of the page renders
        once at the default selection (Ensemble (median) row).
        """
        logger.info(
            "Page 4 entering _on_page_ready: has_training_result=%s, "
            "is_ensemble=%s, output_dir=%s",
            self.state.has_training_result(),
            self.state.is_ensemble(),
            self.state.output_dir,
        )
        if not self.state.has_training_result():
            return

        # Toggle the model browser group based on run type.
        if self._browser_group is not None:
            self._browser_group.setVisible(self.state.is_ensemble())

        if self.state.is_ensemble() and self._browser is not None:
            # populate() drives setCurrentCell → fires model_selected
            # → fires _refresh_all_views; one entry path covers
            # everything.
            self._browser.populate()
        else:
            # Single-seed run — no browser to drive the refresh, do it
            # directly.
            self._refresh_all_views()

    def _on_model_selected(self, model_id) -> None:
        """Re-render every view when the user picks a different model.

        ``model_id`` is the widget's emission — int seed index or the
        SELECTED_MODEL_ENSEMBLE sentinel.  Each downstream helper
        reads ``state.selected_model_id`` (which the widget has
        already written) so the model_id arg here is informational.
        """
        del model_id  # state.selected_model_id is the read source
        self._refresh_all_views()

    def _refresh_all_views(self) -> None:
        """Re-populate the parameter card, summary, and all 7 plot tabs."""
        self._populate_param_card()
        self._populate_assessment()
        self._plot_losses()
        self._plot_jc_trajectories()
        self._plot_rmse_tracking()
        self._plot_parameter_position()
        self._plot_aggregate_stress_strain()
        self._plot_parameter_uncertainty()
        self._plot_parameter_correlation()

    # ------------------------------------------------------------------
    # Selection-aware resolvers — translate state.selected_model_id to
    # concrete data sources for the plot methods.
    # ------------------------------------------------------------------

    def _active_jc_params(self) -> dict[str, float] | None:
        """JC params for the active model — selection-aware.

        - Single-seed: ``state.training_result.jc_params``.
        - Ensemble + Ensemble (median) row: ``consensus_params`` (the
          median across seeds — what ``state.get_params`` returns
          by default for ensembles).
        - Ensemble + per-seed row: that seed's ``jc_params``.
        """
        if not self.state.is_ensemble():
            return self.state.get_params()
        if self.state.is_ensemble_row_selected():
            return getattr(self.state.training_result, "consensus_params", None)
        seed_idx = self.state.active_seed_index()
        if seed_idx is None:
            return None
        try:
            sr = self.state.training_result.seed_results[seed_idx]
        except (IndexError, AttributeError):
            return None
        tr = getattr(sr, "training_result", None)
        return getattr(tr, "jc_params", None) if tr is not None else None

    def _active_standard_errors(self) -> dict[str, float] | None:
        """SEs for the active model — selection-aware mirror of ``_active_jc_params``."""
        unc = self._resolve_uncertainty()
        if unc is None:
            return None
        if isinstance(unc, dict):
            return unc.get("standard_errors")
        return getattr(unc, "standard_errors", None)

    def _active_assessment(self) -> dict | None:
        """Assessment dict for the active model — selection-aware.

        - Single-seed: ``state.assessment``.
        - Ensemble + per-seed: that seed's assessment.
        - Ensemble + Ensemble (median) row: ``state.get_ensemble_assessment()``
          — the cross-seed median + IQR aggregation from
          :class:`EnsembleAssessor`.
        """
        if not self.state.is_ensemble():
            return self.state.assessment
        if self.state.is_ensemble_row_selected():
            return self.state.get_ensemble_assessment()
        seed_idx = self.state.active_seed_index()
        if seed_idx is None:
            return None
        try:
            sr = self.state.training_result.seed_results[seed_idx]
        except (IndexError, AttributeError):
            return None
        return getattr(sr, "assessment", None)

    def _populate_param_card(self) -> None:
        """Fill the parameter card from the active model's data.

        Reads :meth:`_active_jc_params` + :meth:`_active_standard_errors`
        so per-seed selection shows that seed's parameters and the
        Ensemble (median) row shows the consensus median.  IQR column
        shows up only on the ensemble row (where IQR is meaningful);
        per-seed rows drop it.
        """
        jc = self._active_jc_params()
        if not jc:
            return

        se = self._active_standard_errors() or {}
        sigmoid: dict = {}
        if self.state.is_ensemble():
            seed_idx = self.state.active_seed_index()
            if seed_idx is not None:
                try:
                    sr = self.state.training_result.seed_results[seed_idx]
                    tr = getattr(sr, "training_result", None)
                    sigmoid = getattr(tr, "sigmoid_values", None) or {}
                except (IndexError, AttributeError):
                    sigmoid = {}
        else:
            result = self.state.training_result
            if hasattr(result, "sigmoid_values"):
                sigmoid = result.sigmoid_values or {}

        # Toggle IQR column on/off based on whether the ensemble row is
        # selected.  Per-seed rows don't have a meaningful IQR.
        show_iqr = self.state.is_ensemble_row_selected() and hasattr(
            self.state.training_result, "param_iqr",
        )
        if show_iqr:
            self._param_table.setColumnCount(5)
            self._param_table.setHorizontalHeaderLabels(
                ["Parameter", "Median", "± SE", "Sigmoid", "IQR"],
            )
        else:
            self._param_table.setColumnCount(4)
            self._param_table.setHorizontalHeaderLabels(
                ["Parameter", "Value", "± SE", "Sigmoid"],
            )

        # Resize to the active model's parameter count (5 for JC, 6/7 for ZA)
        # before repopulating — a reloaded ZA run carries more rows than the
        # JC-sized table built at construction.
        names = self.state.param_names()
        units = self.state.param_units()
        # Per-parameter identifiability flags colour the name cell (red =
        # collinear/unidentifiable, orange = prior-pinned, green = identified).
        unc = self._resolve_uncertainty() or {}
        flags = (
            unc.get("identifiability_flags", {}) if isinstance(unc, dict) else {}
        ) or {}
        self._param_table.setRowCount(len(names))
        # The fitted height is a snapshot of the row count, so re-fit
        # here: a reloaded ZA run swaps a 5-row table for a 6/7-row one.
        fit_table_height(self._param_table)
        for row, (name, unit) in enumerate(zip(names, units)):
            label = f"{name} ({unit})" if unit != "—" else name
            name_item = QTableWidgetItem(label)
            flag = flags.get(name)
            if flag:
                name_item.setToolTip(f"Identifiability: {flag}")
                color = _IDENTIFIABILITY_COLORS.get(flag)
                if color:
                    name_item.setForeground(QColor(color))
            self._param_table.setItem(row, 0, name_item)
            val = jc.get(name)
            self._param_table.setItem(
                row, 1, QTableWidgetItem(f"{val:.4g}" if val is not None else "—"),
            )
            se_val = se.get(name)
            self._param_table.setItem(
                row, 2,
                QTableWidgetItem(f"± {se_val:.4g}" if se_val is not None else "—"),
            )
            sig_val = sigmoid.get(name)
            self._param_table.setItem(
                row, 3,
                QTableWidgetItem(f"{sig_val:.3f}" if sig_val is not None else "—"),
            )
            if show_iqr:
                iqr_val = self.state.training_result.param_iqr.get(name)
                self._param_table.setItem(
                    row, 4,
                    QTableWidgetItem(f"{iqr_val:.4g}" if iqr_val is not None else "—"),
                )

        self._param_table.resizeColumnsToContents()

        # Identifiability summary — names every parameter the Hessian flags as
        # not cleanly identified (collinear or prior-pinned).  Generalises the
        # old m-only readout to the active model's full parameter set.
        flagged = [
            f"{n} ({flags[n]})" for n in names
            if flags.get(n) and flags[n] != "identified"
        ]
        if flagged:
            self._ident_label.setText("Identifiability: " + ", ".join(flagged))
            self._ident_label.setStyleSheet("color: #c62828; font-weight: bold;")
        elif flags:
            self._ident_label.setText("Identifiability: all parameters identified")
            self._ident_label.setStyleSheet("color: #2e7d32; font-weight: bold;")
        else:
            self._ident_label.setText("")
            self._ident_label.setStyleSheet("")

    def _populate_assessment(self) -> None:
        """Fill the Assessment Summary header from the active model's assessment.

        Reads :meth:`_active_assessment` which respects the model
        browser's selection — Ensemble (median) row → cross-seed
        median + IQR from :class:`EnsembleAssessor`; per-seed row →
        that seed's per-test summary; single-seed → ``state.assessment``.
        """
        assessment = self._active_assessment()
        if not assessment:
            for label in self._summary_labels.values():
                label.setText("—")
            return

        summary = assessment.get("summary", {})
        self._summary_labels["rmse"].setText(
            f"{summary.get('RMSE_median', 0):.2f} ± {summary.get('RMSE_iqr', 0):.2f}"
        )
        self._summary_labels["ccc"].setText(
            f"{summary.get('CCC_median', 0):.4f}"
        )
        self._summary_labels["adequacy"].setText(
            f"{summary.get('adequacy_ratio_median', 0):.3f}"
        )

    def _resolve_artefact_dir(self) -> Path | None:
        """Pick the right artefact directory for the active model.

        - Single-seed run: ``state.output_dir`` (where the trainer
          + assessor wrote).
        - Ensemble + per-seed row selected: that seed's per-seed
          ``output_dir`` under ``state.output_dir / <seed_label>``.
        - Ensemble + Ensemble (median) row selected: median seed's
          ``output_dir`` (canonical fallback — the only single
          directory that's representative; aggregate views handle
          the cross-seed read themselves via
          :meth:`_read_all_seed_epoch_metrics`).

        Returns ``None`` when nothing's resolvable so callers no-op.
        """
        if not self.state.output_dir:
            return None
        root = self.state.output_dir
        if not self.state.is_ensemble():
            return root if (root / "logs" / "epoch_metrics.csv").exists() else None
        seed_idx = self.state.active_seed_index()
        if seed_idx is None:
            return None
        try:
            seed_dir = self.state.training_result.seed_results[seed_idx].output_dir
            return Path(seed_dir) if seed_dir else None
        except (IndexError, AttributeError):
            return None

    def _read_all_seed_epoch_metrics(self) -> list[dict] | None:
        """Read ``epoch_metrics.csv`` from every seed's output_dir.

        Used by the time-series plots when the ensemble row is
        selected: each plot aggregates across seeds (median + IQR
        band for losses + RMSE; mean line for JC trajectories +
        parameter position).  Returns a list of column-dicts in
        seed-index order; ``None`` when not ensemble or no seed
        produced a parseable CSV.

        Per-seed CSVs may have slightly different epoch counts if a
        seed converged early — the aggregator clips to the shortest
        common length so columns line up.  Each per-seed read goes
        through :meth:`_load_epoch_metrics_cached` so refresh-time
        re-reads of identical files are served from the per-mtime
        cache (Page 4 calls this once per render — 4 plot methods
        all hit the same dict).
        """
        if not self.state.is_ensemble():
            return None
        seed_results = getattr(self.state.training_result, "seed_results", []) or []
        if not seed_results:
            return None
        out: list[dict] = []
        for sr in seed_results:
            seed_dir = getattr(sr, "output_dir", None)
            if not seed_dir:
                continue
            csv_path = Path(seed_dir) / "logs" / "epoch_metrics.csv"
            cols = self._load_epoch_metrics_cached(csv_path)
            if cols is not None and "epoch" in cols:
                out.append(cols)
        return out or None

    def _load_epoch_metrics_cached(self, csv_path: Path) -> dict | None:
        """Cached parser — ``(path, mtime)`` key, dict-of-arrays value.

        Page 4 calls into the CSV reader 4× per refresh (one per
        diagnostic-plot method).  Without caching, ensemble runs hit
        disk 4 × N times per ``_refresh_all_views``.  With this
        single-entry-per-path memo, repeated reads of an unchanged
        file serve from the cache.  Invalidates automatically when
        the file's ``mtime`` changes (e.g. live-CSV watching during
        training).
        """
        try:
            stat = csv_path.stat()
        except OSError:
            return None
        key = (str(csv_path), stat.st_mtime_ns)
        cached = self._epoch_metrics_cache.get(key)
        if cached is not None:
            return cached
        parsed = self._parse_epoch_metrics_csv(csv_path)
        if parsed is not None:
            self._epoch_metrics_cache[key] = parsed
        return parsed

    @staticmethod
    def _parse_epoch_metrics_csv(csv_path: Path) -> dict | None:
        """Parse one ``epoch_metrics.csv`` into numpy column arrays.

        Returns ``None`` on any read / parse error so callers can
        skip the file cleanly.  Single source of truth for the CSV
        layout — both the single-seed reader and the cross-seed
        aggregator delegate here through :meth:`_load_epoch_metrics_cached`.
        """
        try:
            import numpy as np

            columns: dict[str, list] = {}
            with open(csv_path, "r", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    for k, v in row.items():
                        if k is None:
                            continue
                        # Dual-read pre-rename runs: surface legacy "JC"
                        # epoch columns under their model-agnostic names so
                        # every downstream plot uses one column vocabulary.
                        k = _LEGACY_EPOCH_COLUMNS.get(k, k)
                        try:
                            value: float | int = float(v)
                        except (TypeError, ValueError):
                            continue
                        columns.setdefault(k, []).append(value)
            return {k: np.asarray(v) for k, v in columns.items()}
        except Exception as e:
            logger.warning("Failed to parse %s: %s", csv_path, e)
            return None

    def _read_epoch_metrics(self) -> dict | None:
        """Read the active model's ``epoch_metrics.csv``.

        Resolves the active artefact directory via
        :meth:`_resolve_artefact_dir`, then delegates to
        :meth:`_load_epoch_metrics_cached`.  All four diagnostic
        plots share the cache so the file is parsed once per
        refresh — invalidated automatically when the file's
        ``mtime`` changes (live-CSV watching during training).
        """
        artefact_dir = self._resolve_artefact_dir()
        if artefact_dir is None:
            return None
        csv_path = artefact_dir / "logs" / "epoch_metrics.csv"
        return self._load_epoch_metrics_cached(csv_path)

    def _phase_boundary_epochs(self) -> tuple[int | None, int | None]:
        """Return ``(phase1_epochs, phase3_start)`` from the live config.

        These get drawn as dashed vertical lines on every diagnostic
        plot so the user can see when each curriculum phase took over.
        Returns ``(None, None)`` for non-PINN configs (the
        SimplifiedFit dataclass doesn't carry these fields).
        """
        cfg = self.state.training_config
        if cfg is None:
            return None, None
        return (
            getattr(cfg, "phase1_epochs", None),
            getattr(cfg, "phase3_start", None),
        )

    def _add_phase_reference_lines(self, plot) -> None:
        """Overlay phase-1/2 and phase-2/3 vertical guides on a plot.

        No-ops cleanly when the boundaries aren't resolvable (e.g.
        SimplifiedFit run) or when the plot backend doesn't expose
        :meth:`add_reference_line` — the diagnostic stays readable
        without them, they're just visual aids.
        """
        if not hasattr(plot, "add_reference_line"):
            return
        p1, p3 = self._phase_boundary_epochs()
        if p1 is not None:
            try:
                plot.add_reference_line(
                    "v", p1, color="gray", linestyle="--",
                    alpha=0.5, label="P1/P2",
                )
            except Exception:
                logger.debug("P1/P2 phase marker not drawn", exc_info=True)
        if p3 is not None:
            try:
                plot.add_reference_line(
                    "v", p3, color="gray", linestyle=":",
                    alpha=0.5, label="P2/P3",
                )
            except Exception:
                logger.debug("P2/P3 phase marker not drawn", exc_info=True)

    #: Loss-column metadata shared by ``_plot_losses`` single-seed and
    #: ensemble paths — keeps the column / label / color mapping in
    #: one place.
    _LOSS_SPECS: tuple[tuple[str, str, str], ...] = (
        ("L_data_raw",      "L_data (NN)",            "#1f77b4"),
        ("L_phys_raw",      "L_phys (NN↔model)",      "#d62728"),
        ("L_model_direct_raw", "L_model_direct (model→data)", "#ff7f0e"),
        ("L_phys_off_raw",  "L_phys_off (off-traj)",  "#9467bd"),
        ("L_bound_raw",     "L_bound (soft-wall)",    "#2ca02c"),
    )

    def _plot_losses(self) -> None:
        """Loss curves on a log y-axis: L_data, L_phys, L_jc_direct, etc.

        Two render modes:

        - **Single-seed / per-seed row**: single trace per loss type,
          mirrors the notebook's convergence figure (cell ``32bd5925``).
        - **Ensemble row**: median trace + IQR band per loss type
          across N seeds.  Median over mean because individual seeds
          can diverge wildly on losses (especially physics) early in
          training; median + IQR is the robust summary.

        Reads the raw (un-normalised) loss columns from
        ``epoch_metrics.csv`` so absolute magnitudes are comparable
        across runs; only positive values are plotted because the log
        scale drops zero / negative values silently.
        """
        plot = self._plots.get("losses")
        if plot:
            plot.clear()
            if self.state.is_ensemble_row_selected():
                self._plot_losses_ensemble(plot)
            else:
                self._plot_losses_single(plot)

        # Always populated, even when the plot backend is unavailable —
        # the table and latch line are the part of this tab that
        # carries the curriculum-weight information.
        self._populate_loss_trajectory()

    # ------------------------------------------------------------------
    # Loss-trajectory table + latch status line
    # ------------------------------------------------------------------

    def _clear_loss_trajectory(self, message: str = "") -> None:
        """Empty the trajectory table and reset the latch status line."""
        if self._loss_table is not None:
            self._loss_table.setRowCount(0)
        if self._loss_group is not None:
            self._loss_group.setTitle(_LOSS_GROUP_TITLE)
        if self._latch_label is not None:
            self._latch_label.setText(message)
            self._latch_label.setStyleSheet(_LATCH_STYLE_OK)

    def _trajectory_stride(self, n_rows: int) -> int:
        """Epoch cadence to sample the log at, for ``n_rows`` logged epochs.

        Starts from the run's own ``log_interval`` — the cadence its
        console progress line used, so the table reads like the log the
        user watched — and widens it only if that would still exceed
        :data:`_MAX_TRAJECTORY_ROWS`.  Falls back to
        :data:`_DEFAULT_LOG_INTERVAL` when the config is not in state,
        which is the reloaded-run case this table exists to serve.
        """
        cfg = self.state.training_config
        interval = getattr(cfg, "log_interval", None) if cfg is not None else None
        try:
            stride = max(1, int(interval))
        except (TypeError, ValueError):
            stride = _DEFAULT_LOG_INTERVAL
        if n_rows > stride * _MAX_TRAJECTORY_ROWS:
            stride = math.ceil(n_rows / _MAX_TRAJECTORY_ROWS)
        return stride

    @staticmethod
    def _format_trajectory_cell(value, fmt: str) -> str:
        """Render one trajectory cell; ``None`` becomes an em-dash."""
        if value is None:
            return "—"
        try:
            return fmt.format(value)
        except (TypeError, ValueError):
            return str(value)

    def _checkpoint_epochs_cached(self, artefact_dir: Path, csv_path: Path):
        """Memoised ``checkpoint_epochs`` for the latch status line."""
        try:
            mtime = csv_path.stat().st_mtime_ns
        except OSError:
            mtime = 0
        key = (str(artefact_dir), mtime)
        cached = self._latch_epoch_cache.get(key)
        if cached is not None:
            return cached
        from dynamat.models.calibration.pinn.assessment.run_battery import (
            checkpoint_epochs,
        )
        epochs = checkpoint_epochs(artefact_dir, stages=_LATCH_STAGE_FILES)
        self._latch_epoch_cache[key] = epochs
        return epochs

    def _populate_loss_trajectory(self) -> None:
        """Fill the epoch table + the ``best_data`` latch line.

        Reads the active model's ``logs/epoch_metrics.csv`` through the
        headless
        :mod:`dynamat.models.calibration.pinn.assessment.latch` module —
        the page holds no parsing logic of its own.  Both the table and
        the status line degrade to an explanatory message when the log
        is absent (a loaded run whose ``logs/`` was not synced, for
        instance) rather than leaving a stale view.
        """
        if self._loss_table is None:
            return
        artefact_dir = self._resolve_artefact_dir()
        if artefact_dir is None:
            self._clear_loss_trajectory("No artefact directory in state.")
            return
        csv_path = artefact_dir / "logs" / "epoch_metrics.csv"

        from dynamat.models.calibration.pinn.assessment import latch as latch_mod

        rows = latch_mod.read_epoch_metrics(csv_path)
        if not rows:
            self._clear_loss_trajectory(
                f"No readable epoch_metrics.csv under {artefact_dir}."
            )
            return

        # The log names the model that actually trained; the GUI's
        # model resolution only agrees while a dataset is attached.
        param_names = latch_mod.param_columns(rows) or self.state.param_names()
        columns = self._loss_trajectory_columns(param_names)
        stride = self._trajectory_stride(len(rows))
        trajectory = latch_mod.loss_trajectory(rows, param_names, stride)
        if self._loss_group is not None:
            self._loss_group.setTitle(
                f"{_LOSS_GROUP_TITLE} — every logged epoch"
                if stride == 1
                else f"{_LOSS_GROUP_TITLE} — every {stride} epochs"
            )

        # Re-apply the header every populate: the parameter columns are
        # the resolved model's, and the widget was built before any
        # model was known (Johnson-Cook's five by default).
        if self._loss_table.columnCount() != len(columns):
            self._loss_table.setColumnCount(len(columns))
        self._loss_table.setHorizontalHeaderLabels(
            [header for header, _, _, _ in columns],
        )

        self._loss_table.setRowCount(len(trajectory))
        for row_idx, entry in enumerate(trajectory):
            for col_idx, (_, section, key, fmt) in enumerate(columns):
                if section == "row":
                    value = entry.get(key)
                elif section == "loss":
                    value = entry["losses"].get(key)
                else:
                    value = entry["params"].get(key)
                item = QTableWidgetItem(
                    self._format_trajectory_cell(value, fmt),
                )
                self._loss_table.setItem(row_idx, col_idx, item)
        self._loss_table.resizeColumnsToContents()

        try:
            epochs = self._checkpoint_epochs_cached(artefact_dir, csv_path)
        except Exception as e:
            logger.warning("Could not read checkpoint epochs: %s", e)
            self._latch_label.setText(
                "Checkpoint epochs unavailable — latch state unknown."
            )
            self._latch_label.setStyleSheet(_LATCH_STYLE_OK)
            return

        report = latch_mod.latch_report(
            rows, epochs, stages=[tag for tag, _ in _LATCH_STAGE_FILES],
        )
        best = report["best_data"]
        self._latch_label.setText(latch_mod.format_latch_line(best))
        self._latch_label.setStyleSheet(
            _LATCH_STYLE_WARN if best["mid_curriculum"] else _LATCH_STYLE_OK
        )

    def _plot_losses_single(self, plot) -> None:
        """Single-trace render — used for per-seed and single-seed runs."""
        cols = self._read_epoch_metrics()
        if cols is None or "epoch" not in cols:
            return
        epochs = cols["epoch"]

        try:
            signals: list[SignalSpec] = []
            for col, label, color in self._LOSS_SPECS:
                arr = cols.get(col)
                if arr is None:
                    continue
                mask = arr > 0
                if not mask.any():
                    continue
                signals.append(SignalSpec(
                    label=label,
                    x=epochs[mask], y=arr[mask],
                    color=color, linewidth=0.9,
                ))

            if not signals:
                return
            plot.plot_traces(multi_signal_specs(signals))
            self._finalise_loss_plot(plot)
        except Exception as e:
            logger.warning("Failed to plot loss curves: %s", e)

    def _plot_losses_ensemble(self, plot) -> None:
        """Median trace + IQR band per loss type across seeds.

        Median lines are drawn through the plot widget's tracked
        ``add_trace`` API (no explicit linewidth) so the Plot Settings
        dialog's global line-width / style overrides reach them via
        ``apply_config``; the IQR band uses the portable
        ``fill_between`` (a filled collection, not a line — unaffected
        by the width control).  The log y-scale is still applied via the
        matplotlib Axes — the plot widget exposes no ``set_yscale``; on
        non-matplotlib backends that step is skipped, matching the
        single-seed path.
        """
        all_seeds = self._read_all_seed_epoch_metrics()
        if not all_seeds:
            return
        try:
            import numpy as np

            ax = plot.get_axes() if hasattr(plot, "get_axes") else None
            for col, label, color in self._LOSS_SPECS:
                stacked = _stack_seed_column(all_seeds, col)
                if stacked is None:
                    continue
                epochs, values = stacked
                # Per-epoch median + IQR across seeds.  Mask to
                # positive medians for log scale.
                with np.errstate(invalid="ignore"):
                    median = np.nanmedian(values, axis=0)
                    q1 = np.nanpercentile(values, 25, axis=0)
                    q3 = np.nanpercentile(values, 75, axis=0)
                mask = median > 0
                if not mask.any():
                    continue
                # IQR band first so the median line sits on top.
                plot.fill_between(
                    epochs[mask], q1[mask], q3[mask],
                    color=color, alpha=0.18,
                )
                # Median line via the tracked add_trace API (no explicit
                # linewidth) so it inherits config.line_width and stays
                # overridable from the settings dialog.
                plot.add_trace(
                    epochs[mask], median[mask],
                    label=f"{label} (median)", color=color,
                )
            # Log scale lives on the Axes (widget has no set_yscale);
            # skipped on non-matplotlib backends, as in the single path.
            if ax is not None:
                ax.set_yscale("log")
            plot.enable_legend()
            self._finalise_loss_plot(plot)
        except Exception as e:
            logger.warning("Failed to plot ensemble loss curves: %s", e)

    def _finalise_loss_plot(self, plot) -> None:
        """Common axis decoration for both single + ensemble loss plots."""
        if hasattr(plot, "set_yscale"):
            try:
                plot.set_yscale("log")
            except Exception:
                logger.debug(
                    "Loss plot stays linear — backend refused log scale",
                    exc_info=True,
                )
        self._add_phase_reference_lines(plot)
        plot.set_xlabel("Epoch")
        plot.set_ylabel("Loss (log scale)")
        plot.enable_grid()
        plot.refresh()

    def _param_color_items(self) -> list[tuple[str, str]]:
        """``(param_name, color)`` for the active model, shared single + ensemble.

        Colour is position-indexed from :data:`_PARAM_PALETTE`, so any model's
        parameter set (JC five, ZA six/seven) gets consistent trace colours.
        """
        return [
            (name, _param_color(i))
            for i, name in enumerate(self.state.param_names())
        ]

    def _plot_jc_trajectories(self) -> None:
        """Model parameter trajectories vs epoch (JC A/B/n/C/m; ZA C1…).

        Two render modes:

        - **Single-seed / per-seed row**: one trace per param, each
          normalised by its median absolute value so all five fit on
          one axis.  Mirrors the notebook's twin-axis convergence panel.
        - **Ensemble row**: **mean line** per param across seeds (no
          IQR band — user request).  Per-epoch parameter values are
          smooth and seed-to-seed variance is small after the early
          phase, so the mean is the right central tendency here
          (matches the time-series-mean rule the wizard uses for
          loss curves' per-epoch view in other contexts).
        """
        plot = self._plots.get("jc_trajectories")
        if not plot:
            return
        plot.clear()

        if self.state.is_ensemble_row_selected():
            self._plot_jc_trajectories_ensemble(plot)
        else:
            self._plot_jc_trajectories_single(plot)

    def _plot_jc_trajectories_single(self, plot) -> None:
        """Single-network render — one normalised trace per model param."""
        cols = self._read_epoch_metrics()
        if cols is None or "epoch" not in cols:
            return
        epochs = cols["epoch"]
        try:
            import numpy as np

            signals: list[SignalSpec] = []
            for name, color in self._param_color_items():
                arr = cols.get(name)
                if arr is None or len(arr) == 0:
                    continue
                mid = np.median(np.abs(arr)) or 1.0
                signals.append(SignalSpec(
                    label=name,
                    x=epochs, y=arr / mid,
                    color=color, linewidth=0.9,
                ))
            if not signals:
                return
            plot.plot_traces(multi_signal_specs(signals))
            self._finalise_jc_trajectories_plot(plot)
        except Exception as e:
            logger.warning("Failed to plot JC trajectories: %s", e)

    def _plot_jc_trajectories_ensemble(self, plot) -> None:
        """Mean line per model param across seeds (no IQR band)."""
        all_seeds = self._read_all_seed_epoch_metrics()
        if not all_seeds:
            return
        try:
            import numpy as np

            signals: list[SignalSpec] = []
            for name, color in self._param_color_items():
                stacked = _stack_seed_column(all_seeds, name)
                if stacked is None:
                    continue
                epochs, values = stacked
                with np.errstate(invalid="ignore"):
                    mean = np.nanmean(values, axis=0)
                # Normalise by per-param median-abs-mean (consistent
                # with single-seed path) so all five fit on one axis.
                mid = float(np.median(np.abs(mean))) or 1.0
                signals.append(SignalSpec(
                    label=f"{name} (mean)",
                    x=epochs, y=mean / mid,
                    color=color, linewidth=1.1,
                ))
            if not signals:
                return
            plot.plot_traces(multi_signal_specs(signals))
            self._finalise_jc_trajectories_plot(plot)
        except Exception as e:
            logger.warning("Failed to plot ensemble JC trajectories: %s", e)

    def _finalise_jc_trajectories_plot(self, plot) -> None:
        """Shared axis decoration for both single + ensemble JC trajectory plots."""
        self._add_phase_reference_lines(plot)
        plot.set_xlabel("Epoch")
        plot.set_ylabel("Parameter / median (normalised)")
        plot.enable_grid()
        plot.refresh()

    #: RMSE tracking column → label / color mapping.  Shared by
    #: single + ensemble render paths.
    _RMSE_SPECS: tuple[tuple[str, str, str], ...] = (
        ("RMSE_NN",       "RMSE_NN",    "#1f77b4"),
        ("RMSE_MODEL",    "RMSE_MODEL", "#ff7f0e"),
        ("RMSE_PHYS",     "RMSE_PHYS",  "#d62728"),
        ("RMSE_PHYS_OFF", "RMSE_OFF",   "#9467bd"),
    )

    def _rmse_label(self, col: str, label: str) -> str:
        """Legend label for an RMSE spec, model-keyed for the model branch.

        The constitutive-model RMSE is stored under the canonical
        ``RMSE_MODEL`` column but displayed model-keyed (``RMSE_JC`` /
        ``RMSE_ZA``) to match the on-disk column + the trainer's progress
        line; the shared losses (NN / phys) keep their static labels.
        """
        if col == "RMSE_MODEL":
            return f"RMSE_{getattr(self.state.model, 'abbrev', '') or 'JC'}"
        return label

    def _plot_rmse_tracking(self) -> None:
        """RMSE tracking for the four stress-domain losses.

        Two render modes:
        - **Single-seed / per-seed**: one trace per RMSE type (linear
          MPa y-axis).
        - **Ensemble row**: median trace + IQR band per RMSE type
          across seeds — same robust-summary convention as the loss
          curves.
        """
        plot = self._plots.get("rmse_tracking")
        if not plot:
            return
        plot.clear()

        if self.state.is_ensemble_row_selected():
            self._plot_rmse_tracking_ensemble(plot)
        else:
            self._plot_rmse_tracking_single(plot)

    def _plot_rmse_tracking_single(self, plot) -> None:
        """Single-network render — one trace per RMSE component on linear y."""
        cols = self._read_epoch_metrics()
        if cols is None or "epoch" not in cols:
            return
        epochs = cols["epoch"]
        try:
            signals: list[SignalSpec] = []
            for col, label, color in self._RMSE_SPECS:
                arr = cols.get(col)
                if arr is None:
                    continue
                mask = arr > 0
                if not mask.any():
                    continue
                signals.append(SignalSpec(
                    label=self._rmse_label(col, label),
                    x=epochs[mask], y=arr[mask],
                    color=color, linewidth=0.9,
                ))
            if not signals:
                return
            plot.plot_traces(multi_signal_specs(signals))
            self._finalise_rmse_plot(plot)
        except Exception as e:
            logger.warning("Failed to plot RMSE tracking: %s", e)

    def _plot_rmse_tracking_ensemble(self, plot) -> None:
        """Median + IQR band per RMSE type across seeds.

        Median lines go through the tracked ``add_trace`` API (no
        explicit linewidth) so the Plot Settings dialog's global width /
        style overrides reach them via ``apply_config``; the IQR band
        uses the portable ``fill_between``.
        """
        all_seeds = self._read_all_seed_epoch_metrics()
        if not all_seeds:
            return
        try:
            import numpy as np

            for col, label, color in self._RMSE_SPECS:
                stacked = _stack_seed_column(all_seeds, col)
                if stacked is None:
                    continue
                epochs, values = stacked
                with np.errstate(invalid="ignore"):
                    median = np.nanmedian(values, axis=0)
                    q1 = np.nanpercentile(values, 25, axis=0)
                    q3 = np.nanpercentile(values, 75, axis=0)
                mask = median > 0
                if not mask.any():
                    continue
                # IQR band first so the median line sits on top.
                plot.fill_between(
                    epochs[mask], q1[mask], q3[mask],
                    color=color, alpha=0.18,
                )
                # Median line via tracked add_trace (no explicit
                # linewidth) — overridable from the settings dialog.
                plot.add_trace(
                    epochs[mask], median[mask],
                    label=f"{self._rmse_label(col, label)} (median)", color=color,
                )
            plot.enable_legend()
            self._finalise_rmse_plot(plot)
        except Exception as e:
            logger.warning("Failed to plot ensemble RMSE tracking: %s", e)

    def _finalise_rmse_plot(self, plot) -> None:
        """Shared axis decoration for both single + ensemble RMSE plots."""
        self._add_phase_reference_lines(plot)
        plot.set_xlabel("Epoch")
        plot.set_ylabel("RMSE (MPa)")
        plot.enable_grid()
        plot.refresh()

    def _param_position_specs(self) -> list[tuple[str, str, str]]:
        """``(delta_column, label, color)`` per active-model parameter.

        The training logger writes the raw δ per parameter as positional
        ``delta_0 … delta_{p-1}`` columns (``logger.epoch_columns``), so the
        position strip maps each ``delta_i`` to the model's i-th parameter
        name and palette colour — JC's five or ZA's six/seven.
        """
        return [
            (f"delta_{i}", name, _param_color(i))
            for i, name in enumerate(self.state.param_names())
        ]

    def _plot_parameter_position(self) -> None:
        """Parameter position in sigmoid bounds vs epoch.

        Two render modes:
        - **Single-seed / per-seed**: one trace per param.
        - **Ensemble row**: mean trace per param across seeds (same
          mean-line convention as JC Trajectories — per-epoch values
          are smooth + low-variance).

        σ(δ) = 1 / (1 + e^{-δ}) maps the unconstrained raw parameter
        to the [0, 1] bound fraction the trainer's soft-wall penalty
        acts on.  Two horizontal dashed lines mark the configured
        sigmoid-corridor — values outside trigger the prior-dominated
        identifiability flag.
        """
        plot = self._plots.get("param_position")
        if not plot:
            return
        plot.clear()

        if self.state.is_ensemble_row_selected():
            traces = self._param_position_ensemble_traces()
        else:
            traces = self._param_position_single_traces()
        if traces is None:
            return

        try:
            plot.plot_traces(multi_signal_specs(traces))
        except Exception as e:
            logger.warning("Failed to plot parameter position: %s", e)
            return
        self._finalise_param_position_plot(plot)

    def _param_position_single_traces(self) -> list[SignalSpec] | None:
        """Build the σ(δ) traces for the single-network render path."""
        cols = self._read_epoch_metrics()
        if cols is None or "epoch" not in cols:
            return None
        epochs = cols["epoch"]
        try:
            import numpy as np

            signals: list[SignalSpec] = []
            for col, label, color in self._param_position_specs():
                arr = cols.get(col)
                if arr is None:
                    continue
                sig = 1.0 / (1.0 + np.exp(-arr))
                signals.append(SignalSpec(
                    label=label,
                    x=epochs, y=sig,
                    color=color, linewidth=0.9,
                ))
            return signals or None
        except Exception as e:
            logger.warning("Failed to compute parameter position traces: %s", e)
            return None

    def _param_position_ensemble_traces(self) -> list[SignalSpec] | None:
        """Mean σ(δ) trace per param across seeds (caller renders)."""
        all_seeds = self._read_all_seed_epoch_metrics()
        if not all_seeds:
            return None
        try:
            import numpy as np

            signals: list[SignalSpec] = []
            for col, label, color in self._param_position_specs():
                stacked = _stack_seed_column(all_seeds, col)
                if stacked is None:
                    continue
                epochs, deltas = stacked
                sigmas = 1.0 / (1.0 + np.exp(-deltas))
                with np.errstate(invalid="ignore"):
                    mean = np.nanmean(sigmas, axis=0)
                signals.append(SignalSpec(
                    label=f"{label} (mean)",
                    x=epochs, y=mean,
                    color=color, linewidth=1.1,
                ))
            return signals or None
        except Exception as e:
            logger.warning("Failed to compute ensemble parameter position: %s", e)
            return None

    def _finalise_param_position_plot(self, plot) -> None:
        """Common axis decoration + corridor markers for parameter position.

        Overlays the two horizontal corridor lines (orange dashed)
        marking the soft-wall band, plus the phase boundary
        verticals.  Same decoration for both single + ensemble
        render paths so the corridor visual stays anchored
        regardless of trace style.
        """
        cfg = self.state.training_config
        corridor = getattr(cfg, "sigmoid_corridor", None) if cfg else None
        if corridor and hasattr(plot, "add_reference_line"):
            lo, hi = corridor
            try:
                plot.add_reference_line(
                    "h", lo, color="orange", linestyle="--",
                    alpha=0.6, label=f"Corridor [{lo:.2f}, {hi:.2f}]",
                )
                plot.add_reference_line(
                    "h", hi, color="orange", linestyle="--", alpha=0.6,
                )
            except Exception:
                logger.debug("Sigmoid corridor band not drawn", exc_info=True)

        self._add_phase_reference_lines(plot)
        plot.set_xlabel("Epoch")
        plot.set_ylabel("σ(δ) — bound fraction")
        plot.enable_grid()
        plot.refresh()

    # ------------------------------------------------------------------
    # End-of-training snapshot plots (notebook parity)
    # ------------------------------------------------------------------

    def _resolve_active_run(self):
        """Return ``(network, parameter_layer, sigmoid_values)`` for the active model.

        Selection-aware:
        - Single-seed run: lone TrainingResult.
        - Ensemble + per-seed row: that seed's TrainingResult.
        - Ensemble + Ensemble (median) row: median seed's
          TrainingResult (canonical representative; Page 4's
          Aggregate σ-ε / Parameter Uncertainty / Correlation views
          all collapse to a single network for plotting, so the
          median seed is the right scalar fallback).
        """
        result = self.state.training_result
        if result is None:
            return None, None, None
        if hasattr(result, "network") and hasattr(result, "parameter_layer"):
            return (
                result.network,
                result.parameter_layer,
                getattr(result, "sigmoid_values", None),
            )
        # Ensemble — honor the active-seed-index resolver (per-seed
        # selection → that seed; ensemble row → median seed).
        seed_idx = self.state.active_seed_index()
        if seed_idx is None:
            return None, None, None
        try:
            sr = result.seed_results[seed_idx]
        except (IndexError, AttributeError):
            return None, None, None
        tr = getattr(sr, "training_result", None)
        if tr is None:
            return None, None, None
        return (
            getattr(tr, "network", None),
            getattr(tr, "parameter_layer", None),
            getattr(tr, "sigmoid_values", None),
        )

    def _build_aggregate_series(self):
        """Build observed / NN / JC windowed run lists for the active model.

        One windowed ``(strain, stress)`` frame per test for each series:
        observed data, the NN forward, and the JC-layer forward (one torch
        forward per test on the network's device, capped at the elastic
        line before yield).  Tests with fewer than 10 windowed points are
        skipped.  Returns ``(obs_runs, nn_runs, jc_runs, rates)`` — all
        empty when the active run, dataset, or torch is unavailable.
        ``rates`` is each test's windowed mean ``|ε̇|`` (parallel to the run
        lists, used for rate-decade grouping).
        """
        network, parameter_layer, _ = self._resolve_active_run()
        if network is None or parameter_layer is None:
            return [], [], [], []
        if not self.state.dataset or not self.state.dataset.tests:
            return [], [], [], []
        try:
            import numpy as np
            import pandas as pd
            import torch
        except ImportError as e:
            logger.warning("Aggregate σ-ε needs torch: %s", e)
            return [], [], [], []

        obs_runs: list = []
        nn_runs: list = []
        jc_runs: list = []
        rates: list = []
        try:
            device_t = next(network.parameters()).device
        except StopIteration:
            device_t = torch.device("cpu")
        E_mpa = getattr(self.state.dataset, "elastic_modulus", None)

        network.eval()
        parameter_layer.eval()
        for test in self.state.dataset.tests:
            mask = test.w_point > 0
            if mask.sum() < 10:
                continue
            eps = test.strain[mask]
            edot = test.strain_rate[mask]
            eps_t = torch.tensor(eps,  dtype=torch.float32, device=device_t)
            edot_t = torch.tensor(edot, dtype=torch.float32, device=device_t)
            Ts_t = torch.tensor(test.T_star[mask], dtype=torch.float32, device=device_t)
            with torch.no_grad():
                s_nn = network(eps_t, edot_t, Ts_t).cpu().numpy()
                s_jc = parameter_layer(eps_t, edot_t, Ts_t).cpu().numpy()
            if E_mpa is not None:
                elastic = E_mpa * np.maximum(eps, 0.0)
                s_nn = np.minimum(elastic, s_nn)
                s_jc = np.minimum(elastic, s_jc)
            obs_runs.append(pd.DataFrame({"strain": eps, "stress": test.stress[mask]}))
            nn_runs.append(pd.DataFrame({"strain": eps, "stress": s_nn}))
            jc_runs.append(pd.DataFrame({"strain": eps, "stress": s_jc}))
            rates.append(float(np.mean(np.abs(edot))))
        return obs_runs, nn_runs, jc_runs, rates

    def _is_grouped(self) -> bool:
        """True when the grouping combo selects the by-decade view."""
        combo = self._agg_group_combo
        return bool(combo is not None and combo.currentData())

    def _plot_aggregate_stress_strain(self) -> None:
        """Aggregate σ(ε) — observed band + NN / JC medians, optionally by rate.

        Two modes (the Grouping combo):

        - **All tests**: one observed band (black) + NN (blue) + JC (red)
          median over the whole cohort.
        - **By strain-rate decade**: a separate observed band (solid) + NN
          (dashed) + JC (dotted) median per 10ⁿ–10ⁿ⁺¹ /s decade, coloured by
          rate, so the rate dependence is visible.

        Both reduce through the shared :func:`render_aggregate` helper under
        the page's :attr:`_agg_config` (Aggregate… dialog).  Heavy (one
        torch forward per test) but O(milliseconds); a missing torch dep or
        run falls back to an empty canvas.
        """
        plot = self._plots.get("aggregate_ss")
        if plot is None:
            return
        obs_runs, nn_runs, jc_runs, rates = self._build_aggregate_series()
        if not obs_runs:
            plot.clear()
            plot.refresh()
            return
        if self._agg_config is None:
            self._agg_config = seed_config(obs_runs)
        n = len(obs_runs)
        model_label = self.state.model.display_name
        if self._is_grouped():
            series = decade_series(
                obs_runs, [("NN", nn_runs, "--"), (model_label, jc_runs, ":")], rates,
            )
            title = (
                "Aggregate by strain-rate decade — solid = data, dashed = NN, "
                f"dotted = {model_label}"
            )
        else:
            series = [
                AggregateSeries(f"Data (median, n={n})", "black", obs_runs, show_band=True),
                AggregateSeries("NN (median)", "blue", nn_runs, show_band=False),
                AggregateSeries(f"{model_label} (median)", "red", jc_runs, show_band=False),
            ]
            title = f"Aggregate Stress-Strain ({n} tests, median ±1σ)"
        render_aggregate(
            plot, series, self._agg_config, title=title, xlabel="Strain",
        )

    def _on_grouping_changed(self, _index: int) -> None:
        """Re-render the aggregate when the grouping mode changes."""
        if self.state.has_training_result():
            self._plot_aggregate_stress_strain()

    def _on_aggregate_settings(self) -> None:
        """Open the shared aggregate settings dialog and re-render on accept."""
        obs_runs, _nn, _jc, _rates = self._build_aggregate_series()
        if not obs_runs:
            self.set_status("No data to aggregate.")
            return
        seed = self._agg_config or seed_config(obs_runs)
        dialog = AggregateSettingsDialog(seed, parent=self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        self._agg_config = dialog.config()
        self._plot_aggregate_stress_strain()
        if self._viz_tabs is not None:
            self._viz_tabs.setCurrentWidget(
                self._plots["aggregate_ss"].parent()
            )

    def _plot_parameter_uncertainty(self) -> None:
        """Horizontal bars of σ(δ) per JC parameter with ±2·SE error bars.

        Mirrors the left subplot of notebook cell ``14``: a snapshot
        of where each parameter ended up inside its sigmoid corridor
        plus an error bar scaled by ``2 · SE / span`` so corridor
        position and uncertainty are in the same normalised units.

        Two orange dashed lines mark the ``[0.05, 0.95]`` soft-wall
        corridor and a light green fill highlights the "safe" band;
        parameters falling outside that band are saturating their
        bounds and the prior is doing the work.  Renders via
        :meth:`Axes.barh` directly — the plot widget has no native
        bar API.
        """
        plot = self._plots.get("param_uncertainty")
        if plot is None:
            return
        plot.clear()

        _, _, sigmoid_values = self._resolve_active_run()
        if not sigmoid_values:
            plot.refresh()
            return
        ses = self.state.get_standard_errors() or {}
        bounds = getattr(self.state.dataset, "jc_bounds", None) if self.state.dataset else None
        if bounds is None:
            plot.refresh()
            return

        try:
            import numpy as np
        except ImportError:
            plot.refresh()
            return

        try:
            param_names = list(self.state.param_names())
            sig_vals = [float(sigmoid_values.get(p, 0.0)) for p in param_names]
            se_norm = []
            for p in param_names:
                try:
                    lo, hi = bounds[p]
                except (KeyError, TypeError):
                    se_norm.append(0.0)
                    continue
                span = float(hi) - float(lo)
                se = ses.get(p)
                se_norm.append(
                    2.0 * float(se) / span if (span > 0 and se is not None) else 0.0
                )

            if not hasattr(plot, "get_axes"):
                logger.info(
                    "Parameter Uncertainty needs matplotlib backend; skipping.",
                )
                plot.refresh()
                return
            ax = plot.get_axes()
            y_pos = np.arange(len(param_names))
            ax.barh(
                y_pos, sig_vals, xerr=se_norm,
                color="steelblue", edgecolor="navy",
                capsize=4, height=0.6,
            )
            ax.axvline(0.05, color="orange", linestyle="--", alpha=0.7)
            ax.axvline(0.95, color="orange", linestyle="--", alpha=0.7)
            ax.fill_betweenx(
                [-0.5, len(param_names) - 0.5], 0.05, 0.95,
                alpha=0.05, color="green",
            )
            ax.set_yticks(y_pos)
            ax.set_yticklabels(param_names)
            ax.set_xlabel("Normalized position (sigmoid)")
            ax.set_title("Parameter Position ± 2·SE")
            ax.set_xlim(-0.1, 1.1)
            ax.grid(True, alpha=0.3, axis="x")
            plot.refresh()
        except Exception as e:
            logger.warning("Failed to plot parameter uncertainty: %s", e)

    def _resolve_uncertainty(self):
        """Return the active model's ``UncertaintyResult`` dict or ``None``.

        Selection-aware:
        - Single-seed: ``state.uncertainty``.
        - Ensemble + per-seed: that seed's uncertainty (or seed-
          wrapper fallback when nested).
        - Ensemble + Ensemble (median) row: median seed's
          uncertainty — the Hessian-derived covariance / correlation
          matrices are per-network; aggregating them across seeds
          isn't well-defined statistically, so the median seed's
          values are the canonical representative.
        """
        if not self.state.is_ensemble():
            return self.state.uncertainty
        result = self.state.training_result
        if result is None:
            return None
        seed_idx = self.state.active_seed_index()
        if seed_idx is None:
            return None
        try:
            sr = result.seed_results[seed_idx]
        except (IndexError, AttributeError):
            return None
        return getattr(sr, "uncertainty", None)

    def _plot_parameter_correlation(self) -> None:
        """p×p parameter correlation heatmap for the active model.

        Renders the Hessian-derived parameter correlation matrix as
        an ``imshow`` heatmap on the divergent ``RdBu_r`` colormap
        centred at zero — strong red marks ρ → +1, strong blue marks
        ρ → −1, near-white cells are uncorrelated.  Each cell is
        annotated with the numeric correlation (white text on dark
        cells, black on light) for at-a-glance readability of
        off-diagonal coupling that the Parameter Uncertainty bars
        cannot show.  Read by the user to spot identifiability
        trouble — twin parameters with |ρ| close to 1 mean the fit
        traded one for the other and the sigmoid corridor is degenerate
        along that axis.  Gracefully no-ops when the uncertainty dict
        is absent (training without Hessian), all-NaN
        (``failed: True``), or the plot backend isn't matplotlib.
        """
        plot = self._plots.get("param_correlation")
        if plot is None:
            return
        plot.clear()

        # Drop any stale colorbar before redrawing — colorbar axes
        # are not tracked by the plot widget's clear(), so each
        # invocation would otherwise stack a fresh colorbar (same
        # pattern handled on the OOD Surfaces page).
        if self._param_correlation_cbar is not None:
            try:
                self._param_correlation_cbar.remove()
            except Exception:
                logger.debug(
                    "Stale parameter-correlation colorbar already gone",
                    exc_info=True,
                )
            self._param_correlation_cbar = None

        unc = self._resolve_uncertainty()
        if not unc:
            plot.refresh()
            return

        R = unc.get("correlation_matrix")
        if R is None:
            plot.refresh()
            return

        try:
            import numpy as np
        except ImportError:
            plot.refresh()
            return

        try:
            R = np.asarray(R, dtype=float)
            param_names = list(self.state.param_names())
            p = len(param_names)
            # Matrix must be square at the active model's parameter count
            # (5 for JC, 6/7 for ZA) — a stale JC-sized matrix on a ZA run
            # (or vice versa) is skipped rather than mislabelled.
            if R.shape != (p, p) or not np.isfinite(R).any():
                plot.refresh()
                return

            if not hasattr(plot, "get_axes"):
                logger.info(
                    "Parameter Correlation needs matplotlib backend; skipping.",
                )
                plot.refresh()
                return
            ax = plot.get_axes()
            im = ax.imshow(R, vmin=-1.0, vmax=1.0, cmap="RdBu_r")
            self._param_correlation_cbar = ax.figure.colorbar(im, ax=ax)
            self._param_correlation_cbar.set_label("Correlation")

            for i in range(p):
                for j in range(p):
                    val = R[i, j]
                    if not np.isfinite(val):
                        continue
                    ax.text(
                        j, i, f"{val:+.2f}",
                        ha="center", va="center",
                        color="black" if abs(val) < 0.5 else "white",
                        fontsize=9,
                    )

            ax.set_xticks(np.arange(p))
            ax.set_xticklabels(param_names)
            ax.set_yticks(np.arange(p))
            ax.set_yticklabels(param_names)
            ax.set_title("Parameter Correlation Matrix")
            plot.refresh()
        except Exception as e:
            logger.warning("Failed to plot parameter correlation: %s", e)

    def validatePage(self) -> bool:
        """Informational page — always allow advancing."""
        return True

    def _clear_display(self) -> None:
        """Reset every display so stale state doesn't linger on re-entry."""
        if self._browser is not None:
            self._browser.clear()
        if self._param_table:
            for row in range(self._param_table.rowCount()):
                for col in range(1, self._param_table.columnCount()):
                    self._param_table.setItem(row, col, QTableWidgetItem("—"))
        if self._ident_label:
            self._ident_label.setText("")
        for label in self._summary_labels.values():
            label.setText("—")
        for plot in self._plots.values():
            if plot:
                plot.clear()
        # Drop the parsed-CSV cache + the tracked colorbar handle so a
        # re-trained run doesn't serve stale data.  mtime-keyed cache
        # would self-invalidate, but clearing on full restart keeps
        # the in-memory footprint bounded.
        self._epoch_metrics_cache.clear()
        self._latch_epoch_cache.clear()
        self._clear_loss_trajectory()
        self._param_correlation_cbar = None
