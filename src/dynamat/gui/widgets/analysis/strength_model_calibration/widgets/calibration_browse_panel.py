"""CalibrationBrowsePanel - table + TTL/log detail pane for calibration runs.

Role
----
Standalone presentation widget that lists trained calibration runs
for a single material and surfaces per-run artefacts (parameter-card
TTL + training-log thumbnail) in a right-side detail pane.  Will be
embedded by a future wizard Page 0 ("Model Browser") to let users
pick a run before invoking Load / Fork / Continue Training toolbar
actions.

The widget is *presentation only*.  All data fetching is delegated
to a ``query_fn: Callable[[str], list[CalibrationRunSummary]]``
injected at construction - Wave 3 plugs the production on-disk +
SPARQL lookup; tests mock it.  The widget never imports
``OntologyManager``, never touches the filesystem outside the TTL +
log paths inside a returned ``CalibrationRunSummary``, and never
reads ``CalibrationState``.

Ontology Terms
--------------
None directly read or written.  Run summaries are pre-baked by the
injected query function.

Related Modules
---------------
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration.pages.model_browser_page`
  - Page 7 of the wizard; shares the per-row-selects-detail-pane
  pattern but is coupled to ``CalibrationState`` and the trainer
  ``TrainingResult`` / ``EnsembleResult`` dataclasses rather than the
  on-disk run directory.
- :mod:`dynamat.gui.widgets.forms.individual_manager` - precedent for
  ``QPlainTextEdit`` monospaced TTL preview (no QSyntaxHighlighter is
  used in the project today; this widget follows the same shape).
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration._table_items`
  - home of ``NumericTableItem``, this module's numeric-sort cell.
  It lived here privately until the per-test metric tables on Pages
  5 / 6 / 11 needed the same behaviour.
- :mod:`dynamat.gui.widgets.plotting.matplotlib_plot_widget` - full
  ``FigureCanvasQTAgg``-backed plot widget.  This module embeds a
  small ``FigureCanvasQTAgg`` directly because a 3x2-inch
  no-legend thumbnail does not need the navigation toolbar / style
  / multi-series machinery of ``BasePlotWidget``.

Public API
----------
- :class:`CalibrationRunSummary` - frozen dataclass describing one run.
- :class:`CalibrationBrowsePanel` - table + detail QWidget.
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QLabel,
    QPlainTextEdit,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .._table_items import NumericTableItem

logger = logging.getLogger(__name__)


#: Column index -> (header label, sort hint).  ``sort_hint`` is
#: ``"numeric"`` for columns that must sort numerically and
#: ``"text"`` for everything else.  Order is fixed by the user spec
#: and consumed by both the population loop and the test suite.
TABLE_COLUMNS: tuple[tuple[str, str], ...] = (
    ("Run name",  "text"),
    ("Method",    "text"),
    ("Type",      "text"),
    ("Seeds",     "numeric"),
    ("A",         "numeric"),
    ("B",         "numeric"),
    ("n",         "numeric"),
    ("C",         "numeric"),
    ("m",         "numeric"),
    ("CCC",       "numeric"),
    ("Tests",     "numeric"),
    ("Active",    "text"),
    ("Timestamp", "text"),
)

#: Active / inactive glyphs for the Active column.  Unicode black /
#: white circle - readable in the default Qt monospace font and the
#: project default styling.
ACTIVE_GLYPH = "●"      # filled circle
INACTIVE_GLYPH = "○"    # open circle


@dataclass(frozen=True)
class CalibrationRunSummary:
    """One row of the calibration-run table.

    Frozen so callers can safely treat instances as hashable cache
    keys.  Wave 3 production ``query_fn`` will hydrate these from
    the on-disk artefact tree + SPARQL parameter-card index; tests
    construct them inline.

    Parameters
    ----------
    run_dir : Path
        Filesystem root of the run artefact directory.  TTL
        preview + matplotlib thumbnail are resolved relative to this
        path (``parameter_card.ttl``, ``logs/epoch_metrics.csv``).
    run_name : str
        Display name shown in column 1.  Typically the run-id slug
        used in the new artefact-restructure scheme
        (``PINN_<material>_<NNN>``).
    method : str
        Calibration method tag (``"PINN"``, ``"Hopkinson_fit"`` ...).
    is_ensemble : bool
        Drives the Type column (``"Single"`` vs ``"Ensemble"``).
    n_seeds : int
        Seeds in the run.  Always 1 for single-seed runs.
    jc_params : dict[str, float]
        Calibrated parameters keyed by the model's param names
        (Johnson-Cook ``A/B/n/C/m``; Zerilli-Armstrong ``C1…/m`` or
        ``C1…/n``).  Missing keys render as an em-dash in their column.
    model_key : str
        Resolved constitutive-model registry key the card was read with
        (``"johnson_cook"`` / ``"zerilli_armstrong_fcc"`` /
        ``"zerilli_armstrong_bcc"``).  Lets downstream consumers (the FEA
        resolver) pick the right parameter set + builder.
    mean_ccc : float | None
        Cohort-median CCC; rendered to three decimal places.
        ``None`` -> em-dash.
    n_tests : int
        Number of dataset tests the run was calibrated against.
    is_active : bool
        Drives the Active column glyph (filled / open circle).
    timestamp : str
        Timestamp string.  Rendered truncated to the first 10
        characters when longer than that (assumed ``YYYY-MM-DD...``).
    card_uri : str
        Parameter-card URI; surfaced through the ``run_selected``
        signal payload for toolbar wiring.
    activity_uri : str
        Calibration-activity URI; same downstream consumer as
        ``card_uri``.
    log_csv_path : Path or None
        Pre-resolved epoch-metrics CSV for the thumbnail.  For
        single-seed runs this is ``<run_dir>/logs/epoch_metrics.csv``
        when present.  For ensemble runs the run folder has no
        ``logs/`` of its own (each constituent seed carries its own
        log under the sibling ``single_seed/`` tree); the browse query
        resolves the median seed's log path so the thumbnail shows
        the cohort's representative training trajectory.  ``None``
        when no log can be located.
    """

    run_dir: Path
    run_name: str
    method: str
    is_ensemble: bool
    n_seeds: int
    jc_params: dict[str, float] = field(default_factory=dict)
    model_key: str = "johnson_cook"
    mean_ccc: float | None = None
    n_tests: int = 0
    is_active: bool = False
    timestamp: str = ""
    card_uri: str = ""
    activity_uri: str = ""
    log_csv_path: Path | None = None


class _LogThumbnail(QWidget):
    """Tiny matplotlib canvas for the per-run epoch-loss thumbnail.

    Wraps a 3x2-inch ``FigureCanvasQTAgg`` so the detail pane can
    show training progress at-a-glance without depending on the
    full ``BasePlotWidget`` stack (which carries a navigation
    toolbar, plot-settings dialog, and styling machinery the
    thumbnail does not need).  Falls back to a plain label when the
    log CSV is missing or unreadable.

    Parameters
    ----------
    parent : QWidget | None
        Standard Qt parent.

    Notes
    -----
    Matplotlib import lives inside ``__init__`` so module import
    does not pay the matplotlib cost until the panel is actually
    built (the wizard process already pulls matplotlib for the
    page-level plots).
    """

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._stack = QStackedWidget(self)
        layout.addWidget(self._stack)

        self._placeholder = QLabel("No training log available.", self)
        self._placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._placeholder.setStyleSheet("color: gray; font-style: italic;")

        from matplotlib.figure import Figure
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

        self._figure = Figure(figsize=(3.0, 2.0), tight_layout=True)
        self._canvas = FigureCanvasQTAgg(self._figure)
        self._ax = self._figure.add_subplot(111)

        self._stack.addWidget(self._placeholder)  # index 0
        self._stack.addWidget(self._canvas)       # index 1
        self._stack.setCurrentIndex(0)

    def show_placeholder(self, message: str = "No training log available.") -> None:
        """Switch to the centred grey italic placeholder label."""
        self._placeholder.setText(message)
        self._stack.setCurrentIndex(0)

    def show_log(self, csv_path: Path) -> None:
        """Render a single-curve loss plot from ``csv_path``.

        Reads the first numeric column that looks like a total loss
        (``loss`` / ``total_loss`` / first non-epoch column) and
        plots it against the epoch index.  No legend, minimal axes -
        the thumbnail is purely a did-training-converge signal.
        Failures fall back to the placeholder.

        Parameters
        ----------
        csv_path : Path
            Path to the epoch-metrics CSV.  Expected to carry a
            header row.
        """
        try:
            epochs, values = self._read_loss_curve(csv_path)
        except (OSError, ValueError, StopIteration) as exc:
            logger.debug("Cannot render epoch log %s: %s", csv_path, exc)
            self.show_placeholder(f"Cannot read log: {csv_path.name}")
            return

        if not values:
            self.show_placeholder("Training log is empty.")
            return

        self._ax.clear()
        self._ax.plot(epochs, values, linewidth=1.0)
        self._ax.set_xlabel("epoch", fontsize=8)
        self._ax.set_ylabel("loss", fontsize=8)
        self._ax.tick_params(labelsize=7)
        for spine in ("top", "right"):
            self._ax.spines[spine].set_visible(False)
        self._canvas.draw_idle()
        self._stack.setCurrentIndex(1)

    @staticmethod
    def _read_loss_curve(csv_path: Path) -> tuple[list[int], list[float]]:
        """Pull (epochs, loss-curve) out of a per-epoch metrics CSV.

        Picks the first column matching the PINN trainer's total-loss
        column (``L_total``), then Fit's ``loss`` / ``total_loss`` /
        ``train_loss``.  Falls back to the first numeric column that is
        not in the well-known non-loss column set (``epoch`` / ``phase``
        / ``lr`` / ``converged``) — otherwise the PINN log's first
        non-epoch column is ``phase``, a 1→2→3 curriculum integer that
        renders as a tiny rising staircase and tricks the eye into
        thinking training diverged.  Non-numeric rows are skipped.

        Returns
        -------
        epochs : list[int]
            Row index sequence (1-based).
        values : list[float]
            Loss values aligned with ``epochs``.
        """
        with csv_path.open("r", newline="", encoding="utf-8") as fh:
            reader = csv.reader(fh)
            try:
                header = next(reader)
            except StopIteration:
                return [], []
            header_lc = [h.strip().lower() for h in header]

            loss_idx: int | None = None
            for candidate in ("l_total", "loss", "total_loss", "train_loss"):
                if candidate in header_lc:
                    loss_idx = header_lc.index(candidate)
                    break
            if loss_idx is None:
                _NON_LOSS = {"epoch", "phase", "lr", "converged"}
                for idx, name in enumerate(header_lc):
                    if name not in _NON_LOSS:
                        loss_idx = idx
                        break
            if loss_idx is None:
                return [], []

            epochs: list[int] = []
            values: list[float] = []
            for i, row in enumerate(reader, start=1):
                if loss_idx >= len(row):
                    continue
                try:
                    values.append(float(row[loss_idx]))
                except ValueError:
                    continue
                epochs.append(i)
            return epochs, values


class CalibrationBrowsePanel(QWidget):
    """Splitter widget - calibration-run table (left) + detail pane (right).

    Construction takes a ``query_fn`` callable that maps a material
    URI to a list of :class:`CalibrationRunSummary` rows; the widget
    itself never queries ontology or filesystem state.  Selecting a
    row populates the right pane (parameter-card TTL preview + epoch
    loss thumbnail) and fires :attr:`run_selected` so a future Page 0
    can wire toolbar actions (Load / Fork / Continue Training) to
    the current selection.

    Parameters
    ----------
    query_fn : Callable[[str], list[CalibrationRunSummary]]
        Material-URI -> run summaries.  Called from
        :meth:`set_material`.  Wave 3 production implementation
        walks the artefact tree + SPARQL parameter-card index; tests
        pass an in-memory stub.
    parent : QWidget | None
        Standard Qt parent.

    Signals
    -------
    run_selected : CalibrationRunSummary
        Fired with the selected run summary every time the active
        row changes.  Empty selections (no rows, or de-selection)
        do not fire - consumers can treat the signal as
        "there is a selection".
    selection_changed : list[CalibrationRunSummary]
        Fired with the full multi-selection (visual order) on every
        selection change, including clears.  Backs the launcher's
        Build Ensemble action; the single-row actions keep listening
        to :attr:`run_selected`.

    Attributes
    ----------
    _table : QTableWidget
        Left-pane table.  Single-row, headers-clickable for sort,
        sorting toggled around the populate loop to dodge Qt
        only-1-row-survives bug.
    _ttl_preview : QPlainTextEdit
        Right-pane read-only monospace TTL view.  No syntax
        highlighter - matches the precedent set by
        ``IndividualManagerWidget``.
    _log_thumb : _LogThumbnail
        Right-pane epoch-loss canvas.  Hidden behind a placeholder
        when the run has no ``logs/epoch_metrics.csv``.
    _placeholder : QLabel
        Stacked over the table area when the query returns zero
        rows.  Tracks the "No runs found for this material" state.
    _summaries : list[CalibrationRunSummary]
        Parallel to table rows (indexed by ``UserRole`` on cell 0).
        Single source of truth for the selection payload.
    """

    run_selected = pyqtSignal(object)  # CalibrationRunSummary
    #: Fired with ``list[CalibrationRunSummary]`` on every selection
    #: change (including clears — an empty list is a valid payload).
    #: Multi-row companion to :attr:`run_selected`; consumers that
    #: need "the highlighted set" (Build Ensemble) listen here,
    #: consumers that need "the focused row" keep :attr:`run_selected`.
    selection_changed = pyqtSignal(list)

    #: Qt user-data role storing the summary index in column 0 of
    #: each row.  ``UserRole`` survives sorts whereas row-index would
    #: not.
    _SUMMARY_ROLE = Qt.ItemDataRole.UserRole + 1

    def __init__(
        self,
        query_fn: Callable[[str], list[CalibrationRunSummary]],
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._query_fn = query_fn
        self._summaries: list[CalibrationRunSummary] = []

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self._splitter = QSplitter(Qt.Orientation.Horizontal, self)
        outer.addWidget(self._splitter)

        self._build_left_pane()
        self._build_right_pane()

        # ~60 / 40 split - detail pane is "extra info", table is the
        # primary surface.  Sizes are advisory; QSplitter will
        # respect user drag overrides.
        self._splitter.setStretchFactor(0, 60)
        self._splitter.setStretchFactor(1, 40)
        self._splitter.setSizes([600, 400])

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _build_left_pane(self) -> None:
        """Build the table + empty-state placeholder, stacked."""
        left = QWidget(self._splitter)
        layout = QVBoxLayout(left)
        layout.setContentsMargins(0, 0, 0, 0)

        self._left_stack = QStackedWidget(left)
        layout.addWidget(self._left_stack)

        # Table view.
        self._table = QTableWidget(0, len(TABLE_COLUMNS), left)
        self._table.setHorizontalHeaderLabels([h for h, _ in TABLE_COLUMNS])
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        # Extended so the Build Ensemble action can gather members by
        # Shift/Ctrl-click.  The single-selection actions (Load / Fork /
        # Continue / Delete) keep operating on the *current* row, which
        # Qt maintains as the last-clicked row of any multi-selection.
        self._table.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection
        )
        self._table.setSortingEnabled(False)
        self._table.horizontalHeader().setStretchLastSection(True)
        # currentCellChanged fires *after* the row index updates;
        # itemSelectionChanged fires before currentRow() is refreshed,
        # which leaves current_summary() reading the stale row.  Same
        # signal choice as ModelBrowserPage for the same reason.
        self._table.currentCellChanged.connect(self._on_current_cell_changed)
        # itemSelectionChanged is the multi-row signal: it fires once
        # per rubber-band / Ctrl-click batch, after the selection model
        # settles, which is what selected_summaries() reads.
        self._table.itemSelectionChanged.connect(self._on_selection_changed)
        self._left_stack.addWidget(self._table)  # index 0

        # Placeholder shown when query returns empty.
        self._placeholder = QLabel("No runs found for this material.", left)
        self._placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._placeholder.setStyleSheet("color: gray; font-style: italic;")
        self._left_stack.addWidget(self._placeholder)  # index 1

        self._left_stack.setCurrentIndex(1)
        self._splitter.addWidget(left)

    def _build_right_pane(self) -> None:
        """Build the TTL preview + log thumbnail stacked vertically."""
        right = QWidget(self._splitter)
        layout = QVBoxLayout(right)
        layout.setContentsMargins(0, 0, 0, 0)

        layout.addWidget(QLabel("Parameter Card (TTL)"))
        self._ttl_preview = QPlainTextEdit(right)
        self._ttl_preview.setReadOnly(True)
        mono = QFont("Consolas")
        mono.setStyleHint(QFont.StyleHint.TypeWriter)
        self._ttl_preview.setFont(mono)
        self._ttl_preview.setPlaceholderText(
            "Select a run to preview its parameter card."
        )
        layout.addWidget(self._ttl_preview, stretch=3)

        layout.addWidget(QLabel("Training Log"))
        self._log_thumb = _LogThumbnail(right)
        layout.addWidget(self._log_thumb, stretch=2)

        self._splitter.addWidget(right)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_material(self, material_uri: str) -> None:
        """Repopulate the table for ``material_uri``.

        Calls the injected ``query_fn`` and refills the table.
        Empty results swap the table out for the
        "No runs found for this material" placeholder.  TTL preview
        and log thumbnail are cleared either way.

        Parameters
        ----------
        material_uri : str
            Material URI in any form the ``query_fn`` accepts -
            typically prefixed (``dyn:A356``).
        """
        try:
            summaries = list(self._query_fn(material_uri))
        except Exception:
            logger.exception(
                "query_fn raised for material %s; treating as empty",
                material_uri,
            )
            summaries = []

        self._summaries = summaries
        self._populate_table(summaries)
        self._clear_detail()

        if summaries:
            self._left_stack.setCurrentIndex(0)
            # Auto-select row 0 for a useful default state.
            self._table.setCurrentCell(0, 0)
        else:
            self._left_stack.setCurrentIndex(1)

    def current_summary(self) -> CalibrationRunSummary | None:
        """Return the currently-selected summary, or ``None`` on no selection.

        Public mirror of :meth:`_summary_at` keyed off
        ``self._table.currentRow()`` — safe to call from outside the
        ``currentCellChanged`` slot since the property is settled
        between Qt event-loop iterations.
        """
        return self._summary_at(self._table.currentRow())

    def selected_summaries(self) -> list[CalibrationRunSummary]:
        """Every selected row's summary, in visual (top-to-bottom) order.

        Multi-row mirror of :meth:`current_summary`, backing the
        Build Ensemble action.  Rows are resolved through the same
        column-0 user-role index, so the mapping survives header
        sorts.
        """
        model = self._table.selectionModel()
        if model is None:
            return []
        rows = sorted(index.row() for index in model.selectedRows())
        summaries = [self._summary_at(row) for row in rows]
        return [s for s in summaries if s is not None]

    # ------------------------------------------------------------------
    # Table population
    # ------------------------------------------------------------------

    def _populate_table(
        self, summaries: list[CalibrationRunSummary]
    ) -> None:
        """Refill the table.

        Sorting is disabled during the insert loop to dodge Qt
        only-1-row-survives bug when ``insertRow`` triggers a
        resort mid-insert (same trick used by
        :class:`ModelBrowserPage._build_table`).  Sorting is
        re-enabled afterwards so headers stay clickable.
        """
        self._table.setSortingEnabled(False)
        self._table.setRowCount(0)
        for idx, summary in enumerate(summaries):
            row = self._table.rowCount()
            self._table.insertRow(row)
            for col, item in enumerate(self._row_items(summary)):
                if col == 0:
                    item.setData(self._SUMMARY_ROLE, idx)
                self._table.setItem(row, col, item)
        self._table.resizeColumnsToContents()
        # Reset the header sort indicator before re-enabling so Qt
        # does not auto-sort by column 0 the moment sorting flips
        # back on (which would scramble the insertion-order row
        # mapping the user just saw).  Columns stay clickable for
        # sort, but rows render in insertion order until the user
        # explicitly picks a column.
        self._table.horizontalHeader().setSortIndicator(
            -1, Qt.SortOrder.AscendingOrder,
        )
        self._table.setSortingEnabled(True)

    def _row_items(
        self, summary: CalibrationRunSummary
    ) -> list[QTableWidgetItem]:
        """Build the 13 column items for one summary.

        Numeric columns use :class:`NumericTableItem` so header
        sorts compare floats instead of strings.  ``None`` /
        missing-key values render as em-dash and sort to the end.
        """
        jc = summary.jc_params or {}
        type_label = "Ensemble" if summary.is_ensemble else "Single"
        active_glyph = ACTIVE_GLYPH if summary.is_active else INACTIVE_GLYPH

        ccc_text = (
            f"{summary.mean_ccc:.3f}" if summary.mean_ccc is not None else "—"
        )

        # Truncate ISO-ish timestamps to the date prefix when long
        # ("2026-05-22T14:33:01" -> "2026-05-22").  Anything < 11
        # chars passes through untouched.
        ts = summary.timestamp or ""
        ts_display = ts[:10] if len(ts) > 10 else ts

        items: list[QTableWidgetItem] = [
            QTableWidgetItem(summary.run_name),
            QTableWidgetItem(summary.method),
            QTableWidgetItem(type_label),
            NumericTableItem(str(summary.n_seeds), float(summary.n_seeds)),
            self._jc_item(jc.get("A")),
            self._jc_item(jc.get("B")),
            self._jc_item(jc.get("n")),
            self._jc_item(jc.get("C")),
            self._jc_item(jc.get("m")),
            NumericTableItem(ccc_text, summary.mean_ccc),
            NumericTableItem(str(summary.n_tests), float(summary.n_tests)),
            QTableWidgetItem(active_glyph),
            QTableWidgetItem(ts_display),
        ]
        # Centre the Active glyph for visual scan.
        items[11].setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        return items

    @staticmethod
    def _jc_item(value: float | None) -> NumericTableItem:
        """Format a JC parameter cell - em-dash when missing.

        Three decimal places matches the user-facing precision used
        on Page 4 (Evaluation) for the same five parameters.
        """
        if value is None:
            return NumericTableItem("—", None)
        try:
            return NumericTableItem(f"{float(value):.3f}", float(value))
        except (TypeError, ValueError):
            return NumericTableItem(str(value), None)

    # ------------------------------------------------------------------
    # Selection / detail population
    # ------------------------------------------------------------------

    def _on_current_cell_changed(
        self,
        current_row: int,
        current_col: int,
        previous_row: int,
        previous_col: int,
    ) -> None:
        """Repopulate detail pane and emit :attr:`run_selected`.

        ``currentCellChanged`` fires for row *and* column moves;
        column-only moves don't change the active summary so they're
        ignored.  The first time the table populates, Qt fires this
        with ``previous_row == -1`` — let that through so the
        auto-row-0 selection still propagates downstream.

        Reads the row index from the ``current_row`` slot argument
        rather than ``self._table.currentRow()`` — at this point in
        Qt's event ordering the property is not yet refreshed and
        the latter would return the stale (pre-change) row.
        """
        if current_row < 0:
            self._clear_detail()
            return
        if current_row == previous_row and previous_row >= 0:
            return  # column-only move, nothing for the detail pane
        summary = self._summary_at(current_row)
        if summary is None:
            self._clear_detail()
            return
        self._populate_detail(summary)
        self.run_selected.emit(summary)

    def _on_selection_changed(self) -> None:
        """Re-emit the settled multi-selection as summaries."""
        self.selection_changed.emit(self.selected_summaries())

    def _summary_at(self, row: int) -> CalibrationRunSummary | None:
        """Resolve the summary for the row using the column-0 user-role index."""
        if row < 0:
            return None
        item = self._table.item(row, 0)
        if item is None:
            return None
        idx = item.data(self._SUMMARY_ROLE)
        if idx is None or idx >= len(self._summaries):
            return None
        return self._summaries[idx]

    def _populate_detail(self, summary: CalibrationRunSummary) -> None:
        """Load TTL + epoch-log thumbnail for ``summary``."""
        # Writer emits ``<run_name>_parameter_card.ttl`` (e.g.
        # ``PINN_A356_005_parameter_card.ttl``); match by glob so
        # the launcher stays agnostic to the run-name slug rule.
        run_dir = Path(summary.run_dir)
        ttl_matches = sorted(run_dir.glob("*_parameter_card.ttl"))
        if ttl_matches:
            ttl_path = ttl_matches[0]
            try:
                self._ttl_preview.setPlainText(
                    ttl_path.read_text(encoding="utf-8")
                )
            except OSError as exc:
                logger.debug("Cannot read TTL %s: %s", ttl_path, exc)
                self._ttl_preview.setPlainText(
                    f"# Could not read {ttl_path.name}: {exc}"
                )
        else:
            self._ttl_preview.setPlainText(
                f"# *_parameter_card.ttl not found under {run_dir}"
            )

        log_path = summary.log_csv_path
        if log_path is None:
            # Back-compat path for callers that didn't populate the
            # field (e.g. older tests / stubs).  Single-seed runs
            # store the log under ``<run_dir>/logs/epoch_metrics.csv``.
            log_path = Path(summary.run_dir) / "logs" / "epoch_metrics.csv"
        if log_path is not None and Path(log_path).is_file():
            self._log_thumb.show_log(Path(log_path))
        else:
            self._log_thumb.show_placeholder("No training log available.")

    def _clear_detail(self) -> None:
        """Wipe TTL preview + log thumbnail back to their empty states."""
        self._ttl_preview.clear()
        self._log_thumb.show_placeholder("No training log available.")