"""ModelBrowserWidget: shared per-model table for ensemble calibrations.

Role
----
Lifted out of the Page 7 (Model Evolution) layout so every other
wizard page that needs to scope its render to a single model can
host the same table without duplicating the population, sorting,
highlighting, and selection logic.

The widget is **ensemble-only**.  Single-seed runs only have one
model — there is nothing to browse — so consumer pages gate on
:meth:`CalibrationState.is_ensemble` and skip instantiating the
widget entirely.  The widget defensively handles a non-ensemble
state (renders a one-row "single_run" table) so misuse fails soft
rather than hard.

Layout: a single :class:`QTableWidget` with the same columns the
old Page 7 used (model label + 5 JC parameters + 3 assessment
medians).  An extra "Ensemble (median)" row is **prepended** for
ensemble runs, carrying the cross-seed consensus values from
:attr:`EnsembleResult.consensus_params` for the JC columns and the
median-of-medians from :class:`EnsembleAssessor` for the metric
columns.  The label includes "(median)" so the user sees how the
ensemble values were computed inline.

Selection emits :attr:`model_selected` with one of:

- The literal string ``"ensemble"`` (exported as
  :data:`SELECTED_MODEL_ENSEMBLE` in
  :mod:`...state.calibration_state`) — the aggregate row was picked.
- An ``int`` — the 0-based seed index into
  :attr:`EnsembleResult.seed_results`.

The selection is also written to ``state.selected_model_id`` so
consumer pages can read the active model from anywhere without
needing a direct reference to the widget instance.  The widget
auto-selects the Ensemble (median) row on every populate so the
user lands on the headline aggregate view first.

Ontology Terms
--------------
None.  Reads + writes pure runtime state.

Related Modules
---------------
- :mod:`...state.calibration_state` — :data:`SELECTED_MODEL_ENSEMBLE`
  sentinel, ``state.selected_model_id`` write target, and
  :meth:`CalibrationState.get_ensemble_assessment` lazy accessor.
- :mod:`dynamat.models.calibration.pinn.assessment.ensemble_assessor` —
  source of the ensemble row's metric columns.
- :mod:`...pages.model_browser_page` — Page 7 (renamed "Model
  Evolution"): the original home of the table; now hosts this
  widget plus its checkpoint-progression view.
- :mod:`...pages.evaluation_page` / :mod:`...pages.model_assessor_page`
  / :mod:`...pages.ood_surfaces_page` /
  :mod:`...pages.forward_predictions_page` /
  :mod:`...pages.forward_validation_page` — consumers that embed
  the widget when ``state.is_ensemble()`` is true.

Public API
----------
- :class:`ModelBrowserWidget`
- :attr:`ModelBrowserWidget.model_selected` — ``pyqtSignal(object)``
- :data:`TABLE_COLUMNS` — column-spec tuple kept here so consumer
  pages that need to know the schema can import it.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QFont
from PyQt6.QtWidgets import (
    QAbstractItemView, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from .._table_items import fit_table_height
from ..state.calibration_state import SELECTED_MODEL_ENSEMBLE

if TYPE_CHECKING:
    from ..state.calibration_state import CalibrationState

logger = logging.getLogger(__name__)


#: Column ordering for the model table.  ``(header, key)`` pairs;
#: ``key`` is a dotted path consumed by :meth:`_extract_cell`.  Kept
#: at module level so consumer pages (and tests) can import the
#: schema without instantiating the widget.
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


class ModelBrowserWidget(QWidget):
    """Per-model selection table for ensemble calibration runs.

    Parameters
    ----------
    state : CalibrationState
        Shared wizard state.  Reads ``state.training_result`` (an
        :class:`EnsembleResult` carrying ``seed_results`` +
        ``consensus_params``), invokes
        :meth:`state.get_ensemble_assessment` for the ensemble row's
        metric columns, and writes the active selection to
        ``state.selected_model_id``.
    parent : QWidget or None
        Standard Qt parent.

    Signals
    -------
    model_selected(object)
        Emitted on every selection change.  Argument is either an
        ``int`` (seed index in :attr:`EnsembleResult.seed_results`)
        or the literal string ``"ensemble"``
        (:data:`SELECTED_MODEL_ENSEMBLE`).  Consumer pages connect
        their re-render handler to this signal.

    Attributes
    ----------
    _table : QTableWidget
        The single content widget.  Single-row selection, sorting
        enabled (toggled off around populate to dodge Qt's
        only-1-row-survives bug).
    _row_to_model_id : list[int | str]
        Parallel-to-rows lookup table — row N's model id at index N.
        Ensemble row contributes the ``"ensemble"`` string at index 0
        when present; subsequent rows carry the integer seed indices.
    _auto_height : int | None
        Row cap set by :meth:`set_auto_height`.  ``None`` (default)
        leaves the widget elastic — it takes whatever height its
        layout gives it and scrolls internally.
    """

    #: Row cap applied by :meth:`set_auto_height` when the caller does
    #: not name one.  An ensemble carries the aggregate row plus one
    #: row per seed; runs beyond this many seeds are rare enough that
    #: falling back to an internal scrollbar is the right trade against
    #: a table that would push everything below it off the page.
    DEFAULT_AUTO_HEIGHT_ROWS = 12

    model_selected = pyqtSignal(object)  # int | str

    def __init__(
        self,
        state: "CalibrationState",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.state = state
        self._row_to_model_id: list[int | str] = []
        self._table: QTableWidget | None = None
        self._auto_height: int | None = None
        self._build_ui()

    def set_auto_height(self, max_rows: int | None = DEFAULT_AUTO_HEIGHT_ROWS) -> None:
        """Size the table to its rows instead of stretching to fill.

        Opt-in, because it is only right where the widget sits in a
        *scrolled* column: a page whose left panel is a plain
        ``QVBoxLayout`` wants the table elastic, and one whose left
        panel is a ``QScrollArea`` wants it whole so it does not
        compete for height with the blocks below it.

        Applies immediately and on every subsequent
        :meth:`populate` / :meth:`clear`.

        Parameters
        ----------
        max_rows : int or None, optional
            Row cap; beyond it the internal scrollbar returns.
            Defaults to :data:`DEFAULT_AUTO_HEIGHT_ROWS`.  Pass
            ``None`` to fit every row unconditionally.
        """
        self._auto_height = max_rows if max_rows is not None else 0
        # 0 is the "no cap" sentinel for _apply_auto_height; None on the
        # attribute means the feature is off entirely, so the two
        # meanings cannot collide.
        self._apply_auto_height()

    def _apply_auto_height(self) -> None:
        """Re-fit the table height when auto-height is enabled; else no-op."""
        if self._auto_height is None or self._table is None:
            return
        fit_table_height(
            self._table, max_rows=self._auto_height or None,
        )

    def _build_ui(self) -> None:
        """Construct the single-table layout.

        No group box wrapper — consumer pages already wrap the widget
        in their own labeled section ("Available Models") if they
        want, and double-wrapping wastes vertical space.
        """
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        headers = [h for h, _ in TABLE_COLUMNS]
        self._table = QTableWidget(0, len(headers))
        self._table.setHorizontalHeaderLabels(headers)
        self._table.horizontalHeader().setStretchLastSection(True)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows,
        )
        self._table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection,
        )
        self._table.setSortingEnabled(False)
        self._table.currentCellChanged.connect(self._on_row_changed)
        layout.addWidget(self._table)

    # ------------------------------------------------------------------
    # Population
    # ------------------------------------------------------------------

    def populate(self) -> None:
        """Read state and rebuild the table from scratch.

        Idempotent — safe to call on every page entry.  The default
        selection lands on the Ensemble (median) row for ensemble
        runs (writes :data:`SELECTED_MODEL_ENSEMBLE` to
        ``state.selected_model_id``); single-seed runs land on row 0
        (the only model) with no special sentinel.
        """
        if self._table is None:
            return
        models = self._collect_models()
        self._row_to_model_id = [m["__model_id__"] for m in models]
        self._fill_table(models)
        self._auto_select()

    def _collect_models(self) -> list[dict]:
        """Build the model records that drive the table rows.

        Returns
        -------
        list[dict]
            One entry per table row in display order.  The synthetic
            ``"__model_id__"`` key carries the value that will be
            emitted on selection (string ``"ensemble"`` or int seed
            index).  Other keys (``label``, ``jc_params``, ``summary``)
            feed :meth:`_extract_cell`.
        """
        if self.state.is_ensemble():
            return self._collect_ensemble_models()
        return self._collect_single_seed_models()

    def _collect_ensemble_models(self) -> list[dict]:
        """Ensemble-run table: 1 aggregate row + N per-seed rows."""
        result = self.state.training_result
        if result is None:
            return []

        models: list[dict] = []

        # ── Ensemble (median) row — prepended ──
        consensus = getattr(result, "consensus_params", None) or {}
        ens_assess = self.state.get_ensemble_assessment() or {}
        ens_summary = ens_assess.get("summary", {}) if ens_assess else {}
        models.append({
            "__model_id__": SELECTED_MODEL_ENSEMBLE,
            "label": "Ensemble (median)",
            "jc_params": consensus,
            "summary": ens_summary,
        })

        # ── Per-seed rows ──
        for idx, sr in enumerate(getattr(result, "seed_results", []) or []):
            tr = getattr(sr, "training_result", None)
            assessment = getattr(sr, "assessment", None) or {}
            models.append({
                "__model_id__": idx,
                "label": getattr(sr, "label", f"seed_{idx + 1:02d}"),
                "jc_params": getattr(tr, "jc_params", {}) or {},
                "summary": assessment.get("summary", {}),
            })
        return models

    def _collect_single_seed_models(self) -> list[dict]:
        """Defensive single-seed fallback — one row, no aggregate.

        Consumer pages gate on ``state.is_ensemble()`` and skip
        instantiating the widget in single-seed mode, but if a
        caller wires it up anyway the widget renders one row so the
        misuse fails soft.
        """
        result = self.state.training_result
        if result is None:
            return []
        assessment = self.state.assessment or {}
        return [{
            "__model_id__": 0,
            "label": "single_run",
            "jc_params": getattr(result, "jc_params", {}) or {},
            "summary": assessment.get("summary", {}),
        }]

    def _fill_table(self, models: list[dict]) -> None:
        """Write models into the table.

        Sorting is intentionally **disabled** for this widget — the
        row order is semantic (ensemble row first, then seeds in
        their populate-time order) and the consumer pages key off
        ``_row_to_model_id`` parallel to the populate order.  A
        user-triggered sort would desync the parallel list from the
        visible row order without a hidden-data-role workaround,
        and the ensemble row should always appear at the top
        regardless of CCC / RMSE numerics.  CCC highlights still
        carry the seed-quality signal visually.
        """
        if self._table is None:
            return
        self._table.setRowCount(0)
        for model in models:
            row = self._table.rowCount()
            self._table.insertRow(row)
            for col, (_, key) in enumerate(TABLE_COLUMNS):
                item = QTableWidgetItem(_extract_cell(model, key))
                self._table.setItem(row, col, item)
        self._style_ensemble_row(models)
        self._apply_ccc_highlights(models)
        self._table.resizeColumnsToContents()
        self._apply_auto_height()

    def _style_ensemble_row(self, models: list[dict]) -> None:
        """Bold + subtle blue tint on the Ensemble (median) row.

        Visual distinction so the user can tell at a glance that the
        first row aggregates the seeds below.  Tint is a low-alpha
        blue — high enough contrast against the dark theme to read,
        low enough not to fight the CCC green / red tints further
        down the table.
        """
        if self._table is None:
            return
        bold = QFont()
        bold.setBold(True)
        blue = QBrush(QColor(33, 150, 243, 60))
        for row, model in enumerate(models):
            if model["__model_id__"] != SELECTED_MODEL_ENSEMBLE:
                continue
            for col in range(self._table.columnCount()):
                item = self._table.item(row, col)
                if item is None:
                    continue
                item.setBackground(blue)
                item.setFont(bold)

    def _apply_ccc_highlights(self, models: list[dict]) -> None:
        """Tint top / bottom CCC per-seed rows green / red.

        Ensemble row excluded from ranking.  Skipped entirely when
        fewer than two per-seed rows are in play (single-row table
        or 1-seed ensemble — comparison is meaningless).  Identical
        ``k`` choice to the original Page 7 implementation:
        ``k = max(1, min(3, N // 4))``.
        """
        if self._table is None:
            return
        ranked = []
        for row, model in enumerate(models):
            if model["__model_id__"] == SELECTED_MODEL_ENSEMBLE:
                continue
            ccc = (model.get("summary") or {}).get("CCC_median")
            if ccc is None:
                continue
            try:
                ranked.append((row, float(ccc)))
            except (TypeError, ValueError):
                continue
        if len(ranked) < 2:
            return

        ranked.sort(key=lambda x: x[1])
        n_per_seed = len(ranked)
        k = max(1, min(3, n_per_seed // 4 or 1))
        worst = {row for row, _ in ranked[:k]}
        best = {row for row, _ in ranked[-k:]}
        worst -= best

        green = QBrush(QColor(46, 125, 50, 80))
        red = QBrush(QColor(198, 40, 40, 80))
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

    # ------------------------------------------------------------------
    # Selection
    # ------------------------------------------------------------------

    def _auto_select(self) -> None:
        """Drive the table to a sensible default row on populate.

        - Empty: no selection.
        - Ensemble: row 0 (the Ensemble (median) aggregate).
        - Single-seed (defensive): row 0 (the only row).

        Setting ``setCurrentCell`` fires ``currentCellChanged`` which
        in turn fires ``model_selected``, so consumer pages get the
        default-selection event for free without a separate kick.
        """
        if self._table is None or self._table.rowCount() == 0:
            return
        self._table.setCurrentCell(0, 0)

    def _on_row_changed(
        self,
        current_row: int,
        current_col: int,
        previous_row: int,
        previous_col: int,
    ) -> None:
        """Translate row → model_id, update state, emit signal.

        ``currentCellChanged`` fires for column moves too — we filter
        to row changes only so consumers don't see spurious re-render
        triggers when the user clicks a different column on the same
        row.  The signal carries the model id (int or
        ``"ensemble"``) directly so handlers don't need to look up the
        row themselves.
        """
        if current_row == previous_row:
            return
        if current_row < 0 or current_row >= len(self._row_to_model_id):
            return
        model_id = self._row_to_model_id[current_row]
        self.state.selected_model_id = model_id
        self.model_selected.emit(model_id)

    def current_model_id(self) -> int | str | None:
        """Return the currently selected model id (or ``None`` if empty)."""
        if self._table is None:
            return None
        row = self._table.currentRow()
        if row < 0 or row >= len(self._row_to_model_id):
            return None
        return self._row_to_model_id[row]

    def select_ensemble(self) -> None:
        """Programmatic select of the Ensemble (median) row.

        Looks up the ensemble row's index in :attr:`_row_to_model_id`
        and drives the table there.  No-op when the ensemble row
        isn't present (single-seed table).
        """
        if self._table is None:
            return
        for row, mid in enumerate(self._row_to_model_id):
            if mid == SELECTED_MODEL_ENSEMBLE:
                self._table.setCurrentCell(row, 0)
                return

    def select_seed(self, seed_idx: int) -> None:
        """Programmatic select of the per-seed row at ``seed_idx``.

        No-op when the seed isn't in the table.
        """
        if self._table is None:
            return
        for row, mid in enumerate(self._row_to_model_id):
            if mid == seed_idx:
                self._table.setCurrentCell(row, 0)
                return

    def clear(self) -> None:
        """Reset the table to empty — used by consumer ``_clear_display``."""
        if self._table is not None:
            self._table.setRowCount(0)
        self._row_to_model_id = []
        self._apply_auto_height()


# ----------------------------------------------------------------------
# Module-level helpers
# ----------------------------------------------------------------------

def _extract_cell(model: dict, key: str) -> str:
    """Format one model attribute for table display.

    Mirrors :meth:`ModelBrowserPage._extract_cell` from the original
    Page 7 implementation; lifted out as a free function so the
    widget instance stays focused on Qt-specific concerns.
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
