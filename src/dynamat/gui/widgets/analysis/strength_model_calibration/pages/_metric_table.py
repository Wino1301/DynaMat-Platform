"""Shared per-test metric table schema for Pages 5, 6, 11.

Role
----
Single source of truth for the per-test metrics table consumed by
three calibration-wizard pages:

- Page 5 (Model Assessor) — full-cohort fit-quality view.
- Page 6 (Residual Overlay) — drill-down with per-test plot.
- Page 11 (Forward Validation) — per-test forward-solver compare.

Each page builds a ``QTableWidget`` keyed off
:data:`TABLE_METRICS` (column field / format spec) and renders
each numeric cell via :func:`metric_cell_item`, which pairs the
:func:`format_metric_cell` text — bare-value for single-seed /
per-seed rows, median±IQR for ensemble rows — with the numeric
sort key from :func:`central_value` so header sorts compare
floats.  Without the key Qt sorts the formatted strings and
``"9.50"`` lands after ``"12.30"``.

Pages 6 and 11 additionally map a selected row back to its
``per_test`` dict.  Row index is *not* a valid key for that: the
tables enable sorting, and ``setSortingEnabled(True)`` makes Qt
immediately re-sort by the header's sort-indicator column, so the
visible row order diverges from the ``per_test`` list order the
page cached at populate time.  :func:`tag_row_index` /
:func:`metrics_at` carry the cache index in a user-data role on
column 0 instead — the same idiom
:class:`CalibrationBrowsePanel` uses for its run summaries.

A run that held tests out (its validation set, H34) carries their rows
apart, as ``validation_per_test``.  Page 5 (Model Assessor) and the Fit
Assessment page list them after the training rows, with a Set column
(:data:`SET_TRAINING` / :data:`SET_VALIDATION`), and draw them as a
second trace (:data:`VALIDATION_POINT_STYLE`).

Pre-2026-05-21 the schema + formatter were copy-pasted into each
of the three pages with "byte-for-byte mirror" docstrings.  That
was always going to drift; this module collapses the duplication.

Ontology Terms
--------------
None.  Pure formatting; no RDF write paths cross this module.

Related Modules
---------------
- :mod:`...state.calibration_state` —
  :meth:`CalibrationState.is_ensemble_row_selected` is the
  authoritative source for the ``ensemble_mode`` arg consumers
  pass to :func:`format_metric_cell`.
- :mod:`dynamat.models.calibration.pinn.assessment.ensemble_assessor` —
  produces the ``{field}_median`` / ``{field}_iqr`` keys this
  module's ensemble-mode branch reads.
- :mod:`dynamat.models.calibration.pinn.assessment.model_assessor` —
  produces the bare ``{field}`` keys this module's per-seed /
  single-seed branch reads.

Public API
----------
- :data:`TABLE_METRICS`
- :data:`METRICS_ROLE`
- :func:`format_metric_cell`
- :func:`metric_cell_item`
- :func:`central_value`
- :func:`tag_row_index`
- :func:`metrics_at`
- :data:`SET_TRAINING` / :data:`SET_VALIDATION` / :data:`VALIDATION_POINT_STYLE`
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QTableWidget, QTableWidgetItem

from .._table_items import NumericTableItem


#: Per-test metric column ordering used by Pages 5 / 6 / 11.
#: ``(field, format-spec)`` tuples.  ``field`` is the per-test
#: dict key produced by :class:`ModelAssessor` (single-seed /
#: per-seed) or :class:`EnsembleAssessor` (ensemble-row, where the
#: actual key is ``{field}_median`` plus a companion
#: ``{field}_iqr``).  Pages prepend a ``Test ID`` column at index
#: 0; this tuple starts at column index 1.
TABLE_METRICS: tuple[tuple[str, str], ...] = (
    ("RMSE",            "{:.2f}"),
    ("NRMSE",           "{:.4f}"),
    ("CCC",             "{:.4f}"),
    ("mean_bias",       "{:.2f}"),
    ("rho_e",           "{:.3f}"),
    ("adequacy_ratio",  "{:.3f}"),
)

#: Qt user-data role holding the ``per_test`` cache index on each
#: row's column-0 item.  Survives header sorts, unlike the row
#: index.  Offset from ``UserRole`` so it cannot collide with the
#: bare-``UserRole`` payloads other wizard tables store.
METRICS_ROLE = Qt.ItemDataRole.UserRole + 1

#: The Set column's text: a test the card was fitted to, and one the run
#: held out of training to score the card on (its validation set).
SET_TRAINING = "Training"
SET_VALIDATION = "Validation"

#: Marker style of a validation test's point beside the training tests'
#: blue circles, on the assessment pages' scatter plots.
VALIDATION_POINT_STYLE: dict[str, str] = {
    "color": "#ff7f0e", "marker": "s", "linestyle": "None",
}


def format_metric_cell(
    row: dict,
    field: str,
    fmt: str,
    ensemble_mode: bool,
) -> str:
    """Pick median±IQR or bare-value cell text; ``"—"`` when missing.

    Parameters
    ----------
    row : dict
        One per-test row from either :class:`AssessmentResult`'s
        ``per_test`` list (single-seed / per-seed: bare
        ``{field}`` keys) or :class:`EnsembleAssessmentResult`'s
        ``per_test`` list (ensemble-row:
        ``{field}_median`` + ``{field}_iqr`` pairs).
    field : str
        The metric key to format (without the ``_median`` /
        ``_iqr`` suffix).  Must be one of the field names in
        :data:`TABLE_METRICS`.
    fmt : str
        Python ``format``-style spec for the numeric value (e.g.
        ``"{:.2f}"``).  Applied to both the median and the IQR
        when in ensemble mode.
    ensemble_mode : bool
        ``True`` when the active model is the ensemble aggregate
        row — pick from ``{field}_median`` / ``{field}_iqr``.
        ``False`` for single-seed and per-seed rows — pick from
        bare ``{field}``.  Source of truth is
        :meth:`CalibrationState.is_ensemble_row_selected`.

    Returns
    -------
    str
        Cell text — either ``"<median> ± <iqr>"`` (ensemble),
        ``"<value>"`` (per-seed / single-seed), or ``"—"``
        (missing).  When ensemble mode has the median but not the
        IQR (degenerate corner case), returns the bare median.
    """
    if ensemble_mode:
        median = row.get(f"{field}_median")
        iqr = row.get(f"{field}_iqr")
        if median is None:
            return "—"
        base = fmt.format(median)
        if iqr is not None:
            return f"{base} ± {fmt.format(iqr)}"
        return base
    value = row.get(field)
    if value is None:
        return "—"
    return fmt.format(value)


def central_value(row: dict, field: str) -> float | None:
    """Pick the central value for a per-test field, as a float.

    Ensemble rows expose ``{field}_median``; per-seed / single-seed
    rows expose the bare ``{field}``.  One accessor keeps the table
    cells, the sort keys, and the assessor page's scatter plots
    agnostic of which schema they were handed.

    Parameters
    ----------
    row : dict
        One per-test metrics row.
    field : str
        Metric key without the ``_median`` / ``_iqr`` suffix.

    Returns
    -------
    float or None
        ``None`` when the field is absent, ``None``, or not
        coercible to float.
    """
    value = row.get(f"{field}_median") if f"{field}_median" in row \
        else row.get(field)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def metric_cell_item(
    row: dict,
    field: str,
    fmt: str,
    ensemble_mode: bool,
) -> NumericTableItem:
    """Build one metric cell: formatted text + numeric sort key.

    The display text carries formatting the sort must ignore — an
    em-dash for missing values, ``"12.30 ± 1.50"`` on ensemble rows
    — so the key travels beside the text on a
    :class:`NumericTableItem` rather than being re-parsed from it.
    Ensemble cells sort on the median, which is the number the
    user is comparing when they click the header.

    Parameters
    ----------
    row : dict
        One per-test metrics row.
    field : str
        Metric key without the ``_median`` / ``_iqr`` suffix.
    fmt : str
        Python ``format``-style spec, e.g. ``"{:.2f}"``.
    ensemble_mode : bool
        ``True`` to render the median±IQR shape.  See
        :func:`format_metric_cell`.

    Returns
    -------
    NumericTableItem
        Cell ready for ``setItem``.  Missing values render as an
        em-dash with a ``None`` key, which sorts to the bottom.
    """
    return NumericTableItem(
        format_metric_cell(row, field, fmt, ensemble_mode),
        central_value(row, field),
    )


def tag_row_index(item: QTableWidgetItem, index: int) -> QTableWidgetItem:
    """Stamp a row's ``per_test`` cache index onto its column-0 item.

    Parameters
    ----------
    item : QTableWidgetItem
        The column-0 (Test ID) item for the row being inserted.
    index : int
        Position of the row's dict in the page's ``per_test``
        cache — i.e. the enumerate index of the populate loop, not
        the table row number (they coincide only until the first
        sort).

    Returns
    -------
    QTableWidgetItem
        The same item, so callers can inline the tag into a
        ``setItem`` call.
    """
    item.setData(METRICS_ROLE, index)
    return item


def metrics_at(
    table: QTableWidget,
    row: int,
    cache: list[dict],
) -> dict | None:
    """Resolve a visible row back to its ``per_test`` dict.

    Reads the cache index stamped by :func:`tag_row_index` rather
    than treating ``row`` as the cache position, so the lookup stays
    correct after the user sorts by any column — and on landing,
    where ``setSortingEnabled(True)`` has already re-sorted the rows
    out of cache order before the page auto-selects row 0.

    Parameters
    ----------
    table : QTableWidget
        The per-test metrics table.
    row : int
        Visible row index, as delivered by ``currentCellChanged``
        or ``currentRow()``.
    cache : list of dict
        The page's ``per_test`` cache, in populate order.

    Returns
    -------
    dict or None
        The matching per-test metrics dict, or ``None`` when the
        row is out of range, unstamped, or points past the cache
        (stale selection against a freshly repopulated table).
    """
    if row < 0:
        return None
    item = table.item(row, 0)
    if item is None:
        return None
    index = item.data(METRICS_ROLE)
    if not isinstance(index, int) or not 0 <= index < len(cache):
        return None
    return cache[index]
