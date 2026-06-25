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
each numeric cell via :func:`format_metric_cell` which switches
between bare-value (single-seed / per-seed) and median±IQR
(ensemble row) shapes.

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
- :func:`format_metric_cell`
"""

from __future__ import annotations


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
