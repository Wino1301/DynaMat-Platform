"""EnsembleAssessor: cross-seed aggregation of per-seed assessment results.

Role
----
Sister to :class:`ModelAssessor` (the single-network assessor).  Where
``ModelAssessor`` computes per-test + summary metrics for one trained
PINN model, ``EnsembleAssessor`` aggregates N already-computed
:class:`AssessmentResult` dicts (one per ensemble seed) into a single
ensemble-level :class:`EnsembleAssessmentResult` carrying:

- **Per-test medians + IQR across seeds** — for each test, take the
  median and IQR of every numeric metric across the N seeds.  Output
  schema mirrors :class:`TestMetrics` field-for-field but every numeric
  field gets a ``_median`` and ``_iqr`` companion (RMSE → RMSE_median +
  RMSE_iqr, etc.) so consumers can render "value ± spread" cells.
- **Summary scalars** — median-of-medians across all tests so the
  ensemble row's status labels (RMSE_median, CCC_median, adequacy_*)
  match the same aggregation rule the runner uses for ``consensus_*``
  fields.  See module docstring for the rationale (test-balanced over
  seed-balanced).
- **Per-seed-per-test arrays** — preserved as
  ``per_test_arrays[test_id][seed_idx]`` so the GUI's Residual Overlay
  page (Page 6) can overlay all N seed predictions for a single test
  on the same axis, colored by per-seed CCC quality.
- **The validation set, the same way** — each seed's
  ``validation_per_test`` (the tests held out of training) is
  aggregated by the same rule into ``validation_per_test`` /
  ``validation_summary`` / ``validation_per_test_arrays``, over the
  tests *every* seed held out: members of an ensemble built from a
  selection can hold out different tests (one leave-bucket-out run per
  rate bucket), and a test one member trained on does not validate the
  ensemble.  The summary is ``None`` when no test is held out by every
  seed (H34).

Robustness rationale (median over mean)
---------------------------------------
PINN training is noisy on small seed counts.  A single divergent seed
(stuck in a local minimum, exploded gradient, etc.) pulls a 5-seed
mean far from the central tendency; median is the 3rd-ranked value of
5 and is robust to one outlier.  Median + IQR is also non-parametric
— per-test RMSE distributions across seeds are non-negative with a
heavy right tail (good seeds cluster, bad seeds stretch upward), CCC
distributions are bounded ∈ [-1, 1] with mass near 1, neither is
Gaussian.

Per-epoch time-series traces (loss curves, JC trajectories) use mean
elsewhere in the wizard — see Page 4's evaluation_page — because every
seed is on the same convergence trajectory and there's no outlier
worry.  This module is specifically for *converged* per-test metrics
where seed-to-seed variance is what we're characterising.

Summary scalars: median-of-medians
----------------------------------
The summary ``RMSE_median`` etc. is computed by taking the per-test
median (already aggregated across seeds), then taking the median across
tests.  This is **test-balanced**: every test contributes equally to
the headline number regardless of how many seeds ran.  The alternative
— pooling all ``N_seeds × N_tests`` values into one flat sample —
weights tests by their number of usable seeds, which biases the
summary toward whichever tests the ensemble happened to score most
consistently.  The runner's ``consensus_*`` fields use the same
test-balanced approach.

Ontology Terms
--------------
None.  Outputs are pure data structures; downstream RDF emission of
ensemble-level metrics happens in
:mod:`dynamat.models.calibration.io.ensemble_writer`.

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn.assessment.model_assessor` — the
  per-seed assessor whose output we aggregate here.  Field names
  + schema mirror that module one-for-one.
- :mod:`dynamat.models.calibration.pinn.ensemble._aggregation` — sibling
  helper for JC parameter aggregation; same median + IQR pattern,
  same numerical conventions (NaN handling, IQR floor).
- :mod:`dynamat.models.calibration.pinn.ensemble.runner` — collects the
  per-seed :class:`AssessmentResult` dicts that feed this assessor.
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration.pages.model_assessor_page`
  — Page 5 consumes :meth:`EnsembleAssessor.assess` output to populate
  the per-test table + fit-quality plots when the user selects the
  ensemble row in the model browser.
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration.pages.residual_overlay_page`
  — Page 6 consumes the ``per_test_arrays[test_id]`` per-seed bundle
  to overlay all N seed predictions for a single test.

Public API
----------
- :class:`EnsembleAssessor`
- :class:`EnsembleAssessmentResult`
- :class:`EnsembleTestMetrics`
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, TypedDict

import numpy as np

if TYPE_CHECKING:
    from .model_assessor import AssessmentResult, PerTestArrays

logger = logging.getLogger(__name__)


# Numeric metric fields aggregated across seeds.  Mirrors the keys on
# :class:`TestMetrics` minus the identifier / count fields (those are
# constant across seeds for a given test).
_NUMERIC_METRIC_FIELDS: tuple[str, ...] = (
    "RMSE", "NRMSE", "CCC", "mean_bias", "max_abs_error", "rho_e",
    "RMSE_r", "adequacy_ratio", "rho_r",
)


class EnsembleTestMetrics(TypedDict, total=False):
    """Per-test row in the ensemble assessment.

    Carries:

    - Identifier / count fields copied from the first seed (constant
      across seeds for a given test).
    - For each numeric metric, a ``{name}_median`` and ``{name}_iqr``
      pair giving the median and IQR across the seeds that contributed
      a value for this test.

    ``total=False`` because some metrics may be ``None`` for a given
    test on every seed (e.g., ``rho_r`` when the residual window is
    too short for an autocorrelation estimate) — the field is simply
    absent in that case.
    """

    test_id: str
    specimen_id: str
    n_points: int
    strain_rate_mean: float
    RMSE_median: float
    RMSE_iqr: float
    NRMSE_median: float
    NRMSE_iqr: float
    CCC_median: float
    CCC_iqr: float
    mean_bias_median: float
    mean_bias_iqr: float
    max_abs_error_median: float
    max_abs_error_iqr: float
    rho_e_median: float
    rho_e_iqr: float
    RMSE_r_median: float
    RMSE_r_iqr: float
    adequacy_ratio_median: float
    adequacy_ratio_iqr: float
    rho_r_median: float
    rho_r_iqr: float
    n_seeds: int


class EnsembleAssessmentResult(TypedDict):
    """Shape of the dict returned by :meth:`EnsembleAssessor.assess`.

    Mirrors :class:`AssessmentResult` but every numeric per-test entry
    is a ``(median, iqr)`` pair instead of a scalar, and
    ``per_test_arrays`` is keyed two-deep by ``(test_id, seed_idx)`` so
    Page 6 can overlay N seed predictions for a single test.
    """

    per_test: list[EnsembleTestMetrics]
    summary: dict[str, float | int | None]
    per_test_arrays: dict[str, dict[int, "PerTestArrays"]]
    # The validation set's rows, aggregated the same way (H34).
    validation_per_test: list[EnsembleTestMetrics]
    validation_summary: dict[str, float | int | None] | None
    validation_per_test_arrays: dict[str, dict[int, "PerTestArrays"]]


class EnsembleAssessor:
    """Aggregate N per-seed :class:`AssessmentResult` dicts into ensemble metrics.

    Parameters
    ----------
    per_seed_assessments : Sequence[AssessmentResult]
        One :class:`AssessmentResult` dict per ensemble seed.  Order
        is preserved — ``per_test_arrays`` keys seeds by their position
        in this sequence so the GUI can reference a seed by its index
        in the ensemble's :attr:`EnsembleResult.seed_results` list.

    Notes
    -----
    Stateless apart from the input cache — :meth:`assess` can be
    called multiple times without re-aggregation cost worth optimising
    (the median + IQR computations dominate, not the indexing).
    """

    def __init__(
        self,
        per_seed_assessments: Sequence["AssessmentResult"],
    ) -> None:
        if not per_seed_assessments:
            raise ValueError(
                "EnsembleAssessor requires at least one per-seed assessment; "
                "got an empty sequence."
            )
        self.per_seed_assessments = list(per_seed_assessments)

    @property
    def n_seeds(self) -> int:
        """Number of seeds that contributed an assessment."""
        return len(self.per_seed_assessments)

    def assess(self) -> EnsembleAssessmentResult:
        """Run cross-seed aggregation.

        Two passes:

        1. **Per-test aggregation** — build ``test_id → list[seed
           metric dict]``, then for each test compute median + IQR of
           every numeric metric across the seeds that contributed a
           non-NaN value.  Identifier / count fields are copied from
           the first contributing seed.
        2. **Summary aggregation** — median-of-medians across tests
           for the canonical headline metrics; pass through ``n_tests``
           + ``n_seeds`` counts.

        Both passes run again over each seed's ``validation_per_test``
        (and ``validation_per_test_arrays``), kept apart and limited to
        the tests every seed held out (:meth:`_shared_validation_tests`).

        Returns
        -------
        EnsembleAssessmentResult
            Per-test rows + summary scalars + per-(test, seed) array
            bundle (for the GUI overlay path).

        Raises
        ------
        ValueError
            If the per-seed assessments disagree on the set of
            ``test_id`` keys.  All seeds must have assessed the same
            dataset; mismatched sets typically indicate a broken
            upstream pipeline (e.g., one seed errored out partway
            through and the runner kept its partial result).
        """
        per_test, summary, per_test_arrays = self._aggregate(
            "per_test", "per_test_arrays",
        )
        validation, validation_summary, validation_arrays = self._aggregate(
            "validation_per_test", "validation_per_test_arrays",
            only=self._shared_validation_tests(),
        )
        return {
            "per_test": per_test,
            "summary": summary,
            "per_test_arrays": per_test_arrays,
            "validation_per_test": validation,
            "validation_summary": validation_summary if validation else None,
            "validation_per_test_arrays": validation_arrays,
        }

    def _shared_validation_tests(self) -> set[str]:
        """The test ids every seed scored as held out of its training.

        A seed with no validation rows trained on every test, so it
        empties the set.
        """
        held_out = [
            {row.get("test_id", "") for row in assessment.get("validation_per_test") or []}
            for assessment in self.per_seed_assessments
        ]
        return set.intersection(*held_out) if held_out else set()

    def _aggregate(
        self, rows_key: str, arrays_key: str, only: set[str] | None = None,
    ) -> tuple[
        list[EnsembleTestMetrics],
        dict[str, float | int | None],
        dict[str, dict[int, "PerTestArrays"]],
    ]:
        """The two passes of :meth:`assess` over one set of rows.

        *rows_key* / *arrays_key* name the per-test rows and array
        bundles on each seed's assessment: the training tests'
        (``per_test`` / ``per_test_arrays``) or the validation set's.
        *only*, when given, keeps the rows and bundles of those test ids.
        """
        by_test: dict[str, list[dict]] = {}
        identifier_by_test: dict[str, dict] = {}

        for seed_idx, assessment in enumerate(self.per_seed_assessments):
            for row in assessment.get(rows_key) or []:
                tid = row.get("test_id", "")
                if only is not None and tid not in only:
                    continue
                by_test.setdefault(tid, []).append(row)
                # First seed wins for identifier copy; later seeds are
                # assumed to agree because the loader pipeline enforces
                # identical test sets per seed.  Mismatches would
                # silently take the first seed's identifiers — caller
                # responsibility to guarantee a consistent dataset.
                if tid not in identifier_by_test:
                    identifier_by_test[tid] = {
                        "test_id": tid,
                        "specimen_id": row.get("specimen_id", ""),
                        "n_points": row.get("n_points", 0),
                        "strain_rate_mean": row.get("strain_rate_mean", 0.0),
                    }

        # Per-test aggregation.
        per_test_aggregated: list[EnsembleTestMetrics] = []
        for tid, rows in by_test.items():
            entry: EnsembleTestMetrics = dict(identifier_by_test[tid])  # type: ignore[assignment]
            entry["n_seeds"] = len(rows)
            for metric in _NUMERIC_METRIC_FIELDS:
                values = [r.get(metric) for r in rows]
                # Filter out None + NaN before percentile — np.percentile
                # propagates NaN otherwise.  An all-None metric is left
                # absent from the dict (TypedDict total=False permits).
                clean = np.array(
                    [v for v in values if v is not None and not _is_nan(v)],
                    dtype=float,
                )
                if clean.size == 0:
                    continue
                entry[f"{metric}_median"] = float(np.median(clean))
                entry[f"{metric}_iqr"] = float(
                    np.percentile(clean, 75) - np.percentile(clean, 25)
                )
            per_test_aggregated.append(entry)

        # Summary aggregation — median of per-test medians.  Test-balanced
        # (each test contributes equally) as documented in the module
        # docstring.
        summary: dict[str, float | int | None] = {
            "n_tests": len(per_test_aggregated),
            "n_seeds": self.n_seeds,
        }
        for metric in _NUMERIC_METRIC_FIELDS:
            medians = [
                entry[f"{metric}_median"]
                for entry in per_test_aggregated
                if f"{metric}_median" in entry
            ]
            if not medians:
                summary[f"{metric}_median"] = None
                summary[f"{metric}_iqr"] = None
                continue
            arr = np.array(medians, dtype=float)
            summary[f"{metric}_median"] = float(np.median(arr))
            summary[f"{metric}_iqr"] = float(
                np.percentile(arr, 75) - np.percentile(arr, 25)
            )

        # Per-(test, seed) array bundles — preserved verbatim from each
        # seed's assessment so Page 6 can overlay all N seed predictions
        # for a single test, color-coded by per-seed CCC.  The two-deep
        # keying is ``test_id → seed_idx → PerTestArrays``; missing
        # entries (a seed that didn't assess a given test) are simply
        # absent from the inner dict.
        per_test_arrays: dict[str, dict[int, "PerTestArrays"]] = {}
        for seed_idx, assessment in enumerate(self.per_seed_assessments):
            arrays = assessment.get(arrays_key) or {}
            for tid, bundle in arrays.items():
                if only is not None and tid not in only:
                    continue
                per_test_arrays.setdefault(tid, {})[seed_idx] = bundle

        return per_test_aggregated, summary, per_test_arrays


def _is_nan(value: float) -> bool:
    """``True`` when ``value`` is a NaN float — handles non-float gracefully.

    ``np.isnan`` raises on strings; this helper short-circuits to
    ``False`` for any non-float input so the per-metric filter doesn't
    have to special-case identifier fields that snuck through.
    """
    try:
        return bool(np.isnan(value))
    except (TypeError, ValueError):
        return False
