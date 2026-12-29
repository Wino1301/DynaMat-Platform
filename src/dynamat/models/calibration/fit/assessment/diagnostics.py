"""Per-test and aggregate quality metrics for a simplified fit.

Role
----
Post-fit assessment.  Given a :class:`FitResult` from
:mod:`dynamat.models.calibration.fit.core.fit` and the
:class:`CalibrationDataset` it was fit on, computes:

- **Per-test fit quality**: RMSE / NRMSE / Lin's CCC / mean bias /
  max abs error / lag-1 residual autocorrelation (``ρ_e``) under the
  test's ``w_point > 0`` science window.
- **Aggregate**: median + IQR across tests for every numeric metric.
- **DQV metric list**: a small dict-of-dicts mapping each summary
  scalar to its ``dyn:Metric_*`` ontology URI, ready for the writer
  to emit as ``dqv:QualityMeasurement`` BNodes on the
  :class:`dyn:JCParameterCard`.

The metric primitives themselves live in
:mod:`dynamat.models.calibration.io._metrics` — shared with
the PINN's :class:`ModelAssessor` (Tier-C A of the doc pass) so both
methods compute fit quality identically.

Tier-C C of this pass split the orchestrator into **compute** vs
**IO**: :func:`assess_fit` runs metrics and returns a
:class:`DiagnosticsResult` with **no side effects**; callers that
want CSVs invoke :func:`write_assessment_csvs` afterwards.  Previously
the function took an ``output_dir`` kwarg that mixed return-value
semantics with file emission.

**Model-agnostic.**  Both entry points predict through
``model.stress_np`` with a ``theta`` keyed by ``model.param_names``,
resolving the model from ``dataset.model`` (Johnson-Cook when absent).
They previously hard-coded the JC five-vector ``[A, B, n, C, m]``,
which meant a Zerilli-Armstrong fit — already supported end-to-end by
:func:`~dynamat.models.calibration.fit.core.fit.fit_parameters` — died
with ``KeyError: 'A'`` in assessment *after* converging, taking the
run's export with it.

Ontology Terms
--------------
Emits no triples directly.  The DQV URIs returned in
``DiagnosticsResult.dqv_metrics`` are consumed by
:mod:`dynamat.models.calibration.fit.io.writer`:

- :class:`dyn:RMSEMetric`
- :class:`dyn:NRMSEMetric`
- :class:`dyn:CCCMetric`
- :class:`dyn:MeanBiasMetric`
- :class:`dyn:MaxAbsErrorMetric`
- :class:`dyn:ResidualAutocorrDataMetric`

CSV outputs land as :class:`dyn:AnalysisFile` references via
``dyn:hasFilePath`` triples on the calibration activity (the writer
assembles the references, not this module).

Related Modules
---------------
- :mod:`dynamat.models.calibration.io._metrics` — shared NumPy
  scalar metric primitives consumed inside :func:`assess_fit`.
- :mod:`dynamat.models.constitutive` — supplies the
  :class:`ConstitutiveModel` whose ``stress_np`` backend is
  re-evaluated at the fitted parameters to produce predicted curves,
  and :func:`context_from_dataset` for the scalar evaluation context.
- :mod:`dynamat.models.calibration.fit.core.fit` — sibling consumer of
  the same model + context pair; assessment must evaluate what the fit
  minimised.
- :mod:`dynamat.models.calibration.fit.io.writer` — consumes
  :class:`DiagnosticsResult.dqv_metrics` + ``summary``.

Public API
----------
- :class:`DiagnosticsResult`
- :func:`assess_fit`
- :func:`write_assessment_csvs`
"""

import csv
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from dynamat.models.constitutive import (
    JOHNSON_COOK,
    ConstitutiveModel,
    context_from_dataset,
)

from ...io.quality_metrics import quality_measurements
from ...io._metrics import fit_quality_row, fit_quality_summary

if TYPE_CHECKING:
    from dynamat.ontology.query.calibration_experiment_loader import (
        CalibrationDataset,
    )

logger = logging.getLogger(__name__)


def _resolve_model(
    dataset: "CalibrationDataset",
    model: ConstitutiveModel | None,
) -> ConstitutiveModel:
    """Pick the model to evaluate: explicit argument > dataset > JC.

    The dataset the fit ran on carries the resolved
    :class:`ConstitutiveModel` in ``.model``, so the common call
    ``assess_fit(fit_result.params, dataset)`` needs no third argument
    and still assesses the model that was actually fitted.  Hand-built
    doubles without a ``.model`` fall back to Johnson-Cook, which is
    what every pre-registry caller meant.
    """
    if model is not None:
        return model
    return getattr(dataset, "model", None) or JOHNSON_COOK


def _theta_for(
    params: dict[str, float],
    model: ConstitutiveModel,
) -> dict[str, float]:
    """Narrow a parameter dict to the model's canonical parameter set.

    Raises
    ------
    KeyError
        When ``params`` is missing a parameter the model requires — a
        mismatch between the fitted model and the one being assessed,
        which is worth failing loudly rather than evaluating a partial
        parameter set.
    """
    missing = [name for name in model.param_names if name not in params]
    if missing:
        raise KeyError(
            f"params is missing {missing} required by {model.key} "
            f"({', '.join(model.param_names)}); got {sorted(params)}. "
            "The params dict and the model must come from the same fit."
        )
    return {name: float(params[name]) for name in model.param_names}


@dataclass
class DiagnosticsResult:
    """Per-test and aggregate fit-quality assessment.

    Attributes
    ----------
    per_test : list[dict[str, str | int | float]]
        One row per test with ``test_id`` / ``specimen_id`` /
        ``n_points`` / ``strain_rate_mean`` plus the six fit-quality
        metrics (``RMSE`` / ``NRMSE`` / ``CCC`` / ``mean_bias`` /
        ``max_abs_error`` / ``rho_e``).  Field order matches the CSV
        header so :func:`write_assessment_csvs` can stream it
        directly through ``csv.DictWriter``.
    summary : dict[str, float | int | None]
        Aggregate across tests — for each numeric metric the dict
        carries a ``<metric>_median`` and ``<metric>_iqr`` entry
        plus ``n_tests``.  Values are ``None`` when no test
        contributes (e.g. empty dataset).
    dqv_metrics : list[dict[str, str | float]]
        Subset of ``summary`` re-shaped for the writer:
        ``[{"metric_uri": "dyn:RMSEMetric", "value": ...}, ...]``.  The
        fit metrics only: the validation scores need the run's
        validation-set URI, which the card writer adds.
    validation_per_test : list[dict]
        The dataset's validation tests (held out of training), scored
        like ``per_test``; empty when none is held out.
    validation_summary : dict or None
        Their aggregate, as ``summary``; ``None`` when none is held out.
    """

    per_test: list[dict]
    summary: dict
    dqv_metrics: list[dict]
    validation_per_test: list[dict] = field(default_factory=list)
    validation_summary: dict | None = None


def assess_fit(
    params: dict[str, float],
    dataset: "CalibrationDataset",
    model: ConstitutiveModel | None = None,
) -> DiagnosticsResult:
    """Compute per-test and aggregate quality metrics for a fit.

    Pure compute — returns a :class:`DiagnosticsResult` with no file
    emission.  Callers that want CSV artefacts invoke
    :func:`write_assessment_csvs` afterwards with the same
    ``params`` + ``dataset`` + the returned result.

    Model-agnostic: the predicted stress comes from
    ``model.stress_np`` over a ``theta`` keyed by ``model.param_names``,
    so Johnson-Cook (5 params) and Zerilli-Armstrong FCC/BCC (6/7)
    assess through the same path as they fit through
    :func:`~dynamat.models.calibration.fit.core.fit.fit_parameters`.

    Parameters
    ----------
    params : dict[str, float]
        Fitted parameter values keyed by name — normally
        ``FitResult.params``.  Must cover every ``model.param_names``
        entry.
    dataset : CalibrationDataset
        Output of :class:`CalibrationExperimentLoader`; supplies the
        ``.tests`` to assess, the resolved ``.model``, and the scalar
        context (``.edot_ref``, plus ``.T_room`` / ``.melting_point``
        for the Zerilli-Armstrong absolute-temperature reconstruction).
    model : ConstitutiveModel, optional
        The model the parameters belong to.  ``None`` (default) reads
        ``dataset.model``, falling back to :data:`JOHNSON_COOK` for a
        dataset that predates the registry.

    Returns
    -------
    DiagnosticsResult
        Per-test rows, aggregate summary, and the DQV metric list
        ready for the writer.

    Raises
    ------
    KeyError
        When ``params`` does not cover the model's parameter set.
    """
    model = _resolve_model(dataset, model)
    theta = _theta_for(params, model)
    ctx = context_from_dataset(dataset)

    per_test = [_score_test(test, model, theta, ctx) for test in dataset.tests]
    # The held-out tests, scored the same way and kept apart (H34).
    validation_per_test = [
        _score_test(test, model, theta, ctx)
        for test in getattr(dataset, "validation_tests", None) or ()
    ]
    summary = fit_quality_summary(per_test)
    dqv = quality_measurements(summary)
    return DiagnosticsResult(
        per_test=per_test, summary=summary, dqv_metrics=dqv,
        validation_per_test=validation_per_test,
        validation_summary=(
            fit_quality_summary(validation_per_test) if validation_per_test else None
        ),
    )


def _score_test(test, model: ConstitutiveModel, theta, ctx) -> dict:
    """One test's row: its identifiers and the six fit-quality metrics.

    The same for a training test and a held-out one, so the fit and the
    validation metrics compare like for like.  Reduced over the test's
    assessment window (see :func:`~...io._metrics.fit_quality_row`), the
    one ModelAssessor uses for PINN runs.  Before 2026-08 this applied
    ``w_point > 0``, the *fitting* window, ~25% wider, and the two
    methods' RMSE / CCC / bias did not compare.
    """
    return fit_quality_row(
        test, model.stress_np(theta, test.strain, test.strain_rate, test.T_star, ctx),
    )


def write_assessment_csvs(
    result: DiagnosticsResult,
    params: dict[str, float],
    dataset: "CalibrationDataset",
    output_dir: Path | str,
    model: ConstitutiveModel | None = None,
) -> None:
    """Emit ``assessment/per_test_metrics.csv``, ``material_summary.csv``,
    and per-test residual CSVs.

    Separate from :func:`assess_fit` so the metric compute is a
    pure function — Tier-C C of the doc pass.  Callers that just
    want the numbers (e.g. notebook plotting) skip this; the writer
    pipeline invokes it explicitly when it wants CSV artefacts to
    reference as :class:`dyn:AnalysisFile`.

    Parameters
    ----------
    result : DiagnosticsResult
        Output of :func:`assess_fit` for the same ``params`` +
        ``dataset``.
    params : dict[str, float]
        Same params used in :func:`assess_fit`.  Required to
        re-evaluate the model for the per-test residual CSVs (every
        time sample, not just the windowed subset).
    dataset : CalibrationDataset
        Same dataset used in :func:`assess_fit`.
    output_dir : pathlib.Path or str
        Root for the CSVs; the function creates
        ``<output_dir>/assessment/`` and
        ``<output_dir>/assessment/residuals/`` as needed.
    model : ConstitutiveModel, optional
        Same resolution rule as :func:`assess_fit` — pass the same
        value (or nothing) so ``sigma_model`` in the residual CSVs
        matches the metrics in ``result``.
    """
    output_dir = Path(output_dir)
    assessment_dir = output_dir / "assessment"
    residuals_dir = assessment_dir / "residuals"
    residuals_dir.mkdir(parents=True, exist_ok=True)

    # Per-test summary CSV
    if result.per_test:
        path = assessment_dir / "per_test_metrics.csv"
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=result.per_test[0].keys())
            writer.writeheader()
            writer.writerows(result.per_test)

    # Material summary CSV
    path = assessment_dir / "material_summary.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=result.summary.keys())
        writer.writeheader()
        writer.writerow(result.summary)

    # The validation set's pair, named as the PINN assessor names it
    if result.validation_summary is not None:
        with open(assessment_dir / "validation_per_test_metrics.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=result.validation_per_test[0].keys())
            writer.writeheader()
            writer.writerows(result.validation_per_test)
        with open(assessment_dir / "validation_summary.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=result.validation_summary.keys())
            writer.writeheader()
            writer.writerow(result.validation_summary)

    # Per-test residual CSVs, the validation tests' too (as ModelAssessor)
    model = _resolve_model(dataset, model)
    theta = _theta_for(params, model)
    ctx = context_from_dataset(dataset)
    tests = [*dataset.tests, *(getattr(dataset, "validation_tests", None) or ())]
    for test in tests:
        sigma_model = model.stress_np(
            theta, test.strain, test.strain_rate, test.T_star, ctx
        )
        mask = test.w_point > 0
        if not np.any(mask):
            mask = np.ones(len(test.stress), dtype=bool)

        test_label = test.test_id.replace("-", "_").replace(" ", "_")
        path = residuals_dir / f"{test_label}_residual.csv"
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "time", "strain", "strain_rate", "T_star",
                "sigma_obs", "sigma_model", "residual", "in_window",
            ])
            for i in range(len(test.stress)):
                w.writerow([
                    test.time[i], test.strain[i], test.strain_rate[i],
                    test.T_star[i], test.stress[i], sigma_model[i],
                    sigma_model[i] - test.stress[i], int(mask[i]),
                ])

    logger.info(
        "Wrote assessment CSVs to %s (per-test: %d rows, residual CSVs: %d)",
        assessment_dir, len(result.per_test), len(tests),
    )
