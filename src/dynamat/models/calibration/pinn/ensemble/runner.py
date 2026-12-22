"""Ensemble analysis: N-seed orchestration + aggregation for the PINN.

Role
----
Orchestrates N-seed PINN training and aggregates the per-seed
results into ensemble-level consensus parameters with quality
metrics.  Supports two modes:

- **Ensemble** (default) — same :class:`TrainingConfig` per seed,
  varying the random seed only.  Quantifies optimizer / init
  epistemic uncertainty.  Produces median ± IQR per JC parameter
  and three DQV metrics (param spread, surface uncertainty,
  adequacy concordance).
- **Sweep** — vary :class:`TrainingConfig` per run via
  ``config_overrides`` (a list of dicts applied via
  :func:`dataclasses.replace`).  Useful for hyperparameter
  comparison; ``EnsembleRunner.print_comparison`` formats the
  results.

Per-seed pipeline (inside :meth:`_run_single_seed`):

1. Train via :class:`PINNTrainer`.
2. Re-derive every artefact from the ensemble's *snapshot stage*
   (:attr:`EnsembleConfig.snapshot_stage`, default ``best_clean``)
   via :func:`..ensemble.snapshot.rederive_seed_snapshot` — this
   runs :class:`ModelAssessor`, :class:`HessianUncertainty` and
   :class:`SurfaceGenerator` against that stage's checkpoint and
   writes the ``assessment/`` + ``surfaces/`` CSVs.  A seed whose
   requested stage never latched falls back to ``final`` on its own.
3. Patch the :class:`TrainingResult` with the snapshot's network,
   head and sigmoid values so every downstream consumer (consensus
   aggregation, per-seed cards, the CSV writers) describes one
   network.
4. Write per-seed activity TTL + parameter card TTL +
   training_card.json.

Why not the final epoch: the SS316 campaign found the final-epoch
head drifts off the starved-delta / NLLS consensus while the
phase-3 ``best_clean`` latch stays on it, so a median over
``best_clean`` heads is the more consistent aggregate.  The stage
is recorded as ``dyn:hasExportSnapshot`` on both the per-seed and
the ensemble calibration activity.

Ensemble-level outputs after all seeds complete:

- ``ensemble_summary/param_spread.csv``
- ``ensemble_summary/surface_uncertainty.csv``
- ``ensemble_summary/adequacy_concordance.csv``
- ``ensemble_summary/consensus_assessment.csv`` (per-test fit of the
  exact consensus vector — constitutive model vs data, no NN)
- ``calibration_activity.ttl`` (ensemble activity, root)
- ``parameter_card.ttl`` (ensemble parameter card, root — symmetric
  with the single-seed layout so the same loader path
  ``<dir>/parameter_card.ttl`` works for both flavours)
- ``training_card.json`` (ensemble JSON summary)

Consensus policy (2026-08-05): every consensus statistic is computed
over the **stage-matched seed subset** — a seed whose requested
snapshot never latched (fell back to ``final``) is excluded from the
median/IQR/spread/concordance/surface grid, because its final-epoch
head is documented to drift off the starved-delta consensus (it stays
fully represented in its per-seed artefacts and the ``s1..sN`` CSV
columns).  The ensemble card's ``qudt:standardUncertainty`` carries
the across-seed IQR, not the median seed's Hessian SE (the SS316
campaign measured the SE understating the seed-to-seed spread by
50-100×); identifiability flags are the majority vote across
aggregated seeds; and the card's fit-quality DQV metrics describe the
consensus vector itself via
:func:`._aggregation.assess_consensus` — the component-wise median is
not a jointly-fitted point, so its fit is measured, not assumed.

Cancellation / progress: :class:`EnsembleRunner` accepts a
``stop_event: threading.Event`` and an
``on_seed_start: Callable[[int, int, Path], None]`` callback for
GUI integration.  The ``stop_event`` is checked before each seed
*and* propagated into each per-seed :class:`PINNTrainer` for
between-epoch cancellation; the callback receives the 1-based
seed index, total seed count, and the live ``epoch_metrics.csv``
path so the GUI can poll training progress.

Ontology Terms
--------------
Outputs flow through :mod:`dynamat.models.calibration.io.ttl_writer`
and :mod:`dynamat.models.calibration.io.ensemble_writer`; see those
modules' docstrings for the URI inventory (``dyn:JCCalibrationActivity``,
``dyn:EnsembleCalibrationActivity``, ``dyn:JCParameterCard``,
``dyn:EnsembleParameterCard``, ``dyn:ParamSpreadMetric``,
``dyn:SurfaceUncertaintyMetric``, ``dyn:AdequacyConcordanceMetric``,
+ the QV BNodes for each JC parameter).

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn.core.training` — :class:`PINNTrainer`.
- :mod:`dynamat.models.calibration.pinn.assessment.model_assessor`
- :mod:`dynamat.models.calibration.pinn.assessment.uncertainty`
- :mod:`dynamat.models.calibration.pinn.assessment.surfaces`
- :mod:`dynamat.models.calibration.io.ttl_writer` /
  :mod:`dynamat.models.calibration.io.ensemble_writer` /
  :mod:`dynamat.models.calibration.io.json_writer`
- :mod:`dynamat.models.calibration.pinn.ensemble._aggregation` —
  :func:`aggregate_params` / :func:`param_spread` /
  :func:`adequacy_concordance` / :func:`surface_uncertainty_grid`,
  the four consensus primitives shared with the snapshot rebuild.
- :mod:`dynamat.models.calibration.pinn.ensemble.snapshot` —
  :func:`rederive_seed_snapshot` (per-seed stage derivation, used
  here) and :func:`rederive_ensemble_snapshot` (the Export page's
  retrofit fan-out over an already-exported ensemble).
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration.workers.training_worker`
  — GUI worker that drives the runner in a background thread.

Public API
----------
- :class:`EnsembleConfig`
- :class:`EnsembleRunner`
- :class:`EnsembleResult`
- :class:`SeedResult`
"""

import csv
import logging
import secrets
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from dynamat.ontology.core.namespace_manager import NamespaceManager

from ..core.config import TrainingConfig
from ._aggregation import (
    ADEQUACY_RATIO_THRESHOLD,
    ADEQUACY_RHO_R_THRESHOLD,  # noqa: F401  (re-exported for back-compat)
    aggregate_ensemble,
    seed_adequacy_ratio_median,
    seed_rho_r_median,
)
from .snapshot import DEFAULT_ENSEMBLE_STAGE, rederive_seed_snapshot

if TYPE_CHECKING:
    from dynamat.models.calibration.pinn.assessment import (
        AssessmentResult, UncertaintyResult,
    )
    from dynamat.models.calibration.pinn.core.training import TrainingResult
    from dynamat.ontology import OntologyManager
    from dynamat.ontology.query.calibration_experiment_loader import (
        CalibrationDataset,
    )

logger = logging.getLogger(__name__)

# Upper bound for random seed generation.  2**31 - 1 keeps seeds
# within signed 32-bit int range, which both PyTorch and NumPy
# RNG seeders accept without warning across platforms.
_SEED_MAX: int = 2**31 - 1


def _generate_random_seeds(n: int) -> list[int]:
    """Return ``n`` cryptographically-random seeds in ``[0, 2**31)``.

    .. deprecated:: 2026-08-06
       Superseded by :func:`..core.config.spawn_seeds`, which derives the
       members from :attr:`TrainingConfig.root_seed` so one integer
       reproduces the whole ensemble.  :mod:`secrets` is deliberately
       unreproducible from any input, so a published ensemble could be
       *recorded* but never regenerated.  Retained only for a caller that
       constructs :class:`EnsembleConfig` with no ``training_config`` at
       all; every GUI and notebook path now goes through the root seed.
    """
    return [secrets.randbelow(_SEED_MAX) for _ in range(n)]

# Concordance threshold for "adequate" rho_r.  Canonical definition
# now lives in ``._aggregation`` (shared with the snapshot rebuild);
# re-exported here because the loader, the GUI pages and the tests
# all import it from this module (the import above is the re-export).

# Full URI of the predicate recording which training snapshot the
# run's derived artefacts describe.  Injected into the calibration-
# config form dict so ``CalibrationTTLWriter._write_calibration_config``
# emits it on both the per-seed and the ensemble activity — an
# ensemble that aggregates ``best_clean`` heads must say so.
_EXPORT_SNAPSHOT_URI = "https://dynamat.utep.edu/ontology#hasExportSnapshot"

# Full URI of the constant T* the regenerated surface CSVs are sliced
# at.  Peer of ``_EXPORT_SNAPSHOT_URI``; the single-seed Export page
# pins the same predicate from its OOD control.
_SURFACE_TSTAR_REF_URI = "https://dynamat.utep.edu/ontology#hasSurfaceTstarRef"

# Per-seed DQV metric mapping — mirrors
# `_derive_dqv_metrics` in the wizard's `calibration_writer.py` and
# `calibration.fit.assessment.diagnostics._DQV_METRIC_MAP`.  Inlined (rather
# than imported from the GUI layer) to keep the ensemble runner
# free of GUI dependencies.  Keys reference the assessment summary
# field; values are the DQV metric URI emitted on the per-seed
# JCParameterCard so each card satisfies the
# JCParameterCardShape minCount-1 constraint on
# `dqv:hasQualityMeasurement`.
_PER_SEED_DQV_METRIC_MAP: tuple[tuple[str, str], ...] = (
    ("RMSE_median",          "dyn:RMSEMetric"),
    ("NRMSE_median",         "dyn:NRMSEMetric"),
    ("CCC_median",           "dyn:CCCMetric"),
    ("mean_bias_median",     "dyn:MeanBiasMetric"),
    ("max_abs_error_median", "dyn:MaxAbsErrorMetric"),
    ("rho_e_median",         "dyn:ResidualAutocorrDataMetric"),
    # Surface Physicality gate (assessment.surface_gate, folded into
    # the summary by ModelAssessor.assess).  Absent on runs whose gate
    # could not evaluate — skipped like any None.
    ("surface_rate_inversions",         "dyn:SurfaceRateInversionMetric"),
    ("surface_max_inversion_depth_mpa", "dyn:SurfaceInversionDepthMetric"),
    ("surface_rate_spread_frac",        "dyn:SurfaceRateSpreadMetric"),
    ("surface_f_eps_monotone",          "dyn:SurfaceFEpsMonotoneMetric"),
    ("surface_f_rate_fall",             "dyn:SurfaceFRateMonotoneMetric"),
    ("surface_f_temp_ratio",            "dyn:SurfaceFTempDirectionMetric"),
    ("surface_f_temp_rebound",          "dyn:SurfaceFTempReboundMetric"),
    ("surface_delta_swing_mpa",         "dyn:SurfaceDeltaSwingMetric"),
    ("surface_delta_dominance",         "dyn:SurfaceDeltaDominanceMetric"),
    ("surface_delta_nonlinearity",      "dyn:SurfaceDeltaNonlinearityMetric"),
    ("surface_delta_rate_order",        "dyn:SurfaceDeltaRateOrderMetric"),
    ("surface_delta_strain_reversal",   "dyn:SurfaceDeltaStrainReversalMetric"),
    ("surface_delta_band_crossings",    "dyn:SurfaceDeltaBandCrossingMetric"),
    ("surface_delta_knee_share",        "dyn:SurfaceDeltaKneeShareMetric"),
    ("surface_backbone_rate_share",     "dyn:SurfaceBackboneRateShareMetric"),
    ("surface_backbone_strain_share",   "dyn:SurfaceBackboneStrainShareMetric"),
    ("surface_forward_bias_share",      "dyn:SurfaceForwardBiasShareMetric"),
    ("surface_forward_bias_mpa",        "dyn:SurfaceForwardBiasMetric"),
    ("surface_gate_passed",             "dyn:SurfaceGateMetric"),
)


def _seed_dqv_metrics(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Reshape a seed's assessment summary into a DQV metric list.

    See :data:`_PER_SEED_DQV_METRIC_MAP` for the field → URI mapping.
    Skips keys whose summary value is ``None`` so a partial summary
    doesn't crash TTL emission.
    """
    out: list[dict[str, Any]] = []
    for key, uri in _PER_SEED_DQV_METRIC_MAP:
        val = summary.get(key)
        if val is not None:
            out.append({"metric_uri": uri, "value": val})
    return out


# Ensemble-level DQV metric URIs — the three dqv:Metric individuals
# declared in `jc_calibration_individuals.ttl` and emitted on the
# EnsembleParameterCard by `_write_ensemble_ttl`.  Keys are the
# corresponding :class:`EnsembleResult` field names.  Run-folder
# reloading (`gui...state._run_folder_loader`) looks up these URIs'
# local names in the reloaded card, so writer and loader share this
# single source of truth and cannot drift apart.
ENSEMBLE_DQV_METRIC_URIS: dict[str, str] = {
    "param_spread": "dyn:ParamSpreadMetric",
    "surface_uncertainty": "dyn:SurfaceUncertaintyMetric",
    "adequacy_concordance": "dyn:AdequacyConcordanceMetric",
}


def _seed_analysis_files(
    activity_id: str, seed_dir: Path,
) -> list[dict[str, str]]:
    """Per-seed activity AnalysisFile entries — one per concrete file.

    Mirrors the per-file enumeration shape in
    :func:`dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_writer._build_analysis_files`
    so per-seed TTL files match the single-seed layout after the
    finalize-time copy into ``single_seed/<run_name>/``.  Lists
    every concrete file (no folder pointers, no self-reference back
    to the seed's own activity TTL) so the writer's
    ``_DEFAULT_VIS_BY_EXT`` table can pick the most precise
    ``gui:VisualizationType`` per file.

    Categories:

    1. Top-level deliverables: parameter card TTL, training card
       JSON, any ``*.pt`` checkpoint at the seed-dir root.  The
       seed's own activity TTL is intentionally **not** listed
       (self-reference dropped).
    2. Sub-folder contents: every file inside ``logs/``,
       ``assessment/``, ``surfaces/`` (one level deep).

    Paths are bare (no run-name prefix) — the finalize step
    renames top-level files to ``<seed_run_name>_<...>`` once the
    slot is allocated.

    ``mat224/`` is intentionally omitted from per-seed entries —
    MAT_224 export is an aggregate output that lands under the
    ensemble folder, not each seed.
    """
    files: list[dict[str, str]] = [
        {
            "uri":   f"{activity_id}_ParameterCard",
            "label": "Parameter card (TTL)",
            "path":  "parameter_card.ttl",
        },
        {
            "uri":   f"{activity_id}_TrainingCard",
            "label": "Training card (JSON)",
            "path":  "training_card.json",
        },
    ]
    # Top-level checkpoints (scan; trainer's snapshot set varies).
    if seed_dir.exists():
        for ckpt in sorted(seed_dir.glob("*.pt")):
            files.append({
                "uri":   f"{activity_id}_{NamespaceManager.uri_slug(ckpt.stem)}",
                "label": f"Checkpoint: {ckpt.stem}",
                "path":  ckpt.name,
            })

    # Sub-folder contents — one entry per concrete file.
    sub_folder_specs = (
        ("logs",       "Log"),
        ("assessment", "Assess"),
        ("surfaces",   "Surface"),
    )
    if seed_dir.exists():
        for folder_name, uri_kind in sub_folder_specs:
            folder = seed_dir / folder_name
            if not folder.exists():
                continue
            for entry in sorted(folder.iterdir()):
                if not entry.is_file():
                    continue
                files.append({
                    "uri":   f"{activity_id}_{uri_kind}_{NamespaceManager.uri_slug(entry.stem)}",
                    "label": f"{folder_name}/{entry.name}",
                    "path":  f"{folder_name}/{entry.name}",
                })
    return files


# ------------------------------------------------------------------
# Dataclasses
# ------------------------------------------------------------------

@dataclass
class EnsembleConfig:
    """Configuration for ensemble analysis or hyperparameter comparison.

    Two operating modes selected by which optional fields are set:

    - **Ensemble** (default) — same ``training_config`` per run,
      varying the random seed only.  Set ``n_seeds`` and ``seeds``.
    - **Sweep** — vary ``training_config`` per run via
      ``config_overrides`` (each dict applied on top of
      ``training_config`` via :func:`dataclasses.replace`).
      ``n_seeds`` is inferred from ``len(config_overrides)``.

    Attributes
    ----------
    n_seeds : int, default 5
        Number of seeds / runs.  In sweep mode this is overwritten
        by ``__post_init__`` to ``len(config_overrides)``.
    seeds : list[int] or None, default None
        Per-run reproducibility seeds.  When ``None``,
        :func:`_generate_random_seeds` fills in ``n_seeds`` fresh
        :mod:`secrets`-sourced integers in ``[0, 2**31)``.  Each
        seed lands on the corresponding per-seed parameter card
        (``dyn:hasSeed``) and in the JSON training card, so a
        completed run can still be reproduced bit-for-bit; the
        intent of the default is to keep two consecutive ensemble
        runs from collapsing onto the same JC parameter vector.
    training_config : TrainingConfig or None, default None
        Base :class:`TrainingConfig`.  When ``None``,
        ``__post_init__`` instantiates ``TrainingConfig()`` with
        default values.  In sweep mode this is the base each
        override is layered onto.
    config_overrides : list[dict[str, Any]] or None, default None
        Sweep-mode per-run overrides.  Each dict is applied via
        :func:`dataclasses.replace(training_config, **override)`.
        When ``None``, ensemble mode is used.
    labels : list[str] or None, default None
        Human-readable run labels (used for per-seed output
        directory names and the comparison table).  When ``None``,
        ``__post_init__`` generates ``"seed_NN"`` in ensemble mode
        or ``"run_NN"`` in sweep mode.
    snapshot_stage : str, default ``"best_clean"``
        Training checkpoint every seed's derived artefacts describe —
        head, standard errors, assessment CSVs, surface CSVs, and
        therefore the consensus median.  See
        :data:`.snapshot.DEFAULT_ENSEMBLE_STAGE` for why the phase-3
        clean latch beats the final epoch here.  A seed that never
        latched the requested stage falls back to ``"final"`` on its
        own (:func:`.snapshot.resolve_seed_stage`) and the fallback is
        recorded per seed on :attr:`SeedResult.snapshot_stage`.
        Validated against
        :data:`..assessment.snapshot.SNAPSHOT_STAGES` at construction.
    surface_tstar_ref : float or None, default None
        Constant homologous temperature the four OOD surface CSVs are
        sliced at.  ``None`` resolves it through
        :func:`~dynamat.ontology.query.resolve_surface_tstar_ref` (run
        pin, bounds card, dataset mid-envelope), the rule the wizard's
        pages apply.
    """

    n_seeds: int = 5
    seeds: list[int] | None = None
    training_config: TrainingConfig | None = None
    config_overrides: list[dict[str, Any]] | None = None
    labels: list[str] | None = None
    snapshot_stage: str = DEFAULT_ENSEMBLE_STAGE
    surface_tstar_ref: float | None = None

    def __post_init__(self) -> None:
        from ..assessment.snapshot import SNAPSHOT_STAGES

        if self.snapshot_stage not in SNAPSHOT_STAGES:
            raise ValueError(
                f"EnsembleConfig.snapshot_stage={self.snapshot_stage!r} is "
                f"not a known checkpoint stage; expected one of "
                f"{SNAPSHOT_STAGES}."
            )
        if self.config_overrides:
            self.n_seeds = len(self.config_overrides)
        if self.training_config is None:
            self.training_config = TrainingConfig()
        if self.seeds is None:
            # Derive the members from the run's root seed so one integer
            # reproduces the whole ensemble.  The pre-2026-08-06 secrets
            # draw survives only as the no-config fallback above, which
            # cannot happen now that training_config is always filled in
            # first — kept so a hand-built config with a None training
            # config still behaves.
            from ..core.config import spawn_seeds
            self.seeds = spawn_seeds(
                self.training_config.root_seed, self.n_seeds,
            )
        elif len(self.seeds) != self.n_seeds:
            # Silent until 2026-08-06: ``labels`` is generated from
            # ``n_seeds`` while the run loop walks ``seeds``, so a
            # mismatch either truncated the slate or left labels
            # unpaired, and the member count on disk stopped matching the
            # one recorded on the activity.
            raise ValueError(
                f"EnsembleConfig got {len(self.seeds)} explicit seeds but "
                f"n_seeds={self.n_seeds}; an explicit seed list defines the "
                "member count, so pass n_seeds=len(seeds) or leave it at "
                "its default"
            )
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError(
                f"EnsembleConfig.seeds has repeats ({self.seeds}); identical "
                "seeds train identical runs and would pull the across-seed "
                "median and IQR toward that value while looking like "
                "independent evidence"
            )
        if self.labels is None:
            if self.config_overrides:
                self.labels = [f"run_{i + 1:02d}" for i in range(self.n_seeds)]
            else:
                self.labels = [f"seed_{i + 1:02d}" for i in range(self.n_seeds)]


@dataclass
class SeedResult:
    """Result from a single seed run.

    Attributes
    ----------
    seed : int
        Per-seed reproducibility seed (also passed to
        ``PINNTrainer``).
    seed_index : int
        1-based index of this seed within the ensemble.
    label : str
        Human-readable run label (``"seed_01"`` style or per
        ``EnsembleConfig.labels``).
    training_result : TrainingResult
        Output of :meth:`PINNTrainer.train` — trained network +
        JC layer + convergence metadata.
    assessment : AssessmentResult
        Output of :meth:`ModelAssessor.assess` — per-test fit-quality
        + JC adequacy + aggregate summary.
    uncertainty : UncertaintyResult
        Output of :meth:`HessianUncertainty.compute` — SE +
        covariance/correlation matrices + identifiability flag.
    output_dir : Path
        Per-seed output directory; contains ``logs/``,
        ``assessment/``, ``surfaces/`` plus the seed's TTL + JSON.
    activity_id : str
        Per-seed calibration-activity URI fragment
        (``"CALIB_{material}_s{index}"``).
    card_id : str
        Per-seed parameter-card URI fragment
        (``"PARAM_{material}_s{index}"``).
    elapsed_seconds : float, default 0.0
        Wall-clock seconds for this seed's full pipeline (train +
        assess + uncertainty + surfaces + TTL/JSON).
    snapshot_stage : str, default ``"final"``
        Checkpoint stage this seed's artefacts were actually derived
        from.  Equals :attr:`EnsembleConfig.snapshot_stage` unless the
        latch never fired for this seed, in which case it reads
        ``"final"`` — the honest per-seed record behind
        :meth:`EnsembleResult.snapshot_stages`.  Runs reconstructed by
        the wizard's run-folder loader keep the default until the
        loader learns to read ``dyn:hasExportSnapshot`` per seed.
    snapshot_epoch : int, default 0
        Training epoch stored in that stage's checkpoint payload.
    """

    seed: int
    seed_index: int                          # 1-based
    label: str                               # human-readable run label
    training_result: "TrainingResult"
    assessment: "AssessmentResult"
    uncertainty: "UncertaintyResult"
    output_dir: Path
    activity_id: str                         # "CALIB_{material}_s{index}"
    card_id: str                             # "PARAM_{material}_s{index}"
    elapsed_seconds: float = 0.0
    snapshot_stage: str = "final"
    snapshot_epoch: int = 0


@dataclass
class EnsembleResult:
    """Aggregated result from all seed runs.

    Attributes
    ----------
    seed_results : list[SeedResult]
        Per-seed result dataclasses for every seed that completed
        successfully (failed seeds don't appear here — they're
        logged via the ``failed_seeds`` channel inside
        :meth:`EnsembleRunner._run_sequential`).
    consensus_params : dict[str, float]
        Per-parameter median across the **aggregated** seeds (see
        ``aggregated_seed_indices``), keyed by the model's parameter
        names.  Produced by :func:`_aggregation.aggregate_ensemble`.
    consensus_se : dict[str, float]
        Hessian SE for each parameter from the **median seed only**.
        Retained for the JSON payload / notebook back-compat; the
        ensemble *card* reports the across-seed IQR as its
        ``qudt:standardUncertainty`` instead, because the seed-local
        SE understates the seed-to-seed spread by orders of
        magnitude (SS316 campaign: 50-100×).
    param_iqr : dict[str, float]
        Per-parameter inter-quartile range across aggregated seeds.
        The ensemble card's ``qudt:standardUncertainty`` AND its
        ``dyn:hasEnsembleIQR``.
    param_spread : float
        Maximum coefficient of variation across the model's
        parameters (``dyn:ParamSpreadMetric``), aggregated seeds.
    surface_uncertainty : float
        Median IQR of ``σ̂`` across aggregated seeds over a 50×20
        ``(ε, ε̇)`` grid at ``T*=0``, in MPa
        (``dyn:SurfaceUncertaintyMetric``).
    adequacy_concordance : float
        Fraction of aggregated seeds whose median per-test
        ``adequacy_ratio`` falls below
        :data:`_aggregation.ADEQUACY_RATIO_THRESHOLD`
        (``dyn:AdequacyConcordanceMetric``).
    median_seed_index : int
        0-based index into ``seed_results`` (the FULL list, not the
        aggregated subset) of the seed whose parameter vector has the
        smallest IQR-weighted L1 distance from the per-param median.
        Source of ``consensus_se`` and the GUI's single-network
        fallback.
    output_dir : Path
        Root output directory for the ensemble run.
    activity_id : str
        Ensemble activity URI fragment
        (``"ENSEMBLE_{material}"``).
    card_id : str
        Ensemble parameter-card URI fragment
        (``"EPARAMS_{material}"``).
    snapshot_stage : str, default ``"final"``
        Stage the ensemble *asked* every seed for
        (:attr:`EnsembleConfig.snapshot_stage`).  Recorded as
        ``dyn:hasExportSnapshot`` on the ensemble activity.
    aggregated_seed_indices : list[int]
        Indices into ``seed_results`` of the seeds the consensus
        statistics were computed over — the stage-matched subset, or
        every seed when fewer than 3 latched (see
        :func:`_aggregation.select_aggregation_indices`).
    excluded_seed_indices : list[int]
        Indices of never-latched fallback seeds excluded from the
        consensus statistics.  Their per-seed artefacts are intact.
    consensus_assessment : dict
        :func:`_aggregation.assess_consensus` output for
        ``consensus_params`` — fit metrics of the exact vector the
        card reports, evaluated through the constitutive model
        against the experimental data (no NN).  Empty dict when the
        assessment could not run.
    consensus_flags : dict[str, str]
        Per-parameter majority identifiability flag over the
        aggregated seeds (``_aggregation.majority_flags``).
    consensus_flag_m : str
        Majority ``identifiability_flag_m`` over aggregated seeds.
    """

    seed_results: list[SeedResult]
    consensus_params: dict[str, float]     # per-param median (aggregated subset)
    consensus_se: dict[str, float]         # Hessian SE from median seed
    param_iqr: dict[str, float]            # IQR per param
    param_spread: float                     # max CV (ParamSpreadMetric)
    surface_uncertainty: float              # median IQR of sigma_hat (MPa)
    adequacy_concordance: float             # fraction agreeing
    median_seed_index: int                  # 0-based
    output_dir: Path
    activity_id: str
    card_id: str
    snapshot_stage: str = "final"
    aggregated_seed_indices: list[int] = field(default_factory=list)
    excluded_seed_indices: list[int] = field(default_factory=list)
    consensus_assessment: dict[str, Any] = field(default_factory=dict)
    consensus_flags: dict[str, str] = field(default_factory=dict)
    consensus_flag_m: str = "unknown"

    def snapshot_stages(self) -> list[str]:
        """Stage each seed actually used, positionally.

        Differs from :attr:`snapshot_stage` when a seed's latch never
        fired and it fell back to ``final``.
        """
        return [sr.snapshot_stage for sr in self.seed_results]

    def is_mixed_snapshot(self) -> bool:
        """``True`` when the seeds do not all describe the same stage."""
        return len(set(self.snapshot_stages())) > 1

    def effective_snapshot_stage(self) -> str:
        """Stage the ensemble card may honestly claim.

        When every seed served the same stage, that stage — even if
        it is not the one that was requested.  A short run where the
        ``best_clean`` latch never fired in *any* seed is uniformly
        ``final``, and recording ``dyn:hasExportSnapshot "best_clean"``
        on it would be a card naming a network no member describes:
        the exact failure class the snapshot work exists to close.

        When the seeds genuinely disagree there is no single honest
        answer, so the *requested* stage is recorded and the per-seed
        truth is carried by each member's own activity, the
        ``snapshot`` column of
        ``ensemble_summary/adequacy_concordance.csv``, and the
        ensemble JSON's ``snapshot_stages``.
        """
        stages = set(self.snapshot_stages())
        if len(stages) == 1:
            return stages.pop()
        return self.snapshot_stage


# ------------------------------------------------------------------
# EnsembleRunner
# ------------------------------------------------------------------

class EnsembleRunner:
    """Orchestrates N-seed ensemble training and aggregation.

    .. deprecated:: 2026-08-10
        The **training** entry (:meth:`run`) has no production caller:
        the GUI's inline ensemble path was replaced by the seed
        campaign (``workers.campaign_worker``, N exported single-seed
        runs) plus the model-browser merge (``state.ensemble_merge``).
        What remains load-bearing are the aggregation + writer halves
        — :meth:`_aggregate` / :meth:`_write_ensemble_outputs` — which
        the merge and the snapshot retrofit
        (``calibration_writer.rewrite_ensemble_artefacts``) drive
        directly, and the result/aggregation contracts the run-folder
        loader reconstructs legacy inline ensembles against.  Removing
        the train loop itself is parked for the publication-audit
        dead-code pass; do not add new callers.

    Parameters
    ----------
    dataset : CalibrationDataset
        Output of :class:`CalibrationExperimentLoader`; consumed by
        every per-seed pipeline stage (trainer / assessor /
        uncertainty / surfaces) plus the ensemble aggregation.
    config : EnsembleConfig
        Ensemble configuration — seeds, training-config base, optional
        sweep overrides, labels.
    output_dir : Path or str
        Root directory for the ensemble run; per-seed dirs land
        under ``output_dir / <label>/`` and the ensemble-level
        outputs under ``output_dir / ensemble_summary/``.
    ontology_manager : OntologyManager or None, default None
        Optional :class:`OntologyManager` for TTL writing.  Required
        by the TTL writers (``CalibrationTTLWriter`` +
        ``EnsembleTTLWriter``); if ``None``, TTL emission paths will
        raise downstream.
    device : str, default "cpu"
        Torch device identifier passed through to every per-seed
        trainer + assessor.
    stop_event : threading.Event or None, default None
        Optional cancellation hook.  Polled between seeds in
        :meth:`_run_sequential` and propagated into each per-seed
        :class:`PINNTrainer` for between-epoch cancellation.
    on_seed_start : Callable[[int, int, Path], None] or None, default None
        Optional GUI-progress callback invoked before each seed is
        trained.  Receives ``(seed_index, n_seeds, csv_path)`` where
        ``csv_path`` is the about-to-be-created
        ``logs/epoch_metrics.csv`` for that seed's live CSV-watch.
    created_by : str
        ``dyn:User`` URI written as ``dyn:hasCreatedBy`` on every
        activity and card and as each activity's ``dyn:hasUser``.
        Required despite the ``None`` default (kept for keyword
        compatibility): an empty value raises ``ValueError`` at
        construction.
    bounds_uris : sequence of str or None, default None
        Bounds cards the ensemble activity names.  ``None`` names the
        dataset's card, which the runner's own seeds are trained on; a
        merge passes the cards its members recorded, since they may
        differ from the dataset's.
    bounds_digests : mapping of str to str or None, default None
        With ``bounds_uris``: the checksum of each card's values that its
        members recorded (a card missing here is named without one).
        Ignored without ``bounds_uris``: the dataset's card carries its own.

    Raises
    ------
    ValueError
        If ``created_by`` is empty.
    """

    def __init__(
        self,
        dataset: "CalibrationDataset",
        config: EnsembleConfig,
        output_dir: Path | str,
        ontology_manager: "OntologyManager | None" = None,
        device: str = "cpu",
        stop_event: threading.Event | None = None,
        on_seed_start: Callable[[int, int, Path], None] | None = None,
        calibration_config: dict[str, Any] | None = None,
        parent_card_uri: str | None = None,
        parent_activity_uri: str | None = None,
        created_by: str | None = None,
        run_name: str | None = None,
        bounds_uris: Sequence[str] | None = None,
        bounds_digests: Mapping[str, str] | None = None,
    ) -> None:
        # Required, and checked before anything else (the output folder
        # is created below) so a run fails before any training or
        # aggregation rather than at the first TTL write (review
        # finding H8).
        if not created_by:
            raise ValueError(
                "EnsembleRunner requires created_by: every calibration "
                "activity and card it writes records the dyn:User who "
                "created it (dyn:hasCreatedBy, and dyn:hasUser on the "
                "activity). Pass that user's URI."
            )
        self.dataset = dataset
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        # Top-level artefact filenames.  A fresh run writes bare names
        # into its temp tree and ``_finalize_ensemble_export`` adds the
        # ``<run_name>_`` prefix at copy time; a *retrofit* write into
        # an already-finalized folder must emit the prefixed names
        # directly, because ``_prefix_top_level_files`` skips a rename
        # whose target exists and would leave a stale prefixed card
        # beside a fresh bare one (the failure mode fixed for the
        # single-seed path in 4b2a4007).
        self.run_name = run_name
        self.om = ontology_manager
        self.device = device

        # Cancellation + per-seed progress callback (checked between
        # seeds in `_run_sequential` and propagated into each per-seed
        # PINNTrainer for between-epoch cancellation).
        self.stop_event = stop_event
        self.on_seed_start = on_seed_start

        # The run's whole configuration, form fields and dataset
        # selection (gates, batches, excluded tests), as
        # ``CalibrationState.build_calibration_config_dict`` gives it,
        # so each per-seed activity TTL carries the same
        # ``dyn:hasCalibrationConfig`` BNode the single-seed path emits.
        # Required by ``JCCalibrationActivityShape`` (sh:minCount 1).
        self.calibration_config = calibration_config or {}

        # Fork / Continue Training parent URIs — threaded into the
        # ensemble TTL writer so the new activity / card emit
        # ``prov:wasInformedBy`` / ``prov:wasDerivedFrom`` linking back
        # to the run that was forked from.  Caller (wizard's
        # TrainingWorker) gates by ``state.workflow_mode`` so:
        # - Fork: ``parent_card_uri`` set, ``parent_activity_uri`` None.
        # - Continue: both set.
        # - New: both None.
        self.parent_card_uri = parent_card_uri
        self.parent_activity_uri = parent_activity_uri

        # User URI for the ``dyn:hasCreatedBy`` / ``dyn:hasModifiedBy``
        # stamps on every activity + card TTL the runner writes, and the
        # activities' operator (``dyn:hasUser``); checked at the top of
        # __init__.
        self.created_by = created_by
        self.bounds_uris = None if bounds_uris is None else list(bounds_uris)
        self.bounds_digests = dict(bounds_digests or {})

        # Material name for IDs
        self._mat_name = dataset.material_name.replace(" ", "").replace("-", "")

    def run(self) -> EnsembleResult:
        """Run all seeds sequentially and aggregate.

        Returns
        -------
        EnsembleResult
            Consensus parameters + quality metrics (param_spread,
            surface_uncertainty, adequacy_concordance) +
            median-seed index.

        Raises
        ------
        RuntimeError
            If fewer than 3 seeds succeed.  The ensemble parameter
            card's median ± IQR aggregation is statistically
            meaningless below 3 surviving seeds — better to fail
            loudly than to produce a misleading "ensemble" card from
            1-2 results.
        """
        seed_results, failed_seeds = self._run_sequential()

        if len(seed_results) < 3:
            raise RuntimeError(
                f"Only {len(seed_results)} seeds succeeded "
                f"(minimum 3 required). Failed: {failed_seeds}"
            )

        # Aggregate (grid data flows through the return tuple rather
        # than via instance state — see _aggregate docstring).
        ensemble_result, surface_grid_data = self._aggregate(seed_results)

        # Write ensemble-level outputs
        self._write_ensemble_outputs(ensemble_result, surface_grid_data)

        logger.info(
            "Ensemble complete: %d/%d seeds, "
            "param_spread=%.4f, concordance=%.2f",
            len(seed_results), len(self.config.seeds),
            ensemble_result.param_spread,
            ensemble_result.adequacy_concordance,
        )
        return ensemble_result

    def _run_sequential(
        self,
    ) -> tuple[list[SeedResult], list[tuple[int, str]]]:
        """Run all configurations one at a time.

        Returns
        -------
        tuple[list[SeedResult], list[tuple[int, str]]]
            ``(seed_results, failed_seeds)`` — successful runs and a
            list of ``(seed, error_message)`` tuples for the seeds
            that raised.
        """
        from dataclasses import replace as dc_replace

        seed_results = []
        failed_seeds = []
        n_runs = self.config.n_seeds

        for i, seed in enumerate(self.config.seeds[:n_runs]):
            seed_index = i + 1
            label = self.config.labels[i]

            # Cancellation check before starting each seed
            if self.stop_event is not None and self.stop_event.is_set():
                logger.info(
                    "Ensemble stopped by user before seed %d/%d",
                    seed_index, n_runs,
                )
                break

            # Progress callback (GUI uses this to emit seed_started signal
            # and update its live-CSV-watch path)
            if self.on_seed_start is not None:
                csv_path = self.output_dir / label / "logs" / "epoch_metrics.csv"
                self.on_seed_start(seed_index, n_runs, csv_path)

            # Per-run config override (sweep mode)
            if self.config.config_overrides:
                cfg = dc_replace(self.config.training_config,
                                 **self.config.config_overrides[i])
            else:
                cfg = self.config.training_config
            # Stamp this member's seed onto its own config.  The trainer
            # already receives it as a kwarg, but the config is what the
            # per-seed hyperparameter BNode is written from — leaving the
            # base value there made every member's TTL claim the same
            # seed while its parameter card carried the real one.
            # ``root_seed`` is deliberately NOT replaced: every member
            # shares it, and that is what makes the ensemble regenerable
            # from any one of its cards.
            cfg = dc_replace(cfg, seed=seed)

            try:
                result = self._run_single_seed(seed, seed_index, cfg, label)
                seed_results.append(result)
                logger.info(
                    "[%s] (%d/%d, seed=%d) completed (%.0fs): %s",
                    label, seed_index, n_runs, seed,
                    result.elapsed_seconds,
                    ", ".join(
                        f"{p}={v:.4g}"
                        for p, v in result.training_result.jc_params.items()
                    ),
                )
            except (RuntimeError, ValueError, np.linalg.LinAlgError) as e:
                logger.exception(
                    "[%s] (%d/%d, seed=%d) failed: %s",
                    label, seed_index, n_runs, seed, e,
                )
                failed_seeds.append((seed, str(e)))

        return seed_results, failed_seeds

    # ------------------------------------------------------------------
    # Single seed
    # ------------------------------------------------------------------

    def _run_single_seed(
        self,
        seed: int,
        seed_index: int,
        training_config: TrainingConfig | None = None,
        label: str | None = None,
    ) -> SeedResult:
        """Train, re-derive at the snapshot stage, and write one run's outputs."""
        from ..core.training import PINNTrainer
        from ...io.applicability import applicability_conditions
        from ...io.ttl_writer import CalibrationTTLWriter
        from ...io.json_writer import TrainingCardWriter

        cfg = training_config or self.config.training_config
        label = label or f"seed_{seed_index:02d}"

        seed_dir = self.output_dir / label
        seed_dir.mkdir(parents=True, exist_ok=True)

        # Placeholder URIs — rewritten to ``<seed_run_name>_*`` at
        # :func:`finalize_calibration_export` time once the destination
        # ``single_seed/`` slot is allocated.  Leading underscore marks
        # the URI as a temp-area placeholder so the finalize-time
        # URI-rewrite pass can target only the placeholders without
        # collateral damage to ontology URIs that happen to share a
        # prefix.
        activity_id = f"_seed_{seed_index}_CalibActivity"
        card_id = f"_seed_{seed_index}_CalibCard"

        t0 = time.time()

        # 1. Train — the resolved model travels on the dataset (JC or a
        # Zerilli-Armstrong variant); every seed trains the same model.
        trainer = PINNTrainer(
            self.dataset, cfg, seed_dir, self.device, seed=seed,
            stop_event=self.stop_event, model=self.dataset.model,
        )
        training_result = trainer.train()

        # 2. Snapshot re-derivation — assessment, Hessian uncertainty
        # and the four surface CSVs all come from the ensemble's
        # snapshot stage rather than the final-epoch network held in
        # memory.  ``rederive_seed_snapshot`` runs exactly the three
        # assessors this method used to run inline (identical call
        # shapes, cfg.sigmoid_corridor threaded for the
        # prior_dominated flag, elastic modulus propagated to both
        # assessor and generator) and writes ``assessment/`` +
        # ``surfaces/`` into ``seed_dir``.  A seed whose requested
        # stage never latched falls back to ``final`` by itself.
        snapshot = rederive_seed_snapshot(
            seed_dir, self.config.snapshot_stage, self.dataset,
            config=cfg, device=self.device,
            model=getattr(self.dataset, "model", None),
            ctx=self._model_context(),
            tstar_ref=self._surface_tstar_ref(),
        )

        # 3. Patch the training result so every downstream consumer —
        # consensus aggregation, the param-spread CSV, the ensemble
        # JSON's per_seed block, the diagnostic pages that read
        # ``seed_results[i].training_result.network`` — describes the
        # snapshot and not the final epoch.  ``converged`` /
        # ``convergence_epoch`` stay untouched: those are facts about
        # the training run, not about the exported network.
        training_result.network = snapshot.bundle.network
        training_result.parameter_layer = snapshot.bundle.parameter_layer
        training_result.jc_params = dict(snapshot.jc_params)
        if snapshot.bundle.sigmoid_values:
            training_result.sigmoid_values = dict(snapshot.bundle.sigmoid_values)

        network = training_result.network
        parameter_layer = training_result.parameter_layer
        assessment = snapshot.bundle.assessment or {}
        uncertainty = snapshot.bundle.uncertainty or {}
        if snapshot.fell_back:
            logger.warning(
                "[%s] no checkpoint_%s.pt — this seed's artefacts describe "
                "'%s' (epoch %d).  If every seed falls back the ensemble "
                "is uniformly '%s' and its card says so; if only some do, "
                "the consensus spans two stages.",
                label, self.config.snapshot_stage, snapshot.stage,
                snapshot.bundle.epoch, snapshot.stage,
            )

        # 4. Write seed TTL
        timestamp = datetime.now().isoformat()
        ttl_writer = CalibrationTTLWriter(self.om)

        seed_activity_payload: dict[str, Any] = {
            "activity_id": activity_id,
            "method": "PINN",
            "seed": seed,
            # Resolved model drives the activity RDF class + bounds link.
            "model": getattr(self.dataset, "model", None),
            "material_uri": self.dataset.material_uri,
            "test_uris": [t.test_uri for t in self.dataset.tests],
            "used_files": self.dataset.used_files() if hasattr(self.dataset, "used_files") else {},
            "analyses": self.dataset.used_analyses() if hasattr(self.dataset, "used_analyses") else {},
            "card_uri": f"dyn:{card_id}",
            "bounds_uri": self._dataset_bounds_uri(),
            "bounds_digests": self._dataset_bounds_digests(),
            # CalibrationConfig + HyperparameterConfig BNodes —
            # required by JCCalibrationActivityShape (minCount 1 each).
            # Mirrors the single-seed path in calibration_writer.py.
            # The snapshot keys carry this seed's *effective* stage, so
            # a fallback seed says "final" and the export pre-flight
            # compares its card against the checkpoint it really used.
            "config": self._config_with_snapshot(snapshot.stage),
            "training_config": cfg,
            "analysis_files": _seed_analysis_files(activity_id, seed_dir),
            "timestamp": timestamp,
        }
        self._attach_entity_metadata(seed_activity_payload, timestamp)
        ttl_writer.write_activity(
            seed_activity_payload, seed_dir / "calibration_activity.ttl",
        )

        seed_card_payload: dict[str, Any] = {
            "card_id": card_id,
            "material_uri": self.dataset.material_uri,
            "activity_uri": f"dyn:{activity_id}",
            "seed": seed,
            "is_active": False,  # seed cards are not active, ensemble card is
            # Resolved model drives the card RDF class + per-parameter predicates.
            "model": getattr(self.dataset, "model", None),
            "jc_params": training_result.jc_params,
            "standard_errors": uncertainty["standard_errors"],
            "edot_ref": self.dataset.edot_ref,
            "applicability": applicability_conditions(self.dataset),
            # Per-seed DQV — required by JCParameterCardShape
            # (minCount 1 on dqv:hasQualityMeasurement).  Reshapes the
            # assessor's median summary into the same metric URIs the
            # single-seed wizard path emits via _derive_dqv_metrics.
            "dqv_metrics": _seed_dqv_metrics(assessment.get("summary") or {}),
            "identifiability_flags": uncertainty.get("identifiability_flags", {}),
            "identifiability_flag_m": uncertainty.get("identifiability_flag_m", "unknown"),
        }
        self._attach_entity_metadata(seed_card_payload, timestamp)
        ttl_writer.write_parameter_card(
            seed_card_payload, seed_dir / "parameter_card.ttl",
        )

        # 5. Write seed JSON
        json_writer = TrainingCardWriter()
        json_writer.write({
            "material_uri": self.dataset.material_uri,
            "material_name": self.dataset.material_name,
            "seed": seed,
            "seed_index": seed_index,
            "jc_params": training_result.jc_params,
            "edot_ref": self.dataset.edot_ref,
            "sigmoid_values": training_result.sigmoid_values,
            "standard_errors": uncertainty["standard_errors"],
            "covariance_matrix": uncertainty["covariance_matrix"],
            "correlation_matrix": uncertainty["correlation_matrix"],
            "convergence": {
                "converged": training_result.converged,
                "epoch": training_result.convergence_epoch,
            },
            "assessment_summary": assessment.get("summary", {}),
            "identifiability_flag_m": uncertainty.get("identifiability_flag_m", "unknown"),
            # Which checkpoint every number above describes.  Read
            # back by the export pre-flight's head-vs-snapshot check
            # and by the wizard's run-folder loader.
            "export_snapshot": snapshot.stage,
            "snapshot_epoch": snapshot.bundle.epoch,
            "timestamp": timestamp,
        }, seed_dir / "training_card.json")

        elapsed = time.time() - t0

        return SeedResult(
            seed=seed,
            seed_index=seed_index,
            label=label,
            training_result=training_result,
            assessment=assessment,
            uncertainty=uncertainty,
            output_dir=seed_dir,
            activity_id=activity_id,
            card_id=card_id,
            elapsed_seconds=elapsed,
            snapshot_stage=snapshot.stage,
            snapshot_epoch=snapshot.bundle.epoch,
        )

    # ------------------------------------------------------------------
    # Aggregation
    # ------------------------------------------------------------------

    def _aggregate(
        self, seed_results: list[SeedResult],
    ) -> tuple[EnsembleResult, list[dict[str, float]]]:
        """Compute consensus parameters and quality metrics across seeds.

        Median + IQR + median-seed-index delegate to
        :func:`_aggregation.aggregate_params`; the param-spread
        (max coefficient of variation), surface uncertainty, and
        adequacy concordance are computed locally.

        Returns
        -------
        tuple[EnsembleResult, list[dict[str, float]]]
            ``(ensemble_result, surface_grid_data)`` — the consensus
            dataclass plus the per-point surface-uncertainty grid
            data (consumed by :meth:`_write_surface_uncertainty_csv`).
            The grid data is returned alongside rather than stashed
            on ``self`` so the aggregation pipeline stays free of
            hidden state.
        """
        # One shared aggregation pass (also used by the snapshot
        # rebuild — identical inputs must yield identical cards).  The
        # per-seed dicts are the *snapshot* heads: _run_single_seed
        # patched ``training_result.jc_params`` with them, so the
        # consensus is a median over ``snapshot_stage`` networks.
        # Never-latched fallback seeds are excluded from the
        # statistics (their artefacts stay); the consensus vector is
        # re-assessed through the constitutive model so the card's
        # fit metrics describe the exact vector it reports.
        agg = aggregate_ensemble(
            per_seed_params=[sr.training_result.jc_params for sr in seed_results],
            per_seed_assessments=[sr.assessment for sr in seed_results],
            per_seed_networks=[sr.training_result.network for sr in seed_results],
            per_seed_flag_dicts=[
                sr.uncertainty.get("identifiability_flags", {})
                for sr in seed_results
            ],
            per_seed_flag_m=[
                sr.uncertainty.get("identifiability_flag_m")
                for sr in seed_results
            ],
            per_seed_stages=[sr.snapshot_stage for sr in seed_results],
            requested_stage=self.config.snapshot_stage,
            dataset=self.dataset,
            device=self.device,
            model=getattr(self.dataset, "model", None),
            ctx=self._model_context(),
        )
        median_seed_index = agg["median_seed_index"]
        surface_grid_data = agg["surface_grid_data"]

        if agg["excluded_indices"]:
            logger.warning(
                "Consensus statistics computed over %d/%d seeds; "
                "excluded fallback seed(s) %s (stage != %r).",
                len(agg["aggregated_indices"]), len(seed_results),
                [seed_results[i].seed for i in agg["excluded_indices"]],
                self.config.snapshot_stage,
            )

        # Consensus SE from median seed — JSON/back-compat only; the
        # ensemble card's standardUncertainty is the across-seed IQR.
        consensus_se = seed_results[median_seed_index].uncertainty["standard_errors"]

        # Placeholder URIs — rewritten to ``<run_name>_CalibActivity``
        # / ``<run_name>_CalibCard`` at finalize time, where
        # ``run_name`` is the destination ensemble folder's basename
        # (e.g. ``PINN_A356_Ensemble_001``).  See the matching
        # placeholder scheme for per-seed URIs in
        # :meth:`_run_single_seed`.
        activity_id = "_ensemble_CalibActivity"
        card_id = "_ensemble_CalibCard"

        return (
            EnsembleResult(
                seed_results=seed_results,
                consensus_params=agg["consensus_params"],
                consensus_se=consensus_se,
                param_iqr=agg["param_iqr"],
                param_spread=agg["param_spread"],
                surface_uncertainty=agg["surface_uncertainty"],
                adequacy_concordance=agg["adequacy_concordance"],
                median_seed_index=median_seed_index,
                output_dir=self.output_dir,
                activity_id=activity_id,
                card_id=card_id,
                snapshot_stage=self.config.snapshot_stage,
                aggregated_seed_indices=agg["aggregated_indices"],
                excluded_seed_indices=agg["excluded_indices"],
                consensus_assessment=agg["consensus_assessment"],
                consensus_flags=agg["consensus_flags"],
                consensus_flag_m=agg["consensus_flag_m"],
            ),
            surface_grid_data,
        )

    # ------------------------------------------------------------------
    # Output writing
    # ------------------------------------------------------------------

    def _write_ensemble_outputs(
        self,
        result: EnsembleResult,
        surface_grid_data: list[dict[str, float]],
    ) -> None:
        """Write ensemble-level CSV, TTL, and JSON outputs."""
        summary_dir = self.output_dir / "ensemble_summary"
        summary_dir.mkdir(parents=True, exist_ok=True)

        self._write_param_spread_csv(result, summary_dir)
        self._write_surface_uncertainty_csv(surface_grid_data, summary_dir)
        self._write_adequacy_concordance_csv(result, summary_dir)
        self._write_consensus_assessment_csv(result, summary_dir)
        self._write_ensemble_ttl(result, summary_dir)
        self._write_ensemble_json(result)

    @staticmethod
    def _write_param_spread_csv(
        result: EnsembleResult, summary_dir: Path,
    ) -> None:
        """``param_spread.csv``: param, median, iqr, cv, s1..sN.

        ``median`` / ``iqr`` / ``cv`` describe the **aggregated**
        seed subset (matching the card and
        ``dyn:ParamSpreadMetric``); the ``s1..sN`` columns still list
        every seed's value — excluded fallback seeds stay visible,
        they just don't move the statistics.
        """
        path = summary_dir / "param_spread.csv"
        agg_idx = (
            result.aggregated_seed_indices
            or list(range(len(result.seed_results)))
        )

        header = ["param", "median", "iqr", "cv"]
        for i, sr in enumerate(result.seed_results):
            header.append(f"s{i+1}")

        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for p in result.consensus_params:
                row = [
                    p,
                    result.consensus_params[p],
                    result.param_iqr[p],
                ]
                # CV over the aggregated subset (consistent with
                # result.param_spread); per-seed columns over all.
                agg_vals = [
                    result.seed_results[i].training_result.jc_params[p]
                    for i in agg_idx
                ]
                mean = np.mean(agg_vals)
                cv = np.std(agg_vals) / abs(mean) if abs(mean) > 1e-10 else 0.0
                row.append(cv)
                row.extend(
                    sr.training_result.jc_params[p]
                    for sr in result.seed_results
                )
                writer.writerow(row)

    @staticmethod
    def _write_surface_uncertainty_csv(
        surface_grid_data: list[dict[str, float]],
        summary_dir: Path,
    ) -> None:
        """``surface_uncertainty.csv``: per-grid-point sigma median + IQR."""
        path = summary_dir / "surface_uncertainty.csv"
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["eps", "edot", "sigma_median", "sigma_iqr"])
            for row in surface_grid_data:
                writer.writerow([row["eps"], row["edot"], row["sigma_median"], row["sigma_iqr"]])

    @staticmethod
    def _write_adequacy_concordance_csv(
        result: EnsembleResult, summary_dir: Path,
    ) -> None:
        """``adequacy_concordance.csv``: per-seed adequacy + diagnostics.

        Columns: ``seed, adequacy_ratio_median, rho_r_median,
        snapshot, aggregated, adequate``.  ``adequate`` gates on
        ``adequacy_ratio_median`` via the same
        :func:`._aggregation.seed_adequacy_ratio_median` the scalar
        ``dyn:AdequacyConcordanceMetric`` counts against, so the CSV
        and the metric can never disagree; ``rho_r_median`` stays as
        an ungated diagnostic (structurally ~1 at SHPB sampling
        density — see :data:`._aggregation.ADEQUACY_RHO_R_THRESHOLD`).
        ``aggregated`` records whether the seed contributed to the
        consensus statistics (never-latched fallback seeds do not).
        """
        path = summary_dir / "adequacy_concordance.csv"
        aggregated = set(
            result.aggregated_seed_indices
            or range(len(result.seed_results))
        )
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "seed", "adequacy_ratio_median", "rho_r_median",
                "snapshot", "aggregated", "adequate",
            ])
            for idx, sr in enumerate(result.seed_results):
                ratio = seed_adequacy_ratio_median(sr.assessment)
                writer.writerow([
                    sr.seed, ratio, seed_rho_r_median(sr.assessment),
                    sr.snapshot_stage, idx in aggregated,
                    ratio < ADEQUACY_RATIO_THRESHOLD,
                ])

    @staticmethod
    def _write_consensus_assessment_csv(
        result: EnsembleResult, summary_dir: Path,
    ) -> None:
        """``consensus_assessment.csv``: per-test fit of the consensus vector.

        One row per test: the constitutive model evaluated at the
        card's exact parameter vector against the experimental data
        (:func:`._aggregation.assess_consensus`).  Column layout
        mirrors the SimplifiedFit ``per_test_metrics.csv`` — both
        describe a parameter vector, not an NN surface.  Skipped when
        the result carries no consensus assessment (old runs loaded
        from disk).
        """
        per_test = (result.consensus_assessment or {}).get("per_test") or []
        if not per_test:
            return
        path = summary_dir / "consensus_assessment.csv"
        fieldnames = list(per_test[0].keys())
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(per_test)

    def _ensemble_surface_files(self, activity_id: str) -> list[dict[str, str]]:
        """AnalysisFile entries for ``surfaces/``, when the folder exists.

        The inline training path never writes ensemble-level surfaces,
        so this is normally empty; the ensemble *merge*
        (:mod:`...state.ensemble_merge` on the GUI side) generates them
        into the destination before driving the writers, and the
        activity TTL must list what the folder actually ships.
        """
        surfaces_dir = self.output_dir / "surfaces"
        if not surfaces_dir.is_dir():
            return []
        return [
            {"uri": f"{activity_id}_surface_{p.stem}",
             "label": f"Ensemble surface {p.name}",
             "path": f"surfaces/{p.name}"}
            for p in sorted(surfaces_dir.iterdir()) if p.is_file()
        ]

    def _write_ensemble_ttl(self, result: EnsembleResult, summary_dir: Path) -> None:
        """Write ensemble activity + ensemble parameter card TTL."""
        from ...io.applicability import applicability_conditions
        from ...io.ensemble_writer import EnsembleTTLWriter

        timestamp = datetime.now().isoformat()
        ttl_writer = EnsembleTTLWriter(self.om)

        # Ensemble activity
        activity_payload: dict[str, Any] = {
            "activity_id": result.activity_id,
            "ensemble_size": len(result.seed_results),
            "seed_activity_uris": [f"dyn:{sr.activity_id}" for sr in result.seed_results],
            "card_uri": f"dyn:{result.card_id}",
            # Resolved model drives the ensemble activity RDF class and
            # the bounds link's predicate.
            "model": getattr(self.dataset, "model", None),
            "bounds_uris": (self.bounds_uris if self.bounds_uris is not None
                            else [self._dataset_bounds_uri()]),
            "bounds_digests": (self.bounds_digests if self.bounds_uris is not None
                               else self._dataset_bounds_digests()),
            "material_uri": self.dataset.material_uri,
            "test_uris": [t.test_uri for t in self.dataset.tests],
            "used_files": self.dataset.used_files() if hasattr(self.dataset, "used_files") else {},
            "analyses": self.dataset.used_analyses() if hasattr(self.dataset, "used_analyses") else {},
            # The *effective* stage — what every seed actually served
            # when they agree, the requested one when they don't.  See
            # EnsembleResult.effective_snapshot_stage; recording the
            # request unconditionally would let a run where no seed
            # latched claim a stage none of its members describes.
            "config": self._config_with_snapshot(
                result.effective_snapshot_stage()
            ),
            # Method + shared TrainingConfig — required by
            # JCCalibrationActivityShape (minCount 1 each) now that
            # EnsembleCalibrationActivity subclasses JCCalibrationActivity.
            "method": "PINN",
            "training_config": self.config.training_config,
            "analysis_files": [
                {"uri": f"{result.activity_id}_param_spread",
                 "label": "Parameter spread CSV", "path": "ensemble_summary/param_spread.csv"},
                {"uri": f"{result.activity_id}_surface_unc",
                 "label": "Surface uncertainty CSV", "path": "ensemble_summary/surface_uncertainty.csv"},
                {"uri": f"{result.activity_id}_adequacy",
                 "label": "Adequacy concordance CSV", "path": "ensemble_summary/adequacy_concordance.csv"},
            ] + ([
                {"uri": f"{result.activity_id}_consensus_assess",
                 "label": "Consensus assessment CSV",
                 "path": "ensemble_summary/consensus_assessment.csv"},
            ] if (result.consensus_assessment or {}).get("per_test") else [])
            + self._ensemble_surface_files(result.activity_id),
            "timestamp": timestamp,
        }
        if self.parent_activity_uri:
            activity_payload["parent_activity_uri"] = self.parent_activity_uri
        self._attach_entity_metadata(activity_payload, timestamp)
        ttl_writer.write_ensemble_activity(
            activity_payload, self._artefact_path("calibration_activity.ttl"),
        )

        # Ensemble parameter card.  Uncertainty policy (2026-08-05):
        # ``qudt:standardUncertainty`` carries the across-seed IQR —
        # the honest epistemic spread — NOT the median seed's Hessian
        # SE, which the SS316 campaign measured understating the
        # seed-to-seed spread by 50-100×.  The seed-local SEs remain
        # on each per-seed card.  Flags are the majority vote over
        # aggregated seeds; the DQV block carries the three ensemble
        # metrics plus the consensus vector's own constitutive-vs-data
        # fit metrics (assess_consensus), so the card's quality claims
        # describe the exact parameter vector it reports.
        consensus_dqv = (result.consensus_assessment or {}).get(
            "dqv_metrics", [],
        )
        card_payload: dict[str, Any] = {
            "card_id": result.card_id,
            "ensemble_size": len(result.seed_results),
            "material_uri": self.dataset.material_uri,
            "activity_uri": f"dyn:{result.activity_id}",
            "is_active": True,
            "seed_card_uris": [f"dyn:{sr.card_id}" for sr in result.seed_results],
            # Resolved model drives the per-parameter predicates (the
            # EnsembleParameterCard RDF class itself is model-agnostic).
            "model": getattr(self.dataset, "model", None),
            "jc_params": result.consensus_params,
            "standard_errors": result.param_iqr,
            "edot_ref": self.dataset.edot_ref,
            "ensemble_iqr": result.param_iqr,
            "dqv_metrics": [
                {"metric_uri": uri, "value": getattr(result, field)}
                for field, uri in ENSEMBLE_DQV_METRIC_URIS.items()
            ] + list(consensus_dqv),
            "identifiability_flags": result.consensus_flags,
            "identifiability_flag_m": result.consensus_flag_m,
            "applicability": applicability_conditions(self.dataset),
        }
        if self.parent_card_uri:
            card_payload["parent_card_uri"] = self.parent_card_uri
        self._attach_entity_metadata(card_payload, timestamp)
        ttl_writer.write_ensemble_parameter_card(
            card_payload, self._artefact_path("parameter_card.ttl"),
        )

    def _dataset_bounds_uri(self) -> str:
        """URI of the bounds card the dataset's corridor was read from; ``""`` when it names none."""
        return getattr(getattr(self.dataset, "jc_bounds", None), "source_uri", "") or ""

    def _dataset_bounds_digests(self) -> dict[str, str]:
        """That card -> the checksum of its values as the dataset read them; empty when unknown."""
        bounds = getattr(self.dataset, "jc_bounds", None)
        uri, digest = self._dataset_bounds_uri(), getattr(bounds, "value_digest", "")
        return {uri: digest} if uri and digest else {}

    def _attach_entity_metadata(
        self,
        payload: dict[str, Any],
        timestamp: str,
    ) -> None:
        """Stamp the provenance fields on an ensemble writer payload.

        Mirrors ``calibration_writer._attach_entity_metadata`` (the
        single-seed path's equivalent) so the same five fields land
        on both run types.  ``timestamp`` is reused as both
        ``created_date`` and ``modified_date`` since a fresh ensemble
        run has identical create / modify moments.  ``created_by`` is
        guaranteed non-empty by :meth:`__init__`.
        """
        from dynamat.config import Config
        payload["created_by"] = self.created_by
        payload["created_date"] = timestamp
        payload["modified_by"] = self.created_by
        payload["modified_date"] = timestamp
        payload["app_version"] = Config.VERSION

    def _write_ensemble_json(self, result: EnsembleResult) -> None:
        """Write ensemble-level training_card.json."""
        from ...io.json_writer import TrainingCardWriter

        json_writer = TrainingCardWriter()
        json_writer.write({
            "type": "ensemble",
            "material_uri": self.dataset.material_uri,
            "material_name": self.dataset.material_name,
            "n_seeds": len(result.seed_results),
            "seeds": [sr.seed for sr in result.seed_results],
            # Audit manifest: every discovered test, included or excluded,
            # with the DQV gate's exclusion reasons.  Recorded once at
            # ensemble level — the dataset is identical across seeds.
            "test_manifest": (
                self.dataset.manifest_records()
                if hasattr(self.dataset, "manifest_records") else []
            ),
            "consensus_params": result.consensus_params,
            # Median seed's Hessian SEs — back-compat / diagnostics
            # only.  The card's standardUncertainty is param_iqr (the
            # honest across-seed spread); quote IQRs, not these.
            "consensus_se": result.consensus_se,
            "edot_ref": self.dataset.edot_ref,
            "param_iqr": result.param_iqr,
            "param_spread": result.param_spread,
            "surface_uncertainty": result.surface_uncertainty,
            "adequacy_concordance": result.adequacy_concordance,
            "median_seed_index": result.median_seed_index,
            # Which seeds the consensus statistics describe (indices
            # into per_seed).  Excluded = never-latched fallback seeds.
            "aggregated_seed_indices": result.aggregated_seed_indices,
            "excluded_seed_indices": result.excluded_seed_indices,
            "n_seeds_aggregated": len(
                result.aggregated_seed_indices or result.seed_results
            ),
            # Fit metrics of the exact consensus vector (constitutive
            # model vs data; no NN) — summary only, per-test rows live
            # in ensemble_summary/consensus_assessment.csv.
            "consensus_assessment": (
                (result.consensus_assessment or {}).get("summary", {})
            ),
            "consensus_flags": result.consensus_flags,
            "consensus_flag_m": result.consensus_flag_m,
            # Stage the consensus describes, plus the per-seed truth.
            # ``export_snapshot`` matches the ensemble activity's
            # dyn:hasExportSnapshot (effective, not requested);
            # ``requested_snapshot`` preserves what was asked for so a
            # uniform fallback is still legible after the fact.
            "export_snapshot": result.effective_snapshot_stage(),
            "requested_snapshot": result.snapshot_stage,
            "snapshot_stages": result.snapshot_stages(),
            "mixed_snapshot": result.is_mixed_snapshot(),
            "per_seed": [
                {
                    "seed": sr.seed,
                    "seed_index": sr.seed_index,
                    "jc_params": sr.training_result.jc_params,
                    "converged": sr.training_result.converged,
                    "convergence_epoch": sr.training_result.convergence_epoch,
                    "assessment_summary": sr.assessment.get("summary", {}),
                    "standard_errors": sr.uncertainty["standard_errors"],
                    "identifiability_flag_m": sr.uncertainty.get("identifiability_flag_m", "unknown"),
                    "export_snapshot": sr.snapshot_stage,
                    "snapshot_epoch": sr.snapshot_epoch,
                }
                for sr in result.seed_results
            ],
            "timestamp": datetime.now().isoformat(),
        }, self._artefact_path("training_card.json"))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _artefact_path(self, basename: str) -> Path:
        """Top-level artefact path, run-name-prefixed when configured.

        See the ``run_name`` note in :meth:`__init__` for why the two
        forms exist.
        """
        if self.run_name:
            return self.output_dir / f"{self.run_name}_{basename}"
        return self.output_dir / basename

    def _model_context(self):
        """Scalar :class:`ModelContext` for checkpoint reconstruction.

        Built from the dataset's own fields via the shared
        :func:`~dynamat.models.constitutive.context_from_dataset`:
        ``edot_ref`` for every model, plus ``T_room`` / ``T_melt`` so a
        Zerilli-Armstrong head can reconstruct absolute temperature
        (``mu_coeffs`` stays the T-independent default).  Johnson-Cook
        ignores the extra fields.

        This must not be sourced from a ``dataset.model_context()``
        factory: ``model_context`` is a method on ``CalibrationState``,
        *not* on ``CalibrationDataset``, so probing the dataset for it
        always missed and handed the snapshot re-derivation a ``None``
        ctx — which JC tolerates and ZA rejects, failing every seed of
        a ZA ensemble *after* it had finished training.
        """
        from dynamat.models.constitutive import context_from_dataset

        return context_from_dataset(self.dataset)

    def _surface_tstar_ref(self) -> float:
        """Constant T* the regenerated surface CSVs are sliced at.

        An explicit :attr:`EnsembleConfig.surface_tstar_ref` wins;
        otherwise :func:`~dynamat.ontology.query.resolve_surface_tstar_ref`
        over the run's calibration config and dataset (run pin, bounds
        card, mid-envelope, 0.15) -- the rule every page of the wizard
        applies, so an ensemble seed and a single-seed run of the same
        material slice their surfaces at the same reference.
        """
        if self.config.surface_tstar_ref is not None:
            return float(self.config.surface_tstar_ref)
        from dynamat.ontology.query import resolve_surface_tstar_ref

        return resolve_surface_tstar_ref(self.calibration_config, self.dataset)

    def _config_with_snapshot(self, stage: str) -> dict[str, Any]:
        """Calibration-config form dict plus the snapshot provenance keys.

        Returns a copy — the runner's ``self.calibration_config`` is
        the wizard's own dict and must not gain per-seed keys.
        """
        cfg = dict(self.calibration_config)
        cfg[_EXPORT_SNAPSHOT_URI] = stage
        cfg[_SURFACE_TSTAR_REF_URI] = self._surface_tstar_ref()
        return cfg

    # ------------------------------------------------------------------
    # Comparison table
    # ------------------------------------------------------------------

    @staticmethod
    def print_comparison(result: 'EnsembleResult') -> None:
        """Print a comparison table of all runs (useful for sweep mode)."""
        if not result.seed_results:
            print("No results to compare.")
            return

        # Param columns from the first seed's dict — insertion order is
        # the model's canonical param_names order (JC 5, ZA 6/7).
        param_names = list(result.seed_results[0].training_result.jc_params)

        header = (
            f"{'Label':<16} {'Seed':>5} {'RMSE':>8} {'CCC':>7} {'Adeq':>7} "
            + " ".join(f"{p:>9}" for p in param_names)
            + f" {'Conv':>6} {'Time':>6}"
        )
        print(header)
        print("-" * len(header))

        for sr in result.seed_results:
            s = sr.assessment.get("summary", {})
            rmse = s.get("RMSE_median", float("nan"))
            ccc = s.get("CCC_median", float("nan"))
            adeq = s.get("adequacy_ratio_median", float("nan"))
            conv = "Y" if sr.training_result.converged else "N"
            ep = f"@{sr.training_result.convergence_epoch}" if sr.training_result.converged else ""
            p = sr.training_result.jc_params

            print(
                f"{sr.label:<16} {sr.seed:>5} {rmse:>8.2f} {ccc:>7.3f} "
                f"{adeq:>7.3f} "
                + " ".join(f"{p[name]:>9.4g}" for name in param_names)
                + f" {conv + ep:>6} {sr.elapsed_seconds:>5.0f}s"
            )
