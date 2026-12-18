"""Background worker for a single PINN / SimplifiedFit calibration.

Role
----
Wraps one calibration run in a :class:`QThread` so the GUI stays
responsive while training runs — cold-start and warm-start (Continue)
PINN runs plus the SimplifiedFit scipy path.  The single-seed
pipeline itself is the module-level :func:`run_single_calibration`
(train + assess + uncertainty + surfaces), shared with the seed
campaign's :class:`~.campaign_worker.CampaignWorker`, which loops it
per member.  The worker exposes a ``stop_requested``
:class:`threading.Event` the GUI sets to cooperatively cancel between
epochs, and an ``active_csv_path`` the page polls for live progress
updates.

The inline multi-seed path (EnsembleRunner dispatched from this
worker) was retired 2026-08-10: ensembles are now built from exported
campaign runs via the model browser's merge, so nothing trains N
seeds inside one run any more.

Ontology Terms
--------------
None directly — the worker hands off to the PINN training pipeline,
which carries the ontology coupling via its writer modules at write
time.

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn` — lazy facade re-exporting the
  training + assessment classes consumed here.
- :mod:`dynamat.ontology.qudt` — supplies :class:`QUDTConverter` for
  the GPa → MPa material-elastic-modulus conversion at the
  assessor boundary.

Public API
----------
- :class:`TrainingWorker`
- :func:`run_single_calibration`
"""

from __future__ import annotations

import logging
import threading
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PyQt6.QtCore import QThread, pyqtSignal

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Callable

    from PyQt6.QtCore import QObject

    from dynamat.models.calibration.fit.core.fit import JCFitConfig
    from dynamat.models.calibration.pinn.core.config import TrainingConfig
    from dynamat.ontology.query.calibration_experiment_loader import (
        CalibrationDataset,
    )

logger = logging.getLogger(__name__)

#: Stage a finished run's artifacts describe, best first.  ``best_clean``
#: is the deliverable — the phase-3 sweet spot the latch captured — so
#: the assessment, the standard errors, the parameter card, and the
#: surfaces all describe it rather than whatever the last epoch landed
#: on.  ``final`` is the fallback for runs whose phase-3 probe never
#: fired (the latch is optional) and for stopped-early runs.
_DELIVERABLE_STAGE_ORDER: tuple[str, ...] = ("best_clean", "final")


def _resolve_deliverable(training_result, dataset, output_dir: Path, device: str):
    """Pick the network a finished run's artifacts should describe.

    A run is many networks.  The one it *delivers* is ``best_clean``
    — the phase-3 sweet spot the latch captured — falling back to
    ``final`` when the probe never fired, which is also the
    stopped-early case.  Resolving it here, once, is what keeps a run
    folder describing a single network: the assessor, the Hessian, and
    the surface generator all take what this returns, so
    ``assessment/``, the reported standard errors, the parameter card,
    and ``surfaces/`` cannot disagree about which epoch they mean.

    Returns the in-memory (last-epoch) network unchanged when no stage
    checkpoint resolves, so a run whose checkpoints failed to write is
    still assessable.

    Parameters
    ----------
    training_result : TrainingResult
        Supplies the fallback network / parameter layer.
    dataset : CalibrationDataset
        Source of the constitutive model and its context
        (``dataset.model`` plus :func:`_ctx_from_dataset`), so a ZA
        checkpoint rebuilds with the right parameter count and melting
        point rather than the Johnson-Cook defaults.
    output_dir : pathlib.Path
        Run folder holding the stage checkpoints.
    device : str
        Torch device identifier.

    Returns
    -------
    tuple
        ``(network, parameter_layer, stage, epoch)``.  ``stage`` is
        ``None`` when nothing resolved, which callers report as
        "in-memory".

    See Also
    --------
    dynamat.models.calibration.pinn.assessment.snapshot.rederive_snapshot
        The same derivation against an arbitrary stage, behind the
        Export page's Rebuild button.  This function is the fresh-run
        mirror of it; :class:`SnapshotBundle` documents the field
        correspondence.
    """
    import torch

    from dynamat.models.calibration.pinn.assessment.run_battery import (
        resolve_run_file,
    )
    from dynamat.models.calibration.pinn.forward.checkpoint import (
        load_constitutive_model,
    )
    from ..state._run_folder_loader import _ctx_from_dataset

    for candidate in _DELIVERABLE_STAGE_ORDER:
        path = resolve_run_file(output_dir, f"checkpoint_{candidate}.pt")
        if path is None:
            continue
        try:
            network, layer = load_constitutive_model(
                path, device=device,
                model=getattr(dataset, "model", None),
                ctx=_ctx_from_dataset(dataset),
            )
            epoch = torch.load(
                path, map_location="cpu", weights_only=False,
            ).get("epoch")
            logger.info(
                "Run artifacts will describe the '%s' checkpoint (epoch %s).",
                candidate, epoch,
            )
            return network, layer, candidate, epoch
        except Exception as e:
            logger.warning(
                "Could not load the '%s' checkpoint (%s); trying the next "
                "stage.", candidate, e,
            )

    logger.warning(
        "No stage checkpoint resolved — artifacts will describe the "
        "in-memory (last-epoch) network."
    )
    return (
        training_result.network, training_result.parameter_layer, None, None,
    )


def _adopt_deliverable(training_result, network, layer) -> None:
    """Point a :class:`TrainingResult` at the deliverable network.

    :meth:`PINNTrainer.train` fills ``network`` / ``parameter_layer`` /
    ``jc_params`` / ``sigmoid_values`` from its live state, which is the
    last epoch.  When the deliverable is an earlier latch, leaving those
    alone would ship a parameter card describing one network beside
    metrics and surfaces describing another.

    The four convergence fields (``final_epoch``, ``converged``,
    ``convergence_epoch``, ``best_*_loss``) are deliberately untouched:
    they describe the *training run*, not the selected snapshot, and
    ``final_epoch`` in particular must keep meaning "how long this ran".

    Values are read back off the reconstructed layer rather than copied
    from the checkpoint payload — the payload's ``jc_params`` is a
    convenience copy, and the layer is authoritative.  Same rule
    :func:`rederive_snapshot` follows.

    Parameters
    ----------
    training_result : TrainingResult
        Patched in place.
    network, layer : SeparableNetwork, ParameterLayer
        The deliverable pair from :func:`_resolve_deliverable`.
    """
    training_result.network = network
    training_result.parameter_layer = layer
    try:
        training_result.jc_params = layer.get_params()
        training_result.sigmoid_values = layer.get_sigmoid_values()
    except AttributeError as e:
        # A stubbed / partially-built layer in a test harness.  The
        # models are already swapped, which is the load-bearing part.
        logger.debug("Could not refresh head values from the layer: %s", e)


def _generate_surfaces(
    network, layer, dataset, output_dir: Path, device: str,
    E_mpa: float | None, stage: str | None = None, epoch: int | None = None,
) -> None:
    """Write the four surface CSVs + sidecar for a finished run.

    The grid follows the dataset envelope rather than the generator's
    dataset-blind defaults (ε to 0.5, rates 500-5000, T*_ref 0.15 —
    roughly double the adiabatic data's T* max).  It deliberately
    overshoots the sustained-condition span on the rate axis, which is
    the point of an out-of-distribution view: the shoulders stay
    visible and the sidecar marks them.

    Parameters
    ----------
    network, layer : SeparableNetwork, ParameterLayer
        The deliverable pair from :func:`_resolve_deliverable`.
    dataset : CalibrationDataset
        Read for the grid envelope and the sustained-condition support.
    output_dir : pathlib.Path
        Run folder; surfaces land in ``output_dir/surfaces/``.
    device : str
        Torch device identifier.
    E_mpa : float or None
        Elastic modulus for the surface cap.
    stage, epoch : str or int or None
        Recorded in the sidecar so a reader can tell which checkpoint
        the CSVs describe without reloading the network.
    """
    # Through the lazy facade, not the submodule: the facade attribute
    # is the seam the worker's other heavy imports go through and the
    # one tests substitute.  A direct submodule import would bind the
    # real class before any stub could take effect.
    from dynamat.models.calibration.pinn import SurfaceGenerator

    support = None
    if hasattr(dataset, "data_support"):
        try:
            support = dataset.data_support()
        except Exception as e:
            logger.debug("data_support() unavailable for surfaces: %s", e)

    sg = SurfaceGenerator(
        network, layer, output_dir, device, elastic_modulus=E_mpa,
        support=support, stage=stage, epoch=epoch,
    )
    # Trajectory predictions removed — Page 6 (Residual Overlay)
    # reads the equivalent per-test arrays from ModelAssessor's
    # residuals/*.csv output.  See SurfaceGenerator docstring.
    try:
        eps = tuple(float(v) for v in dataset.strain_range)
        rate = tuple(abs(float(v)) for v in dataset.strain_rate_range)
        ts = tuple(float(v) for v in dataset.T_star_range)
    except (AttributeError, TypeError, ValueError) as e:
        logger.warning(
            "Surfaces: dataset envelope unavailable (%s) — using the "
            "generator's dataset-blind defaults.", e,
        )
        sg.generate_all()
        return

    from dynamat.ontology.query import resolve_surface_tstar_ref

    ts_hi = max(ts)
    sg.generate_all(
        eps_range=(min(eps), max(eps)),
        edot_range=(min(rate), max(rate)),
        Tstar_range=(0.0, ts_hi),
        # No run pin exists yet: the bounds card's value, else the
        # mid-envelope -- the default the OOD page seeds from, so the
        # as-written CSVs and an unpinned recompute agree.
        Tstar_ref=resolve_surface_tstar_ref(None, dataset),
    )
    logger.info(
        "Surfaces written from stage=%s (epoch %s)", stage or "in-memory", epoch,
    )


def _generate_surfaces_safe(*args, **kwargs) -> None:
    """:func:`_generate_surfaces`, with any failure logged and swallowed.

    Surfaces are a diagnostic artifact.  A run whose training,
    assessment, and uncertainty all completed should not be reported to
    the user as *failed* because a CSV could not be written — the
    parameter card, the metrics, and the checkpoints are all already on
    disk and are what the run is for.  Logged at ``exception`` level so
    the traceback is in the log rather than silently dropped; the OOD
    Surfaces page reports the missing directory on its own.
    """
    try:
        _generate_surfaces(*args, **kwargs)
    except Exception:
        logger.exception(
            "Surface generation failed; the run's other artifacts are "
            "unaffected."
        )


def run_single_calibration(
    dataset: CalibrationDataset,
    training_config: TrainingConfig,
    output_dir: Path,
    device: str,
    stop_event: threading.Event,
    on_csv_path: Callable[[Path], None] | None = None,
    abort_on_phase1_swap: bool = False,
) -> dict[str, Any]:
    """One full single-seed pipeline: train, assess, quantify, surface.

    The body of what was :meth:`TrainingWorker._run_single` until
    2026-08-10, extracted so the seed campaign's worker can loop it per
    member without duplicating the deliverable-resolution contract.
    Qt-free — callers own threading and signalling.

    Parameters
    ----------
    dataset : CalibrationDataset
        Loaded dataset (supplies ``model`` and ``elastic_modulus``).
    training_config : TrainingConfig
        The run's config; ``seed`` selects the member in a campaign.
    output_dir : pathlib.Path
        Fresh output tree for this run's artefacts.
    device : str
        Torch device identifier.
    stop_event : threading.Event
        Cancellation hook, polled by the trainer per epoch.  A run
        stopped mid-training returns with ``stopped_early=True`` and
        no assessment.
    on_csv_path : callable or None
        Called once with the live ``epoch_metrics.csv`` path as soon
        as the trainer's logger exists — the GUI's progress poll hook.
    abort_on_phase1_swap : bool, default False
        Forwarded to :class:`PINNTrainer`: stop at the end of Phase 1
        when the temperature-branch ratio is above
        ``config.phase1_thermal_ratio_limit``.  A seed campaign passes
        its "Stop at Phase-1 Swap" flag.  Such a run returns with
        ``phase1_aborted=True`` and no assessment.

    Returns
    -------
    dict
        ``{"training_result", "assessment", "uncertainty",
        "output_dir", "derived_stage", "stopped_early"}`` — the
        result contract every wizard consumer folds from — plus
        ``phase1_aborted`` (bool) and ``phase1_thermal_ratio`` (float,
        NaN when unread).
    """
    # The PINN package's lazy facade re-exports every symbol below; importing
    # through it keeps consumer paths short + lets the package author
    # rewire internals without touching the GUI.
    from dynamat.models.calibration.pinn import (
        HessianUncertainty, PINNTrainer, ModelAssessor, SurfaceGenerator,
        build_cluster_inputs,
    )
    import time
    import torch

    output_dir = Path(output_dir)

    # Train — stop_event arg is the explicit cancellation hook
    # (Decision 9 / Tier-C C of the PINN doc pass).
    trainer = PINNTrainer(
        dataset, training_config, output_dir, device,
        stop_event=stop_event, model=dataset.model,
        abort_on_phase1_swap=abort_on_phase1_swap,
    )
    if on_csv_path is not None:
        on_csv_path(trainer.logger.logs_dir / "epoch_metrics.csv")
    _t0 = time.perf_counter()
    training_result = trainer.train()
    logger.info("run_single: train %.1fs", time.perf_counter() - _t0)

    # getattr: a result restored or stubbed without the Phase-1 fields
    # reads as "not checked", never as flagged.
    phase1 = {
        "phase1_aborted": bool(
            getattr(training_result, "phase1_aborted", False)
        ),
        "phase1_thermal_ratio": float(
            getattr(training_result, "phase1_thermal_ratio", float("nan"))
        ),
    }
    if stop_event.is_set():
        return {
            "training_result": training_result,
            "assessment": None,
            "uncertainty": None,
            "output_dir": output_dir,
            "stopped_early": True,
            **phase1,
        }
    # Stopped by the Phase-1 check: nothing past epoch phase1_epochs
    # exists, so there is nothing to assess.  Not a user stop: the
    # campaign continues with its next seed.
    if phase1["phase1_aborted"]:
        return {
            "training_result": training_result,
            "assessment": None,
            "uncertainty": None,
            "output_dir": output_dir,
            "stopped_early": False,
            **phase1,
        }

    # Assessment — dataset.elastic_modulus is already in MPa.  The
    # ontology stores ``dyn:hasElasticModulus`` directly in
    # ``unit:MegaPA`` (see material_individuals.ttl) and
    # ``CalibrationExperimentLoader._get_material_properties``
    # extracts the numeric value as-is — no GPa↔MPa conversion at
    # any layer.  The previous worker used a non-existent
    # ``.elastic_modulus_gpa`` attribute, which crashed at the
    # assessor boundary on every successful train.
    E_mpa: float | None = getattr(dataset, "elastic_modulus", None)

    # Resolve the deliverable ONCE, then assess / quantify / surface
    # against it.  Every artifact below describes this network, so a
    # run folder cannot end up half best_clean and half final.
    network, layer, derived_stage, derived_epoch = _resolve_deliverable(
        training_result, dataset, output_dir, device,
    )
    _adopt_deliverable(training_result, network, layer)

    _t0 = time.perf_counter()
    assessor = ModelAssessor(
        network, layer,
        dataset, output_dir, device,
        elastic_modulus=E_mpa,
    )
    assessment = assessor.assess()
    logger.info("run_single: assess %.1fs", time.perf_counter() - _t0)

    # Uncertainty — every input tensor lives on the same device as
    # the parameter_layer (cuda when available, cpu otherwise).  Omitting
    # ``device=`` defaults to cpu and crashes inside
    # ``HessianUncertainty.compute`` with "Expected all tensors to
    # be on the same device".  Mirrors the ensemble runner's
    # tensor construction in ``ensemble/runner.py``.
    _t0 = time.perf_counter()
    hessian = HessianUncertainty(layer, device)
    eps_all, edot_all, Tstar_all, sigma_all, cluster_all = build_cluster_inputs(
        dataset, device,
    )

    # Pass the trainer's sigmoid_corridor so the
    # "prior_dominated" identifiability flag uses the same band
    # the soft-wall penalty was actually enforced over.  The
    # ensemble runner does the same thing in
    # ``_run_single_seed``; omitting it falls back to the
    # uncertainty module's defaults and silently disagrees with
    # the trainer's corridor.
    #
    # ``cluster_ids`` makes the reported SE cluster-robust over tests
    # rather than i.i.d. over samples — without it the bar is the
    # DAQ-sampling-rate artifact documented in the uncertainty module.
    uncertainty = hessian.compute(
        eps_all, edot_all, Tstar_all, sigma_all,
        sigmoid_corridor=getattr(training_config, "sigmoid_corridor", None),
        cluster_ids=cluster_all,
    )
    logger.info("run_single: hessian %.1fs", time.perf_counter() - _t0)

    # Surfaces — from best_clean where it latched, else final.
    _t0 = time.perf_counter()
    _generate_surfaces_safe(
        network, layer, dataset, output_dir, device, E_mpa,
        derived_stage, derived_epoch,
    )
    logger.info("run_single: surfaces %.1fs", time.perf_counter() - _t0)

    return {
        "training_result": training_result,
        "assessment": assessment,
        "uncertainty": uncertainty,
        "output_dir": output_dir,
        "derived_stage": derived_stage,
        "stopped_early": False,
        **phase1,
    }


class TrainingWorker(QThread):
    """Run one PINN (or SimplifiedFit) calibration in a background thread.

    Wraps :func:`run_single_calibration` (cold or warm-start) or the
    SimplifiedFit scipy path.  The GUI polls ``epoch_metrics.csv`` for
    live progress updates.  Multi-seed work moved to
    :class:`~.campaign_worker.CampaignWorker` on 2026-08-10 — the
    inline EnsembleRunner dispatch (and the ensemble-only constructor
    surface that fed it: toggle, size, ontology manager, calibration
    config, parent URIs, user URI) is retired; ensembles are built
    from exported campaign runs via the model browser's merge.

    Parameters
    ----------
    dataset : CalibrationDataset
        The run's loaded dataset (supplies ``model`` and
        ``elastic_modulus``).
    training_config : TrainingConfig or JCFitConfig
        The run's config.  A ``JCFitConfig`` is what switches
        :meth:`run` onto the torch-free SimplifiedFit branch.
    output_dir : pathlib.Path
        Fresh output tree for this run's artefacts.
    parent : QObject or None, default None
        Qt parent, forwarded to :class:`QThread`.
    parent_checkpoint_path : pathlib.Path or None, default None
        Parent run's final checkpoint.  When set, :meth:`run`
        warm-starts from it (Continue Training) instead of running
        cold; single-seed only.

    Signals
    -------
    seed_started : (int, int)
        ``(1-based index, total)``, emitted before each seed.
    finished_ok : dict
        The result contract from :func:`run_single_calibration`.
    finished_error : str
        Formatted traceback.
    """

    seed_started = pyqtSignal(int, int)     # (1-based index, total)
    finished_ok = pyqtSignal(dict)
    finished_error = pyqtSignal(str)

    def __init__(
        self,
        dataset: CalibrationDataset,
        training_config: TrainingConfig | JCFitConfig,
        output_dir: Path,
        parent: QObject | None = None,
        parent_checkpoint_path: Path | None = None,
    ) -> None:
        super().__init__(parent)
        self.dataset = dataset
        self.training_config = training_config
        self.output_dir = Path(output_dir)
        # Parent run's final checkpoint — when set, dispatches to
        # _run_continued (warm-start) instead of _run_single.  Continue
        # Training is single-seed only.
        self._parent_checkpoint_path = (
            Path(parent_checkpoint_path) if parent_checkpoint_path else None
        )

        # Stop mechanism — set from GUI via stop_requested.set()
        self.stop_requested = threading.Event()

        # Path to the active epoch_metrics.csv (set once training starts)
        self.active_csv_path: Path | None = None

    def run(self) -> None:
        """Dispatch the calibration by config type, emitting result or traceback.

        Three branches: a ``JCFitConfig`` short-circuits to the torch-free
        SimplifiedFit path, a set ``parent_checkpoint_path`` warm-starts from
        the parent run, and everything else is a fresh single-seed PINN run.

        See Also
        --------
        PyQt6.QtCore.QThread.run : Base contract.
        """
        try:
            # SimplifiedFit (scipy NLLS) is dispatched on the config type —
            # it is CPU / torch-free and has no warm-start path,
            # so it short-circuits before the torch import + device probe.
            from dynamat.models.calibration.fit.core.fit import JCFitConfig
            if isinstance(self.training_config, JCFitConfig):
                self.finished_ok.emit(self._run_simplified_fit())
                return

            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"

            if self._parent_checkpoint_path is not None:
                result = self._run_continued(device)
            else:
                result = self._run_single(device)

            self.finished_ok.emit(result)

        except Exception:
            msg = traceback.format_exc()
            logger.error("Training failed: %s", msg)
            self.finished_error.emit(msg)

    def _run_simplified_fit(self) -> dict[str, Any]:
        """Run the SimplifiedFit (scipy least-squares) calibration.

        The baseline cross-check method (``models.calibration.fit``): fit
        the resolved model's parameters via ``scipy.optimize.least_squares``
        (Johnson-Cook's five, Zerilli-Armstrong FCC/BCC's six/seven), derive
        Jacobian-based uncertainty, and assess per-test fit quality.  Fit,
        assessment and residual CSVs all run against ``dataset.model``, so
        the branch is model-agnostic end to end.
        Returns the same result-dict contract the PINN paths emit so the
        wizard's downstream consumers (``CalibrationState`` getters +
        ``calibration_writer``) need no special-casing:

        - ``training_result`` — the :class:`FitResult` (carries ``.params``,
          read by :meth:`CalibrationState.get_params`).
        - ``uncertainty`` / ``assessment`` — **dicts** (the writer reads
          them via ``.get(...)``), mirroring the Fit-shaped payload
          ``calibration_writer`` already expects.

        Fast (seconds) and synchronous — no epoch CSV, ``stop_event``, or
        ``active_csv_path`` (Page 3's progress poll no-ops when the latter
        stays ``None``).  ``write_assessment_csvs`` materialises the
        ``assessment/`` CSVs so the Export page's AnalysisFile references
        resolve, matching the PINN ``ModelAssessor`` side effect.
        """
        from dynamat.models.calibration.fit import (
            assess_fit, compute_uncertainty, fit_parameters,
            write_assessment_csvs,
        )

        self.seed_started.emit(1, 1)

        # Uncertainty estimator.  "none" is a plain fit; bootstrap /
        # multistart wrap it in an ensemble that refits N times.  The
        # run stays a SINGLE-SEED run either way — a bootstrap
        # replicate is a statistical draw, not a calibration anyone
        # browses, so nothing extra lands on disk.
        mode = getattr(self.training_config, "ensemble_mode", "none") or "none"
        ens_result = None
        if mode != "none":
            from dynamat.models.calibration.fit.ensemble import (
                FitEnsembleConfig, run_fit_ensemble,
            )

            ens_cfg = FitEnsembleConfig.from_fit_config(self.training_config)
            ens_result = run_fit_ensemble(
                self.dataset, ens_cfg, model=self.dataset.model,
                progress_cb=self._ensemble_progress,
            )
            fit_result = ens_result.full_fit
            unc = ens_result.analytic_uncertainty
        else:
            fit_result = fit_parameters(
                self.dataset, self.training_config, model=self.dataset.model,
            )
            unc = compute_uncertainty(fit_result)

        # Assess through the SAME model the fit ran on.  Passing it
        # explicitly (rather than leaning on the dataset fallback) keeps
        # this call site symmetric with fit_parameters above, so the two
        # cannot be pointed at different models by a later edit.
        diag = assess_fit(fit_result.params, self.dataset, model=self.dataset.model)
        write_assessment_csvs(
            diag, fit_result.params, self.dataset, self.output_dir,
            model=self.dataset.model,
        )

        # Published standard errors come from the ensemble when one ran;
        # `uncertainty_source` travels with them so a downstream reader
        # never has to guess which estimator a bare SE came from.
        standard_errors = (
            ens_result.published_standard_errors() if ens_result is not None
            else unc.standard_errors
        )
        uncertainty_source = (
            ens_result.uncertainty_source if ens_result is not None
            else "jacobian"
        )

        return {
            "training_result": fit_result,
            "fit_ensemble": ens_result,
            "uncertainty": {
                "standard_errors": standard_errors,
                "analytic_standard_errors": unc.standard_errors,
                "uncertainty_source": uncertainty_source,
                "covariance_matrix": unc.covariance_matrix,
                "correlation_matrix": unc.correlation_matrix,
                "residual_variance": unc.residual_variance,
                "identifiability_flags": unc.identifiability_flags,
                "identifiability_flag_m": unc.identifiability_flag_m,
            },
            "assessment": {
                "per_test": diag.per_test,
                "summary": diag.summary,
                "dqv_metrics": diag.dqv_metrics,
                "validation_per_test": diag.validation_per_test,
                "validation_summary": diag.validation_summary,
            },
            "output_dir": self.output_dir,
            "stopped_early": False,
        }

    def _ensemble_progress(self, completed: int, total: int) -> None:
        """Report member progress and honour a stop request.

        Reuses ``seed_started`` rather than adding a signal: Page 3
        already renders it as "N of M", and a bootstrap member is the
        closest thing the fit branch has to a seed.

        Raising is how :func:`run_fit_ensemble` is cancelled — it has no
        ``stop_event`` parameter because the per-member fits are
        seconds-scale scipy calls with no interruptible inner loop, so
        the callback boundary is the only place a stop can land.  The
        exception propagates out of the runner and is caught by
        :meth:`run`, which reports it like any other failure.
        """
        self.seed_started.emit(completed, total)
        if self.stop_requested.is_set():
            raise RuntimeError(
                f"Ensemble cancelled by the user after {completed} of "
                f"{total} members."
            )

    def _run_single(self, device: str) -> dict[str, Any]:
        """Run a single-seed training + assessment + uncertainty + surfaces.

        Thin delegate since 2026-08-10 — the body moved to
        :func:`run_single_calibration` so the seed campaign's worker
        loops the identical pipeline per member.
        """
        self.seed_started.emit(1, 1)
        return run_single_calibration(
            self.dataset, self.training_config, self.output_dir, device,
            stop_event=self.stop_requested,
            on_csv_path=lambda p: setattr(self, "active_csv_path", p),
        )

    def _run_continued(self, device: str) -> dict[str, Any]:
        """Warm-start a single-seed continuation from ``_parent_checkpoint_path``.

        Mirrors :meth:`_run_single` end-to-end but instantiates the
        trainer via :meth:`PINNTrainer.from_checkpoint` so the
        network + JC layer + both optimizers + EMA + RNG state +
        per-epoch ``_history`` all carry over from the parent run.
        The continued ``train()`` call resumes the curriculum at the
        cumulative epoch position captured in the checkpoint.

        The user is expected to bump ``cfg.max_epochs`` on the
        restored trainer before this method runs (Page 3's continue
        banner explains the why); otherwise ``train()`` returns
        immediately because ``_start_epoch == cfg.max_epochs``.
        Assessment, uncertainty, and surfaces all re-run on the
        continued trainer's final state so the wizard's downstream
        pages see fresh artefacts.

        Continue is single-seed only by design — ensemble continue
        would require per-seed checkpoint paths and an ensemble-shaped
        from_checkpoint factory; deferred until needed.
        """
        from dynamat.models.calibration.pinn import (
            HessianUncertainty, PINNTrainer, ModelAssessor, SurfaceGenerator,
            build_cluster_inputs,
        )
        import torch

        self.seed_started.emit(1, 1)

        # ``output_dir`` must go in up front, not be patched on afterwards.
        # PINNTrainer.__init__ builds a TrainingLogger immediately and that
        # opens its four CSVs with mode "w", so a trainer constructed
        # against the checkpoint's own folder truncates the PARENT run's
        # logs/ before any redirect can run.  Continuing from
        # JCPINN_SS316_005 did exactly that — all four of its logs came
        # back as bare headers (recovered from LFS; data repo 1bf2f42).
        # The redirect that used to sit here was the bug: it pointed the
        # logger at the right place one construction too late.
        trainer = PINNTrainer.from_checkpoint(
            self._parent_checkpoint_path, self.dataset,
            output_dir=self.output_dir,
            device=device, stop_event=self.stop_requested,
            model=self.dataset.model,
        )
        # Honour the page's max_epochs bump.  The form-bound training
        # config still carries the user's edited value, so overlay it
        # onto the restored trainer's cfg before training resumes.
        if self.training_config is not None and hasattr(self.training_config, "max_epochs"):
            trainer.cfg.max_epochs = self.training_config.max_epochs
        self.active_csv_path = trainer.logger.logs_dir / "epoch_metrics.csv"
        training_result = trainer.train()

        if self.stop_requested.is_set():
            return {
                "training_result": training_result,
                "assessment": None,
                "uncertainty": None,
                "output_dir": self.output_dir,
                "stopped_early": True,
            }

        E_mpa: float | None = getattr(self.dataset, "elastic_modulus", None)

        # Resolve the deliverable ONCE, then assess / quantify / surface
        # against it.  Every artifact below describes this network, so a
        # run folder cannot end up half best_clean and half final.
        network, layer, derived_stage, derived_epoch = _resolve_deliverable(
            training_result, self.dataset, self.output_dir, device,
        )
        _adopt_deliverable(training_result, network, layer)

        assessor = ModelAssessor(
            network, layer,
            self.dataset, self.output_dir, device,
            elastic_modulus=E_mpa,
        )
        assessment = assessor.assess()

        hessian = HessianUncertainty(layer, device)
        eps_all, edot_all, Tstar_all, sigma_all, cluster_all = build_cluster_inputs(
            self.dataset, device,
        )

        uncertainty = hessian.compute(
            eps_all, edot_all, Tstar_all, sigma_all,
            sigmoid_corridor=getattr(trainer.cfg, "sigmoid_corridor", None),
            cluster_ids=cluster_all,
        )

        _generate_surfaces_safe(
            network, layer, self.dataset, self.output_dir, device, E_mpa,
            derived_stage, derived_epoch,
        )

        return {
            "training_result": training_result,
            "assessment": assessment,
            "uncertainty": uncertainty,
            "output_dir": self.output_dir,
            "derived_stage": derived_stage,
            "stopped_early": False,
        }

