"""Snapshot re-derivation: rebuild the assessment bundle from any checkpoint.

Role
----
The training worker derives the parameter card's head values,
Hessian uncertainty, per-test assessment, and OOD surface CSVs from
the *final-epoch* network — but the deliverable checkpoint is a
user-selected stage (``dyn:hasForwardCheckpoint``), which since the
``best_clean`` latch is routinely *not* the final epoch.  Runs
JCPINN_SS316_058/059 shipped exactly that split: a ``best_clean``
tabulated surrogate beside a parameter card whose head described the
final epoch (C 0.0202 on the card vs 0.0252 in the exported
network).

:func:`rederive_snapshot` closes the gap.  Given a run folder, a
stage tag, and the run's dataset + config, it loads
``checkpoint_<stage>.pt`` and re-runs the same three assessors the
training worker runs at final — :class:`ModelAssessor`,
:class:`HessianUncertainty`, :class:`SurfaceGenerator` — so every
derived artefact (head params, SE, identifiability, assessment CSVs,
surface CSVs) describes the *selected* network.  The CSV writers
overwrite in place: after a re-derivation the run folder describes
one network, the snapshot.

Because it needs only the run folder + a reloaded dataset, this is
also the retrofit path for runs trained before the export-snapshot
selector existed (load the run in the wizard, pick the stage,
rebuild, re-export).

Ontology Terms
--------------
None directly read or written.  The GUI export page records the
chosen stage as ``dyn:hasExportSnapshot`` on the CalibrationConfig
BNode; this module only produces the numbers the card writers emit.

Related Modules
---------------
- :mod:`.model_assessor` / :mod:`.uncertainty` / :mod:`.surfaces` —
  the three assessors re-run here, identical call shapes to
  ``training_worker._run_single``.
- :mod:`dynamat.models.calibration.pinn.forward.checkpoint` —
  :func:`load_constitutive_model` reconstructs the network + head
  from the stage checkpoint.
- :mod:`.run_battery` — :func:`resolve_run_file` locates run
  artefacts that may carry the run-name prefix.
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration.workers.snapshot_rebuild_worker`
  — GUI worker that calls :func:`rederive_snapshot` off-thread and
  folds the bundle back into ``CalibrationState``.

Public API
----------
- :data:`SNAPSHOT_STAGES`
- :func:`available_snapshot_stages`
- :class:`SnapshotBundle`
- :func:`rederive_snapshot`
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .run_battery import resolve_run_file

if TYPE_CHECKING:  # pragma: no cover - typing only
    from dynamat.models.constitutive import ConstitutiveModel, ModelContext
    from dynamat.ontology.query.calibration_experiment_loader import (
        CalibrationDataset,
    )
    from ..core.config import TrainingConfig
    from ..core.network import SeparableNetwork
    from ..core.parameter_layer import ParameterLayer
    from .model_assessor import AssessmentResult
    from .uncertainty import UncertaintyResult

logger = logging.getLogger(__name__)

#: Stage tags a run may have checkpoints for, in the order the GUI
#: presents them.  Mirrors the SHACL ``sh:in`` list on
#: ``dyn:hasForwardCheckpoint`` / ``dyn:hasExportSnapshot`` — extend
#: all three together.
SNAPSHOT_STAGES: tuple[str, ...] = (
    "final", "best_clean", "best_data", "best_phys",
    "phase1_end", "phase2_mid", "phase3_start",
)


def available_snapshot_stages(run_dir: Path | str) -> list[str]:
    """Stage tags whose ``checkpoint_<stage>.pt`` exists in ``run_dir``.

    Order follows :data:`SNAPSHOT_STAGES`.  Runs trained before the
    ``best_clean`` latch (< 2026-08-05) simply lack that file and the
    stage is omitted — no sentinel needed.
    """
    run_dir = Path(run_dir)
    return [
        stage for stage in SNAPSHOT_STAGES
        if resolve_run_file(run_dir, f"checkpoint_{stage}.pt") is not None
    ]


@dataclass
class SnapshotBundle:
    """Everything re-derived from one stage checkpoint.

    Field shapes mirror what ``training_worker._run_single`` puts on
    the wizard state at the end of a fresh run, so a GUI consumer can
    substitute them one-for-one: ``network`` / ``parameter_layer`` /
    ``jc_params`` / ``sigmoid_values`` patch the
    :class:`TrainingResult`, ``assessment`` / ``uncertainty`` replace
    ``state.assessment`` / ``state.uncertainty`` wholesale.

    Attributes
    ----------
    stage : str
        The stage tag this bundle was derived from.
    epoch : int
        Training epoch stored in the checkpoint payload.
    network : SeparableNetwork
        Reconstructed network in eval mode.
    parameter_layer : ParameterLayer
        Reconstructed constitutive head in eval mode.
    jc_params : dict[str, float]
        Bounded head values read from the reconstructed layer
        (authoritative — the payload's ``jc_params`` are a
        convenience copy and agree to float32 precision).
    sigmoid_values : dict[str, float]
        ``sigmoid(δ)`` values from the checkpoint payload, for the
        bound-corridor health check.
    assessment : AssessmentResult
        Per-test + aggregate fit metrics of the snapshot network.
    uncertainty : UncertaintyResult
        Hessian standard errors + identifiability at the snapshot
        head.
    """

    stage: str
    epoch: int
    network: "SeparableNetwork"
    parameter_layer: "ParameterLayer"
    jc_params: dict[str, float]
    sigmoid_values: dict[str, float] = field(default_factory=dict)
    assessment: "AssessmentResult | None" = None
    uncertainty: "UncertaintyResult | None" = None


def rederive_snapshot(
    run_dir: Path | str,
    stage: str,
    dataset: "CalibrationDataset",
    config: "TrainingConfig | None" = None,
    device: str = "cpu",
    model: "ConstitutiveModel | None" = None,
    ctx: "ModelContext | None" = None,
    write_surfaces: bool = True,
    tstar_ref: float | None = None,
) -> SnapshotBundle:
    """Re-derive head + uncertainty + assessment + surfaces from a stage.

    Runs the exact assessor sequence of a fresh training run
    (``training_worker._run_single``) against the ``<stage>``
    checkpoint instead of the final-epoch in-memory network, writing
    ``assessment/`` and ``surfaces/`` CSVs into ``run_dir`` in place.

    Parameters
    ----------
    run_dir : pathlib.Path or str
        Run folder holding ``[<run_name>_]checkpoint_<stage>.pt``.
    stage : str
        One of :data:`SNAPSHOT_STAGES`.
    dataset : CalibrationDataset
        The run's dataset, reloaded with the run's own window
        settings (the Load workflow restores these).  Supplies the
        assessment data, the Hessian's windowed tensors, and
        ``elastic_modulus`` for the σ cap.
    config : TrainingConfig or None, default None
        Architecture fallback for checkpoints predating the
        self-describing payload, and the ``sigmoid_corridor`` source
        for the ``prior_dominated`` identifiability flag.
    device : str, default "cpu"
        Torch device for reconstruction and assessment.
    model : ConstitutiveModel or None, default None
        Constitutive model of the run; ``None`` falls back to
        ``dataset.model`` (Johnson-Cook when absent there too).
    ctx : ModelContext or None, default None
        Scalar context forwarded to :func:`load_constitutive_model`.
    write_surfaces : bool, default True
        Regenerate the four OOD surface CSVs.  The OOD page's
        preview path disables this and generates into its own cache
        directory instead.
    tstar_ref : float or None, default None
        Constant homologous temperature the σ-vs-ε / σ-vs-ε̇ /
        sensitivity CSVs are sliced at.  When given, the surfaces are
        generated over the dataset's own (ε, rate) envelope at this
        reference — the ``dyn:hasSurfaceTstarRef`` the export
        records.  ``None`` keeps :meth:`SurfaceGenerator.generate_all`
        defaults (dataset-blind box, T*_ref 0.15) for backward
        compatibility with pre-control artefacts.

    Returns
    -------
    SnapshotBundle
        See the dataclass docstring for the field contract.

    Raises
    ------
    FileNotFoundError
        No ``checkpoint_<stage>.pt`` in ``run_dir``.
    ValueError
        ``stage`` is not one of :data:`SNAPSHOT_STAGES`.
    """
    if stage not in SNAPSHOT_STAGES:
        raise ValueError(
            f"Unknown snapshot stage {stage!r}; expected one of "
            f"{SNAPSHOT_STAGES}."
        )
    run_dir = Path(run_dir)
    checkpoint_path = resolve_run_file(run_dir, f"checkpoint_{stage}.pt")
    if checkpoint_path is None:
        raise FileNotFoundError(
            f"No checkpoint_{stage}.pt in {run_dir} — cannot re-derive "
            f"the {stage!r} snapshot."
        )

    import torch

    from ..forward.checkpoint import load_constitutive_model
    from .model_assessor import ModelAssessor
    from .surfaces import SurfaceGenerator
    from .uncertainty import HessianUncertainty

    if model is None:
        model = getattr(dataset, "model", None)

    kwargs: dict[str, Any] = {}
    if model is not None:
        kwargs["model"] = model
    network, parameter_layer = load_constitutive_model(
        checkpoint_path, config=config, device=device, ctx=ctx, **kwargs,
    )
    payload = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False,
    )
    epoch = int(payload.get("epoch", 0))
    sigmoid_values = dict(payload.get("sigmoid_values") or {})
    jc_params = {
        name: float(value)
        for name, value in parameter_layer.get_params().items()
    }

    E_mpa: float | None = getattr(dataset, "elastic_modulus", None)

    # Assessment — same construction as training_worker._run_single;
    # writes assessment/ CSVs into run_dir, replacing the final-epoch
    # ones so the folder describes the snapshot.
    assessor = ModelAssessor(
        network, parameter_layer, dataset, run_dir, device,
        elastic_modulus=E_mpa,
    )
    assessment = assessor.assess()

    # Uncertainty over the loading-window points, tensors on the same
    # device as the parameter layer (mirrors the worker; omitting
    # device= crashes on CUDA runs).
    hessian = HessianUncertainty(parameter_layer, device)
    device_t = torch.device(device)
    eps_all, edot_all, tstar_all, sigma_all = [], [], [], []
    for test in dataset.tests:
        mask = test.w_point > 0
        eps_all.append(torch.tensor(
            test.strain[mask], dtype=torch.float32, device=device_t))
        edot_all.append(torch.tensor(
            test.strain_rate[mask], dtype=torch.float32, device=device_t))
        tstar_all.append(torch.tensor(
            test.T_star[mask], dtype=torch.float32, device=device_t))
        sigma_all.append(torch.tensor(
            test.stress[mask], dtype=torch.float32, device=device_t))
    uncertainty = hessian.compute(
        torch.cat(eps_all), torch.cat(edot_all),
        torch.cat(tstar_all), torch.cat(sigma_all),
        sigmoid_corridor=getattr(config, "sigmoid_corridor", None),
    )

    if write_surfaces:
        generator = SurfaceGenerator(
            network, parameter_layer, run_dir, device,
            elastic_modulus=E_mpa,
            support=(
                dataset.data_support()
                if hasattr(dataset, "data_support") else None
            ),
            stage=stage, epoch=epoch,
        )
        if tstar_ref is None:
            generator.generate_all()
        else:
            # Slice at the recorded T*_ref over the data envelope —
            # the generator's own defaults are dataset-blind (ε to
            # 0.5, rates 500-5000, T* box (0, 0.3) → ref 0.15).
            try:
                eps_lo, eps_hi = (
                    float(min(dataset.strain_range)),
                    float(max(dataset.strain_range)),
                )
                rates = [abs(float(v)) for v in dataset.strain_rate_range]
                ts_hi = float(max(dataset.T_star_range))
                generator.generate_all(
                    eps_range=(eps_lo, eps_hi),
                    edot_range=(min(rates), max(rates)),
                    Tstar_range=(0.0, max(ts_hi, tstar_ref)),
                    Tstar_ref=tstar_ref,
                )
            except (AttributeError, TypeError, ValueError):
                generator.generate_all(Tstar_ref=tstar_ref)

    logger.info(
        "Re-derived %s snapshot (epoch %d) for %s: %s",
        stage, epoch, run_dir.name,
        {k: round(v, 4) for k, v in jc_params.items()},
    )
    return SnapshotBundle(
        stage=stage,
        epoch=epoch,
        network=network,
        parameter_layer=parameter_layer,
        jc_params=jc_params,
        sigmoid_values=sigmoid_values,
        assessment=assessment,
        uncertainty=uncertainty,
    )
