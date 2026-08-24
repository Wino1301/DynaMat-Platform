"""Shared plumbing for the two per-run diagnostic pages.

Role
----
Pages 8 (Branch Decomposition) and 15 (Trajectory Probes) evaluate the
*same* thing — one chosen checkpoint of the active model — against the
*same* envelope: the strain / rate / T\\* ranges the data actually
covers.  This module is the single source of truth for both, so the
two pages cannot drift on which checkpoint they loaded or which range
they swept.

The evaluation envelope matters more than it looks.  Sweeping a branch
over the network's *normalization box* reports extrapolation, not
behaviour: the trainer builds the box from the full trace, so its rate
axis reaches down to 1 /s where no test lives, and the same run 013
checkpoint reads ×21838 over the box against ×1.134 over the data range
(``docs/SS316_PINN_CAMPAIGN.md`` §3).  :func:`evaluation_ranges`
therefore prefers the dataset's own ranges and labels the box fallback
explicitly so a plot read off a dataset-less session can never be
mistaken for a data-range measurement.

Ontology Terms
--------------
None read or written.  All inputs are in-memory wizard state plus
``.pt`` checkpoints on disk.

Related Modules
---------------
- :mod:`.branch_decomposition_page` / :mod:`.manifold_probes_page` —
  the two consumers.
- :mod:`.forward_predictions_page` — the checkpoint-combo idiom this
  module generalises; its sweep pins the choice on the activity TTL,
  which these diagnostic pages deliberately do not (they are
  read-only views, not export inputs).
- :mod:`dynamat.models.calibration.pinn.forward.checkpoint` —
  :func:`load_constitutive_model` does the reconstruction.
- :mod:`..state._run_folder_loader` — :func:`resolve_run_artefact`
  handles the prefixed / bare checkpoint naming.

Public API
----------
- :data:`CHECKPOINT_CHOICES`
- :class:`EvaluationRanges`
- :func:`resolve_artefact_dir`
- :func:`load_checkpoint`
- :func:`evaluation_ranges`
- :func:`reference_test`
- :func:`tstar_along`
- :func:`test_mean_rate`
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from dynamat.ontology.query.calibration_experiment_loader import TestData

    from ..state.calibration_state import CalibrationState

logger = logging.getLogger(__name__)


#: (display label, checkpoint filename) offered by the diagnostic
#: pages.  ``final`` leads here — unlike the forward-sweep page, whose
#: default preserves its historical ``best_data`` behaviour — because a
#: diagnostic read defaults to the fully annealed network, and
#: ``best_data`` is the snapshot under suspicion (campaign §4.6).
CHECKPOINT_CHOICES: tuple[tuple[str, str], ...] = (
    ("Final (LR annealed)",           "checkpoint_final.pt"),
    ("Best data",                     "checkpoint_best_data.pt"),
    ("Best physics",                  "checkpoint_best_phys.pt"),
    ("Best clean (phase-3 monotone)", "checkpoint_best_clean.pt"),
    ("Phase 1 end (data only)",       "checkpoint_phase1_end.pt"),
    ("Phase 2 mid (ramp 50%)",        "checkpoint_phase2_mid.pt"),
    ("Phase 3 start (full weight)",   "checkpoint_phase3_start.pt"),
)

#: Label used when no dataset is loaded and the ranges fall back to
#: the network's normalization box.  Surfaced verbatim in the pages so
#: a box-swept ratio is never read as a data-range one.
BOX_SOURCE_LABEL = "box (no dataset loaded)"

#: Label used when the ranges come from the loaded dataset.
DATASET_SOURCE_LABEL = "dataset"

#: Rate (/s) the diagnostic trajectories fall back to when no dataset
#: is loaded — mid-envelope for an SHPB campaign, and the rate the
#: campaign's own decomposition used.
FALLBACK_RATE = 2000.0


@dataclass(frozen=True)
class EvaluationRanges:
    """Sweep envelope for the diagnostic pages, plus its provenance.

    Attributes
    ----------
    eps, rate, tstar : tuple of float
        ``(min, max)`` on each axis.
    source : str
        :data:`DATASET_SOURCE_LABEL` or :data:`BOX_SOURCE_LABEL`.
        Pages must show this: the two are not interchangeable.
    """

    eps: tuple[float, float]
    rate: tuple[float, float]
    tstar: tuple[float, float]
    source: str

    @property
    def from_dataset(self) -> bool:
        """``True`` when the ranges came from the loaded dataset."""
        return self.source == DATASET_SOURCE_LABEL


def resolve_artefact_dir(state: "CalibrationState") -> Path | None:
    """Artefact directory of the model the wizard currently has selected.

    Parameters
    ----------
    state : CalibrationState
        Shared wizard state.

    Returns
    -------
    pathlib.Path or None
        Single-seed runs resolve to ``state.output_dir``; ensemble runs
        to the active seed's ``output_dir`` (the median seed when the
        Ensemble row is selected, per
        :meth:`CalibrationState.active_seed_index`).  ``None`` when
        nothing is resolvable.
    """
    if not state.is_ensemble():
        return Path(state.output_dir) if state.output_dir else None
    result = state.training_result
    if result is None:
        return None
    seed_idx = state.active_seed_index()
    if seed_idx is None:
        return None
    try:
        seed_dir = result.seed_results[seed_idx].output_dir
    except (IndexError, AttributeError):
        return None
    return Path(seed_dir) if seed_dir else None


def load_checkpoint(
    state: "CalibrationState", artefact_dir: Path, filename: str,
) -> tuple[Any, Any]:
    """Reconstruct ``(network, analytic_layer)`` from one checkpoint.

    Parameters
    ----------
    state : CalibrationState
        Supplies ``state.model`` / ``state.model_context()`` so a
        Zerilli-Armstrong run reconstructs its own parameter layer
        instead of failing against a 5-parameter Johnson-Cook default.
    artefact_dir : pathlib.Path
        Run folder holding the ``.pt`` files.
    filename : str
        Unprefixed checkpoint name from :data:`CHECKPOINT_CHOICES`.

    Returns
    -------
    tuple or None
        ``(SeparableNetwork, ParameterLayer)`` in eval mode on CPU, or
        ``None`` when the file is absent or fails to load (logged).
    """
    from ..state._run_folder_loader import resolve_run_artefact

    path = resolve_run_artefact(Path(artefact_dir), filename)
    if path is None:
        return None
    try:
        from dynamat.models.calibration.pinn.forward.checkpoint import (
            load_constitutive_model,
        )
        return load_constitutive_model(
            path, device="cpu",
            model=state.model, ctx=state.model_context(),
        )
    except Exception as e:
        logger.warning("Checkpoint %s failed to load: %s", path, e)
        return None


def evaluation_ranges(
    state: "CalibrationState", network: Any,
) -> EvaluationRanges:
    """Data-range sweep envelope, falling back to the normalization box.

    Parameters
    ----------
    state : CalibrationState
        Read for ``state.dataset``; its ``strain_range`` /
        ``strain_rate_range`` / ``T_star_range`` are computed from the
        loading-window data of every included test, which is exactly
        the envelope a branch sweep should report over.
    network : SeparableNetwork
        Fallback source — :meth:`SeparableNetwork.get_normalization`
        returns the training box, whose rate axis extends far below any
        test.  Used only when no dataset is loaded, and labelled as
        such.

    Returns
    -------
    EvaluationRanges
        With ``source`` naming which of the two it came from.
    """
    dataset = getattr(state, "dataset", None)
    if dataset is not None:
        eps = getattr(dataset, "strain_range", None)
        rate = getattr(dataset, "strain_rate_range", None)
        tstar = getattr(dataset, "T_star_range", None)
        if eps and rate and tstar:
            return EvaluationRanges(
                eps=(float(eps[0]), float(eps[1])),
                rate=(float(rate[0]), float(rate[1])),
                tstar=(float(tstar[0]), float(tstar[1])),
                source=DATASET_SOURCE_LABEL,
            )
    eps_box, rate_box, tstar_box = network.get_normalization()
    return EvaluationRanges(
        eps=(float(eps_box[0]), float(eps_box[1])),
        rate=(float(rate_box[0]), float(rate_box[1])),
        tstar=(float(tstar_box[0]), float(tstar_box[1])),
        source=BOX_SOURCE_LABEL,
    )


def test_mean_rate(test: "TestData") -> float | None:
    """Mean strain rate over a test's loading window, ``None`` if empty."""
    mask = getattr(test, "w_point", None)
    if mask is None:
        return None
    inside = np.asarray(mask) > 0
    if not inside.any():
        return None
    return float(np.mean(np.abs(np.asarray(test.strain_rate)[inside])))


def reference_test(state: "CalibrationState") -> "TestData | None":
    """Test whose mean rate is closest to the cohort median.

    The hardening and on-manifold probes have to walk a *real*
    trajectory: on this dataset T\\* is over 99% explained by strain
    alone (campaign §4.5), so evaluating at an invented T\\* reports a
    surface the network never saw.  The median-rate test is the least
    atypical trajectory available.

    Parameters
    ----------
    state : CalibrationState
        Read for ``state.dataset.tests``.

    Returns
    -------
    tuple or None
        ``(test, mean_rate)``, or ``None`` when no test has a
        loading window.
    """
    dataset = getattr(state, "dataset", None)
    if dataset is None or not getattr(dataset, "tests", None):
        return None
    rated = [
        (test, rate)
        for test, rate in ((t, test_mean_rate(t)) for t in dataset.tests)
        if rate is not None
    ]
    if not rated:
        return None
    median = float(np.median([rate for _, rate in rated]))
    return min(rated, key=lambda pair: abs(pair[1] - median))


def tstar_along(test: "TestData", strains: npt.ArrayLike) -> np.ndarray:
    """Interpolate a test's homologous temperature onto ``strains``.

    Parameters
    ----------
    test : TestData
        Source trajectory.  Only its loading-window points are used —
        the pre-window ramp carries a T\\* that never entered training.
    strains : array_like
        Strain values to evaluate at.

    Returns
    -------
    numpy.ndarray
        ``T*`` at each requested strain, clamped to the test's own
        range outside it (``numpy.interp`` semantics).
    """
    target = np.asarray(strains, dtype=np.float64).ravel()
    eps = np.asarray(test.strain, dtype=np.float64)
    tstar = np.asarray(test.T_star, dtype=np.float64)
    mask = getattr(test, "w_point", None)
    if mask is not None:
        inside = np.asarray(mask) > 0
        if inside.any():
            eps, tstar = eps[inside], tstar[inside]
    order = np.argsort(eps)
    return np.interp(target, eps[order], tstar[order])
