"""Background worker for the multi-rate forward-prediction ODE sweep.

Role
----
Runs the Page 10 (Forward Predictions) strain-rate sweep that feeds
the MAT_224 load-curve table, off the GUI thread.  The worker is a
:class:`QThread` — that is what keeps the wizard responsive, and it
replaced an in-thread loop that pumped
:func:`QApplication.processEvents` between rates.

How the sweep is executed
-------------------------
Via :func:`constitutive_predict_multi`, which integrates **every rate
as one stacked ODE system** over a normalised time, so each RHS
evaluation is a single batched NN query instead of one query per
rate.  Measured on an 8-rate sweep: 4.2 s per-rate against 0.62 s
fused (6.7x), with the fused trajectory *closer* to a tight-tolerance
reference than the per-rate one.

Two earlier approaches are recorded here because both look plausible
and neither works:

- **Threads.** The premise was that torch and ``solve_ivp`` release
  the GIL during heavy work.  The work is not heavy — a single-point
  NN query is small enough that Python-level dispatch dominates and
  holds the GIL throughout — so fanning out only added contention:
  4.9 s serial against 16.2 s over 8 threads, unchanged by pinning
  torch to one intra-op thread.
- **Processes.** Would sidestep the GIL, but pays pickling on a live
  ``nn.Module`` per rate, and the fused solve already removes the
  work that parallelism was meant to divide.

``max_workers`` is retained only as a no-op compatibility knob; see
its parameter note.

Cancellation
------------
The page's Cancel button calls :meth:`cancel`, setting a
:class:`threading.Event`.  The worker passes a progress callback into
the solver, so cancellation is checked *inside* the integration and
raises straight out of ``solve_ivp`` — the fused sweep aborts
mid-solve and discards its partial trajectory.  This is finer-grained
than the pool it replaced, which could only stop between rates and
had to let in-flight solves run to completion.

Ontology Terms
--------------
None directly — the worker is pure model evaluation.  The
``dyn:hasForwardEvalPoints`` metadata pin on
``state.calibration_config_form_data`` is set by the page before
launching the worker.

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn.forward.solver` — the underlying
  :func:`constitutive_predict` entry point.
- :mod:`..pages.forward_predictions_page` — the consumer.

Public API
----------
- :class:`ForwardPredictionsWorker`
"""

from __future__ import annotations

import logging
import threading
import time
import traceback
from typing import Any

from PyQt6.QtCore import QThread, pyqtSignal

logger = logging.getLogger(__name__)


class _SweepCancelled(Exception):
    """Raised out of the solver's progress callback to abort the solve.

    Internal control flow only — never escapes :meth:`_sweep`.
    """


class ForwardPredictionsWorker(QThread):
    """Run the multi-rate sweep as one fused ODE solve, off the GUI thread.

    Parameters
    ----------
    network : torch.nn.Module or Sequence[torch.nn.Module]
        Trained constitutive network(s) in ``eval()`` mode.  Every
        forward call is under :func:`torch.no_grad` and never mutates
        parameters.  A sequence triggers the **ensemble-aggregated**
        sweep: the fused solve runs once per network (identical
        rates / spans / eval grid, so the per-rate strain axes align
        exactly), and each rate's emitted bundle carries the
        pointwise *median* stress and ``T*`` across networks plus the
        pointwise stress IQR on
        :attr:`ConstitutivePredictionResult.stress_iqr` — the same
        Mode 2 aggregation rule :class:`EnsemblePredictor` uses, so
        the exported table is genuinely the ensemble rather than one
        representative seed.
    material : MaterialProperties
        Material dataclass forwarded into every solve.
    rates : list[int]
        Strain rates (1/s) to sweep.  One ODE solve per rate.
    target_strain : float
        Terminal strain — drives the per-rate ``t_end = target_strain
        / rate``.
    T0 : float
        Initial temperature (K).
    n_eval : int
        Solver output sample count.
    device : str
        Torch device string for the network's forward pass.
    max_workers : int or None, optional
        **Ignored** — retained so existing call sites keep working.
        There is no pool any more: the rates are one ODE system, so
        there is nothing left to fan out.  See the module docstring
        for why threads and processes were both dead ends.
    parent : QObject or None, optional
        Standard Qt parent.

    Signals
    -------
    finished_ok : pyqtSignal[dict]
        Emitted with ``{rate: PredictionBundle}`` on completion.
        Empty dict if the worker was cancelled mid-solve.
    finished_error : pyqtSignal[str]
        Formatted traceback on any unhandled exception escaping the
        worker.  Note that a fused solve is all-or-nothing per
        *exception*; a merely non-converging solve does not raise —
        the solver falls back to per-rate solves so the rates that do
        integrate still arrive.
    progress : pyqtSignal[int, int]
        ``(completed, total)`` as the fused solve advances, where
        ``completed`` is the integration fraction scaled to the rate
        count.  It is a smooth fraction of one solve rather than a
        count of finished rates — the bar therefore advances steadily
        instead of in ``total`` jumps.
    """

    finished_ok = pyqtSignal(dict)
    finished_error = pyqtSignal(str)
    progress = pyqtSignal(int, int)

    def __init__(
        self,
        network: Any,
        material: Any,
        rates: list[int],
        target_strain: float,
        T0: float,
        n_eval: int,
        device: str,
        max_workers: int | None = None,
        parent: Any = None,
    ) -> None:
        super().__init__(parent)
        # Normalise to a network list: a bare module is a 1-element
        # sweep; a sequence is the ensemble-aggregated sweep.
        if isinstance(network, (list, tuple)):
            self._networks = list(network)
        else:
            self._networks = [network]
        self._material = material
        self._rates = list(rates)
        self._target_strain = float(target_strain)
        self._T0 = float(T0)
        self._n_eval = int(n_eval)
        self._device = device
        self._max_workers = max_workers
        self._cancel = threading.Event()

    def cancel(self) -> None:
        """Request cooperative cancellation.

        Sets the worker's internal :class:`threading.Event`, which the
        solver's progress callback checks on its way through the
        integration.  The solve aborts at the next percent boundary and
        its partial trajectory is discarded — the sweep is one solve,
        so there is no meaningful partial result to keep.
        """
        self._cancel.set()

    def run(self) -> None:
        """Thread entry point — dispatches the pool and emits results."""
        try:
            results = self._sweep()
            self.finished_ok.emit(results)
        except Exception:
            msg = traceback.format_exc()
            logger.error("ForwardPredictionsWorker failed: %s", msg)
            self.finished_error.emit(msg)

    def _sweep(self) -> dict[int, Any]:
        """Integrate every rate as one fused ODE system, per network.

        Single network: the historical behaviour, unchanged.  Multiple
        networks (ensemble): the fused solve repeats per network and
        the per-rate bundles are pointwise-median'd across networks
        (stress + ``T*``), with the stress IQR attached — every
        network integrates over the same eval grid, so the arrays
        align index-for-index.
        """
        from dynamat.models.calibration.pinn.forward.solver import (
            constitutive_predict_multi,
        )

        n = len(self._rates)
        n_nets = len(self._networks)
        if n == 0 or n_nets == 0:
            self.progress.emit(0, 0)
            return {}
        total = n * n_nets

        rates = [float(r) for r in self._rates]
        t_spans = [(0.0, self._target_strain / r) for r in rates]

        t0 = time.perf_counter()
        per_network: list[list[Any]] = []
        for net_idx, network in enumerate(self._networks):

            def _tick(tau: float, _base: int = net_idx * n) -> None:
                if self._cancel.is_set():
                    raise _SweepCancelled
                self.progress.emit(
                    min(_base + int(tau * n), total), total,
                )

            try:
                preds = constitutive_predict_multi(
                    network=network,
                    strain_rate_profiles=rates,
                    material=self._material,
                    t_spans=t_spans,
                    T0=self._T0,
                    n_eval=self._n_eval,
                    device=self._device,
                    progress_cb=_tick,
                )
            except _SweepCancelled:
                logger.info("ForwardPredictionsWorker: cancelled mid-solve")
                return {}
            per_network.append(preds)

        results = {
            int(r): self._aggregate_rate([p[k] for p in per_network])
            for k, r in enumerate(self._rates)
        }
        self.progress.emit(total, total)

        elapsed = time.perf_counter() - t0
        logger.info(
            "ForwardPredictionsWorker: solved %d rates x %d network(s) "
            "in %.2fs (fused, device=%s)",
            n, n_nets, elapsed, self._device,
        )
        return results

    @staticmethod
    def _aggregate_rate(bundles: list[Any]) -> Any:
        """Pointwise-median one rate's bundles across networks.

        A single bundle passes through untouched (``stress_iqr`` stays
        ``None``, preserving the single-network contract).  For N > 1
        the median bundle reuses the first network's time / strain /
        strain-rate axes — identical across networks by construction —
        and takes the pointwise median of stress and ``T*`` plus the
        pointwise stress IQR.  ``solve_status`` is the worst across
        networks so a fallback solve stays visible.
        """
        if len(bundles) == 1:
            return bundles[0]

        import numpy as np

        from dynamat.models.calibration.pinn.forward.solver import (
            ConstitutivePredictionResult,
        )

        stress = np.stack([b.stress for b in bundles])
        t_star = np.stack([b.T_star for b in bundles])
        return ConstitutivePredictionResult(
            time=bundles[0].time,
            strain=bundles[0].strain,
            strain_rate=bundles[0].strain_rate,
            stress=np.median(stress, axis=0),
            T_star=np.median(t_star, axis=0),
            t_end=bundles[0].t_end,
            solve_status=max(b.solve_status for b in bundles),
            n_evaluations=sum(b.n_evaluations for b in bundles),
            stress_iqr=(
                np.percentile(stress, 75, axis=0)
                - np.percentile(stress, 25, axis=0)
            ),
        )
