"""Background worker for parallel per-rate forward-prediction ODE solves.

Role
----
Wraps the per-strain-rate :func:`constitutive_predict` ODE solve loop
on Page 10 (Forward Predictions) so the wizard stays responsive
during the multi-rate sweep that emits the MAT_224 load-curve table.
Previously the page ran each solve sequentially on the GUI thread
and pumped :func:`QApplication.processEvents` between rates — works,
but freezes the wizard for the duration of each individual solve
and never speeds the overall sweep up.

The worker is a :class:`QThread`, which is what keeps the wizard
responsive — that is the fix this class exists for.

It still owns a :class:`concurrent.futures.ThreadPoolExecutor`, but
it runs **one worker by default**.  The original premise was that
torch and ``scipy.integrate.solve_ivp`` release the GIL during heavy
work, so fanning out would parallelise across rates.  The work turns
out not to be heavy: the ODE right-hand side is a *single-point* NN
query, small enough that Python-level dispatch dominates and the GIL
is held throughout.  Measured on an 8-rate sweep, fanning out made it
**worse** — 4.9 s serial against 16.2 s across 8 threads, and pinning
torch to a single intra-op thread did not change that.

Real parallelism here would need either processes (paying the
pickling cost on a live ``nn.Module``) or integrating several rates
as one batched ODE system; see the solver module's notes.

Cancellation
------------
The page passes a :class:`threading.Event` (or the worker creates one
internally).  Setting it short-circuits the ``as_completed`` loop;
in-flight solves complete naturally — scipy's ``solve_ivp`` doesn't
support cooperative interruption inside its C kernel, and aborting
mid-solve would leak a partially-stepped trajectory.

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


class ForwardPredictionsWorker(QThread):
    """Run per-rate :func:`constitutive_predict` solves in parallel.

    Parameters
    ----------
    network : torch.nn.Module
        Trained constitutive network in ``eval()`` mode.  Shared
        across worker threads; safe because every forward call is
        under :func:`torch.no_grad` and never mutates parameters.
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
        Thread-pool size.  ``None`` (default) means 1 — these solves
        hold the GIL, so fanning them out costs rather than saves; see
        the note in :meth:`_solve_all`.  Raise it only if the work
        changes shape.
    parent : QObject or None, optional
        Standard Qt parent.

    Signals
    -------
    finished_ok : pyqtSignal[dict]
        Emitted with ``{rate: PredictionBundle}`` on completion.
        Empty dict if every rate failed or the worker was cancelled
        before any solve completed.
    finished_error : pyqtSignal[str]
        Formatted traceback on any unhandled exception escaping the
        worker (per-solve failures don't escape — they're caught,
        logged, and the rate is dropped from the result dict).
    progress : pyqtSignal[int, int]
        ``(completed, total)`` after each solve finishes (or fails).
        Lets the page drive a progress bar without ``processEvents``
        pumps on the GUI thread.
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
        self._network = network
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

        Sets the worker's internal :class:`threading.Event` so the
        ``as_completed`` loop breaks at its next iteration.  In-flight
        solves complete naturally — we never abandon a partial
        trajectory.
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
        """Submit every rate to a thread pool and collect predictions."""
        import os
        from concurrent.futures import ThreadPoolExecutor, as_completed
        from dynamat.models.calibration.pinn.forward.solver import constitutive_predict

        n = len(self._rates)
        if n == 0:
            self.progress.emit(0, 0)
            return {}

        # Serial by default.  The premise behind fanning these out was
        # that torch and scipy release the GIL during heavy work, but the
        # work here is not heavy: the ODE right-hand side is a
        # single-point NN query, and at that size the Python-level
        # dispatch dominates and holds the GIL throughout.  Fanning out
        # therefore only adds contention — measured on an 8-rate sweep,
        # 4.9 s serial against 16.2 s across 8 threads, unchanged by
        # pinning torch to one intra-op thread.  Responsiveness comes
        # from this being a QThread, not from the pool.
        #
        # The knob stays so a caller can fan out if the shape of the work
        # changes (batched rates, or a move to processes).
        max_workers = self._max_workers
        if max_workers is None:
            max_workers = 1

        def _solve_one(rate: int) -> tuple[int, Any]:
            t_end = self._target_strain / rate
            pred = constitutive_predict(
                network=self._network,
                strain_rate_profile=float(rate),
                material=self._material,
                t_span=(0.0, t_end),
                T0=self._T0,
                n_eval=self._n_eval,
                device=self._device,
            )
            return rate, pred

        results: dict[int, Any] = {}
        completed = 0
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = {ex.submit(_solve_one, r): r for r in self._rates}
            for fut in as_completed(futures):
                if self._cancel.is_set():
                    # Cancel any not-yet-started solves.  In-flight ones
                    # still complete (we can't preempt scipy's solve_ivp
                    # mid-step), so the running futures are left to
                    # finish on their own — their results just go
                    # unused.
                    for pending in futures:
                        if not pending.done():
                            pending.cancel()
                    break
                rate = futures[fut]
                try:
                    _rate, pred = fut.result()
                    results[rate] = pred
                except Exception as exc:
                    logger.warning(
                        "Forward solve failed at %s/s: %s", rate, exc,
                    )
                completed += 1
                self.progress.emit(completed, n)

        elapsed = time.perf_counter() - t0
        logger.info(
            "ForwardPredictionsWorker: solved %d/%d rates in %.2fs "
            "(max_workers=%d, device=%s)",
            len(results), n, elapsed, max_workers, self._device,
        )
        return results
