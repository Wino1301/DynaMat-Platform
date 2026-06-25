"""Background worker for the Level-2 SHPB forward solver.

Role
----
Wraps :func:`dynamat.models.calibration.pinn.forward.solver.shpb_predict` so the
Forward Solver tab's wave-mechanics integration runs off the GUI thread.
The Level-2 solve simulates the full SHPB experiment (incident /
reflected / transmitted bar pulses via the stress-equilibrium ODE) and a
single Compute typically runs **two** solves — one planning
(:class:`StrikerPulse`) and one measured (:class:`MeasuredPulse`).  Each
solve issues ~10k NN queries inside scipy's adaptive-step RHS, so a
Compute can take 10-20 s on CPU — long enough that a synchronous
GUI-thread call would freeze the window.

The worker is a :class:`QThread` that runs the requested mode(s)
sequentially in its ``run`` method and emits the bundled results.  Two
sequential solves don't justify a thread pool (there's no fan-out to
parallelise); the win is simply keeping them off the GUI thread.

Cancellation
------------
Not supported mid-solve — scipy's ``solve_ivp`` runs an uninterruptible
C kernel and a Compute is at most two solves.  The widget disables the
Compute button for the worker's lifetime instead.

Ontology Terms
--------------
None — the worker is pure model evaluation over plain dataclasses.

Related Modules
---------------
- :mod:`dynamat.models.calibration.pinn.forward.solver` — the underlying
  :func:`shpb_predict` entry point.
- :mod:`.shpb_forward_widget` — the consumer.

Public API
----------
- :class:`SHPBForwardWorker`
"""

from __future__ import annotations

import logging
import time
import traceback
from typing import Any

from PyQt6.QtCore import QThread, pyqtSignal

logger = logging.getLogger(__name__)


class SHPBForwardWorker(QThread):
    """Run the planning + measured :func:`shpb_predict` solves off-thread.

    Exactly one of ``striker_pulse`` / ``measured_pulse`` may be
    ``None`` — the corresponding mode is then skipped.  At least one
    must be provided (the widget enforces this before constructing the
    worker).

    Parameters
    ----------
    network : torch.nn.Module
        Trained constitutive network in ``eval()`` mode.  Every forward
        call is under :func:`torch.no_grad`, so sharing it read-only
        across the worker boundary is safe.
    bar : BarConfig
        SHPB bar configuration (SI units).
    specimen : SpecimenGeometry
        Specimen height + cross-section (SI units).
    material : MaterialProperties
        Specimen thermal / physical properties.
    striker_pulse : StrikerPulse or None
        Planning-mode pulse.  ``None`` skips the planning solve.
    measured_pulse : MeasuredPulse or None
        Measured-mode incident pulse.  ``None`` skips the measured solve.
    pulse_duration : float or None
        ``2 L / c`` in seconds, passed to the measured solve so the
        integrator doesn't run through noisy unloading tails.  Ignored
        when ``measured_pulse`` is ``None``.
    n_eval : int
        Dense-output sample count handed to both solves.
    device : str
        Torch device string for the network's forward pass.
    parent : QObject or None, optional
        Standard Qt parent.

    Signals
    -------
    finished_ok : pyqtSignal[dict]
        Emitted with ``{'planning': SHPBPredictionResult,
        'measured': SHPBPredictionResult}`` — keys present only for
        the modes that ran and succeeded.  A mode whose solve raised is
        dropped from the dict (logged, not fatal) so the other mode's
        result still reaches the widget.
    finished_error : pyqtSignal[str]
        Formatted traceback when something outside the per-mode
        try/except escapes ``run``.
    """

    finished_ok = pyqtSignal(dict)
    finished_error = pyqtSignal(str)

    def __init__(
        self,
        network: Any,
        bar: Any,
        specimen: Any,
        material: Any,
        striker_pulse: Any,
        measured_pulse: Any,
        pulse_duration: float | None,
        n_eval: int,
        device: str,
        parent: Any = None,
    ) -> None:
        super().__init__(parent)
        self._network = network
        self._bar = bar
        self._specimen = specimen
        self._material = material
        self._striker_pulse = striker_pulse
        self._measured_pulse = measured_pulse
        self._pulse_duration = pulse_duration
        self._n_eval = int(n_eval)
        self._device = device

    def run(self) -> None:
        """Thread entry point — run each requested mode and emit results."""
        try:
            from dynamat.models.calibration.pinn.forward.solver import shpb_predict
        except Exception:
            msg = traceback.format_exc()
            logger.error("SHPBForwardWorker import failed: %s", msg)
            self.finished_error.emit(msg)
            return

        results: dict[str, Any] = {}
        t0 = time.perf_counter()

        if self._striker_pulse is not None:
            try:
                results["planning"] = shpb_predict(
                    network=self._network,
                    bar=self._bar,
                    specimen=self._specimen,
                    material=self._material,
                    striker_pulse=self._striker_pulse,
                    n_eval=self._n_eval,
                    device=self._device,
                )
            except Exception as exc:
                logger.warning("Planning shpb_predict failed: %s", exc)

        if self._measured_pulse is not None:
            try:
                results["measured"] = shpb_predict(
                    network=self._network,
                    bar=self._bar,
                    specimen=self._specimen,
                    material=self._material,
                    measured_pulse=self._measured_pulse,
                    pulse_duration=self._pulse_duration,
                    n_eval=self._n_eval,
                    device=self._device,
                )
            except Exception as exc:
                logger.warning("Measured shpb_predict failed: %s", exc)

        elapsed = time.perf_counter() - t0
        logger.info(
            "SHPBForwardWorker: %d/%d modes solved in %.2fs (device=%s)",
            len(results),
            int(self._striker_pulse is not None)
            + int(self._measured_pulse is not None),
            elapsed,
            self._device,
        )
        self.finished_ok.emit(results)
