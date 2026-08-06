"""Background worker for the unbounded fit + cluster bootstrap.

Role
----
Wraps :func:`~dynamat.models.calibration.bounds.engine.run_unbounded_fit`
and :func:`~dynamat.models.calibration.bounds.engine.cluster_bootstrap_sigma`
in a :class:`QThread` — the bootstrap is a seconds-per-replicate LM
refit loop (~70 s for 40 replicates on the 22-test SS316 campaign) and
must not block the wizard's event loop.

Related Modules
---------------
- :mod:`dynamat.models.calibration.bounds.engine` — the numerics.
- :mod:`.pages.unbounded_fit_page` — owns this worker.

Public API
----------
- :class:`BoundsFitWorker`
"""

from __future__ import annotations

import logging
import traceback
from typing import Any, Mapping

from PyQt6.QtCore import QThread, pyqtSignal

logger = logging.getLogger(__name__)


class BoundsFitWorker(QThread):
    """Run the unbounded fit + bootstrap off the GUI thread.

    Parameters
    ----------
    dataset : CalibrationDataset
        Loaded dataset (manual exclusions already applied).
    model : ConstitutiveModel
        Resolved model for the derivation.
    fixed_params : mapping or None
        ``{name: value}`` held out of the fit (e.g. ``{"m": 1.0}``).
    edot_ref : float or None
        Reference strain rate the fit's rate term anchors at.  When
        given, the dataset's ``edot_ref`` is replaced before fitting so
        the C (or C4) evidence is authored against the card's own
        reference — not the predecessor's.
    n_replicates : int
        Cluster-bootstrap replicate count.
    seed : int
        Bootstrap resample seed.

    Attributes
    ----------
    finished_ok : pyqtSignal[object, object]
        ``(UnboundedFitResult, bootstrap_sigma_dict)`` on success.
    finished_error : pyqtSignal[str]
        Formatted traceback on failure.
    status : pyqtSignal[str]
        Progress messages (per-replicate during the bootstrap).

    Notes
    -----
    Exceptions never reach the Qt event loop — every failure surfaces
    as ``finished_error`` so the page shows a dialog instead of the
    application dying.
    """

    finished_ok = pyqtSignal(object, object)
    finished_error = pyqtSignal(str)
    status = pyqtSignal(str)

    def __init__(
        self,
        dataset: Any,
        model: Any,
        fixed_params: Mapping[str, float] | None,
        edot_ref: float | None,
        n_replicates: int,
        seed: int,
        parent: Any = None,
    ) -> None:
        super().__init__(parent)
        self._dataset = dataset
        self._model = model
        self._fixed = dict(fixed_params or {})
        self._edot_ref = edot_ref
        self._n_replicates = int(n_replicates)
        self._seed = int(seed)

    def run(self) -> None:
        """Thread entry point — fit, bootstrap, emit."""
        try:
            from dataclasses import replace

            from dynamat.models.calibration.bounds.engine import (
                cluster_bootstrap_sigma, run_unbounded_fit,
            )

            ds = self._dataset
            if self._edot_ref is not None:
                ds = replace(ds, edot_ref=float(self._edot_ref))

            self.status.emit("Running unbounded reference fit...")
            result = run_unbounded_fit(
                ds, model=self._model, fixed_params=self._fixed or None,
            )

            self.status.emit(
                f"Bootstrap: 0/{self._n_replicates} replicates..."
            )
            sigma = cluster_bootstrap_sigma(
                ds,
                model=self._model,
                fixed_params=self._fixed or None,
                n_replicates=self._n_replicates,
                seed=self._seed,
                progress_cb=lambda i, n: self.status.emit(
                    f"Bootstrap: replicate {i + 1}/{n}..."
                ),
            )

            self.finished_ok.emit(result, sigma)

        except Exception:
            msg = traceback.format_exc()
            logger.error("Unbounded fit failed: %s", msg)
            self.finished_error.emit(msg)
