"""Background worker for loading calibration experiment data.

Role
----
Wraps :class:`CalibrationExperimentLoader.load` in a :class:`QThread`
so the SPARQL discovery + CSV-loading sweep doesn't block the
wizard's event loop while Page 2 waits for the dataset.  Emits
``finished_ok(dataset)`` / ``finished_error(traceback_str)`` /
``status(progress_msg)``.

Ontology Terms
--------------
None directly — every URI consumed by the loader (material URI,
metric URIs, annotation URIs, batch URIs) is passed through from the
GUI as plain strings.

Related Modules
---------------
- :mod:`dynamat.ontology.query.calibration_experiment_loader` —
  the loader the worker invokes.
- :mod:`dynamat.gui.widgets.analysis.strength_model_calibration.pages.dataset_exploration_page`
  — Page 2 owns this worker.

Public API
----------
- :class:`DataLoaderWorker`
"""

from __future__ import annotations

import logging
import traceback
from typing import Any

from PyQt6.QtCore import QThread, pyqtSignal

logger = logging.getLogger(__name__)


class DataLoaderWorker(QThread):
    """Run :class:`CalibrationExperimentLoader.load` off the GUI thread.

    Parameters
    ----------
    ontology_manager : OntologyManager
        Loader constructor argument.
    material_uri : str
        Full ``dyn:Material`` URI to load tests for.
    quality_measurement_criteria : dict or None
        DQV metric gates ``{metric_uri: (operator, threshold)}``.
        ``None`` disables metric gating.
    quality_assessment_criteria : dict or None
        DQV assessment-label gates ``{annotation_uri: True|False}``.
        ``None`` disables annotation gating.
    stress_drop_fraction : float or None
        Loading-window stress-drop fraction; ``None`` uses the
        loader default.
    min_stress_threshold : float or None
        Minimum stress threshold in MPa — points below this are
        zeroed in ``w_point``.  ``None`` uses the loader default
        (``0.0`` = disabled).
    min_strain_threshold : float or None
        Minimum strain threshold — points below this are zeroed in
        ``w_point`` (elastic regime cutoff).  ``None`` uses the
        loader default (``0.0`` = disabled).
    batch_uris : list[str] or None
        Optional batch filter.  ``None`` = include every batch for
        the material.
    bounds_uri : str or None
        Explicit bounds-card pin from the DQV page's card selector
        (``state.selected_bounds_uri``); ``None`` keeps the loader's
        automatic newest-live / graph-walk resolution.
    parent : QObject or None, optional
        Standard Qt parent.

    Attributes
    ----------
    finished_ok : pyqtSignal[object]
        Emitted with the loaded :class:`CalibrationDataset` on
        success.
    finished_error : pyqtSignal[str]
        Emitted with a formatted traceback on failure.
    status : pyqtSignal[str]
        Mirrors progress messages to the page's status bar.

    Notes
    -----
    The worker never raises into the Qt event loop — every
    exception is caught and re-surfaced as a ``finished_error``
    signal so the page can show a dialog without the application
    crashing.
    """

    finished_ok = pyqtSignal(object)
    finished_error = pyqtSignal(str)
    status = pyqtSignal(str)

    def __init__(
        self,
        ontology_manager: Any,
        material_uri: str,
        model_family: str = "johnson_cook",
        quality_measurement_criteria: dict[str, Any] | None = None,
        quality_assessment_criteria: dict[str, Any] | None = None,
        stress_drop_fraction: float | None = None,
        min_stress_threshold: float | None = None,
        min_strain_threshold: float | None = None,
        equilibrium_gated_start: bool | None = None,
        batch_uris: list[str] | None = None,
        bounds_uri: str | None = None,
        parent: Any = None,
    ) -> None:
        super().__init__(parent)
        self._om = ontology_manager
        self._material_uri = material_uri
        self._model_family = model_family or "johnson_cook"
        self._qm_criteria = quality_measurement_criteria
        self._qa_criteria = quality_assessment_criteria
        self._stress_drop_fraction = stress_drop_fraction
        self._min_stress_threshold = min_stress_threshold
        self._min_strain_threshold = min_strain_threshold
        self._equilibrium_gated_start = equilibrium_gated_start
        self._batch_uris = batch_uris
        self._bounds_uri = bounds_uri

    def run(self) -> None:
        """Thread entry point — invokes the loader and emits the result."""
        try:
            from dynamat.ontology.query import CalibrationExperimentLoader

            self.status.emit("Discovering tests...")
            loader = CalibrationExperimentLoader(self._om)

            self.status.emit("Loading data and computing loading windows...")
            load_kwargs: dict[str, Any] = dict(
                model=self._model_family,
                quality_measurement_criteria=self._qm_criteria,
                quality_assessment_criteria=self._qa_criteria,
                batch_uris=self._batch_uris,
                stress_drop_fraction=self._stress_drop_fraction,
            )
            # Only thread the data-window thresholds when explicitly
            # set; ``None`` lets ``CalibrationExperimentLoader.load``
            # use its declared defaults (``0.0`` = disabled).
            if self._min_stress_threshold is not None:
                load_kwargs["min_stress_threshold"] = self._min_stress_threshold
            if self._min_strain_threshold is not None:
                load_kwargs["min_strain_threshold"] = self._min_strain_threshold
            if self._equilibrium_gated_start is not None:
                load_kwargs["equilibrium_gated_start"] = bool(
                    self._equilibrium_gated_start
                )
            if self._bounds_uri:
                load_kwargs["bounds_uri"] = self._bounds_uri
            dataset = loader.load(self._material_uri, **load_kwargs)

            n_tests = len(dataset.tests)
            n_total = len(dataset.manifest)
            self.status.emit(
                f"Loaded {n_tests} tests ({n_total} discovered, "
                f"{n_total - n_tests} excluded)"
            )

            self.finished_ok.emit(dataset)

        except Exception:
            msg = traceback.format_exc()
            logger.error("Data loading failed: %s", msg)
            self.finished_error.emit(msg)
