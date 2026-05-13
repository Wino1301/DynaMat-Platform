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
    batch_uris : list[str] or None
        Optional batch filter.  ``None`` = include every batch for
        the material.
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
        quality_measurement_criteria: dict[str, Any] | None = None,
        quality_assessment_criteria: dict[str, Any] | None = None,
        stress_drop_fraction: float | None = None,
        batch_uris: list[str] | None = None,
        parent: Any = None,
    ) -> None:
        super().__init__(parent)
        self._om = ontology_manager
        self._material_uri = material_uri
        self._qm_criteria = quality_measurement_criteria
        self._qa_criteria = quality_assessment_criteria
        self._stress_drop_fraction = stress_drop_fraction
        self._batch_uris = batch_uris

    def run(self) -> None:
        """Thread entry point — invokes the loader and emits the result."""
        try:
            from dynamat.ontology.query import CalibrationExperimentLoader

            self.status.emit("Discovering tests...")
            loader = CalibrationExperimentLoader(self._om)

            self.status.emit("Loading data and computing loading windows...")
            dataset = loader.load(
                self._material_uri,
                quality_measurement_criteria=self._qm_criteria,
                quality_assessment_criteria=self._qa_criteria,
                batch_uris=self._batch_uris,
                stress_drop_fraction=self._stress_drop_fraction,
            )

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
