"""Background worker for loading calibration experiment data."""

import logging
import traceback
from typing import Any, Dict, Optional

from PyQt6.QtCore import QThread, pyqtSignal

logger = logging.getLogger(__name__)


class DataLoaderWorker(QThread):
    """Load calibration data in a background thread.

    Wraps CalibrationExperimentLoader.load() to avoid blocking the GUI
    during SPARQL queries and CSV loading.

    Signals:
        finished_ok: Emitted with CalibrationDataset on success.
        finished_error: Emitted with error message on failure.
        status: Emitted with progress status messages.
    """

    finished_ok = pyqtSignal(object)   # CalibrationDataset
    finished_error = pyqtSignal(str)   # error message
    status = pyqtSignal(str)           # progress text

    def __init__(
        self,
        ontology_manager,
        material_uri: str,
        quality_measurement_criteria: Optional[Dict] = None,
        quality_assessment_criteria: Optional[Dict] = None,
        stress_drop_fraction: Optional[float] = None,
        batch_uris: Optional[list] = None,
        parent=None,
    ):
        super().__init__(parent)
        self._om = ontology_manager
        self._material_uri = material_uri
        self._qm_criteria = quality_measurement_criteria
        self._qa_criteria = quality_assessment_criteria
        self._stress_drop_fraction = stress_drop_fraction
        self._batch_uris = batch_uris

    def run(self) -> None:
        try:
            from dynamat.ontology.query.calibration_experiment_loader import (
                CalibrationExperimentLoader,
            )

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
            logger.error(f"Data loading failed: {msg}")
            self.finished_error.emit(msg)
